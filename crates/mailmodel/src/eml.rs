//! Pure-Rust RFC 5322 `.eml` and `.mbox` parsing, `Authentication-Results` alignment verification,
//! external `Received` hop reputation extraction, and benchmark evaluation helpers.

use crate::html::read_html;
use crate::links::{parse_sender, registrable_domain};
use crate::online::MailGuardStateV1;
use crate::policy::evaluate;
use crate::sdk::{MessageInput, OwnedAttachment, TrustContext};
use crate::types::{
    GuardReason, GuardReasonCode, GuardVerdict, MailCategory, RiskLevel, TransportAuth,
};
use mail_parser::{AddressList, HeaderName, MessageParser, PartKind, PartRole};
use serde::{Deserialize, Serialize};
use std::borrow::Cow;
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{self, BufRead, BufReader};
use std::net::IpAddr;
use std::path::Path;

/// Fallback authentication posture when a raw `.eml` carries no `Authentication-Results` header.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AssumedAuth {
    /// Unverified by default (safe default when scoring arbitrary untrusted `.eml` bytes).
    #[default]
    None,
    /// Assume domain control passed (used for offline archive benchmarks without MX headers).
    Pass,
    /// Assume DMARC failed (`dmarc=fail`).
    Fail,
}

/// Options controlling raw `.eml` evaluation.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct EmlOptions {
    /// Fallback authentication when no `Authentication-Results` header is present (`"none"` by default).
    #[serde(default, alias = "defaultAuth")]
    pub default_auth: AssumedAuth,
    /// Explicit trusted sender addresses or non-freemail domains.
    #[serde(default, alias = "trustedSenders")]
    pub trusted_senders: Vec<String>,
    /// Prior correspondents (`"Name <addr@domain>"` or `"addr@domain"`).
    #[serde(default, alias = "knownCorrespondents")]
    pub known_correspondents: Vec<String>,
}

/// Parsed `.eml` fields ready for [`crate::score`] or inspection.
#[derive(Clone, Debug, Default)]
pub struct ParsedEml {
    /// Normalized message input ready for evaluation.
    pub message: MessageInput,
    /// Extracted `To` recipients (`"Name <addr>"` or `"addr"`).
    pub to: Vec<String>,
    /// Extracted `Cc` recipients (`"Name <addr>"` or `"addr"`).
    pub cc: Vec<String>,
}

/// Parse a raw RFC 5322 `.eml` byte slice into [`ParsedEml`], deriving `TransportAuth` from
/// topmost `Authentication-Results` and external public-IP `Received` trace headers.
pub fn parse_eml(raw: &[u8], default_auth: AssumedAuth) -> ParsedEml {
    let Some(message) = MessageParser::new().parse(raw) else {
        return ParsedEml {
            message: MessageInput {
                auth: Some(extract_transport_auth(raw, "", default_auth)),
                ..MessageInput::default()
            },
            ..ParsedEml::default()
        };
    };

    let addresses = |list: Option<AddressList<'_>>| -> Vec<String> {
        list.into_iter()
            .flat_map(|list| list.mailboxes())
            .filter_map(|mailbox| {
                let address = mailbox.address()?;
                Some(match mailbox.name() {
                    Some(name) => format!("{name} <{address}>"),
                    None => address.to_string(),
                })
            })
            .collect()
    };
    let header = |name: HeaderName<'_>| {
        message.headers().get(name).map(|field| {
            String::from_utf8_lossy(field.raw_value())
                .split_whitespace()
                .collect::<Vec<_>>()
                .join(" ")
        })
    };

    let from = addresses(message.from()).join(", ");
    let to = addresses(message.to());
    let cc = addresses(message.cc());
    let reply_to: Vec<String> = message
        .reply_to()
        .into_iter()
        .flat_map(|list| list.mailboxes())
        .filter_map(|mailbox| mailbox.address().map(str::to_string))
        .collect();
    let subject = message.subject().unwrap_or_default().to_string();
    let in_reply_to = header(HeaderName::InReplyTo);
    let has_references = message
        .references()
        .into_iter()
        .flat_map(|ids| ids.iter())
        .next()
        .is_some();
    let has_thread_headers = in_reply_to.is_some() || has_references;
    let has_list_unsubscribe = message.headers().get(HeaderName::ListUnsubscribe).is_some();
    let has_list_id = message.headers().get(HeaderName::ListId).is_some()
        || first_header(raw, "mailing-list").is_some()
        || first_header(raw, "x-mailing-list").is_some();
    let list_post_val = message
        .headers()
        .get(HeaderName::ListPost)
        .map(|f| {
            String::from_utf8_lossy(f.raw_value())
                .trim()
                .to_ascii_lowercase()
        })
        .or_else(|| first_header(raw, "list-post").map(|v| v.to_ascii_lowercase()));
    let precedence = first_header(raw, "precedence")
        .unwrap_or_default()
        .to_ascii_lowercase();
    let has_list_post = list_post_val
        .as_deref()
        .is_some_and(|v| v.contains("mailto:"));
    let auto_sub = first_header(raw, "auto-submitted")
        .unwrap_or_default()
        .to_ascii_lowercase();
    let is_auto_submitted = (!auto_sub.is_empty() && auto_sub != "no")
        || first_header(raw, "x-auto-response-suppress").is_some()
        || precedence.contains("bulk")
        || precedence.contains("auto_reply")
        || precedence.contains("junk");
    let has_list_headers = has_list_unsubscribe || has_list_id;

    let text_body = join_bodies(message.text_body().filter_map(|part| {
        match part.kind() {
            PartKind::Text => part.text(),
            PartKind::Html => part
                .text()
                .map(|html| Cow::Owned(read_html(&html, || false, |_| None).facts.visible_text)),
            _ => None,
        }
    }))
    .unwrap_or_default();

    let html_body = message
        .html_body()
        .any(|part| matches!(part.kind(), PartKind::Html))
        .then(|| join_bodies(message.html_bodies()))
        .flatten();

    let html_lower = html_body.as_deref().map(str::to_ascii_lowercase);
    let attachments: Vec<OwnedAttachment> = message
        .root()
        .parts()
        .filter(|part| {
            !part.is_multipart() && (part.role() == PartRole::Attachment || !part.is_text())
        })
        .map(|part| {
            let content_type = part
                .content_type()
                .and_then(|ty| ty.subtype().map(|sub| format!("{}/{sub}", ty.ctype())))
                .unwrap_or_else(|| "application/octet-stream".into());
            let filename = sanitize_filename(part.attachment_name().unwrap_or("attachment.bin"));
            let cid_clean = part
                .content_id()
                .map(|id| id.trim().trim_matches(['<', '>']).to_ascii_lowercase())
                .unwrap_or_default();
            let size = part.decoded().len() as u64;
            let base_mime = content_type
                .split(';')
                .next()
                .unwrap_or("")
                .trim()
                .to_ascii_lowercase();
            let is_inline_cid = base_mime.starts_with("image/")
                && !cid_clean.is_empty()
                && html_lower
                    .as_deref()
                    .is_some_and(|h| h.contains(&format!("cid:{cid_clean}")));
            OwnedAttachment {
                filename,
                content_type,
                size,
                is_inline_cid,
                is_cloud_link: false,
            }
        })
        .collect();

    let mail_from = first_header(raw, "return-path")
        .map(|v| parse_sender(&v).address)
        .filter(|s| !s.is_empty());
    let rcpt_to = ["delivered-to", "x-original-to"]
        .iter()
        .find_map(|name| first_header(raw, name))
        .or_else(|| to.first().cloned())
        .map(|v| parse_sender(&v).address)
        .filter(|s| !s.is_empty());

    let auth = extract_transport_auth(raw, &from, default_auth);

    ParsedEml {
        message: MessageInput {
            subject,
            from,
            reply_to,
            mail_from,
            rcpt_to,
            text: text_body,
            html: html_body,
            body_present: true,
            attachments,
            has_list_headers,
            has_list_id,
            has_list_post,
            has_list_unsubscribe,
            is_auto_submitted,
            has_thread_headers,
            is_ai_origin: false,
            sender_verified: None,
            auth: Some(auth),
            trusted_senders: Vec::new(),
            known_correspondents: Vec::new(),
        },
        to,
        cc,
    }
}

/// Score a raw RFC 5322 `.eml` message statelessly.
pub fn score_eml(raw: &[u8], opts: &EmlOptions) -> GuardVerdict {
    let mut parsed = parse_eml(raw, opts.default_auth);
    parsed.message.trusted_senders = opts.trusted_senders.clone();
    parsed.message.known_correspondents = opts.known_correspondents.clone();
    let trust = parsed.message.build_trust_context();
    parsed
        .message
        .with_guard_message(|msg| evaluate(msg, &trust, None, None))
}

/// Score a raw RFC 5322 `.eml` message with a pre-built [`TrustContext`] and optional CRDT state.
pub fn score_eml_with_context(
    raw: &[u8],
    default_auth: AssumedAuth,
    trust: &TrustContext,
    state: Option<(&MailGuardStateV1, &[u8; 16])>,
    message_id: Option<&str>,
) -> GuardVerdict {
    let parsed = parse_eml(raw, default_auth);
    parsed
        .message
        .with_guard_message(|msg| evaluate(msg, trust, state, message_id))
}

impl TrustContext {
    /// Extract recipients (`To` and `Cc`) from a raw Sent `.eml` message into this [`TrustContext`].
    pub fn add_sent_eml(&mut self, raw: &[u8]) {
        let parsed = parse_eml(raw, AssumedAuth::Pass);
        for recipient in parsed.to.iter().chain(&parsed.cc) {
            let p = parse_sender(recipient);
            if p.address.is_empty() && p.registrable.is_empty() {
                continue;
            }
            self.add_correspondent(recipient);
        }
    }
}

/// Derive [`TransportAuth`] from topmost `Authentication-Results` and external `Received` trace hops.
pub fn extract_transport_auth(raw: &[u8], from: &str, assumed: AssumedAuth) -> TransportAuth {
    let (helo_suspect, ptr_missing) = receiving_hop_reputation(raw);
    let Some(clauses) = receiving_auth_clauses(raw) else {
        let (dmarc_pass, author_pass) = match assumed {
            AssumedAuth::Pass => (Some(true), Some(true)),
            AssumedAuth::None => (None, Some(false)),
            AssumedAuth::Fail => (Some(false), Some(false)),
        };
        return TransportAuth {
            dmarc_pass,
            author_pass,
            helo_suspect,
            ptr_missing,
            ..TransportAuth::default()
        };
    };

    let dmarc = clauses
        .iter()
        .find_map(|part| part.strip_prefix("dmarc="))
        .and_then(|s| s.split_whitespace().next())
        .unwrap_or("none");
    let pass = dmarc == "pass";
    let fail = dmarc == "fail";
    let aligned = || {
        let author = parse_sender(from).registrable;
        !author.is_empty()
            && clauses.iter().any(|part| {
                let mut words = part.split_whitespace();
                let properties: &[&str] = match words.next() {
                    Some("dkim=pass") => &["header.d=", "header.i="],
                    Some("spf=pass") => &["smtp.mailfrom="],
                    _ => return false,
                };
                words.any(|word| {
                    let Some(identity) = properties.iter().find_map(|p| word.strip_prefix(p))
                    else {
                        return false;
                    };
                    let domain = identity
                        .trim_matches(['<', '>', '"'])
                        .rsplit('@')
                        .next()
                        .unwrap_or_default();
                    registrable_domain(domain) == author
                })
            })
    };

    TransportAuth {
        dmarc_pass: if pass {
            Some(true)
        } else if fail {
            Some(false)
        } else {
            None
        },
        author_pass: Some(pass || (dmarc == "none" && aligned())),
        helo_suspect,
        ptr_missing,
        ..TransportAuth::default()
    }
}

/// Inspect the first external public-IP `Received:` trace written by the receiving MTA (skipping
/// internal `127.0.0.1` / RFC 1918 hops) for bare-IP/single-label `HELO` and missing `PTR`.
pub fn receiving_hop_reputation(raw: &[u8]) -> (bool, bool) {
    for hop in headers_named(raw, "received").into_iter().take(6) {
        let lower = hop.to_ascii_lowercase();
        let Some(ip_str) = extract_bracketed_ip(&lower) else {
            continue;
        };
        if is_internal_hop_ip(ip_str) {
            continue;
        }
        let ptr_missing = lower.contains("(unknown [") || lower.contains("rdns=none");
        let helo_suspect = lower
            .strip_prefix("from ")
            .and_then(|rest| rest.split_whitespace().next())
            .map(|tok| tok.trim_matches(['(', ')']))
            .is_some_and(is_suspicious_helo);
        return (helo_suspect, ptr_missing);
    }
    (false, false)
}

/// True when an SMTP `EHLO`/`HELO` greeting is empty, `localhost`, an IP literal, or single-label.
pub fn is_suspicious_helo(helo: &str) -> bool {
    let trimmed = helo.trim().trim_matches(['[', ']']);
    if trimmed.is_empty() {
        return true;
    }
    if trimmed.eq_ignore_ascii_case("localhost")
        || trimmed.eq_ignore_ascii_case("localhost.localdomain")
    {
        return true;
    }
    if let Some(rest) = trimmed
        .strip_prefix("IPv6:")
        .or_else(|| trimmed.strip_prefix("ipv6:"))
        && rest.parse::<IpAddr>().is_ok()
    {
        return true;
    }
    if trimmed.parse::<IpAddr>().is_ok() {
        return true;
    }
    !trimmed.contains('.')
}

fn extract_bracketed_ip(lower_received: &str) -> Option<&str> {
    let mut rest = lower_received;
    while let Some((_, after_open)) = rest.split_once('[') {
        if let Some((inside, after_close)) = after_open.split_once(']') {
            let candidate = inside.strip_prefix("ipv6:").unwrap_or(inside);
            if candidate.parse::<IpAddr>().is_ok() {
                return Some(candidate);
            }
            rest = after_close;
        } else {
            break;
        }
    }
    None
}

fn is_internal_hop_ip(ip_str: &str) -> bool {
    match ip_str.parse::<IpAddr>() {
        Ok(IpAddr::V4(ip)) => {
            ip.is_loopback() || ip.is_private() || ip.is_link_local() || ip.is_unspecified()
        }
        Ok(IpAddr::V6(ip)) => ip.is_loopback() || ip.is_unspecified(),
        Err(_) => true,
    }
}

fn first_header(raw: &[u8], name: &str) -> Option<String> {
    headers_named(raw, name).into_iter().next()
}

fn headers_named(raw: &[u8], name: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut active = false;
    for line in raw.split(|&b| b == b'\n') {
        let line = String::from_utf8_lossy(line);
        let line = line.trim_end_matches('\r');
        if line.is_empty() {
            break;
        }
        if line.starts_with([' ', '\t']) {
            if active && let Some(last) = out.last_mut() {
                last.push(' ');
                last.push_str(line.trim());
            }
        } else if let Some((key, value)) = line.split_once(':') {
            active = key.trim().eq_ignore_ascii_case(name);
            if active {
                out.push(value.trim().to_owned());
            }
        } else {
            active = false;
        }
    }
    out
}

fn receiving_auth_clauses(raw: &[u8]) -> Option<Vec<String>> {
    let mut headers: Vec<(String, String)> = Vec::new();
    for line in raw.split(|&b| b == b'\n') {
        let line = String::from_utf8_lossy(line);
        let line = line.trim_end_matches('\r');
        if line.is_empty() {
            break;
        }
        if line.starts_with([' ', '\t']) {
            if let Some((_, value)) = headers.last_mut() {
                value.push(' ');
                value.push_str(line.trim());
            }
        } else if let Some((key, value)) = line.split_once(':') {
            headers.push((key.trim().to_ascii_lowercase(), value.trim().to_owned()));
        }
    }

    let mut authserv: Option<String> = None;
    let mut clauses = Vec::new();
    for (key, value) in headers {
        if key == "received" {
            if authserv.is_some() {
                break;
            }
            continue;
        }
        if key != "authentication-results" {
            continue;
        }
        let cleaned = strip_header_comments(&value.to_ascii_lowercase());
        let mut parts = split_unquoted_semicolons(&cleaned);
        let server = parts.next().unwrap_or_default();
        match &authserv {
            None => authserv = Some(server.to_owned()),
            Some(expected) if !expected.is_empty() && expected == server => {}
            Some(_) => break,
        }
        clauses.extend(parts.filter(|s| !s.is_empty()).map(str::to_owned));
    }
    authserv.map(|_| clauses)
}

fn strip_header_comments(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut depth = 0usize;
    let mut in_quotes = false;
    let mut escaped = false;
    for ch in input.chars() {
        if escaped {
            escaped = false;
            if depth == 0 {
                out.push(if in_quotes && ch.is_whitespace() {
                    '_'
                } else {
                    ch
                });
            }
            continue;
        }
        if ch == '\\' && (in_quotes || depth > 0) {
            escaped = true;
            if depth == 0 {
                out.push(ch);
            }
            continue;
        }
        if depth == 0 && ch == '"' {
            in_quotes = !in_quotes;
            out.push(ch);
            continue;
        }
        if !in_quotes {
            if ch == '(' {
                if depth == 0 {
                    out.push(' ');
                }
                depth += 1;
                continue;
            }
            if ch == ')' && depth > 0 {
                depth -= 1;
                continue;
            }
        }
        if depth == 0 {
            out.push(if in_quotes && ch.is_whitespace() {
                '_'
            } else {
                ch
            });
        }
    }
    out
}

fn split_unquoted_semicolons(input: &str) -> impl Iterator<Item = &str> {
    let mut parts = Vec::new();
    let mut start = 0usize;
    let mut in_quotes = false;
    let mut escaped = false;
    for (idx, ch) in input.char_indices() {
        if escaped {
            escaped = false;
            continue;
        }
        if ch == '\\' && in_quotes {
            escaped = true;
            continue;
        }
        if ch == '"' {
            in_quotes = !in_quotes;
            continue;
        }
        if ch == ';' && !in_quotes {
            parts.push(input[start..idx].trim());
            start = idx + 1;
        }
    }
    parts.push(input[start..].trim());
    parts.into_iter()
}

fn join_bodies<'a>(parts: impl Iterator<Item = Cow<'a, str>>) -> Option<String> {
    parts.map(Cow::into_owned).reduce(|mut body, part| {
        if !body.is_empty() && !body.ends_with('\n') {
            body.push('\n');
        }
        body.push_str(&part);
        body
    })
}

fn sanitize_filename(raw: &str) -> String {
    let base = raw
        .rsplit(['/', '\\'])
        .next()
        .unwrap_or("attachment.bin")
        .chars()
        .filter(|c| !c.is_control())
        .collect::<String>();
    let trimmed = base.trim();
    if trimmed.is_empty() {
        "attachment.bin".into()
    } else {
        trimmed.chars().take(180).collect()
    }
}

/// Ground-truth benchmark label.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SampleLabel {
    /// Wanted or honest mail.
    Ham,
    /// Unwanted bulk mail and scams.
    Spam,
    /// Mail posing as someone else to steal credentials, sessions, or money.
    Phish,
}

/// Privacy-redacted verdict summary for `.eml` / `.mbox` evaluation benchmarks.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SampleVerdict {
    /// Relative file name (or `mbox#n`).
    pub file: String,
    /// Ground-truth sample label.
    pub label: SampleLabel,
    /// Track 1 phishing risk tier.
    pub level: RiskLevel,
    /// Track 1 phishing score.
    pub score: u8,
    /// Track 2 spam folding flag.
    pub flagged: bool,
    /// Combined redacted reasons (retaining only domain/IP parameters).
    pub reasons: Vec<GuardReason>,
}

impl SampleVerdict {
    /// Build a redacted benchmark record from a [`GuardVerdict`].
    pub fn new(file: String, label: SampleLabel, verdict: GuardVerdict) -> Self {
        let mut reasons = verdict.phishing.reasons;
        for reason in verdict.spam.reasons {
            if !reasons.contains(&reason) {
                reasons.push(reason);
            }
        }
        for reason in &mut reasons {
            use GuardReasonCode::*;
            if !matches!(
                reason.code,
                LinkTextMismatch
                    | LinkIpAddress
                    | LinkPunycode
                    | LinkShortenerToLogin
                    | LinkFreeHostLogin
                    | LinkStoredPage
                    | LinkResemblesTarget
                    | LookalikeCorrespondentDomain
                    | LinkCarriesReaderAddress
                    | ReplyToUnrelatedFreemail
                    | MxBlocklistHit
                    | NewlyRegisteredDomain
            ) {
                reason.params.clear();
            }
        }
        Self {
            file,
            label,
            level: verdict.phishing.level,
            score: verdict.phishing.score,
            flagged: verdict.spam.flagged,
            reasons,
        }
    }

    /// True when a Medium or High phishing warning banner is shown.
    pub fn warned(&self) -> bool {
        self.level >= RiskLevel::Medium
    }

    /// User-visible `(warning_level, spam_flagged)` pair.
    pub fn outcome(&self) -> (RiskLevel, bool) {
        (self.level, self.flagged)
    }

    /// Reason codes without parameters.
    pub fn codes(&self) -> Vec<GuardReasonCode> {
        self.reasons.iter().map(|r| r.code).collect()
    }
}

/// Diff two benchmark runs over matching `(label, file)` pairs.
pub fn changes<'a>(
    old: &'a [SampleVerdict],
    new: &'a [SampleVerdict],
) -> Vec<(&'a SampleVerdict, &'a SampleVerdict)> {
    let old: BTreeMap<_, _> = old
        .iter()
        .map(|verdict| ((verdict.label, verdict.file.as_str()), verdict))
        .collect();
    new.iter()
        .filter_map(|verdict| {
            let before = *old.get(&(verdict.label, verdict.file.as_str()))?;
            (before != verdict).then_some((before, verdict))
        })
        .collect()
}

/// Iterate every `.eml` file, `.mbox` message, or directory tree of them in deterministic sorted order.
pub fn each_message(path: &Path, run: &mut dyn FnMut(&str, &[u8])) -> io::Result<()> {
    if !path.is_dir() {
        let name = path.file_name().unwrap_or_default().to_string_lossy();
        return messages_in_file(path, &name, run);
    }
    let mut files = Vec::new();
    collect_files(path, &mut files)?;
    files.sort();
    for file in files {
        let name = file
            .strip_prefix(path)
            .unwrap_or(&file)
            .to_string_lossy()
            .replace('\\', "/");
        messages_in_file(&file, &name, run)?;
    }
    Ok(())
}

/// Extract a ground-truth [`MailCategory`] from a Google Takeout `X-Gmail-Labels` header, if present.
/// When Gmail attaches a specific sub-category (`Purchases`, `Social`, `Forums`, `Promotions`)
/// alongside broad `Updates` or `Primary`, the more specific category takes precedence.
pub fn extract_takeout_category_label(raw: &[u8]) -> Option<MailCategory> {
    let mut best: Option<MailCategory> = None;
    let rank = |c: MailCategory| -> u8 {
        match c {
            MailCategory::Purchases => 6,
            MailCategory::Social => 5,
            MailCategory::Forums => 4,
            MailCategory::Promotions => 3,
            MailCategory::Updates => 2,
            MailCategory::Primary => 1,
        }
    };
    for val in headers_named(raw, "x-gmail-labels") {
        let decoded = decode_rfc2047_utf8(&val);
        for raw_tag in decoded.split(',') {
            let tag = raw_tag.trim().trim_matches('"');
            let mapped = match tag {
                "类别：个人" | "类别:个人" | "Category Personal" | "Primary" => {
                    Some(MailCategory::Primary)
                }
                "类别：购买交易"
                | "类别:购买交易"
                | "类别：购物"
                | "类别:购物"
                | "Category Purchases" => Some(MailCategory::Purchases),
                "类别：社交" | "类别:社交" | "Category Social" => {
                    Some(MailCategory::Social)
                }
                "类别：更新" | "类别:更新" | "类别：动态" | "类别:动态" | "Category Updates" => {
                    Some(MailCategory::Updates)
                }
                "类别：论坛" | "类别:论坛" | "Category Forums" => {
                    Some(MailCategory::Forums)
                }
                "类别：推广" | "类别:推广" | "类别：促销" | "类别:促销" | "Category Promotions" => {
                    Some(MailCategory::Promotions)
                }
                _ => None,
            };
            if let Some(c) = mapped
                && best.is_none_or(|cur| rank(c) > rank(cur))
            {
                best = Some(c);
            }
        }
    }
    best
}

fn decode_rfc2047_utf8(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut rest = input;
    let mut last_was_encoded = false;
    while let Some(start) = rest.find("=?") {
        let prefix = &rest[..start];
        if !(last_was_encoded && prefix.chars().all(char::is_whitespace)) {
            out.push_str(prefix);
        }
        let after_q1 = &rest[start + 2..];
        let Some(q2) = after_q1.find('?') else {
            out.push_str(&rest[start..]);
            return out;
        };
        let after_q2 = &after_q1[q2 + 1..];
        let Some(q3) = after_q2.find('?') else {
            out.push_str(&rest[start..]);
            return out;
        };
        let encoding = &after_q2[..q3];
        let after_q3 = &after_q2[q3 + 1..];
        let Some(end) = after_q3.find("?=") else {
            out.push_str(&rest[start..]);
            return out;
        };
        let payload = &after_q3[..end];
        let bytes = if encoding.eq_ignore_ascii_case("b") {
            decode_b64_simple(payload)
        } else if encoding.eq_ignore_ascii_case("q") {
            decode_q_simple(payload)
        } else {
            payload.as_bytes().to_vec()
        };
        out.push_str(&String::from_utf8_lossy(&bytes));
        rest = &after_q3[end + 2..];
        last_was_encoded = true;
    }
    out.push_str(rest);
    out
}

fn decode_q_simple(s: &str) -> Vec<u8> {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'_' {
            out.push(b' ');
            i += 1;
        } else if b[i] == b'='
            && i + 2 < b.len()
            && let (Some(hi), Some(lo)) = (hex_nibble(b[i + 1]), hex_nibble(b[i + 2]))
        {
            out.push((hi << 4) | lo);
            i += 3;
        } else {
            out.push(b[i]);
            i += 1;
        }
    }
    out
}

fn decode_b64_simple(s: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity(s.len() * 3 / 4);
    let mut buf = 0u32;
    let mut bits = 0u32;
    for &byte in s.as_bytes() {
        let val = match byte {
            b'A'..=b'Z' => byte - b'A',
            b'a'..=b'z' => byte - b'a' + 26,
            b'0'..=b'9' => byte - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            _ => continue,
        };
        buf = (buf << 6) | u32::from(val);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push(((buf >> bits) & 0xFF) as u8);
        }
    }
    out
}

fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn collect_files(folder: &Path, files: &mut Vec<std::path::PathBuf>) -> io::Result<()> {
    for entry in std::fs::read_dir(folder)? {
        let entry = entry?;
        let hidden = entry.file_name().to_string_lossy().starts_with('.');
        let kind = entry.file_type()?;
        if hidden {
            continue;
        } else if kind.is_dir() {
            collect_files(&entry.path(), files)?;
        } else if kind.is_file() {
            files.push(entry.path());
        }
    }
    Ok(())
}

fn starts_message(line: &[u8]) -> bool {
    line.starts_with(b"From ")
        && line
            .windows(5)
            .any(|w| w[2] == b':' && [0, 1, 3, 4].iter().all(|&i| w[i].is_ascii_digit()))
}

fn messages_in_file(path: &Path, name: &str, run: &mut dyn FnMut(&str, &[u8])) -> io::Result<()> {
    let mut reader = BufReader::new(File::open(path)?);
    if !reader.fill_buf()?.starts_with(b"From ") {
        let mut raw = Vec::new();
        io::Read::read_to_end(&mut reader, &mut raw)?;
        run(name, &raw);
        return Ok(());
    }
    let (mut raw, mut line) = (Vec::new(), Vec::new());
    let (mut count, mut after_empty) = (0usize, true);
    loop {
        line.clear();
        let end = reader.read_until(b'\n', &mut line)? == 0;
        if end || (after_empty && starts_message(&line)) {
            if !raw.is_empty() {
                count += 1;
                run(&format!("{name}#{count}"), &raw);
                raw.clear();
            }
            if end {
                return Ok(());
            }
        } else {
            raw.extend_from_slice(&line);
        }
        after_empty = line.iter().all(u8::is_ascii_whitespace);
    }
}
