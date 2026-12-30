//! Pure-Rust RFC 5322 `.eml` and `.mbox` parsing, `Authentication-Results` alignment verification,
//! external `Received` hop reputation extraction, and benchmark evaluation helpers.

use crate::html::visible_text;
use crate::links::{parse_sender, percent_decode, registrable_domain};
use crate::online::MailGuardStateV1;
use crate::policy::evaluate;
use crate::sdk::{MessageInput, OwnedAttachment, TrustContext};
use crate::types::{
    GuardReason, GuardReasonCode, GuardVerdict, MailCategory, RiskLevel, TransportAuth,
};
use mail_parser::{AddressList, HeaderForm, HeaderName, MessageParser, PartKind, PartRole};
use serde::{Deserialize, Serialize};
use std::borrow::Cow;
use std::cell::LazyCell;
use std::collections::{BTreeMap, HashSet};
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
    #[serde(
        default,
        deserialize_with = "crate::sdk::null_default",
        alias = "defaultAuth"
    )]
    pub default_auth: AssumedAuth,
    /// Explicit trusted sender addresses or non-freemail domains.
    #[serde(
        default,
        deserialize_with = "crate::sdk::null_default",
        alias = "trustedSenders"
    )]
    pub trusted_senders: Vec<String>,
    /// Prior correspondents (`"Name <addr@domain>"` or `"addr@domain"`).
    #[serde(
        default,
        deserialize_with = "crate::sdk::null_default",
        alias = "knownCorrespondents"
    )]
    pub known_correspondents: Vec<String>,
    /// Names (`authserv-id`) under which the receiving server writes `Authentication-Results`, such as
    /// `"mx.example.com"`. If given, headers under any other name are ignored as forged. If empty, the
    /// topmost header is believed, which is safe only behind a server that always writes its own.
    #[serde(
        default,
        deserialize_with = "crate::sdk::null_default",
        alias = "trustedAuthservIds"
    )]
    pub trusted_authserv_ids: Vec<String>,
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
    parse_eml_with_context(raw, default_auth, &TrustContext::new())
}

/// Same as [`parse_eml`], believing only the `Authentication-Results` of the servers named in `trust`
/// (see [`TrustContext::add_trusted_authserv_id`]).
pub fn parse_eml_with_context(
    raw: &[u8],
    default_auth: AssumedAuth,
    trust: &TrustContext,
) -> ParsedEml {
    with_parts(raw, default_auth, trust, true, |mut parsed, text, html| {
        parsed.message.text = text.into_owned();
        parsed.message.html = html.map(Cow::into_owned);
        parsed
    })
}

/// Borrow single-part UTF-8 bodies directly from the input during scoring.
/// The HTML reader supplies the text fallback when no plain alternative exists.
pub fn with_scoring_message<T>(
    raw: &[u8],
    auth: AssumedAuth,
    trust: &TrustContext,
    score: impl FnOnce(&crate::GuardMessage<'_>) -> T,
) -> T {
    with_parts(raw, auth, trust, false, |parsed, text, html| {
        parsed.message.with_guard_message(|msg| {
            score(&crate::GuardMessage {
                text: &text,
                raw_html: html.as_deref(),
                ..*msg
            })
        })
    })
}

fn with_parts<T>(
    raw: &[u8],
    default_auth: AssumedAuth,
    trust: &TrustContext,
    owned_fallback: bool,
    consume: impl FnOnce(ParsedEml, Cow<'_, str>, Option<Cow<'_, str>>) -> T,
) -> T {
    let Some(message) = MessageParser::new().parse(raw) else {
        return consume(
            ParsedEml {
                message: MessageInput {
                    auth: Some(auth_from_headers(
                        &RawHeaders::read(raw),
                        "",
                        default_auth,
                        trust,
                    )),
                    body_present: false,
                    ..MessageInput::default()
                },
                ..ParsedEml::default()
            },
            Cow::Borrowed(""),
            None,
        );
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
    let headers = RawHeaders::read(raw);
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
    let in_reply_to = message.headers().get(HeaderName::InReplyTo).is_some();
    let has_references = message
        .references()
        .into_iter()
        .flat_map(|ids| ids.iter())
        .next()
        .is_some();
    let has_thread_headers = in_reply_to || has_references;
    let has_list_unsubscribe = message.headers().get(HeaderName::ListUnsubscribe).is_some();
    let has_list_id = message.headers().get(HeaderName::ListId).is_some()
        || headers.first("mailing-list").is_some()
        || headers.first("x-mailing-list").is_some();
    let list_post_val = message
        .headers()
        .get(HeaderName::ListPost)
        .map(|f| {
            String::from_utf8_lossy(f.raw_value())
                .trim()
                .to_ascii_lowercase()
        })
        .or_else(|| headers.first("list-post").map(|v| v.to_ascii_lowercase()));
    let precedence = headers
        .first("precedence")
        .unwrap_or_default()
        .to_ascii_lowercase();
    let has_list_post = list_post_val.as_deref().map_or_else(
        || precedence.trim() == "list",
        |value| {
            value
                .split_whitespace()
                .next()
                .is_some_and(|first| first != "no")
        },
    );
    let auto_sub = headers
        .first("auto-submitted")
        .unwrap_or_default()
        .to_ascii_lowercase();
    let is_auto_submitted = (!auto_sub.is_empty() && auto_sub != "no")
        || headers.first("x-auto-response-suppress").is_some()
        || precedence.contains("bulk")
        || precedence.contains("auto_reply")
        || precedence.contains("junk");
    let has_list_headers = has_list_unsubscribe || has_list_id;

    let fallback_in_html = !owned_fallback
        && message
            .text_body()
            .all(|p| matches!(p.kind(), PartKind::Html) || !p.is_text());
    let text_body = join_bodies(message.text_body().filter_map(|part| match part.kind() {
        PartKind::Text => part.text(),
        PartKind::Html if !fallback_in_html => {
            part.text().map(|html| Cow::Owned(visible_text(&html)))
        }
        _ => None,
    }))
    .unwrap_or_default();

    let html_body = message
        .html_body()
        .any(|part| matches!(part.kind(), PartKind::Html))
        .then(|| join_bodies(message.html_bodies()))
        .flatten();

    let cid_references = LazyCell::new(|| cid_references(html_body.as_deref().unwrap_or("")));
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
            let size = part.decoded_len() as u64;
            let base_mime = content_type
                .split(';')
                .next()
                .unwrap_or("")
                .trim()
                .to_ascii_lowercase();
            let is_inline_cid = base_mime.starts_with("image/")
                && !cid_clean.is_empty()
                && cid_references.contains(&cid_clean);
            OwnedAttachment {
                filename,
                content_type,
                size,
                is_inline_cid,
                is_cloud_link: false,
            }
        })
        .collect();

    let mail_from = headers
        .first("return-path")
        .map(|v| parse_sender(v).address)
        .filter(|s| !s.is_empty());
    let rcpt_to = ["delivered-to", "x-original-to"]
        .iter()
        .filter_map(|name| headers.first(name))
        .chain(to.first().map(String::as_str))
        .map(|v| parse_sender(v).address)
        .find(|s| !s.is_empty());

    let auth = auth_from_headers(&headers, &from, default_auth, trust);

    let parsed = ParsedEml {
        message: MessageInput {
            subject,
            from,
            reply_to,
            mail_from,
            rcpt_to,
            text: String::new(),
            html: None,
            body_present: !raw.is_empty(),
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
    };
    consume(parsed, text_body, html_body)
}

/// Score a raw RFC 5322 `.eml` message statelessly.
pub fn score_eml(raw: &[u8], opts: &EmlOptions) -> GuardVerdict {
    score_eml_with_context(raw, opts.default_auth, &opts.trust_context(), None, None)
}

/// Classify raw mail with pre-indexed contacts without scoring the other tracks.
pub fn classify_category_eml_with_context(
    raw: &[u8],
    auth: AssumedAuth,
    trust: &TrustContext,
) -> crate::CategoryAssessment {
    with_scoring_message(raw, auth, trust, |msg| {
        crate::category::classify(msg, trust)
    })
}

/// Score a raw RFC 5322 `.eml` message with a pre-built [`TrustContext`] and optional CRDT state.
pub fn score_eml_with_context(
    raw: &[u8],
    default_auth: AssumedAuth,
    trust: &TrustContext,
    state: Option<(&MailGuardStateV1, &[u8; 16])>,
    message_id: Option<&str>,
) -> GuardVerdict {
    with_scoring_message(raw, default_auth, trust, |msg| {
        evaluate(msg, trust, state, message_id)
    })
}

impl EmlOptions {
    /// Index the contacts and authentication servers of these options.
    pub fn trust_context(&self) -> TrustContext {
        let mut trust = TrustContext::from_lists(&self.trusted_senders, &self.known_correspondents);
        for id in &self.trusted_authserv_ids {
            trust.add_trusted_authserv_id(id);
        }
        trust
    }
}

impl TrustContext {
    /// Extract recipients (`To` and `Cc`) from a raw Sent `.eml` message into this [`TrustContext`].
    pub fn add_sent_eml(&mut self, raw: &[u8]) {
        let Some(headers) = MessageParser::new().parse_headers(raw) else {
            return;
        };
        for list in [headers.to(), headers.cc()].into_iter().flatten() {
            for mailbox in list.mailboxes() {
                if let Some(address) = mailbox.address() {
                    match mailbox.name() {
                        Some(name) => self.add_correspondent(&format!("{name} <{address}>")),
                        None => self.add_correspondent(address),
                    }
                }
            }
        }
    }
}

/// Derive [`TransportAuth`] from topmost `Authentication-Results` and external `Received` trace hops.
/// Whoever wrote the topmost header is believed. Use [`parse_eml_with_context`] to name the server.
pub fn extract_transport_auth(raw: &[u8], from: &str, assumed: AssumedAuth) -> TransportAuth {
    auth_from_headers(&RawHeaders::read(raw), from, assumed, &TrustContext::new())
}

fn auth_from_headers(
    headers: &RawHeaders<'_>,
    from: &str,
    assumed: AssumedAuth,
    trust: &TrustContext,
) -> TransportAuth {
    let (helo_suspect, ptr_missing) = hop_reputation(headers);
    let Some(clauses) = receiving_auth_clauses(headers, trust) else {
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

    let mut dmarc_val: Option<&str> = None;
    for part in &clauses {
        if let Some(val) = part
            .strip_prefix("dmarc=")
            .and_then(|s| s.split_whitespace().next())
        {
            if val == "fail" {
                dmarc_val = Some("fail");
                break;
            }
            dmarc_val.get_or_insert(val);
        }
    }
    let dmarc = dmarc_val.unwrap_or("none");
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
    hop_reputation(&RawHeaders::read(raw))
}

fn hop_reputation(headers: &RawHeaders<'_>) -> (bool, bool) {
    for hop in headers.named("received").take(6) {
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

/// Keep source order for the trace fields. Unfold only the few headers
/// needed by policy, borrowing ordinary single-line values.
struct RawHeaders<'a>(Vec<(&'static str, Cow<'a, str>)>);

impl<'a> RawHeaders<'a> {
    fn read(raw: &'a [u8]) -> Self {
        const FIELDS: &[&str] = &[
            "received",
            "authentication-results",
            "mailing-list",
            "x-mailing-list",
            "list-post",
            "precedence",
            "auto-submitted",
            "x-auto-response-suppress",
            "return-path",
            "delivered-to",
            "x-original-to",
            "x-gmail-labels",
        ];
        let mut out = Self(Vec::new());
        let mut active = false;
        for raw_line in raw.split(|&b| b == b'\n') {
            let line = raw_line.strip_suffix(b"\r").unwrap_or(raw_line);
            if line.is_empty() {
                break;
            }
            if matches!(line.first(), Some(b' ' | b'\t')) {
                if active && let Some((_, value)) = out.0.last_mut() {
                    let buf = value.to_mut();
                    buf.push(' ');
                    buf.push_str(String::from_utf8_lossy(line).trim());
                }
                continue;
            }
            active = false;
            let Some(colon) = line.iter().position(|&b| b == b':') else {
                continue;
            };
            let name = line[..colon].trim_ascii();
            if let Some(&key) = FIELDS
                .iter()
                .find(|k| name.eq_ignore_ascii_case(k.as_bytes()))
            {
                active = true;
                let value = String::from_utf8_lossy(&line[colon + 1..]);
                let value = match value {
                    Cow::Borrowed(v) => Cow::Borrowed(v.trim()),
                    Cow::Owned(v) => Cow::Owned(v.trim().to_owned()),
                };
                out.0.push((key, value));
            }
        }
        out
    }

    fn named(&self, name: &'static str) -> impl Iterator<Item = &str> {
        self.0
            .iter()
            .filter_map(move |(key, v)| (*key == name).then_some(v.as_ref()))
    }
    fn first(&self, name: &'static str) -> Option<&str> {
        self.named(name).next()
    }
}

fn receiving_auth_clauses(headers: &RawHeaders<'_>, trust: &TrustContext) -> Option<Vec<String>> {
    let mut authserv: Option<String> = None;
    let mut external_hops = 0usize;
    let mut clauses = Vec::new();
    for &(key, ref value) in &headers.0 {
        if key == "received" {
            if authserv.is_some() {
                break;
            }
            let lower = value.to_ascii_lowercase();
            if extract_bracketed_ip(&lower).is_some_and(|ip| !is_internal_hop_ip(ip)) {
                external_hops += 1;
                if external_hops >= 2 {
                    break;
                }
            }
            continue;
        }
        if key != "authentication-results" {
            continue;
        }
        let cleaned = strip_header_comments(&value.to_ascii_lowercase());
        let mut parts = split_unquoted_semicolons(&cleaned);
        let server = parts.next().unwrap_or_default();
        // An optional RFC 8601 version number may follow the server name.
        let name = server
            .split_whitespace()
            .next()
            .unwrap_or_default()
            .trim_matches('"');
        if !trust.believes_authserv(name) {
            continue;
        }
        match &authserv {
            None => authserv = Some(name.to_owned()),
            // When trusted servers are explicitly named, accept all consecutive trusted headers
            // (e.g. split DKIM and DMARC milters under distinct trusted authserv-ids).
            Some(_) if trust.restricts_authserv() => {}
            Some(expected) if !expected.is_empty() && expected == name => {}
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

fn join_bodies<'a>(parts: impl Iterator<Item = Cow<'a, str>>) -> Option<Cow<'a, str>> {
    parts.reduce(|mut body, part| {
        let buf = body.to_mut();
        if !buf.is_empty() && !buf.ends_with('\n') {
            buf.push('\n');
        }
        buf.push_str(&part);
        body
    })
}

/// Lowercase `Content-ID`s that `html` refers to, collected in one zero-copy scan however many images there are.
fn cid_references(html: &str) -> HashSet<String> {
    let bytes = html.as_bytes();
    let mut out = HashSet::new();
    let mut i = 0;
    while i + 4 <= bytes.len() {
        let Some(rel) = bytes[i..bytes.len() - 3]
            .iter()
            .position(|&b| b == b'c' || b == b'C')
        else {
            break;
        };
        let at = i + rel;
        if !bytes[at..at + 4].eq_ignore_ascii_case(b"cid:") {
            i = at + 1;
            continue;
        }
        let start = at + 4;
        let rest = &html[start..];
        let end = rest
            .find(|c: char| c.is_whitespace() || matches!(c, '"' | '\'' | '<' | '>'))
            .unwrap_or(rest.len());
        let reference = rest[..end].to_ascii_lowercase();
        // In CSS the reference ends at a parenthesis or an encoded quote: `url(&quot;cid:a&quot;)`.
        let in_css = reference
            .split([')', '&'])
            .next()
            .unwrap_or(reference.as_str())
            .to_owned();
        for id in [reference, in_css] {
            if !id.is_empty() {
                if id.contains('%') {
                    out.insert(percent_decode(&id).to_ascii_lowercase());
                }
                out.insert(id);
            }
        }
        i = start + end;
    }
    out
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
    for val in RawHeaders::read(raw).named("x-gmail-labels") {
        let parsed = HeaderForm::Text.parse(val.as_bytes());
        let decoded = parsed.value().as_text().unwrap_or(val);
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

fn collect_files(folder: &Path, files: &mut Vec<std::path::PathBuf>) -> io::Result<()> {
    for entry in std::fs::read_dir(folder)? {
        let entry = entry?;
        let hidden = entry.file_name().to_string_lossy().starts_with('.');
        let kind = entry.file_type()?;
        if hidden {
            continue;
        } else if kind.is_dir() {
            collect_files(&entry.path(), files)?;
        } else if kind.is_file()
            && !matches!(
                entry.path().extension().and_then(|s| s.to_str()),
                Some("jsonl" | "json" | "md" | "bin" | "tsv" | "csv")
            )
        {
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
