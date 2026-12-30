//! High-level owned message & trust-context SDK for Rust, WASM/TypeScript, and Python callers.

use crate::html::{MailHtml, read_html};
use crate::identity::person_key;
use crate::links::{is_freemail_domain, parse_sender, registrable_domain};
use crate::online::MailGuardStateV1;
use crate::policy::evaluate;
use crate::skeleton::DomainLook;
use crate::types::{
    AttachmentMeta, CategoryAssessment, CorrespondentOracle, GuardMessage, GuardVerdict,
    TransportAuth,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// Owned attachment metadata for JSON / multi-language SDK inputs.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct OwnedAttachment {
    /// Attachment basename (e.g. `"invoice.pdf"`).
    #[serde(default)]
    pub filename: String,
    /// MIME content type (e.g. `"application/pdf"`).
    #[serde(default, alias = "type", alias = "contentType")]
    pub content_type: String,
    /// Decoded byte length.
    #[serde(default)]
    pub size: u64,
    /// True if referenced as an inline `cid:` raster image inside `html`.
    #[serde(default, alias = "isInlineCid")]
    pub is_inline_cid: bool,
    /// True if carried as an external cloud-storage attachment link.
    #[serde(default, alias = "isCloudLink")]
    pub is_cloud_link: bool,
}

/// Owned message input suitable for ergonomic Rust calls and JSON FFI (`TypeScript` / `Python`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MessageInput {
    /// `Subject` header.
    #[serde(default)]
    pub subject: String,
    /// Visible `From` header (`"Display Name <user@domain>"` or `"user@domain"`).
    #[serde(default, alias = "fromAddr")]
    pub from: String,
    /// Author `Reply-To` header entries.
    #[serde(default, alias = "replyTo")]
    pub reply_to: Vec<String>,
    /// Envelope `MAIL FROM` / `Return-Path` address.
    #[serde(default, alias = "mailFrom")]
    pub mail_from: Option<String>,
    /// Envelope recipient (`RCPT TO` / `Delivered-To`).
    #[serde(default, alias = "rcptTo")]
    pub rcpt_to: Option<String>,
    /// Plain-text body.
    #[serde(default)]
    pub text: String,
    /// Raw HTML body (`None` if plain-text only).
    #[serde(default, alias = "rawHtml")]
    pub html: Option<String>,
    /// Whether the body is present (`true` by default).
    #[serde(default = "default_true", alias = "bodyPresent")]
    pub body_present: bool,
    /// Attachment metadata list.
    #[serde(default)]
    pub attachments: Vec<OwnedAttachment>,
    /// True when `List-Unsubscribe` or `List-Id` headers are present.
    #[serde(default, alias = "hasListHeaders")]
    pub has_list_headers: bool,
    /// True when `List-Id`, `Mailing-List`, or `X-Mailing-List` headers are present.
    #[serde(default, alias = "hasListId")]
    pub has_list_id: bool,
    /// True when `List-Post` (not `NO`) or `Precedence: list` headers are present.
    #[serde(default, alias = "hasListPost")]
    pub has_list_post: bool,
    /// True when `List-Unsubscribe` header is present.
    #[serde(default, alias = "hasListUnsubscribe")]
    pub has_list_unsubscribe: bool,
    /// True when `Auto-Submitted` (not `no`) or `Precedence: bulk` headers are present.
    #[serde(default, alias = "isAutoSubmitted")]
    pub is_auto_submitted: bool,
    /// True when `In-Reply-To` or `References` headers are present.
    #[serde(default, alias = "hasThreadHeaders")]
    pub has_thread_headers: bool,
    /// True when structured headers mark the sender as an automated or delegated AI agent.
    #[serde(default, alias = "isAiOrigin")]
    pub is_ai_origin: bool,
    /// Shorthand authentication flag when full `auth` is omitted:
    /// - `Some(true)` sets `author_pass = Some(true), dmarc_pass = Some(true)`;
    /// - `Some(false)` sets `author_pass = Some(false), dmarc_pass = Some(false)`;
    /// - `None` defers to `auth` (which defaults conservatively to unproven `None`).
    #[serde(default, alias = "senderVerified")]
    pub sender_verified: Option<bool>,
    /// Full transport & edge reputation facts (overrides `sender_verified` when explicitly set).
    #[serde(default)]
    pub auth: Option<TransportAuth>,
    /// User-configured trusted sender addresses (`"friend@example.com"`) or non-freemail domains
    /// (`"mybank.com"`). Domain entries on public freemail providers (`gmail.com`, etc.) are
    /// ignored automatically to prevent broad spoofing bypasses.
    #[serde(default, alias = "trustedSenders")]
    pub trusted_senders: Vec<String>,
    /// Prior recipients / correspondents (`"Alice Chen <alice@partner.org>"` or `"bob@acme.com"`),
    /// enabling both BEC cousin/homograph domain detection and display-name impersonation checks.
    #[serde(default, alias = "knownCorrespondents")]
    pub known_correspondents: Vec<String>,
}

fn default_true() -> bool {
    true
}

impl Default for MessageInput {
    fn default() -> Self {
        Self {
            subject: String::new(),
            from: String::new(),
            reply_to: Vec::new(),
            mail_from: None,
            rcpt_to: None,
            text: String::new(),
            html: None,
            body_present: true,
            attachments: Vec::new(),
            has_list_headers: false,
            has_list_id: false,
            has_list_post: false,
            has_list_unsubscribe: false,
            is_auto_submitted: false,
            has_thread_headers: false,
            is_ai_origin: false,
            sender_verified: None,
            auth: None,
            trusted_senders: Vec::new(),
            known_correspondents: Vec::new(),
        }
    }
}

impl MessageInput {
    /// Resolve effective [`TransportAuth`] combining `auth` and shorthand `sender_verified`.
    pub fn resolved_auth(&self) -> TransportAuth {
        if let Some(auth) = self.auth {
            return auth;
        }
        match self.sender_verified {
            Some(true) => TransportAuth {
                dmarc_pass: Some(true),
                author_pass: Some(true),
                ..TransportAuth::default()
            },
            Some(false) => TransportAuth {
                dmarc_pass: Some(false),
                author_pass: Some(false),
                ..TransportAuth::default()
            },
            None => TransportAuth::default(),
        }
    }

    /// Build a [`TrustContext`] from `trusted_senders` and `known_correspondents`.
    pub fn build_trust_context(&self) -> TrustContext {
        TrustContext::from_lists(&self.trusted_senders, &self.known_correspondents)
    }

    /// Evaluate with borrowed slices inside `f`.
    pub fn with_guard_message<R>(&self, f: impl FnOnce(&GuardMessage<'_>) -> R) -> R {
        let reply_refs: Vec<&str> = self.reply_to.iter().map(String::as_str).collect();
        let att_meta: Vec<AttachmentMeta<'_>> = self
            .attachments
            .iter()
            .map(|a| AttachmentMeta {
                filename: &a.filename,
                content_type: &a.content_type,
                size: a.size,
                is_inline_cid: a.is_inline_cid,
                is_cloud_link: a.is_cloud_link,
            })
            .collect();
        let msg = GuardMessage {
            subject: &self.subject,
            from: &self.from,
            reply_to: &reply_refs,
            mail_from: self.mail_from.as_deref(),
            rcpt_to: self.rcpt_to.as_deref(),
            text: &self.text,
            raw_html: self.html.as_deref(),
            body_present: self.body_present,
            attachments: &att_meta,
            has_list_headers: self.has_list_headers
                || self.has_list_id
                || self.has_list_unsubscribe,
            has_list_id: self.has_list_id,
            has_list_post: self.has_list_post,
            has_list_unsubscribe: self.has_list_unsubscribe,
            is_auto_submitted: self.is_auto_submitted,
            has_thread_headers: self.has_thread_headers,
            is_ai_origin: self.is_ai_origin,
            auth: self.resolved_auth(),
        };
        f(&msg)
    }
}

/// Ready-to-use [`CorrespondentOracle`] populated from trusted sender lists and prior sent mail.
#[derive(Clone, Debug, Default)]
pub struct TrustContext {
    trusted_addresses: BTreeSet<String>,
    trusted_domains: BTreeSet<String>,
    correspondent_addresses: BTreeSet<String>,
    correspondent_domains: BTreeSet<String>,
    domain_looks: Vec<(String, DomainLook)>,
    people: BTreeMap<String, Vec<String>>,
}

impl TrustContext {
    /// Create an empty trust context.
    pub fn new() -> Self {
        Self::default()
    }

    /// Prepare the address and domain indices once for a batch of messages.
    pub fn from_lists(trusted: &[String], known: &[String]) -> Self {
        let mut ctx = Self::new();
        for entry in trusted {
            ctx.add_trusted_sender(entry);
        }
        for entry in known {
            ctx.add_correspondent(entry);
        }
        ctx
    }

    /// Score with the pre-built contact lists, ignoring per-message lists.
    pub fn score(&self, input: &MessageInput) -> GuardVerdict {
        input.with_guard_message(|msg| evaluate(msg, self, None, None))
    }

    /// Add a trusted sender (`"alice@partner.org"` or non-freemail domain `"partner.org"`).
    pub fn add_trusted_sender(&mut self, raw: &str) {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return;
        }
        if trimmed.contains('@') {
            let parsed = parse_sender(trimmed);
            if !parsed.address.is_empty() {
                if let Some(key) = person_key(&parsed.display_name) {
                    self.insert_person(key, parsed.address.clone());
                }
                self.trusted_addresses.insert(parsed.address);
            }
            if !parsed.registrable.is_empty() && !is_freemail_domain(&parsed.registrable) {
                self.insert_correspondent_domain(parsed.registrable);
            }
        } else {
            let dom = trimmed.trim_start_matches('.').to_ascii_lowercase();
            let reg = registrable_domain(&dom);
            if !dom.is_empty() && !reg.is_empty() && !is_freemail_domain(&reg) {
                self.trusted_domains.insert(dom);
                self.insert_correspondent_domain(reg);
            }
        }
    }

    /// Add a previous correspondent (`"Bob Lin <bob@acme.example>"` or `"bob@acme.example"`).
    pub fn add_correspondent(&mut self, raw: &str) {
        let parsed = parse_sender(raw);
        if !parsed.address.is_empty() {
            if let Some(key) = person_key(&parsed.display_name) {
                self.insert_person(key, parsed.address.clone());
            }
            self.correspondent_addresses.insert(parsed.address);
        }
        if !parsed.registrable.is_empty() {
            self.insert_correspondent_domain(parsed.registrable);
        }
    }

    fn insert_person(&mut self, key: String, address: String) {
        let list = self.people.entry(key).or_default();
        if !list.contains(&address) {
            list.push(address);
        }
    }

    fn insert_correspondent_domain(&mut self, registrable: String) {
        if !is_freemail_domain(&registrable)
            && self.correspondent_domains.insert(registrable.clone())
        {
            let look = DomainLook::new(&registrable);
            self.domain_looks.push((registrable, look));
        }
    }

    fn matches_trusted_domain(&self, normalized_addr: &str) -> bool {
        let Some((_, domain)) = normalized_addr.rsplit_once('@') else {
            return false;
        };
        !self.trusted_domains.is_empty()
            && std::iter::successors(Some(domain), |name| {
                name.split_once('.').map(|(_, suffix)| suffix)
            })
            .any(|name| self.trusted_domains.contains(name))
    }
}

impl CorrespondentOracle for TrustContext {
    fn is_trusted_contact(&self, normalized_addr: &str) -> bool {
        self.trusted_addresses.contains(normalized_addr)
            || self.matches_trusted_domain(normalized_addr)
    }

    fn is_previous_correspondent(&self, normalized_addr: &str) -> bool {
        self.correspondent_addresses.contains(normalized_addr)
    }

    fn find_lookalike_correspondent_domain(&self, sender_reg_domain: &str) -> Option<String> {
        if sender_reg_domain.is_empty()
            || self.correspondent_domains.contains(sender_reg_domain)
            || is_freemail_domain(sender_reg_domain)
        {
            return None;
        }
        let sender_look = DomainLook::new(sender_reg_domain);
        for (known_dom, known_look) in &self.domain_looks {
            if sender_look.imitates(known_look) {
                return Some(known_dom.clone());
            }
        }
        None
    }

    fn addresses_of_person(&self, key: &str) -> Vec<String> {
        self.people.get(key).cloned().unwrap_or_default()
    }
}

/// Evaluate a structured [`MessageInput`] statelessly.
pub fn score(input: &MessageInput) -> GuardVerdict {
    input.build_trust_context().score(input)
}

/// Return the 6-way Gmail-style inbox category assessment for `input`.
pub fn classify_category(input: &MessageInput) -> CategoryAssessment {
    let trust = input.build_trust_context();
    input.with_guard_message(|msg| crate::category::classify(msg, &trust))
}

/// Evaluate a structured [`MessageInput`] with a per-mailbox CRDT [`MailGuardStateV1`].
pub fn score_with_state(
    input: &MessageInput,
    state: &MailGuardStateV1,
    salt: &[u8; 16],
    message_id: Option<&str>,
) -> GuardVerdict {
    let trust = input.build_trust_context();
    input.with_guard_message(|msg| evaluate(msg, &trust, Some((state, salt)), message_id))
}

/// Sanitize raw email HTML and return safe markup, visible text, link count, and blocked image count.
pub fn sanitize_html(raw_html: &str, allow_remote_images: bool) -> MailHtml {
    read_html(raw_html, || allow_remote_images, |_| None)
}
