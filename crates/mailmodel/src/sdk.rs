//! High-level owned message & trust-context SDK for Rust, WASM/TypeScript, and Python callers.

use crate::html::{MailHtml, read_html};
use crate::identity::person_key;
use crate::links::{
    clean_host, is_bare_public_suffix, is_freemail_domain, parse_sender, registrable_domain,
};
use crate::online::MailGuardStateV1;
use crate::policy::evaluate;
use crate::skeleton::{
    DomainLook, has_bait_affix, is_misspelled, primary_domain_label, visit_bait_bases,
    visual_skeleton,
};
use crate::types::{
    AttachmentMeta, CategoryAssessment, CorrespondentOracle, GuardMessage, GuardVerdict,
    TransportAuth,
};
use serde::{Deserialize, Deserializer, Serialize};
use std::collections::{HashMap, HashSet};
use std::sync::{
    OnceLock,
    atomic::{AtomicUsize, Ordering},
};

/// Owned attachment metadata for JSON / multi-language SDK inputs.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct OwnedAttachment {
    /// Attachment basename (e.g. `"invoice.pdf"`).
    #[serde(default, deserialize_with = "null_default")]
    pub filename: String,
    /// MIME content type (e.g. `"application/pdf"`).
    #[serde(
        default,
        deserialize_with = "null_default",
        alias = "type",
        alias = "contentType"
    )]
    pub content_type: String,
    /// Decoded byte length.
    #[serde(default, deserialize_with = "null_default")]
    pub size: u64,
    /// True if referenced as an inline `cid:` raster image inside `html`.
    #[serde(default, deserialize_with = "null_default", alias = "isInlineCid")]
    pub is_inline_cid: bool,
    /// True if carried as an external cloud-storage attachment link.
    #[serde(default, deserialize_with = "null_default", alias = "isCloudLink")]
    pub is_cloud_link: bool,
}

/// Owned message input suitable for ergonomic Rust calls and JSON FFI (`TypeScript` / `Python`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MessageInput {
    /// `Subject` header.
    #[serde(default, deserialize_with = "null_default")]
    pub subject: String,
    /// Visible `From` header (`"Display Name <user@domain>"` or `"user@domain"`).
    #[serde(default, deserialize_with = "null_default", alias = "fromAddr")]
    pub from: String,
    /// Author `Reply-To` header entries.
    #[serde(default, deserialize_with = "null_default", alias = "replyTo")]
    pub reply_to: Vec<String>,
    /// Envelope `MAIL FROM` / `Return-Path` address.
    #[serde(default, alias = "mailFrom")]
    pub mail_from: Option<String>,
    /// Envelope recipient (`RCPT TO` / `Delivered-To`).
    #[serde(default, alias = "rcptTo")]
    pub rcpt_to: Option<String>,
    /// Plain-text body.
    #[serde(default, deserialize_with = "null_default")]
    pub text: String,
    /// Raw HTML body (`None` if plain-text only).
    #[serde(default, alias = "rawHtml")]
    pub html: Option<String>,
    /// Whether the body is present (`true` by default).
    #[serde(
        default = "default_true",
        deserialize_with = "null_is_true",
        alias = "bodyPresent"
    )]
    pub body_present: bool,
    /// Attachment metadata list.
    #[serde(default, deserialize_with = "null_default")]
    pub attachments: Vec<OwnedAttachment>,
    /// True when `List-Unsubscribe` or `List-Id` headers are present.
    #[serde(default, deserialize_with = "null_default", alias = "hasListHeaders")]
    pub has_list_headers: bool,
    /// True when `List-Id`, `Mailing-List`, or `X-Mailing-List` headers are present.
    #[serde(default, deserialize_with = "null_default", alias = "hasListId")]
    pub has_list_id: bool,
    /// True when `List-Post` (not `NO`) or `Precedence: list` headers are present.
    #[serde(default, deserialize_with = "null_default", alias = "hasListPost")]
    pub has_list_post: bool,
    /// True when `List-Unsubscribe` header is present.
    #[serde(
        default,
        deserialize_with = "null_default",
        alias = "hasListUnsubscribe"
    )]
    pub has_list_unsubscribe: bool,
    /// True when `Auto-Submitted` (not `no`) or `Precedence: bulk` headers are present.
    #[serde(default, deserialize_with = "null_default", alias = "isAutoSubmitted")]
    pub is_auto_submitted: bool,
    /// True when `In-Reply-To` or `References` headers are present.
    #[serde(default, deserialize_with = "null_default", alias = "hasThreadHeaders")]
    pub has_thread_headers: bool,
    /// True when structured headers mark the sender as an automated or delegated AI agent.
    #[serde(default, deserialize_with = "null_default", alias = "isAiOrigin")]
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
    #[serde(default, deserialize_with = "null_default", alias = "trustedSenders")]
    pub trusted_senders: Vec<String>,
    /// Prior recipients / correspondents (`"Alice Chen <alice@partner.org>"` or `"bob@acme.com"`),
    /// enabling both BEC cousin/homograph domain detection and display-name impersonation checks.
    #[serde(
        default,
        deserialize_with = "null_default",
        alias = "knownCorrespondents"
    )]
    pub known_correspondents: Vec<String>,
}

fn default_true() -> bool {
    true
}

/// Read `null` like a missing field. Hosts pass it for a header or body that a message lacks.
pub(crate) fn null_default<'de, D, T>(from: D) -> Result<T, D::Error>
where
    D: Deserializer<'de>,
    T: Default + Deserialize<'de>,
{
    Ok(Option::<T>::deserialize(from)?.unwrap_or_default())
}

fn null_is_true<'de, D: Deserializer<'de>>(from: D) -> Result<bool, D::Error> {
    Ok(Option::<bool>::deserialize(from)?.unwrap_or(true))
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

#[derive(Clone, Debug, Default)]
struct LookalikeIndex {
    looks: Vec<DomainLook>,
    skeleton_index: HashMap<String, Vec<usize>>,
    label_index: HashMap<String, Vec<usize>>,
    prefix_buckets: HashMap<(usize, [u8; 2]), Vec<usize>>,
    suffix_buckets: HashMap<(usize, [u8; 2]), Vec<usize>>,
}

impl LookalikeIndex {
    fn build(domains: &[String]) -> Self {
        let mut idx_map = Self {
            looks: Vec::with_capacity(domains.len()),
            skeleton_index: HashMap::with_capacity(domains.len()),
            label_index: HashMap::with_capacity(domains.len()),
            prefix_buckets: HashMap::with_capacity(domains.len()),
            suffix_buckets: HashMap::with_capacity(domains.len()),
        };
        for (idx, reg) in domains.iter().enumerate() {
            let look = DomainLook::new(reg);
            let name = look.name().to_owned();
            if look.skeleton().len() >= 4 {
                idx_map
                    .skeleton_index
                    .entry(look.skeleton().to_owned())
                    .or_default()
                    .push(idx);
            }
            if name.len() >= 4 {
                idx_map
                    .label_index
                    .entry(name.clone())
                    .or_default()
                    .push(idx);
            }
            let nb = name.as_bytes();
            if nb.len() >= 5 {
                idx_map
                    .prefix_buckets
                    .entry((nb.len(), [nb[0], nb[1]]))
                    .or_default()
                    .push(idx);
                idx_map
                    .suffix_buckets
                    .entry((nb.len(), [nb[nb.len() - 2], nb[nb.len() - 1]]))
                    .or_default()
                    .push(idx);
            }
            idx_map.looks.push(look);
        }
        idx_map
    }
}

/// Ready-to-use [`CorrespondentOracle`] populated from trusted sender lists and prior sent mail.
#[derive(Debug, Default)]
pub struct TrustContext {
    trusted_addresses: HashSet<String>,
    trusted_domains: HashSet<String>,
    correspondent_addresses: HashSet<String>,
    correspondent_domains: HashSet<String>,
    correspondent_domain_list: Vec<String>,
    lookups: AtomicUsize,
    lookalike_index: OnceLock<LookalikeIndex>,
    people: HashMap<String, Vec<String>>,
    authserv_ids: HashSet<String>,
    restrict_authserv: bool,
}

impl Clone for TrustContext {
    fn clone(&self) -> Self {
        Self {
            trusted_addresses: self.trusted_addresses.clone(),
            trusted_domains: self.trusted_domains.clone(),
            correspondent_addresses: self.correspondent_addresses.clone(),
            correspondent_domains: self.correspondent_domains.clone(),
            correspondent_domain_list: self.correspondent_domain_list.clone(),
            lookups: AtomicUsize::new(0),
            lookalike_index: OnceLock::new(),
            people: self.people.clone(),
            authserv_ids: self.authserv_ids.clone(),
            restrict_authserv: self.restrict_authserv,
        }
    }
}

impl TrustContext {
    /// Create an empty trust context.
    pub fn new() -> Self {
        Self::default()
    }

    /// Prepare the address and domain indices once for a batch of messages.
    pub fn from_lists(trusted: &[String], known: &[String]) -> Self {
        let mut ctx = Self {
            trusted_addresses: HashSet::with_capacity(trusted.len()),
            trusted_domains: HashSet::new(),
            correspondent_addresses: HashSet::with_capacity(known.len()),
            correspondent_domains: HashSet::with_capacity(trusted.len() + known.len()),
            correspondent_domain_list: Vec::with_capacity(trusted.len() + known.len()),
            lookups: AtomicUsize::new(0),
            lookalike_index: OnceLock::new(),
            people: HashMap::new(),
            authserv_ids: HashSet::new(),
            restrict_authserv: false,
        };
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

    /// Classify into one of the 6 Gmail-style inbox categories using the pre-built contact lists.
    pub fn classify_category(&self, input: &MessageInput) -> CategoryAssessment {
        input.with_guard_message(|msg| crate::category::classify(msg, self))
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
            let Some(dom) = clean_host(trimmed.trim_start_matches('.')) else {
                return;
            };
            let reg = registrable_domain(&dom);
            if !is_bare_public_suffix(&dom)
                && !is_bare_public_suffix(&reg)
                && !is_freemail_domain(&reg)
            {
                self.trusted_domains.insert(dom);
                self.insert_correspondent_domain(reg);
            }
        }
    }

    /// Name a receiving server whose `Authentication-Results` headers may be believed (`"mx.example.com"`).
    /// Once called (even with a blank entry, failing closed), `.eml` parsing ignores headers under any
    /// other server name as forged.
    pub fn add_trusted_authserv_id(&mut self, id: &str) {
        self.restrict_authserv = true;
        let id = id.trim().trim_matches('"').to_ascii_lowercase();
        if !id.is_empty() {
            self.authserv_ids.insert(id);
        }
    }

    #[cfg(feature = "eml")]
    pub(crate) fn restricts_authserv(&self) -> bool {
        self.restrict_authserv
    }

    #[cfg(feature = "eml")]
    pub(crate) fn believes_authserv(&self, lowercase_id: &str) -> bool {
        if !self.restrict_authserv {
            true
        } else {
            !lowercase_id.is_empty() && self.authserv_ids.contains(lowercase_id)
        }
    }

    /// Add a previous correspondent (`"Bob Lin <bob@acme.example>"` or `"bob@acme.example"`).
    pub fn add_correspondent(&mut self, raw: &str) {
        let trimmed = raw.trim();
        // Fast path for bare `user@domain` entries (no display name, no angle brackets).
        if !trimmed.contains('<') && !trimmed.contains(char::is_whitespace) {
            if let Some(addr) = crate::links::normalize_email_address(trimmed) {
                let reg = addr
                    .rsplit_once('@')
                    .map(|(_, d)| crate::links::registrable_domain_lower(d).into_owned())
                    .unwrap_or_default();
                self.correspondent_addresses.insert(addr);
                if !reg.is_empty() {
                    self.insert_correspondent_domain(reg);
                }
            }
            return;
        }
        let parsed = parse_sender(trimmed);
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
            self.correspondent_domain_list.push(registrable);
            self.lookalike_index = OnceLock::new();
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
            || self.correspondent_domain_list.is_empty()
            || self.correspondent_domains.contains(sender_reg_domain)
            || is_freemail_domain(sender_reg_domain)
        {
            return None;
        }
        let sender_look = DomainLook::new(sender_reg_domain);
        if sender_look.is_genuine() {
            return None;
        }
        let name = sender_look.name();
        let skel = sender_look.skeleton();

        // Single-shot callers (e.g. stateless `score()` with a contact list) avoid allocating the
        // O(1) index; reused contexts (`Scorer`, batch `TrustContext`) build it lazily on call #2.
        let use_index = self.lookalike_index.get().is_some()
            || (self.correspondent_domain_list.len() >= 16
                && self.lookups.fetch_add(1, Ordering::Relaxed) >= 1);
        if !use_index {
            let nb = name.as_bytes();
            for known_dom in &self.correspondent_domain_list {
                let real = primary_domain_label(known_dom);
                if real.len() < 4 || name == real {
                    continue;
                }
                if (nb.len() >= 4
                    && real.len() >= 5
                    && nb.len().abs_diff(real.len()) <= 1
                    && is_misspelled(nb, real.as_bytes()))
                    || has_bait_affix(name, real)
                    || (skel.len() >= 4
                        && (real.len() >= skel.len() || !real.is_ascii() || real.contains("xn--"))
                        && visual_skeleton(real) == skel)
                {
                    return Some(known_dom.clone());
                }
            }
            return None;
        }

        let index = self
            .lookalike_index
            .get_or_init(|| LookalikeIndex::build(&self.correspondent_domain_list));
        let mut best: Option<usize> = None;
        let mut consider = |idx: usize| {
            if best.is_some_and(|b| idx >= b) {
                return;
            }
            if sender_look.imitates(&index.looks[idx]) {
                best = Some(idx);
            }
        };
        if skel.len() >= 4
            && let Some(bucket) = index.skeleton_index.get(skel)
        {
            for &idx in bucket {
                consider(idx);
            }
        }
        visit_bait_bases(name, |base| {
            if let Some(bucket) = index.label_index.get(base) {
                for &idx in bucket {
                    consider(idx);
                }
            }
        });
        let nb = name.as_bytes();
        if nb.len() >= 4 {
            let p2 = [nb[0], nb[1]];
            let s2 = [nb[nb.len() - 2], nb[nb.len() - 1]];
            for target_len in nb.len().saturating_sub(1).max(5)..=nb.len() + 1 {
                if let Some(bucket) = index.prefix_buckets.get(&(target_len, p2)) {
                    for &idx in bucket {
                        consider(idx);
                    }
                }
                if let Some(bucket) = index.suffix_buckets.get(&(target_len, s2)) {
                    for &idx in bucket {
                        consider(idx);
                    }
                }
            }
        }
        best.map(|idx| self.correspondent_domain_list[idx].clone())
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
