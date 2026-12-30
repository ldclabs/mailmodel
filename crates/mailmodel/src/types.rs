//! Core input/output contracts, structured localized reason codes, and zeroize semantics.

use serde::{Deserialize, Serialize};
use zeroize::Zeroize;

/// Current schema version of [`GuardVerdict`].
pub const VERDICT_VERSION: u8 = 1;

/// Monotonic revision of the deterministic rule & statistical policy engine.
pub const ENGINE_REV: u16 = 9;

/// Origin transport class of a message.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MessageSource {
    /// External internet message delivered over SMTP.
    #[default]
    SmtpInbound,
    /// Native in-network message authenticated by platform identity or internal directory.
    #[serde(alias = "dmsg_internal")]
    InternalAuthenticated,
    /// Cross-provider end-to-end signed/encrypted message (e.g. `PQMail/1`, S/MIME, PGP).
    #[serde(alias = "pqmail_external")]
    EndToEndSigned,
    /// Migrated legacy archive message.
    #[serde(alias = "legacy_letter")]
    LegacyArchive,
}

/// Cryptographic and SMTP edge authentication facts verified by the receiving mail server or client.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TransportAuth {
    /// Transport channel that delivered the message.
    #[serde(default, deserialize_with = "crate::sdk::null_default")]
    pub source: MessageSource,
    /// Strict DMARC alignment result computed by the receiving MX (`None` when absent or internal).
    /// `Some(true)` alone proves the author domain: DMARC passes only for the domain in `From`.
    #[serde(default, alias = "dmarcPass")]
    pub dmarc_pass: Option<bool>,
    /// Author domain authentication (`dmarc_pass` or `dmarc=none` with aligned DKIM/SPF). `Some(false)`
    /// overrides a passing `dmarc_pass`.
    #[serde(default, alias = "authorPass")]
    pub author_pass: Option<bool>,
    /// Cryptographic message signature verification status (for `InternalAuthenticated` / `EndToEndSigned`).
    #[serde(
        default,
        deserialize_with = "crate::sdk::null_default",
        alias = "cryptoSignatureVerified"
    )]
    pub crypto_signature_verified: bool,
    /// Outer RFC 5322 `From` differs from signed inner envelope `From`.
    #[serde(
        default,
        deserialize_with = "crate::sdk::null_default",
        alias = "outerFromMismatch"
    )]
    pub outer_from_mismatch: bool,
    /// Surreptitious re-encryption or unauthorized forwarding detected.
    #[serde(
        default,
        deserialize_with = "crate::sdk::null_default",
        alias = "resealedForward"
    )]
    pub resealed_forward: bool,
    /// Optional real-time IP DNSBL hit count reported by the receiving MX (0 when absent).
    #[serde(
        default,
        deserialize_with = "crate::sdk::null_default",
        alias = "mxDnsblHits",
        alias = "dnsbl_hits",
        alias = "dnsblHits"
    )]
    pub mx_dnsbl_hits: u8,
    /// Optional real-time domain/URI blocklist (DBL/SURBL) hit count reported by the receiving MX.
    #[serde(
        default,
        deserialize_with = "crate::sdk::null_default",
        alias = "mxUriDnsblHits",
        alias = "uri_dnsbl_hits",
        alias = "uriDnsblHits"
    )]
    pub mx_uri_dnsbl_hits: u8,
    /// Optional sender or primary link domain age in days (`< 14` = newly registered domain).
    #[serde(default, alias = "domainAgeDays")]
    pub domain_age_days: Option<u16>,
    /// True when the receiving MX observed missing/unverified reverse DNS (`PTR`).
    #[serde(
        default,
        deserialize_with = "crate::sdk::null_default",
        alias = "ptrMissing"
    )]
    pub ptr_missing: bool,
    /// True when the sending MTA greeted with an IP literal, `localhost`, or single-label `HELO`.
    #[serde(
        default,
        deserialize_with = "crate::sdk::null_default",
        alias = "heloSuspect"
    )]
    pub helo_suspect: bool,
}

impl TransportAuth {
    /// True if the visible author is proven, not only claimed.
    pub fn proves_author(&self) -> bool {
        match self.source {
            MessageSource::InternalAuthenticated | MessageSource::EndToEndSigned => {
                self.crypto_signature_verified
                    && !self.outer_from_mismatch
                    && !self.resealed_forward
            }
            MessageSource::SmtpInbound => self.passes_author_checks(),
            MessageSource::LegacyArchive => true,
        }
    }

    /// True if the receiving server found the author domain genuine, and nothing it reports denies that.
    pub(crate) fn passes_author_checks(&self) -> bool {
        let results = [self.dmarc_pass, self.author_pass];
        results.contains(&Some(true)) && !results.contains(&Some(false))
    }
}

/// Borrowed metadata for one attachment (never inspects raw attachment content bytes).
#[derive(Clone, Copy, Debug)]
pub struct AttachmentMeta<'a> {
    /// Sanitized attachment basename.
    pub filename: &'a str,
    /// Declared or sniffed MIME content type.
    pub content_type: &'a str,
    /// Plaintext byte length.
    pub size: u64,
    /// True if referenced as an inline `cid:` raster image part inside the HTML body.
    pub is_inline_cid: bool,
    /// True if delivered as an external encrypted cloud-attachment link.
    pub is_cloud_link: bool,
}

/// Borrowed fields of one message for zero-copy evaluation.
#[derive(Clone, Copy, Debug)]
pub struct GuardMessage<'a> {
    /// Subject header.
    pub subject: &'a str,
    /// Visible `From` header (`Display Name <user@domain>` or `user@domain`).
    pub from: &'a str,
    /// Author `Reply-To` addresses.
    pub reply_to: &'a [&'a str],
    /// Envelope `MAIL FROM` / `Return-Path`, if external.
    pub mail_from: Option<&'a str>,
    /// Receiving address (`RCPT TO`, handle, privacy alias, or custom-domain address).
    pub rcpt_to: Option<&'a str>,
    /// Plain-text body.
    pub text: &'a str,
    /// HTML body as received (`None` if plain-text only or body not cached).
    pub raw_html: Option<&'a str>,
    /// Whether the full body was present during this evaluation (`false` for header-only pass).
    pub body_present: bool,
    /// Attachment metadata list.
    pub attachments: &'a [AttachmentMeta<'a>],
    /// True when MIME headers include `List-Unsubscribe` or `List-Id`.
    pub has_list_headers: bool,
    /// True when MIME headers include `List-Id`, `Mailing-List`, or `X-Mailing-List`.
    pub has_list_id: bool,
    /// True when MIME headers include `List-Post` (other than `NO`) or `Precedence: list`.
    pub has_list_post: bool,
    /// True when MIME headers include `List-Unsubscribe`.
    pub has_list_unsubscribe: bool,
    /// True when MIME headers mark the message as `Auto-Submitted` (other than `no`) or `Precedence: bulk`.
    pub is_auto_submitted: bool,
    /// True when MIME headers include `In-Reply-To` or `References` thread context.
    pub has_thread_headers: bool,
    /// True when structured headers mark the sender as an automated or delegated AI agent.
    pub is_ai_origin: bool,
    /// Verified transport & cryptographic authentication facts.
    pub auth: TransportAuth,
}

impl<'a> Default for GuardMessage<'a> {
    fn default() -> Self {
        Self {
            subject: "",
            from: "",
            reply_to: &[],
            mail_from: None,
            rcpt_to: None,
            text: "",
            raw_html: None,
            body_present: true,
            attachments: &[],
            has_list_headers: false,
            has_list_id: false,
            has_list_post: false,
            has_list_unsubscribe: false,
            is_auto_submitted: false,
            has_thread_headers: false,
            is_ai_origin: false,
            auth: TransportAuth::default(),
        }
    }
}

/// Read-only lookup against the recipient's trusted contacts and prior sent-mail graph.
pub trait CorrespondentOracle {
    /// True if `normalized_addr` is in the user's contacts or explicit allowlist.
    fn is_trusted_contact(&self, normalized_addr: &str) -> bool;

    /// True if the user has previously sent or replied to `normalized_addr`.
    fn is_previous_correspondent(&self, normalized_addr: &str) -> bool;

    /// If `sender_reg_domain` visually or structurally mimics a known contact/correspondent domain
    /// (without being equal to any known contact/correspondent domain), returns the mimicked domain.
    fn find_lookalike_correspondent_domain(&self, sender_reg_domain: &str) -> Option<String>;

    /// The addresses that known people of this name write from, given its [`crate::person_key`].
    fn addresses_of_person(&self, _person_key: &str) -> Vec<String> {
        Vec::new()
    }
}

/// Empty oracle used when no contacts or sent history exist.
#[derive(Clone, Copy, Debug, Default)]
pub struct EmptyOracle;

impl CorrespondentOracle for EmptyOracle {
    fn is_trusted_contact(&self, _normalized_addr: &str) -> bool {
        false
    }

    fn is_previous_correspondent(&self, _normalized_addr: &str) -> bool {
        false
    }

    fn find_lookalike_correspondent_domain(&self, _sender_reg_domain: &str) -> Option<String> {
        None
    }
}

/// Severity level for phishing or spam assessments.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum RiskLevel {
    /// No meaningful risk detected.
    #[default]
    None,
    /// Minor informational signal (does not show intrusive banners).
    Low,
    /// Suspicious indicators requiring user caution (hides contact nickname, blocks auto remote images).
    Medium,
    /// High-confidence phishing, malware attachment, or BEC impersonation.
    High,
}

/// Pure enum reason code safe for telemetry and AI Agent MCP disclosure
/// (contains zero substrings copied from human message prose).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GuardReasonCode {
    /// Anchor visible text (or `<img alt>`) names domain A while `href` resolves to domain B.
    LinkTextMismatch,
    /// Link points directly to a bare IPv4, integer/hex IP, or IPv6 literal.
    LinkIpAddress,
    /// Link host uses Punycode (`xn--`) IDN lookalike labels.
    LinkPunycode,
    /// Link authority hides real host behind `user@host` userinfo syntax.
    LinkUserinfoSpoof,
    /// Link uses a URL shortener combined with credential/urgency lures.
    LinkShortenerToLogin,
    /// Link points to a free static/cloud hosting tenant on a login/verify path.
    LinkFreeHostLogin,
    /// Link opens a web page in online file storage, which hides who published it.
    LinkStoredPage,
    /// External link domain visually mimics the sender's or a protected brand's domain.
    LinkResemblesTarget,
    /// Sender domain is a visual homograph, typosquat, or `-billing`/`-security` cousin of a known contact.
    LookalikeCorrespondentDomain,
    /// Display name or domain impersonates a well-known brand without matching official domain ownership.
    BrandImpersonation,
    /// Display name embeds a different email address than the actual sender address.
    AddressInDisplayName,
    /// The sender uses the name of a known person who writes from another address.
    KnownNameOtherAddress,
    /// A stranger claims to run the reader's mailbox or domain.
    PosesAsMailProvider,
    /// A sender whose identity is in doubt asks for money, gift cards or new bank details.
    PaymentRequest,
    /// A link carries the reader's address in its fragment, which only the page's own script can read.
    LinkCarriesReaderAddress,
    /// `Reply-To` diverts replies to an unrelated free mailbox domain.
    ReplyToUnrelatedFreemail,
    /// Raw HTML contains an `<input type="password">` credential harvesting field.
    HtmlPasswordForm,
    /// Inline QR-code image paired with a phone-scan authentication/2FA lure ("quishing").
    QrCodeAuthLure,
    /// Outer `From` differs from signed inner envelope `From` or unauthorized resealed forward.
    EnvelopeFromMismatch,
    /// Raw HTML contains a `<form>` submitting to an external origin.
    HtmlExternalForm,
    /// Raw HTML contains `<meta http-equiv="refresh">` auto-redirect.
    HtmlMetaRefresh,
    /// The message hides more text than it shows.
    HtmlHiddenDeception,
    /// Words mix Latin and Cyrillic/Greek scripts inside a single token (homograph evasion).
    MixedScriptHomograph,
    /// A word swaps a letter for its lookalike within ASCII (`cIaim`, `0nly`, `1OO`) to get past filters.
    DisguisedWord,
    /// Non-inline executable, script, shortcut, disk image, or macro-enabled attachment.
    RiskyExecutableAttachment,
    /// Attachment masks its true extension behind a double extension (e.g. `invoice.pdf.exe`).
    DoubleExtensionAttachment,
    /// Non-inline standalone HTML/XHTML/SVG file attachment (common credential harvester).
    HtmlAttachment,
    /// Dedicated privacy alias received mail from an unexpected new sender domain with lures/links.
    AliasUnexpectedDomain,
    /// Inbound SMTP message failed strict DMARC alignment while exhibiting risk indicators.
    DmarcFailed,
    /// Inbound SMTP edge reported real-time IP or domain/URI blocklist hits.
    #[serde(alias = "edge_blocklist_hit")]
    MxBlocklistHit,
    /// Inbound SMTP edge reported a newly registered sender domain (`< 14` days old).
    NewlyRegisteredDomain,
    /// Account's personal CRDT online learner classified message as unwanted based on user feedback.
    PersonalLearnerSpam,
    /// The words are those of spam in public archives.
    #[serde(alias = "statistical_spam_model")]
    SpamWording,
}

/// Structured reason carrying bounded, control-stripped display parameters.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GuardReason {
    /// Machine-readable reason identifier.
    pub code: GuardReasonCode,
    /// Up to 2 bounded parameters (e.g. `[shown_domain, target_domain]` or `[filename]`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub params: Vec<String>,
}

impl GuardReason {
    /// Construct a reason with sanitized parameters capped to 80 characters each.
    pub fn new(code: GuardReasonCode, params: impl IntoIterator<Item = impl AsRef<str>>) -> Self {
        let params = params
            .into_iter()
            .take(2)
            .map(|p| sanitize_param(p.as_ref()))
            .filter(|p| !p.is_empty())
            .collect();
        Self { code, params }
    }
}

impl Zeroize for GuardReason {
    fn zeroize(&mut self) {
        for p in &mut self.params {
            p.zeroize();
        }
        self.params.clear();
    }
}

fn sanitize_param(raw: &str) -> String {
    raw.chars()
        .filter(|c| !c.is_control())
        .take(80)
        .collect::<String>()
        .trim()
        .to_owned()
}

/// Track 1: Deterministic phishing, malware attachment, and BEC impersonation assessment.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PhishingAssessment {
    /// Computed phishing risk tier.
    pub level: RiskLevel,
    /// Cumulative deterministic risk score (`0..=100`).
    pub score: u8,
    /// Ordered reasons (highest severity first, at most 6).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub reasons: Vec<GuardReason>,
}

impl Zeroize for PhishingAssessment {
    fn zeroize(&mut self) {
        self.score = 0;
        self.level = RiskLevel::None;
        for r in &mut self.reasons {
            r.zeroize();
        }
        self.reasons.clear();
    }
}

/// Track 2: Personalized and statistical unwanted-mail assessment.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpamAssessment {
    /// Spam severity level.
    pub level: RiskLevel,
    /// Policy risk estimate, including overrides and rule floors, in basis points (`0..=10_000`).
    pub probability_bps: u16,
    /// True when the message should be folded or badged as suspected spam.
    pub flagged: bool,
    /// True when protected by correspondent trust or domain-self-consistent transactional guardrail.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub protected_known_or_transactional: bool,
    /// Explanation reasons when `flagged` is true.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub reasons: Vec<GuardReason>,
}

impl Zeroize for SpamAssessment {
    fn zeroize(&mut self) {
        self.level = RiskLevel::None;
        self.probability_bps = 0;
        self.flagged = false;
        self.protected_known_or_transactional = false;
        for r in &mut self.reasons {
            r.zeroize();
        }
        self.reasons.clear();
    }
}

/// Six-way inbox tab / category modeled on Gmail's inbox categories.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum MailCategory {
    /// 1:1 personal and business correspondence (`主要` / `Primary`).
    #[default]
    Primary,
    /// E-commerce orders, shipping/parcel tracking, and purchase receipts (`购物` / `Purchases`).
    Purchases,
    /// Social networks, creator communities, follower/friend/mention notifications (`社交` / `Social`).
    Social,
    /// Automated account, security, OTP, billing, cloud/CI/DevOps, and travel updates (`动态` / `Updates`).
    Updates,
    /// Discussion mailing lists, community groups, and forum threads (`论坛` / `Forums`).
    Forums,
    /// Marketing campaigns, newsletters, coupons, deals, and product announcements (`推广` / `Promotions`).
    Promotions,
}

impl MailCategory {
    /// Ordered list of all 6 inbox categories matching `MMC3` class indices `0..6`.
    pub const ALL: [Self; 6] = [
        Self::Primary,
        Self::Purchases,
        Self::Social,
        Self::Updates,
        Self::Forums,
        Self::Promotions,
    ];

    /// Numeric index `0..6`.
    #[inline]
    pub const fn index(self) -> usize {
        match self {
            Self::Primary => 0,
            Self::Purchases => 1,
            Self::Social => 2,
            Self::Updates => 3,
            Self::Forums => 4,
            Self::Promotions => 5,
        }
    }

    /// Convert class index `0..6` into [`MailCategory`].
    #[inline]
    pub const fn from_index(idx: usize) -> Self {
        match idx {
            0 => Self::Primary,
            1 => Self::Purchases,
            2 => Self::Social,
            3 => Self::Updates,
            4 => Self::Forums,
            _ => Self::Promotions,
        }
    }

    /// Canonical `snake_case` category identifier.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Primary => "primary",
            Self::Purchases => "purchases",
            Self::Social => "social",
            Self::Updates => "updates",
            Self::Forums => "forums",
            Self::Promotions => "promotions",
        }
    }
}

impl std::fmt::Display for MailCategory {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Six-way inbox categorization assessment (`Primary`, `Purchases`, `Social`, `Updates`, `Forums`, `Promotions`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CategoryAssessment {
    /// Predicted inbox category.
    pub category: MailCategory,
    /// Calibrated softmax probability of `category` in basis points (`0..=10_000`).
    pub confidence_bps: u16,
}

impl Zeroize for CategoryAssessment {
    fn zeroize(&mut self) {
        self.category = MailCategory::Primary;
        self.confidence_bps = 0;
    }
}

/// Combined verdict (Track 1 phishing/BEC safety + Track 2 spam folding + 6-way inbox category).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GuardVerdict {
    /// Schema version (`1`).
    pub v: u8,
    /// Engine revision that produced this verdict.
    pub engine_rev: u16,
    /// True if evaluated with full body (`false` when only headers were available).
    pub body_evaluated: bool,
    /// Reset epoch of [`crate::online::MailGuardStateV1`] when this verdict was evaluated.
    #[serde(default, skip_serializing_if = "is_zero_u32")]
    pub reset_epoch: u32,
    /// Track 1: Phishing / malware / BEC safety assessment.
    pub phishing: PhishingAssessment,
    /// Track 2: Unwanted / spam assessment.
    pub spam: SpamAssessment,
    /// Six-way Gmail-style inbox category assessment.
    #[serde(default)]
    pub category: CategoryAssessment,
    /// Optional explicit user override (`"spam"` or `"not_spam"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub user_verdict: Option<FeedbackLabel>,
}

impl Default for GuardVerdict {
    fn default() -> Self {
        Self {
            v: VERDICT_VERSION,
            engine_rev: ENGINE_REV,
            body_evaluated: false,
            reset_epoch: 0,
            phishing: PhishingAssessment::default(),
            spam: SpamAssessment::default(),
            category: CategoryAssessment::default(),
            user_verdict: None,
        }
    }
}

impl GuardVerdict {
    /// True when Track 1 detected Medium or High phishing risk (block remote images & hide nickname).
    pub fn has_phishing_warning(&self) -> bool {
        self.phishing.level >= RiskLevel::Medium
            && self.user_verdict != Some(FeedbackLabel::NotSpam)
    }

    /// Produce a prose-free summary safe for AI Agent / MCP tools (`human_body_omitted: true`).
    pub fn redacted_for_agent(&self) -> RedactedAgentGuard {
        let mut codes: Vec<GuardReasonCode> = self
            .phishing
            .reasons
            .iter()
            .chain(&self.spam.reasons)
            .map(|r| r.code)
            .collect();
        let mut seen = std::collections::BTreeSet::new();
        codes.retain(|&code| seen.insert(code));
        RedactedAgentGuard {
            phishing_level: if self.user_verdict == Some(FeedbackLabel::NotSpam) {
                RiskLevel::None
            } else {
                self.phishing.level
            },
            spam_flagged: self.spam.flagged,
            category: self.category.category,
            reason_codes: codes,
        }
    }
}

impl Zeroize for GuardVerdict {
    fn zeroize(&mut self) {
        self.reset_epoch = 0;
        self.phishing.zeroize();
        self.spam.zeroize();
        self.category.zeroize();
        self.user_verdict = None;
    }
}

fn is_zero_u32(v: &u32) -> bool {
    *v == 0
}

/// Prose-free security metadata safe to disclose to untrusted or sandboxed AI agents.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RedactedAgentGuard {
    /// Phishing severity level.
    pub phishing_level: RiskLevel,
    /// Whether flagged as suspected spam.
    pub spam_flagged: bool,
    /// Six-way inbox category (`primary`, `purchases`, `social`, `updates`, `forums`, `promotions`).
    pub category: MailCategory,
    /// Pure enum codes without any body/header string parameters.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub reason_codes: Vec<GuardReasonCode>,
}

/// User explicit feedback label applied to the CRDT online learner.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FeedbackLabel {
    /// Explicitly marked as spam or blocked from Screener.
    Spam,
    /// Explicitly marked as legitimate (`not_spam`).
    NotSpam,
    /// Allowed from Screener. Trains the spam classifier without dismissing phishing warnings.
    Allowed,
}
