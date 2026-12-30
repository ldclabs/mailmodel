//! Compact statistical and heuristic email spam, phishing, BEC lookalike, transactional guardrail,
//! CRDT online learning, and single-pass HTML sanitization engine (`mailmodel`).
//!
//! - Zero network calls, zero async/filesystem runtime coupling, zero C/C++ or backtracking-regex dependencies;
//! - Single-pass HTML sanitizer and visible-copy extractor ([`html::read_html`]);
//! - Separates deterministic phishing/BEC warnings ([`PhishingAssessment`]) from statistical & personalized
//!   spam classification ([`SpamAssessment`]);
//! - Provides prose-free redaction ([`GuardVerdict::redacted_for_agent`]) safe for sandboxed AI mail agents.

pub mod category;
#[cfg(feature = "eml")]
pub mod eml;
pub mod html;
pub mod identity;
pub mod links;
pub mod online;
pub mod policy;
pub mod prior;
pub mod rules;
pub mod sdk;
pub mod skeleton;
pub mod text;
pub mod types;

#[cfg(feature = "eml")]
pub use eml::{
    AssumedAuth, EmlOptions, ParsedEml, SampleLabel, SampleVerdict, changes,
    classify_category_eml_with_context, each_message, extract_takeout_category_label,
    extract_transport_auth, is_suspicious_helo, parse_eml, parse_eml_with_context,
    receiving_hop_reputation, score_eml, score_eml_with_context,
};
pub use identity::person_key;
pub use online::{
    AliasDomainProfile, FeatureCounter, FeedbackLookup, FeedbackRecord, MAIL_GUARD_STATE_FORMAT,
    MAX_ARCHIVED_TAGS, MailGuardStateV1, SketchFeatures, build_sketch_features, derive_guard_salt,
};
pub use policy::{
    ExtractedMessage, evaluate, extract_message, extract_online_sketch,
    is_domain_self_consistent_transactional,
};
pub use sdk::{
    MessageInput, OwnedAttachment, TrustContext, classify_category, sanitize_html, score,
    score_with_state,
};
pub use skeleton::{DomainLook, is_lookalike_domain, primary_domain_label, visual_skeleton};
pub use types::{
    AttachmentMeta, CategoryAssessment, CorrespondentOracle, ENGINE_REV, EmptyOracle,
    FeedbackLabel, GuardMessage, GuardReason, GuardReasonCode, GuardVerdict, MailCategory,
    MessageSource, PhishingAssessment, RedactedAgentGuard, RiskLevel, SpamAssessment,
    TransportAuth, VERDICT_VERSION,
};
