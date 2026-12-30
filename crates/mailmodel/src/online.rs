//! Track 2a: Privacy-preserving reversible CRDT Log-Odds Count Sketch (`kind = "mail_guard"`),
//! 256-entry explicit feedback undo/dedup ring, and per-privacy-alias domain profiler.
//!
//! All sender addresses, domains, aliases, and tokens are hashed with an account-specific
//! 128-bit salt. The encrypted state contains no plaintext addresses or words.

use crate::links::is_freemail_domain;
use crate::text::salted_hash64;
use crate::types::FeedbackLabel;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use zeroize::Zeroize;

// A JSON number is lossy for most salted identifiers in JavaScript. Emit
// decimal strings in human-readable snapshots and still read numeric v1 data.
// Non-human-readable formats retain their native integer representation.
mod wire {
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    #[derive(Clone, Copy)]
    struct Id(u64);
    impl Serialize for Id {
        fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
            if s.is_human_readable() {
                s.collect_str(&self.0)
            } else {
                s.serialize_u64(self.0)
            }
        }
    }
    impl<'de> Deserialize<'de> for Id {
        fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
            if !d.is_human_readable() {
                return u64::deserialize(d).map(Id);
            }
            #[derive(Deserialize)]
            #[serde(untagged)]
            enum Repr {
                Number(u64),
                String(String),
            }
            match Repr::deserialize(d)? {
                Repr::Number(n) => Ok(Id(n)),
                Repr::String(s) => s.parse().map(Id).map_err(serde::de::Error::custom),
            }
        }
    }

    pub mod id {
        use super::*;
        pub fn serialize<S: Serializer>(v: &u64, s: S) -> Result<S::Ok, S::Error> {
            Id(*v).serialize(s)
        }
        pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<u64, D::Error> {
            Ok(Id::deserialize(d)?.0)
        }
    }
    pub mod keys {
        use super::*;
        pub fn serialize<S: Serializer>(keys: &Option<Vec<u64>>, s: S) -> Result<S::Ok, S::Error> {
            struct Keys<'a>(&'a [u64]);
            impl Serialize for Keys<'_> {
                fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
                    s.collect_seq(self.0.iter().copied().map(Id))
                }
            }
            keys.as_deref().map(Keys).serialize(s)
        }
        pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Option<Vec<u64>>, D::Error> {
            Ok(Option::<Vec<Id>>::deserialize(d)?.map(|v| v.into_iter().map(|id| id.0).collect()))
        }
    }
    pub mod domains {
        use super::*;
        pub fn serialize<S: Serializer>(v: &[(u64, u16)], s: S) -> Result<S::Ok, S::Error> {
            s.collect_seq(v.iter().map(|&(k, n)| (Id(k), n)))
        }
        pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<(u64, u16)>, D::Error> {
            Ok(Vec::<(Id, u16)>::deserialize(d)?
                .into_iter()
                .map(|(k, n)| (k.0, n))
                .collect())
        }
    }
    pub mod archive {
        use super::*;
        pub fn serialize<S: Serializer>(v: &[(bool, u32, u64)], s: S) -> Result<S::Ok, S::Error> {
            s.collect_seq(v.iter().map(|&(e, n, k)| (e, n, Id(k))))
        }
        pub fn deserialize<'de, D: Deserializer<'de>>(
            d: D,
        ) -> Result<Vec<(bool, u32, u64)>, D::Error> {
            Ok(Vec::<(bool, u32, Id)>::deserialize(d)?
                .into_iter()
                .map(|(e, n, k)| (e, n, k.0))
                .collect())
        }
    }
}

/// Canonical format string stored inside encrypted `kind = "mail_guard"` vault objects.
/// Persistent schema version tag for [`MailGuardStateV1`].
pub const MAIL_GUARD_STATE_FORMAT: &str = "mailmodel-state/1";

/// Maximum sparse feature counters retained per account (`4,096 * 16 B = 64 KiB` raw memory).
pub const MAX_FEATURE_COUNTERS: usize = 4_096;

/// Maximum recent explicit feedback entries retained for idempotency and exact Undo.
pub const MAX_RECENT_FEEDBACK: usize = 256;

/// Canonical bounded voting window, including the 256 visible overrides.
/// Older votes contribute sender evidence, not an unmergeable running total.
pub const MAX_VOTES: usize = 1024;

/// Maximum evicted feedback tags retained so CRDT merges distinguish rolled-off ancestors from concurrent offline votes.
pub const MAX_ARCHIVED_TAGS: usize = 512;

/// Maximum privacy aliases tracked for unexpected-domain anomaly detection. Beyond that, those with the most
/// approved deliveries stay.
pub const MAX_TRACKED_ALIASES: usize = 64;

/// Approved deliveries after which an alias is known well enough to notice a stranger.
const MIN_ALIAS_DELIVERIES: u32 = 2;

/// Maximum historical approved sender domains tracked per privacy alias.
pub const MAX_DOMAINS_PER_ALIAS: usize = 16;

/// Laplace/Dirichlet virtual prior smoothing constant preventing single-sample log-odds spikes.
const PRIOR_ALPHA: f64 = 1.5;

/// Votes of each kind it takes before content alone may flag a message. After one spam vote every
/// ordinary word of that message looks like spam, so until then only senders the user marked count.
const MIN_VOTES_TO_JUDGE_CONTENT: u32 = 5;

/// Features seen in several spam votes and rarely elsewhere that content alone needs to flag a message.
const MIN_TELLING_FEATURES: usize = 3;

/// Derive a 128-bit domain-separated hash salt from an account secret or `AccountId` seed.
pub fn derive_guard_salt(secret_seed: &[u8]) -> [u8; 16] {
    let mut hasher = Sha256::new();
    hasher.update(b"mailmodel/guard-salt/1\0");
    hasher.update(secret_seed);
    let digest = hasher.finalize();
    let mut out = [0u8; 16];
    out.copy_from_slice(&digest[..16]);
    out
}

/// Extracted weighted feature hashes for one message in the CRDT online learner.
#[derive(Clone, Debug, Default)]
pub struct SketchFeatures {
    /// `(salted_key_hash, integer_weight)` pairs, deduplicated by `salted_key_hash`.
    pub weighted_keys: Vec<(u64, u8)>,
    /// Salted hash of exact sender address, if non-empty.
    pub sender_addr_key: Option<u64>,
    /// Salted hash of sender registrable domain, unless empty or a public mail service.
    pub sender_domain_key: Option<u64>,
}

/// Build salted feature keys from normalized sender, external link domains, and message tokens.
/// A public mail service says nothing about its users, so only their full address counts.
pub fn build_sketch_features(
    salt: &[u8; 16],
    sender_address: &str,
    sender_registrable: &str,
    link_domains: &[String],
    tokens: &[String],
) -> SketchFeatures {
    let mut weighted_keys: Vec<(u64, u8)> = Vec::with_capacity(64);
    let mut push_unique = |key: u64, weight: u8| {
        if let Some(existing) = weighted_keys.iter_mut().find(|(k, _)| *k == key) {
            existing.1 = existing.1.max(weight);
        } else {
            weighted_keys.push((key, weight));
        }
    };

    let sender_addr_key = (!sender_address.is_empty()).then(|| {
        let k = salted_hash64(salt, "from_addr", sender_address);
        push_unique(k, 6);
        k
    });
    let sender_domain_key =
        (!sender_registrable.is_empty() && !is_freemail_domain(sender_registrable)).then(|| {
            let k = salted_hash64(salt, "from_dom", sender_registrable);
            push_unique(k, 4);
            k
        });

    for dom in link_domains.iter().take(8) {
        if !dom.is_empty() {
            push_unique(salted_hash64(salt, "link_dom", dom), 3);
        }
    }
    for tok in tokens.iter().take(48) {
        if tok.len() >= 2 {
            push_unique(salted_hash64(salt, "tok", tok), 2);
        }
    }

    SketchFeatures {
        weighted_keys,
        sender_addr_key,
        sender_domain_key,
    }
}

/// One sparse token/domain counter in the CRDT sketch.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Zeroize)]
pub struct FeatureCounter {
    /// Salted 64-bit feature key.
    #[serde(with = "wire::id")]
    pub key: u64,
    /// Explicit ham observations.
    pub ham: u16,
    /// Explicit spam observations.
    pub spam: u16,
    /// Last updated day since Unix epoch (`unix_ms / 86_400_000`).
    pub day: u16,
}

/// Recorded feedback for a single email enabling idempotent replay and exact Undo.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FeedbackRecord {
    /// Salted 64-bit email identifier tag.
    #[serde(with = "wire::id")]
    pub email_tag: u64,
    /// Active feedback direction (`None` means user explicitly cleared/undid prior feedback).
    pub label: Option<FeedbackLabel>,
    /// Logical sequence counter / day stamp for deterministic LWW resolution across devices.
    pub seq: u32,
    /// Original observation day, also used when rebuilding counters on merge.
    #[serde(default)]
    pub day: u16,
    /// Original hashed contributions. The body may be missing or different at undo time.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[serde(with = "wire::keys")]
    pub keys: Option<Vec<u64>>,
}

/// Historical approved sender domain counter for one privacy alias.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AliasDomainProfile {
    /// Salted 64-bit hash of the normalized privacy alias (`alias@dmsg.net`).
    #[serde(with = "wire::id")]
    pub alias_tag: u64,
    /// `(salted_sender_domain_hash, approved_delivery_count)` pairs (at most [`MAX_DOMAINS_PER_ALIAS`]).
    #[serde(with = "wire::domains")]
    pub domains: Vec<(u64, u16)>,
}

impl AliasDomainProfile {
    /// Approved deliveries counted so far.
    fn deliveries(&self) -> u32 {
        self.domains.iter().map(|&(_, n)| u32::from(n)).sum()
    }
}

/// Result of looking up an email in [`MailGuardStateV1::recent_feedback`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FeedbackLookup {
    /// Email is not currently present in `recent_feedback` (never voted, or evicted).
    Absent,
    /// User explicitly cleared/undid prior feedback (`label: None`) while still in the ring.
    Cleared,
    /// Explicit or Screener feedback record is present in `recent_feedback`.
    Active(FeedbackLabel),
}

/// Counts predating the event journal. V1 snapshots lack enough information
/// to attribute these to individual messages. Preserve them as a monotone base.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LegacyCounts {
    pub ham: u32,
    pub spam: u32,
    pub features: Vec<FeatureCounter>,
}

/// Synced per-account online spam learner & privacy-alias behavioral profile.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MailGuardStateV1 {
    /// Schema format tag (`"mailmodel-state/1"`).
    pub format: String,
    /// Schema version (`1`).
    pub v: u8,
    /// Monotonic reset epoch (incremented by `reset_learned` so older pre-reset replicas never resurrect cleared counts).
    #[serde(default)]
    pub reset_epoch: u32,
    /// Monotonic local/merged feedback sequence number.
    pub next_seq: u32,
    /// Ham and allowed votes retained in the model, plus any legacy base.
    pub total_ham: u32,
    /// Spam votes retained in the model, plus any legacy base.
    pub total_spam: u32,
    /// Sorted sparse feature counters (`key` ascending, length <= [`MAX_FEATURE_COUNTERS`]).
    pub features: Vec<FeatureCounter>,
    /// Ring buffer of recent per-email feedback decisions (length <= [`MAX_RECENT_FEEDBACK`]).
    pub recent_feedback: Vec<FeedbackRecord>,
    /// Compact history for exact cross-replica union and replay detection.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub history: Vec<FeedbackRecord>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub legacy: Option<LegacyCounts>,
    /// Highest passive (`Allowed`) feedback `seq` aged out beyond `archived_tags`.
    #[serde(default, skip_serializing_if = "is_zero_u32")]
    pub archived_passive_floor: u32,
    /// Highest explicit (`Spam` / `NotSpam` / `None`) feedback `seq` aged out beyond `archived_tags`.
    #[serde(default, skip_serializing_if = "is_zero_u32")]
    pub archived_explicit_floor: u32,
    /// Recently evicted `(is_explicit, seq, email_tag)` tuples from `recent_feedback`
    /// (sorted by `(seq, email_tag, is_explicit)`, length <= [`MAX_ARCHIVED_TAGS`]).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    #[serde(with = "wire::archive")]
    pub archived_tags: Vec<(bool, u32, u64)>,
    /// Per-privacy-alias approved sender domain profiles (length <= [`MAX_TRACKED_ALIASES`]).
    pub alias_profiles: Vec<AliasDomainProfile>,
}

impl Default for MailGuardStateV1 {
    fn default() -> Self {
        Self {
            format: MAIL_GUARD_STATE_FORMAT.to_owned(),
            v: 1,
            reset_epoch: 0,
            next_seq: 1,
            total_ham: 0,
            total_spam: 0,
            features: Vec::new(),
            recent_feedback: Vec::new(),
            history: Vec::new(),
            legacy: None,
            archived_passive_floor: 0,
            archived_explicit_floor: 0,
            archived_tags: Vec::new(),
            alias_profiles: Vec::new(),
        }
    }
}

/// What the owner's votes say about a message.
#[derive(Clone, Copy, Debug)]
pub(crate) struct OwnerScore {
    /// Probability of spam in basis points.
    pub bps: u16,
    /// The votes are enough to fold it.
    pub flagged: bool,
    /// The votes speak for it: the owner let this sender through, or has voted often enough to know the
    /// wording. After a few allowed senders alone, every common word would look wanted.
    pub wanted: bool,
}

impl MailGuardStateV1 {
    /// Check snapshot layout before installing it in a persistent session.
    pub fn validate(&self) -> Result<(), &'static str> {
        if self.format != MAIL_GUARD_STATE_FORMAT || self.v != 1 {
            return Err("unsupported mailmodel state version");
        }
        if self.features.len() > MAX_FEATURE_COUNTERS
            || self.recent_feedback.len() > MAX_RECENT_FEEDBACK
            || self.history.len() > MAX_VOTES - MAX_RECENT_FEEDBACK
            || self.archived_tags.len() > MAX_ARCHIVED_TAGS
            || self
                .legacy
                .as_ref()
                .is_some_and(|c| c.features.len() > MAX_FEATURE_COUNTERS)
            || self.alias_profiles.len() > MAX_TRACKED_ALIASES
            || self
                .alias_profiles
                .iter()
                .any(|a| a.domains.len() > MAX_DOMAINS_PER_ALIAS)
        {
            return Err("mailmodel state exceeds the configured bounds");
        }
        if !self.features.windows(2).all(|p| p[0].key < p[1].key)
            || self
                .legacy
                .as_ref()
                .is_some_and(|c| !c.features.windows(2).all(|p| p[0].key < p[1].key))
        {
            return Err("invalid feature ordering");
        }
        let mut seen_aliases = std::collections::BTreeSet::new();
        for alias in &self.alias_profiles {
            if !seen_aliases.insert(alias.alias_tag) {
                return Err("duplicate alias profile");
            }
            let mut seen_doms = std::collections::BTreeSet::new();
            if alias.domains.iter().any(|&(d, _)| !seen_doms.insert(d)) {
                return Err("duplicate alias domain");
            }
        }
        let mut seen = std::collections::BTreeSet::new();
        for r in self.recent_feedback.iter().chain(&self.history) {
            if !seen.insert(r.email_tag) || r.keys.as_ref().is_some_and(|keys| keys.len() > 58) {
                return Err("invalid feedback entry");
            }
        }
        Ok(())
    }

    /// Clear all learned spam/ham counters and recent feedback while preserving alias profiles.
    pub fn reset_learned(&mut self) {
        self.reset_epoch = self.reset_epoch.saturating_add(1);
        self.total_ham = 0;
        self.total_spam = 0;
        self.erase_votes();
        self.archived_passive_floor = 0;
        self.archived_explicit_floor = 0;
        self.next_seq = 1;
    }

    /// Distinguish an absent/evicted email from an explicit undo (`Cleared`) or active label.
    pub fn lookup_feedback(&self, salt: &[u8; 16], email_id: &str) -> FeedbackLookup {
        let tag = salted_hash64(salt, "email_id", email_id);
        match self.recent_feedback.iter().find(|r| r.email_tag == tag) {
            None => FeedbackLookup::Absent,
            Some(r) => match r.label {
                None => FeedbackLookup::Cleared,
                Some(label) => FeedbackLookup::Active(label),
            },
        }
    }

    /// Look up an existing explicit user verdict on `email_id`, if still in the recent ring.
    pub fn user_verdict(&self, salt: &[u8; 16], email_id: &str) -> Option<FeedbackLabel> {
        match self.lookup_feedback(salt, email_id) {
            FeedbackLookup::Active(label) => Some(label),
            FeedbackLookup::Absent | FeedbackLookup::Cleared => None,
        }
    }

    /// Apply or undo explicit user feedback (`Some(Spam)`, `Some(NotSpam)`, or `None` to clear).
    /// Returns `true` if state changed.
    pub fn apply_feedback(
        &mut self,
        salt: &[u8; 16],
        email_id: &str,
        day: u16,
        new_label: Option<FeedbackLabel>,
        sketch: &SketchFeatures,
    ) -> bool {
        let email_tag = salted_hash64(salt, "email_id", email_id);
        let previous = self
            .recent_feedback
            .iter()
            .chain(&self.history)
            .find(|r| r.email_tag == email_tag);
        if let Some(old) = previous {
            // Passive delivery cannot replace a user vote or an explicit undo.
            if old.label == new_label
                || (old.is_explicit() && new_label == Some(FeedbackLabel::Allowed))
            {
                return false;
            }
        } else if new_label.is_none()
            || self
                .archived_tags
                .iter()
                .any(|&(_, _, tag)| tag == email_tag)
        {
            return false;
        }
        self.upgrade_legacy();
        let mut records = std::mem::take(&mut self.history);
        records.append(&mut self.recent_feedback);
        records.retain(|r| r.email_tag != email_tag);
        records.push(FeedbackRecord {
            email_tag,
            label: new_label,
            seq: self.next_seq,
            day,
            keys: new_label.map(|_| {
                sketch
                    .weighted_keys
                    .iter()
                    .take(58)
                    .map(|&(k, _)| k)
                    .collect()
            }),
        });
        self.next_seq = self.next_seq.saturating_add(1);
        self.project(records);
        true
    }

    /// Score a message using shrunk relative-rate Bayesian log-odds (Robinson smoothing) over learned features.
    /// Returns `Some((probability_bps, flagged))` when the learner has sufficient evidence.
    pub fn score_spam(&self, sketch: &SketchFeatures) -> Option<(u16, bool)> {
        self.judge(sketch, false).map(|s| (s.bps, s.flagged))
    }

    pub(crate) fn judge(&self, sketch: &SketchFeatures, protected: bool) -> Option<OwnerScore> {
        if self.total_spam == 0 && self.total_ham == 0 {
            return None;
        }

        let denom_spam = f64::from(self.total_spam) + 2.0;
        let denom_ham = f64::from(self.total_ham) + 2.0;
        let mut weighted_llr = 0.0f64;
        let mut weight_sum = 0.0f64;
        let mut matched_features = 0usize;
        let mut telling_features = 0usize;
        let counter = |key: u64| {
            let at = self.features.binary_search_by_key(&key, |f| f.key).ok()?;
            Some(self.features[at])
        };
        // Whether the votes on a sender call it spam. `None` without votes or if they are even.
        let verdict_on = |key: Option<u64>| {
            let votes = counter(key?)?;
            (votes.spam != votes.ham).then_some(votes.spam > votes.ham)
        };
        // Votes on the very address outrank those on others at its domain (`marketing@` and `receipts@`).
        let on_address = verdict_on(sketch.sender_addr_key);
        let on_domain = verdict_on(sketch.sender_domain_key);
        let on_sender = on_address.or(on_domain);
        let direct_sender_spam = on_sender == Some(true);
        let direct_sender_ham = on_sender == Some(false);
        let overruled = (on_address.is_some() && on_domain.is_some() && on_address != on_domain)
            .then_some(sketch.sender_domain_key)
            .flatten();

        for &(key, w) in &sketch.weighted_keys {
            let Some(fc) = counter(key) else {
                continue;
            };
            if (fc.ham == 0 && fc.spam == 0) || Some(key) == overruled {
                continue;
            }
            // Relative class rates prevent Laplace baseline inversion under class imbalance
            // (e.g. ham-only features stay negative even when total_ham >> total_spam, and
            // spam-only features stay positive even when total_spam >> total_ham).
            let r_spam = (f64::from(fc.spam) / denom_spam).min(1.0);
            let r_ham = (f64::from(fc.ham) / denom_ham).min(1.0);
            let p_raw = r_spam / (r_spam + r_ham);
            let n = f64::from(fc.spam) + f64::from(fc.ham);
            let p_shrunk = (PRIOR_ALPHA * 0.5 + n * p_raw) / (PRIOR_ALPHA + n);
            let llr = (p_shrunk / (1.0 - p_shrunk)).ln().clamp(-3.5, 3.5);
            let wf = f64::from(w);
            weighted_llr += wf * llr;
            weight_sum += wf;
            matched_features += 1;
            if fc.spam >= 2 && p_raw >= 0.8 {
                telling_features += 1;
            }
        }

        if matched_features == 0
            || (!direct_sender_spam && !direct_sender_ham && matched_features < 3)
        {
            return None;
        }

        // Normalize while preserving evidence scale so 1-2 explicit spam feedbacks reliably cross threshold.
        let mean_llr = weighted_llr / weight_sum.max(1.0);
        let scale = (matched_features as f64).sqrt().min(3.0);
        let logit = (mean_llr * scale * 1.6).clamp(-8.0, 8.0);
        let prob = 1.0 / (1.0 + (-logit).exp());
        let bps = (prob * 10_000.0).round().clamp(0.0, 10_000.0) as u16;

        let knows_content = self.total_spam.min(self.total_ham) >= MIN_VOTES_TO_JUDGE_CONTENT;
        let content_tells = !protected && knows_content && telling_features >= MIN_TELLING_FEATURES;
        let flagged = !direct_sender_ham
            && ((direct_sender_spam && bps >= 7_200) || (content_tells && bps >= 8_400));
        Some(OwnerScore {
            bps,
            flagged,
            wanted: direct_sender_ham || (knows_content && bps < 5_000),
        })
    }

    /// Record a legitimate/approved delivery to a privacy alias (`rcpt_to`) from `sender_registrable`.
    pub fn record_approved_alias_domain(
        &mut self,
        salt: &[u8; 16],
        alias_address: &str,
        sender_registrable: &str,
    ) {
        if !looks_like_privacy_alias(alias_address) || sender_registrable.is_empty() {
            return;
        }
        let alias_tag = salted_hash64(salt, "alias", &alias_address.to_ascii_lowercase());
        let dom_tag = salted_hash64(salt, "alias_dom", sender_registrable);

        if let Some(profile) = self
            .alias_profiles
            .iter_mut()
            .find(|p| p.alias_tag == alias_tag)
        {
            if let Some(entry) = profile.domains.iter_mut().find(|(d, _)| *d == dom_tag) {
                entry.1 = entry.1.saturating_add(1);
            } else if profile.domains.len() < MAX_DOMAINS_PER_ALIAS {
                profile.domains.push((dom_tag, 1));
                profile.domains.sort_unstable_by_key(|d| d.0);
            }
            return;
        }

        // When full, a new alias takes the place of another that has seen one delivery so far. Those with
        // more are protected already and stay.
        if self.alias_profiles.len() >= MAX_TRACKED_ALIASES {
            let Some(at) = self
                .alias_profiles
                .iter()
                .rposition(|p| p.deliveries() < MIN_ALIAS_DELIVERIES)
            else {
                return;
            };
            self.alias_profiles.remove(at);
        }
        self.alias_profiles.push(AliasDomainProfile {
            alias_tag,
            domains: vec![(dom_tag, 1)],
        });
        self.alias_profiles.sort_unstable_by_key(|p| p.alias_tag);
    }

    /// True if `alias_address` is a dedicated privacy alias (historically receiving >= 2 approved emails
    /// from only 1..=2 fixed domains) and `sender_registrable` has never been seen on this alias before.
    pub fn is_unexpected_alias_domain(
        &self,
        salt: &[u8; 16],
        alias_address: &str,
        sender_registrable: &str,
    ) -> bool {
        if !looks_like_privacy_alias(alias_address) || sender_registrable.is_empty() {
            return false;
        }
        let alias_tag = salted_hash64(salt, "alias", &alias_address.to_ascii_lowercase());
        let Some(profile) = self
            .alias_profiles
            .iter()
            .find(|p| p.alias_tag == alias_tag)
        else {
            return false;
        };
        if profile.domains.is_empty() || profile.domains.len() > 2 {
            return false;
        }
        if profile.deliveries() < MIN_ALIAS_DELIVERIES {
            return false;
        }
        let dom_tag = salted_hash64(salt, "alias_dom", sender_registrable);
        !profile.domains.iter().any(|(d, _)| *d == dom_tag)
    }

    /// Merge by a per-message maximum, then project onto a deterministic
    /// top-K window. Counters are a derived index, never independent votes.
    pub fn merge_crdt(&mut self, other: &Self) {
        if self.reset_epoch != other.reset_epoch {
            if self.reset_epoch < other.reset_epoch {
                let aliases = std::mem::take(&mut self.alias_profiles);
                self.clone_from(other);
                self.merge_alias_profiles(&aliases);
            } else {
                self.merge_alias_profiles(&other.alias_profiles);
            }
            return;
        }
        self.upgrade_legacy();
        let mut migrated;
        let right = if other.needs_upgrade() {
            migrated = other.clone();
            migrated.upgrade_legacy();
            &migrated
        } else {
            other
        };
        self.next_seq = self.next_seq.max(right.next_seq);
        if let Some(base) = &right.legacy {
            let local = self.legacy.get_or_insert_with(Default::default);
            local.ham = local.ham.max(base.ham);
            local.spam = local.spam.max(base.spam);
            let mut map = BTreeMap::new();
            for f in local.features.iter().chain(&base.features) {
                let previous = map.entry(f.key).or_insert(*f);
                previous.ham = previous.ham.max(f.ham);
                previous.spam = previous.spam.max(f.spam);
                previous.day = previous.day.max(f.day);
            }
            local.features = map.into_values().take(MAX_FEATURE_COUNTERS).collect();
        }
        self.archived_passive_floor = self
            .archived_passive_floor
            .max(right.archived_passive_floor);
        self.archived_explicit_floor = self
            .archived_explicit_floor
            .max(right.archived_explicit_floor);
        self.archived_tags.extend_from_slice(&right.archived_tags);
        self.archived_tags
            .sort_unstable_by_key(|&(explicit, seq, tag)| (seq, tag, explicit));
        self.archived_tags.dedup();
        self.archived_tags
            .drain(..self.archived_tags.len().saturating_sub(MAX_ARCHIVED_TAGS));
        let mut latest = BTreeMap::new();
        for record in self
            .recent_feedback
            .iter()
            .chain(&self.history)
            .chain(&right.recent_feedback)
            .chain(&right.history)
        {
            // Only legacy snapshots have a floor or tag-only records.
            let floor = if record.is_explicit() {
                self.archived_explicit_floor
            } else {
                self.archived_passive_floor
            };
            if record.seq <= floor
                || self
                    .archived_tags
                    .iter()
                    .any(|&(_, seq, tag)| tag == record.email_tag && seq >= record.seq)
            {
                continue;
            }
            let old = latest.entry(record.email_tag).or_insert(record);
            if record.order() > old.order() {
                *old = record;
            }
        }
        self.project(latest.into_values().cloned().collect());
        self.merge_alias_profiles(&right.alias_profiles);
    }

    fn needs_upgrade(&self) -> bool {
        self.legacy.is_none()
            && self.history.is_empty()
            && u64::from(self.total_spam) + u64::from(self.total_ham)
                > self
                    .recent_feedback
                    .iter()
                    .filter(|r| r.label.is_some())
                    .count() as u64
    }

    fn upgrade_legacy(&mut self) {
        if !self.needs_upgrade() {
            return;
        }
        let mut base = LegacyCounts {
            ham: self.total_ham,
            spam: self.total_spam,
            features: self.features.clone(),
        };
        for r in &self.recent_feedback {
            let Some(label) = r.label else { continue };
            let spam = label == FeedbackLabel::Spam;
            let total = if spam { &mut base.spam } else { &mut base.ham };
            *total = total.saturating_sub(1);
            for &key in r.keys.as_deref().unwrap_or_default() {
                if let Ok(i) = base.features.binary_search_by_key(&key, |f| f.key) {
                    let f = &mut base.features[i];
                    let n = if spam { &mut f.spam } else { &mut f.ham };
                    *n = n.saturating_sub(1);
                }
            }
        }
        base.features.retain(|f| f.ham != 0 || f.spam != 0);
        self.legacy = Some(base);
    }

    fn project(&mut self, mut votes: Vec<FeedbackRecord>) {
        // Priority must agree with the per-tag order. A surviving record
        // can only move down in rank in subsequent joins. Its key prefix
        // therefore never needs to grow, even when a replica is replayed.
        votes.sort_unstable_by_key(|r| std::cmp::Reverse((r.is_explicit(), r.seq, r.email_tag)));
        votes.truncate(MAX_VOTES);
        let (mut ham, mut spam) = (0, 0);
        let mut features = std::mem::take(&mut self.features);
        features.clear();
        if let Some(base) = &self.legacy {
            ham = base.ham;
            spam = base.spam;
            features.extend_from_slice(&base.features);
        }
        let (mut explicit_spam_rank, mut explicit_ham_rank, mut passive_rank) =
            (0usize, 0usize, 0usize);
        for vote in &mut votes {
            let Some(label) = vote.label else { continue };
            let is_spam = label == FeedbackLabel::Spam;
            let total = if is_spam { &mut spam } else { &mut ham };
            *total = total.saturating_add(1);
            let Some(keys) = &mut vote.keys else { continue };
            // Retain content tokens evenly across spam and ham explicit votes so a burst of
            // votes in one class never wipes out the opposing class's vocabulary. Because each
            // bucket rank only increases under set union, truncation remains monotone and CRDT-safe.
            let cap = match label {
                FeedbackLabel::Spam => {
                    let r = explicit_spam_rank;
                    explicit_spam_rank += 1;
                    match r {
                        0..32 => 36,
                        32..128 => 8,
                        _ => 2,
                    }
                }
                FeedbackLabel::NotSpam => {
                    let r = explicit_ham_rank;
                    explicit_ham_rank += 1;
                    match r {
                        0..32 => 36,
                        32..128 => 8,
                        _ => 2,
                    }
                }
                FeedbackLabel::Allowed => {
                    let r = passive_rank;
                    passive_rank += 1;
                    match r {
                        0..16 => 16,
                        16..64 => 4,
                        _ => 2,
                    }
                }
            };
            if keys.len() > cap {
                keys.truncate(cap);
                keys.shrink_to_fit();
            }
            for &key in keys.iter() {
                features.push(FeatureCounter {
                    key,
                    ham: u16::from(!is_spam),
                    spam: u16::from(is_spam),
                    day: vote.day,
                });
            }
        }
        features.sort_unstable_by_key(|f| f.key);
        features.dedup_by(|current, prev| {
            if current.key != prev.key {
                return false;
            }
            prev.ham = prev.ham.saturating_add(current.ham);
            prev.spam = prev.spam.saturating_add(current.spam);
            prev.day = prev.day.max(current.day);
            true
        });
        if features.len() > MAX_FEATURE_COUNTERS {
            // Keep the highest-evidence / most-recent counters deterministically instead of
            // dropping arbitrary high-hash features (which could evict blocked senders).
            features.sort_unstable_by_key(|f| {
                std::cmp::Reverse((f.ham.saturating_add(f.spam), f.day, f.key))
            });
            features.truncate(MAX_FEATURE_COUNTERS);
            features.sort_unstable_by_key(|f| f.key);
        }
        self.total_ham = ham;
        self.total_spam = spam;
        self.features = features;
        self.recent_feedback.clear();
        let n = votes.len().min(MAX_RECENT_FEEDBACK);
        self.recent_feedback.extend(votes.drain(..n).rev());
        self.history = votes;
    }

    /// Commutatively merge monotonic privacy-alias domain profiles via component-wise `max`.
    pub fn merge_alias_profiles(&mut self, other_profiles: &[AliasDomainProfile]) {
        for other_prof in other_profiles {
            if let Some(local_prof) = self
                .alias_profiles
                .iter_mut()
                .find(|p| p.alias_tag == other_prof.alias_tag)
            {
                for &(dom_tag, count) in &other_prof.domains {
                    if let Some(entry) = local_prof.domains.iter_mut().find(|(d, _)| *d == dom_tag)
                    {
                        entry.1 = entry.1.max(count);
                    } else {
                        local_prof.domains.push((dom_tag, count));
                    }
                }
                if local_prof.domains.len() > MAX_DOMAINS_PER_ALIAS {
                    local_prof
                        .domains
                        .sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                    local_prof.domains.truncate(MAX_DOMAINS_PER_ALIAS);
                }
                local_prof.domains.sort_by_key(|(d, _)| *d);
            } else {
                let mut cloned = other_prof.clone();
                if cloned.domains.len() > MAX_DOMAINS_PER_ALIAS {
                    cloned
                        .domains
                        .sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                    cloned.domains.truncate(MAX_DOMAINS_PER_ALIAS);
                }
                cloned.domains.sort_by_key(|(d, _)| *d);
                self.alias_profiles.push(cloned);
            }
        }
        if self.alias_profiles.len() > MAX_TRACKED_ALIASES {
            self.alias_profiles
                .sort_by_key(|p| (std::cmp::Reverse(p.deliveries()), p.alias_tag));
            self.alias_profiles.truncate(MAX_TRACKED_ALIASES);
        }
        self.alias_profiles.sort_by_key(|p| p.alias_tag);
    }

    fn erase_votes(&mut self) {
        self.features.zeroize();
        for r in self.recent_feedback.iter_mut().chain(&mut self.history) {
            r.keys.zeroize();
            r.email_tag.zeroize();
            r.seq.zeroize();
            r.day.zeroize();
            r.label = None;
        }
        self.recent_feedback.clear();
        self.history.clear();
        self.archived_tags.zeroize();
        if let Some(legacy) = &mut self.legacy {
            legacy.features.zeroize();
        }
        self.legacy = None;
    }
}

impl Zeroize for MailGuardStateV1 {
    fn zeroize(&mut self) {
        self.erase_votes();
        for alias in &mut self.alias_profiles {
            alias.alias_tag.zeroize();
            alias.domains.zeroize();
        }
        *self = Self::default();
    }
}

impl FeedbackRecord {
    fn is_explicit(&self) -> bool {
        self.label != Some(FeedbackLabel::Allowed)
    }

    fn order(&self) -> (bool, u32, u8, u16, &Option<Vec<u64>>) {
        let rank = match self.label {
            None => 0,
            Some(FeedbackLabel::Allowed) => 1,
            Some(FeedbackLabel::NotSpam) => 2,
            Some(FeedbackLabel::Spam) => 3,
        };
        (self.is_explicit(), self.seq, rank, self.day, &self.keys)
    }
}

fn is_zero_u32(v: &u32) -> bool {
    *v == 0
}

/// Recognized dedicated privacy-alias domains and `+tag` subaddresses.
fn looks_like_privacy_alias(address: &str) -> bool {
    const ALIAS_DOMAINS: &[&str] = &[
        "8shield.net",
        "addy.io",
        "aleeas.com",
        "anonaddy.com",
        "dmsg.net",
        "duck.com",
        "mozmail.com",
        "passinbox.com",
        "passmail.net",
        "privaterelay.appleid.com",
        "simplelogin.com",
        "slmail.me",
    ];
    let lower = address.trim().to_ascii_lowercase();
    let Some((local, domain)) = lower.rsplit_once('@') else {
        return false;
    };
    if let Some((_, tag)) = local.split_once('+')
        && (2..=32).contains(&tag.len())
    {
        return true;
    }
    if ALIAS_DOMAINS.binary_search(&domain).is_err()
        && !ALIAS_DOMAINS
            .iter()
            .any(|d| domain.len() > d.len() && domain.ends_with(&format!(".{d}")))
    {
        return false;
    }
    let base = local.split('+').next().unwrap_or(local);
    (5..=64).contains(&base.len()) && (base.contains('-') || base.contains('.'))
}
