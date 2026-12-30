//! Two-head `DMG6` heterogeneous bit-width statistical spam model (`262,560` bytes, ~256.4 KiB),
//! combining a **Tier-1 4-bit dual-head core LUT** (`229,376` slots at 1 byte/slot: `163,840` core
//! lexical, morphological affix, display-name, & URL-path unigrams + `40,960` adjacent bigrams +
//! `24,576` Top-8 cross-paragraph witness pairs) with a **Tier-2 2-bit dual-head residual &
//! syntactic LUT** (`65,536` slots packed 2 dual-head slots/byte in `32,768` bytes: `32,768`
//! orthogonal second-hash collision-cancellation unigrams + `32,768` 1-skip syntactic bigrams),
//! totaling **`294,912` dual-head feature slots**, plus 28-word opening lead-paragraph salience,
//! 24-word sliding-window burst pooling, and 32 collision-free document-level dense structural
//! weights, trained exclusively from public mail corpora via asymmetric quantized coordinate descent.
//!
//! Head 0 (`general`) scores spam against all wanted mail. Head 1 (`bulk`) acts as a Stage-2
//! confuser re-check trained to separate commercial/snowshoe spam carrying `List-Unsubscribe` from
//! legitimate newsletters, mailing lists, and automated service notices.

/// Payload byte budget after the 416-byte header (`2^18 = 262,144` bytes).
pub const PAYLOAD_BYTES: usize = 1 << 18;

/// Tier-1 Partition 1A: `[0..UNIGRAM_SLOTS)` (`163,840` 4+4-bit slots) holds subject (`s:`), body,
/// 4-char affixes (`pre:`, `suf:`), display-name (`fn:`), local-role (`loc:`), and URL-path (`up:`) unigrams.
pub const UNIGRAM_SLOTS: usize = 20 * 8_192;

/// Tier-1 Partition 1B: `[UNIGRAM_SLOTS..WITNESS_START)` (`40,960` 4+4-bit slots) holds adjacent
/// co-occurrence bigrams (`sp:`, `bp:`).
pub const BIGRAM_SLOTS: usize = 5 * 8_192;

/// Start index of Tier-1 Partition 1C (`[WITNESS_START..TIER1_SLOTS)`), holding Top-8
/// cross-paragraph witness qualification pairs.
pub const WITNESS_START: usize = UNIGRAM_SLOTS + BIGRAM_SLOTS;

/// Number of dedicated 4+4-bit long-range witness-pair slots (`24,576`).
pub const WITNESS_SLOTS: usize = 3 * 8_192;

/// Total 4+4-bit dual-head slots in Tier 1 (`229,376`, stored 1 byte per dual-head slot).
pub const TIER1_SLOTS: usize = WITNESS_START + WITNESS_SLOTS;

/// Byte length of Tier 1 inside the payload (`229,376` bytes).
pub const TIER1_BYTES: usize = TIER1_SLOTS;

/// Byte length of Tier 2 inside the payload (`32,768` bytes, packing 2 dual-head 2+2-bit slots/byte).
pub const TIER2_BYTES: usize = PAYLOAD_BYTES - TIER1_BYTES;

/// Total 2+2-bit dual-head slots in Tier 2 (`65,536`).
pub const TIER2_SLOTS: usize = TIER2_BYTES * 2;

/// Start slot index of Tier 2 (`229,376`).
pub const TIER2_START: usize = TIER1_SLOTS;

/// Tier-2 Partition 2A: `[TIER2_START..TIER2_SKIP_START)` (`32,768` 2+2-bit slots) holds
/// orthogonal second-hash unigrams (`h2s:`, `h2b:`) optimized strictly by post-quantization
/// discrete coordinate descent to cancel Tier-1 hash collisions and 4-bit rounding residuals.
pub const TIER2_H2_SLOTS: usize = 4 * 8_192;

/// Start slot index of Tier-2 Partition 2B (`[TIER2_SKIP_START..SLOTS)`).
pub const TIER2_SKIP_START: usize = TIER2_START + TIER2_H2_SLOTS;

/// Tier-2 Partition 2B: `[TIER2_SKIP_START..SLOTS)` (`32,768` 2+2-bit slots) holds 1-skip
/// syntactic phrase bigrams (`sks:`, `skb:`), trained jointly in Stage B alongside Tier-1
/// adjacent bigrams and Top-8 witness pairs.
pub const TIER2_SKIP_SLOTS: usize = TIER2_SLOTS - TIER2_H2_SLOTS;

/// Total dual-head feature slots across Tier 1 and Tier 2 (`294,912`).
pub const SLOTS: usize = TIER1_SLOTS + TIER2_SLOTS;

/// Maximum high-leverage unigram witnesses paired across the full message (`C(8, 2) = 28` pairs).
pub const TOP_WITNESSES: usize = 8;

/// 4-byte format tag at the beginning of `spam_words.bin`.
pub const TABLE_MAGIC: [u8; 4] = *b"DMG6";

/// Number of collision-free, length-invariant document-level dense features per head.
pub const DENSE_LEN: usize = 32;

/// Width (in informative body words) of the sliding burst-detection window.
pub const WINDOW_WORDS: usize = 24;

/// Width (in informative body words) of the opening lead-paragraph salience window.
pub const LEAD_WORDS: usize = 28;

/// Number of non-linear `f32` quantization centroids per Tier-1 4-bit head (`codebook[0] == 0.0`).
pub const CODEBOOK_LEN: usize = 16;

/// Number of non-linear quantization centroids per Tier-2 2-bit head (`cb2[0] == 0.0`).
pub const CODEBOOK2_LEN: usize = 4;

/// Exact binary scale (`3/4 = 0.75`) applied to Tier-2A orthogonal second-hash (`h2`) collision-
/// cancellation unigrams relative to Tier-2B 1-skip syntactic bigrams (`cb2` at full `1.0` scale).
pub const TIER2_H2_SCALE: f32 = 0.75;

/// Byte offset of `dense_general` (`[f32; DENSE_LEN]`) after the 32-byte scalar preamble.
pub const DENSE_GENERAL_OFFSET: usize = 32;

/// Byte offset of `dense_bulk` (`[f32; DENSE_LEN]`).
pub const DENSE_BULK_OFFSET: usize = DENSE_GENERAL_OFFSET + DENSE_LEN * 4;

/// Byte offset of `codebook_general` (`[f32; CODEBOOK_LEN]`).
pub const CB_GENERAL_OFFSET: usize = DENSE_BULK_OFFSET + DENSE_LEN * 4;

/// Byte offset of `codebook_bulk` (`[f32; CODEBOOK_LEN]`).
pub const CB_BULK_OFFSET: usize = CB_GENERAL_OFFSET + CODEBOOK_LEN * 4;

/// Header byte length: 32-byte preamble + `2 * 32` dense `f32` weights + `2 * 16` `f32` codebooks (`416` B).
pub const TABLE_HEADER: usize = CB_BULK_OFFSET + CODEBOOK_LEN * 4;

/// Total byte size of `spam_words.bin` (`262,560` bytes, ~256.4 KiB).
pub const TABLE_BYTES: usize = TABLE_HEADER + PAYLOAD_BYTES;

/// Embedded two-head heterogeneous 4-bit + 2-bit quantized feature table.
static TABLE: &[u8; TABLE_BYTES] = include_bytes!("spam_words.bin");

/// General threshold for a stranger's message.
pub const FOLD_FROM: f32 = 7.6;

/// Additional threshold for mail carrying list headers or linking to several domains.
pub const BULK_FOLD_FROM: f32 = 8.7;

/// For direct image-free solicitations, Head 0 must clear `DIRECT_FOLD_FROM` and Head 1 `DIRECT_BULK_FROM`.
pub const DIRECT_FOLD_FROM: f32 = 5.8;
pub const DIRECT_BULK_FROM: f32 = 4.8;

/// High-assurance ceiling above which even a domain-self-consistent unknown sender is folded
/// when both heads strongly agree the prose is blatant spam.
pub const SELF_CONSISTENT_FOLD_FROM: f32 = 9.3;

/// Reduced threshold applied when the receiving MX seals a newly-registered domain (`< 14` days old).
pub const NRD_FOLD_FROM: f32 = 3.0;

/// Maximum informative body words paired into Tier-1 adjacent bigrams.
pub const MAX_BODY_PAIR_WORDS: usize = 384;

/// Maximum informative body words projected into Tier-2 orthogonal double-hash & 1-skip bigrams.
pub const MAX_TIER2_BODY_WORDS: usize = 256;

/// Maximum opening informative body words emitting Tier-1 4-char morphological affixes (`pre:`, `suf:`).
pub const MAX_AFFIX_BODY_WORDS: usize = 32;

/// Extract ordered informative Tier-1 body unigram slots (up to 512) before deduplication, used by
/// [`lead_unigram_score_with`] and [`window_burst_excess_with`].
pub fn body_unigram_slots_ignoring(
    body: &[impl AsRef<str>],
    ignore: Option<&dyn Fn(&str) -> bool>,
) -> Vec<u32> {
    let keep = |word: &str| says_something(word) && !ignore.is_some_and(|skip| skip(word));
    body.iter()
        .map(AsRef::as_ref)
        .filter(|w| keep(w))
        .take(512)
        .map(|w| slot(w, false))
        .collect()
}

/// Extract sorted, deduplicated Tier-1 (4-bit lexical unigrams, 4-char morphological affixes,
/// & adjacent bigrams) and Tier-2 (2-bit orthogonal second-hash unigrams & 1-skip syntactic
/// bigrams) feature slots.
pub fn word_slots_ignoring(
    subject: &[impl AsRef<str>],
    body: &[impl AsRef<str>],
    ignore: Option<&dyn Fn(&str) -> bool>,
) -> Vec<u32> {
    let keep = |word: &str| says_something(word) && !ignore.is_some_and(|skip| skip(word));
    let mut slots = Vec::with_capacity(subject.len() * 3 + body.len().min(384) * 3 + 16);

    let mut prev2_subj: Option<&str> = None;
    let mut prev_subj: Option<&str> = None;
    for word in subject.iter().map(AsRef::as_ref).filter(|w| keep(w)) {
        slots.push(slot(word, true));
        slots.push(tier2_word_slot(word, true));
        if let Some([start, end]) = word_affixes(word) {
            slots.push(meta_slot(b"pre:", start));
            slots.push(meta_slot(b"suf:", end));
        }
        if let Some(prev) = prev_subj {
            slots.push(pair_slot(prev, word, true));
        }
        if let Some(prev2) = prev2_subj {
            slots.push(skip_pair_slot(prev2, word, true));
        }
        prev2_subj = prev_subj;
        prev_subj = Some(word);
    }

    let mut prev2_body: Option<&str> = None;
    let mut prev_body: Option<&str> = None;
    for (idx, word) in body
        .iter()
        .map(AsRef::as_ref)
        .filter(|w| keep(w))
        .enumerate()
    {
        slots.push(slot(word, false));
        if idx < MAX_TIER2_BODY_WORDS {
            slots.push(tier2_word_slot(word, false));
            if let Some(prev2) = prev2_body {
                slots.push(skip_pair_slot(prev2, word, false));
            }
        }
        if idx < MAX_AFFIX_BODY_WORDS
            && let Some([start, end]) = word_affixes(word)
        {
            slots.push(meta_slot(b"pre:", start));
            slots.push(meta_slot(b"suf:", end));
        }
        if idx < MAX_BODY_PAIR_WORDS
            && let Some(prev) = prev_body
        {
            slots.push(pair_slot(prev, word, false));
        }
        prev2_body = prev_body;
        prev_body = Some(word);
    }

    slots.sort_unstable();
    slots.dedup();
    slots
}

/// Extract normalized, deduplicated alphabetic URL-path segments (`up:`) from `urls` (capped at 12).
pub fn extract_url_path_words<'a>(urls: impl Iterator<Item = &'a str>) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for url in urls.take(24) {
        let Some(after_scheme) = url.find("://").map(|i| &url[i + 3..]) else {
            continue;
        };
        let Some(slash) = after_scheme.find('/') else {
            continue;
        };
        let path = after_scheme[slash + 1..]
            .split(['?', '#'])
            .next()
            .unwrap_or("");
        for seg in path.split(['/', '-', '_', '.']) {
            if !(3..=20).contains(&seg.len()) || !seg.bytes().all(|b| b.is_ascii_alphabetic()) {
                continue;
            }
            let lower = seg.to_ascii_lowercase();
            if matches!(
                lower.as_str(),
                "png" | "jpg" | "jpeg" | "gif" | "svg" | "webp" | "ico" | "css" | "woff"
            ) {
                continue;
            }
            if !out.contains(&lower) {
                out.push(lower);
                if out.len() >= 12 {
                    return out;
                }
            }
        }
    }
    out
}

/// Extract a pure-ASCII alphabetic sender local-part role (`loc:`) such as `promo`, `billing`, `noreply`.
pub fn sender_local_role(local: &str) -> Option<&str> {
    let base = local.split(['+', '.', '-', '_']).next().unwrap_or(local);
    ((3..=16).contains(&base.len()) && base.bytes().all(|b| b.is_ascii_alphabetic()))
        .then_some(base)
}

/// Merge sender display-name (`fn:`), sender local-part (`loc:`), and URL-path (`up:`) Tier-1
/// metadata slots into an existing sorted `slots` vector while maintaining sorted deduplicated
/// order.
pub fn extend_metadata_slots_ignoring(
    slots: &mut Vec<u32>,
    name_words: &[String],
    local_role: Option<&str>,
    url_path_words: &[String],
    ignore: Option<&dyn Fn(&str) -> bool>,
) {
    let keep = |word: &str| says_something(word) && !ignore.is_some_and(|skip| skip(word));
    let mut added = false;
    for w in name_words.iter().map(String::as_str).filter(|w| keep(w)) {
        slots.push(meta_slot(b"fn:", w));
        added = true;
    }
    if let Some(role) = local_role
        && keep(role)
    {
        slots.push(meta_slot(b"loc:", role));
        added = true;
    }
    for w in url_path_words
        .iter()
        .map(String::as_str)
        .filter(|w| keep(w))
    {
        slots.push(meta_slot(b"up:", w));
        added = true;
    }
    if added {
        slots.sort_unstable();
        slots.dedup();
    }
}

/// Merge sender display-name (`fn:`) metadata unigram slots into an existing sorted `slots`
/// vector while maintaining sorted deduplicated order.
pub fn extend_display_name_slots_ignoring(
    slots: &mut Vec<u32>,
    name_words: &[String],
    ignore: Option<&dyn Fn(&str) -> bool>,
) {
    extend_metadata_slots_ignoring(slots, name_words, None, &[], ignore);
}

/// Stable Latin character n-grams for longer terms. CJK bi- and trigrams
/// already come from the tokenizer.
pub fn word_affixes(word: &str) -> Option<[&str; 2]> {
    ((8..=26).contains(&word.len()) && word.bytes().all(|b| b.is_ascii_alphabetic()))
        .then(|| [&word[..4], &word[word.len() - 4..]])
}

/// Tier-1 4-bit slot (`[0..UNIGRAM_SLOTS)`) of a single word in the subject (`true`) or body (`false`).
pub fn slot(word: &str, in_subject: bool) -> u32 {
    let prefix: &[u8] = if in_subject { b"s:" } else { b"" };
    hash_slices(&[prefix, canonical_word(word).as_bytes()]) % (UNIGRAM_SLOTS as u32)
}

/// Tier-1 4-bit slot (`[0..UNIGRAM_SLOTS)`) of a metadata or affix token (`b"fn:"`, `b"loc:"`, `b"up:"`, `b"pre:"`, or `b"suf:"`).
pub fn meta_slot(prefix: &[u8], word: &str) -> u32 {
    hash_slices(&[prefix, canonical_word(word).as_bytes()]) % (UNIGRAM_SLOTS as u32)
}

/// Tier-1 4-bit slot (`[UNIGRAM_SLOTS..WITNESS_START)`) of an adjacent word pair.
pub fn pair_slot(first: &str, second: &str, in_subject: bool) -> u32 {
    let prefix: &[u8] = if in_subject { b"sp:" } else { b"bp:" };
    let a = canonical_word(first);
    let b = canonical_word(second);
    (UNIGRAM_SLOTS as u32)
        + (hash_slices(&[prefix, a.as_bytes(), b"\x1f", b.as_bytes()]) % (BIGRAM_SLOTS as u32))
}

/// Tier-1 4-bit slot (`[WITNESS_START..TIER1_SLOTS)`) of a canonical cross-paragraph witness pair.
pub fn witness_pair_slot(slot_a: u32, slot_b: u32) -> u32 {
    let (lo, hi) = if slot_a <= slot_b {
        (slot_a, slot_b)
    } else {
        (slot_b, slot_a)
    };
    (WITNESS_START as u32)
        + (hash_slices(&[b"wp:", &lo.to_le_bytes(), &hi.to_le_bytes()]) % (WITNESS_SLOTS as u32))
}

/// Tier-2 2-bit orthogonal second-hash slot (`[TIER2_START..TIER2_SKIP_START)`) of a word,
/// refined strictly by post-quantization discrete coordinate descent to cancel Tier-1 hash collisions.
pub fn tier2_word_slot(word: &str, in_subject: bool) -> u32 {
    let prefix: &[u8] = if in_subject { b"h2s:" } else { b"h2b:" };
    (TIER2_START as u32)
        + (hash_slices_alt(&[prefix, canonical_word(word).as_bytes()]) % (TIER2_H2_SLOTS as u32))
}

/// Tier-2 2-bit 1-skip syntactic bigram slot (`[TIER2_SKIP_START..SLOTS)`), pairing `(w[t], w[t+2])`.
pub fn skip_pair_slot(first: &str, second: &str, in_subject: bool) -> u32 {
    let prefix: &[u8] = if in_subject { b"sks:" } else { b"skb:" };
    let a = canonical_word(first);
    let b = canonical_word(second);
    (TIER2_SKIP_START as u32)
        + (hash_slices_alt(&[prefix, a.as_bytes(), b"\x1f", b.as_bytes()])
            % (TIER2_SKIP_SLOTS as u32))
}

/// A message contributes once per hashed pair slot, even when distinct pairs collide.
pub const MAX_WITNESS_PAIRS: usize = TOP_WITNESSES * (TOP_WITNESSES - 1) / 2;

pub fn witness_slots<'a>(top: &[u32], storage: &'a mut [u32; MAX_WITNESS_PAIRS]) -> &'a [u32] {
    let mut n = 0;
    for (i, &a) in top.iter().take(TOP_WITNESSES).enumerate() {
        for &b in top.iter().take(TOP_WITNESSES).skip(i + 1) {
            storage[n] = witness_pair_slot(a, b);
            n += 1;
        }
    }
    let slots = &mut storage[..n];
    slots.sort_unstable();
    let mut unique = 0;
    for i in 0..n {
        if unique == 0 || slots[i] != slots[unique - 1] {
            slots[unique] = slots[i];
            unique += 1;
        }
    }
    &slots[..unique]
}

/// The slot of a structural message feature (`st:<name>`), retained for caller compatibility.
pub fn struct_slot(feature: &str) -> u32 {
    hash_slices(&[b"st:", feature.as_bytes()]) % (UNIGRAM_SLOTS as u32)
}

fn canonical_word(word: &str) -> std::borrow::Cow<'_, str> {
    if word.contains('’') {
        word.replace('’', "'").into()
    } else {
        word.into()
    }
}

pub(crate) fn hash_slices(parts: &[&[u8]]) -> u32 {
    let mut hash = 0x811c_9dc5u32;
    for part in parts {
        for &byte in *part {
            hash = (hash ^ u32::from(byte)).wrapping_mul(0x0100_0193);
        }
    }
    hash ^= hash >> 15;
    hash = hash.wrapping_mul(0x2c1b_3c6d);
    hash ^= hash >> 13;
    hash
}

/// Statistically independent second hash family for Tier-2 double-hashing & skip-bigrams.
pub(crate) fn hash_slices_alt(parts: &[&[u8]]) -> u32 {
    let mut h = 0x9e37_79b9_7f4a_7c15u64;
    for part in parts {
        for &byte in *part {
            h = (h ^ u64::from(byte)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        }
    }
    h ^= h >> 30;
    h = h.wrapping_mul(0x94d0_49bb_1331_11eb);
    h ^= h >> 31;
    h as u32
}

/// Numbers and random identifiers are different in every message. Digits have become zeros here.
pub fn says_something(word: &str) -> bool {
    word.chars().any(char::is_alphabetic)
        && !(word.contains('0') && word.bytes().all(|b| b.is_ascii_hexdigit() || b == b'-'))
}

/// Count of Tier-1 unigram slots (`[0..UNIGRAM_SLOTS)`) in a sorted `slots` slice.
pub fn unigram_slot_count(sorted_slots: &[u32]) -> usize {
    sorted_slots.partition_point(|&s| (s as usize) < UNIGRAM_SLOTS)
}

/// End index of Tier-1 adjacent bigram slots (`[UNIGRAM_SLOTS..WITNESS_START)`) in a sorted `slots` slice.
pub fn bigram_slot_end(sorted_slots: &[u32]) -> usize {
    sorted_slots.partition_point(|&s| (s as usize) < WITNESS_START)
}

/// Start index of Tier-2 2-bit slots (`[TIER2_START..SLOTS)`) in a sorted `slots` slice.
pub fn tier2_slot_start(sorted_slots: &[u32]) -> usize {
    sorted_slots.partition_point(|&s| (s as usize) < TIER2_START)
}

/// Start index of Tier-2 1-skip bigram slots (`[TIER2_SKIP_START..SLOTS)`) in a sorted `slots` slice.
pub fn tier2_skip_start(sorted_slots: &[u32]) -> usize {
    sorted_slots.partition_point(|&s| (s as usize) < TIER2_SKIP_START)
}

/// Sublinear length normalization `1 / sqrt(max(N, 10))` so short 5-15 word spam pitches retain
/// discrimination without penalizing 18-40 word emails or letting 300-word newsletters overflow.
pub fn length_factor(unigram_count: usize) -> f32 {
    1.0 / (unigram_count.max(10) as f32).sqrt()
}

/// Normalization factor for `pair_count` cross-paragraph witness pairs (`0.55 / sqrt(pairs + 4)`).
pub fn witness_length_factor(pair_count: usize) -> f32 {
    0.55 / ((pair_count + 4) as f32).sqrt()
}

#[inline]
fn consider_witness(top: &mut [(f32, u32); TOP_WITNESSES], len: &mut usize, s: u32, aw: f32) {
    if aw < 0.70 {
        return;
    }
    if *len < TOP_WITNESSES {
        top[*len] = (aw, s);
        *len += 1;
        return;
    }
    let mut min_idx = 0usize;
    for i in 1..TOP_WITNESSES {
        if top[i].0 < top[min_idx].0 || (top[i].0 == top[min_idx].0 && top[i].1 > top[min_idx].1) {
            min_idx = i;
        }
    }
    if aw > top[min_idx].0 || (aw == top[min_idx].0 && s < top[min_idx].1) {
        top[min_idx] = (aw, s);
    }
}

/// Select up to [`TOP_WITNESSES`] (`8`) active Tier-1 unigram slots with largest `|weight| >= 0.70`
/// (breaking ties deterministically by smaller `slot_id`), then sort the chosen slot IDs ascending.
pub fn select_top_witnesses_with<F: Fn(u32) -> f32>(
    unigram_slots: &[u32],
    abs_weight_of: F,
    out: &mut [u32; TOP_WITNESSES],
) -> usize {
    let mut top = [(0.0f32, u32::MAX); TOP_WITNESSES];
    let mut len = 0usize;
    for &s in unigram_slots {
        consider_witness(&mut top, &mut len, s, abs_weight_of(s));
    }
    for i in 0..len {
        out[i] = top[i].1;
    }
    out[..len].sort_unstable();
    len
}

/// Positional salience excess over the opening `LEAD_WORDS` (`28`) informative body tokens
/// when a message exceeds `LEAD_WORDS`, preventing a long legal or quoted footer from diluting
/// an opening spam pitch without double-counting short messages.
pub fn lead_unigram_score_with<F: Fn(u32) -> f32>(
    body_seq: &[u32],
    doc_unigram_score: f32,
    weight_of: F,
) -> f32 {
    if body_seq.len() <= LEAD_WORDS {
        return 0.0;
    }
    let mut seen = [u32::MAX; LEAD_WORDS];
    let mut seen_len = 0usize;
    let mut sum = 0.0f32;
    for &s in &body_seq[..LEAD_WORDS] {
        if !seen[..seen_len].contains(&s) {
            seen[seen_len] = s;
            seen_len += 1;
            sum += weight_of(s);
        }
    }
    let lead_score = sum / (seen_len.max(10) as f32).sqrt();
    (lead_score - doc_unigram_score.max(2.4)).max(0.0)
}

/// Monotone localized burst excess over `WINDOW_WORDS`-word windows when a message exceeds one window.
/// Within each window, duplicate slots count only once so repeating a single word cannot inflate it.
pub fn window_burst_excess_with<F: Fn(u32) -> f32>(
    body_seq: &[u32],
    doc_unigram_score: f32,
    weight_of: F,
) -> f32 {
    if body_seq.len() <= WINDOW_WORDS {
        return 0.0;
    }
    let inv_win = 1.0 / (WINDOW_WORDS as f32).sqrt();
    let mut max_sum = f32::NEG_INFINITY;
    let mut start = 0usize;
    loop {
        let end = (start + WINDOW_WORDS).min(body_seq.len());
        let slice = &body_seq[end - WINDOW_WORDS..end];
        let mut seen = [u32::MAX; WINDOW_WORDS];
        let mut seen_len = 0usize;
        let mut sum = 0.0f32;
        for &s in slice {
            if !seen[..seen_len].contains(&s) {
                seen[seen_len] = s;
                seen_len += 1;
                sum += weight_of(s);
            }
        }
        if sum > max_sum {
            max_sum = sum;
        }
        if end == body_seq.len() {
            break;
        }
        start += 4;
    }
    let peak = max_sum * inv_win;
    (peak - doc_unigram_score.max(3.6)).max(0.0)
}

/// Fixed-point preamble codecs shared between training and runtime evaluation.
#[inline]
pub fn encode_const_i16(v: f32) -> i16 {
    (v * 1024.0)
        .round()
        .clamp(f32::from(i16::MIN), f32::from(i16::MAX)) as i16
}

#[inline]
pub fn decode_const_i16(raw: i16) -> f32 {
    f32::from(raw) / 1024.0
}

#[inline]
pub fn encode_unit_u16(v: f32) -> u16 {
    (v * 16384.0).round().clamp(0.0, f32::from(u16::MAX)) as u16
}

#[inline]
pub fn decode_unit_u16(raw: u16) -> f32 {
    f32::from(raw) / 16384.0
}

#[inline]
pub fn encode_scale_u16(v: f32) -> u16 {
    (v * 4096.0).round().clamp(1.0, f32::from(u16::MAX)) as u16
}

#[inline]
pub fn decode_scale_u16(raw: u16) -> f32 {
    if raw == 0 {
        1.0
    } else {
        f32::from(raw) / 4096.0
    }
}

#[inline]
pub fn encode_cb2_i16(v: f32) -> i16 {
    (v * 2048.0)
        .round()
        .clamp(f32::from(i16::MIN), f32::from(i16::MAX)) as i16
}

#[inline]
pub fn decode_cb2_i16(raw: i16) -> f32 {
    f32::from(raw) / 2048.0
}

#[inline]
fn read_i16(table: &[u8], at: usize) -> i16 {
    i16::from_le_bytes([table[at], table[at + 1]])
}

#[inline]
fn read_u16(table: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([table[at], table[at + 1]])
}

#[inline]
fn read_f32(table: &[u8], at: usize) -> f32 {
    f32::from_le_bytes([table[at], table[at + 1], table[at + 2], table[at + 3]])
}

#[inline]
fn load_codebook(table: &[u8], base: usize) -> [f32; CODEBOOK_LEN] {
    let mut cb = [0.0f32; CODEBOOK_LEN];
    for (i, dst) in cb.iter_mut().enumerate() {
        *dst = read_f32(table, base + 4 * i);
    }
    cb
}

#[inline]
fn load_codebook2(table: &[u8], base: usize) -> [f32; CODEBOOK2_LEN] {
    [
        0.0,
        decode_cb2_i16(read_i16(table, base)),
        decode_cb2_i16(read_i16(table, base + 2)),
        decode_cb2_i16(read_i16(table, base + 4)),
    ]
}

fn dense_dot(table: &[u8], base: usize, mut mask: u32) -> f32 {
    let mut sum = 0.0f32;
    while mask != 0 {
        let bit = mask.trailing_zeros() as usize;
        sum += read_f32(table, base + 4 * bit);
        mask &= mask - 1;
    }
    sum
}

/// Evaluate `(general_log_odds, bulk_confuser_log_odds)` against an explicit `DMG6` byte slice.
pub fn spam_scores_full_from_bytes(
    table: &[u8],
    slots: &[u32],
    body_unigram_seq: &[u32],
    dense_mask: u32,
) -> (f32, f32) {
    if table.len() != TABLE_BYTES || table[..4] != TABLE_MAGIC {
        return (f32::NEG_INFINITY, f32::NEG_INFINITY);
    }
    let const_general = decode_const_i16(read_i16(table, 4));
    let const_bulk = decode_const_i16(read_i16(table, 6));
    let win_general = decode_unit_u16(read_u16(table, 8));
    let win_bulk = decode_unit_u16(read_u16(table, 10));
    let lead_general = decode_unit_u16(read_u16(table, 12));
    let lead_bulk = decode_unit_u16(read_u16(table, 14));
    let inter_scale_gen = decode_scale_u16(read_u16(table, 16));
    let inter_scale_bulk = decode_scale_u16(read_u16(table, 18));
    let cb2_gen = load_codebook2(table, 20);
    let cb2_bulk = load_codebook2(table, 26);

    let cb_gen = load_codebook(table, CB_GENERAL_OFFSET);
    let cb_bulk = load_codebook(table, CB_BULK_OFFSET);
    let tier1_bytes = &table[TABLE_HEADER..TABLE_HEADER + TIER1_BYTES];
    let tier2_bytes = &table[TABLE_HEADER + TIER1_BYTES..];

    let mut unigram_count = 0usize;
    let mut u_gen = 0.0f32;
    let mut u_bulk = 0.0f32;
    let mut b_gen = 0.0f32;
    let mut b_bulk = 0.0f32;
    let mut t2_lex_gen = 0.0f32;
    let mut t2_lex_bulk = 0.0f32;
    let mut t2_skip_gen = 0.0f32;
    let mut t2_skip_bulk = 0.0f32;
    let mut top_witnesses = [(0.0f32, u32::MAX); TOP_WITNESSES];
    let mut w_count = 0usize;

    for &s in slots {
        let idx = s as usize;
        if idx < UNIGRAM_SLOTS {
            unigram_count += 1;
            let packed = tier1_bytes[idx];
            let g = cb_gen[usize::from(packed & 0x0F)];
            u_gen += g;
            u_bulk += cb_bulk[usize::from(packed >> 4)];
            consider_witness(&mut top_witnesses, &mut w_count, s, g.abs());
        } else if idx < WITNESS_START {
            let packed = tier1_bytes[idx];
            b_gen += cb_gen[usize::from(packed & 0x0F)];
            b_bulk += cb_bulk[usize::from(packed >> 4)];
        } else if (TIER2_START..SLOTS).contains(&idx) {
            let t2 = idx - TIER2_START;
            let byte = tier2_bytes[t2 >> 1];
            let nib = if (t2 & 1) == 0 {
                byte & 0x0F
            } else {
                byte >> 4
            };
            let g = cb2_gen[usize::from(nib & 0x03)];
            let b = cb2_bulk[usize::from((nib >> 2) & 0x03)];
            if idx < TIER2_SKIP_START {
                t2_lex_gen += g;
                t2_lex_bulk += b;
            } else {
                t2_skip_gen += g;
                t2_skip_bulk += b;
            }
        }
    }

    let factor = length_factor(unigram_count);
    b_gen *= inter_scale_gen;
    b_bulk *= inter_scale_bulk;
    b_gen += t2_skip_gen;
    b_bulk += t2_skip_bulk;

    // Top-8 Cross-Paragraph Witness Qualification Pairs (`[WITNESS_START..TIER1_SLOTS)`).
    let mut w_gen = 0.0f32;
    let mut w_bulk = 0.0f32;
    if w_count >= 2 {
        let mut witnesses = [0u32; TOP_WITNESSES];
        for i in 0..w_count {
            witnesses[i] = top_witnesses[i].1;
        }
        witnesses[..w_count].sort_unstable();
        let mut storage = [0; MAX_WITNESS_PAIRS];
        let pairs = witness_slots(&witnesses[..w_count], &mut storage);
        let w_factor = witness_length_factor(pairs.len());
        for &ws in pairs {
            let packed = tier1_bytes[ws as usize];
            w_gen += cb_gen[usize::from(packed & 0x0F)];
            w_bulk += cb_bulk[usize::from(packed >> 4)];
        }
        w_gen *= inter_scale_gen * w_factor;
        w_bulk *= inter_scale_bulk * w_factor;
    }

    let doc_u_gen = (u_gen + t2_lex_gen * TIER2_H2_SCALE) * factor;
    let doc_u_bulk = (u_bulk + t2_lex_bulk * TIER2_H2_SCALE) * factor;

    let (lead_gen, lead_b) =
        if (lead_general > 0.0 || lead_bulk > 0.0) && body_unigram_seq.len() > LEAD_WORDS {
            let mut seen = [u32::MAX; LEAD_WORDS];
            let mut seen_len = 0usize;
            let mut sum_g = 0.0f32;
            let mut sum_b = 0.0f32;
            for &s in &body_unigram_seq[..LEAD_WORDS] {
                if !seen[..seen_len].contains(&s) {
                    seen[seen_len] = s;
                    seen_len += 1;
                    let idx = (s as usize) % TIER1_BYTES;
                    let packed = tier1_bytes[idx];
                    sum_g += cb_gen[usize::from(packed & 0x0F)];
                    sum_b += cb_bulk[usize::from(packed >> 4)];
                }
            }
            let inv = 1.0 / (seen_len.max(10) as f32).sqrt();
            let lg = if lead_general > 0.0 {
                lead_general * (sum_g * inv - doc_u_gen.max(2.4)).max(0.0)
            } else {
                0.0
            };
            let lb = if lead_bulk > 0.0 {
                lead_bulk * (sum_b * inv - doc_u_bulk.max(2.4)).max(0.0)
            } else {
                0.0
            };
            (lg, lb)
        } else {
            (0.0, 0.0)
        };

    let (burst_gen, burst_bulk) =
        if (win_general > 0.0 || win_bulk > 0.0) && body_unigram_seq.len() > WINDOW_WORDS {
            let inv_win = 1.0 / (WINDOW_WORDS as f32).sqrt();
            let mut max_g = f32::NEG_INFINITY;
            let mut max_b = f32::NEG_INFINITY;
            let mut start = 0usize;
            loop {
                let end = (start + WINDOW_WORDS).min(body_unigram_seq.len());
                let slice = &body_unigram_seq[end - WINDOW_WORDS..end];
                let mut seen = [u32::MAX; WINDOW_WORDS];
                let mut seen_len = 0usize;
                let mut sum_g = 0.0f32;
                let mut sum_b = 0.0f32;
                for &s in slice {
                    if !seen[..seen_len].contains(&s) {
                        seen[seen_len] = s;
                        seen_len += 1;
                        let idx = (s as usize) % TIER1_BYTES;
                        let packed = tier1_bytes[idx];
                        sum_g += cb_gen[usize::from(packed & 0x0F)];
                        sum_b += cb_bulk[usize::from(packed >> 4)];
                    }
                }
                if sum_g > max_g {
                    max_g = sum_g;
                }
                if sum_b > max_b {
                    max_b = sum_b;
                }
                if end == body_unigram_seq.len() {
                    break;
                }
                start += 4;
            }
            let bg = if win_general > 0.0 {
                win_general * (max_g * inv_win - doc_u_gen.max(3.6)).max(0.0)
            } else {
                0.0
            };
            let bb = if win_bulk > 0.0 {
                win_bulk * (max_b * inv_win - doc_u_bulk.max(3.6)).max(0.0)
            } else {
                0.0
            };
            (bg, bb)
        } else {
            (0.0, 0.0)
        };

    let d_gen = dense_dot(table, DENSE_GENERAL_OFFSET, dense_mask);
    let d_bulk = dense_dot(table, DENSE_BULK_OFFSET, dense_mask);

    (
        const_general + doc_u_gen + b_gen * factor + w_gen + lead_gen + burst_gen + d_gen,
        const_bulk + doc_u_bulk + b_bulk * factor + w_bulk + lead_b + burst_bulk + d_bulk,
    )
}

/// Evaluate `(general_log_odds, bulk_confuser_log_odds)` using word slots alone.
pub fn spam_scores_from_bytes(table: &[u8], slots: &[u32]) -> (f32, f32) {
    spam_scores_full_from_bytes(table, slots, &[], 0)
}

/// Return `(general_log_odds, bulk_confuser_log_odds)` for `slots`, `body_unigram_seq`, and `dense_mask`.
pub fn spam_scores_full(slots: &[u32], body_unigram_seq: &[u32], dense_mask: u32) -> (f32, f32) {
    spam_scores_full_from_bytes(TABLE, slots, body_unigram_seq, dense_mask)
}

/// Return `(general_log_odds, bulk_confuser_log_odds)` for `slots`.
pub fn spam_scores(slots: &[u32]) -> (f32, f32) {
    spam_scores_from_bytes(TABLE, slots)
}

/// Stage-1 general log-odds that a message with these feature slots is spam.
pub fn spam_log_odds(slots: &[u32]) -> f32 {
    spam_scores(slots).0
}

/// Margins are in log-odds units. A commercial digest needs support from
/// both heads. A combination of independent sender and content signals is
/// stronger than spelling alone, especially for short messages.
pub fn fold_margin(
    general: f32,
    bulk: f32,
    dense_mask: u32,
    bulk_mail: bool,
    direct: bool,
    new_domain: bool,
) -> f32 {
    use crate::policy::*;
    let identity = dense_mask
        & (DENSE_ABUSE_GTLD
            | DENSE_PROMO_GTLD
            | DENSE_REPLY_TO_FREEMAIL_DIFF
            | DENSE_GENERATED_SENDER
            | DENSE_EDGE_HELO_OR_PTR)
        != 0;
    let content = dense_mask
        & (DENSE_LINK_ABUSE_OR_PROMO_GTLD
            | DENSE_SCAM_SOLICITATION
            | DENSE_HIDDEN_HEAVY
            | DENSE_CRYPTO_DEMAND
            | DENSE_OFF_PLATFORM_CONTACT
            | DENSE_TRACKING_B64_PHP)
        != 0;
    let mut margin = if bulk_mail {
        (general - FOLD_FROM).min(bulk - BULK_FOLD_FROM)
    } else if direct {
        (general - FOLD_FROM).max((general - DIRECT_FOLD_FROM).min(bulk - DIRECT_BULK_FROM))
    } else {
        general - FOLD_FROM
    };
    if identity
        && content
        && dense_mask
            & (DENSE_ABUSE_GTLD
                | DENSE_CRYPTO_DEMAND
                | DENSE_SCAM_SOLICITATION
                | DENSE_HIDDEN_HEAVY)
            != 0
    {
        margin = margin.max(general.min(bulk) - DIRECT_BULK_FROM);
    } else if !identity && !content {
        // Without supporting evidence, demand stronger agreement on
        // newsletters and plain, direct mail. Preserve the general cutoff.
        if bulk_mail {
            margin -= 0.8;
        } else if direct {
            margin = (general - FOLD_FROM).max(margin - 0.5);
        }
    }
    if new_domain {
        margin = margin.max(general.min(bulk) - NRD_FOLD_FROM);
    }
    margin
}

/// True when an unknown self-consistent domain sends prose so strongly matching spam on both heads
/// that transactional protection yields.
pub(crate) fn reads_like_self_consistent_spam(
    slots: &[u32],
    body_unigram_seq: &[u32],
    dense_mask: u32,
) -> bool {
    let (general, bulk) = spam_scores_full(slots, body_unigram_seq, dense_mask);
    general >= SELF_CONSISTENT_FOLD_FROM && bulk >= SELF_CONSISTENT_FOLD_FROM
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn pairs_use_one_weight_per_hash_slot() {
        let mut slots = [0; MAX_WITNESS_PAIRS];
        let actual = witness_slots(&[7, 9, 7, 9], &mut slots);
        assert_eq!(actual.len(), 3);
        assert!(actual.windows(2).all(|w| w[0] < w[1]));
        assert_eq!(witness_slots(&[], &mut slots).len(), 0);
    }

    #[test]
    fn heterogeneous_tier_partitions_fill_exact_payload() {
        assert_eq!(TIER1_BYTES + TIER2_BYTES, PAYLOAD_BYTES);
        assert_eq!(TABLE_HEADER + PAYLOAD_BYTES, 262_560);
        assert_eq!(SLOTS, 294_912);
    }

    #[test]
    fn spam_scores_accepts_unsorted_and_out_of_range_slots() {
        let sorted = word_slots_ignoring(&["urgent", "bonus"], &["claim", "your", "prize"], None);
        let mut reversed = sorted.clone();
        reversed.reverse();
        assert_eq!(spam_scores(&reversed), spam_scores(&sorted));

        reversed.push(SLOTS as u32);
        reversed.push(u32::MAX);
        assert_eq!(spam_scores(&reversed), spam_scores(&sorted));
    }
}
