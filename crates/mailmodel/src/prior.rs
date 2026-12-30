//! Two-head `DMG5` statistical spam model with `2^18 = 262,144` packed 4-bit dual-head slots,
//! Top-8 cross-paragraph witness qualification pairs, 28-word lead-paragraph positional salience,
//! 24-word sliding-window burst pooling, and 32 collision-free document-level dense structural
//! weights, learned exclusively from public mail corpora via asymmetric quantized coordinate descent.
//!
//! Head 0 (`general`, low nibble) scores spam against all wanted mail. Head 1 (`bulk`, high nibble)
//! acts as a Stage-2 confuser re-check trained to separate commercial/snowshoe spam carrying
//! `List-Unsubscribe` from legitimate newsletters, mailing lists, and automated service notices.

/// Bits of a slot index (`2^18 = 262,144` dual-head 4-bit slots).
pub const SLOT_BITS: u32 = 18;

/// Total feature slots in the table (`180,224` unigrams + `49,152` bigrams + `32,768` witness pairs).
pub const SLOTS: usize = 1 << SLOT_BITS;

/// Partition 1: `[0..UNIGRAM_SLOTS)` holds subject, body, display-name (`fn:`), and URL-path (`up:`) unigrams.
pub const UNIGRAM_SLOTS: usize = 11 * (SLOTS / 16);

/// Partition 2: `[UNIGRAM_SLOTS..WITNESS_START)` holds adjacent co-occurrence bigrams.
pub const BIGRAM_SLOTS: usize = 3 * (SLOTS / 16);

/// Start index of Partition 3 (`[WITNESS_START..SLOTS)`), holding Top-8 cross-paragraph witness pairs.
pub const WITNESS_START: usize = UNIGRAM_SLOTS + BIGRAM_SLOTS;

/// Number of dedicated long-range witness-pair slots (`32,768`).
pub const WITNESS_SLOTS: usize = SLOTS - WITNESS_START;

/// Maximum high-leverage unigram witnesses paired across the full message (`C(8, 2) = 28` pairs).
pub const TOP_WITNESSES: usize = 8;

/// 4-byte format tag at the beginning of `spam_words.bin`.
pub const TABLE_MAGIC: [u8; 4] = *b"DMG5";

/// Number of collision-free, length-invariant document-level dense features per head.
pub const DENSE_LEN: usize = 32;

/// Width (in informative body words) of the sliding burst-detection window.
pub const WINDOW_WORDS: usize = 24;

/// Width (in informative body words) of the opening lead-paragraph salience window.
pub const LEAD_WORDS: usize = 28;

/// Number of non-linear `f32` quantization centroids per 4-bit head (`codebook[0]` is always `0.0`).
pub const CODEBOOK_LEN: usize = 16;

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

/// Total byte size of `spam_words.bin` (`262,560` bytes, ~256.4 KiB: 1 packed byte per dual-head slot).
pub const TABLE_BYTES: usize = TABLE_HEADER + SLOTS;

/// Embedded two-head 4-bit quantized feature table.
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

/// Maximum informative body words paired into adjacent bigrams.
pub const MAX_BODY_PAIR_WORDS: usize = 384;

/// Extract ordered informative body unigram slots (up to 512) before deduplication, used by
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

/// Extract sorted, deduplicated unigram and adjacent-bigram slots from subject and body tokens.
pub fn word_slots_ignoring(
    subject: &[impl AsRef<str>],
    body: &[impl AsRef<str>],
    ignore: Option<&dyn Fn(&str) -> bool>,
) -> Vec<u32> {
    let keep = |word: &str| says_something(word) && !ignore.is_some_and(|skip| skip(word));
    let mut slots = Vec::with_capacity(subject.len() * 2 + body.len().min(384) * 2 + 16);

    let mut prev_subj: Option<&str> = None;
    for word in subject.iter().map(AsRef::as_ref).filter(|w| keep(w)) {
        slots.push(slot(word, true));
        if let Some([start, end]) = word_affixes(word) {
            slots.push(meta_slot(b"pre:", start));
            slots.push(meta_slot(b"suf:", end));
        }
        if let Some(prev) = prev_subj {
            slots.push(pair_slot(prev, word, true));
        }
        prev_subj = Some(word);
    }

    let mut prev_body: Option<&str> = None;
    for (idx, word) in body
        .iter()
        .map(AsRef::as_ref)
        .filter(|w| keep(w))
        .enumerate()
    {
        slots.push(slot(word, false));
        if idx < 32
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

/// Merge sender display-name (`fn:`), sender local-part (`loc:`), and URL-path (`up:`) metadata
/// unigram slots into an existing sorted `slots` vector while maintaining sorted deduplicated order.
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
/// already come from the tokenizer. Limit high frequency prose to the lead.
pub fn word_affixes(word: &str) -> Option<[&str; 2]> {
    ((8..=26).contains(&word.len()) && word.bytes().all(|b| b.is_ascii_alphabetic()))
        .then(|| [&word[..4], &word[word.len() - 4..]])
}

/// The slot of a single word in the subject (`in_subject == true`) or body (`false`).
pub fn slot(word: &str, in_subject: bool) -> u32 {
    let prefix: &[u8] = if in_subject { b"s:" } else { b"" };
    hash_slices(&[prefix, canonical_word(word).as_bytes()]) % (UNIGRAM_SLOTS as u32)
}

/// The unigram slot of a generalizable metadata token (`b"fn:"` display name or `b"up:"` URL path).
pub fn meta_slot(prefix: &[u8], word: &str) -> u32 {
    hash_slices(&[prefix, canonical_word(word).as_bytes()]) % (UNIGRAM_SLOTS as u32)
}

/// The slot of an adjacent word pair (co-occurrence bigram) in the subject or body,
/// mapped into `[UNIGRAM_SLOTS..WITNESS_START)`.
pub fn pair_slot(first: &str, second: &str, in_subject: bool) -> u32 {
    let prefix: &[u8] = if in_subject { b"sp:" } else { b"bp:" };
    let a = canonical_word(first);
    let b = canonical_word(second);
    (UNIGRAM_SLOTS as u32)
        + (hash_slices(&[prefix, a.as_bytes(), b"\x1f", b.as_bytes()]) % (BIGRAM_SLOTS as u32))
}

/// The slot of a canonical cross-paragraph witness pair `(slot_a < slot_b)`, mapped into
/// `[WITNESS_START..SLOTS)` so witness interactions never collide with unigrams or adjacent bigrams.
pub fn witness_pair_slot(slot_a: u32, slot_b: u32) -> u32 {
    let (lo, hi) = if slot_a <= slot_b {
        (slot_a, slot_b)
    } else {
        (slot_b, slot_a)
    };
    (WITNESS_START as u32)
        + (hash_slices(&[b"wp:", &lo.to_le_bytes(), &hi.to_le_bytes()]) % (WITNESS_SLOTS as u32))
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

/// Numbers and random identifiers are different in every message. Digits have become zeros here.
pub fn says_something(word: &str) -> bool {
    word.chars().any(char::is_alphabetic)
        && !(word.contains('0') && word.bytes().all(|b| b.is_ascii_hexdigit() || b == b'-'))
}

/// Count of unigram slots (`[0..UNIGRAM_SLOTS)`) in a sorted `slots` slice.
pub fn unigram_slot_count(sorted_slots: &[u32]) -> usize {
    sorted_slots.partition_point(|&s| (s as usize) < UNIGRAM_SLOTS)
}

/// End index of adjacent bigram slots (`[UNIGRAM_SLOTS..WITNESS_START)`) in a sorted `slots` slice.
pub fn bigram_slot_end(sorted_slots: &[u32]) -> usize {
    sorted_slots.partition_point(|&s| (s as usize) < WITNESS_START)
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

/// Select up to [`TOP_WITNESSES`] (`8`) active unigram slots with largest `|weight| >= 0.70`
/// (breaking ties deterministically by smaller `slot_id`), then sort the chosen slot IDs ascending.
pub fn select_top_witnesses_with<F: Fn(u32) -> f32>(
    unigram_slots: &[u32],
    abs_weight_of: F,
    out: &mut [u32; TOP_WITNESSES],
) -> usize {
    let mut top = [(0.0f32, u32::MAX); TOP_WITNESSES];
    let mut len = 0usize;
    for &s in unigram_slots {
        let aw = abs_weight_of(s);
        if aw < 0.70 {
            continue;
        }
        if len < TOP_WITNESSES {
            top[len] = (aw, s);
            len += 1;
            continue;
        }
        // Find current weakest entry (smallest `aw`, or largest `slot` on exact tie).
        let mut min_idx = 0usize;
        for i in 1..TOP_WITNESSES {
            if top[i].0 < top[min_idx].0
                || (top[i].0 == top[min_idx].0 && top[i].1 > top[min_idx].1)
            {
                min_idx = i;
            }
        }
        if aw > top[min_idx].0 || (aw == top[min_idx].0 && s < top[min_idx].1) {
            top[min_idx] = (aw, s);
        }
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

fn dense_dot(table: &[u8], base: usize, mut mask: u32) -> f32 {
    let mut sum = 0.0f32;
    while mask != 0 {
        let bit = mask.trailing_zeros() as usize;
        sum += read_f32(table, base + 4 * bit);
        mask &= mask - 1;
    }
    sum
}

#[inline]
fn read_inter_scale(table: &[u8], at: usize) -> f32 {
    let raw = u16::from_le_bytes([table[at], table[at + 1]]);
    if raw == 0 {
        1.0
    } else {
        f32::from(raw) / 4096.0
    }
}

/// Evaluate `(general_log_odds, bulk_confuser_log_odds)` against an explicit `DMG5` byte slice.
pub fn spam_scores_full_from_bytes(
    table: &[u8],
    slots: &[u32],
    body_unigram_seq: &[u32],
    dense_mask: u32,
) -> (f32, f32) {
    if table.len() != TABLE_BYTES || table[..4] != TABLE_MAGIC {
        return (f32::NEG_INFINITY, f32::NEG_INFINITY);
    }
    let const_general = read_f32(table, 4);
    let const_bulk = read_f32(table, 8);
    let win_general = read_f32(table, 12);
    let win_bulk = read_f32(table, 16);
    let lead_general = read_f32(table, 20);
    let lead_bulk = read_f32(table, 24);
    let inter_scale_gen = read_inter_scale(table, 28);
    let inter_scale_bulk = read_inter_scale(table, 30);

    let cb_gen = load_codebook(table, CB_GENERAL_OFFSET);
    let cb_bulk = load_codebook(table, CB_BULK_OFFSET);
    let packed_slots = &table[TABLE_HEADER..];

    let unigram_end = unigram_slot_count(slots);
    let bigram_end = bigram_slot_end(slots);
    let factor = length_factor(unigram_end);

    let mut u_gen = 0.0f32;
    let mut u_bulk = 0.0f32;
    for &s in &slots[..unigram_end] {
        let packed = packed_slots[(s as usize) & (SLOTS - 1)];
        let q_g = usize::from(packed & 0x0F);
        let q_b = usize::from(packed >> 4);
        u_gen += cb_gen[q_g];
        u_bulk += cb_bulk[q_b];
    }

    let mut b_gen = 0.0f32;
    let mut b_bulk = 0.0f32;
    for &s in &slots[unigram_end..bigram_end] {
        let packed = packed_slots[(s as usize) & (SLOTS - 1)];
        b_gen += cb_gen[usize::from(packed & 0x0F)];
        b_bulk += cb_bulk[usize::from(packed >> 4)];
    }
    b_gen *= inter_scale_gen;
    b_bulk *= inter_scale_bulk;

    // Top-8 Cross-Paragraph Witness Qualification Pairs (`[WITNESS_START..SLOTS)`).
    let mut witnesses = [0u32; TOP_WITNESSES];
    let w_count = select_top_witnesses_with(
        &slots[..unigram_end],
        |s| {
            let packed = packed_slots[(s as usize) & (SLOTS - 1)];
            cb_gen[usize::from(packed & 0x0F)].abs()
        },
        &mut witnesses,
    );
    let mut w_gen = 0.0f32;
    let mut w_bulk = 0.0f32;
    if w_count >= 2 {
        let mut storage = [0; MAX_WITNESS_PAIRS];
        let pairs = witness_slots(&witnesses[..w_count], &mut storage);
        let w_factor = witness_length_factor(pairs.len());
        for &ws in pairs {
            let packed = packed_slots[ws as usize];
            w_gen += cb_gen[usize::from(packed & 0x0f)];
            w_bulk += cb_bulk[usize::from(packed >> 4)];
        }
        w_gen *= inter_scale_gen * w_factor;
        w_bulk *= inter_scale_bulk * w_factor;
    }

    let doc_u_gen = u_gen * factor;
    let doc_u_bulk = u_bulk * factor;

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
                    let packed = packed_slots[(s as usize) & (SLOTS - 1)];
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
                        let packed = packed_slots[(s as usize) & (SLOTS - 1)];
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
}
