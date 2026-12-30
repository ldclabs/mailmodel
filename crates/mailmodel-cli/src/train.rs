//! Train the two-head `DMG6` heterogeneous bit-width (`229,376` 4+4-bit core slots + `65,536`
//! 2+2-bit wide low-collision slots = `294,912` dual-head slots in `262,560` bytes) table of spam
//! wording, morphological affixes, 1-skip syntactic bigrams, Top-8 cross-paragraph witness
//! qualification pairs, opening lead-paragraph salience, sliding-window burst pooling, and 32
//! document-level dense structural features strictly from public corpora via joint two-stage
//! asymmetric quantized coordinate descent.
//!
//! ```text
//! cargo run -p mailmodel-cli --profile fast -- train \
//!     --ham lists/dev.mbox --ham corpus/newsletters --weight 5 --spam archive/2026-01 \
//!     --ignore bruce,untroubled --out crates/mailmodel/src/spam_words.bin
//! ```

use crate::train_common::{
    AdaWeight as Weight, normalize_subject_digits, parse_ignored_words, read_parallel, shuffle,
};
use mail_model::{
    AssumedAuth, parse_eml,
    policy::{extract_message_ignoring, visible_body},
    prior::{
        CODEBOOK_LEN, CODEBOOK2_LEN, DENSE_LEN, LEAD_WORDS, MAX_AFFIX_BODY_WORDS,
        MAX_BODY_PAIR_WORDS, MAX_TIER2_BODY_WORDS, MAX_WITNESS_PAIRS, SLOTS, TABLE_BYTES,
        TABLE_HEADER, TABLE_MAGIC, TIER1_BYTES, TIER1_SLOTS, TIER2_BYTES, TIER2_H2_SCALE,
        TIER2_H2_SLOTS, TIER2_SKIP_SLOTS, TIER2_SKIP_START, TIER2_SLOTS, TIER2_START,
        TOP_WITNESSES, UNIGRAM_SLOTS, WINDOW_WORDS, bigram_slot_end, decode_cb2_i16,
        decode_const_i16, decode_scale_u16, decode_unit_u16, encode_cb2_i16, encode_const_i16,
        encode_scale_u16, encode_unit_u16, extract_url_path_words, lead_unigram_score_with,
        length_factor, meta_slot, pair_slot, says_something, select_top_witnesses_with,
        sender_local_role, skip_pair_slot, slot, tier2_skip_start, tier2_slot_start,
        tier2_word_slot, unigram_slot_count, window_burst_excess_with, witness_length_factor,
        witness_pair_slot, witness_slots, word_affixes,
    },
    text::{extract_display_name_words, tokenize_for_prior},
};
use std::{
    collections::{HashMap, HashSet},
    error::Error,
    path::PathBuf,
};

const DEFAULT_PASSES: usize = 8;
const RESIDUAL_INTERACTION_PASSES: usize = 6;
const UNIGRAM_CD_PASSES: usize = 3;
const TIER2_CD_PASSES: usize = 2;
const INTERACTION_CD_PASSES: usize = 2;
const POST_QUANT_CALIBRATION_PASSES: usize = 3;
const LEARNING_RATE: f32 = 0.15;
const DENSE_LEARNING_RATE: f32 = 0.08;
const INTERACTION_LEARNING_RATE: f32 = 0.08;
const DEFAULT_DECAY: f32 = 1e-6;
const DENSE_DECAY: f32 = 1.5e-4;
const DEFAULT_L1: f32 = 4e-5;
const BIGRAM_DECAY_MULT: f32 = 30.0;
const SKIP_DECAY_MULT: f32 = 24.0;
const DEFAULT_MIN_CAMPAIGNS: u32 = 3;
const MIN_SPAM_MESSAGES: u32 = 3;
const MIN_FN_SPAM_MESSAGES: u32 = 6;
const MIN_FN_CAMPAIGNS: u32 = 5;
const MIN_BIGRAM_SPAM_MESSAGES: u32 = 14;
const MIN_BIGRAM_CAMPAIGNS: u32 = 8;
const MIN_SKIP_SPAM_MESSAGES: u32 = 10;
const MIN_SKIP_CAMPAIGNS: u32 = 6;
const MIN_WITNESS_SPAM_MESSAGES: u32 = 8;
const MIN_WITNESS_CAMPAIGNS: u32 = 5;
const MIN_UNIGRAM_HAM_MASS: f32 = 2.0;
const MIN_FN_HAM_MASS: f32 = 4.0;
const MIN_BIGRAM_HAM_MASS: f32 = 6.0;
const MIN_SKIP_HAM_MASS: f32 = 5.0;
const MIN_WITNESS_HAM_MASS: f32 = 3.5;
const MIN_ABS_WEIGHT: f32 = 0.035;
const UBIQUITOUS_SPAM_DOMS: u32 = 25;
const UBIQUITOUS_SPAM_MSGS: u32 = 40;
const UBIQUITOUS_NEG_FLOOR: f32 = -0.28;
const LARGE_SOURCE: f32 = 1_000.0;
const LLOYD_ITERS: usize = 24;
const WEIGHT_NEW: Weight = Weight::new(1e-6);

/// Asymmetric false-positive tail penalty and Bayesian Gaussian prior + AdaGrad anchor used by
/// joint two-stage discrete coordinate descent (`Stage A` & `Stage B`).
const CD_HAM_TAIL_BOOST: f32 = 4.2;
const CD_HAM_TAIL_PIVOT: f32 = 1.8;
const CD_UNIGRAM_PRIOR_L2: f64 = 0.02;
const CD_UNIGRAM_ANCHOR_L2: f64 = 0.65;
const CD_H2_RESIDUAL_PRIOR_L2: f64 = 0.46;
const CD_TIER2_PRIOR_L2: f64 = 0.04;
const CD_TIER2_ANCHOR_L2: f64 = 0.45;
const CD_INTER_PRIOR_L2: f64 = 0.04;
const CD_INTER_ANCHOR_L2: f64 = 0.70;

#[derive(Clone, Copy, Default, PartialEq, Eq)]
enum FeatureKind {
    #[default]
    Unigram,
    DisplayName,
    Bigram,
    SkipBigram,
}

struct Source {
    spam: bool,
    path: PathBuf,
    weight: f32,
}

struct Sample {
    source: usize,
    spam: bool,
    has_list_headers: bool,
    is_html: bool,
    is_html_external: bool,
    domain_hash: u64,
    subject_hash: u64,
    subject_norm: String,
    language: usize,
    dense_mask: u32,
    slots: Vec<u32>,
    body_unigram_seq: Vec<u32>,
    exact_features: Vec<(u64, u32, FeatureKind)>,
    weight: f32,
}

struct TrainConfig {
    passes: usize,
    decay: f32,
    l1: f32,
    min_campaigns: u32,
    bulk_list_ham_mult: f32,
    bulk_list_spam_mult: f32,
}

impl Default for TrainConfig {
    fn default() -> Self {
        Self {
            passes: DEFAULT_PASSES,
            decay: DEFAULT_DECAY,
            l1: DEFAULT_L1,
            min_campaigns: DEFAULT_MIN_CAMPAIGNS,
            bulk_list_ham_mult: 3.6,
            bulk_list_spam_mult: 1.4,
        }
    }
}

struct StageALexical {
    codebook: [f32; CODEBOOK_LEN],
    cb2_i16: [i16; 3],
    cb2: [f32; CODEBOOK2_LEN],
    q_unigrams: Vec<u8>,
    q_t2_meta: Vec<u8>,
    constant: Weight,
    languages: [Weight; LANGUAGES],
    head_weights: Vec<f32>,
}

struct TrainedHead {
    const_i16: i16,
    win_u16: u16,
    lead_u16: u16,
    inter_scale_u16: u16,
    cb2_i16: [i16; 3],
    dense: [f32; DENSE_LEN],
    codebook: [f32; CODEBOOK_LEN],
    q_tier1: Vec<u8>,
    q_tier2: Vec<u8>,
}

pub fn run_train(cli_args: &[String]) -> Result<(), Box<dyn Error>> {
    let mut sources: Vec<Source> = Vec::new();
    let (mut ignored_words, mut out) = (HashSet::<String>::new(), None);
    let mut cfg = TrainConfig::default();
    let mut args = cli_args.iter().cloned();
    while let Some(option) = args.next() {
        let value = args.next().ok_or(format!("{option} needs a value"))?;
        match option.as_str() {
            "--ham" | "--spam" => sources.push(Source {
                spam: option == "--spam",
                path: value.into(),
                weight: 1.0,
            }),
            "--weight" => {
                let source = sources.last_mut().ok_or("--weight follows a source")?;
                source.weight = value.parse()?;
            }
            "--ignore" => parse_ignored_words(&value, &mut ignored_words),
            "--passes" => cfg.passes = value.parse()?,
            "--decay" => cfg.decay = value.parse()?,
            "--l1" => cfg.l1 = value.parse()?,
            "--min-campaigns" => cfg.min_campaigns = value.parse()?,
            "--bulk-ham-mult" => cfg.bulk_list_ham_mult = value.parse()?,
            "--bulk-spam-mult" => cfg.bulk_list_spam_mult = value.parse()?,
            "--out" => out = Some(PathBuf::from(value)),
            _ => return Err(format!("unknown option {option}").into()),
        }
    }
    let out = out.ok_or("--out is missing")?;

    if cfg.passes == 0
        || ![cfg.decay, cfg.l1]
            .iter()
            .all(|x| x.is_finite() && *x >= 0.0)
        || ![cfg.bulk_list_spam_mult, cfg.bulk_list_ham_mult]
            .iter()
            .chain(sources.iter().map(|s| &s.weight))
            .all(|x| x.is_finite() && *x > 0.0)
    {
        return Err("invalid training settings or source weights".into());
    }
    let mut samples = read(&sources, &ignored_words)?;
    if !samples.iter().any(|s| s.spam) || !samples.iter().any(|s| !s.spam) {
        return Err("training requires nonempty ham and spam sources".into());
    }
    weigh(&mut samples, &sources);

    let (mut allow_pos, mut allow_neg, neg_floor, exact_pos, exact_neg) =
        select_stable_slots(&samples, &sources, cfg.min_campaigns);

    for sample in &mut samples {
        sample.exact_features = Vec::new();
        sample.subject_norm = String::new();
    }

    // Step 1 (Stage A): Jointly fit & discretely refine Tier-1 4-bit core unigrams (`139,264`
    // slots) and Tier-2A 2-bit morphological affixes / URL-path tokens (`49,152` slots) in one
    // unified lexical stage so word slots and affix slots never collide or over-boost.
    let stage_a_gen = train_stage_a_lexical(
        &samples, &allow_pos, &allow_neg, &neg_floor, &cfg, false, &sources,
    );
    let stage_a_bulk = train_stage_a_lexical(
        &samples, &allow_pos, &allow_neg, &neg_floor, &cfg, true, &sources,
    );

    // Step 2: Populate exact runtime Top-8 witness pairs `[WITNESS_START..TIER1_SLOTS)` using
    // Head 0's final quantized Tier-1 unigram weights.
    let witness_pairs_per_sample = populate_witness_pairs(
        &samples,
        &sources,
        &stage_a_gen.codebook,
        &stage_a_gen.q_unigrams,
        &mut allow_pos,
        &mut allow_neg,
    );
    let active_eligible = (0..SLOTS).filter(|&i| allow_pos[i] || allow_neg[i]).count();

    // Step 3 (Stage B + C): Jointly fit Tier-1 4-bit adjacent bigrams + Top-8 witness pairs AND
    // Tier-2B 2-bit 1-skip syntactic bigrams alongside `lead`, `burst`, and 32 `dense` structural
    // features, refine both tiers via Discrete Coordinate Descent, and calibrate scalar/dense weights.
    let head_gen = finish_head_interactions(
        &samples,
        &witness_pairs_per_sample,
        &allow_pos,
        &allow_neg,
        &cfg,
        false,
        stage_a_gen,
    );
    let head_bulk = finish_head_interactions(
        &samples,
        &witness_pairs_per_sample,
        &allow_pos,
        &allow_neg,
        &cfg,
        true,
        stage_a_bulk,
    );

    let mut table = Vec::with_capacity(TABLE_BYTES);
    table.extend_from_slice(&TABLE_MAGIC);
    table.extend_from_slice(&head_gen.const_i16.to_le_bytes());
    table.extend_from_slice(&head_bulk.const_i16.to_le_bytes());
    table.extend_from_slice(&head_gen.win_u16.to_le_bytes());
    table.extend_from_slice(&head_bulk.win_u16.to_le_bytes());
    table.extend_from_slice(&head_gen.lead_u16.to_le_bytes());
    table.extend_from_slice(&head_bulk.lead_u16.to_le_bytes());
    table.extend_from_slice(&head_gen.inter_scale_u16.to_le_bytes());
    table.extend_from_slice(&head_bulk.inter_scale_u16.to_le_bytes());
    for &c2 in &head_gen.cb2_i16 {
        table.extend_from_slice(&c2.to_le_bytes());
    }
    for &c2 in &head_bulk.cb2_i16 {
        table.extend_from_slice(&c2.to_le_bytes());
    }
    for &d in &head_gen.dense {
        table.extend_from_slice(&d.to_le_bytes());
    }
    for &d in &head_bulk.dense {
        table.extend_from_slice(&d.to_le_bytes());
    }
    for &c in &head_gen.codebook {
        table.extend_from_slice(&c.to_le_bytes());
    }
    for &c in &head_bulk.codebook {
        table.extend_from_slice(&c.to_le_bytes());
    }
    assert_eq!(table.len(), TABLE_HEADER);

    // Tier 1: 229,376 bytes (1 packed 4+4-bit byte per dual-head slot).
    for i in 0..TIER1_SLOTS {
        let g = head_gen.q_tier1[i] & 0x0F;
        let b = head_bulk.q_tier1[i] & 0x0F;
        table.push(g | (b << 4));
    }
    assert_eq!(table.len(), TABLE_HEADER + TIER1_BYTES);

    // Tier 2: 32,768 bytes (2 packed 2+2-bit dual-head slots per byte = 65,536 slots).
    for pair_idx in 0..TIER2_BYTES {
        let i0 = pair_idx * 2;
        let i1 = i0 + 1;
        let nib0 = (head_gen.q_tier2[i0] & 0x03) | ((head_bulk.q_tier2[i0] & 0x03) << 2);
        let nib1 = (head_gen.q_tier2[i1] & 0x03) | ((head_bulk.q_tier2[i1] & 0x03) << 2);
        table.push(nib0 | (nib1 << 4));
    }
    assert_eq!(table.len(), TABLE_BYTES);
    if table[TABLE_HEADER..].iter().all(|&v| v == 0) {
        return Err("no usable model weights, output unchanged".into());
    }
    std::fs::write(&out, &table)?;

    let nz_t1_gen = head_gen.q_tier1.iter().filter(|&&q| q != 0).count();
    let nz_t2_gen = head_gen.q_tier2.iter().filter(|&&q| q != 0).count();
    let nz_t1_bulk = head_bulk.q_tier1.iter().filter(|&&q| q != 0).count();
    let nz_t2_bulk = head_bulk.q_tier2.iter().filter(|&&q| q != 0).count();
    println!(
        "trained DMG6: {} messages, exact (+{} / -{}), {} / {} eligible slots ({:.1}%), head0 ({}+{} weights, const {:.2}, win {:.2}, lead {:.2}), head1 ({}+{} weights, const {:.2}, win {:.2}, lead {:.2})",
        samples.len(),
        exact_pos,
        exact_neg,
        active_eligible,
        SLOTS,
        active_eligible as f64 * 100.0 / SLOTS as f64,
        nz_t1_gen,
        nz_t2_gen,
        decode_const_i16(head_gen.const_i16),
        decode_unit_u16(head_gen.win_u16),
        decode_unit_u16(head_gen.lead_u16),
        nz_t1_bulk,
        nz_t2_bulk,
        decode_const_i16(head_bulk.const_i16),
        decode_unit_u16(head_bulk.win_u16),
        decode_unit_u16(head_bulk.lead_u16),
    );
    Ok(())
}

fn read(
    sources: &[Source],
    ignored_words: &HashSet<String>,
) -> Result<Vec<Sample>, Box<dyn Error>> {
    read_parallel(
        sources,
        |s| s.path.as_path(),
        |index, source, raw| Some(sample(index, source.spam, raw, ignored_words)),
    )
}

fn sample(source: usize, spam: bool, raw: &[u8], ignored_words: &HashSet<String>) -> Sample {
    let mail = parse_eml(raw, AssumedAuth::Pass).message;
    let skip = |word: &str| ignored_words.contains(word);
    let ignore_fn = (!ignored_words.is_empty()).then_some(&skip as &dyn Fn(&str) -> bool);
    let facts = mail.with_guard_message(|msg| extract_message_ignoring(msg, ignore_fn));

    let visible_body = visible_body(facts.html.as_ref(), &mail.text);
    let name_words = extract_display_name_words(&facts.sender.display_name);
    let url_path_words = extract_url_path_words(
        facts
            .html
            .iter()
            .flat_map(|h| h.anchors.iter().map(|a| a.href.as_str()))
            .chain(facts.text.text_urls.iter().map(String::as_str)),
    );
    let exact_features = collect_exact_features(
        &mail.subject,
        &visible_body,
        &name_words,
        sender_local_role(&facts.sender.local),
        &url_path_words,
        ignored_words,
    );

    let mut slots = facts.text.word_slots;
    slots.shrink_to_fit();
    let mut body_unigram_seq = facts.text.body_unigram_seq;
    body_unigram_seq.shrink_to_fit();

    let mut words = mail.subject.to_lowercase();
    words.push('\n');
    words.push_str(&visible_body.to_lowercase());

    let subject_norm = normalize_subject_digits(&mail.subject);
    let domain_key = if !facts.sender.registrable.is_empty()
        && !mail_model::links::is_freemail_domain(&facts.sender.registrable)
    {
        facts.sender.registrable.as_str()
    } else if !facts.sender.address.is_empty() {
        facts.sender.address.as_str()
    } else {
        subject_norm.as_str()
    };
    let domain_hash = fnv64(&[domain_key.as_bytes()]);
    let subject_hash = fnv64(&[subject_norm.trim().as_bytes()]);
    let is_html = facts.html.is_some();
    let is_html_external = is_html && facts.links.links_outside_sender > 0;

    Sample {
        source,
        spam,
        has_list_headers: mail.has_list_headers,
        is_html,
        is_html_external,
        domain_hash,
        subject_hash,
        subject_norm,
        language: language(&words),
        dense_mask: facts.dense_mask,
        slots,
        body_unigram_seq,
        exact_features,
        weight: 1.0,
    }
}

fn collect_exact_features(
    subject: &str,
    visible_body: &str,
    name_words: &[String],
    local_role: Option<&str>,
    url_path_words: &[String],
    ignored_words: &HashSet<String>,
) -> Vec<(u64, u32, FeatureKind)> {
    let (raw_subj, raw_body) = tokenize_for_prior(subject, visible_body);
    let keep = |w: &String| says_something(w) && !ignored_words.contains(w.as_str());
    let subj_words: Vec<&str> = raw_subj
        .iter()
        .filter(|w| keep(w))
        .map(String::as_str)
        .collect();
    let body_words: Vec<&str> = raw_body
        .iter()
        .filter(|w| keep(w))
        .map(String::as_str)
        .collect();
    let mut out =
        Vec::with_capacity(subj_words.len() * 3 + body_words.len() * 3 + name_words.len());

    let affixes = |w: &str| {
        word_affixes(w).map(|[a, b]| {
            [(b"pre:", a), (b"suf:", b)].map(|(prefix, part)| {
                (
                    fnv64(&[prefix, part.as_bytes()]),
                    meta_slot(prefix, part),
                    FeatureKind::Unigram,
                )
            })
        })
    };

    let mut prev2_s: Option<&str> = None;
    let mut prev_s: Option<&str> = None;
    for &w in &subj_words {
        if let Some(extra) = affixes(w) {
            out.extend(extra);
        }
        out.push((
            fnv64(&[b"s:", w.as_bytes()]),
            slot(w, true),
            FeatureKind::Unigram,
        ));
        out.push((
            fnv64(&[b"h2s:", w.as_bytes()]),
            tier2_word_slot(w, true),
            FeatureKind::DisplayName,
        ));
        if let Some(p) = prev_s {
            out.push((
                fnv64(&[b"sp:", p.as_bytes(), b"\x1f", w.as_bytes()]),
                pair_slot(p, w, true),
                FeatureKind::Bigram,
            ));
        }
        if let Some(p2) = prev2_s {
            out.push((
                fnv64(&[b"sks:", p2.as_bytes(), b"\x1f", w.as_bytes()]),
                skip_pair_slot(p2, w, true),
                FeatureKind::SkipBigram,
            ));
        }
        prev2_s = prev_s;
        prev_s = Some(w);
    }

    let mut prev2_b: Option<&str> = None;
    let mut prev_b: Option<&str> = None;
    for (idx, &w) in body_words.iter().enumerate() {
        if idx < MAX_AFFIX_BODY_WORDS
            && let Some(extra) = affixes(w)
        {
            out.extend(extra);
        }
        out.push((
            fnv64(&[b"b:", w.as_bytes()]),
            slot(w, false),
            FeatureKind::Unigram,
        ));
        if idx < MAX_TIER2_BODY_WORDS {
            out.push((
                fnv64(&[b"h2b:", w.as_bytes()]),
                tier2_word_slot(w, false),
                FeatureKind::DisplayName,
            ));
            if let Some(p2) = prev2_b {
                out.push((
                    fnv64(&[b"skb:", p2.as_bytes(), b"\x1f", w.as_bytes()]),
                    skip_pair_slot(p2, w, false),
                    FeatureKind::SkipBigram,
                ));
            }
        }
        if idx < MAX_BODY_PAIR_WORDS
            && let Some(p) = prev_b
        {
            out.push((
                fnv64(&[b"bp:", p.as_bytes(), b"\x1f", w.as_bytes()]),
                pair_slot(p, w, false),
                FeatureKind::Bigram,
            ));
        }
        prev2_b = prev_b;
        prev_b = Some(w);
    }

    for w in name_words.iter().filter(|w| keep(w)) {
        out.push((
            fnv64(&[b"fn:", w.as_bytes()]),
            meta_slot(b"fn:", w),
            FeatureKind::DisplayName,
        ));
    }
    if let Some(role) = local_role
        && says_something(role)
        && !ignored_words.contains(role)
    {
        out.push((
            fnv64(&[b"loc:", role.as_bytes()]),
            meta_slot(b"loc:", role),
            FeatureKind::DisplayName,
        ));
    }
    for w in url_path_words.iter().filter(|w| keep(w)) {
        out.push((
            fnv64(&[b"up:", w.as_bytes()]),
            meta_slot(b"up:", w),
            FeatureKind::Bigram,
        ));
    }

    out.sort_unstable_by_key(|&(h64, _, _)| h64);
    out.dedup_by_key(|(h64, _, _)| *h64);
    out.shrink_to_fit();
    out
}

fn fnv64(slices: &[&[u8]]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for s in slices {
        for &b in *s {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h ^= h >> 30;
    h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h ^= h >> 27;
    h = h.wrapping_mul(0x94d0_49bb_1331_11eb);
    h ^ (h >> 31)
}

fn weigh(samples: &mut [Sample], given: &[Source]) {
    let mut subjects: HashMap<(bool, String), f32> = HashMap::new();
    for s in samples.iter() {
        *subjects
            .entry((s.spam, s.subject_norm.clone()))
            .or_default() += 1.0;
    }
    let mut sources: HashMap<usize, f32> = HashMap::new();
    for s in samples.iter_mut() {
        s.weight = 1.0 / subjects[&(s.spam, s.subject_norm.clone())].sqrt();
        *sources.entry(s.source).or_default() += s.weight;
    }
    let mut totals = [0f32; 2];
    for s in samples.iter_mut() {
        s.weight *= (LARGE_SOURCE / sources[&s.source]).min(1.0).sqrt() * given[s.source].weight;
        totals[usize::from(s.spam)] += s.weight;
    }
    if totals[0] > 0.0 {
        for s in samples.iter_mut().filter(|s| !s.spam) {
            s.weight *= totals[1] / totals[0];
        }
    }
}

#[derive(Default)]
struct ExactStat {
    slot_id: u32,
    kind: FeatureKind,
    ham_mass: f32,
    spam_msgs: u32,
    last_dom: u64,
    spam_doms: u32,
    last_subj: u64,
    spam_subjs: u32,
}

fn accumulate_exact_stats(
    samples: &[Sample],
    sources: &[Source],
    capacity: usize,
    mut for_each_feature: impl FnMut(usize, &mut dyn FnMut(u64, u32, FeatureKind)),
) -> HashMap<u64, ExactStat> {
    let mut stats: HashMap<u64, ExactStat> = HashMap::with_capacity(capacity);

    let mut by_dom: Vec<usize> = (0..samples.len()).collect();
    by_dom.sort_unstable_by_key(|&i| samples[i].domain_hash);
    for &idx in &by_dom {
        let s = &samples[idx];
        let src_w = sources[s.source].weight;
        let dom = s.domain_hash ^ 1;
        for_each_feature(idx, &mut |h64, slot_id, kind| {
            let st = stats.entry(h64).or_insert_with(|| ExactStat {
                slot_id,
                kind,
                ..ExactStat::default()
            });
            if s.spam {
                st.spam_msgs += 1;
                if st.last_dom != dom {
                    st.last_dom = dom;
                    st.spam_doms += 1;
                }
            } else {
                st.ham_mass += src_w;
            }
        });
    }

    let mut by_subj: Vec<usize> = (0..samples.len()).filter(|&i| samples[i].spam).collect();
    by_subj.sort_unstable_by_key(|&i| samples[i].subject_hash);
    for &idx in &by_subj {
        let subj = samples[idx].subject_hash ^ 1;
        for_each_feature(idx, &mut |h64, _, _| {
            if let Some(st) = stats.get_mut(&h64)
                && st.last_subj != subj
            {
                st.last_subj = subj;
                st.spam_subjs += 1;
            }
        });
    }
    stats
}

fn select_stable_slots(
    samples: &[Sample],
    sources: &[Source],
    min_campaigns: u32,
) -> (Vec<bool>, Vec<bool>, Vec<f32>, usize, usize) {
    let stats = accumulate_exact_stats(
        samples,
        sources,
        (samples.len() * 28).min(800_000),
        |idx, emit| {
            for &(h64, slot_id, kind) in &samples[idx].exact_features {
                emit(h64, slot_id, kind);
            }
        },
    );

    let mut allow_pos = vec![false; SLOTS];
    let mut allow_neg = vec![false; SLOTS];
    let mut neg_floor = vec![f32::NEG_INFINITY; SLOTS];
    let mut exact_pos = 0usize;
    let mut exact_neg = 0usize;

    for st in stats.values() {
        let (req_msgs, req_camp, req_ham_mass) = match st.kind {
            FeatureKind::SkipBigram => (
                MIN_SKIP_SPAM_MESSAGES,
                min_campaigns.max(MIN_SKIP_CAMPAIGNS),
                MIN_SKIP_HAM_MASS,
            ),
            FeatureKind::Bigram => (
                MIN_BIGRAM_SPAM_MESSAGES,
                min_campaigns.max(MIN_BIGRAM_CAMPAIGNS),
                MIN_BIGRAM_HAM_MASS,
            ),
            FeatureKind::DisplayName => (
                MIN_FN_SPAM_MESSAGES,
                min_campaigns.max(MIN_FN_CAMPAIGNS),
                MIN_FN_HAM_MASS,
            ),
            FeatureKind::Unigram => (MIN_SPAM_MESSAGES, min_campaigns, MIN_UNIGRAM_HAM_MASS),
        };
        let pos_ok =
            st.spam_msgs >= req_msgs && st.spam_doms >= req_camp && st.spam_subjs >= req_camp;
        let neg_ok = st.ham_mass >= req_ham_mass;
        let slot_idx = st.slot_id as usize;
        if pos_ok {
            allow_pos[slot_idx] = true;
            exact_pos += 1;
        }
        if neg_ok {
            allow_neg[slot_idx] = true;
            exact_neg += 1;
        }
        if st.kind != FeatureKind::Bigram
            && st.kind != FeatureKind::SkipBigram
            && (slot_idx < UNIGRAM_SLOTS || (TIER2_START..TIER2_SKIP_START).contains(&slot_idx))
            && st.spam_doms >= UBIQUITOUS_SPAM_DOMS
            && st.spam_msgs >= UBIQUITOUS_SPAM_MSGS
        {
            neg_floor[slot_idx] = neg_floor[slot_idx].max(UBIQUITOUS_NEG_FLOOR);
        }
    }

    (allow_pos, allow_neg, neg_floor, exact_pos, exact_neg)
}

/// Populate exact runtime Top-8 cross-paragraph witness pairs `[WITNESS_START..TIER1_SLOTS)` for
/// every message from Head 0's finalized Tier-1 4-bit unigram table.
fn populate_witness_pairs(
    samples: &[Sample],
    sources: &[Source],
    cb_gen: &[f32; CODEBOOK_LEN],
    q_gen_unigrams: &[u8],
    allow_pos: &mut [bool],
    allow_neg: &mut [bool],
) -> Vec<Vec<u32>> {
    let top_words: Vec<_> = samples
        .iter()
        .map(|s| {
            let mut top = [0; TOP_WITNESSES];
            let n = select_top_witnesses_with(
                &s.slots[..unigram_slot_count(&s.slots)],
                |slot_id| cb_gen[usize::from(q_gen_unigrams[slot_id as usize])].abs(),
                &mut top,
            );
            (top, n)
        })
        .collect();

    let pair_stats = accumulate_exact_stats(
        samples,
        sources,
        (samples.len() * 8).min(256_000),
        |idx, emit| {
            let (top, w_cnt) = top_words[idx];
            for a in 0..w_cnt {
                for b in (a + 1)..w_cnt {
                    let exact_key = (u64::from(top[a]) << 32) | u64::from(top[b]);
                    emit(
                        exact_key,
                        witness_pair_slot(top[a], top[b]),
                        FeatureKind::Bigram,
                    );
                }
            }
        },
    );

    for st in pair_stats.values() {
        let slot_idx = st.slot_id as usize;
        if st.spam_msgs >= MIN_WITNESS_SPAM_MESSAGES
            && st.spam_doms >= MIN_WITNESS_CAMPAIGNS
            && st.spam_subjs >= MIN_WITNESS_CAMPAIGNS
        {
            allow_pos[slot_idx] = true;
        }
        if st.ham_mass >= MIN_WITNESS_HAM_MASS {
            allow_neg[slot_idx] = true;
        }
    }

    top_words
        .iter()
        .map(|(top, n)| witness_slots(&top[..*n], &mut [0; MAX_WITNESS_PAIRS]).to_vec())
        .collect()
}

fn dense_sum(dense: &[Weight; DENSE_LEN], mut mask: u32) -> f32 {
    let mut sum = 0.0f32;
    while mask != 0 {
        let bit = mask.trailing_zeros() as usize;
        sum += dense[bit].value;
        mask &= mask - 1;
    }
    sum
}

const PROTECTIVE_ONLY_DENSE_BITS: u32 = (1 << 12) | (1 << 23) | (1 << 27);

fn learn_dense(dense: &mut [Weight; DENSE_LEN], mut mask: u32, error: f32) {
    while mask != 0 {
        let bit = mask.trailing_zeros() as usize;
        let w = &mut dense[bit];
        w.learn_with_lr(error + DENSE_DECAY * w.value, DENSE_LEARNING_RATE);
        if (PROTECTIVE_ONLY_DENSE_BITS & (1u32 << bit)) != 0 {
            if w.value > 0.0 {
                w.value = 0.0;
            }
        } else {
            if w.value < 0.0 {
                w.value = 0.0;
            }
            if bit == 31 && w.value > 0.45 {
                w.value = 0.45;
            }
        }
        mask &= mask - 1;
    }
}

fn compute_head_sample_weights(
    samples: &[Sample],
    cfg: &TrainConfig,
    bulk_confuser_head: bool,
    sources: &[Source],
) -> Vec<f32> {
    let mut head_weights: Vec<f32> = samples
        .iter()
        .map(|s| {
            if !bulk_confuser_head {
                return s.weight;
            }
            let mult = if s.spam {
                if s.has_list_headers {
                    cfg.bulk_list_spam_mult
                } else if s.is_html_external {
                    1.15
                } else {
                    0.75
                }
            } else if s.has_list_headers || sources[s.source].weight > 1.0 || s.is_html {
                cfg.bulk_list_ham_mult
            } else {
                0.85
            };
            s.weight * mult
        })
        .collect();

    if bulk_confuser_head {
        let mut totals = [0f32; 2];
        for (s, &w) in samples.iter().zip(&head_weights) {
            totals[usize::from(s.spam)] += w;
        }
        if totals[0] > 0.0 {
            let ratio = totals[1] / totals[0];
            for (s, w) in samples.iter().zip(&mut head_weights) {
                if !s.spam {
                    *w *= ratio;
                }
            }
        }
    }
    head_weights
}

struct Postings {
    offsets: Vec<usize>,
    rows: Vec<(u32, f32)>,
}

impl Postings {
    fn new(len: usize, visit: impl Fn(&mut dyn FnMut(usize, u32, f32))) -> Self {
        let mut offsets = vec![0usize; len + 1];
        visit(&mut |slot, _, _| offsets[slot + 1] += 1);
        for i in 1..=len {
            offsets[i] += offsets[i - 1];
        }
        let mut rows = vec![(0, 0.0); offsets[len]];
        let mut next = offsets[..len].to_vec();
        visit(&mut |slot, id, factor| {
            rows[next[slot]] = (id, factor);
            next[slot] += 1;
        });
        Self { offsets, rows }
    }

    fn get(&self, i: usize) -> &[(u32, f32)] {
        &self.rows[self.offsets[i]..self.offsets[i + 1]]
    }
}

/// Stage A (Full 4-Bit Lexical Table + Zero-Anchored 2-Bit Orthogonal Collision Canceler):
/// 1. Fit Tier-1 4-bit unigrams (`[0..UNIGRAM_SLOTS)`: words, 4-char affixes, `fn:`, `loc:`, `up:`)
///    with full 16-level `(1 + w^2)` `asinh` Lloyd-Max and 3 passes of Discrete Coordinate Descent.
/// 2. Initialize Tier-2A (`[TIER2_START..TIER2_SKIP_START)`: `32,768` orthogonal second-hash slots
///    `h2s:`/`h2b:`) strictly at `0`, and run 2 passes of Exhaustive 4-Code Discrete Coordinate
///    Descent with strong zero-prior (`CD_H2_RESIDUAL_PRIOR_L2`) so `h2` activates ONLY where it
///    cancels Tier-1 hash collisions or 4-bit quantization rounding error without double-counting.
fn train_stage_a_lexical(
    samples: &[Sample],
    allow_pos: &[bool],
    allow_neg: &[bool],
    neg_floor: &[f32],
    cfg: &TrainConfig,
    bulk_confuser_head: bool,
    sources: &[Source],
) -> StageALexical {
    let head_weights = compute_head_sample_weights(samples, cfg, bulk_confuser_head, sources);
    let mut u1_weights = vec![WEIGHT_NEW; UNIGRAM_SLOTS];
    let mut constant = WEIGHT_NEW;
    let mut languages = [WEIGHT_NEW; LANGUAGES];

    let mut order: Vec<usize> = (0..samples.len()).collect();
    let mut random = if bulk_confuser_head {
        0x9e37_79b9_7f4a_7c15u64
    } else {
        88_172_645_463_325_252u64
    };

    for _ in 0..cfg.passes {
        shuffle(&mut order, &mut random);
        for &idx in &order {
            let sample = &samples[idx];
            let sample_w = head_weights[idx];
            let u_end = unigram_slot_count(&sample.slots);
            let factor = length_factor(u_end);

            let sum_u1: f32 = sample.slots[..u_end]
                .iter()
                .map(|&s| u1_weights[s as usize].value)
                .sum();
            let language = &mut languages[sample.language];
            let log_odds = sum_u1 * factor + constant.value + LANGUAGE_STRENGTH * language.value;
            let expected = 1.0 / (1.0 + (-log_odds).exp());
            let error = (expected - f32::from(u8::from(sample.spam))) * sample_w;

            for &s in sample.slots[..u_end]
                .iter()
                .filter(|&&s| allow_pos[s as usize] || allow_neg[s as usize])
            {
                let i = s as usize;
                let w = &mut u1_weights[i];
                w.learn_with_lr(error * factor + cfg.decay * w.value, LEARNING_RATE);
                if !allow_pos[i] && w.value > 0.0 {
                    w.value = 0.0;
                }
                if !allow_neg[i] && w.value < 0.0 {
                    w.value = 0.0;
                } else if !bulk_confuser_head && w.value < neg_floor[i] {
                    w.value = neg_floor[i];
                }
            }

            language.learn_with_lr(error * LANGUAGE_STRENGTH, LEARNING_RATE);
            constant.learn_with_lr(error, LEARNING_RATE);
        }
    }

    let raw_unigrams: Vec<f32> = u1_weights
        .into_iter()
        .enumerate()
        .map(|(i, w)| {
            if (allow_pos[i] || allow_neg[i]) && w.value.abs() >= MIN_ABS_WEIGHT {
                w.value
            } else {
                0.0
            }
        })
        .collect();

    let (codebook, mut q_unigrams) = quantize_4bit_asymmetric(&raw_unigrams);
    // Shared 2-bit Tier-2 codebook (`[0.0, -0.46, +0.20, +0.46]`): evaluated at full `1.0` scale
    // for Stage-B 1-skip syntactic bigrams and at `TIER2_H2_SCALE = 0.75` (`[0.0, -0.345, +0.15, +0.345]`)
    // for Stage-A `h2` post-quantization collision cancellation.
    let cb2_i16 = [
        encode_cb2_i16(-0.46),
        encode_cb2_i16(0.20),
        encode_cb2_i16(0.46),
    ];
    let cb2 = [
        0.0,
        decode_cb2_i16(cb2_i16[0]),
        decode_cb2_i16(cb2_i16[1]),
        decode_cb2_i16(cb2_i16[2]),
    ];
    let mut q_t2_meta = vec![0u8; TIER2_H2_SLOTS];
    let zero_h2_anchors = vec![0.0f32; TIER2_H2_SLOTS];

    let u1_postings = Postings::new(UNIGRAM_SLOTS, |push| {
        for (idx, sample) in samples.iter().enumerate() {
            let n = unigram_slot_count(&sample.slots);
            let factor = length_factor(n);
            for &s in &sample.slots[..n] {
                let si = s as usize;
                if allow_pos[si] || allow_neg[si] {
                    push(si, idx as u32, factor);
                }
            }
        }
    });
    let t2_h2_postings = Postings::new(TIER2_H2_SLOTS, |push| {
        for (idx, sample) in samples.iter().enumerate() {
            let n = unigram_slot_count(&sample.slots);
            let t2_start = tier2_slot_start(&sample.slots);
            let skip_start = tier2_skip_start(&sample.slots);
            let factor = length_factor(n);
            for &s in &sample.slots[t2_start..skip_start] {
                let si = s as usize;
                if allow_pos[si] || allow_neg[si] {
                    push(si - TIER2_START, idx as u32, factor);
                }
            }
        }
    });

    let mut logits: Vec<f32> = samples
        .iter()
        .map(|sample| {
            let u_end = unigram_slot_count(&sample.slots);
            let factor = length_factor(u_end);
            let sum_u1: f32 = sample.slots[..u_end]
                .iter()
                .map(|&s| codebook[usize::from(q_unigrams[s as usize])])
                .sum();
            sum_u1 * factor + constant.value + LANGUAGE_STRENGTH * languages[sample.language].value
        })
        .collect();

    discrete_coordinate_descent(
        0..UNIGRAM_SLOTS,
        &u1_postings,
        0,
        samples,
        &head_weights,
        allow_pos,
        allow_neg,
        Some(neg_floor),
        bulk_confuser_head,
        &codebook,
        1.0,
        &raw_unigrams,
        0,
        &mut q_unigrams,
        0,
        &mut logits,
        CD_UNIGRAM_PRIOR_L2,
        CD_UNIGRAM_ANCHOR_L2,
        UNIGRAM_CD_PASSES,
    );

    exhaustive_2bit_coordinate_descent(
        TIER2_START..TIER2_SKIP_START,
        &t2_h2_postings,
        TIER2_START,
        samples,
        &head_weights,
        allow_pos,
        allow_neg,
        Some(neg_floor),
        bulk_confuser_head,
        &cb2,
        TIER2_H2_SCALE,
        &zero_h2_anchors,
        TIER2_START,
        &mut q_t2_meta,
        TIER2_START,
        &mut logits,
        CD_H2_RESIDUAL_PRIOR_L2,
        0.0,
        TIER2_CD_PASSES,
    );

    StageALexical {
        codebook,
        cb2_i16,
        cb2,
        q_unigrams,
        q_t2_meta,
        constant,
        languages,
        head_weights,
    }
}

/// Stage B (Unified Heterogeneous Interactions) + Stage C (Post-CD Calibration):
/// With Stage-A quantized lexical tables (`Tier-1 words + Tier-2A affixes/URL-paths`) frozen,
/// jointly fit Tier-1 4-bit adjacent bigrams + Top-8 cross-paragraph witness pairs AND Tier-2B
/// 2-bit 1-skip syntactic bigrams alongside `lead`, `burst`, and 32 `dense` structural weights,
/// refine both interaction tiers via Discrete Coordinate Descent, and calibrate scalar/dense weights.
fn finish_head_interactions(
    samples: &[Sample],
    witness_pairs: &[Vec<u32>],
    allow_pos: &[bool],
    allow_neg: &[bool],
    cfg: &TrainConfig,
    bulk_confuser_head: bool,
    mut stage_a: StageALexical,
) -> TrainedHead {
    let codebook = stage_a.codebook;
    let cb2_i16 = stage_a.cb2_i16;
    let cb2 = stage_a.cb2;
    let mut q_tier1 = vec![0u8; TIER1_SLOTS];
    q_tier1[..UNIGRAM_SLOTS].copy_from_slice(&stage_a.q_unigrams);
    let mut q_tier2 = vec![0u8; TIER2_SLOTS];
    q_tier2[..TIER2_H2_SLOTS].copy_from_slice(&stage_a.q_t2_meta);

    // Precompute exact frozen Stage-A lexical score (`doc_u = (u1 + t2_h2) * factor`),
    // lead score, and 24-word burst excess.
    let frozen_u_lead_burst: Vec<(f32, f32, f32)> = samples
        .iter()
        .map(|sample| {
            let u_end = unigram_slot_count(&sample.slots);
            let t2_start = tier2_slot_start(&sample.slots);
            let skip_start = tier2_skip_start(&sample.slots);
            let factor = length_factor(u_end);
            let sum_u1: f32 = sample.slots[..u_end]
                .iter()
                .map(|&s| codebook[usize::from(q_tier1[s as usize])])
                .sum();
            let sum_t2_lex: f32 = sample.slots[t2_start..skip_start]
                .iter()
                .map(|&s| cb2[usize::from(q_tier2[(s as usize) - TIER2_START])])
                .sum();
            let doc_u = (sum_u1 + sum_t2_lex * TIER2_H2_SCALE) * factor;
            let lead = if sample.body_unigram_seq.len() > LEAD_WORDS {
                lead_unigram_score_with(&sample.body_unigram_seq, doc_u, |s| {
                    codebook[usize::from(q_tier1[s as usize])]
                })
            } else {
                0.0
            };
            let burst = if sample.body_unigram_seq.len() > WINDOW_WORDS {
                window_burst_excess_with(&sample.body_unigram_seq, doc_u, |s| {
                    codebook[usize::from(q_tier1[s as usize])]
                })
            } else {
                0.0
            };
            (doc_u, lead, burst)
        })
        .collect();

    let inter_len = TIER1_SLOTS - UNIGRAM_SLOTS;
    let mut inter_weights = vec![WEIGHT_NEW; inter_len];
    let mut skip_weights = vec![WEIGHT_NEW; TIER2_SKIP_SLOTS];
    let mut dense = [WEIGHT_NEW; DENSE_LEN];
    let mut win_weight = Weight {
        value: if bulk_confuser_head { 0.05 } else { 0.25 },
        squares: 1e-4,
    };
    let mut lead_weight = Weight {
        value: 0.12,
        squares: 1e-4,
    };

    let mut order: Vec<usize> = (0..samples.len()).collect();
    let mut random = if bulk_confuser_head {
        0x517c_c1b7_2722_0a95u64
    } else {
        0x2545_f491_4f6c_dd1du64
    };

    for _ in 0..RESIDUAL_INTERACTION_PASSES {
        shuffle(&mut order, &mut random);
        for &idx in &order {
            let sample = &samples[idx];
            let sample_w = stage_a.head_weights[idx];
            let u_end = unigram_slot_count(&sample.slots);
            let b_end = bigram_slot_end(&sample.slots);
            let skip_start = tier2_skip_start(&sample.slots);
            let b_factor = length_factor(u_end);
            let w_slots = &witness_pairs[idx];
            let w_factor = witness_length_factor(w_slots.len());
            let (doc_u, lead, burst) = frozen_u_lead_burst[idx];

            let sum_b: f32 = sample.slots[u_end..b_end]
                .iter()
                .map(|&s| inter_weights[(s as usize) - UNIGRAM_SLOTS].value)
                .sum();
            let sum_skip: f32 = sample.slots[skip_start..]
                .iter()
                .map(|&s| skip_weights[(s as usize) - TIER2_SKIP_START].value)
                .sum();
            let sum_w: f32 = w_slots
                .iter()
                .map(|&s| inter_weights[(s as usize) - UNIGRAM_SLOTS].value)
                .sum();
            let d_sum = dense_sum(&dense, sample.dense_mask);
            let language = &mut stage_a.languages[sample.language];
            let log_odds = doc_u
                + (sum_b + sum_skip) * b_factor
                + sum_w * w_factor
                + lead_weight.value * lead
                + win_weight.value * burst
                + d_sum
                + stage_a.constant.value
                + LANGUAGE_STRENGTH * language.value;
            let expected = 1.0 / (1.0 + (-log_odds).exp());
            let error = (expected - f32::from(u8::from(sample.spam))) * sample_w;

            for &s in sample.slots[u_end..b_end]
                .iter()
                .filter(|&&s| allow_pos[s as usize] || allow_neg[s as usize])
            {
                let si = s as usize;
                let w = &mut inter_weights[si - UNIGRAM_SLOTS];
                w.learn_l1(
                    error * b_factor + (cfg.decay * BIGRAM_DECAY_MULT) * w.value,
                    INTERACTION_LEARNING_RATE,
                    cfg.l1,
                );
                if !allow_pos[si] && w.value > 0.0 {
                    w.value = 0.0;
                }
                if !allow_neg[si] && w.value < 0.0 {
                    w.value = 0.0;
                }
            }

            for &s in sample.slots[skip_start..]
                .iter()
                .filter(|&&s| allow_pos[s as usize] || allow_neg[s as usize])
            {
                let si = s as usize;
                let w = &mut skip_weights[si - TIER2_SKIP_START];
                w.learn_l1(
                    error * b_factor + (cfg.decay * SKIP_DECAY_MULT) * w.value,
                    INTERACTION_LEARNING_RATE * 0.85,
                    cfg.l1 * 1.15,
                );
                if !allow_pos[si] && w.value > 0.0 {
                    w.value = 0.0;
                }
                if !allow_neg[si] && w.value < 0.0 {
                    w.value = 0.0;
                }
            }

            for &s in w_slots
                .iter()
                .filter(|&&s| allow_pos[s as usize] || allow_neg[s as usize])
            {
                let si = s as usize;
                let w = &mut inter_weights[si - UNIGRAM_SLOTS];
                w.learn_l1(
                    error * w_factor + (cfg.decay * 15.0) * w.value,
                    INTERACTION_LEARNING_RATE,
                    cfg.l1 * 0.75,
                );
                if !allow_pos[si] && w.value > 0.0 {
                    w.value = 0.0;
                }
                if !allow_neg[si] && w.value < 0.0 {
                    w.value = 0.0;
                }
            }

            if lead > 0.0 {
                lead_weight.learn_with_lr(
                    error * lead + DENSE_DECAY * lead_weight.value,
                    DENSE_LEARNING_RATE,
                );
                lead_weight.value = lead_weight.value.clamp(0.0, 0.75);
            }
            if burst > 0.0 {
                win_weight.learn_with_lr(
                    error * burst + DENSE_DECAY * win_weight.value,
                    DENSE_LEARNING_RATE,
                );
                let lo = if bulk_confuser_head { 0.0 } else { 0.15 };
                win_weight.value = win_weight.value.clamp(lo, 0.85);
            }
            learn_dense(&mut dense, sample.dense_mask, error);
        }
    }

    let max_pos_inter = inter_weights.iter().map(|w| w.value).fold(0.0f32, f32::max);
    let min_neg_inter = inter_weights.iter().map(|w| w.value).fold(0.0f32, f32::min);
    let cb_max_pos = codebook[CODEBOOK_LEN - 1].max(0.5);
    let cb_min_neg = codebook[1].abs().max(0.5);
    let raw_scale = (max_pos_inter / cb_max_pos)
        .max(min_neg_inter.abs() / cb_min_neg)
        .clamp(0.18, 0.65);
    let inter_scale_u16 = encode_scale_u16(raw_scale);
    let inter_scale = decode_scale_u16(inter_scale_u16);

    let inter_anchors: Vec<f32> = inter_weights
        .iter()
        .enumerate()
        .map(|(i, w)| {
            let si = UNIGRAM_SLOTS + i;
            if (allow_pos[si] || allow_neg[si]) && w.value.abs() >= MIN_ABS_WEIGHT {
                w.value
            } else {
                0.0
            }
        })
        .collect();
    let skip_anchors: Vec<f32> = skip_weights
        .iter()
        .enumerate()
        .map(|(i, w)| {
            let si = TIER2_SKIP_START + i;
            if (allow_pos[si] || allow_neg[si]) && w.value.abs() >= MIN_ABS_WEIGHT {
                w.value
            } else {
                0.0
            }
        })
        .collect();

    for (i, &val) in inter_anchors.iter().enumerate() {
        let si = UNIGRAM_SLOTS + i;
        if val != 0.0 {
            q_tier1[si] = nearest_code(&codebook, val / inter_scale, allow_pos[si], allow_neg[si]);
        }
    }
    for (i, &val) in skip_anchors.iter().enumerate() {
        let si = TIER2_SKIP_START + i;
        if val != 0.0 {
            q_tier2[TIER2_H2_SLOTS + i] = nearest_code2(&cb2, val, allow_pos[si], allow_neg[si]);
        }
    }

    let inter_postings = Postings::new(inter_len, |push| {
        for (idx, sample) in samples.iter().enumerate() {
            let n = unigram_slot_count(&sample.slots);
            let w = &witness_pairs[idx];
            for (ids, factor) in [
                (
                    &sample.slots[n..bigram_slot_end(&sample.slots)],
                    length_factor(n),
                ),
                (w.as_slice(), witness_length_factor(w.len())),
            ] {
                for &s in ids {
                    let si = s as usize;
                    if allow_pos[si] || allow_neg[si] {
                        push(si - UNIGRAM_SLOTS, idx as u32, factor);
                    }
                }
            }
        }
    });
    let skip_postings = Postings::new(TIER2_SKIP_SLOTS, |push| {
        for (idx, sample) in samples.iter().enumerate() {
            let skip_start = tier2_skip_start(&sample.slots);
            let factor = length_factor(unigram_slot_count(&sample.slots));
            for &s in &sample.slots[skip_start..] {
                let si = s as usize;
                if allow_pos[si] || allow_neg[si] {
                    push(si - TIER2_SKIP_START, idx as u32, factor);
                }
            }
        }
    });

    let mut logits: Vec<f32> = Vec::with_capacity(samples.len());
    for (idx, sample) in samples.iter().enumerate() {
        let u_end = unigram_slot_count(&sample.slots);
        let b_end = bigram_slot_end(&sample.slots);
        let skip_start = tier2_skip_start(&sample.slots);
        let b_factor = length_factor(u_end);
        let w_slots = &witness_pairs[idx];
        let w_factor = witness_length_factor(w_slots.len());
        let (doc_u, lead, burst) = frozen_u_lead_burst[idx];

        let mut sum_b = 0.0f32;
        for &s in &sample.slots[u_end..b_end] {
            sum_b += inter_scale * codebook[usize::from(q_tier1[s as usize])];
        }
        for &s in &sample.slots[skip_start..] {
            sum_b += cb2[usize::from(q_tier2[(s as usize) - TIER2_START])];
        }
        let mut sum_w = 0.0f32;
        for &s in w_slots {
            sum_w += inter_scale * codebook[usize::from(q_tier1[s as usize])];
        }
        let d_sum = dense_sum(&dense, sample.dense_mask);
        logits.push(
            doc_u
                + sum_b * b_factor
                + sum_w * w_factor
                + lead_weight.value * lead
                + win_weight.value * burst
                + d_sum
                + stage_a.constant.value
                + LANGUAGE_STRENGTH * stage_a.languages[sample.language].value,
        );
    }

    discrete_coordinate_descent(
        UNIGRAM_SLOTS..TIER1_SLOTS,
        &inter_postings,
        UNIGRAM_SLOTS,
        samples,
        &stage_a.head_weights,
        allow_pos,
        allow_neg,
        None,
        bulk_confuser_head,
        &codebook,
        inter_scale,
        &inter_anchors,
        UNIGRAM_SLOTS,
        &mut q_tier1,
        0,
        &mut logits,
        CD_INTER_PRIOR_L2,
        CD_INTER_ANCHOR_L2,
        INTERACTION_CD_PASSES,
    );

    exhaustive_2bit_coordinate_descent(
        TIER2_SKIP_START..SLOTS,
        &skip_postings,
        TIER2_SKIP_START,
        samples,
        &stage_a.head_weights,
        allow_pos,
        allow_neg,
        None,
        bulk_confuser_head,
        &cb2,
        1.0,
        &skip_anchors,
        TIER2_SKIP_START,
        &mut q_tier2,
        TIER2_START,
        &mut logits,
        CD_TIER2_PRIOR_L2,
        CD_TIER2_ANCHOR_L2,
        TIER2_CD_PASSES,
    );

    drop(inter_postings);
    drop(skip_postings);

    // Stage C: Final exact post-CD calibration of `(constant, win_weight, lead_weight, dense)`
    // against completely frozen quantized Tier-1 (4-bit) and Tier-2 (2-bit) tables.
    let final_fixed: Vec<(f32, f32, f32)> = samples
        .iter()
        .enumerate()
        .map(|(idx, sample)| {
            let u_end = unigram_slot_count(&sample.slots);
            let b_end = bigram_slot_end(&sample.slots);
            let skip_start = tier2_skip_start(&sample.slots);
            let b_factor = length_factor(u_end);
            let w_slots = &witness_pairs[idx];
            let w_factor = witness_length_factor(w_slots.len());
            let (doc_u, lead, burst) = frozen_u_lead_burst[idx];
            let mut sum_b: f32 = sample.slots[u_end..b_end]
                .iter()
                .map(|&s| inter_scale * codebook[usize::from(q_tier1[s as usize])])
                .sum();
            sum_b += sample.slots[skip_start..]
                .iter()
                .map(|&s| cb2[usize::from(q_tier2[(s as usize) - TIER2_START])])
                .sum::<f32>();
            let sum_w: f32 = w_slots
                .iter()
                .map(|&s| inter_scale * codebook[usize::from(q_tier1[s as usize])])
                .sum();
            (doc_u + sum_b * b_factor + sum_w * w_factor, lead, burst)
        })
        .collect();

    stage_a.constant.squares = (stage_a.constant.squares * 0.05).max(1.0);

    for _ in 0..POST_QUANT_CALIBRATION_PASSES {
        shuffle(&mut order, &mut random);
        for &idx in &order {
            let sample = &samples[idx];
            let sample_w = stage_a.head_weights[idx];
            let (q_all, lead, burst) = final_fixed[idx];
            let d_sum = dense_sum(&dense, sample.dense_mask);
            let language = &mut stage_a.languages[sample.language];
            let log_odds = q_all
                + lead_weight.value * lead
                + win_weight.value * burst
                + d_sum
                + stage_a.constant.value
                + LANGUAGE_STRENGTH * language.value;
            let expected = 1.0 / (1.0 + (-log_odds).exp());
            let error = (expected - f32::from(u8::from(sample.spam))) * sample_w;
            if lead > 0.0 {
                lead_weight.learn_with_lr(
                    error * lead + DENSE_DECAY * lead_weight.value,
                    DENSE_LEARNING_RATE,
                );
                lead_weight.value = lead_weight.value.clamp(0.0, 0.75);
            }
            if burst > 0.0 {
                win_weight.learn_with_lr(
                    error * burst + DENSE_DECAY * win_weight.value,
                    DENSE_LEARNING_RATE,
                );
                let lo = if bulk_confuser_head { 0.0 } else { 0.15 };
                win_weight.value = win_weight.value.clamp(lo, 0.85);
            }
            learn_dense(&mut dense, sample.dense_mask, error);
            stage_a
                .constant
                .learn_with_lr(error, DENSE_LEARNING_RATE * 0.5);
        }
    }

    let mut dense_out = [0.0f32; DENSE_LEN];
    for (dst, src) in dense_out.iter_mut().zip(&dense) {
        *dst = src.value;
    }

    TrainedHead {
        const_i16: encode_const_i16(stage_a.constant.value),
        win_u16: encode_unit_u16(win_weight.value),
        lead_u16: encode_unit_u16(lead_weight.value),
        inter_scale_u16,
        cb2_i16,
        dense: dense_out,
        codebook,
        q_tier1,
        q_tier2,
    }
}

fn asymmetric_sample_loss(logit: f32, is_spam: bool, base_w: f32, tail_boost: f32) -> f64 {
    let bce = if is_spam {
        if logit >= 0.0 {
            (-logit).exp().ln_1p()
        } else {
            -logit + logit.exp().ln_1p()
        }
    } else {
        let base = if logit >= 0.0 {
            logit + (-logit).exp().ln_1p()
        } else {
            logit.exp().ln_1p()
        };
        if logit > CD_HAM_TAIL_PIVOT {
            let excess = logit - CD_HAM_TAIL_PIVOT;
            base + 0.5 * tail_boost * excess * excess / (1.0 + 0.25 * excess)
        } else {
            base
        }
    };
    f64::from(base_w) * f64::from(bce)
}

/// Exhaustive 4-Code Discrete Coordinate Descent over a 2-bit Tier-2 partition (`scale == 1.0` for
/// Stage-A morphological/URL unigrams, `scale == inter_scale` for Stage-B 1-skip bigrams).
#[allow(clippy::too_many_arguments)]
fn exhaustive_2bit_coordinate_descent(
    slot_range: std::ops::Range<usize>,
    postings: &Postings,
    posting_offset: usize,
    samples: &[Sample],
    head_weights: &[f32],
    allow_pos: &[bool],
    allow_neg: &[bool],
    neg_floor: Option<&[f32]>,
    bulk_confuser_head: bool,
    cb2: &[f32; CODEBOOK2_LEN],
    scale: f32,
    anchors: &[f32],
    anchor_offset: usize,
    q_tier2: &mut [u8],
    q_offset: usize,
    logits: &mut [f32],
    prior_l2: f64,
    anchor_l2: f64,
    passes: usize,
) {
    let tail_boost = if bulk_confuser_head {
        CD_HAM_TAIL_BOOST * 1.25
    } else {
        CD_HAM_TAIL_BOOST
    };
    let reg_loss = |w: f32, w0: f32| -> f64 {
        let wf = f64::from(w);
        let d = wf - f64::from(w0);
        0.5 * prior_l2 * wf * wf + 0.5 * anchor_l2 * d * d
    };

    for _ in 0..passes {
        for slot_idx in slot_range.clone() {
            if !allow_pos[slot_idx] && !allow_neg[slot_idx] {
                continue;
            }
            let post = postings.get(slot_idx - posting_offset);
            if post.is_empty() {
                continue;
            }
            let w0 = anchors[slot_idx - anchor_offset];
            let q_cur = usize::from(q_tier2[slot_idx - q_offset]);
            let w_cur = scale * cb2[q_cur];
            let floor = if !bulk_confuser_head && let Some(nf) = neg_floor {
                nf[slot_idx]
            } else {
                f32::NEG_INFINITY
            };

            let mut cur_loss = reg_loss(w_cur, w0);
            for &(s_idx, _) in post {
                let si = s_idx as usize;
                cur_loss += asymmetric_sample_loss(
                    logits[si],
                    samples[si].spam,
                    head_weights[si],
                    tail_boost,
                );
            }

            let mut best_q = q_cur;
            let mut best_loss = cur_loss;
            for (cand, &c_raw) in cb2.iter().enumerate() {
                if cand == q_cur {
                    continue;
                }
                let cw = scale * c_raw;
                if (!allow_pos[slot_idx] && cw > 0.0)
                    || (!allow_neg[slot_idx] && cw < 0.0)
                    || cw < floor - 1e-4
                {
                    continue;
                }
                let dw = cw - w_cur;
                let mut cand_loss = reg_loss(cw, w0);
                for &(s_idx, factor) in post {
                    let si = s_idx as usize;
                    cand_loss += asymmetric_sample_loss(
                        logits[si] + dw * factor,
                        samples[si].spam,
                        head_weights[si],
                        tail_boost,
                    );
                }
                if cand_loss + 1e-7 < best_loss {
                    best_loss = cand_loss;
                    best_q = cand;
                }
            }

            if best_q != q_cur {
                let dw = scale * cb2[best_q] - w_cur;
                q_tier2[slot_idx - q_offset] = best_q as u8;
                for &(s_idx, factor) in post {
                    logits[s_idx as usize] += dw * factor;
                }
            }
        }
    }
}

/// Exact 4-Bit Quantized Discrete Coordinate Descent with Bayesian Gaussian prior (`prior_l2`)
/// and AdaGrad continuous anchor (`anchor_l2`).
#[allow(clippy::too_many_arguments)]
fn discrete_coordinate_descent(
    slot_range: std::ops::Range<usize>,
    postings: &Postings,
    posting_offset: usize,
    samples: &[Sample],
    head_weights: &[f32],
    allow_pos: &[bool],
    allow_neg: &[bool],
    neg_floor: Option<&[f32]>,
    bulk_confuser_head: bool,
    codebook: &[f32; CODEBOOK_LEN],
    scale: f32,
    anchors: &[f32],
    anchor_offset: usize,
    q_indices: &mut [u8],
    q_offset: usize,
    logits: &mut [f32],
    prior_l2: f64,
    anchor_l2: f64,
    passes: usize,
) {
    let tail_boost = if bulk_confuser_head {
        CD_HAM_TAIL_BOOST * 1.25
    } else {
        CD_HAM_TAIL_BOOST
    };
    let reg_loss = |w: f32, w0: f32| -> f64 {
        let wf = f64::from(w);
        let d = wf - f64::from(w0);
        0.5 * prior_l2 * wf * wf + 0.5 * anchor_l2 * d * d
    };

    for _ in 0..passes {
        for slot_idx in slot_range.clone() {
            if !allow_pos[slot_idx] && !allow_neg[slot_idx] {
                continue;
            }
            let post = postings.get(slot_idx - posting_offset);
            if post.is_empty() {
                continue;
            }
            let w0 = anchors[slot_idx - anchor_offset];
            let q_cur = usize::from(q_indices[slot_idx - q_offset]);
            let w_cur = scale * codebook[q_cur];

            let mut grad = prior_l2 * f64::from(w_cur) + anchor_l2 * f64::from(w_cur - w0);
            let mut curv = prior_l2 + anchor_l2 + 1e-6;
            let mut cur_loss = reg_loss(w_cur, w0);

            for &(s_idx, factor) in post {
                let si = s_idx as usize;
                let is_spam = samples[si].spam;
                let sw = head_weights[si];
                let z = logits[si];
                cur_loss += asymmetric_sample_loss(z, is_spam, sw, tail_boost);

                let p = 1.0 / (1.0 + (-z).exp());
                let mut g = p - f32::from(u8::from(is_spam));
                let mut h = (p * (1.0 - p)).max(1e-4);
                if !is_spam && z > CD_HAM_TAIL_PIVOT {
                    let excess = z - CD_HAM_TAIL_PIVOT;
                    g += tail_boost * excess / (1.0 + 0.25 * excess);
                    h += tail_boost / (1.0 + 0.25 * excess);
                }
                let wf = f64::from(sw * factor);
                grad += wf * f64::from(g);
                curv += wf * f64::from(factor * h);
            }

            let w_newton = (f64::from(w_cur) - grad / curv) as f32;
            let floor = if !bulk_confuser_head && let Some(nf) = neg_floor {
                nf[slot_idx]
            } else {
                f32::NEG_INFINITY
            };

            let q_prop = usize::from(nearest_code(
                codebook,
                w_newton.max(floor) / scale,
                allow_pos[slot_idx],
                allow_neg[slot_idx],
            ));
            let mut candidates = [0usize; 5];
            let mut cand_len = 0usize;
            for cand in [
                0usize,
                q_prop,
                q_prop.saturating_sub(1),
                (q_prop + 1).min(CODEBOOK_LEN - 1),
                q_cur.saturating_sub(1),
            ] {
                if cand == q_cur || candidates[..cand_len].contains(&cand) {
                    continue;
                }
                let cw = scale * codebook[cand];
                if (!allow_pos[slot_idx] && cw > 0.0)
                    || (!allow_neg[slot_idx] && cw < 0.0)
                    || cw < floor - 1e-4
                {
                    continue;
                }
                candidates[cand_len] = cand;
                cand_len += 1;
            }

            let mut best_q = q_cur;
            let mut best_loss = cur_loss;
            for &cand in &candidates[..cand_len] {
                let cw = scale * codebook[cand];
                let dw = cw - w_cur;
                let mut cand_loss = reg_loss(cw, w0);
                for &(s_idx, factor) in post {
                    let si = s_idx as usize;
                    cand_loss += asymmetric_sample_loss(
                        logits[si] + dw * factor,
                        samples[si].spam,
                        head_weights[si],
                        tail_boost,
                    );
                }
                if cand_loss + 1e-7 < best_loss {
                    best_loss = cand_loss;
                    best_q = cand;
                }
            }

            if best_q != q_cur {
                let dw = scale * codebook[best_q] - w_cur;
                q_indices[slot_idx - q_offset] = best_q as u8;
                for &(s_idx, factor) in post {
                    logits[s_idx as usize] += dw * factor;
                }
            }
        }
    }
}

fn nearest_code(codebook: &[f32; CODEBOOK_LEN], val: f32, allow_pos: bool, allow_neg: bool) -> u8 {
    let mut best_q = 0u8;
    let mut best_dist = val.abs();
    for (q, &c) in codebook.iter().enumerate().skip(1) {
        if (!allow_pos && c > 0.0) || (!allow_neg && c < 0.0) {
            continue;
        }
        let d = (val - c).abs();
        if d < best_dist {
            best_dist = d;
            best_q = q as u8;
        }
    }
    best_q
}

fn nearest_code2(cb2: &[f32; CODEBOOK2_LEN], val: f32, allow_pos: bool, allow_neg: bool) -> u8 {
    let mut best_q = 0u8;
    let mut best_dist = val.abs();
    for (q, &c) in cb2.iter().enumerate().skip(1) {
        if (!allow_pos && c > 0.0) || (!allow_neg && c < 0.0) {
            continue;
        }
        let d = (val - c).abs();
        if d < best_dist {
            best_dist = d;
            best_q = q as u8;
        }
    }
    best_q
}

/// Asymmetric 4-bit (16-entry) `(1 + w^2)`-weighted `asinh` Lloyd-Max quantizer (`0 + 5 neg + 10 pos`),
/// preserving strong negative protective ham centroids alongside 10 positive spam centroids.
fn quantize_4bit_asymmetric(weights: &[f32]) -> ([f32; CODEBOOK_LEN], Vec<u8>) {
    const NEG_K: usize = 5;
    const POS_K: usize = 10;
    let mut codebook = [0.0f32; CODEBOOK_LEN];

    let mut neg_vals: Vec<f32> = weights.iter().copied().filter(|&w| w < 0.0).collect();
    let mut pos_vals: Vec<f32> = weights.iter().copied().filter(|&w| w > 0.0).collect();
    neg_vals.sort_by(|a, b| a.total_cmp(b));
    pos_vals.sort_by(|a, b| a.total_cmp(b));

    let neg_c = fit_lloyd_1d(&neg_vals, NEG_K, -0.5);
    let pos_c = fit_lloyd_1d(&pos_vals, POS_K, 0.5);
    codebook[1..=NEG_K].copy_from_slice(&neg_c);
    codebook[(1 + NEG_K)..CODEBOOK_LEN].copy_from_slice(&pos_c);

    let indices = weights
        .iter()
        .map(|&w| {
            if w == 0.0 {
                0u8
            } else {
                nearest_code(&codebook, w, w > 0.0, w < 0.0)
            }
        })
        .collect();

    (codebook, indices)
}

fn fit_lloyd_1d(sorted_vals: &[f32], k_count: usize, fallback: f32) -> Vec<f32> {
    if sorted_vals.is_empty() {
        return vec![fallback; k_count];
    }
    let min_a = sorted_vals[0].asinh();
    let max_a = sorted_vals[sorted_vals.len() - 1].asinh();
    let mut centroids = vec![0.0f32; k_count];
    for (i, c) in centroids.iter_mut().enumerate() {
        let t = if k_count <= 1 {
            0.5
        } else {
            (i as f32 + 0.5) / (k_count as f32)
        };
        *c = (min_a + t * (max_a - min_a)).sinh();
    }

    for _ in 0..LLOYD_ITERS {
        let mut sums = vec![0.0f64; k_count];
        let mut mass = vec![0.0f64; k_count];
        let mut k = 0usize;
        for &val in sorted_vals {
            while k + 1 < k_count && val > 0.5 * (centroids[k] + centroids[k + 1]) {
                k += 1;
            }
            let imp = 1.0 + f64::from(val * val);
            sums[k] += imp * f64::from(val);
            mass[k] += imp;
        }
        for i in 0..k_count {
            if mass[i] > 0.0 {
                centroids[i] = (sums[i] / mass[i]) as f32;
            }
        }
    }
    centroids
}

const LANGUAGE_STRENGTH: f32 = 4.0;

const SCRIPTS: &[(std::ops::RangeInclusive<char>, usize)] = &[
    ('\u{3040}'..='\u{30ff}', 1),
    ('\u{4e00}'..='\u{9fff}', 2),
    ('\u{ac00}'..='\u{d7af}', 3),
    ('\u{0400}'..='\u{052f}', 4),
    ('\u{0590}'..='\u{08ff}', 5),
    ('\u{0900}'..='\u{1fff}', 6),
    ('\u{0370}'..='\u{03ff}', 7),
];

const EVERYDAY_WORDS: &[&str] = &[
    "the and you your to of for is this with have from",
    "der die und sie ihre nicht für mit ist den von das",
    "le les vous votre pour est des une de la et dans",
    "el los su para por una de la que usted en con",
    "o os você seu sua para não uma de em com que",
    "il di che per è una non del la tuo con sono",
    "het een van uw voor niet je en de is met dit",
    "się nie na do jest w z twoje że i aby lub",
    "bir ve bu için ile hesabınız da değil olarak size",
    "yang dan untuk anda ini dari di tidak akun dengan",
    "och att du det är för en på inte din med av",
];

const LANGUAGES: usize = 8 + EVERYDAY_WORDS.len();

fn language(text: &str) -> usize {
    let mut scripts = [0usize; 8];
    let mut everyday = [0usize; EVERYDAY_WORDS.len()];
    let words = text
        .split(|c: char| !c.is_alphanumeric())
        .filter(|word| !word.is_empty())
        .take(400);
    let mut count = 0;
    for word in words {
        count += 1;
        let script = SCRIPTS
            .iter()
            .find(|(range, _)| word.chars().any(|c| range.contains(&c)))
            .map_or(0, |(_, script)| *script);
        scripts[script] += 1;
        for (hits, list) in everyday.iter_mut().zip(EVERYDAY_WORDS) {
            *hits += usize::from(list.split(' ').any(|known| known == word));
        }
    }
    if scripts[1] * 12 > count {
        return 1;
    }
    if let Some(script) = (1..scripts.len()).find(|&script| scripts[script] * 3 > count) {
        return script;
    }
    let (best, hits) = everyday
        .iter()
        .enumerate()
        .rev()
        .max_by_key(|(_, hits)| **hits)
        .map_or((0, 0), |(best, hits)| (best, *hits));
    if hits < 2 || hits * 25 < count {
        0
    } else {
        8 + best
    }
}
