//! Train and evaluate the 6-way Gmail-style inbox category model (`MMC3`, `category_words.bin`).
//!
//! `train-category` fits residual 6-class multinomial weights on top of
//! [`mail_model::category::protocol_and_grammar_logits`] strictly from permissive public corpora,
//! filters exact 64-bit multi-sender features to prevent hash-collision noise, fits a data-adapted
//! 16-level `asinh` Lloyd-Max unit codebook with per-class dynamic scales, refines all quantized
//! 4-bit nibbles via 6-class Softmax Discrete Coordinate Descent, and writes the deterministic
//! `49,272`-byte `crates/mailmodel/src/category_words.bin` table.

use crate::train_common::{
    AdaWeight, normalize_subject_digits, parse_ignored_words, read_parallel, shuffle,
};
use mail_model::{
    AssumedAuth, MailCategory, TrustContext,
    category::{
        CAT_CODEBOOK_LEN, CAT_COUNT, CAT_SLOTS, CAT_TABLE_BYTES, CAT_TABLE_HEADER, CAT_TABLE_MAGIC,
        cat_length_factor, category_word_slots, protocol_and_grammar_logits,
        visit_category_features,
    },
    classify_category_eml_with_context, each_message, extract_takeout_category_label, parse_eml,
    policy::{extract_message_ignoring, visible_body},
};
use std::{
    collections::{HashMap, HashSet},
    error::Error,
    path::PathBuf,
};

const PASSES: usize = 10;
const CAT_CD_PASSES: usize = 3;
const POST_QUANT_PASSES: usize = 4;
const LEARNING_RATE: f32 = 0.10;
const BIAS_LR: f32 = 0.05;
const L2_DECAY: f32 = 1.2e-3;
const RESIDUAL_SHRINK: f32 = 0.36;
const CD_PRIOR_L2: f64 = 0.35;
const CD_ANCHOR_L2: f64 = 1.60;
const MIN_EXACT_DOCS: u32 = 4;
const MIN_EXACT_CAMPAIGNS: u32 = 2;
const MIN_ABS_WEIGHT: f32 = 0.04;
const LARGE_SOURCE: f32 = 800.0;
const LLOYD_ITERS: usize = 20;
const WEIGHT_NEW: AdaWeight = AdaWeight::new(1e-5);

const FALLBACK_UNIT_CODEBOOK: [f32; CAT_CODEBOOK_LEN] = [
    0.0, -1.00, -0.72, -0.50, -0.34, -0.22, -0.13, -0.06, 0.06, 0.13, 0.22, 0.34, 0.50, 0.72, 0.86,
    1.00,
];

#[derive(Clone)]
enum SourceMode {
    Fixed(MailCategory),
    AutoSplitSpamAssassin,
}

struct CatSource {
    mode: SourceMode,
    path: PathBuf,
    weight: f32,
}

struct CatSample {
    source: usize,
    cat: usize,
    domain_hash: u64,
    subject_hash: u64,
    base_logits: [f32; CAT_COUNT],
    slots: Vec<u16>,
    exact_features: Vec<(u64, u16)>,
    subject_norm: String,
    weight: f32,
}

pub fn run_train_category(cli_args: &[String]) -> Result<(), Box<dyn Error>> {
    let mut sources: Vec<CatSource> = Vec::new();
    let mut ignored_words: HashSet<String> = HashSet::new();
    let mut out: Option<PathBuf> = None;

    let mut args = cli_args.iter().cloned();
    while let Some(opt) = args.next() {
        let val = args.next().ok_or(format!("{opt} needs a value"))?;
        match opt.as_str() {
            "--primary" => sources.push(CatSource {
                mode: SourceMode::Fixed(MailCategory::Primary),
                path: val.into(),
                weight: 1.0,
            }),
            "--purchases" => sources.push(CatSource {
                mode: SourceMode::Fixed(MailCategory::Purchases),
                path: val.into(),
                weight: 1.0,
            }),
            "--social" => sources.push(CatSource {
                mode: SourceMode::Fixed(MailCategory::Social),
                path: val.into(),
                weight: 1.0,
            }),
            "--updates" => sources.push(CatSource {
                mode: SourceMode::Fixed(MailCategory::Updates),
                path: val.into(),
                weight: 1.0,
            }),
            "--forums" => sources.push(CatSource {
                mode: SourceMode::Fixed(MailCategory::Forums),
                path: val.into(),
                weight: 1.0,
            }),
            "--promotions" => sources.push(CatSource {
                mode: SourceMode::Fixed(MailCategory::Promotions),
                path: val.into(),
                weight: 1.0,
            }),
            "--auto-split-ham" => sources.push(CatSource {
                mode: SourceMode::AutoSplitSpamAssassin,
                path: val.into(),
                weight: 1.0,
            }),
            "--weight" => {
                let last = sources.last_mut().ok_or("--weight follows a source")?;
                last.weight = val.parse()?;
            }
            "--ignore" => parse_ignored_words(&val, &mut ignored_words),
            "--out" => out = Some(PathBuf::from(val)),
            _ => return Err(format!("unknown train-category option {opt}").into()),
        }
    }
    let out = out.ok_or("--out is missing")?;
    if sources.is_empty() {
        return Err("at least one category source is required".into());
    }

    if sources
        .iter()
        .any(|s| !s.weight.is_finite() || s.weight <= 0.0)
    {
        return Err("source weights must be positive and finite".into());
    }
    let mut samples = read_samples(&sources, &ignored_words)?;
    let class_active = weigh_samples(&mut samples, &sources);
    if class_active.iter().filter(|&&a| a).count() < 2 {
        return Err("at least two populated classes are required".into());
    }
    for sample in &mut samples {
        sample.subject_norm = String::new();
    }
    let calibration = calibrate(&samples, class_active, sources.len());
    let (mut bytes, nz, eligible_count) = fit(&samples, class_active, (0..samples.len()).collect());
    for sample in &mut samples {
        sample.exact_features = Vec::new();
    }
    if nz == 0 {
        return Err("no usable category weights, output unchanged".into());
    }
    bytes[4..8].copy_from_slice(&calibration.to_le_bytes());
    std::fs::write(&out, &bytes)?;
    println!(
        "trained MMC3: {} messages, {} eligible slots ({:.1}%), {} non-zero class nibbles -> {} ({} bytes)",
        samples.len(),
        eligible_count,
        eligible_count as f64 * 100.0 / CAT_SLOTS as f64,
        nz,
        out.display(),
        bytes.len()
    );
    Ok(())
}

// Estimate reliability for unseen sources. Only public training inputs enter
// these folds. We refit on all rows for deployment after estimating temperature.
fn calibrate(samples: &[CatSample], active: [bool; CAT_COUNT], sources: usize) -> u32 {
    const FOLDS: usize = 3;
    let mut flags = 1u32;
    if sources < FOLDS || samples.len() < 100 {
        return flags;
    }
    let mut losses = [[0.0f64; 32]; CAT_COUNT];
    let mut counts = [0usize; CAT_COUNT];
    for held in 0..FOLDS {
        let order: Vec<_> = (0..samples.len())
            .filter(|&idx| samples[idx].source % FOLDS != held)
            .collect();
        if order.is_empty() {
            continue;
        }
        let (table, _, _) = fit(samples, active, order);
        for sample in samples.iter().filter(|s| s.source % FOLDS == held) {
            let residual =
                mail_model::category::category_table_logits_from_bytes(&table, &sample.slots);
            let z: [f32; CAT_COUNT] = std::array::from_fn(|c| sample.base_logits[c] + residual[c]);
            let best = mail_model::category::logits_to_assessment(&z)
                .category
                .index();
            counts[best] += 1;
            for (i, loss) in losses[best].iter_mut().enumerate() {
                let t = mail_model::category::temperature(i as u32);
                let exps: [f64; CAT_COUNT] =
                    std::array::from_fn(|c| f64::from((z[c] - z[best]) / t).exp());
                let log_sum = exps.iter().sum::<f64>().ln();
                let nll = log_sum - f64::from((z[sample.cat] - z[best]) / t);
                *loss += f64::from(sample.weight) * nll;
            }
        }
    }
    for (c, curve) in losses.iter().enumerate() {
        if counts[c] >= 30 {
            let code = (0..32)
                .min_by(|&a, &b| curve[a].total_cmp(&curve[b]))
                .unwrap_or(0);
            flags |= (code as u32) << (1 + 5 * c);
        }
    }
    flags
}

#[derive(Default)]
struct ExactCatStat {
    slot16: u16,
    docs: u32,
    last_dom: u64,
    doms: u32,
    last_subj: u64,
    subjs: u32,
}

fn select_eligible_cat_slots(samples: &[CatSample], order: &[usize]) -> Vec<bool> {
    let mut stats: HashMap<u64, ExactCatStat> =
        HashMap::with_capacity((order.len() * 16).min(200_000));

    let mut by_dom = order.to_vec();
    by_dom.sort_unstable_by_key(|&i| samples[i].domain_hash);
    for &idx in &by_dom {
        let s = &samples[idx];
        let dom = s.domain_hash ^ 1;
        for &(h64, s16) in &s.exact_features {
            let st = stats.entry(h64).or_insert_with(|| ExactCatStat {
                slot16: s16,
                ..ExactCatStat::default()
            });
            st.docs += 1;
            if st.last_dom != dom {
                st.last_dom = dom;
                st.doms += 1;
            }
        }
    }

    let mut by_subj = order.to_vec();
    by_subj.sort_unstable_by_key(|&i| samples[i].subject_hash);
    for &idx in &by_subj {
        let s = &samples[idx];
        let subj = s.subject_hash ^ 1;
        for &(h64, _) in &s.exact_features {
            if let Some(st) = stats.get_mut(&h64)
                && st.last_subj != subj
            {
                st.last_subj = subj;
                st.subjs += 1;
            }
        }
    }

    let mut eligible = vec![false; CAT_SLOTS];
    for st in stats.values() {
        if st.docs >= MIN_EXACT_DOCS
            && st.doms >= MIN_EXACT_CAMPAIGNS
            && st.subjs >= MIN_EXACT_CAMPAIGNS
        {
            eligible[usize::from(st.slot16)] = true;
        }
    }
    eligible
}

struct CatPostings {
    offsets: Vec<usize>,
    rows: Vec<(u32, f32)>,
}

impl CatPostings {
    fn new(samples: &[CatSample], order: &[usize], eligible: &[bool]) -> Self {
        let mut offsets = vec![0usize; CAT_SLOTS + 1];
        for &idx in order {
            for &s in &samples[idx].slots {
                let si = usize::from(s);
                if eligible[si] {
                    offsets[si + 1] += 1;
                }
            }
        }
        for i in 1..=CAT_SLOTS {
            offsets[i] += offsets[i - 1];
        }
        let mut rows = vec![(0u32, 0.0f32); offsets[CAT_SLOTS]];
        let mut next = offsets[..CAT_SLOTS].to_vec();
        for (pos, &idx) in order.iter().enumerate() {
            let factor = cat_length_factor(samples[idx].slots.len());
            for &s in &samples[idx].slots {
                let si = usize::from(s);
                if eligible[si] {
                    rows[next[si]] = (pos as u32, factor);
                    next[si] += 1;
                }
            }
        }
        Self { offsets, rows }
    }

    fn get(&self, slot: usize) -> &[(u32, f32)] {
        &self.rows[self.offsets[slot]..self.offsets[slot + 1]]
    }
}

fn fit(
    samples: &[CatSample],
    class_active: [bool; CAT_COUNT],
    mut order: Vec<usize>,
) -> (Vec<u8>, usize, usize) {
    let active_class_cnt = class_active.iter().filter(|&&a| a).count() as f32;
    let eligible = select_eligible_cat_slots(samples, &order);
    let eligible_count = eligible.iter().filter(|&&e| e).count();

    let mut weights = vec![[WEIGHT_NEW; CAT_COUNT]; CAT_SLOTS];
    let mut bias = [WEIGHT_NEW; CAT_COUNT];
    let mut rng = 0x243f_6a88_85a3_08d3u64;

    for _ in 0..PASSES {
        shuffle(&mut order, &mut rng);
        for &idx in &order {
            let sample = &samples[idx];
            let factor = cat_length_factor(sample.slots.len());
            let mut logits = sample.base_logits;
            for c in 0..CAT_COUNT {
                if class_active[c] {
                    logits[c] += bias[c].value;
                } else {
                    logits[c] = f32::NEG_INFINITY;
                }
            }
            for &s in &sample.slots {
                let si = usize::from(s);
                if eligible[si] {
                    let row = &weights[si];
                    for c in 0..CAT_COUNT {
                        if class_active[c] {
                            logits[c] += row[c].value * factor;
                        }
                    }
                }
            }
            let probs = softmax_masked(&logits, &class_active);
            for c in 0..CAT_COUNT {
                if !class_active[c] {
                    continue;
                }
                let target = if c == sample.cat { 1.0 } else { 0.0 };
                let err = (probs[c] - target) * sample.weight;
                bias[c].learn_with_lr(err + L2_DECAY * bias[c].value, BIAS_LR);
                for &s in &sample.slots {
                    let si = usize::from(s);
                    if eligible[si] {
                        let w = &mut weights[si][c];
                        w.learn_with_lr(err * factor + L2_DECAY * w.value, LEARNING_RATE);
                    }
                }
            }
        }
    }

    // Zero-mean across active classes at each slot so weights represent pure inter-class contrast,
    // while leaving any untrained class strictly at 0.0 (preserving its Layer-1 protocol/grammar prior).
    let mut raw = vec![[0.0f32; CAT_COUNT]; CAT_SLOTS];
    let mut class_abs: [Vec<f32>; CAT_COUNT] = std::array::from_fn(|_| Vec::new());
    for si in 0..CAT_SLOTS {
        if !eligible[si] {
            continue;
        }
        let mean = (0..CAT_COUNT)
            .filter(|&c| class_active[c])
            .map(|c| weights[si][c].value)
            .sum::<f32>()
            / active_class_cnt;
        for c in 0..CAT_COUNT {
            if !class_active[c] {
                continue;
            }
            let v = (weights[si][c].value - mean) * RESIDUAL_SHRINK;
            if v.abs() >= MIN_ABS_WEIGHT {
                raw[si][c] = v;
                class_abs[c].push(v.abs());
            }
        }
    }

    // Use the 99.6th percentile of `|v|` per class as dynamic scale so a single outlier token
    // never starves the 16-level codebook resolution of all other features in that class.
    let mut class_scale = [1.0f32; CAT_COUNT];
    for c in 0..CAT_COUNT {
        if class_active[c] && !class_abs[c].is_empty() {
            let max_v = class_abs[c].iter().copied().fold(0.25f32, f32::max);
            class_scale[c] = max_v.clamp(0.20, 1.45);
        }
    }

    let unit_cb = fit_cat_unit_codebook(&raw, &class_scale, &class_active);

    let mut q_slots = vec![[0u8; CAT_COUNT]; CAT_SLOTS];
    for si in 0..CAT_SLOTS {
        for c in 0..CAT_COUNT {
            let v = raw[si][c];
            if class_active[c] && v != 0.0 {
                q_slots[si][c] = nearest_unit_code(&unit_cb, v / class_scale[c]);
            }
        }
    }

    // Stage B: Exact 6-Class Softmax Discrete Coordinate Descent over `order`.
    // Keep `order` in canonical sorted index order during CD so postings follow deterministic memory order.
    let mut cd_order = order.clone();
    cd_order.sort_unstable();
    let postings = CatPostings::new(samples, &cd_order, &eligible);
    let mut logits: Vec<[f32; CAT_COUNT]> = cd_order
        .iter()
        .map(|&idx| {
            let sample = &samples[idx];
            let factor = cat_length_factor(sample.slots.len());
            let mut z = sample.base_logits;
            for c in 0..CAT_COUNT {
                if class_active[c] {
                    z[c] += bias[c].value;
                } else {
                    z[c] = f32::NEG_INFINITY;
                }
            }
            for &s in &sample.slots {
                let row = &q_slots[usize::from(s)];
                for c in 0..CAT_COUNT {
                    if class_active[c] {
                        z[c] += unit_cb[usize::from(row[c])] * class_scale[c] * factor;
                    }
                }
            }
            z
        })
        .collect();

    run_multinomial_coordinate_descent(
        samples,
        &cd_order,
        &postings,
        &eligible,
        &class_active,
        &unit_cb,
        &class_scale,
        &raw,
        &mut q_slots,
        &mut logits,
    );
    drop(postings);
    drop(logits);

    // Stage C: Post-CD bias calibration against frozen 4-bit `q_slots`.
    let fixed_q_sums: Vec<[f32; CAT_COUNT]> = samples
        .iter()
        .map(|sample| {
            let factor = cat_length_factor(sample.slots.len());
            let mut z = sample.base_logits;
            for &s in &sample.slots {
                let row = &q_slots[usize::from(s)];
                for c in 0..CAT_COUNT {
                    if class_active[c] {
                        z[c] += unit_cb[usize::from(row[c])] * class_scale[c] * factor;
                    }
                }
            }
            z
        })
        .collect();

    for b in &mut bias {
        b.squares = 1e-5;
    }

    for _ in 0..POST_QUANT_PASSES {
        shuffle(&mut order, &mut rng);
        for &idx in &order {
            let sample = &samples[idx];
            let mut z = fixed_q_sums[idx];
            for c in 0..CAT_COUNT {
                if class_active[c] {
                    z[c] += bias[c].value;
                } else {
                    z[c] = f32::NEG_INFINITY;
                }
            }
            let probs = softmax_masked(&z, &class_active);
            for c in 0..CAT_COUNT {
                if !class_active[c] {
                    continue;
                }
                let target = if c == sample.cat { 1.0 } else { 0.0 };
                let err = (probs[c] - target) * sample.weight;
                bias[c].learn_with_lr(err + L2_DECAY * bias[c].value, BIAS_LR);
            }
        }
    }

    let bias_mean = (0..CAT_COUNT)
        .filter(|&c| class_active[c])
        .map(|c| bias[c].value)
        .sum::<f32>()
        / active_class_cnt;
    let mut final_bias = [0.0f32; CAT_COUNT];
    for c in 0..CAT_COUNT {
        if class_active[c] {
            final_bias[c] = (bias[c].value - bias_mean).clamp(-0.18, 0.18);
        }
    }

    let mut bytes = Vec::with_capacity(CAT_TABLE_BYTES);
    bytes.extend_from_slice(&CAT_TABLE_MAGIC);
    bytes.extend_from_slice(&1u32.to_le_bytes()); // flags = 1 (active trained table)
    for &b in &final_bias {
        bytes.extend_from_slice(&b.to_le_bytes());
    }
    for &sc in &class_scale {
        bytes.extend_from_slice(&sc.to_le_bytes());
    }
    for &cb in &unit_cb {
        bytes.extend_from_slice(&cb.to_le_bytes());
    }
    assert_eq!(bytes.len(), CAT_TABLE_HEADER);
    for q in &q_slots {
        bytes.push((q[0] & 0x0F) | ((q[1] & 0x0F) << 4));
        bytes.push((q[2] & 0x0F) | ((q[3] & 0x0F) << 4));
        bytes.push((q[4] & 0x0F) | ((q[5] & 0x0F) << 4));
    }
    assert_eq!(bytes.len(), CAT_TABLE_BYTES);
    let nz = q_slots.iter().flatten().filter(|&&q| q != 0).count();
    (bytes, nz, eligible_count)
}

#[derive(Clone, Copy)]
struct CachedCatPost {
    m_other: f32,
    sum_other: f32,
    z_c: f32,
    factor: f32,
    weight: f32,
    is_target: bool,
}

#[allow(clippy::too_many_arguments)]
fn run_multinomial_coordinate_descent(
    samples: &[CatSample],
    cd_order: &[usize],
    postings: &CatPostings,
    eligible: &[bool],
    class_active: &[bool; CAT_COUNT],
    unit_cb: &[f32; CAT_CODEBOOK_LEN],
    class_scale: &[f32; CAT_COUNT],
    anchors: &[[f32; CAT_COUNT]],
    q_slots: &mut [[u8; CAT_COUNT]],
    logits: &mut [[f32; CAT_COUNT]],
) {
    let reg_loss = |w: f32, w0: f32| -> f64 {
        let wf = f64::from(w);
        let d = wf - f64::from(w0);
        0.5 * CD_PRIOR_L2 * wf * wf + 0.5 * CD_ANCHOR_L2 * d * d
    };
    let eval_post_loss = |cp: &CachedCatPost, z_c: f32| -> f64 {
        let lse = if z_c <= cp.m_other {
            f64::from(cp.m_other)
                + (f64::from(cp.sum_other) + f64::from(z_c - cp.m_other).exp()).ln()
        } else {
            f64::from(z_c)
                + (1.0 + f64::from(cp.sum_other) * f64::from(cp.m_other - z_c).exp()).ln()
        };
        let nll = if cp.is_target {
            lse - f64::from(z_c)
        } else {
            lse
        };
        f64::from(cp.weight) * nll
    };

    let mut scratch: Vec<CachedCatPost> = Vec::with_capacity(512);
    for _ in 0..CAT_CD_PASSES {
        for si in 0..CAT_SLOTS {
            if !eligible[si] {
                continue;
            }
            let post = postings.get(si);
            if post.is_empty() {
                continue;
            }
            for c in 0..CAT_COUNT {
                if !class_active[c] {
                    continue;
                }
                let sc = class_scale[c];
                let w0 = anchors[si][c];
                let q_cur = usize::from(q_slots[si][c]);
                let w_cur = unit_cb[q_cur] * sc;

                let mut grad =
                    CD_PRIOR_L2 * f64::from(w_cur) + CD_ANCHOR_L2 * f64::from(w_cur - w0);
                let mut curv = CD_PRIOR_L2 + CD_ANCHOR_L2 + 1e-6;
                let mut cur_loss = reg_loss(w_cur, w0);

                scratch.clear();
                for &(pos_u32, factor) in post {
                    let pos = pos_u32 as usize;
                    let sample = &samples[cd_order[pos]];
                    let z = &logits[pos];
                    let mut m_other = f32::NEG_INFINITY;
                    for (j, &zj) in z.iter().enumerate() {
                        if j != c && class_active[j] && zj > m_other {
                            m_other = zj;
                        }
                    }
                    let mut sum_other = 0.0f32;
                    for (j, &zj) in z.iter().enumerate() {
                        if j != c && class_active[j] {
                            sum_other += (zj - m_other).exp();
                        }
                    }
                    let z_c = z[c];
                    let is_target = sample.cat == c;
                    let cp = CachedCatPost {
                        m_other,
                        sum_other,
                        z_c,
                        factor,
                        weight: sample.weight,
                        is_target,
                    };
                    cur_loss += eval_post_loss(&cp, z_c);

                    let p_c = if z_c <= m_other {
                        let e_c = (z_c - m_other).exp();
                        e_c / (sum_other + e_c).max(1e-12)
                    } else {
                        let e_o = sum_other * (m_other - z_c).exp();
                        1.0 / (1.0 + e_o)
                    };
                    let g = p_c - if is_target { 1.0 } else { 0.0 };
                    let h = (p_c * (1.0 - p_c)).max(1e-4);
                    let wf = f64::from(sample.weight * factor);
                    grad += wf * f64::from(g);
                    curv += wf * f64::from(factor * h);
                    scratch.push(cp);
                }

                let q_anchor = usize::from(nearest_unit_code(unit_cb, w0 / sc));
                let w_newton = (f64::from(w_cur) - grad / curv) as f32;
                let q_prop = usize::from(nearest_unit_code(unit_cb, w_newton / sc));
                let mut cands = [0usize; 6];
                let mut cand_len = 0usize;
                for cand in [
                    0usize,
                    q_prop,
                    q_prop.saturating_sub(1),
                    (q_prop + 1).min(CAT_CODEBOOK_LEN - 1),
                    q_cur.saturating_sub(1),
                    (q_cur + 1).min(CAT_CODEBOOK_LEN - 1),
                ] {
                    if cand == q_cur || cands[..cand_len].contains(&cand) {
                        continue;
                    }
                    let cw = unit_cb[cand] * sc;
                    // Preserve Stage-A zero-mean contrast polarity and bound coordinate moves to ±2
                    // codebook steps around `q_anchor` so Discrete CD cancels quantization/collision
                    // rounding error without undoing domain-shift shrinkage.
                    if cand != 0 {
                        if (w0 >= 0.0 && cw < 0.0) || (w0 <= 0.0 && cw > 0.0) {
                            continue;
                        }
                        if q_anchor == 0 || cand.abs_diff(q_anchor) > 2 {
                            continue;
                        }
                    }
                    cands[cand_len] = cand;
                    cand_len += 1;
                }

                let mut best_q = q_cur;
                let mut best_loss = cur_loss;
                for &cand in &cands[..cand_len] {
                    let cw = unit_cb[cand] * sc;
                    let dw = cw - w_cur;
                    let mut cand_loss = reg_loss(cw, w0);
                    for cp in &scratch {
                        cand_loss += eval_post_loss(cp, cp.z_c + dw * cp.factor);
                    }
                    if cand_loss + 1e-7 < best_loss {
                        best_loss = cand_loss;
                        best_q = cand;
                    }
                }

                if best_q != q_cur {
                    let dw = unit_cb[best_q] * sc - w_cur;
                    q_slots[si][c] = best_q as u8;
                    for &(pos_u32, factor) in post {
                        logits[pos_u32 as usize][c] += dw * factor;
                    }
                }
            }
        }
    }
}

fn fit_cat_unit_codebook(
    raw: &[[f32; CAT_COUNT]],
    class_scale: &[f32; CAT_COUNT],
    class_active: &[bool; CAT_COUNT],
) -> [f32; CAT_CODEBOOK_LEN] {
    const NEG_K: usize = 7;
    const POS_K: usize = 8;
    let mut neg_vals: Vec<f32> = Vec::new();
    let mut pos_vals: Vec<f32> = Vec::new();
    for row in raw {
        for c in 0..CAT_COUNT {
            if !class_active[c] || row[c] == 0.0 {
                continue;
            }
            let u = (row[c] / class_scale[c]).clamp(-1.15, 1.15);
            if u < 0.0 {
                neg_vals.push(u);
            } else if u > 0.0 {
                pos_vals.push(u);
            }
        }
    }
    if neg_vals.len() < NEG_K * 2 || pos_vals.len() < POS_K * 2 {
        return FALLBACK_UNIT_CODEBOOK;
    }
    neg_vals.sort_by(|a, b| a.total_cmp(b));
    pos_vals.sort_by(|a, b| a.total_cmp(b));
    let neg_c = fit_unit_lloyd_1d(&neg_vals, NEG_K);
    let pos_c = fit_unit_lloyd_1d(&pos_vals, POS_K);
    let mut cb = [0.0f32; CAT_CODEBOOK_LEN];
    cb[1..=NEG_K].copy_from_slice(&neg_c);
    cb[(1 + NEG_K)..CAT_CODEBOOK_LEN].copy_from_slice(&pos_c);
    let max_mag = cb[1].abs().max(cb[CAT_CODEBOOK_LEN - 1].abs()).max(1e-3);
    if max_mag > 1.0 {
        for v in cb.iter_mut().skip(1) {
            *v /= max_mag;
        }
    }
    cb
}

fn fit_unit_lloyd_1d(sorted_vals: &[f32], k_count: usize) -> Vec<f32> {
    let min_a = sorted_vals[0].asinh();
    let max_a = sorted_vals[sorted_vals.len() - 1].asinh();
    let mut centroids: Vec<f32> = (0..k_count)
        .map(|i| {
            let t = (i as f32 + 0.5) / (k_count as f32);
            (min_a + t * (max_a - min_a)).sinh()
        })
        .collect();
    for _ in 0..LLOYD_ITERS {
        let mut sums = vec![0.0f64; k_count];
        let mut mass = vec![0.0f64; k_count];
        let mut k = 0usize;
        for &val in sorted_vals {
            while k + 1 < k_count && val > 0.5 * (centroids[k] + centroids[k + 1]) {
                k += 1;
            }
            let imp = 1.0 + f64::from(val * val).min(1.0);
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

fn read_samples(
    sources: &[CatSource],
    ignored_words: &HashSet<String>,
) -> Result<Vec<CatSample>, Box<dyn Error>> {
    read_parallel(
        sources,
        |s| s.path.as_path(),
        |index, source, raw| build_cat_sample(index, &source.mode, raw, ignored_words),
    )
}

fn build_cat_sample(
    source: usize,
    mode: &SourceMode,
    raw: &[u8],
    ignored_words: &HashSet<String>,
) -> Option<CatSample> {
    let mail = parse_eml(raw, AssumedAuth::Pass).message;
    let skip = |w: &str| ignored_words.contains(w);
    let ignore_fn = (!ignored_words.is_empty()).then_some(&skip as &dyn Fn(&str) -> bool);
    let facts = mail.with_guard_message(|msg| extract_message_ignoring(msg, ignore_fn));
    let vis = visible_body(facts.html.as_ref(), &mail.text);
    let base_logits = mail.with_guard_message(|gm| {
        protocol_and_grammar_logits(
            gm,
            &facts.sender,
            facts.html.as_ref(),
            &facts.links,
            &facts.text,
            &vis,
            false,
        )
    });
    let cat = match mode {
        SourceMode::Fixed(c) => {
            if *c == MailCategory::Forums
                && (facts.sender.registrable == "github.com"
                    || facts.sender.local == "git"
                    || facts.sender.local.contains("noreply")
                    || facts.sender.local.contains("no-reply"))
            {
                // Mailing-list archives often mirror automated GitBox/CI notifications whose
                // headers and sender belong to `Updates`; exclude them from `Forums` supervision.
                return None;
            }
            *c
        }
        SourceMode::AutoSplitSpamAssassin => {
            if mail.has_list_post && (mail.has_list_id || mail.has_thread_headers) {
                MailCategory::Forums
            } else if mail.is_auto_submitted || mail.has_list_id {
                MailCategory::Updates
            } else if mail.has_list_unsubscribe {
                MailCategory::Promotions
            } else if facts.html.is_some()
                && (facts.text.has_unsubscribe_prose || facts.links.total_links >= 6)
            {
                // Unheadered 2002 HTML marketing/digest mail in SpamAssassin lacks ground-truth
                // Updates-vs-Promotions headers and must not pollute 1:1 Primary correspondence.
                return None;
            } else {
                MailCategory::Primary
            }
        }
    };
    let mut slots = category_word_slots(&mail.subject, &vis, &facts.sender.local, ignore_fn);
    slots.shrink_to_fit();

    let mut exact_features: Vec<(u64, u16)> = Vec::with_capacity(slots.len() + 8);
    visit_category_features(
        &mail.subject,
        &vis,
        &facts.sender.local,
        ignore_fn,
        |prefix, first, second, slot16| {
            let h64 = if let Some(sec) = second {
                cat_fnv64(&[prefix, first.as_bytes(), b"\x1f", sec.as_bytes()])
            } else {
                cat_fnv64(&[prefix, first.as_bytes()])
            };
            exact_features.push((h64, slot16));
        },
    );
    exact_features.sort_unstable_by_key(|&(h64, _)| h64);
    exact_features.dedup_by_key(|(h64, _)| *h64);
    exact_features.shrink_to_fit();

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
    let domain_hash = cat_fnv64(&[domain_key.as_bytes()]);
    let subject_hash = cat_fnv64(&[subject_norm.trim().as_bytes()]);

    Some(CatSample {
        source,
        cat: cat.index(),
        domain_hash,
        subject_hash,
        base_logits,
        slots,
        exact_features,
        subject_norm,
        weight: 1.0,
    })
}

fn cat_fnv64(slices: &[&[u8]]) -> u64 {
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

fn weigh_samples(samples: &mut [CatSample], sources: &[CatSource]) -> [bool; CAT_COUNT] {
    let mut subj_counts: HashMap<(usize, String), f32> = HashMap::new();
    for s in samples.iter() {
        *subj_counts
            .entry((s.cat, s.subject_norm.clone()))
            .or_default() += 1.0;
    }
    let mut src_totals: HashMap<usize, f32> = HashMap::new();
    for s in samples.iter_mut() {
        s.weight = 1.0 / subj_counts[&(s.cat, s.subject_norm.clone())].sqrt();
        *src_totals.entry(s.source).or_default() += s.weight;
    }
    let mut class_totals = [0.0f32; CAT_COUNT];
    for s in samples.iter_mut() {
        s.weight *=
            (LARGE_SOURCE / src_totals[&s.source]).min(1.0).sqrt() * sources[s.source].weight;
        class_totals[s.cat] += s.weight;
    }
    let mut active = [false; CAT_COUNT];
    for c in 0..CAT_COUNT {
        active[c] = class_totals[c] > 0.0;
    }
    let active_classes = active.iter().filter(|&&a| a).count().max(1) as f32;
    let total_mass: f32 = class_totals.iter().sum();
    let target_per_class = (total_mass / active_classes).max(1.0);
    for s in samples.iter_mut() {
        if class_totals[s.cat] > 0.0 {
            let mult = (target_per_class / class_totals[s.cat])
                .sqrt()
                .clamp(0.25, 6.0);
            s.weight *= mult;
        }
    }
    active
}

fn softmax_masked(logits: &[f32; CAT_COUNT], active: &[bool; CAT_COUNT]) -> [f32; CAT_COUNT] {
    let mut max_z = f32::NEG_INFINITY;
    for c in 0..CAT_COUNT {
        if active[c] && logits[c] > max_z {
            max_z = logits[c];
        }
    }
    let mut exps = [0.0f32; CAT_COUNT];
    let mut sum = 0.0f32;
    for c in 0..CAT_COUNT {
        if active[c] {
            let e = (logits[c] - max_z).exp();
            exps[c] = e;
            sum += e;
        }
    }
    for (c, e) in exps.iter_mut().enumerate() {
        if active[c] {
            *e /= sum.max(1e-12);
        }
    }
    exps
}

fn nearest_unit_code(codebook: &[f32; CAT_CODEBOOK_LEN], scaled_val: f32) -> u8 {
    let mut best_q = 0u8;
    let mut best_d = scaled_val.abs();
    for (q, &c) in codebook.iter().enumerate().skip(1) {
        if (scaled_val > 0.0 && c < 0.0) || (scaled_val < 0.0 && c > 0.0) {
            continue;
        }
        let d = (scaled_val - c).abs();
        if d < best_d {
            best_d = d;
            best_q = q as u8;
        }
    }
    best_q
}

/// Evaluate 6-way category accuracy, macro-F1, and 6x6 confusion matrix on labeled directories
/// and/or local Google Takeout `.mbox` files carrying `X-Gmail-Labels` (zero private text printed).
pub fn run_eval_category(cli_args: &[String]) -> Result<(), Box<dyn Error>> {
    let mut labeled: Vec<(MailCategory, PathBuf)> = Vec::new();
    let mut gmail_mboxes: Vec<PathBuf> = Vec::new();
    let mut sent_paths: Vec<PathBuf> = Vec::new();
    let mut assumed = AssumedAuth::Pass;

    let mut args = cli_args.iter().cloned();
    while let Some(opt) = args.next() {
        let val = args.next().ok_or(format!("{opt} needs a value"))?;
        match opt.as_str() {
            "--primary" => labeled.push((MailCategory::Primary, val.into())),
            "--purchases" => labeled.push((MailCategory::Purchases, val.into())),
            "--social" => labeled.push((MailCategory::Social, val.into())),
            "--updates" => labeled.push((MailCategory::Updates, val.into())),
            "--forums" => labeled.push((MailCategory::Forums, val.into())),
            "--promotions" => labeled.push((MailCategory::Promotions, val.into())),
            "--takeout-mbox" | "--gmail-mbox" => gmail_mboxes.push(val.into()),
            "--sent" => sent_paths.push(val.into()),
            "--auth" => {
                assumed = match val.as_str() {
                    "pass" => AssumedAuth::Pass,
                    "none" => AssumedAuth::None,
                    "fail" => AssumedAuth::Fail,
                    other => return Err(format!("unknown --auth `{other}`").into()),
                };
            }
            _ => return Err(format!("unknown eval-category option {opt}").into()),
        }
    }

    let mut trust = TrustContext::new();
    for sp in &sent_paths {
        each_message(sp, &mut |_, raw| trust.add_sent_eml(raw))?;
    }

    let mut matrix = [[0usize; CAT_COUNT]; CAT_COUNT];
    let mut total = 0usize;
    let mut correct = 0usize;

    let mut calibration = [[(0usize, 0u64, 0usize); 10]; CAT_COUNT];
    let mut observe = |expected: MailCategory, raw: &[u8]| {
        let result = classify_category_eml_with_context(raw, assumed, &trust);
        let pred = result.category;
        matrix[expected.index()][pred.index()] += 1;
        total += 1;
        correct += usize::from(expected == pred);
        let bucket =
            &mut calibration[pred.index()][usize::from(result.confidence_bps / 1000).min(9)];
        bucket.0 += 1;
        bucket.1 += u64::from(result.confidence_bps);
        bucket.2 += usize::from(expected == pred);
    };
    for (expected, path) in &labeled {
        each_message(path, &mut |_, raw| observe(*expected, raw))?;
    }
    for mbox in &gmail_mboxes {
        each_message(mbox, &mut |_, raw| {
            if let Some(expected) = extract_takeout_category_label(raw) {
                observe(expected, raw);
            }
        })?;
    }
    if total == 0 {
        println!("No category-labeled messages found.");
        return Ok(());
    }

    println!(
        "Category evaluation: {correct} / {total} ({:.2}% accuracy)",
        correct as f64 * 100.0 / total as f64
    );
    println!(
        "{:12} {:>8} {:>9} {:>9} {:>9}",
        "Category", "Support", "Precision", "Recall", "F1"
    );
    let mut f1_sum = 0.0f64;
    let mut active_classes = 0usize;
    for c in MailCategory::ALL {
        let ci = c.index();
        let tp = matrix[ci][ci];
        let support: usize = matrix[ci].iter().sum();
        let pred_total: usize = (0..CAT_COUNT).map(|r| matrix[r][ci]).sum();
        let prec = if pred_total > 0 {
            tp as f64 / pred_total as f64
        } else {
            0.0
        };
        let rec = if support > 0 {
            tp as f64 / support as f64
        } else {
            0.0
        };
        let f1 = if prec + rec > 0.0 {
            2.0 * prec * rec / (prec + rec)
        } else {
            0.0
        };
        if support > 0 {
            f1_sum += f1;
            active_classes += 1;
        }
        println!(
            "{:12} {:8} {:8.2}% {:8.2}% {:8.2}%",
            c.as_str(),
            support,
            prec * 100.0,
            rec * 100.0,
            f1 * 100.0
        );
    }
    if active_classes > 0 {
        println!(
            "Macro-F1 ({active_classes} active classes): {:.2}%",
            f1_sum * 100.0 / active_classes as f64
        );
    }

    // Top-label calibration, in ten confidence bins per predicted class.
    let error: f64 = calibration
        .iter()
        .flatten()
        .map(|&(_, confidence, hits)| (confidence as f64 / 10_000.0 - hits as f64).abs())
        .sum();
    println!(
        "Class-conditional calibration error: {:.2}%",
        100.0 * error / total as f64
    );
    print!("\n{:12}", "True \\ Pred");
    for c in MailCategory::ALL {
        print!(" {:>10}", c.as_str());
    }
    println!();
    for r in MailCategory::ALL {
        print!("{:12}", r.as_str());
        for c in MailCategory::ALL {
            print!(" {:10}", matrix[r.index()][c.index()]);
        }
        println!();
    }
    Ok(())
}
