//! Train and evaluate the 6-way Gmail-style inbox category model (`MMC2`, `category_words.bin`).
//!
//! `train-category` fits residual 6-class multinomial weights on top of
//! [`mail_model::category::protocol_and_grammar_logits`] strictly from permissive public corpora,
//! quantizes onto a 16-level unit codebook with per-class dynamic scales, and writes the
//! deterministic `49,272`-byte `crates/mailmodel/src/category_words.bin` table.

use mail_model::{
    AssumedAuth, MailCategory, TrustContext,
    category::{
        CAT_CODEBOOK_LEN, CAT_COUNT, CAT_SLOTS, CAT_TABLE_BYTES, CAT_TABLE_HEADER, CAT_TABLE_MAGIC,
        cat_length_factor, category_word_slots, protocol_and_grammar_logits,
    },
    classify_category_eml_with_context, each_message, extract_takeout_category_label, parse_eml,
    policy::{extract_message_ignoring, visible_body},
};
use std::{
    collections::{HashMap, HashSet},
    error::Error,
    path::PathBuf,
    sync::Mutex,
};

const PASSES: usize = 10;
const POST_QUANT_PASSES: usize = 3;
const LEARNING_RATE: f32 = 0.12;
const BIAS_LR: f32 = 0.05;
const L2_DECAY: f32 = 1.5e-4;
const MIN_SLOT_DOCS: u32 = 3;
const MIN_ABS_WEIGHT: f32 = 0.04;
const LARGE_SOURCE: f32 = 800.0;
const READERS: usize = 5;

const UNIT_CODEBOOK: [f32; CAT_CODEBOOK_LEN] = [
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
    base_logits: [f32; CAT_COUNT],
    slots: Vec<u16>,
    subject_norm: String,
    weight: f32,
}

#[derive(Clone, Copy)]
struct AdaWeight {
    value: f32,
    squares: f32,
}

impl AdaWeight {
    const NEW: Self = Self {
        value: 0.0,
        squares: 1e-5,
    };

    fn learn(&mut self, grad: f32, lr: f32) {
        self.squares += grad * grad;
        self.value -= lr / self.squares.sqrt() * grad;
    }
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
            "--ignore" => {
                for word in val.split(',') {
                    let clean = word.trim().to_lowercase();
                    if !clean.is_empty() {
                        ignored_words.insert(clean.clone());
                        for part in clean.split('.') {
                            if !part.is_empty() {
                                ignored_words.insert(part.to_owned());
                            }
                        }
                    }
                }
            }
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
    if nz == 0 {
        return Err("no usable category weights, output unchanged".into());
    }
    bytes[4..8].copy_from_slice(&calibration.to_le_bytes());
    std::fs::write(&out, &bytes)?;
    println!(
        "trained MMC2: {} messages, {} eligible slots ({:.1}%), {} non-zero class nibbles -> {} ({} bytes)",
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
                let sum: f64 = z.iter().map(|v| f64::from((*v - z[best]) / t).exp()).sum();
                *loss += f64::from(sample.weight)
                    * (sum.ln() + f64::from((z[best] - z[sample.cat]) / t));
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

fn fit(
    samples: &[CatSample],
    class_active: [bool; CAT_COUNT],
    mut order: Vec<usize>,
) -> (Vec<u8>, usize, usize) {
    let active_class_cnt = class_active.iter().filter(|&&a| a).count() as f32;
    let mut slot_docs = vec![0u32; CAT_SLOTS];
    for &idx in &order {
        for &slot_id in &samples[idx].slots {
            slot_docs[usize::from(slot_id)] += 1;
        }
    }
    let eligible: Vec<bool> = slot_docs.iter().map(|&n| n >= MIN_SLOT_DOCS).collect();
    let eligible_count = eligible.iter().filter(|&&e| e).count();

    let mut weights = vec![[AdaWeight::NEW; CAT_COUNT]; CAT_SLOTS];
    let mut bias = [AdaWeight::NEW; CAT_COUNT];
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
                let row = &weights[usize::from(s)];
                for c in 0..CAT_COUNT {
                    if class_active[c] {
                        logits[c] += row[c].value * factor;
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
                bias[c].learn(err + L2_DECAY * bias[c].value, BIAS_LR);
                for &s in &sample.slots {
                    let si = usize::from(s);
                    if eligible[si] {
                        let w = &mut weights[si][c];
                        w.learn(err * factor + L2_DECAY * w.value, LEARNING_RATE);
                    }
                }
            }
        }
    }

    // Zero-mean across active classes at each slot so weights represent pure inter-class contrast,
    // while leaving any untrained class strictly at 0.0 (preserving its Layer-1 protocol/grammar prior).
    let mut raw = vec![[0.0f32; CAT_COUNT]; CAT_SLOTS];
    let mut max_abs = [0.25f32; CAT_COUNT];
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
            let v = (weights[si][c].value - mean) * 0.42;
            if v.abs() >= MIN_ABS_WEIGHT {
                raw[si][c] = v;
                if v.abs() > max_abs[c] {
                    max_abs[c] = v.abs();
                }
            }
        }
    }

    let mut class_scale = [1.0f32; CAT_COUNT];
    for c in 0..CAT_COUNT {
        class_scale[c] = if class_active[c] {
            max_abs[c].clamp(0.20, 1.8)
        } else {
            1.0
        };
    }

    let mut q_slots = vec![[0u8; CAT_COUNT]; CAT_SLOTS];
    for si in 0..CAT_SLOTS {
        for c in 0..CAT_COUNT {
            let v = raw[si][c];
            if class_active[c] && v != 0.0 {
                q_slots[si][c] = nearest_unit_code(v / class_scale[c]);
            }
        }
    }

    // Post-quantization bias calibration against frozen 4-bit `q_slots`.
    let fixed_q_sums: Vec<[f32; CAT_COUNT]> = samples
        .iter()
        .map(|sample| {
            let factor = cat_length_factor(sample.slots.len());
            let mut z = sample.base_logits;
            for &s in &sample.slots {
                let row = &q_slots[usize::from(s)];
                for c in 0..CAT_COUNT {
                    if class_active[c] {
                        z[c] += UNIT_CODEBOOK[usize::from(row[c])] * class_scale[c] * factor;
                    }
                }
            }
            z
        })
        .collect();

    for _ in 0..POST_QUANT_PASSES {
        shuffle(&mut order, &mut rng);
        for &idx in &order {
            let sample = &samples[idx];
            let mut logits = fixed_q_sums[idx];
            for c in 0..CAT_COUNT {
                if class_active[c] {
                    logits[c] += bias[c].value;
                } else {
                    logits[c] = f32::NEG_INFINITY;
                }
            }
            let probs = softmax_masked(&logits, &class_active);
            for c in 0..CAT_COUNT {
                if !class_active[c] {
                    continue;
                }
                let target = if c == sample.cat { 1.0 } else { 0.0 };
                let err = (probs[c] - target) * sample.weight;
                bias[c].learn(err + L2_DECAY * bias[c].value, BIAS_LR * 0.5);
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
            final_bias[c] = (bias[c].value - bias_mean).clamp(-0.65, 0.65);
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
    for &cb in &UNIT_CODEBOOK {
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

fn read_samples(
    sources: &[CatSource],
    ignored_words: &HashSet<String>,
) -> Result<Vec<CatSample>, Box<dyn Error>> {
    let next = Mutex::new(sources.iter().enumerate());
    let found: Vec<Result<Vec<CatSample>, String>> =
        sources.iter().map(|_| Ok(Vec::new())).collect();
    let found = Mutex::new(found);
    std::thread::scope(|scope| {
        for _ in 0..READERS {
            scope.spawn(|| {
                loop {
                    let Some((index, source)) = next.lock().unwrap().next() else {
                        return;
                    };
                    let mut out = Vec::new();
                    let done = each_message(&source.path, &mut |_, raw| {
                        if let Some(s) = build_cat_sample(index, &source.mode, raw, ignored_words) {
                            out.push(s);
                        }
                    });
                    found.lock().unwrap()[index] = done
                        .map(|()| out)
                        .map_err(|e| format!("{}: {e}", source.path.display()));
                }
            });
        }
    });

    let mut all = Vec::new();
    for (res, src) in found.into_inner()?.into_iter().zip(sources) {
        let vec = res?;
        println!("{}: {}", src.path.display(), vec.len());
        all.extend(vec);
    }
    Ok(all)
}

fn build_cat_sample(
    source: usize,
    mode: &SourceMode,
    raw: &[u8],
    ignored_words: &HashSet<String>,
) -> Option<CatSample> {
    let mail = parse_eml(raw, AssumedAuth::Pass).message;
    let cat = match mode {
        SourceMode::Fixed(c) => *c,
        SourceMode::AutoSplitSpamAssassin => {
            if mail.has_list_post && (mail.has_list_id || mail.has_thread_headers) {
                MailCategory::Forums
            } else if mail.is_auto_submitted || mail.has_list_id {
                MailCategory::Updates
            } else if mail.has_list_unsubscribe {
                MailCategory::Promotions
            } else {
                MailCategory::Primary
            }
        }
    };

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
    let mut slots = category_word_slots(&mail.subject, &vis, &facts.sender.local, ignore_fn);
    slots.shrink_to_fit();
    let subject_norm: String = mail
        .subject
        .chars()
        .map(|c| {
            if c.is_numeric() {
                '0'
            } else {
                c.to_ascii_lowercase()
            }
        })
        .collect();

    Some(CatSample {
        source,
        cat: cat.index(),
        base_logits,
        slots,
        subject_norm,
        weight: 1.0,
    })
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

fn nearest_unit_code(scaled_val: f32) -> u8 {
    let mut best_q = 0u8;
    let mut best_d = scaled_val.abs();
    for (q, &c) in UNIT_CODEBOOK.iter().enumerate().skip(1) {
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

fn shuffle(order: &mut [usize], random: &mut u64) {
    for i in (1..order.len()).rev() {
        *random ^= *random << 13;
        *random ^= *random >> 7;
        *random ^= *random << 17;
        order.swap(i, (*random % (i as u64 + 1)) as usize);
    }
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
