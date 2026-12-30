//! Benchmark evaluator and single-message inspector for `mailmodel`.

use mail_model::{
    AssumedAuth, SampleLabel, SampleVerdict, TrustContext, changes, each_message,
    score_eml_with_context,
};
use std::collections::BTreeMap;
use std::error::Error;
use std::io::{BufWriter, Write};
use std::path::PathBuf;
use std::time::{Duration, Instant};

const EXAMPLES: usize = 10;

pub fn run_score(args: &[String]) -> Result<(), Box<dyn Error>> {
    let mut eml_path: Option<PathBuf> = None;
    let mut sent: Vec<PathBuf> = Vec::new();
    let mut trusted: Vec<String> = Vec::new();
    let mut auth = AssumedAuth::None;
    let mut iter = args.iter();
    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "--sent" => {
                let val = iter.next().ok_or("--sent needs a path")?;
                sent.push(PathBuf::from(val));
            }
            "--trust" => {
                let val = iter.next().ok_or("--trust needs an address or domain")?;
                trusted.push(val.clone());
            }
            "--auth" => {
                let val = iter.next().ok_or("--auth needs pass, none, or fail")?;
                auth = parse_auth(val)?;
            }
            other if !other.starts_with('-') && eml_path.is_none() => {
                eml_path = Some(PathBuf::from(other));
            }
            other => return Err(format!("unknown argument `{other}`").into()),
        }
    }
    let path = eml_path.ok_or("usage: mailmodel score <file.eml> [--auth none|pass|fail] [--sent <path>] [--trust <addr|domain>]")?;
    let mut trust = TrustContext::new();
    for t in &trusted {
        trust.add_trusted_sender(t);
    }
    for s in &sent {
        each_message(s, &mut |_, raw| trust.add_sent_eml(raw))?;
    }
    let raw = std::fs::read(&path)?;
    let verdict = score_eml_with_context(&raw, auth, &trust, None, None);
    println!("{}", serde_json::to_string_pretty(&verdict)?);
    Ok(())
}

pub fn run_eval(args: &[String]) -> Result<(), Box<dyn Error>> {
    let mut samples: Vec<(SampleLabel, PathBuf)> = Vec::new();
    let (mut sent, mut out, mut baseline) = (Vec::new(), None, None);
    let mut auth = AssumedAuth::Pass;
    let mut quantiles = false;
    let mut iter = args.iter();
    while let Some(option) = iter.next() {
        if option == "--quantiles" {
            quantiles = true;
            continue;
        }
        let value = iter.next().ok_or(format!("{option} needs a value"))?;
        let path = PathBuf::from(value);
        match option.as_str() {
            "--ham" => samples.push((SampleLabel::Ham, path)),
            "--spam" => samples.push((SampleLabel::Spam, path)),
            "--phish" => samples.push((SampleLabel::Phish, path)),
            "--sent" => sent.push(path),
            "--out" => out = Some(path),
            "--baseline" => baseline = Some(path),
            "--auth" => auth = parse_auth(value)?,
            _ => return Err(format!("unknown option {option}").into()),
        }
    }

    let mut trust = TrustContext::new();
    for s in &sent {
        each_message(s, &mut |_, raw| trust.add_sent_eml(raw))?;
    }

    let mut verdicts = Vec::new();
    let mut diag: Vec<(SampleLabel, bool, bool, bool, usize, f32, f32)> = Vec::new();
    let mut times = Vec::new();
    for (label, path) in &samples {
        each_message(path, &mut |file, raw| {
            let started = Instant::now();
            let verdict = score_eml_with_context(raw, auth, &trust, None, None);
            times.push(started.elapsed());
            if quantiles {
                let parsed = mail_model::parse_eml(raw, auth);
                let (prot, bulk, u_cnt, g, b) = parsed.message.with_guard_message(|gm| {
                    let ext = mail_model::extract_message(gm);
                    let bulk = gm.has_list_headers || ext.links.unique_domains.len() > 1;
                    let u_cnt = mail_model::prior::unigram_slot_count(&ext.text.word_slots);
                    let (g, b) = mail_model::prior::spam_scores_full(
                        &ext.text.word_slots,
                        &ext.text.body_unigram_seq,
                        ext.dense_mask,
                    );
                    (
                        verdict.spam.protected_known_or_transactional,
                        bulk,
                        u_cnt,
                        g,
                        b,
                    )
                });
                let caught = verdict.has_phishing_warning() || verdict.spam.flagged;
                diag.push((*label, caught, prot, bulk, u_cnt, g, b));
            }
            verdicts.push(SampleVerdict::new(file.to_owned(), *label, verdict));
        })?;
    }

    for label in [SampleLabel::Ham, SampleLabel::Spam, SampleLabel::Phish] {
        summarize(label, &verdicts);
        if quantiles {
            summarize_quantiles(label, &diag);
        }
    }
    if !times.is_empty() {
        times.sort_unstable();
        let at = |share: usize| times[(times.len() - 1) * share / 100];
        let total: Duration = times.iter().sum();
        println!(
            "time per message, parsing included: mean {:?}, median {:?}, 99% below {:?}, longest {:?}",
            total / times.len() as u32,
            at(50),
            at(99),
            at(100)
        );
    }
    if let Some(path) = baseline {
        let old = std::fs::read_to_string(path)?
            .lines()
            .map(serde_json::from_str)
            .collect::<Result<Vec<SampleVerdict>, _>>()?;
        compare(&old, &verdicts);
    }
    if let Some(path) = out {
        let mut file = BufWriter::new(std::fs::File::create(path)?);
        for verdict in &verdicts {
            writeln!(file, "{}", serde_json::to_string(verdict)?)?;
        }
        file.flush()?;
    }
    Ok(())
}

fn parse_auth(value: &str) -> Result<AssumedAuth, Box<dyn Error>> {
    match value {
        "pass" => Ok(AssumedAuth::Pass),
        "none" => Ok(AssumedAuth::None),
        "fail" => Ok(AssumedAuth::Fail),
        _ => Err("--auth takes pass, none, or fail".into()),
    }
}

fn summarize(label: SampleLabel, verdicts: &[SampleVerdict]) {
    let of_label: Vec<_> = verdicts.iter().filter(|v| v.label == label).collect();
    if of_label.is_empty() {
        return;
    }
    let share = |count: usize| {
        format!(
            "{count} ({:.2}%)",
            count as f64 * 100.0 / of_label.len() as f64
        )
    };
    println!(
        "{label:?}: {} messages, {} with a warning, {} in the spam group, {} with either",
        of_label.len(),
        share(of_label.iter().filter(|v| v.warned()).count()),
        share(of_label.iter().filter(|v| v.flagged).count()),
        share(of_label.iter().filter(|v| v.warned() || v.flagged).count()),
    );
    let mut codes = BTreeMap::new();
    for verdict in of_label.iter().filter(|v| v.warned() || v.flagged) {
        for code in verdict.codes() {
            *codes.entry(code).or_insert(0usize) += 1;
        }
    }
    let mut codes: Vec<_> = codes.into_iter().collect();
    codes.sort_by_key(|&(_, count)| std::cmp::Reverse(count));
    for (code, count) in codes {
        println!("  {:<28} {}", format!("{code:?}"), share(count));
    }
}

fn compare(old: &[SampleVerdict], new: &[SampleVerdict]) {
    let changed = changes(old, new);
    let mut kinds: BTreeMap<_, Vec<_>> = BTreeMap::new();
    let mut same_outcome = 0;
    for (before, after) in &changed {
        if before.outcome() == after.outcome() {
            same_outcome += 1;
        } else {
            kinds
                .entry((after.label, before.outcome(), after.outcome()))
                .or_default()
                .push((before, after));
        }
    }
    println!(
        "compared with the baseline: {} changed, {same_outcome} of them only in score or reasons",
        changed.len()
    );
    for ((label, before, after), messages) in kinds {
        println!("  {label:?} {before:?} -> {after:?}: {}", messages.len());
        for (before, after) in messages.iter().take(EXAMPLES) {
            println!(
                "    {} {:?} -> {:?}",
                after.file,
                before.codes(),
                after.codes()
            );
        }
    }
}

fn summarize_quantiles(
    label: SampleLabel,
    diag: &[(SampleLabel, bool, bool, bool, usize, f32, f32)],
) {
    let rows: Vec<_> = diag.iter().filter(|d| d.0 == label).collect();
    if rows.is_empty() {
        return;
    }
    let mut gs: Vec<f32> = rows.iter().map(|d| d.5).collect();
    let mut bs: Vec<f32> = rows.iter().map(|d| d.6).collect();
    gs.sort_by(|a, b| a.total_cmp(b));
    bs.sort_by(|a, b| a.total_cmp(b));
    let pct = |v: &[f32], p: f64| v[((v.len() - 1) as f64 * p).round() as usize];
    println!(
        "  [quantiles] general p50={:.2} p90={:.2} p99={:.2} p99.8={:.2} | bulk p50={:.2} p90={:.2} p99={:.2} p99.8={:.2}",
        pct(&gs, 0.50),
        pct(&gs, 0.90),
        pct(&gs, 0.99),
        pct(&gs, 0.998),
        pct(&bs, 0.50),
        pct(&bs, 0.90),
        pct(&bs, 0.99),
        pct(&bs, 0.998),
    );
    if label == SampleLabel::Spam {
        let misses: Vec<_> = rows.iter().filter(|d| !d.1).collect();
        let m_prot = misses.iter().filter(|d| d.2).count();
        let m_short = misses.iter().filter(|d| !d.2 && d.4 < 16).count();
        let m_bulk_gate = misses
            .iter()
            .filter(|d| !d.2 && d.3 && d.5 >= 7.6 && d.6 < 9.4)
            .count();
        let m_near = misses
            .iter()
            .filter(|d| !d.2 && !d.3 && d.5 >= 4.5 && d.5 < 7.6)
            .count();
        let m_bulk_near = misses
            .iter()
            .filter(|d| !d.2 && d.3 && (d.5 >= 4.5 || d.6 >= 4.5) && !(d.5 >= 7.6 && d.6 < 9.4))
            .count();
        let m_low = misses
            .iter()
            .filter(|d| !d.2 && d.5 < 4.5 && (!d.3 || d.6 < 4.5))
            .count();
        println!(
            "  [spam misses={}] prot={m_prot}, short(<16u)={m_short}, bulk_head_blocked(g>=7.6,b<9.4)={m_bulk_gate}, nonbulk_near(4.5..7.6)={m_near}, bulk_near(4.5..9.4)={m_bulk_near}, low(<4.5)={m_low}",
            misses.len()
        );
    } else if label == SampleLabel::Ham {
        let unprot_nonbulk: Vec<_> = rows.iter().filter(|d| !d.2 && !d.3).collect();
        let unprot_bulk: Vec<_> = rows.iter().filter(|d| !d.2 && d.3).collect();
        let prot_rows: Vec<_> = rows.iter().filter(|d| d.2).collect();
        for (tag, sub) in [
            ("unprot_nonbulk", &unprot_nonbulk),
            ("unprot_bulk", &unprot_bulk),
            ("protected", &prot_rows),
        ] {
            if sub.is_empty() {
                continue;
            }
            let mut sg: Vec<f32> = sub.iter().map(|d| d.5).collect();
            let mut sb: Vec<f32> = sub.iter().map(|d| d.6).collect();
            let mut smin: Vec<f32> = sub.iter().map(|d| d.5.min(d.6)).collect();
            sg.sort_by(|a, b| a.total_cmp(b));
            sb.sort_by(|a, b| a.total_cmp(b));
            smin.sort_by(|a, b| a.total_cmp(b));
            println!(
                "  [ham {tag} n={}] g_p99={:.2} g_max={:.2} | b_p99={:.2} b_max={:.2} | min(g,b)_p99.5={:.2} min_max={:.2}",
                sub.len(),
                pct(&sg, 0.99),
                sg[sg.len() - 1],
                pct(&sb, 0.99),
                sb[sb.len() - 1],
                pct(&smin, 0.995),
                smin[smin.len() - 1],
            );
        }
    }
}
