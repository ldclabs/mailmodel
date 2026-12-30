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
    let mut iter = args.iter();
    while let Some(option) = iter.next() {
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
    let mut times = Vec::new();
    for (label, path) in &samples {
        each_message(path, &mut |file, raw| {
            let started = Instant::now();
            let verdict = score_eml_with_context(raw, auth, &trust, None, None);
            times.push(started.elapsed());
            verdicts.push(SampleVerdict::new(file.to_owned(), *label, verdict));
        })?;
    }

    for label in [SampleLabel::Ham, SampleLabel::Spam, SampleLabel::Phish] {
        summarize(label, &verdicts);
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
