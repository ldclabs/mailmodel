//! Benchmark evaluator and single-message inspector for `mailmodel`.

use mail_model::policy::{WordingEvidence, wording_evidence};
use mail_model::{
    AssumedAuth, SampleLabel, SampleVerdict, TrustContext, changes, each_message,
    score_eml_with_context,
};
use std::collections::{BTreeMap, BTreeSet};
use std::error::Error;
use std::io::{BufWriter, Write};
use std::path::PathBuf;
use std::time::{Duration, Instant};

const EXAMPLES: usize = 10;

pub fn run_score(args: &[String]) -> Result<(), Box<dyn Error>> {
    let mut eml_path: Option<PathBuf> = None;
    let mut sent: Vec<PathBuf> = Vec::new();
    let mut trusted: Vec<String> = Vec::new();
    let mut servers: Vec<String> = Vec::new();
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
            "--authserv" => {
                let val = iter.next().ok_or("--authserv needs a server name")?;
                servers.push(val.clone());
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
    let path = eml_path.ok_or("usage: mailmodel score <file.eml> [--auth none|pass|fail] [--authserv <name>] [--sent <path>] [--trust <addr|domain>]")?;
    let mut trust = TrustContext::new();
    for t in &trusted {
        trust.add_trusted_sender(t);
    }
    for server in &servers {
        trust.add_trusted_authserv_id(server);
    }
    for s in &sent {
        each_message(s, &mut |_, raw| trust.add_sent_eml(raw))?;
    }
    let raw = std::fs::read(&path)?;
    let verdict = score_eml_with_context(&raw, auth, &trust, None, None);
    println!("{}", serde_json::to_string_pretty(&verdict)?);
    Ok(())
}

struct Diagnostic {
    label: SampleLabel,
    caught: bool,
    protected: bool,
    words: usize,
    evidence: WordingEvidence,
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
    let mut totals = BTreeMap::<SampleLabel, Totals>::new();
    let retain = out.is_some() || baseline.is_some();
    let mut diag = Vec::new();
    let mut times = Vec::new();
    for (label, path) in &samples {
        each_message(path, &mut |file, raw| {
            let started = Instant::now();
            let verdict = if quantiles {
                let mut row = Diagnostic {
                    label: *label,
                    caught: false,
                    protected: false,
                    words: 0,
                    evidence: Default::default(),
                };
                let v = mail_model::eml::with_scoring_message(raw, auth, &trust, |gm| {
                    mail_model::policy::evaluate_observing(gm, &trust, None, None, |ext| {
                        row.words = mail_model::prior::unigram_slot_count(&ext.text.word_slots);
                        row.evidence = wording_evidence(gm, ext);
                    })
                });
                row.caught = v.has_phishing_warning() || v.spam.flagged;
                row.protected = v.spam.protected_known_or_transactional;
                diag.push(row);
                v
            } else {
                score_eml_with_context(raw, auth, &trust, None, None)
            };
            times.push(started.elapsed());
            let summary = SampleVerdict::new(
                if retain {
                    file.to_owned()
                } else {
                    String::new()
                },
                *label,
                verdict,
            );
            totals.entry(*label).or_default().update(&summary);
            if retain {
                verdicts.push(summary);
            }
        })?;
    }

    for label in [SampleLabel::Ham, SampleLabel::Spam, SampleLabel::Phish] {
        if let Some(total) = totals.get(&label) {
            total.print(label);
        }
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

#[derive(Default)]
struct Totals {
    n: usize,
    warned: usize,
    folded: usize,
    either: usize,
    codes: BTreeMap<mail_model::GuardReasonCode, usize>,
}

impl Totals {
    fn update(&mut self, v: &SampleVerdict) {
        self.n += 1;
        self.warned += usize::from(v.warned());
        self.folded += usize::from(v.flagged);
        if v.warned() || v.flagged {
            self.either += 1;
            for reason in &v.reasons {
                *self.codes.entry(reason.code).or_default() += 1;
            }
        }
    }
    fn print(&self, label: SampleLabel) {
        let share = |n: usize| format!("{n} ({:.2}%)", n as f64 * 100.0 / self.n as f64);
        println!(
            "{label:?}: {} messages, {} with a warning, {} in the spam group, {} with either",
            self.n,
            share(self.warned),
            share(self.folded),
            share(self.either)
        );
        let mut codes: Vec<_> = self.codes.iter().map(|(&k, &v)| (k, v)).collect();
        codes.sort_by_key(|&(_, count)| std::cmp::Reverse(count));
        for (code, count) in codes {
            println!("  {:<28} {}", format!("{code:?}"), share(count));
        }
    }
}

fn compare(old: &[SampleVerdict], new: &[SampleVerdict]) {
    fn keys(v: &SampleVerdict) -> (SampleLabel, &str) {
        (v.label, &v.file)
    }
    let previous: BTreeSet<_> = old.iter().map(keys).collect();
    let current: BTreeSet<_> = new.iter().map(keys).collect();
    let added = current.difference(&previous).count();
    let removed = previous.difference(&current).count();
    println!(
        "sample membership: {added} added, {removed} removed, {} duplicate keys",
        old.len() - previous.len() + new.len() - current.len()
    );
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

fn summarize_quantiles(label: SampleLabel, diag: &[Diagnostic]) {
    let rows: Vec<_> = diag.iter().filter(|d| d.label == label).collect();
    if rows.is_empty() {
        return;
    }
    let mut gs: Vec<f32> = rows.iter().map(|d| d.evidence.general).collect();
    let mut bs: Vec<f32> = rows.iter().map(|d| d.evidence.bulk).collect();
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
        let misses: Vec<_> = rows.iter().filter(|d| !d.caught).collect();
        let m_prot = misses.iter().filter(|d| d.protected).count();
        let m_short = misses
            .iter()
            .filter(|d| !d.protected && d.words < 16)
            .count();
        let near = misses
            .iter()
            .filter(|d| !d.protected && (-1.0..0.0).contains(&d.evidence.margin))
            .count();
        let bulk = misses
            .iter()
            .filter(|d| !d.protected && d.evidence.bulk_mail)
            .count();
        println!(
            "  [spam misses={}] protected={m_prot}, short(<16u)={m_short}, bulk={bulk}, within_one_logit={near}",
            misses.len()
        );
    } else if label == SampleLabel::Ham {
        let unprot_nonbulk: Vec<_> = rows
            .iter()
            .filter(|d| !d.protected && !d.evidence.bulk_mail)
            .collect();
        let unprot_bulk: Vec<_> = rows
            .iter()
            .filter(|d| !d.protected && d.evidence.bulk_mail)
            .collect();
        let prot_rows: Vec<_> = rows.iter().filter(|d| d.protected).collect();
        for (tag, sub) in [
            ("unprot_nonbulk", &unprot_nonbulk),
            ("unprot_bulk", &unprot_bulk),
            ("protected", &prot_rows),
        ] {
            if sub.is_empty() {
                continue;
            }
            let mut sg: Vec<f32> = sub.iter().map(|d| d.evidence.general).collect();
            let mut sb: Vec<f32> = sub.iter().map(|d| d.evidence.bulk).collect();
            let mut smin: Vec<f32> = sub
                .iter()
                .map(|d| d.evidence.general.min(d.evidence.bulk))
                .collect();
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
