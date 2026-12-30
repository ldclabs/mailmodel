//! Command-line tool for scoring messages, running benchmarks, and training `mailmodel` weights.

mod eval;
mod train;

use std::error::Error;

fn main() {
    if let Err(err) = run() {
        eprintln!("error: {err}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some((cmd, rest)) = args.split_first() else {
        print_usage();
        return Ok(());
    };
    match cmd.as_str() {
        "score" => eval::run_score(rest),
        "eval" => eval::run_eval(rest),
        "train" => train::run_train(rest),
        "-h" | "--help" | "help" => {
            print_usage();
            Ok(())
        }
        "-V" | "--version" | "version" => {
            println!(
                "mailmodel {} (engine_rev {})",
                env!("CARGO_PKG_VERSION"),
                mail_model::ENGINE_REV
            );
            Ok(())
        }
        other => {
            Err(format!("unknown subcommand `{other}` (expected score, eval, or train)").into())
        }
    }
}

fn print_usage() {
    println!(
        "\
mailmodel {} (engine_rev {})

USAGE:
  mailmodel score <file.eml> [--auth none|pass|fail] [--sent <path>...] [--trust <addr|domain>...]
  mailmodel eval  [--ham <path>...] [--spam <path>...] [--phish <path>...] [--sent <path>...] [--auth pass|none|fail] [--out <verdicts.jsonl>] [--baseline <old.jsonl>]
  mailmodel train --ham <path>... --spam <path>... [--weight <f32>] [--ignore <w1,w2>] [--out crates/mailmodel/src/spam_words.bin]",
        env!("CARGO_PKG_VERSION"),
        mail_model::ENGINE_REV
    );
}
