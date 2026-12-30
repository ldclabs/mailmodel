//! Command-line tool for scoring messages, running benchmarks, and training `mailmodel` weights.

mod eval;
mod train;
mod train_category;
mod train_common;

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
        "eval-category" => train_category::run_eval_category(rest),
        "train" => train::run_train(rest),
        "train-category" => train_category::run_train_category(rest),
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
        other => Err(format!(
            "unknown subcommand `{other}` (expected score, eval, eval-category, train, or train-category)"
        )
        .into()),
    }
}

fn print_usage() {
    println!(
        "\
mailmodel {} (engine_rev {})

USAGE:
  mailmodel score <file.eml> [--auth none|pass|fail] [--authserv <name>...] [--sent <path>...] [--trust <addr|domain>...]
  mailmodel eval  [--ham <path>...] [--spam <path>...] [--phish <path>...] [--sent <path>...] [--auth pass|none|fail] [--out <verdicts.jsonl>] [--baseline <old.jsonl>] [--quantiles]
  mailmodel eval-category [--primary <path>...] [--purchases <path>...] [--social <path>...] [--updates <path>...] [--forums <path>...] [--promotions <path>...] [--sent <path>...] [--takeout-mbox <path>] [--auth pass|none|fail]
  mailmodel train --ham <path>... --spam <path>... [--weight <f32>] [--ignore <w1,w2>] [--out crates/mailmodel/src/spam_words.bin]
  mailmodel train-category [--primary <path>...] [--purchases <path>...] [--social <path>...] [--updates <path>...] [--forums <path>...] [--promotions <path>...] [--auto-split-ham <path>...] --out crates/mailmodel/src/category_words.bin",
        env!("CARGO_PKG_VERSION"),
        mail_model::ENGINE_REV
    );
}
