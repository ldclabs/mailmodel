use std::path::Path;
use std::process::Command;

fn cli() -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_mailmodel"));
    cmd.current_dir(Path::new(env!("CARGO_MANIFEST_DIR")).join("../.."));
    cmd
}

#[test]
fn invalid_training_cannot_replace_an_existing_table() {
    let dst = std::env::temp_dir().join(format!("mailmodel-train-test-{}", std::process::id()));
    let file = std::fs::File::create_new(&dst).unwrap();
    drop(file);
    std::fs::write(&dst, b"previous").unwrap();
    for args in [
        &["train"][..],
        &["train", "--ham", "tests/fixtures/ham"],
        &["train-category", "--primary", "tests/fixtures/ham"],
        &["train", "--ham", "tests/fixtures/ham", "--weight", "NaN"],
    ] {
        let result = cli().args(args).arg("--out").arg(&dst).output().unwrap();
        assert!(!result.status.success());
        assert_eq!(std::fs::read(&dst).unwrap(), b"previous");
    }
    std::fs::remove_file(dst).unwrap();
}

#[test]
fn evaluation_reports_missing_samples_and_distributions() {
    let run = cli()
        .args([
            "eval",
            "--ham",
            "tests/fixtures/ham",
            "--quantiles",
            "--baseline",
            "tests/fixtures/verdicts.jsonl",
        ])
        .output()
        .unwrap();
    assert!(run.status.success());
    let out = String::from_utf8(run.stdout).unwrap();
    assert!(out.contains("0 added, 35 removed, 0 duplicate keys"));
    assert!(out.contains("[quantiles]"));
}
