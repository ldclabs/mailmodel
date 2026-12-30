//! Conformance tests against the 76 `.eml` benchmark fixtures in `tests/fixtures/`
//! and high-level `sdk` / `eml` API checks.

#![cfg(feature = "eml")]

use mail_model::{
    AssumedAuth, GuardReasonCode, MessageInput, RiskLevel, SampleLabel, SampleVerdict,
    TrustContext, changes, each_message, extract_transport_auth, score, score_eml_with_context,
};
use std::path::Path;

#[test]
fn fixtures_keep_their_exact_verdicts() {
    let folder = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures");
    if !folder.exists() {
        return;
    }
    let mut trust = TrustContext::new();
    each_message(&folder.join("sent"), &mut |_, raw| {
        trust.add_sent_eml(raw);
    })
    .unwrap();

    let mut verdicts = Vec::new();
    for (label, name) in [
        (SampleLabel::Ham, "ham"),
        (SampleLabel::Spam, "spam"),
        (SampleLabel::Phish, "phish"),
    ] {
        each_message(&folder.join(name), &mut |file, raw| {
            let v = score_eml_with_context(raw, AssumedAuth::Pass, &trust, None, None);
            verdicts.push(SampleVerdict::new(file.to_owned(), label, v));
        })
        .unwrap();
    }

    let false_alarms: Vec<_> = verdicts
        .iter()
        .filter(|v| v.label == SampleLabel::Ham && (v.warned() || v.flagged))
        .collect();
    assert!(false_alarms.is_empty(), "{false_alarms:#?}");

    let kept: Vec<SampleVerdict> = std::fs::read_to_string(folder.join("verdicts.jsonl"))
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    let changed = changes(&kept, &verdicts);
    assert!(changed.is_empty(), "{changed:#?}");
    assert_eq!(verdicts.len(), 76);
}

#[test]
fn sdk_score_is_secure_by_default_and_ignores_freemail_domain_trust() {
    // Unverified `From: security@github.com` must NOT receive built-in brand trust when
    // `sender_verified` is omitted (`None`), defeating forged-header bypasses.
    let forged = MessageInput {
        from: "GitHub <noreply@github.com>".into(),
        subject: "Urgent: reset your password".into(),
        html: Some(r#"<a href="http://198.51.100.7/login">https://github.com/login</a>"#.into()),
        // Even if the caller mistakenly adds `gmail.com` to `trusted_senders`, domain-wide trust
        // on freemail domains is ignored automatically.
        trusted_senders: vec!["gmail.com".into()],
        ..MessageInput::default()
    };
    let verdict = score(&forged);
    assert_eq!(verdict.phishing.level, RiskLevel::High);
    assert!(
        verdict
            .phishing
            .reasons
            .iter()
            .any(|r| r.code == GuardReasonCode::LinkIpAddress)
    );

    // Verified `From: noreply@github.com` on a clean password reset notice stays clean.
    let genuine = MessageInput {
        from: "GitHub <noreply@github.com>".into(),
        subject: "Reset your GitHub password".into(),
        html: Some(r#"<a href="https://github.com/password_reset/abc">Reset password</a>"#.into()),
        sender_verified: Some(true),
        ..MessageInput::default()
    };
    let v_ok = score(&genuine);
    assert_eq!(v_ok.phishing.level, RiskLevel::None);
    assert!(!v_ok.spam.flagged);
}

#[test]
fn authentication_results_parser_handles_comments_quotes_and_split_milters() {
    let read = |headers: &str| {
        extract_transport_auth(
            format!("{headers}\r\n\r\n").as_bytes(),
            "news@c.example",
            AssumedAuth::Pass,
        )
    };
    assert_eq!(read("Subject: a").author_pass, Some(true));
    let forged = read(
        "Authentication-Results: mx.a.example;\r\n\tdmarc=fail (p=NONE)\r\nAuthentication-Results: b; dmarc=pass",
    );
    assert_eq!(
        (forged.dmarc_pass, forged.author_pass),
        (Some(false), Some(false))
    );

    let opendkim = read(
        "Authentication-Results: mx.a.example; dkim=pass (2048-bit key; unprotected) header.d=c.example; dmarc=none",
    );
    assert_eq!(opendkim.author_pass, Some(true));

    let split_milters = read(
        "Authentication-Results: mx.a.example; dmarc=none (p=none)\r\nAuthentication-Results: mx.a.example; dkim=pass header.d=c.example",
    );
    assert_eq!(split_milters.author_pass, Some(true));

    let quoted_reason = read(
        "Authentication-Results: mx.a.example; dkim=fail reason=\"bad; dkim=pass header.d=c.example\" header.d=other.example; dmarc=none",
    );
    assert_eq!(quoted_reason.author_pass, Some(false));
}
