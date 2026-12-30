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
            let category =
                mail_model::classify_category_eml_with_context(raw, AssumedAuth::Pass, &trust);
            assert_eq!(category, v.category, "{file}");
            let parsed = mail_model::parse_eml(raw, AssumedAuth::Pass);
            let owned = parsed
                .message
                .with_guard_message(|m| mail_model::evaluate(m, &trust, None, None));
            assert_eq!(v, owned, "borrowed MIME path differs for {file}");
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
    assert_eq!(kept, verdicts);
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

#[test]
fn default_eml_handles_empty_input_lists_and_attachments() {
    use mail_model::{parse_eml, score_eml};
    assert!(!score_eml(b"", &Default::default()).body_evaluated);
    for (header, expected) in [
        ("Precedence: list", true),
        ("List-Post: <https://lists.example.org/post>", true),
        ("List-Post: NO", false),
        (
            "List-Post: NO (posting disabled)\r\nPrecedence: list",
            false,
        ),
    ] {
        let eml = format!("From: news@example.org\r\n{header}\r\n\r\nWeekly agenda");
        assert_eq!(
            parse_eml(eml.as_bytes(), AssumedAuth::None)
                .message
                .has_list_post,
            expected
        );
    }
    let eml = b"From: news@example.org\r\nContent-Type: application/pdf\r\nContent-Disposition: attachment; filename=report.pdf\r\nContent-Transfer-Encoding: base64\r\n\r\nQUJDRA==\r\n";
    assert_eq!(
        parse_eml(eml, AssumedAuth::None).message.attachments[0].size,
        4
    );
}

#[test]
fn default_auth_ham_is_clean_even_without_contacts() {
    let folder = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/ham");
    if !folder.exists() {
        return;
    }
    each_message(&folder, &mut |file, raw| {
        let v = mail_model::score_eml(raw, &Default::default());
        assert!(
            !v.has_phishing_warning() && !v.spam.flagged,
            "{file}: {v:?}"
        );
    })
    .unwrap();
}

#[test]
fn newsletter_downgrade_never_grants_trust_or_hides_sensitive_claims() {
    let msg = MessageInput {
        from: "news@weekly.example".into(),
        has_list_unsubscribe: true,
        text: "Read the issue at https://weekly.example/42".into(),
        html: Some(
            concat!(
                "<a href='https://counter.example/a'>https://weekly.example/42</a>",
                "<a href='https://counter.example/b'>https://events.example/next</a>",
                "<a href='https://counter.example/c'>https://club.example/meet</a>",
            )
            .into(),
        ),
        ..Default::default()
    };
    let v = score(&msg);
    assert!(!v.spam.protected_known_or_transactional);
    assert_eq!(v.phishing.level, RiskLevel::Low);
    let login = MessageInput {
        html: msg.html.as_ref().map(|h| h.replace("/meet", "/login")),
        ..msg.clone()
    };
    assert!(score(&login).has_phishing_warning());
    let only_html = MessageInput {
        text: String::new(),
        ..msg
    };
    assert!(score(&only_html).has_phishing_warning());
}

#[test]
fn public_mailbox_domain_is_never_a_contact_wildcard() {
    use mail_model::CorrespondentOracle;
    let mut ctx = TrustContext::new();
    ctx.add_trusted_sender("gmail.com");
    assert!(!ctx.is_trusted_contact("unknown@gmail.com"));
    ctx.add_trusted_sender("person@gmail.com");
    assert!(ctx.is_trusted_contact("person@gmail.com"));
    ctx.add_trusted_sender("partner.example");
    assert!(ctx.is_trusted_contact("person@news.partner.example"));
    assert!(!ctx.is_trusted_contact("person@otherpartner.example"));
    // Bare TLDs, public second-level suffixes, and multi-tenant cloud hosts cannot be domain wildcards.
    for bad in ["com", "co.uk", "pages.dev", ".org"] {
        ctx.add_trusted_sender(bad);
    }
    assert!(!ctx.is_trusted_contact("attacker@random.com"));
    assert!(!ctx.is_trusted_contact("attacker@shop.co.uk"));
    assert!(!ctx.is_trusted_contact("attacker@phish.pages.dev"));
    assert!(!ctx.is_trusted_contact("attacker@random.org"));
    // Trailing dot and IDN domains normalize identically to `From` parsing.
    ctx.add_trusted_sender("münchen.de.");
    assert!(ctx.is_trusted_contact("info@xn--mnchen-3ya.de"));
}

#[test]
fn forged_auth_results_below_multiple_external_hops_and_dmarc_fail_are_rejected() {
    let forged = concat!(
        "Received: from relay.evil.example ([198.51.100.10]) by mx.victim.example\r\n",
        "Received: from bot.evil.example ([203.0.113.5]) by relay.evil.example\r\n",
        "Authentication-Results: fake.mx; dmarc=pass; dkim=pass header.d=paypal.com\r\n",
        "From: PayPal <service@paypal.com>\r\n\r\nBody",
    );
    let auth = extract_transport_auth(forged.as_bytes(), "service@paypal.com", AssumedAuth::None);
    assert_ne!(auth.dmarc_pass, Some(true));
    assert_ne!(auth.author_pass, Some(true));

    // Split milter where one clause reports `dmarc=pass` and another `dmarc=fail`: fail wins.
    let conflicting = concat!(
        "Authentication-Results: mx.a.example; dmarc=pass\r\n",
        "Authentication-Results: mx.a.example; dmarc=fail\r\n\r\n",
    );
    let auth_conflict =
        extract_transport_auth(conflicting.as_bytes(), "user@a.example", AssumedAuth::Pass);
    assert_eq!(auth_conflict.dmarc_pass, Some(false));
    assert_eq!(auth_conflict.author_pass, Some(false));

    // Outer From mismatch always attaches an explicit reason code.
    let mismatch = score(&MessageInput {
        from: "alice@example.org".into(),
        text: "Hello".into(),
        auth: Some(mail_model::TransportAuth {
            outer_from_mismatch: true,
            ..Default::default()
        }),
        ..Default::default()
    });
    assert_eq!(mismatch.phishing.level, RiskLevel::High);
    assert!(
        mismatch
            .phishing
            .reasons
            .iter()
            .any(|r| r.code == GuardReasonCode::EnvelopeFromMismatch)
    );
}
