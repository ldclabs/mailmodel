//! One test for each defect found in the review of engine revision 7.

use mail_model::{
    AssumedAuth, AttachmentMeta, CorrespondentOracle, EmlOptions, EmptyOracle, FeedbackLabel,
    GuardMessage, GuardReasonCode, GuardVerdict, MailGuardStateV1, MessageInput, RiskLevel,
    TransportAuth, TrustContext, evaluate, extract_message, extract_online_sketch,
    links::{is_freemail_domain, parse_sender},
    parse_eml, parse_eml_with_context, sanitize_html, score, score_eml,
    text::analyze_text,
};
use std::time::Instant;

fn proven() -> TransportAuth {
    TransportAuth {
        dmarc_pass: Some(true),
        author_pass: Some(true),
        ..TransportAuth::default()
    }
}

fn verified(from: &str) -> GuardVerdict {
    judge(&GuardMessage {
        from,
        auth: proven(),
        ..GuardMessage::default()
    })
}

fn judge(msg: &GuardMessage<'_>) -> GuardVerdict {
    evaluate(msg, &EmptyOracle, None, None)
}

fn has(verdict: &GuardVerdict, code: GuardReasonCode) -> bool {
    verdict.phishing.reasons.iter().any(|r| r.code == code)
}

#[test]
fn authentication_results_of_other_servers_are_ignored_once_ours_is_named() {
    let options = |ids: &[&str]| EmlOptions {
        trusted_authserv_ids: ids.iter().map(|id| (*id).to_owned()).collect(),
        ..EmlOptions::default()
    };
    let auth = |headers: &str, ids: &[&str]| {
        let raw = format!("{headers}From: Bob <bob@partner.example>\r\n\r\nHello");
        parse_eml_with_context(
            raw.as_bytes(),
            AssumedAuth::None,
            &options(ids).trust_context(),
        )
        .message
        .auth
        .unwrap()
    };
    let forged = concat!(
        "Received: from bot.example ([198.51.100.10]) by mx.victim.example\r\n",
        "Authentication-Results: mx.attacker.example; dmarc=pass header.from=partner.example\r\n",
    );
    assert!(!auth(forged, &["mx.victim.example"]).proves_author());

    // The own header counts wherever the forged one stands, in any case and with a version number.
    let own = "Authentication-Results: MX.victim.example 1; dmarc=pass\r\n";
    for headers in [format!("{own}{forged}"), format!("{forged}{own}")] {
        let ids = ["other.example", " mx.Victim.example "];
        assert!(auth(&headers, &ids).proves_author(), "{headers}");
    }
    let failed = "Authentication-Results: mx.victim.example; dmarc=fail\r\n";
    let result = auth(&format!("{failed}{forged}"), &["mx.victim.example"]);
    assert_eq!(result.dmarc_pass, Some(false));

    // The options reach the verdict.
    let raw = format!("{forged}From: Bob <bob@partner.example>\r\n\r\nYour receipt");
    let verdict = |ids: &[&str]| {
        let opts = EmlOptions {
            trusted_senders: vec!["bob@partner.example".into()],
            ..options(ids)
        };
        score_eml(raw.as_bytes(), &opts)
    };
    assert!(verdict(&[]).spam.protected_known_or_transactional);
    assert!(
        !verdict(&["mx.victim.example"])
            .spam
            .protected_known_or_transactional
    );
}

#[test]
fn padding_a_display_name_does_not_hide_the_sender() {
    for padding in [" ".repeat(600), "\u{200b}".repeat(600), "x".repeat(6_000)] {
        for name in [
            format!("PayPal Support {padding}"),
            format!("PayPal {padding} Support"),
        ] {
            let sender = parse_sender(&format!("\"{name}\" <help@quick-panel.top>"));
            assert_eq!(sender.address, "help@quick-panel.top");
            assert_eq!(sender.registrable, "quick-panel.top");
            assert!(sender.display_name.chars().count() <= 500);
            let verdict = verified(&format!("\"{name}\" <help@quick-panel.top>"));
            assert!(has(&verdict, GuardReasonCode::BrandImpersonation));
        }
    }
    let sender = parse_sender(&format!(
        "\"{}PayPal\" <help@quick-panel.top>",
        "\u{200b}".repeat(600)
    ));
    assert_eq!(sender.display_name, "PayPal");
}

#[test]
fn many_inline_images_are_matched_in_one_pass() {
    let message = |images: usize| {
        let mut raw = String::from(concat!(
            "From: a@example.org\r\nMIME-Version: 1.0\r\n",
            "Content-Type: multipart/related; boundary=b\r\n\r\n",
            "--b\r\nContent-Type: text/html; charset=utf-8\r\n\r\n",
        ));
        for n in 0..images {
            raw.push_str(&format!("<p>picture {n}</p><img src=\"CID:Img{n}@x\">"));
        }
        raw.push_str("<div style=\"background:url(cid:css@x)\"></div><img src='cid:a%2Bb@x'>\r\n");
        let ids = (0..images).map(|n| format!("img{n}@X"));
        for id in ids.chain(["css@x", "a+b@x", "unused@x"].map(str::to_owned)) {
            raw.push_str(&format!(
                "--b\r\nContent-Type: image/png\r\nContent-ID: <{id}>\r\n\r\nx\r\n"
            ));
        }
        raw.push_str("--b--\r\n");
        raw
    };
    let parsed = parse_eml(message(3).as_bytes(), AssumedAuth::None).message;
    let inline: Vec<bool> = parsed.attachments.iter().map(|a| a.is_inline_cid).collect();
    assert_eq!(inline, [true, true, true, true, true, false]);

    // Each image once searched the whole page. The bound is loose for slow machines.
    let raw = message(9_000);
    let started = Instant::now();
    let parsed = parse_eml(raw.as_bytes(), AssumedAuth::None).message;
    assert_eq!(parsed.attachments.len(), 9_003);
    assert!(started.elapsed().as_secs() < 10, "{:?}", started.elapsed());
}

#[test]
fn a_reused_context_finds_the_same_lookalikes_as_a_fresh_one() {
    let mut contacts: Vec<String> = (0..20).map(|n| format!("bob@company{n}x.org")).collect();
    contacts.push("bob@acme.com".into());
    let reused = TrustContext::from_lists(&[], &contacts);
    assert!(
        reused
            .find_lookalike_correspondent_domain("unrelated.net")
            .is_none()
    );
    for affix in [
        "account", "accounts", "alert", "alerts", "help", "helpdesk", "invoice", "invoices", "pay",
        "payment", "payments", "recover", "recovery", "billing",
    ] {
        for domain in [
            format!("{affix}-acme.com"),
            format!("{affix}acme.com"),
            format!("acme-{affix}.com"),
            format!("acme{affix}.com"),
        ] {
            let fresh = TrustContext::from_lists(&[], &contacts);
            for ctx in [&fresh, &reused, &reused] {
                assert_eq!(
                    ctx.find_lookalike_correspondent_domain(&domain).as_deref(),
                    Some("acme.com"),
                    "{domain}"
                );
            }
        }
    }
}

#[test]
fn a_page_without_the_end_of_its_head_is_still_read() {
    for html in [
        "<html><head><style>x{}</style><div>Verify your password</div></html>",
        "<head><title>t</title><p>Verify your password</p>",
        "<html><head><meta charset=utf-8>Verify your password</html>",
        "<html><head><title>t</title></head><body>Verify your password</body></html>",
    ] {
        let page = sanitize_html(html, false);
        assert_eq!(
            page.facts.visible_text.trim(),
            "Verify your password",
            "{html}"
        );
        assert!(page.html.contains("Verify your password"), "{html}");
        assert!(!page.html.contains("x{}") && !page.html.contains(">t<"));
    }
}

#[test]
fn users_of_one_public_mail_service_do_not_pose_as_it() {
    let poses = |from: &str, own: &str| {
        let verdict = judge(&GuardMessage {
            from,
            rcpt_to: Some(own),
            text: "Please reply as soon as possible.",
            auth: proven(),
            ..GuardMessage::default()
        });
        has(&verdict, GuardReasonCode::PosesAsMailProvider)
    };
    for from in [
        "\"bob@gmail.com\" <bob@gmail.com>",
        "Bob (Bob@Gmail.com) <bob@gmail.com>",
    ] {
        assert!(!poses(from, "alice@gmail.com"), "{from}");
    }
    assert!(!poses("\"10001@qq.com\" <10001@qq.com>", "10002@qq.com"));

    // The service's bare name, and the domain of a company, still say who runs the mailbox.
    assert!(poses(
        "Gmail.com Support <bob@gmail.com>",
        "alice@gmail.com"
    ));
    assert!(poses(
        "\"alice@gmail.com\" <it@quick-panel.net>",
        "alice@gmail.com"
    ));
    assert!(poses("bob@corp.org <it@quick-panel.net>", "alice@corp.org"));
}

fn mail<'a>(from: &'a str, text: &'a str) -> GuardMessage<'a> {
    GuardMessage {
        from,
        text,
        ..GuardMessage::default()
    }
}

#[test]
fn votes_on_an_address_outrank_votes_on_its_domain() {
    let salt = [3; 16];
    let mut state = MailGuardStateV1::default();
    let mut vote = |id: String, label, msg: &GuardMessage<'_>| {
        let sketch = extract_online_sketch(&salt, &extract_message(msg));
        assert!(state.apply_feedback(&salt, &id, 1, Some(label), &sketch));
    };
    let offer = mail("marketing@shop.example", "Weekend deals on garden chairs");
    let receipt = mail("receipts@shop.example", "Order 1182 has been packed");
    for n in 0..3 {
        vote(format!("offer{n}"), FeedbackLabel::Spam, &offer);
    }
    for n in 0..4 {
        vote(format!("receipt{n}"), FeedbackLabel::Allowed, &receipt);
    }
    let flagged = |msg: &GuardMessage<'_>| {
        evaluate(msg, &EmptyOracle, Some((&state, &salt)), None)
            .spam
            .flagged
    };
    assert!(flagged(&mail("marketing@shop.example", "New lamps are in")));
    assert!(!flagged(&receipt));
    assert!(!flagged(&mail(
        "service@shop.example",
        "Your question about chairs"
    )));
}

#[test]
fn a_brand_name_on_a_throwaway_domain_is_an_imitation() {
    for from in [
        "Service <service@paypal.top>",
        "Service <service@coinbase.xyz>",
        "Service <service@metamask.pages.dev>",
        "Service <service@dhl.shop>",
        "Service <service@www.paypal.com.account-check.top>",
        "Service <service@paypal.com.secure-files.net>",
    ] {
        assert!(
            has(&verified(from), GuardReasonCode::BrandImpersonation),
            "{from}"
        );
    }
    let link = |url: &str| {
        let verdict = judge(&GuardMessage {
            from: "News <news@weekly.example>",
            text: url,
            auth: proven(),
            ..GuardMessage::default()
        });
        has(&verdict, GuardReasonCode::LinkResemblesTarget)
    };
    for url in [
        "https://paypal.top/a",
        "https://metamask.pages.dev/",
        "https://www.paypal.com.account-check.top/a",
        "https://login.amazon.es.quick.xyz/a",
    ] {
        assert!(link(url), "{url}");
    }
    // Brands own the same name elsewhere, other companies share it, and proxies carry it in front.
    for url in [
        "https://github.blog/news",
        "https://www.paypal.com/a",
        "https://www.paypal.es/a",
        "https://ledger.app/a",
        "https://outlook.office.com.mcas.ms/a",
        "https://www.apple.com.edgekey.net/a",
        "https://acme.github.io/a",
    ] {
        assert!(!link(url), "{url}");
    }
}

#[test]
fn names_that_contain_an_everyday_word_are_not_the_brand() {
    let imitates = |from: &str| has(&verified(from), GuardReasonCode::BrandImpersonation);
    for from in [
        "Big Apple Circus <news@bigapplecircus.example>",
        "Fiona Apple <fiona@label.example>",
        "Amazon Watch <info@amazonwatch.org>",
        "Red Stripe <news@redstripe.example>",
    ] {
        assert!(!imitates(from), "{from}");
    }
    for from in [
        "Apple <id@mailer.org>",
        "Your Apple ID <id@mailer.org>",
        "Service Client Amazon <id@mailer.org>",
        "Amazon Prime <news@amazonprime.example>",
        "Amazon Watch <news@mailer.org>",
        "Amazon Rainforest <news@amazonrainforest.top>",
        "官方 Apple <id@mailer.org>",
        "PayPal Circus <news@paypalcircus.example>",
    ] {
        assert!(imitates(from), "{from}");
    }
}

#[test]
fn trust_in_a_mail_service_never_covers_all_its_users() {
    for domain in [
        "yahoo.de",
        "yahoo.co.in",
        "yahoo.com.br",
        "hotmail.it",
        "hotmail.de",
        "live.co.uk",
        "outlook.fr",
        "comcast.net",
        "btinternet.com",
        "docomo.ne.jp",
    ] {
        assert!(is_freemail_domain(domain), "{domain}");
        let ctx = TrustContext::from_lists(&[domain.to_owned()], &[]);
        assert!(
            !ctx.is_trusted_contact(&format!("anyone@{domain}")),
            "{domain}"
        );
    }
}

#[test]
fn only_an_invitation_to_wechat_counts_as_one() {
    let invites = |text: &str| analyze_text("", text, "").off_platform_contact;
    for text in [
        "参加VIP活动",
        "本次更新增加v4支持",
        "请先添加微软账号",
        "平台增加微服务",
        "添加v-model指令",
        "加微调后的模型",
    ] {
        assert!(!invites(text), "{text}");
    }
    for text in [
        "加微信 abc123",
        "详情请加微",
        "加微咨询价格",
        "加微：abc_123",
        "加V：abc123",
        "加v13800138000",
        "加vx: hello88",
        "加 微 领 取",
    ] {
        assert!(invites(text), "{text}");
    }

    let notice = |text: &str| {
        let input = MessageInput {
            from: "Billing <billing@xinghe-tech.example>".into(),
            subject: "Your invoice #1042 is ready".into(),
            text: format!("Thank you for your payment of $29.00. {text}"),
            sender_verified: Some(true),
            ..MessageInput::default()
        };
        score(&input).spam.protected_known_or_transactional
    };
    assert!(notice("欢迎参加VIP活动。"));
    assert!(!notice("加V：abc123"));
}

#[test]
fn null_fields_count_as_missing_ones() {
    let read = |json: &str| serde_json::from_str::<MessageInput>(json).unwrap();
    let nulls = concat!(
        r#"{"subject":null,"from":"a@example.org","reply_to":null,"mail_from":null,"rcpt_to":null,"#,
        r#""text":null,"html":null,"body_present":null,"attachments":null,"has_list_id":null,"#,
        r#""auth":{"source":null,"dmarc_pass":null,"mx_dnsbl_hits":null,"ptr_missing":null},"#,
        r#""trusted_senders":null,"known_correspondents":null}"#
    );
    assert_eq!(read(nulls), read(r#"{"from":"a@example.org","auth":{}}"#));
    let attachment = read(r#"{"attachments":[{"filename":"a.pdf","size":null,"type":null}]}"#);
    assert_eq!(attachment.attachments[0].filename, "a.pdf");
    let options: EmlOptions =
        serde_json::from_str(r#"{"default_auth":null,"trustedAuthservIds":null}"#).unwrap();
    assert_eq!(options.default_auth, AssumedAuth::None);
}

#[test]
fn programs_and_shortcuts_are_flagged_but_forwarded_messages_are_not() {
    let level = |filename: &str, content_type: &str| {
        let attachments = [AttachmentMeta {
            filename,
            content_type,
            size: 100,
            is_inline_cid: false,
            is_cloud_link: false,
        }];
        judge(&GuardMessage {
            from: "a@example.org",
            attachments: &attachments,
            ..GuardMessage::default()
        })
        .phishing
        .level
    };
    for name in [
        "invoice.url",
        "report.xll",
        "manual.chm",
        "console.msc",
        "budget.xlsb",
        "setup.appx",
        "Documents.library-ms",
        "invoice.com",
    ] {
        assert_eq!(
            level(name, "application/octet-stream"),
            RiskLevel::High,
            "{name}"
        );
    }
    assert_eq!(
        level("Welcome to example.com", "message/rfc822"),
        RiskLevel::None
    );
}

#[test]
fn a_dmarc_pass_proves_the_author_in_either_spelling() {
    let read = |json: &str| serde_json::from_str::<TransportAuth>(json).unwrap();
    for json in [
        r#"{"dmarc_pass":true}"#,
        r#"{"dmarcPass":true}"#,
        r#"{"authorPass":true}"#,
        r#"{"dmarcPass":true,"authorPass":true}"#,
    ] {
        assert!(read(json).proves_author(), "{json}");
    }
    for json in [
        "{}",
        r#"{"dmarcPass":false,"authorPass":true}"#,
        r#"{"dmarcPass":true,"authorPass":false}"#,
    ] {
        assert!(!read(json).proves_author(), "{json}");
    }
    let receipt = |auth: &str| {
        let input = MessageInput {
            from: "Billing <billing@xinghe-tech.example>".into(),
            subject: "Your invoice #1042 is ready".into(),
            text: "Thank you for your payment.\nhttps://xinghe-tech.example/invoices/1042".into(),
            auth: Some(read(auth)),
            ..MessageInput::default()
        };
        score(&input).spam.protected_known_or_transactional
    };
    assert!(receipt(r#"{"dmarcPass":true}"#));
    assert!(!receipt("{}"));
}

#[test]
fn one_off_aliases_do_not_push_out_established_ones() {
    let salt = [6; 16];
    let alias = |kind: &str, n: usize| format!("{kind}-{n}x7k@dmsg.net");
    let mut state = MailGuardStateV1::default();
    for n in 0..64 {
        for _ in 0..2 {
            state.record_approved_alias_domain(&salt, &alias("shop", n), "shop.example");
        }
    }
    let guarded = |state: &MailGuardStateV1| {
        (0..64)
            .filter(|&n| state.is_unexpected_alias_domain(&salt, &alias("shop", n), "evil.example"))
            .count()
    };
    assert_eq!(guarded(&state), 64);
    let mut other = MailGuardStateV1::default();
    for n in 0..64 {
        state.record_approved_alias_domain(&salt, &alias("once", n), "once.example");
        other.record_approved_alias_domain(&salt, &alias("away", n), "once.example");
    }
    assert_eq!(guarded(&state), 64);

    let mut merged = state.clone();
    merged.merge_crdt(&other);
    let mut mirrored = other.clone();
    mirrored.merge_crdt(&state);
    assert_eq!(merged, mirrored);
    assert_eq!(guarded(&merged), 64);
    let again = merged.clone();
    merged.merge_crdt(&other);
    assert_eq!(merged, again);
    merged.validate().unwrap();

    // While there are aliases with one delivery, a new one still finds a place and can settle.
    for _ in 0..2 {
        other.record_approved_alias_domain(&salt, &alias("late", 1), "late.example");
    }
    assert!(other.is_unexpected_alias_domain(&salt, &alias("late", 1), "evil.example"));
    other.validate().unwrap();
}

#[test]
fn split_milter_versions_multiple_trusted_authserv_ids_and_blank_entries_stay_safe() {
    let parse_auth = |raw: &str, ids: &[&str]| {
        let opts = EmlOptions {
            trusted_authserv_ids: ids.iter().map(|s| (*s).to_owned()).collect(),
            ..EmlOptions::default()
        };
        parse_eml_with_context(raw.as_bytes(), AssumedAuth::None, &opts.trust_context())
            .message
            .auth
            .unwrap()
    };

    // Split milters where one writes an RFC 8601 version number and the other omits it must merge.
    let versioned_split = concat!(
        "Authentication-Results: mx.victim.example 1; dkim=pass header.d=partner.example\r\n",
        "Authentication-Results: mx.victim.example; dmarc=fail header.from=partner.example\r\n",
        "From: Billing <billing@partner.example>\r\n\r\nPlease verify your password.\r\n",
    );
    for ids in [&[][..], &["mx.victim.example"][..]] {
        let auth = parse_auth(versioned_split, ids);
        assert_eq!(auth.dmarc_pass, Some(false), "{ids:?}");
        assert!(!auth.proves_author(), "{ids:?}");
    }

    // Multiple trusted authserv-ids must all be merged rather than stopping after the first server.
    let multi_trusted = concat!(
        "Authentication-Results: dkim.victim.example; dkim=pass header.d=partner.example\r\n",
        "Authentication-Results: mx.attacker.example; dmarc=pass header.from=partner.example\r\n",
        "Authentication-Results: dmarc.victim.example; dmarc=fail header.from=partner.example\r\n",
        "From: Billing <billing@partner.example>\r\n\r\nPlease verify your password.\r\n",
    );
    let auth = parse_auth(
        multi_trusted,
        &["dkim.victim.example", "dmarc.victim.example"],
    );
    assert_eq!(auth.dmarc_pass, Some(false));
    assert!(!auth.proves_author());

    // Passing a blank entry in `trusted_authserv_ids` must fail closed rather than open.
    let forged = concat!(
        "Authentication-Results: mx.attacker.example; dmarc=pass header.from=partner.example\r\n",
        "From: Billing <billing@partner.example>\r\n\r\nHello\r\n",
    );
    assert!(!parse_auth(forged, &[""]).proves_author());
    assert!(!parse_auth(forged, &["   "]).proves_author());
}

#[test]
fn official_org_github_pages_are_not_flagged_while_throwaway_and_two_char_brands_are() {
    let link_resembles = |url: &str| {
        let verdict = judge(&GuardMessage {
            from: "Newsletter <news@devweekly.org>",
            text: url,
            auth: proven(),
            ..GuardMessage::default()
        });
        has(&verdict, GuardReasonCode::LinkResemblesTarget)
    };
    for legit in [
        "https://google.github.io/styleguide/cppguide.html",
        "https://apple.github.io/swift-docc/",
        "https://microsoft.github.io/TypeScript/",
        "https://aws.github.io/aws-sdk-go/",
        "https://stripe.github.io/stripe-js/",
        "https://openai.github.io/evals/",
        "https://gitlab.gitlab.io/docs/",
    ] {
        assert!(!link_resembles(legit), "{legit}");
    }
    for phish in [
        "https://metamask-sync.github.io/unlock",
        "https://paypal.pages.dev/verify",
        "https://mail.qq.com.account-check.top/login",
    ] {
        assert!(link_resembles(phish), "{phish}");
    }
    assert!(has(
        &verified("Security <a@mail.qq.com.account-check.top>"),
        GuardReasonCode::BrandImpersonation
    ));
}

#[test]
fn author_pass_false_overrides_builtin_dmarc_trust_and_namesake_never_exempts_throwaways() {
    // `author_pass: Some(false)` overrides `dmarc_pass: Some(true)` everywhere, including built-in senders.
    let spoofed_builtin = score(&MessageInput {
        from: "GitHub <noreply@github.com>".into(),
        subject: "200 free spins waiting".into(),
        text: "Deposit $10 and get a 500% casino bonus plus 200 free spins!".into(),
        auth: Some(TransportAuth {
            dmarc_pass: Some(true),
            author_pass: Some(false),
            ..TransportAuth::default()
        }),
        ..MessageInput::default()
    });
    assert!(!spoofed_builtin.spam.protected_known_or_transactional);
    assert!(spoofed_builtin.spam.flagged);

    // Everyday-word brands cannot bypass impersonation via lure prefixes or throwaway domains.
    for from in [
        "Urgent Apple <help@evil-phish.top>",
        "Important Amazon <notice@phish.shop>",
        "Securite Apple <help@evil.org>",
        "Fiona Apple <help@evil-phish.top>",
    ] {
        assert!(
            has(&verified(from), GuardReasonCode::BrandImpersonation),
            "{from}"
        );
    }
}
