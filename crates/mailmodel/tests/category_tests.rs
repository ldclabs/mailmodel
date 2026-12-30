use mail_model::{
    AssumedAuth, EmlOptions, MailCategory, MessageInput, classify_category,
    extract_takeout_category_label, score, score_eml,
};

#[test]
fn six_gmail_categories_classify_accurately_across_structured_and_eml_inputs() {
    // 1. Primary (`主要`): 1:1 human correspondence & replies
    let primary = score(&MessageInput {
        subject: "Re: Architecture notes for Friday's release".into(),
        from: "Alice Chen <alice@partner.org>".into(),
        text:
            "Hi team, attached are the latency numbers we discussed yesterday. Let's sync at 3pm."
                .into(),
        has_thread_headers: true,
        sender_verified: Some(true),
        known_correspondents: vec!["Alice Chen <alice@partner.org>".into()],
        ..MessageInput::default()
    });
    assert_eq!(primary.category.category, MailCategory::Primary);
    assert!(primary.category.confidence_bps >= 5_000);
    assert_eq!(primary.redacted_for_agent().category, MailCategory::Primary);

    // 2. Purchases (`购物`): 1:1 order confirmation, parcel tracking, and purchase receipts
    let purchase_en = classify_category(&MessageInput {
        subject: "Order confirmation #48291 — your package has shipped".into(),
        from: "Kiln & Clay Store <orders@kilnclay.example>".into(),
        text: "Thank you for your order! Tracking number: 1Z999AA10123456784.".into(),
        sender_verified: Some(true),
        ..MessageInput::default()
    });
    assert_eq!(purchase_en.category, MailCategory::Purchases);

    let purchase_zh = classify_category(&MessageInput {
        subject: "您的订单已发货（顺丰速运）".into(),
        from: "星河商城 <order@xinghe-shop.example>".into(),
        text: "感谢您的购买，运单号 SF1234567890，包裹正在派送中。".into(),
        sender_verified: Some(true),
        ..MessageInput::default()
    });
    assert_eq!(purchase_zh.category, MailCategory::Purchases);

    // 3. Social (`社交`): Social networks & decentralized ActivityPub notifications
    let social = classify_category(&MessageInput {
        subject: "Marta Silva followed you".into(),
        from: "LinkedIn <messages-noreply@linkedin.com>".into(),
        text: "Marta Silva started following you and commented on your post.".into(),
        has_list_unsubscribe: true,
        sender_verified: Some(true),
        ..MessageInput::default()
    });
    assert_eq!(social.category, MailCategory::Social);

    // Security / password-reset emails from a social domain must route to `Updates`, NOT `Social`!
    let social_pw_reset = classify_category(&MessageInput {
        subject: "Reset your password".into(),
        from: "LinkedIn Security <security-noreply@linkedin.com>".into(),
        text: "Use verification code 839201 to reset your password.".into(),
        sender_verified: Some(true),
        ..MessageInput::default()
    });
    assert_eq!(social_pw_reset.category, MailCategory::Updates);

    // 4. Updates (`动态`): OTP codes, electronic invoices, cloud/CI/GitHub notifications
    let update_zh = classify_category(&MessageInput {
        subject: "您的电子发票已开具".into(),
        from: "星河云 <billing@xinghe-cloud.example>".into(),
        text: "尊敬的客户，您的月度账单与电子发票已生成，请勿直接回复此邮件。".into(),
        sender_verified: Some(true),
        ..MessageInput::default()
    });
    assert_eq!(update_zh.category, MailCategory::Updates);

    let github_pr_eml = b"From: Octocat <notifications@github.com>\r\n\
To: dev@example.org\r\n\
Subject: Re: [ldclabs/mailmodel] Pull request #42 merged\r\n\
List-Id: ldclabs/mailmodel <mailmodel.ldclabs.github.com>\r\n\
List-Post: <mailto:reply+abc@reply.github.com>\r\n\
List-Unsubscribe: <https://github.com/notifications/unsubscribe/xyz>\r\n\
\r\n\
Merged #42 into main.\r\n";
    let github_v = score_eml(
        github_pr_eml,
        &EmlOptions {
            default_auth: AssumedAuth::Pass,
            ..EmlOptions::default()
        },
    );
    assert_eq!(github_v.category.category, MailCategory::Updates);

    // 5. Forums (`论坛`): RFC 2369 `List-Post: <mailto:...>` mailing lists & community discussions
    let forum_eml = b"From: Priya Nair <priya@contributor.org>\r\n\
To: dev@airflow.apache.org\r\n\
Subject: [DISCUSS] Scheduler fairness proposal for 3.1\r\n\
List-Id: <dev.airflow.apache.org>\r\n\
List-Post: <mailto:dev@airflow.apache.org>\r\n\
List-Unsubscribe: <mailto:dev-unsubscribe@airflow.apache.org>\r\n\
In-Reply-To: <prev@contributor.org>\r\n\
\r\n\
Thanks everyone for the benchmark numbers on the new scheduler queue.\r\n";
    let forum_v = score_eml(
        forum_eml,
        &EmlOptions {
            default_auth: AssumedAuth::Pass,
            ..EmlOptions::default()
        },
    );
    assert_eq!(forum_v.category.category, MailCategory::Forums);

    // 6. Promotions (`推广`): Marketing deals, coupons, and editorial newsletters
    let promo = classify_category(&MessageInput {
        subject: "Flash Sale: 40% off Pro annual plans this weekend".into(),
        from: "Cedar Studio <offers@cedarpress.example>".into(),
        text: "Limited time offer! Use promo code SPRING40 at checkout to save 40% off.".into(),
        has_list_unsubscribe: true,
        sender_verified: Some(true),
        ..MessageInput::default()
    });
    assert_eq!(promo.category, MailCategory::Promotions);
}

#[test]
fn takeout_gmail_labels_decoder_handles_rfc2047_and_specific_subcategories() {
    let raw_zh = b"From: shop@example.com\r\n\
X-Gmail-Labels: =?UTF-8?Q?=E6=94=B6=E4=BB=B6=E7=AE=B1,=E7=B1=BB=E5=88=AB=EF=BC=9A=E6=9B=B4=E6=96=B0,=E7=B1=BB=E5=88=AB=EF=BC=9A=E8=B4=AD=E4=B9=B0=E4=BA=A4=E6=98=93?=\r\n\
Subject: Order #12\r\n\
\r\n\
Shipped.\r\n";
    assert_eq!(
        extract_takeout_category_label(raw_zh),
        Some(MailCategory::Purchases)
    );

    let raw_en = b"From: promo@example.com\r\n\
X-Gmail-Labels: Inbox,Unread,Category Promotions\r\n\
Subject: Deal\r\n\
\r\n\
50% off\r\n";
    assert_eq!(
        extract_takeout_category_label(raw_en),
        Some(MailCategory::Promotions)
    );
}

#[test]
fn category_consistency_with_mixed_languages_and_prefix_boundaries() {
    for n in [0, 500, 4093, 6141, 6144, 59999, 60003] {
        let text = "a ".repeat(n / 2) + "电子发票 到期提醒 Hello team's new plan 2024";
        let input = MessageInput {
            subject: "团队周刊".into(),
            text,
            from: "Weekly Digest <news@example.org>".into(),
            html: Some("<p>Updates for this week</p>".into()),
            has_list_unsubscribe: true,
            ..Default::default()
        };
        assert_eq!(score(&input).category, classify_category(&input));
    }
}

#[test]
fn receipts_outweigh_footer_promotions_and_optional_list_headers() {
    let input = MessageInput {
        from: "Orders <orders@example.org>".into(),
        subject: "Order confirmation #8844".into(),
        text: "Your package has shipped. Save 10% off your next visit.".into(),
        has_list_unsubscribe: true,
        ..Default::default()
    };
    assert_eq!(classify_category(&input).category, MailCategory::Purchases);
    let discussion = MessageInput {
        from: "Weekly <updates@example.org>".into(),
        subject: "Your account activity".into(),
        text: "Your monthly statement is ready.".into(),
        has_list_post: true,
        has_list_unsubscribe: true,
        ..Default::default()
    };
    assert_eq!(
        classify_category(&discussion).category,
        MailCategory::Updates
    );
}
