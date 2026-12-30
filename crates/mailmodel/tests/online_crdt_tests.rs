use mail_model::{
    EmptyOracle, FeedbackLabel, GuardMessage, MailGuardStateV1, derive_guard_salt, evaluate,
    extract_message, extract_online_sketch,
};

#[test]
fn crdt_learner_converges_fast_and_supports_exact_reversible_undo() {
    let salt = derive_guard_salt(b"test-account-vrk");
    let mut state = MailGuardStateV1::default();

    let spam_sample = GuardMessage {
        from: "promo@growth-leads-agency.io",
        subject: "10x B2B leads guaranteed for your SaaS",
        text: "Hi founder, we generate 50 qualified B2B sales calls every month on performance basis. Book a call at https://growth-leads-agency.io/book",
        ..GuardMessage::default()
    };
    let extracted = extract_message(&spam_sample);
    let sketch = extract_online_sketch(&salt, &extracted);

    // Before feedback: cold-start does not falsely flag a plain cold outreach email.
    let v0 = evaluate(
        &spam_sample,
        &EmptyOracle,
        Some((&state, &salt)),
        Some("m1"),
    );
    assert!(!v0.spam.flagged);

    // One explicit spam feedback on `m1` -> both `m1` and a brand-new similar email `m2` from same campaign are flagged!
    assert!(state.apply_feedback(&salt, "m1", 20_800, Some(FeedbackLabel::Spam), &sketch));
    assert_eq!(state.total_spam, 1);

    let similar_m2 = GuardMessage {
        from: "sales@growth-leads-agency.io",
        subject: "Guaranteed B2B sales calls this quarter",
        text: "We book qualified B2B leads on performance basis: https://growth-leads-agency.io/demo",
        ..GuardMessage::default()
    };
    let v_m2 = evaluate(&similar_m2, &EmptyOracle, Some((&state, &salt)), Some("m2"));
    assert!(v_m2.spam.flagged);

    // User flips `m1` to `NotSpam` -> exact rollback of `total_spam` + increment of `total_ham`!
    assert!(state.apply_feedback(&salt, "m1", 20_800, Some(FeedbackLabel::NotSpam), &sketch));
    assert_eq!(state.total_spam, 0);
    assert_eq!(state.total_ham, 1);
    let v_m2_after_flip = evaluate(&similar_m2, &EmptyOracle, Some((&state, &salt)), Some("m2"));
    assert!(!v_m2_after_flip.spam.flagged);

    // User clears feedback (`None`) -> state returns cleanly to zero counts!
    assert!(state.apply_feedback(&salt, "m1", 20_800, None, &sketch));
    assert_eq!(state.total_spam, 0);
    assert_eq!(state.total_ham, 0);
    assert!(state.features.is_empty());

    // Zero plaintext check on serialized JSON/state.
    let _ = state.apply_feedback(&salt, "m3", 20_800, Some(FeedbackLabel::Spam), &sketch);
    let serialized = serde_json::to_string(&state).unwrap();
    assert!(!serialized.contains("growth-leads-agency"));
    assert!(!serialized.contains("founder"));
}

#[test]
fn multi_device_crdt_merge_is_commutative_and_idempotent() {
    let salt = derive_guard_salt(b"multi-device-seed");
    let mut base = MailGuardStateV1::default();

    let msg_base = GuardMessage {
        from: "news@digest.example",
        subject: "Weekly engineering digest",
        text: "Rust compiler performance and systems architecture notes",
        ..GuardMessage::default()
    };
    let sk_base = extract_online_sketch(&salt, &extract_message(&msg_base));
    base.apply_feedback(&salt, "e0", 100, Some(FeedbackLabel::NotSpam), &sk_base);
    base.record_approved_alias_domain(&salt, "dev-7x8y@dmsg.net", "github.com");

    // Device A and Device B fork offline from `base`.
    let mut dev_a = base.clone();
    let mut dev_b = base.clone();

    let msg_a = GuardMessage {
        from: "spammer@casino-bonus.biz",
        subject: "Claim 500% crypto casino bonus",
        text: "Play slots and claim instant bonus tokens today",
        ..GuardMessage::default()
    };
    dev_a.apply_feedback(
        &salt,
        "ea",
        101,
        Some(FeedbackLabel::Spam),
        &extract_online_sketch(&salt, &extract_message(&msg_a)),
    );

    let msg_b = GuardMessage {
        from: "receipts@shop-local.cn",
        subject: "订单支付成功通知",
        text: "感谢您的购买，您的订单已发货",
        ..GuardMessage::default()
    };
    dev_b.apply_feedback(
        &salt,
        "eb",
        102,
        Some(FeedbackLabel::NotSpam),
        &extract_online_sketch(&salt, &extract_message(&msg_b)),
    );
    dev_b.record_approved_alias_domain(&salt, "shop-2k9m@dmsg.net", "shop-local.cn");

    // Commutativity: `A ⊔ B == B ⊔ A`
    let mut ab = dev_a.clone();
    ab.merge_crdt(&dev_b);

    let mut ba = dev_b.clone();
    ba.merge_crdt(&dev_a);

    assert_eq!(ab, ba);

    // Idempotency: `(A ⊔ B) ⊔ A == A ⊔ B` (no ancestor double-counting!)
    let mut aba = ab.clone();
    aba.merge_crdt(&dev_a);
    assert_eq!(aba, ab);
}

#[test]
fn concurrent_feedback_counts_each_message_once_and_respects_undo() {
    let salt = [5; 16];
    let sketch = extract_online_sketch(
        &salt,
        &extract_message(&GuardMessage {
            from: "weekly@vendor.org",
            text: "weekly digest subscription",
            ..Default::default()
        }),
    );
    let mut a = MailGuardStateV1::default();
    let mut b = a.clone();
    a.apply_feedback(&salt, "a", 1, Some(FeedbackLabel::Spam), &sketch);
    b.apply_feedback(&salt, "b", 1, Some(FeedbackLabel::Spam), &sketch);
    let stale = a.clone();
    a.merge_crdt(&b);
    assert_eq!(a.total_spam, 2);
    assert!(a.features.iter().all(|f| f.spam == 2));
    // A header-only view may not reproduce the original body features.
    a.apply_feedback(&salt, "a", 2, None, &Default::default());
    assert!(a.features.iter().all(|f| f.spam == 1));
    b.apply_feedback(&salt, "b", 2, None, &sketch);
    a.merge_crdt(&b);
    a.merge_crdt(&stale);
    assert_eq!(a.total_spam, 0);
    assert!(a.features.is_empty());
    let mut other = b.clone();
    other.merge_crdt(&a);
    assert_eq!(a, other);
}

#[test]
fn merging_an_old_replica_does_not_replay_votes_outside_the_ring() {
    let salt = [4; 16];
    let mut state = MailGuardStateV1::default();
    let sketch =
        mail_model::build_sketch_features(&salt, "sales@vendor.org", "vendor.org", &[], &[]);
    state.apply_feedback(&salt, "first", 1, Some(FeedbackLabel::Spam), &sketch);
    let old = state.clone();
    for i in 0..256 {
        state.apply_feedback(&salt, &i.to_string(), 2, Some(FeedbackLabel::Spam), &sketch);
    }
    let mut merged = state.clone();
    merged.merge_crdt(&old);
    assert_eq!(merged, state);

    // Even after > 800 events (overflowing both `recent_feedback` and `archived_tags`),
    // merging an ancient stale replica never double-counts its rolled-off votes.
    for i in 256..850 {
        state.apply_feedback(
            &salt,
            &i.to_string(),
            3,
            Some(FeedbackLabel::Allowed),
            &sketch,
        );
    }
    let mut merged_ancient = state.clone();
    merged_ancient.merge_crdt(&old);
    assert_eq!(merged_ancient, state);
}

#[test]
fn offline_low_seq_votes_and_explicit_overrides_survive_high_volume_screener_merge() {
    let salt = derive_guard_salt(b"offline-branch-floor-regression");
    let mut base = MailGuardStateV1::default();
    let base_sketch =
        mail_model::build_sketch_features(&salt, "init@base.org", "base.org", &[], &[]);
    for i in 0..10 {
        base.apply_feedback(
            &salt,
            &format!("base-{i}"),
            100,
            Some(FeedbackLabel::Allowed),
            &base_sketch,
        );
    }

    // Device A and Device B diverge from `base` (`next_seq == 11`).
    let mut dev_a = base.clone();
    let mut dev_b = base.clone();

    // Device A processes 270 Screener `allow` decisions (`seq 11..=280`), overflowing the 256-entry ring.
    let screener_sketch =
        mail_model::build_sketch_features(&salt, "news@list.org", "list.org", &[], &[]);
    for i in 0..270 {
        dev_a.apply_feedback(
            &salt,
            &format!("dev-a-screener-{i}"),
            101,
            Some(FeedbackLabel::Allowed),
            &screener_sketch,
        );
    }

    // Offline Device B records 2 explicit Spam votes and 2 explicit NotSpam overrides (`seq 11..=14`).
    let spam_sketch =
        mail_model::build_sketch_features(&salt, "bad@spammer.biz", "spammer.biz", &[], &[]);
    let vip_sketch =
        mail_model::build_sketch_features(&salt, "vip@partner.org", "partner.org", &[], &[]);
    for i in 0..2 {
        dev_b.apply_feedback(
            &salt,
            &format!("dev-b-spam-{i}"),
            101,
            Some(FeedbackLabel::Spam),
            &spam_sketch,
        );
        dev_b.apply_feedback(
            &salt,
            &format!("dev-b-not-spam-{i}"),
            101,
            Some(FeedbackLabel::NotSpam),
            &vip_sketch,
        );
    }

    let mut ab = dev_a.clone();
    ab.merge_crdt(&dev_b);

    let mut ba = dev_b.clone();
    ba.merge_crdt(&dev_a);

    // Commutative & idempotent across ring overflow!
    assert_eq!(ab, ba);
    let mut aba = ab.clone();
    aba.merge_crdt(&dev_a);
    assert_eq!(aba, ab);
    let mut abb = ab.clone();
    abb.merge_crdt(&dev_b);
    assert_eq!(abb, ab);

    // None of Device B's offline low-seq votes were dropped, and base's 10 votes were counted once!
    assert_eq!(ab.total_spam, 2);
    assert_eq!(ab.total_ham, 10 + 270 + 2);
    for i in 0..2 {
        assert_eq!(
            ab.user_verdict(&salt, &format!("dev-b-spam-{i}")),
            Some(FeedbackLabel::Spam)
        );
        assert_eq!(
            ab.user_verdict(&salt, &format!("dev-b-not-spam-{i}")),
            Some(FeedbackLabel::NotSpam)
        );
    }
}

#[test]
fn authenticated_receipt_is_not_folded_for_shared_words_alone() {
    let salt = [2; 16];
    let mut state = MailGuardStateV1::default();
    let msg = GuardMessage {
        from: "offers@marketing.example",
        text: "Your account verification code expires within ten minutes",
        ..Default::default()
    };
    let sketch = extract_online_sketch(&salt, &extract_message(&msg));
    state.apply_feedback(&salt, "first", 1, Some(FeedbackLabel::Spam), &sketch);
    let receipt = GuardMessage {
        from: "billing@merchant.org",
        auth: mail_model::TransportAuth {
            author_pass: Some(true),
            dmarc_pass: Some(true),
            ..Default::default()
        },
        ..msg
    };
    let verdict = evaluate(
        &receipt,
        &EmptyOracle,
        Some((&state, &salt)),
        Some("receipt"),
    );
    assert!(!verdict.spam.flagged);
    assert!(verdict.spam.protected_known_or_transactional);
    let sketch = extract_online_sketch(&salt, &extract_message(&receipt));
    state.apply_feedback(&salt, "receipt", 2, Some(FeedbackLabel::Spam), &sketch);
    let next = evaluate(&receipt, &EmptyOracle, Some((&state, &salt)), Some("next"));
    assert!(next.spam.flagged);
}

#[test]
fn class_imbalance_never_inverts_ham_or_spam_predictions() {
    let salt = derive_guard_salt(b"imbalance-seed");

    // 1. Heavy ham skew (`total_ham = 20, total_spam = 1`): ham-only tokens must NEVER flag as spam!
    let mut ham_heavy = MailGuardStateV1::default();
    for i in 0..20 {
        let from = format!("colleague{i}@partner{i}.example");
        let text = format!("Quarterly engineering roadmap review notes milestone{i}");
        let msg = GuardMessage {
            from: &from,
            subject: "Weekly engineering sync",
            text: &text,
            ..GuardMessage::default()
        };
        let sk = extract_online_sketch(&salt, &extract_message(&msg));
        ham_heavy.apply_feedback(
            &salt,
            &format!("ham-{i}"),
            20_800,
            Some(FeedbackLabel::NotSpam),
            &sk,
        );
    }
    let one_spam = GuardMessage {
        from: "junk@casino-deals.biz",
        subject: "Win free jackpot spins now",
        text: "Claim unlimited slot tokens today",
        ..GuardMessage::default()
    };
    ham_heavy.apply_feedback(
        &salt,
        "spam-0",
        20_800,
        Some(FeedbackLabel::Spam),
        &extract_online_sketch(&salt, &extract_message(&one_spam)),
    );

    let fresh_legit = GuardMessage {
        from: "newpeer@freshcompany.example",
        subject: "Engineering sync follow-up",
        text: "Sharing the quarterly roadmap review notes from today.",
        ..GuardMessage::default()
    };
    let v_legit = evaluate(
        &fresh_legit,
        &EmptyOracle,
        Some((&ham_heavy, &salt)),
        Some("fresh-1"),
    );
    assert!(
        !v_legit.spam.flagged,
        "ham-only tokens must not be flagged under ham-heavy imbalance: {v_legit:?}"
    );
    assert!(v_legit.spam.probability_bps < 5_000);

    // 2. Heavy spam skew (`total_spam = 10, total_ham = 0`): a blocked spammer must STILL be flagged!
    let mut spam_heavy = MailGuardStateV1::default();
    for i in 0..10 {
        let from = format!("promo@spammer{i}.biz");
        let text = format!("Exclusive bulk offer campaign{i} buy today");
        let msg = GuardMessage {
            from: &from,
            subject: "Special promo",
            text: &text,
            ..GuardMessage::default()
        };
        let sk = extract_online_sketch(&salt, &extract_message(&msg));
        spam_heavy.apply_feedback(
            &salt,
            &format!("sp-{i}"),
            20_800,
            Some(FeedbackLabel::Spam),
            &sk,
        );
    }
    let repeat_spammer = GuardMessage {
        from: "promo@spammer3.biz",
        subject: "Completely different subject",
        text: "Checking in again with another pitch",
        ..GuardMessage::default()
    };
    let v_repeat = evaluate(
        &repeat_spammer,
        &EmptyOracle,
        Some((&spam_heavy, &salt)),
        Some("sp-repeat"),
    );
    assert!(
        v_repeat.spam.flagged,
        "blocked spammer must still be flagged when total_spam >> total_ham: {v_repeat:?}"
    );
}

fn learn(
    state: &mut MailGuardStateV1,
    salt: &[u8; 16],
    id: &str,
    label: FeedbackLabel,
    msg: &GuardMessage<'_>,
) {
    let sketch = extract_online_sketch(salt, &extract_message(msg));
    assert!(state.apply_feedback(salt, id, 1, Some(label), &sketch));
}

#[test]
fn one_spam_vote_says_nothing_about_other_strangers() {
    let salt = [7; 16];
    let mut state = MailGuardStateV1::default();
    let mail = |from, text| GuardMessage {
        from,
        text,
        ..GuardMessage::default()
    };
    let spam = mail(
        "promo123@gmail.com",
        "Hello, please claim your prize today. Best regards",
    );
    learn(&mut state, &salt, "m1", FeedbackLabel::Spam, &spam);
    let flagged = |msg: &GuardMessage<'_>| {
        evaluate(msg, &EmptyOracle, Some((&state, &salt)), None)
            .spam
            .flagged
    };
    assert!(flagged(&mail("promo123@gmail.com", "One more prize")));
    // Another user of the same mail service, and a stranger with the same everyday words.
    assert!(!flagged(&mail(
        "alice@gmail.com",
        "Are we still on for noon?"
    )));
    assert!(!flagged(&mail(
        "carol@partner.org",
        "Hello, please find the quote you asked for. Best regards, Carol",
    )));
}

#[test]
fn content_alone_flags_a_stranger_once_enough_votes_agree() {
    let salt = [8; 16];
    let mut state = MailGuardStateV1::default();
    let casino = "Play slots and claim your casino bonus tokens now";
    for n in 0..5 {
        let from = format!("offer@casino-{n}.biz");
        let spam = GuardMessage {
            from: &from,
            text: casino,
            ..GuardMessage::default()
        };
        learn(
            &mut state,
            &salt,
            &format!("s{n}"),
            FeedbackLabel::Spam,
            &spam,
        );
        let from = format!("team@studio-{n}.org");
        let ham = GuardMessage {
            from: &from,
            text: "Here are the notes from the design review, see you now and then",
            ..GuardMessage::default()
        };
        learn(
            &mut state,
            &salt,
            &format!("h{n}"),
            FeedbackLabel::Allowed,
            &ham,
        );
    }
    let flagged = |text| {
        evaluate(
            &GuardMessage {
                from: "hello@unseen.biz",
                text,
                ..GuardMessage::default()
            },
            &EmptyOracle,
            Some((&state, &salt)),
            None,
        )
        .spam
        .flagged
    };
    assert!(flagged("Claim the casino bonus and play slots"));
    assert!(!flagged("The notes from our review are ready"));
}

#[test]
fn archived_votes_merge_associatively_and_remain_reversible() {
    let salt = [42; 16];
    let sk = mail_model::build_sketch_features(&salt, "one@unit.test", "unit.test", &[], &[]);
    let make = |prefix: &str, n| {
        let mut state = MailGuardStateV1::default();
        for i in 0..n {
            state.apply_feedback(
                &salt,
                &format!("{prefix}{i}"),
                99,
                Some(FeedbackLabel::Spam),
                &sk,
            );
        }
        state
    };
    let a = make("a", 257);
    let b = make("b", 256);
    let c = make("c", 256);
    let mut left = a.clone();
    left.merge_crdt(&b);
    left.merge_crdt(&c);
    let mut bc = b;
    bc.merge_crdt(&c);
    let mut right = a.clone();
    right.merge_crdt(&bc);
    assert_eq!(left.total_spam, 769);
    assert_eq!(right.total_spam, 769);
    assert_eq!(left, right);
    assert!(left.features.iter().all(|f| f.spam == 769));
    left.merge_crdt(&a);
    assert_eq!(left, right);
    assert!(!left.apply_feedback(&salt, "a0", 100, Some(FeedbackLabel::Spam), &sk));
    assert!(left.apply_feedback(&salt, "a0", 100, None, &Default::default()));
    left.merge_crdt(&right);
    assert_eq!(left.total_spam, 768);
    assert!(left.features.iter().all(|f| f.spam == 768));
}

#[test]
fn bounded_journal_laws_hold_after_compaction_and_serialization() {
    use mail_model::online::{MAX_FEATURE_COUNTERS, MAX_RECENT_FEEDBACK, MAX_VOTES};
    let salt = [9; 16];
    let branch = |prefix: &str| {
        let mut state = MailGuardStateV1::default();
        for i in 0..420 {
            let name = format!("{prefix}-{i}");
            let sketch = mail_model::SketchFeatures {
                weighted_keys: (0..58).map(|key| (key + i * 100, 2)).collect(),
                ..Default::default()
            };
            let label = if i % 3 == 0 {
                FeedbackLabel::Allowed
            } else {
                FeedbackLabel::Spam
            };
            state.apply_feedback(&salt, &name, 100, Some(label), &sketch);
        }
        state
    };
    let a = branch("a");
    let b = branch("b");
    let c = branch("c");
    let joined = |mut x: MailGuardStateV1, y: &MailGuardStateV1| {
        x.merge_crdt(y);
        x
    };
    let abc = joined(joined(a.clone(), &b), &c);
    let bca = joined(joined(b.clone(), &c), &a);
    assert_eq!(abc, bca);
    assert_eq!(abc, joined(abc.clone(), &abc));
    assert_eq!(abc, joined(abc.clone(), &c));
    assert_eq!(abc.recent_feedback.len(), MAX_RECENT_FEEDBACK);
    assert_eq!(abc.recent_feedback.len() + abc.history.len(), MAX_VOTES);
    assert!(abc.features.len() <= MAX_FEATURE_COUNTERS);
    let restored: MailGuardStateV1 =
        serde_json::from_slice(&serde_json::to_vec(&abc).unwrap()).unwrap();
    assert_eq!(abc, restored);
    restored.validate().unwrap();
    let mut reset = restored;
    reset.reset_learned();
    reset.merge_crdt(&abc);
    assert!(reset.history.is_empty() && reset.features.is_empty());
    assert_eq!(0, reset.total_ham + reset.total_spam);
}

#[test]
fn legacy_numeric_identifiers_roundtrip_as_lossless_strings() {
    use zeroize::Zeroize;
    let mut state: MailGuardStateV1 = serde_json::from_value(serde_json::json!({
        "format":"mailmodel-state/1","v":1,"next_seq":4,"total_spam":2,"total_ham":0,
        "features":[{"key":u64::MAX,"day":12,"ham":0,"spam":2}],
        "recent_feedback":[{"email_tag":u64::MAX,"seq":3,"label":"spam","keys":[u64::MAX]}],
        "alias_profiles":[{"alias_tag":u64::MAX,"domains":[[u64::MAX,1]]}],
        "archived_tags":[[true,1,u64::MAX-1]]
    }))
    .unwrap();
    state.validate().unwrap();
    let snapshot = serde_json::to_value(&state).unwrap();
    assert_eq!(snapshot["features"][0]["key"], u64::MAX.to_string());
    assert_eq!(
        snapshot["recent_feedback"][0]["keys"][0],
        u64::MAX.to_string()
    );
    assert_eq!(
        snapshot["alias_profiles"][0]["domains"][0][0],
        u64::MAX.to_string()
    );
    assert_eq!(snapshot["archived_tags"][0][2], (u64::MAX - 1).to_string());
    let copy = state.clone();
    state.merge_crdt(&copy);
    state.merge_crdt(&copy);
    assert_eq!(state.total_spam, 2);
    assert_eq!(state.features[0].spam, 2);
    state.zeroize();
    assert_eq!(state, MailGuardStateV1::default());
}

#[test]
fn burst_of_spam_votes_preserves_prior_ham_vocabulary_and_blocked_senders() {
    let salt = derive_guard_salt(b"balanced-bucket-retention");
    let mut state = MailGuardStateV1::default();

    // Mark 6 legitimate emails containing ordinary business wording (`hello`, `please`, `thanks`, `regards`).
    for i in 0..6 {
        let from = format!("peer{i}@partner{i}.example");
        let text = format!(
            "Hello team please review the quarterly roadmap notes number{i} thanks and best regards"
        );
        let msg = GuardMessage {
            from: &from,
            subject: "Quarterly roadmap notes",
            text: &text,
            ..GuardMessage::default()
        };
        learn(
            &mut state,
            &salt,
            &format!("ham-{i}"),
            FeedbackLabel::NotSpam,
            &msg,
        );
    }

    // Now mark 12 spam emails in a row that ALSO contain `hello`, `please`, `thanks`, `regards`.
    for i in 0..12 {
        let from = format!("promo{i}@casino-blast{i}.biz");
        let text = format!(
            "Hello please claim your exclusive jackpot free spins promo{i} thanks and best regards"
        );
        let msg = GuardMessage {
            from: &from,
            subject: "Jackpot bonus waiting",
            text: &text,
            ..GuardMessage::default()
        };
        learn(
            &mut state,
            &salt,
            &format!("spam-{i}"),
            FeedbackLabel::Spam,
            &msg,
        );
    }

    // A fresh legitimate email with those shared everyday words must NOT be falsely flagged
    // because the 6 earlier ham votes retained their content tokens!
    let fresh_ham = GuardMessage {
        from: "newpeer@fresh-studio.example",
        subject: "Roadmap notes follow up",
        text: "Hello team, please review the roadmap notes. Thanks and best regards.",
        ..GuardMessage::default()
    };
    let verdict = evaluate(
        &fresh_ham,
        &EmptyOracle,
        Some((&state, &salt)),
        Some("fresh"),
    );
    assert!(
        !verdict.spam.flagged,
        "burst of 12 spam votes must not erase ham vocabulary: {verdict:?}"
    );
}
