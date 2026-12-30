# mail_model Rust SDK

Pure-Rust statistical and heuristic email security, anti-phishing, BEC lookalike, single-pass HTML sanitization, CRDT online spam classification, and **6-way Gmail-style inbox categorization** engine.

Requires **Rust 1.88** or later. Zero network calls, zero async/filesystem runtime coupling, zero C/C++ bindings, and full `wasm32-unknown-unknown` compatibility.

## Installation

```toml
[dependencies]
mail_model = "1.0"
```

### Cargo Features

| Feature | Default | Description |
| --- | --- | --- |
| `eml` | **Yes** | Enables RFC 5322 `.eml` / `.mbox` parsing (`mail-parser` with `full_encoding` for CJK, Cyrillic, Arabic, and legacy charsets), topmost `Authentication-Results` alignment verification, and external public-IP `Received` hop reputation extraction. |

To use only structured message inputs without `mail-parser`:

```toml
[dependencies]
mail_model = { version = "1.0", default-features = false }
```

---

## Quick Start

### 1. Score Structured Message Fields (`score`)

By default, omitting `sender_verified` (and `auth`) treats the visible `From:` address as **unproven**, preventing forged headers (`From: security@github.com`) from claiming built-in brand exemptions or domain-self-consistent transactional guardrails. Set `sender_verified: Some(true)` only when your receiving mail server verified aligned DMARC, DKIM, or SPF.

```rust
use mail_model::{GuardReasonCode, MessageInput, OwnedAttachment, RiskLevel, score};

let suspicious = MessageInput {
    subject: "Urgent: verify your account".into(),
    from: "PayPal Support <service@secure-update-center.top>".into(),
    html: Some(r#"<a href="http://192.0.2.7/login">https://www.paypal.com/signin</a>"#.into()),
    attachments: vec![OwnedAttachment {
        filename: "statement.pdf.exe".into(),
        content_type: "application/octet-stream".into(),
        size: 42_000,
        ..OwnedAttachment::default()
    }],
    sender_verified: Some(false),
    trusted_senders: vec!["mybank.com".into()],
    known_correspondents: vec!["Alice Chen <alice@partner.org>".into()],
    ..MessageInput::default()
};

let verdict = score(&suspicious);
assert_eq!(verdict.phishing.level, RiskLevel::High);
assert!(verdict.has_phishing_warning());
assert!(
    verdict
        .phishing
        .reasons
        .iter()
        .any(|r| r.code == GuardReasonCode::DoubleExtensionAttachment)
);
```

Legitimate verification codes, receipts, and e-invoices from unknown startups pass cleanly when authenticated (`sender_verified: Some(true)`) and domain-self-consistent (every link and `Reply-To` stays on the sender's own registrable domain):

```rust
use mail_model::{MessageInput, RiskLevel, score};

let receipt = MessageInput {
    subject: "Your invoice #1042 is ready".into(),
    from: "Billing <billing@acme-cloud.example>".into(),
    html: Some(
        r#"<p>Thank you for your payment.</p>
           <p><a href="https://acme-cloud.example/invoices/1042">Download PDF</a></p>"#
            .into(),
    ),
    sender_verified: Some(true),
    ..MessageInput::default()
};

let verdict = score(&receipt);
assert_eq!(verdict.phishing.level, RiskLevel::None);
assert!(!verdict.spam.flagged);
assert!(verdict.spam.protected_known_or_transactional);
// Six-way Gmail-style category: Primary, Purchases, Social, Updates, Forums, Promotions
println!("Inbox category: {} ({} bps)", verdict.category.category, verdict.category.confidence_bps);
```

### 2. Score Raw RFC 5322 `.eml` Bytes (`score_eml`, feature `eml`)

`score_eml` parses MIME parts, decodes non-UTF-8 charsets, extracts visible text from HTML parts without leaking CSS-hidden text into statistical scoring, inspects topmost `Authentication-Results` headers (stripping RFC 5322 comments and quoted failure strings), and checks the first external public-IP `Received:` hop for missing `PTR` or bare-IP/single-label `HELO`:

```rust
use mail_model::{AssumedAuth, EmlOptions, score_eml};

let opts = EmlOptions {
    // Safe default for live inbound mail without an Authentication-Results header.
    // Use `AssumedAuth::Pass` when evaluating offline archives whose MX headers were stripped.
    default_auth: AssumedAuth::None,
    trusted_senders: vec!["alerts@mybank.com".into()],
    known_correspondents: vec!["Bob Lin <bob@acme.example>".into()],
    // The name your own receiving server writes into Authentication-Results.
    trusted_authserv_ids: vec!["mx.mycompany.example".into()],
};

let verdict = score_eml(raw_eml_bytes, &opts);
if verdict.has_phishing_warning() {
    println!("Phishing {} ({}): {:?}", verdict.phishing.score, verdict.phishing.level as u8, verdict.phishing.reasons);
}
if verdict.spam.flagged {
    println!("Folded as spam ({} bps): {:?}", verdict.spam.probability_bps, verdict.spam.reasons);
}
```

> **Security note**: Without `trusted_authserv_ids`, the topmost `Authentication-Results` header is believed whoever wrote it, so a sender can forge one unless your server always adds its own above. Name your server to have every other one ignored. The server must also remove incoming headers that carry its own name (RFC 8601, section 5).

To build a reusable [`TrustContext`] from an archive of Sent `.eml` messages once and evaluate thousands of incoming messages in parallel:

```rust
use mail_model::{AssumedAuth, TrustContext, score_eml_with_context};

let mut trust = TrustContext::new();
trust.add_sent_eml(sent_eml_bytes);
trust.add_trusted_sender("partner.org"); // freemail domains like gmail.com are ignored as domain wildcards

let verdict = score_eml_with_context(raw_eml_bytes, AssumedAuth::None, &trust, None, None);
```

### 3. Zero-Copy Evaluation & Custom `CorrespondentOracle`

Mail clients and high-throughput SMTP milters that already hold decoded message buffers and indexed contact graphs can call `evaluate` directly without allocating owned copies:

```rust
use mail_model::{
    AttachmentMeta, CorrespondentOracle, EmptyOracle, GuardMessage, MessageSource, TransportAuth,
    evaluate,
};

let msg = GuardMessage {
    subject: "200 free spins waiting",
    from: "Lucky Club <vip@spin-palace.example>",
    raw_html: Some(
        r#"<p>Deposit $10 and claim a 500% casino bonus plus 200 free spins!</p>
           <p><a href="https://spin-palace.example/play">PLAY NOW</a></p>"#,
    ),
    attachments: &[AttachmentMeta {
        filename: "promo.png",
        content_type: "image/png",
        size: 4_096,
        is_inline_cid: true,
        is_cloud_link: false,
    }],
    auth: TransportAuth {
        source: MessageSource::SmtpInbound,
        dmarc_pass: Some(true),
        author_pass: Some(true),
        ..TransportAuth::default()
    },
    ..GuardMessage::default()
};

let verdict = evaluate(&msg, &EmptyOracle, None, None);
assert!(verdict.spam.flagged);
```

Implement [`CorrespondentOracle`] (`is_trusted_contact`, `is_previous_correspondent`, `find_lookalike_correspondent_domain`, `addresses_of_person`) over your own contact index for $O(1)$ lookups.

### 4. Single-Pass HTML Sanitizer (`sanitize_html` & `html::read_html`)

`mailmodel` sanitizes untrusted email HTML and extracts visible text, decoded links, form targets, and hidden-element byte counts in a single linear pass (no DOM recursion blowups; `200 KiB` deeply nested HTML runs in ~1.4 ms):

```rust
use mail_model::sanitize_html;

let page = sanitize_html(
    r#"<div onclick="evil()"><span style="display:none">hidden preheader</span><p>Hello <a href="https://example.org">world</a></p><img src="https://tracker.example/open.gif"></div>"#,
    /* allow_remote_images */ false,
);
assert!(!page.html.contains("onclick"));
assert!(!page.html.contains("hidden preheader"));
assert_eq!(page.blocked_remote_images, 1);
assert_eq!(page.facts.visible_text, "Hello world");
```

For inline `cid:` raster images, call `mail_model::html::read_html(raw_html, allow_remote_images_fn, resolve_cid_fn)` directly.

### Repeated scoring

Build a `TrustContext` once with `TrustContext::from_lists` and reuse
`context.score(&input)` or `score_eml_with_context` for each message.
The context supplies the lists for that call. For categories alone use
`classify_category` or `classify_category_eml_with_context`.
`html::extract_facts` and `html::visible_text` use the same reader as
`sanitize_html` without constructing the rendered markup.

### 5. Multi-Device CRDT Online Learner & AI Agent Redaction

Explicit votes and undo markers have priority over passive approvals. The
first 256 retained entries give per-message overrides. The remaining entries
contribute a bounded prefix of the original keys. Once a vote leaves the
window, it no longer contributes to the derived counts. Legacy aggregate
counts are preserved separately. JSON identifiers use decimal strings and
the decoder also accepts exact numeric IDs from v0.2.0. Call `validate()`
before installing an imported snapshot.

`MailGuardStateV1` retains up to 1,024 feedback records and salted 64-bit feature counters (`derive_guard_salt`) in a bounded, `Zeroize`-capable structure whose `merge_crdt` operation is **commutative and idempotent** across offline devices:

```rust
use mail_model::{
    FeedbackLabel, MailGuardStateV1, MessageInput, derive_guard_salt, extract_message,
    extract_online_sketch, score_with_state,
};

let salt = derive_guard_salt(b"per-mailbox-secret-seed");
let mut state = MailGuardStateV1::default();

let offer = MessageInput {
    subject: "Guest post backlinks".into(),
    from: "Promo <sales@rank-boost.example>".into(),
    text: "We place guest posts and raise your domain rating.".into(),
    ..MessageInput::default()
};

// Apply user feedback ("spam", "not_spam", "allowed", or `None` to undo a prior vote)
offer.with_guard_message(|gm| {
    let sketch = extract_online_sketch(&salt, &extract_message(gm));
    state.apply_feedback(&salt, "msg-001", /* now_days */ 20_818, Some(FeedbackLabel::NotSpam), &sketch);
});

let verdict = score_with_state(&offer, &state, &salt, Some("msg-002"));
assert!(!verdict.spam.flagged);

// Safe prose-free summary for sandboxed AI / MCP tools (strips all human text & parameters)
let safe_for_agent = verdict.redacted_for_agent();
assert!(!safe_for_agent.spam_flagged);
```

---

## Modules

- `types`: `GuardMessage`, `TransportAuth`, `MessageSource`, `AttachmentMeta`, `CorrespondentOracle`, `GuardVerdict`, `PhishingAssessment`, `SpamAssessment`, `CategoryAssessment`, `MailCategory`, `GuardReason`, `GuardReasonCode`, `RiskLevel`, `FeedbackLabel`, `RedactedAgentGuard`.
- `sdk`: `MessageInput`, `OwnedAttachment`, `TrustContext`, `score`, `score_with_state`, `classify_category`, `sanitize_html`.
- `eml` *(feature `eml`)*: `parse_eml`, `score_eml`, `score_eml_with_context`, `extract_transport_auth`, `extract_takeout_category_label`, `receiving_hop_reputation`, `each_message`, `SampleVerdict`, `changes`.
- `policy`: Three-track evaluation pipeline (`evaluate`, `extract_message`, `is_domain_self_consistent_transactional`).
- `prior`: `DMG6` (**dMsg Mail Guard**, generation 6 — originated in the local zero-network protection engine of [dMsg](https://dmsg.net/)) two-head `262,560`-byte heterogeneous 4-bit + 2-bit packed LUT model (`229,376` 4+4-bit core unigram/affix/URL-path/bigram/Top-8 witness-pair slots + `65,536` 2+2-bit orthogonal `h2` collision-canceler and 1-skip syntactic bigram slots = `294,912` dual-head slots + `2 × 32` dense weights + 28-word lead excess + 24-word burst excess).
- `category`: `MMC3` (**MailModel Category**, generation 3) 6-way Gmail-style inbox categorization (`Primary`, `Purchases`, `Social`, `Updates`, `Forums`, `Promotions`) combining RFC 2369/2919/3834 protocol invariants, multilingual grammars, and a `49,272`-byte 6-class 4-bit Softmax Discrete-CD residual table.
- `rules`, `links`, `skeleton`, `text`, `identity`: Deterministic phishing & BEC detectors, Proofpoint/SafeLinks/SES URL unwrapping, UTS #39 confusable domain skeleton (`DomainLook`), and multilingual evasion normalizer.
- `html`: Single-pass HTML5 allowlist sanitizer (`read_html`, `MailHtml`, `HtmlFacts`).
- `online`: Salted CRDT per-mailbox spam learner and dedicated privacy-alias profile (`MailGuardStateV1`).

## License

Apache License 2.0.
