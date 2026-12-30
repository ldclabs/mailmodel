# mailmodel

[中文文档](README.zh-CN.md)

**`mailmodel`** is a compact, zero-network statistical and heuristic email security, anti-phishing, BEC lookalike, HTML sanitization, personalized spam, and **6-way Gmail-style inbox categorization** model implemented in pure Rust, with byte-for-byte identical **Rust**, **TypeScript / WebAssembly**, and **Python** packages.

- **Tiny & fast**: Embedded `DMG4` dual-head 4-bit spam model (**256.4 KiB**, `spam_words.bin`, `262,144` packed dual-head 4-bit slots) + `MMC1` 6-class category model (**48.1 KiB**, `category_words.bin`, `16,384` 6-class 4-bit slots) total **~304.5 KiB**—holding only hashed LUT indices and calibration floats, with zero plaintext words or addresses. Median evaluation latency is **~0.2–0.6 ms** per email (MIME parsing + HTML sanitization + phishing + spam + 6-way inbox category included).
- **Zero network calls & zero runtime dependencies**: Works offline inside desktop/mobile mail clients, SMTP milters, Cloudflare Email Workers, browsers, FastAPI backends, and AI mail-agent sandboxes.
- **Three-track architecture (unlike single-probability spam filters)**:
  - **Track 1 (`phishing`)**: Deterministic high-precision detection for deceptive anchor mismatches (unwrapping Proofpoint, Safe Links, AWS SES `/L0/`, and redirect chains), UTS #39 confusable & BEC cousin domains (`acme-billing.com` vs `acme.com`), brand & mail-provider impersonation, cloud-storage phishing pages, password-locked archive lures, zero-link inline QR 2FA phishing ("quishing"), embedded HTML forms, and risky double-extension attachments.
  - **Track 2 (`spam`)**: `DMG4` dual-head 4-bit statistical model (`180,224` unigrams + `49,152` adjacent bigrams + `32,768` Top-8 cross-paragraph witness pairs + `32` collision-free document-level dense structural weights + 28-word opening lead-paragraph excess + 24-word sliding-window burst excess, refined via anchored asymmetric-FP discrete coordinate descent), **domain-self-consistent transactional guardrails** (protecting legitimate verification codes, receipts, and e-invoices from unknown startups), and an optional **CRDT per-mailbox online learner** (`OnlineLearner`).
  - **Track 3 (`category`)**: Six-way Gmail-style inbox categorization (`primary`, `purchases`, `social`, `updates`, `forums`, `promotions`) combining RFC 2369/2919/3834 protocol invariants (`List-Post: <mailto:...>`, `List-Id`, `List-Unsubscribe`, `Auto-Submitted`), sender/domain taxonomy, multilingual structural grammars, and the `MMC1` 6-class residual word/bigram model.
- **Secure by default & AI-agent ready**: Unverified `From:` headers never receive built-in brand trust; `score_eml` parses topmost RFC 5322 `Authentication-Results` and external `Received` hops directly; single-pass HTML sanitization strips hidden prompt-injection / preview text and scripts.

---

## Quick Start

### TypeScript / JavaScript (Node 20+, Cloudflare Workers, Deno, Bun, Browser)

```bash
npm install mailmodel
```

```ts
import { score, scoreEml, sanitizeHtml, OnlineLearner, init } from "mailmodel";
// In Cloudflare Workers / Browsers, initialize WASM once:
// import wasmModule from "mailmodel/wasm";
// await init(wasmModule);

// 1. Score structured message fields
const verdict = score({
  subject: "Urgent: your account has been suspended",
  from: "PayPal Support <service@secure-update-center.top>",
  html: '<a href="http://192.0.2.7/login">https://www.paypal.com/signin</a>',
  attachments: [{ filename: "invoice.pdf.exe", contentType: "application/octet-stream" }],
  senderVerified: false, // pass true only when your MX verified aligned DMARC/DKIM/SPF
  trustedSenders: ["friend@example.com", "mybank.com"],
  knownCorrespondents: ["Alice Chen <alice@partner.org>"],
});

if (verdict.phishing.level === "high" || verdict.phishing.level === "medium") {
  console.log("Phishing warning:", verdict.phishing.score, verdict.phishing.reasons);
}
if (verdict.spam.flagged) {
  console.log("Suspected spam:", verdict.spam.probability_bps, verdict.spam.reasons);
}
console.log("Inbox category:", verdict.category.category, verdict.category.confidence_bps);

// 2. Or score raw RFC 5322 .eml bytes directly (auto-parses Authentication-Results & MIME)
const emlVerdict = scoreEml(rawEmlUint8Array, {
  defaultAuth: "none",
  knownCorrespondents: ["Alice Chen <alice@partner.org>"],
});

// 3. Single-pass HTML sanitization & visible text extraction
const clean = sanitizeHtml(rawHtmlString, /* allowRemoteImages */ false);
```

### Python (Python 3.10+, zero runtime dependencies, automatic GIL release)

```bash
pip install mailmodel-sdk
```

```python
import mailmodel

# 1. Score structured fields
verdict = mailmodel.score(
    subject="Urgent: verify your account",
    from_="PayPal Support <help@quick-panel.top>",
    html='<a href="http://198.51.100.7/login">https://www.paypal.com/signin</a>',
    sender_verified=False,
    trusted_senders=["mybank.com"],
    known_correspondents=["Alice Chen <alice@partner.org>"],
)

if mailmodel.has_phishing_warning(verdict):
    print("Phishing:", verdict["phishing"])
if verdict["spam"]["flagged"]:
    print("Spam:", verdict["spam"])
print("Category:", verdict["category"]["category"], verdict["category"]["confidence_bps"])

# 2. Score raw .eml bytes
with open("message.eml", "rb") as f:
    eml_verdict = mailmodel.score_eml(f.read(), default_auth="none")

# 3. Per-mailbox CRDT online learning (syncable across devices)
learner = mailmodel.OnlineLearner(seed="user-mailbox-secret")
learner.feedback("msg-1", "spam", {"from": "promo@seo-rank.biz", "text": "Buy guest post backlinks"})
```

### Rust

```toml
[dependencies]
mail_model = "0.2"
```

```rust
use mail_model::{EmlOptions, MailCategory, MessageInput, score, score_eml};

let verdict = score(&MessageInput {
    subject: "Your order #1042 has shipped".into(),
    from: "Orders <orders@acme.example>".into(),
    html: Some(r#"<p>Thank you for your order! <a href="https://acme.example/orders/1042">Track package</a></p>"#.into()),
    sender_verified: Some(true),
    ..MessageInput::default()
});
assert!(!verdict.has_phishing_warning());
assert!(!verdict.spam.flagged);
assert_eq!(verdict.category.category, MailCategory::Purchases);

let eml_verdict = score_eml(raw_eml_bytes, &EmlOptions::default());
```

---

## CLI: Inspect, Evaluate & Reproducibly Train Weights

Build and run the `mailmodel` CLI for benchmarking `.eml` / `.mbox` archives and training new model weights:

```bash
# Inspect a single .eml file
cargo run -p mailmodel-cli --profile fast -- score tests/fixtures/phish/brand-in-name.eml

# Run benchmark evaluation over .eml folders or .mbox files
cargo run -p mailmodel-cli --profile fast -- eval \
  --ham tests/fixtures/ham \
  --spam tests/fixtures/spam \
  --phish tests/fixtures/phish \
  --sent tests/fixtures/sent \
  --auth pass

# Reproducibly train crates/mailmodel/src/spam_words.bin (DMG4) from public mail corpora
cargo run -p mailmodel-cli --profile fast -- train \
  --ham /path/to/public-ham-lists --ham /path/to/mit-templates --weight 3 \
  --spam /path/to/public-spam-2024 --spam /path/to/public-spam-2025 \
  --ignore archive_owner_token \
  --out crates/mailmodel/src/spam_words.bin

# Reproducibly train crates/mailmodel/src/category_words.bin (MMC1 6-way inbox categories)
cargo run -p mailmodel-cli --profile fast -- train-category \
  --auto-split-ham /path/to/public-ham \
  --purchases /path/to/mit-shop-templates --weight 4 \
  --updates /path/to/apache-mit-updates --weight 3 \
  --forums /path/to/public-mailing-lists \
  --promotions /path/to/mit-newsletter-templates --weight 2 \
  --out crates/mailmodel/src/category_words.bin
```

### Public Training Sources (`spam_words.bin` & `category_words.bin`)

`crates/mailmodel/src/spam_words.bin` (`262,560` bytes, `DMG4`) and `crates/mailmodel/src/category_words.bin` (`49,272` bytes, `MMC1`) are trained exclusively on public and permissively licensed corpora (byte-for-byte deterministic across runs):

- **Public mailing lists & corpora**: Apache Software Foundation public mailing-list archives (`announce`, `airflow-dev`, `flink-issues`, `superset-notifications`, `tomcat-users`), SpamAssassin Public Corpus (`easy_ham`, `easy_ham_2`, `hard_ham`), and Bruce Guenter's Untroubled public spam archive (`2024` through `2026-09`).
- **Permissive multilingual transactional & newsletter templates**: Keycloak (Apache-2.0), Gitea (MIT, 27 locales), Shopware (MIT, 41 e-commerce suites), and Ghost (MIT, 63 newsletter/member locales).
- **Held-out public evaluation sets**: Discourse (GPL-2.0, held out), Mastodon (AGPL-3.0, held out), and Untroubled `2026-10..12` (`2,621` held-out spam messages: **84.43% caught / 80.43% folded**, `0 / 3,494` held-out ham folded, **0.12%** false-fold rate on a 23,080-message real personal mailbox benchmark, and **91.8% Social F1 / 92.9% Forums F1 / 65.7% 6-class Macro-F1** across 22,593 ground-truth `X-Gmail-Labels` messages without training on private mail).

---

## Development

```bash
make build   # Build WASM + native FFI library + TypeScript dist
make test    # Run consistency checks + Rust + TypeScript + Python 76-fixture conformance tests
make lint    # Run rustfmt, clippy (-D warnings), and manifest consistency checks
```

## License

Apache License 2.0. See [LICENSE](LICENSE).
