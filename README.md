# mailmodel

[中文文档](README.zh-CN.md)

**`mailmodel`** is a compact, zero-network statistical and heuristic email security, anti-phishing, BEC lookalike, HTML sanitization, personalized spam, and **6-way Gmail-style inbox categorization** model implemented in pure Rust, with byte-for-byte identical **Rust**, **TypeScript / WebAssembly**, and **Python** packages.

- **Tiny & fast**: Embedded `DMG5` dual-head 4-bit spam model (**256.4 KiB**, `spam_words.bin`, `262,144` packed dual-head 4-bit slots) + `MMC2` 6-class category model (**48.1 KiB**, `category_words.bin`, `16,384` 6-class 4-bit slots) total **~304.5 KiB**—holding only hashed LUT indices and calibration floats, with zero plaintext words or addresses. Median evaluation latency is **~0.2–0.6 ms** per email (MIME parsing + HTML sanitization + phishing + spam + 6-way inbox category included).
- **Zero network calls & zero runtime dependencies**: Works offline inside desktop/mobile mail clients, SMTP milters, Cloudflare Email Workers, browsers, FastAPI backends, and AI mail-agent sandboxes.
- **Three-track architecture (unlike single-probability spam filters)**:
  - **Track 1 (`phishing`)**: Deterministic high-precision detection for deceptive anchor mismatches (unwrapping Proofpoint, Safe Links, AWS SES `/L0/`, and redirect chains), UTS #39 confusable & BEC cousin domains (`acme-billing.com` vs `acme.com`), brand & mail-provider impersonation, cloud-storage phishing pages, password-locked archive lures, zero-link inline QR 2FA phishing ("quishing"), embedded HTML forms, and risky double-extension attachments.
  - **Track 2 (`spam`)**: `DMG5` dual-head 4-bit statistical model (`180,224` unigrams + `49,152` adjacent bigrams + `32,768` Top-8 cross-paragraph witness pairs + `32` collision-free document-level dense structural weights + 28-word opening lead-paragraph excess + 24-word sliding-window burst excess, refined via anchored asymmetric-FP discrete coordinate descent), **domain-self-consistent transactional guardrails** (protecting legitimate verification codes, receipts, and e-invoices from unknown startups), and an optional **CRDT per-mailbox online learner** (`OnlineLearner`).
  - **Track 3 (`category`)**: Six-way Gmail-style inbox categorization (`primary`, `purchases`, `social`, `updates`, `forums`, `promotions`) combining RFC 2369/2919/3834 protocol invariants (`List-Post: <mailto:...>`, `List-Id`, `List-Unsubscribe`, `Auto-Submitted`), sender/domain taxonomy, multilingual structural grammars, and the `MMC2` 6-class residual word/bigram model.
- **Secure by default & AI-agent ready**: Unverified `From:` headers never receive built-in brand trust; `score_eml` parses topmost RFC 5322 `Authentication-Results` and external `Received` hops directly (name your own server in `trusted_authserv_ids` to ignore forged ones); single-pass HTML sanitization strips hidden prompt-injection / preview text and scripts.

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

# Build both model candidates twice and check byte-for-byte reproducibility.
cargo build --profile fast -p mailmodel-cli
python3 scripts/train_public.py /path/to/public-corpora /tmp/mailmodel-candidates
cmp /tmp/mailmodel-candidates/spam_words.bin crates/mailmodel/src/spam_words.bin
cmp /tmp/mailmodel-candidates/category_words.bin crates/mailmodel/src/category_words.bin
```

Use a fresh output directory. The script supplies the exact source order and weights.
The corpus root needs the five Apache mboxes in `apache/`, decoded archives under
`extracted/{spamassassin,untroubled}/`, and multilingual templates under `rendered/`.
Training uses the public inputs listed below. Private exports stay local to
`eval` and `eval-category`. The SDK and `score` default to `none` for missing
authentication. Archive evaluations default to `pass`. Use `--auth none` to
measure the SDK default and omit `--sent` to measure a cold mailbox.

### Public Training Sources (`spam_words.bin` & `category_words.bin`)

`crates/mailmodel/src/spam_words.bin` (`262,560` bytes, `DMG5`) and `crates/mailmodel/src/category_words.bin` (`49,272` bytes, `MMC2`) are trained exclusively on public and permissively licensed corpora (byte-for-byte deterministic across runs):

- **Public mailing lists & corpora**: Apache Software Foundation public mailing-list archives (`announce`, `airflow-dev`, `flink-issues`, `superset-notifications`, `tomcat-users`), SpamAssassin Public Corpus (`easy_ham`, `easy_ham_2`, `hard_ham`), and Bruce Guenter's Untroubled public spam archive (`2024` through `2026-09`).
- **Permissive multilingual transactional & newsletter templates**: Keycloak (Apache-2.0), Gitea (MIT, 27 locales), Shopware (MIT, 41 e-commerce suites), and Ghost (MIT, 63 newsletter/member locales).
- The [original synthetic category corpus](training/category/README.md) contributes 50 public Apache-2.0 examples. Shopware and Ghost templates are labeled by purpose. MMC2 fits confidence temperatures on predictions from three source-grouped folds, then refits the classification weights on all 11,867 examples.
- DMG5 uses 54,697 public examples. It adds four-letter prefix and suffix features and counts each hashed witness pair once per document. The two embedded tables retain their original sizes.

### Evaluation on v0.2.1

Discourse and Mastodon templates and the October–December 2026 Untroubled archive are excluded from training. These are regression benchmarks used to compare candidates. A fresh time split will be needed to estimate future performance.

| Missing authentication | Public spam caught | Public spam folded | Public ham folded |
| --- | ---: | ---: | ---: |
| `none` | 2,283 / 2,621 | 2,189 / 2,621 | 0 / 3,494 |
| `pass` | 2,227 / 2,621 | 2,114 / 2,621 | 0 / 3,494 |

Caught means a warning or spam fold. One public ham message received a warning in each configuration. The 41 repository ham fixtures have zero warnings or folds. In a separate local archive evaluation, the six-class accuracy was 70.71% and macro-F1 was 66.73% with sent history. Results depend on the mailbox and its labels.

### Batch scoring and online state

Reuse Rust `TrustContext`, TypeScript `Scorer`, or Python `Scorer` for long contact lists. The language bindings keep a Rust session per instance. Close it when finished. For bulk feedback, `recordFeedback` and `record_feedback` skip the snapshot export.

JSON state now encodes 64-bit IDs as decimal strings. Exact legacy integer snapshots can still be imported. JavaScript numbers already rounded by an older SDK cannot be recovered. Upgrade all replicas before writing new snapshots. The journal retains up to 1,024 votes per reset epoch, prioritizing explicit decisions over passive delivery. The most recent 256 supply direct message overrides. Older retained votes carry fewer feature keys. Legacy totals predating the journal are preserved as a separate base. Use an independent, stable seed for each mailbox.

---

## Development

```bash
make build   # Build WASM + native FFI library + TypeScript dist
make test    # Run consistency checks + Rust + TypeScript + Python 76-fixture conformance tests
make lint    # Run rustfmt, clippy (-D warnings), and manifest consistency checks
python3 scripts/bench_sdk.py   # Local SDK timings on synthetic mail after make build
```

## License

Apache License 2.0. See [LICENSE](LICENSE).
