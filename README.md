# mailmodel

[中文文档](README.zh-CN.md)

**`mailmodel`** is a compact, zero-network statistical and heuristic email security, anti-phishing, BEC lookalike, HTML sanitization, personalized spam, and **6-way Gmail-style inbox categorization** model implemented in pure Rust, with byte-for-byte identical **Rust**, **TypeScript / WebAssembly**, and **Python** packages.

- **Tiny & fast**: Embedded `DMG6` dual-head heterogeneous 4-bit + 2-bit spam model (**256.4 KiB**, `spam_words.bin`, **`294,912` packed dual-head slots**) + `MMC3` 6-class category model (**48.1 KiB**, `category_words.bin`, `16,384 × 6` 4-bit class nibbles) total **~304.5 KiB**—holding only hashed LUT indices and calibration floats, with zero plaintext words or addresses. Median evaluation latency is **~0.11–0.35 ms** per email (MIME parsing + HTML sanitization + phishing + spam + 6-way inbox category included).
- **Zero network calls & zero runtime dependencies**: Works offline inside desktop/mobile mail clients, SMTP milters, Cloudflare Email Workers, browsers, FastAPI backends, and AI mail-agent sandboxes.
- **Three-track architecture (unlike single-probability spam filters)**:
  - **Track 1 (`phishing`)**: Deterministic high-precision detection for deceptive anchor mismatches (unwrapping Proofpoint, Safe Links, AWS SES `/L0/`, and redirect chains), UTS #39 confusable & BEC cousin domains (`acme-billing.com` vs `acme.com`), brand & mail-provider impersonation, cloud-storage phishing pages, password-locked archive lures, zero-link inline QR 2FA phishing ("quishing"), embedded HTML forms, and risky double-extension attachments.
  - **Track 2 (`spam`)**: `DMG6` dual-head statistical model (`229,376` 4+4-bit core unigram/affix/URL-path, adjacent-bigram, and Top-8 cross-paragraph witness-pair slots + `65,536` 2+2-bit orthogonal second-hash collision-canceler and 1-skip syntactic bigram slots + `32` collision-free document-level dense structural weights + 28-word opening lead-paragraph excess + 24-word sliding-window burst excess, optimized directly on quantized codes via asymmetric-FP discrete coordinate descent), **domain-self-consistent transactional guardrails** (protecting legitimate verification codes, receipts, and e-invoices from unknown startups), and an optional **CRDT per-mailbox online learner** (`OnlineLearner`).
  - **Track 3 (`category`)**: Six-way Gmail-style inbox categorization (`primary`, `purchases`, `social`, `updates`, `forums`, `promotions`) combining RFC 2369/2919/3834 protocol invariants (`List-Post: <mailto:...>`, `List-Id`, `List-Unsubscribe`, `Auto-Submitted`), sender/domain taxonomy, multilingual structural grammars, and the `MMC3` 6-class Softmax Discrete-CD residual table.
- **Secure by default & AI-agent ready**: Unverified `From:` headers never receive built-in brand trust; `score_eml` parses topmost RFC 5322 `Authentication-Results` and external `Received` hops directly (name your own server in `trusted_authserv_ids` to ignore forged ones); single-pass HTML sanitization strips hidden prompt-injection / preview text and scripts.

---

## How a ~304.5 KiB Zero-Vocabulary Model Works

`mailmodel` does not ship an embedding network, an ONNX runtime, or a multi-megabyte plaintext dictionary. Instead, it treats quantized lookup tables (`LUTs`) and discrete code indices as the native hypothesis space—combining domain-specific protocol invariants with discrete coordinate optimization directly over packed 4-bit and 2-bit codes.

### Weight-Table Naming & Heritage (`DMG` and `MMC`)

Each embedded binary table begins with a 4-byte magic tag identifying its lineage and binary format generation:

- **`DMG` (`DMG6`, `262,560` bytes / `256.4 KiB`) — dMsg Mail Guard**: Originated as the local, zero-network mail protection engine inside **[dMsg](https://dmsg.net/)**, an end-to-end encrypted messaging and email client where mail must be inspected strictly on-device without leaking metadata or message content to cloud classifiers. The trailing digit (`6`) denotes the binary weight-table format generation.
- **`MMC` (`MMC3`, `49,272` bytes / `48.1 KiB`) — MailModel Category**: Introduced after `mailmodel` spun out as a standalone open-source project to denote the 6-way Gmail-style inbox categorization binary table format generation (`3`).

### Core Algorithmic Design

1. **Heterogeneous Bit-Width Feature Allocation & Zero-Vocabulary Hashing (`DMG6`)**
   Storing a plaintext vocabulary across 60+ languages bloats binary size, leaks training tokens, and breaks on unseen inflections. `DMG6` hashes features into a fixed `262,144`-byte payload (`416`-byte header) and allocates bit precision by feature leverage:
   - **Tier 1 (`229,376` dual-head 4+4-bit slots, `1` byte/slot)**: High-dynamic-range core lexical unigrams (`163,840` slots covering subject `s:`, body `b:`, 4-character morphological prefixes/suffixes `pre:`/`suf:`, sender display-name tokens `fn:`, local-part roles `loc:`, and URL path tokens `up:`), adjacent bigrams (`40,960` slots), and long-range witness pairs (`24,576` slots). Each head fits its own 16-level (`0` + `5` negative + `10` positive) `(1 + w^2)`-weighted `asinh` Lloyd-Max codebook, preserving deep negative protective ham shields (down to `-6.7`) alongside fine near-zero steps.
   - **Tier 2 (`65,536` dual-head 2+2-bit slots, `2` dual-head slots/byte in `32,768` bytes)**: Expands total dual-head capacity to **`294,912` slots** at zero byte cost—splitting into `32,768` **orthogonal second-hash (`h2`) collision-cancellation slots** and `32,768` **1-skip syntactic bigram slots** `(w[t], w[t+2])` that capture verb–object and modifier–noun spam frames (e.g., `"verify [your] account"`, `"claim [500%] bonus"`) across intervening words.

2. **Direct Discrete Coordinate Descent on Quantized Codes (Collision & Rounding Cancellation)**
   Training float32 weights and rounding afterward accumulates quantization error when 50–200 hashed slots sum inside one email, and cannot recover when a spam token hashes into the same slot as a wanted-mail token.
   - After exact 64-bit multi-campaign eligibility gating (requiring features to span multiple distinct sender domains and normalized subjects before entering the hash space) and continuous AdaGrad anchor fitting, `mailmodel` runs Gauss-Seidel **Discrete Coordinate Descent** over a CSR inverted index **directly on the discrete 4-bit and 2-bit table codes**.
   - `DMG6` optimizes an **asymmetric false-positive objective** (`4.2×` tail penalty on wanted mail above logit `-1.8`) anchored to continuous log-odds. Crucially, the `32,768` orthogonal `h2` 2-bit slots start strictly at `0` under an L2 zero-prior and flip *only* when a discrete correction (`[-0.345, +0.15, +0.345]`) provably cancels a Tier-1 hash collision or 4-bit rounding residual.
   - `MMC3` filters exact 64-bit multi-sender features (`>= 4` docs across `>= 2` domains and `>= 2` subjects, cutting 16K-slot hash occupancy noise down to `75.3%`), fits a data-adapted 16-level `asinh` unit codebook with per-class dynamic scales, and refines all `16,384 × 6` class nibbles via **6-Class Softmax Discrete Coordinate Descent**, followed by 3-fold source-grouped temperature calibration.

3. **Dual-Head Confuser Specialization & Log-Odds Residual Phrase Geometry**
   Single-head linear/Bayesian spam filters frequently false-fold legitimate newsletters because marketing subscriptions share `"unsubscribe"`, `"view in browser"`, CTA buttons, and tracking links with commercial spam.
   - Every byte of `DMG6` stores two specialized heads: **Head 0 (`general`)** separates spam from all wanted mail, while **Head 1 (`bulk`)** up-weights bulk/mailing-list wanted mail (`3.6×`) to separate snowshoe/affiliate spam carrying `List-Unsubscribe` from legitimate subscriptions.
   - Stage-B interactions—adjacent bigrams, 1-skip syntactic bigrams, and **Top-8 Cross-Paragraph Witness Pairs** (`C(8, 2) = 28` pairs connecting the 8 highest-leverage unigram witnesses anywhere in the message, counted once per document)—are fitted strictly in **log-odds residual space** over frozen Stage-A quantized unigram scores, so phrase slots encode only non-additive surprise.

4. **Anti-Padding Positional Pooling & 32 Collision-Free Dense Structural Bits**
   To defeat "benign padding / hash-busting" (appending paragraphs of news or legal prose after a short scam pitch), `DMG6` combines sublinear length normalization (`1 / sqrt(max(N, 10))`) with **28-word opening lead-paragraph excess**, **24-word sliding-window burst pooling** (deduplicating repeated words per window), and **32 collision-free float32 structural features** (link-to-text density, image-only HTML shells, freemail `Reply-To` divergence, external `Received` missing-`PTR` / suspect-`HELO` telemetry, ALL-CAPS subject ratios), jointly recalibrated in Stage C against the finalized quantized tables.

5. **Single-Pass HTML5 Sanitizer Coupling, Transactional Guardrails & Salted CRDT Personalization**
   - Statistical features are extracted exclusively from the visible prose and unwrapped URLs produced by `mailmodel`'s linear-time HTML5 sanitizer—stripping `display:none`, `font-size:0`, `opacity:0`, zero-sized hidden blocks, HTML-comment word splits, and Proofpoint/SafeLinks/SES redirect wrappers in one pass.
   - Authenticated (`sender_verified = true`) first-party transactional emails whose links and `Reply-To` stay self-consistent on the sender's registrable domain are shielded from statistical false folds without blinding deterministic phishing checks.
   - Optional per-mailbox `OnlineLearner` state (`MailGuardStateV1`) uses a **salted 64-bit convergent CRDT vote journal** (up to 1,024 votes per epoch, commutative & idempotent `merge_crdt`, zero plaintext storage).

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

`crates/mailmodel/src/spam_words.bin` (`262,560` bytes, `DMG6`) and `crates/mailmodel/src/category_words.bin` (`49,272` bytes, `MMC3`) are trained exclusively on public and permissively licensed corpora (byte-for-byte deterministic across runs):

- **Public mailing lists & corpora**: Apache Software Foundation public mailing-list archives (`announce`, `airflow-dev`, `flink-issues`, `superset-notifications`, `tomcat-users`), SpamAssassin Public Corpus (`easy_ham`, `easy_ham_2`, `hard_ham`), and Bruce Guenter's Untroubled public spam archive (`2024` through `2026-09`).
- **Permissive multilingual transactional & newsletter templates**: Keycloak (Apache-2.0), Gitea (MIT, 27 locales), Shopware (MIT, 41 e-commerce suites), and Ghost (MIT, 63 newsletter/member locales).
- The [original synthetic category corpus](training/category/README.md) contributes 50 public Apache-2.0 examples. Shopware and Ghost templates are labeled by purpose, while automated issue/commit mirrors and unheadered legacy marketing HTML are filtered out of `Forums` and `Primary` supervision. `MMC3` fits per-class confidence temperatures on predictions from three source-grouped folds, then refits the quantized 6-class weights via Softmax Discrete Coordinate Descent on all `11,738` clean examples.
- `DMG6` trains on `54,697` public examples across `294,912` heterogeneous 4-bit + 2-bit dual-head slots (`229,376` 4+4-bit core lexical/affix/URL-path, adjacent-bigram, and deduplicated Top-8 witness-pair slots + `65,536` 2+2-bit orthogonal second-hash collision-canceler and 1-skip syntactic bigram slots). Both embedded tables retain their exact `262,560`-byte and `49,272`-byte sizes.

### Held-Out Benchmark Evaluation (`DMG6` + `MMC3`)

Discourse and Mastodon templates (`3,494` ham messages) and the October–December 2026 Untroubled archive (`2,621` spam messages) are excluded from training and serve as held-out regression benchmarks. A fresh time split will be needed to estimate future performance.

| Missing authentication | Public spam caught | Public spam folded | Public ham folded |
| --- | ---: | ---: | ---: |
| `none` | 2,316 / 2,621 (88.36%) | 2,244 / 2,621 (85.62%) | 0 / 3,494 (0.00%) |
| `pass` | 2,256 / 2,621 (86.07%) | 2,153 / 2,621 (82.14%) | 0 / 3,494 (0.00%) |

Caught means a phishing warning or spam fold. One public ham message received a warning in each configuration (`0` folded). The 41 repository ham fixtures have zero warnings or folds (`10/10` spam folded, `25/25` phishing warned). In a separate local archive evaluation, six-class categorization reached **71.56%** accuracy and **67.77%** macro-F1 with sent history (`95.46%` Forums F1, `91.73%` Social F1), while wanted-mail false folds remained strictly below **0.20%** across both authenticated and unauthenticated configurations. Results depend on the mailbox and its labels.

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
