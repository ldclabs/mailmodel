# mailmodel Engineering Guide

`mailmodel` is a vendor-neutral, zero-network statistical and heuristic email security, anti-phishing, BEC lookalike, HTML sanitization, CRDT online spam classification, and 6-way Gmail-style inbox categorization engine written in Rust, with single-source-of-truth bindings for TypeScript/WebAssembly (`packages/mailmodel`) and Python (`python/mailmodel`).

## Architecture & Repository Layout

- `crates/mailmodel`: Core Rust library (`mail_model`), containing:
  - `prior.rs` + `spam_words.bin` (~256.4 KiB `DMG6` two-head heterogeneous 4-bit + 2-bit quantized model: `229,376` 4+4-bit Tier-1 slots covering `163,840` lexical/affix/URL-path unigrams, `40,960` adjacent bigrams, and `24,576` Top-8 cross-paragraph witness-pair slots + `65,536` 2+2-bit Tier-2 slots covering `32,768` orthogonal second-hash collision-cancellation unigrams and `32,768` 1-skip syntactic bigrams = `294,912` dual-head slots + `2 × 32` collision-free document-level dense weights + 28-word lead excess + 24-word sliding-window burst excess).
  - `category.rs` + `category_words.bin` (~48.1 KiB `MMC3` 6-way Gmail-style inbox category model: `Primary`, `Purchases`, `Social`, `Updates`, `Forums`, `Promotions`, trained with exact multi-campaign gating, data-adapted 16-level `asinh` Lloyd-Max unit codebook, and 6-class Softmax Discrete Coordinate Descent).
  - `rules.rs`, `links.rs`, `skeleton.rs`, `text.rs`, `identity.rs`: Deterministic anti-phishing, UTS #39 confusable domain skeleton, rewritten tracking-URL unwrapping, password-locked archive and QR-code 2FA lure checks, and multilingual evasion normalization.
  - `html.rs`: Single-pass HTML5 sanitizer and visible-text / hidden-element extractor.
  - `policy.rs`: Three-track policy (`PhishingAssessment` + `SpamAssessment` + `CategoryAssessment`) and domain-self-consistent transactional guardrail (`is_domain_self_consistent_transactional`).
  - `online.rs`: Bounded, zeroizable, commutative & idempotent CRDT per-mailbox online spam learner and dedicated privacy-alias profile (`MailGuardStateV1`).
  - `sdk.rs` & `eml.rs`: Owned high-level `MessageInput`, `TrustContext`, RFC 5322 `.eml` / `.mbox` parser, and `Authentication-Results` / `Received` hop extractor.
- `crates/mailmodel-ffi`: Universal C-ABI / `wasm32-unknown-unknown` `cdylib` powering both TypeScript (`WebAssembly.instantiate`) and Python (`ctypes`, automatic GIL release).
- `crates/mailmodel-cli`: `mailmodel` CLI (`score`, `eval`, `eval-category`, `train`, `train-category`).
- `packages/mailmodel`: Zero-dependency ESM TypeScript/JavaScript package (`mailmodel`).
- `python/mailmodel`: Zero-dependency Python 3.10+ package (`mailmodel-sdk`, imported as `mailmodel`).
- `tests/fixtures`: 76 public `.eml` conformance fixtures (`ham`, `spam`, `phish`, `sent`) and `verdicts.jsonl` verified identically across Rust, TypeScript, and Python.

## Core Principles

1. **Single Source of Truth**: Never duplicate scoring heuristics in TypeScript or Python. All three SDKs must execute the compiled Rust core and pass `tests/fixtures/verdicts.jsonl` identically.
2. **Strict Public Training Hygiene**: `crates/mailmodel/src/spam_words.bin` and `crates/mailmodel/src/category_words.bin` must be trained exclusively on documented public and permissive corpora (`mailmodel train` / `mailmodel train-category`), and repeat runs must match byte for byte (`cmp`). Private mailboxes may only be used locally via `mailmodel eval` / `mailmodel eval-category` to measure false-positive and recall rates; never commit private addresses, domains, paths, or message text.
3. **Secure by Default**: Unverified messages (`sender_verified: None` / `default_auth: "none"`) must never inherit built-in brand trust or domain-self-consistent exemptions. Domain-wide entries in `trusted_senders` must continue to ignore public freemail providers.
4. **Wanted-Mail Guardrail**: Any model or threshold iteration (`DMG4`+) must keep false folds on real wanted mail strictly below `< 0.20%` (both with and without prior sent-mail history) and zero false alarms on `tests/fixtures/ham`.

## Verification Before Commit

Run `make lint && make test` from the repository root:

- `cargo fmt --all -- --check`
- `cargo clippy --all-targets --all-features -- -D warnings`
- `cargo check -p mail_model --no-default-features`
- `cargo test --workspace --all-features`
- `pnpm -r build && pnpm -r test`
- `python3 -m unittest discover -s python/mailmodel/tests -v`
- `python3 scripts/check_consistency.py`
