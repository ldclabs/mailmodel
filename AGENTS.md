# mailmodel Engineering Guide

`mailmodel` is a vendor-neutral, zero-network statistical and heuristic email security, anti-phishing, BEC lookalike, HTML sanitization, and CRDT online spam classification engine written in Rust, with single-source-of-truth bindings for TypeScript/WebAssembly (`packages/mailmodel`) and Python (`python/mailmodel`).

## Architecture & Repository Layout

- `crates/mailmodel`: Core Rust library (`mail_model`), containing:
  - `prior.rs` + `spam_words.bin` (~258.2 KiB `DMG3` two-head quantized model: `98,304` unigram slots + `32,768` residual bigram slots + `2 × 24` collision-free document-level dense weights + 24-word sliding-window burst pooling + dual 256-entry `f32` codebooks).
  - `rules.rs`, `links.rs`, `skeleton.rs`, `text.rs`, `identity.rs`: Deterministic anti-phishing, UTS #39 confusable domain skeleton, rewritten tracking-URL unwrapping, password-locked archive and QR-code 2FA lure checks, and multilingual evasion normalization.
  - `html.rs`: Single-pass HTML5 sanitizer and visible-text / hidden-element extractor.
  - `policy.rs`: Dual-track policy (`PhishingAssessment` + `SpamAssessment`) and domain-self-consistent transactional guardrail (`is_domain_self_consistent_transactional`).
  - `online.rs`: Bounded, zeroizable, commutative & idempotent CRDT per-mailbox online spam learner and dedicated privacy-alias profile (`MailGuardStateV1`).
  - `sdk.rs` & `eml.rs`: Owned high-level `MessageInput`, `TrustContext`, RFC 5322 `.eml` / `.mbox` parser, and `Authentication-Results` / `Received` hop extractor.
- `crates/mailmodel-ffi`: Universal C-ABI / `wasm32-unknown-unknown` `cdylib` powering both TypeScript (`WebAssembly.instantiate`) and Python (`ctypes`, automatic GIL release).
- `crates/mailmodel-cli`: `mailmodel` CLI (`score`, `eval`, `train`).
- `packages/mailmodel`: Zero-dependency ESM TypeScript/JavaScript package (`mailmodel`).
- `python/mailmodel`: Zero-dependency Python 3.10+ package (`mail-model`, imported as `mailmodel`).
- `tests/fixtures`: 76 public `.eml` conformance fixtures (`ham`, `spam`, `phish`, `sent`) and `verdicts.jsonl` verified identically across Rust, TypeScript, and Python.

## Core Principles

1. **Single Source of Truth**: Never duplicate scoring heuristics in TypeScript or Python. All three SDKs must execute the compiled Rust core and pass `tests/fixtures/verdicts.jsonl` identically.
2. **Strict Public Training Hygiene**: `crates/mailmodel/src/spam_words.bin` must be trained exclusively on documented public and permissive corpora (`mailmodel train`), and repeat runs must match byte for byte (`cmp`). Private mailboxes may only be used locally via `mailmodel eval` to measure false-positive and recall rates; never commit private addresses, domains, paths, or message text.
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
