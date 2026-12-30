# mailmodel-sdk (`mailmodel`) Python SDK

Zero-dependency Python SDK for **`mailmodel`** — a compact statistical (`DMG6` + `MMC3`) and heuristic email spam, phishing, BEC lookalike, single-pass HTML sanitization, CRDT online learning, and **6-way Gmail-style inbox categorization** engine written in Rust (`DMG` = *dMsg Mail Guard*, originating from [dMsg](https://dmsg.net/)'s local zero-network mail guard; `MMC` = *MailModel Category*).

- **Zero runtime dependencies**: Uses Python's standard-library `ctypes` over the bundled `libmailmodel` native shared library (`py3-none-<platform>` wheel — compatible across **Python 3.10 through 3.15+**, free-threaded Python, and PyPy without CPython C-API version lock-in).
- **Automatic GIL release**: Every native scoring, `.eml` parsing, and HTML sanitization call releases the Python GIL automatically, scaling linearly across multi-threaded FastAPI, Gunicorn, Celery, or `asyncio.to_thread` workers.
- **Fast & offline**: ~0.2–0.6 ms median per message with zero network requests and zero plaintext word lists.

## Installation

```bash
pip install mailmodel-sdk
```

To build and install from a local git checkout (requires a Rust 1.88+ toolchain):

```bash
pip install ./python/mailmodel
```

---

## Quick Start

### 1. Score Structured Message Fields (`mailmodel.score`)

Pass either a dictionary or keyword arguments (`from_` is accepted as an alias for `"from"`).

> **Security note**: When `sender_verified` and `auth` are omitted, `mailmodel` treats the `From:` address as **unverified**, preventing forged headers (`From: noreply@github.com`) from claiming built-in brand trust or transactional exemptions. Set `sender_verified=True` only when your mail server verified aligned DMARC, DKIM, or SPF.

```python
import mailmodel

verdict = mailmodel.score(
    subject="Urgent: verify your account",
    from_="PayPal Support <help@quick-panel.top>",
    reply_to=["support.desk@gmail.com"],
    html='<a href="http://198.51.100.7/login">https://www.paypal.com/signin</a>',
    attachments=[
        {"filename": "invoice.pdf.exe", "content_type": "application/octet-stream", "size": 28672}
    ],
    sender_verified=False,
    trusted_senders=["friend@example.com", "mybank.com"],
    known_correspondents=["Alice Chen <alice@partner.org>"],
)

if mailmodel.has_phishing_warning(verdict):
    print("Phishing warning:", verdict["phishing"]["level"], verdict["phishing"]["reasons"])

if verdict["spam"]["flagged"]:
    print("Suspected spam:", verdict["spam"]["probability_bps"], verdict["spam"].get("reasons", []))

print("Category:", verdict["category"]["category"], verdict["category"]["confidence_bps"])
```

Authenticated first-party transactional emails (verification codes, payment receipts, e-invoices) whose links and `Reply-To` stay on the sender's own domain are automatically protected from statistical false positives:

```python
receipt = mailmodel.score(
    subject="您的电子发票已开具",
    from_="星河科技 <billing@xinghe-tech.example>",
    html='<p>感谢您的购买：<a href="https://xinghe-tech.example/dl/1042">下载电子发票</a></p>',
    sender_verified=True,
)
assert receipt["phishing"]["level"] == "none"
assert not receipt["spam"]["flagged"]
assert receipt["spam"].get("protected_known_or_transactional") is True
```

---

### 2. Score Raw RFC 5322 `.eml` Bytes (`mailmodel.score_eml`)

`score_eml` parses raw `.eml` bytes (or `str`) directly in Rust, handling multipart MIME, legacy encodings (`GBK`, `GB18030`, `Big5`, `ISO-2022-JP`, `Shift_JIS`, `EUC-KR`, `Windows-1251`), topmost `Authentication-Results` DMARC/DKIM/SPF alignment, and external `Received:` hop `PTR`/`HELO` checks:

```python
from pathlib import Path
import mailmodel

raw_bytes = Path("message.eml").read_bytes()

verdict = mailmodel.score_eml(
    raw_bytes,
    default_auth="none",  # "none" (default) | "pass" | "fail" when Authentication-Results is absent
    trusted_senders=["mybank.com"],
    known_correspondents=["Bob Lin <bob@acme.example>"],
    trusted_authserv_ids=["mx.mycompany.example"],  # the name your own receiving server writes
)
```

> **Security note**: Without `trusted_authserv_ids`, the topmost `Authentication-Results` header is believed whoever wrote it, so a sender can forge one unless your server always adds its own above. Name your server to have every other one ignored. The server must also remove incoming headers that carry its own name (RFC 8601, section 5).

---

### 3. Single-Pass HTML Sanitization (`mailmodel.sanitize_html`)

Strips scripts, event handlers, `<form>`, `<meta http-equiv="refresh">`, unsafe URL schemes, and CSS-hidden text (`display:none`, `visibility:hidden`, zero-font/opacity tricks) while extracting clean visible prose:

```python
import mailmodel

clean = mailmodel.sanitize_html(
    '<div onclick="evil()"><span style="display:none">hidden prompt</span>'
    '<p>Hello <a href="https://example.org">world</a></p>'
    '<img src="https://tracker.example/pixel.gif"></div>',
    allow_remote_images=False,
)

print(clean["visible_text"])           # "Hello world"
print(clean["blocked_remote_images"])  # 1
print("onclick" in clean["html"])      # False
```

---

### 4. Per-Mailbox CRDT Online Learning (`mailmodel.OnlineLearner`)

`OnlineLearner` keeps a compact, salted-hash personalized spam state (`to_dict()` -> JSON-serializable `dict`) that supports exact vote undo and commutative, idempotent `merge()` across replicas:

```python
import json
import mailmodel

learner = mailmodel.OnlineLearner(seed="mailbox-secret-salt")

msg = {
    "subject": "SEO guest post backlinks",
    "from": "Promo <sales@rank-booster.example>",
    "text": "We place guest posts and raise your domain rating. Reply for a price list.",
}

# Record user feedback: "spam", "not_spam", "allowed", or None (undo)
learner.feedback("msg-1", "not_spam", msg)

verdict = learner.score(msg, message_id="msg-2")
assert verdict["spam"]["flagged"] is False

# Persist state to JSON / database and restore later
saved_json = json.dumps(learner.to_dict())
restored = mailmodel.OnlineLearner(seed="mailbox-secret-salt", state=json.loads(saved_json))
```

---

## Reuse contact lists and native state

```python
with mailmodel.Scorer(known_correspondents=["sam@example.org"]) as scorer:
    result = scorer.score_eml(raw_bytes)

with mailmodel.OnlineLearner(seed="mailbox-specific-seed") as session:
    session.record_feedback("msg-1", "spam", msg)
    snapshot = session.to_dict()
```

Calls sharing a session are serialized. Independent sessions can run in parallel.
`feedback` returns a detached snapshot. Use `record_feedback` to skip serializing
it on each vote. JSON identifiers are decimal strings. Exact older integer IDs
can be loaded. The journal retains up to 1,024 votes, with explicit decisions
taking priority. Only the most recent 256 provide per-message overrides.
`reset_learned()` preserves the alias profiles and starts a new epoch.

## Return Schema (`GuardVerdict`)

```python
{
    "v": 1,
    "engine_rev": 9,
    "body_evaluated": True,
    "phishing": {
        "level": "none" | "low" | "medium" | "high",
        "score": 0,  # 0..100
        "reasons": [{"code": "link_text_mismatch", "params": ["paypal.com", "evil.example"]}],
    },
    "spam": {
        "level": "none" | "low" | "medium" | "high",
        "probability_bps": 0,  # 0..10000
        "flagged": False,
        "protected_known_or_transactional": True,  # present when True
        "reasons": [{"code": "spam_wording"}],
    },
    "category": {
        "category": "primary" | "purchases" | "social" | "updates" | "forums" | "promotions",
        "confidence_bps": 8450,  # 0..10000
    },
}
```

## License

Apache License 2.0.
