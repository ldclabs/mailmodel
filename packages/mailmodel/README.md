# mailmodel TypeScript / WebAssembly SDK

Zero-dependency TypeScript and JavaScript SDK for **`mailmodel`** — a compact statistical (`DMG6` + `MMC3`) and heuristic email spam, phishing, BEC lookalike, single-pass HTML sanitization, CRDT online learning, and **6-way Gmail-style inbox categorization** engine compiled from Rust to WebAssembly (`DMG` = *dMsg Mail Guard*, originating from [dMsg](https://dmsg.net/)'s local zero-network mail guard; `MMC` = *MailModel Category*).

- **Zero runtime dependencies**: Plain ESM + self-contained `.wasm` binary + full TypeScript `.d.ts` declarations.
- **Universal runtime support**: Runs identically in **Node.js 20+**, **Cloudflare Email Workers**, **Deno**, **Bun**, and **Browsers** (no native C++ addons or `"node:fs"` bundler errors).
- **Sub-millisecond**: ~0.1–0.3 ms median per `.eml` message (RFC 5322 MIME parsing, HTML sanitization, phishing rules, `DMG6` two-head heterogeneous 4-bit + 2-bit spam scoring, and `MMC3` 6-way inbox categorization included).

## Installation

```bash
npm install mailmodel
# or
pnpm add mailmodel
```

---

## Runtime Initialization

- **Node.js 20+, Bun, Deno**: No setup needed. `mailmodel.wasm` is loaded lazily and synchronously on the first call to `score()`, `scoreEml()`, `sanitizeHtml()`, or `OnlineLearner`.
- **Cloudflare Workers & Browsers**: Initialize the WebAssembly module once at startup using `init()` (or `initSync()`):

```ts
import { init, scoreEml } from "mailmodel";
import wasmModule from "mailmodel/wasm";

// Cloudflare Email Worker example:
export default {
  async email(message: ForwardableEmailMessage) {
    await init(wasmModule); // idempotent; subsequent calls return immediately
    const raw = new Uint8Array(await new Response(message.raw).arrayBuffer());
    const verdict = scoreEml(raw, { defaultAuth: "none" });

    if (verdict.phishing.level === "high") {
      message.setReject("Rejected high-confidence phishing message");
    }
  },
};
```

In a browser bundler (Vite, Next.js, Webpack), you can also pass a URL or `fetch()` `Response`:

```ts
await init(new URL("mailmodel/wasm", import.meta.url));
```

---

## API Reference

### `score(input: MessageInput): GuardVerdict`

Evaluates structured email fields statelessly. Both `camelCase` and `snake_case` property names are accepted.

> **Security note**: When `senderVerified` and `auth` are omitted, `mailmodel` treats the `From` header as **unverified** (`author_pass = None`), so forged sender headers cannot claim built-in brand trust or transactional exemptions. Pass `senderVerified: true` (or `auth: { dmarcPass: true }`) only when your mail server verified aligned DMARC/DKIM/SPF.

```ts
import { hasPhishingWarning, score } from "mailmodel";

const verdict = score({
  subject: "Urgent: your account has been suspended",
  from: "PayPal Support <service@secure-update-center.top>",
  replyTo: ["helpdesk@gmail.com"],
  text: "Verify your account within 24 hours.",
  html: '<a href="http://192.0.2.7/login">https://www.paypal.com/signin</a>',
  attachments: [
    { filename: "notice.pdf.exe", contentType: "application/octet-stream", size: 32768 },
  ],
  hasListHeaders: false,
  hasThreadHeaders: false,
  senderVerified: false,
  // Exact addresses or non-freemail domains (public mailbox domains like gmail.com are ignored as wildcards):
  trustedSenders: ["friend@example.com", "mybank.com"],
  // Prior correspondents enable BEC lookalike domain (`partner-billing.org`) and display-name spoofing checks:
  knownCorrespondents: ["Alice Chen <alice@partner.org>"],
});

if (hasPhishingWarning(verdict)) {
  console.warn("Phishing warning:", verdict.phishing.level, verdict.phishing.score, verdict.phishing.reasons);
}
if (verdict.spam.flagged) {
  console.info("Folded as spam:", verdict.spam.probability_bps, verdict.spam.reasons);
}
console.info("Inbox category:", verdict.category.category, verdict.category.confidence_bps);
```

#### Passing Edge Reputation (`auth`)

If your SMTP edge computes DNSBL, domain-age (NRD), or `PTR`/`HELO` telemetry, pass it via `auth`:

```ts
const verdict = score({
  subject: " flash deal ",
  from: "Promo <offer@fresh-shop.xyz>",
  html: '<a href="https://fresh-shop.xyz/claim">Claim now</a>',
  auth: {
    source: "smtp_inbound",
    dmarc_pass: true,
    author_pass: true,
    dnsbl_hits: 0,
    uri_dnsbl_hits: 1,
    domain_age_days: 3, // < 14 days triggers `newly_registered_domain` & revokes transactional exemption
    ptr_missing: false,
    helo_suspect: false,
  },
});
```

---

### `scoreEml(rawEml, options?): GuardVerdict`

Parses and scores raw RFC 5322 `.eml` bytes (`Uint8Array | ArrayBuffer | string`) directly in WebAssembly, including:
- Multipart MIME traversal and non-UTF-8 charset decoding (`GBK`, `GB18030`, `Big5`, `ISO-2022-JP`, `Shift_JIS`, `EUC-KR`, `Windows-1251`, etc.);
- Topmost `Authentication-Results` header alignment (`dmarc=pass`, or `dmarc=none` with aligned `dkim=pass` / `spf=pass`);
- First external public-IP `Received:` hop `PTR` / `HELO` inspection;
- Inline `cid:` raster image resolution vs risky HTML/SVG/archive attachments.

```ts
import fs from "node:fs";
import { scoreEml } from "mailmodel";

const raw = fs.readFileSync("inbox-message.eml");
const verdict = scoreEml(raw, {
  defaultAuth: "none", // "none" (default) | "pass" | "fail" when Authentication-Results is absent
  trustedSenders: ["mybank.com"],
  knownCorrespondents: ["Bob Lin <bob@acme.example>"],
  trustedAuthservIds: ["mx.mycompany.example"], // the name your own receiving server writes
});
```

> **Security note**: Without `trustedAuthservIds`, the topmost `Authentication-Results` header is believed whoever wrote it, so a sender can forge one unless your server always adds its own above. Name your server to have every other one ignored. The server must also remove incoming headers that carry its own name (RFC 8601, section 5).

---

### `sanitizeHtml(html, allowRemoteImages?): SanitizedHtml`

Sanitizes untrusted email HTML in one linear pass and returns the safe markup alongside extracted visible text and deception counters:

```ts
import { sanitizeHtml } from "mailmodel";

const clean = sanitizeHtml(
  '<div onclick="x()"><span style="display:none">hidden</span><p>Hi <a href="https://example.org">there</a></p><img src="https://tracker.example/p.gif"></div>',
  false
);
// clean.html -> '<div><p>Hi <a href="https://example.org" rel="noopener noreferrer" target="_blank">there</a></p><span class="mailmodel-blocked-img" data-blocked-src="1"></span></div>'
// clean.visible_text -> 'Hi there'
// clean.blocked_remote_images -> 1
```

---

### `OnlineLearner` (Per-Mailbox CRDT Personalization)

Maintains a bounded, salted-hash online spam model and dedicated privacy-alias profile per user. JSON snapshots merge commutatively and idempotently across devices or edge workers:

```ts
import { OnlineLearner } from "mailmodel";

const learner = new OnlineLearner({ seed: "user-specific-secret-salt" });

const newsletter = {
  subject: "SEO guest post backlinks",
  from: "Promo <sales@rank-booster.example>",
  text: "We place guest posts and raise your domain rating. Reply for a price list.",
};

// Train from user action ("spam" | "not_spam" | "allowed" | null to undo):
learner.feedback("msg-101", "not_spam", newsletter);

// Subsequent mail from this sender or matching wording respects the user's preference:
const v = learner.score(newsletter, "msg-102");
console.log(v.spam.flagged); // false

// Persist or merge state across replicas:
const snapshot = learner.toJSON();
const restored = new OnlineLearner({ seed: "user-specific-secret-salt", state: snapshot });
```

---

## Reusing WASM sessions

```ts
import { Scorer } from "mailmodel";
const scorer = new Scorer({ knownCorrespondents: ["sam@example.org"] });
try {
  const result = scorer.scoreEml(rawBytes);
} finally {
  scorer.close();
}
```

`OnlineLearner` accepts the same contact options. Its `recordFeedback` method
updates Rust state without exporting it. Call `getState()` for a detached
snapshot. Close the learner when finished. Each reset epoch retains up to
1,024 votes with explicit decisions taking priority. The most recent 256
provide per-message overrides. `resetLearned()` preserves alias profiles.

Use decimal strings for all 64-bit IDs in JSON. Old JavaScript snapshots
containing unsafe integers are rejected because the original identifiers
cannot be reconstructed. Restore an exact snapshot or rebuild from feedback.

## Verdict Structure

`score()` and `scoreEml()` return a `GuardVerdict`:

| Field | Type | Meaning |
| --- | --- | --- |
| `phishing.level` | `"none" \| "low" \| "medium" \| "high"` | Deterministic safety risk tier (`"medium"` and `"high"` warrant user warnings and remote-image blocking) |
| `phishing.score` | `number` (`0..100`) | Cumulative deterministic phishing / BEC risk score |
| `phishing.reasons` | `GuardReason[]` | Up to 6 ordered machine-readable `{ code, params? }` reasons |
| `spam.flagged` | `boolean` | `true` when the message should be folded or routed to suspected spam |
| `spam.probability_bps` | `number` (`0..10000`) | Policy risk estimate including overrides and rule floors |
| `spam.protected_known_or_transactional` | `boolean?` | `true` when protected by correspondent trust or domain-self-consistent transactional guardrail |
| `spam.reasons` | `GuardReason[]` | Reason codes explaining spam classification (`spam_wording`, `disguised_word`, `link_stored_page`, `mx_blocklist_hit`, `personal_learner_spam`) |
| `category.category` | `"primary" \| "purchases" \| "social" \| "updates" \| "forums" \| "promotions"` | Six-way Gmail-style inbox category (`classifyCategory()` / `classifyCategoryEml()` also return `category` directly) |
| `category.confidence_bps` | `number` (`0..10000`) | Softmax confidence of `category.category` in basis points |

## License

Apache License 2.0.
