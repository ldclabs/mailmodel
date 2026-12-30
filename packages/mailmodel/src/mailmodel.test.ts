import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";

import {
  ENGINE_REV,
  OnlineLearner,
  Scorer,
  VERDICT_VERSION,
  classifyCategory,
  classifyCategoryEml,
  engineVersion,
  hasPhishingWarning,
  sanitizeHtml,
  score,
  scoreEml,
  type GuardReason,
  type GuardReasonCode,
  type GuardVerdict,
  type MessageInput,
} from "./index.js";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const FIXTURES = path.resolve(HERE, "../../../tests/fixtures");

const DOMAIN_REASON_CODES = new Set<GuardReasonCode>([
  "link_text_mismatch",
  "link_ip_address",
  "link_punycode",
  "link_shortener_to_login",
  "link_free_host_login",
  "link_stored_page",
  "link_resembles_target",
  "lookalike_correspondent_domain",
  "link_carries_reader_address",
  "reply_to_unrelated_freemail",
  "mx_blocklist_hit",
  "newly_registered_domain",
]);

function redactSampleVerdict(file: string, label: string, verdict: GuardVerdict) {
  const reasons: GuardReason[] = [...(verdict.phishing.reasons ?? [])];
  for (const r of verdict.spam.reasons ?? []) {
    if (!reasons.some((x) => JSON.stringify(x) === JSON.stringify(r))) {
      reasons.push(r);
    }
  }
  const cleanReasons = reasons.map((r) => {
    if (!DOMAIN_REASON_CODES.has(r.code) || !r.params?.length) {
      return { code: r.code };
    }
    return { code: r.code, params: r.params };
  });
  return {
    file,
    label,
    level: verdict.phishing.level,
    score: verdict.phishing.score,
    flagged: verdict.spam.flagged,
    reasons: cleanReasons,
  };
}

function loadSentCorrespondents(sentDir: string): string[] {
  const out: string[] = [];
  for (const name of fs.readdirSync(sentDir).sort()) {
    if (name.startsWith(".")) continue;
    const raw = fs.readFileSync(path.join(sentDir, name), "utf8");
    for (const line of raw.split(/\r?\n/)) {
      if (!line.trim()) break;
      const m = line.match(/^(?:To|Cc):\s*(.+)$/i);
      if (m) {
        for (const item of m[1].split(",")) {
          if (item.trim()) out.push(item.trim());
        }
      }
    }
  }
  return out;
}

test("engine version matches expected constants", () => {
  assert.deepEqual(engineVersion(), {
    verdictVersion: VERDICT_VERSION,
    engineRev: ENGINE_REV,
  });
});

test("structured score catches phishing and folds spam while protecting verified receipts", () => {
  const phish = score({
    subject: "Urgent: verify your account",
    fromAddr: "PayPal Support <help@quick-panel.top>",
    html: '<a href="http://198.51.100.7/login">https://www.paypal.com/signin</a>',
  });
  assert.equal(phish.phishing.level, "high");
  assert.equal(hasPhishingWarning(phish), true);

  const spam = score({
    subject: "200 free spins waiting",
    from: "Lucky Spin <bonus@spin-club.example>",
    html: '<p>Deposit $10 and get a 500% casino bonus plus 200 free spins!</p><p><a href="https://spin-club.example/go">PLAY NOW</a></p>',
    senderVerified: true,
  });
  assert.equal(spam.spam.flagged, true);

  const receipt = score({
    subject: "Your invoice #1042 is ready",
    from: "Billing <billing@xinghe-tech.example>",
    html: '<p>Thank you for your payment of $29.00.</p><p><a href="https://xinghe-tech.example/invoices/1042">Download PDF receipt</a></p>',
    senderVerified: true,
  });
  assert.equal(receipt.phishing.level, "none");
  assert.equal(receipt.spam.flagged, false);
  assert.equal(receipt.spam.protected_known_or_transactional, true);
});

test("sanitizeHtml strips scripts and extracts visible text", () => {
  const res = sanitizeHtml(
    '<div onclick="evil()"><span style="display:none">hidden preview</span><p>Hello <a href="https://example.org">world</a></p><img src="https://tracker.example/px.gif"></div>',
    false
  );
  assert.equal(res.html.includes("onclick"), false);
  assert.equal(res.html.includes("hidden preview"), false);
  assert.equal(res.blocked_remote_images, 1);
  assert.match(res.visible_text, /Hello/);
});

test("OnlineLearner learns user feedback and merges CRDT state commutatively", () => {
  const a = new OnlineLearner({ seed: "test-mailbox" });
  const b = new OnlineLearner({ seed: "test-mailbox" });
  const offer = {
    subject: "SEO guest post backlinks",
    from: "Promo <sales@rank-booster.example>",
    text: "We place guest posts and raise your domain rating. Reply for a price list.",
  };

  a.feedback("m1", "not_spam", offer);
  assert.equal(a.score(offer, "m2").spam.flagged, false);

  b.feedback("m3", "spam", {
    subject: "Cheap pills",
    from: "Meds <deals@bad-meds.example>",
    text: "Cheap Viagra without prescription discreet shipping.",
  });

  const stateA = structuredClone(a.getState()!);
  const stateB = structuredClone(b.getState()!);
  a.merge(stateB);
  b.merge(stateA);
  assert.deepEqual(a.getState(), b.getState());
});

test("all 76 .eml fixtures match verdicts.jsonl byte-for-byte in TypeScript WASM", () => {
  const correspondents = loadSentCorrespondents(path.join(FIXTURES, "sent"));
  const expectedLines = fs
    .readFileSync(path.join(FIXTURES, "verdicts.jsonl"), "utf8")
    .trim()
    .split("\n")
    .map((line) => JSON.parse(line));

  const actual: unknown[] = [];
  for (const label of ["ham", "spam", "phish"] as const) {
    const dir = path.join(FIXTURES, label);
    for (const file of fs.readdirSync(dir).sort()) {
      if (!file.endsWith(".eml")) continue;
      const raw = fs.readFileSync(path.join(dir, file));
      const verdict = scoreEml(raw, {
        defaultAuth: "pass",
        knownCorrespondents: correspondents,
      });
      actual.push(redactSampleVerdict(file, label, verdict));
    }
  }

  assert.equal(actual.length, 76);
  assert.deepEqual(actual, expectedLines);
});

test("6-way Gmail inbox categorization classifies primary, purchases, social, updates, forums, and promotions", () => {
  assert.equal(
    classifyCategory({
      subject: "Re: Q3 roadmap notes",
      from: "Alice Chen <alice@partner.org>",
      text: "Let's review the draft tomorrow morning.",
      hasThreadHeaders: true,
      senderVerified: true,
      knownCorrespondents: ["Alice Chen <alice@partner.org>"],
    }).category,
    "primary"
  );

  assert.equal(
    classifyCategory({
      subject: "Your order #90412 has shipped",
      from: "Orders <orders@kilnclay.example>",
      text: "Thank you for your order! Tracking number: SF1029384756.",
      senderVerified: true,
    }).category,
    "purchases"
  );

  assert.equal(
    classifyCategory({
      subject: "Jonas Lind followed you",
      from: "X <info@twitter.com>",
      text: "Jonas Lind started following you and liked your post.",
      hasListUnsubscribe: true,
      senderVerified: true,
    }).category,
    "social"
  );

  assert.equal(
    classifyCategory({
      subject: "Verification code: 492817",
      from: "Security <noreply@xinghe-cloud.example>",
      text: "Your verification code is 492817. Do not share this code.",
      senderVerified: true,
    }).category,
    "updates"
  );

  const forumEml = [
    "From: Bob <bob@contributor.org>",
    "To: dev@airflow.apache.org",
    "Subject: [DISCUSS] Release 3.1 timeline",
    "List-Id: <dev.airflow.apache.org>",
    "List-Post: <mailto:dev@airflow.apache.org>",
    "",
    "Here is the proposed release schedule.",
  ].join("\r\n");
  assert.equal(
    classifyCategoryEml(forumEml, { defaultAuth: "pass" }).category,
    "forums"
  );

  assert.equal(
    classifyCategory({
      subject: "Black Friday: 50% off annual plans",
      from: "Deals <offers@cedarpress.example>",
      text: "Limited time offer! Use promo code SAVE50 to claim 50% off.",
      hasListUnsubscribe: true,
      senderVerified: true,
    }).category,
    "promotions"
  );
});

test("null fields, cut strings and camelCase auth facts are read like the rest", () => {
  const message = { from: "Billing <billing@xinghe-tech.example>", subject: "Your invoice #1042 is ready" };
  assert.deepEqual(
    score({ ...message, text: null, replyTo: null, attachments: null, bodyPresent: null }),
    score(message)
  );
  const cut = "Thanks \u{1F600}".slice(0, -1);
  const literal = String.raw`C:\ud83d and \\ud83d`;
  assert.deepEqual(score({ ...message, text: cut }), score({ ...message, text: "Thanks \ufffd" }));
  assert.equal(sanitizeHtml(`<p>${cut}</p>`).visible_text.trim(), "Thanks \ufffd");
  assert.equal(sanitizeHtml(`<p>${literal} \u{1F600}</p>`).visible_text.trim(), `${literal} \u{1F600}`);
  assert.equal(sanitizeHtml(`<p>${literal} ${cut}</p>`).visible_text.trim(), `${literal} Thanks \ufffd`);

  const receipt = { ...message, text: "Thank you for your payment." };
  const isProtected = (auth: MessageInput["auth"]) =>
    score({ ...receipt, auth }).spam.protected_known_or_transactional === true;
  assert.equal(isProtected({ dmarcPass: true }), true);
  assert.equal(isProtected({ dmarc_pass: true }), true);
  assert.equal(isProtected({ dmarcPass: true, authorPass: false }), false);
  assert.equal(isProtected(null), false);
});

test("trustedAuthservIds ignores Authentication-Results of other servers", () => {
  const eml = [
    "Authentication-Results: mx.attacker.example; dmarc=pass",
    "From: Billing <billing@xinghe-tech.example>",
    "Subject: Your invoice #1042 is ready",
    "",
    "Thank you for your payment.",
  ].join("\r\n");
  const isProtected = (verdict: GuardVerdict) =>
    verdict.spam.protected_known_or_transactional === true;
  const ours = { trustedAuthservIds: ["mx.victim.example"] };
  assert.equal(isProtected(scoreEml(eml)), true);
  assert.equal(isProtected(scoreEml(eml, ours)), false);
  const session = new Scorer(ours);
  assert.equal(isProtected(session.scoreEml(eml)), false);
  session.close();
  const open = new Scorer();
  assert.equal(isProtected(open.scoreEml(eml, ours)), false);
  assert.equal(isProtected(open.scoreEml(eml)), true);
  open.close();
});

test("lossless feedback, aliases, undo, replay, reset and session lifetime", () => {
  const msg = {from: "Alex <alex@example.org>", subject: "Lunch plans", rcptTo:"team+news@example.com"};
  const a = new OnlineLearner({seed:"review-test"});
  assert.equal(a.getState(), null);
  const startDay = Math.floor(Date.now() / 86400000);
  const voted = a.feedback("item-1","spam", msg);
  const vote = (voted.recent_feedback as {email_tag:string; day:number}[])[0]!;
  assert.equal(typeof vote.email_tag, "string");
  assert.ok(vote.day === startDay || vote.day === Math.floor(Date.now() / 86400000));
  assert.equal(a.score(msg,"item-1").user_verdict,"spam");
  assert.equal(a.feedback("item-1","spam",msg).total_spam,1);
  const b = new OnlineLearner({seed:"review-test", state: JSON.parse(JSON.stringify(a))});
  assert.equal(b.score(msg,"item-1").user_verdict,"spam");
  assert.equal(b.feedback("item-1", null, msg).total_spam,0);
  b.recordFeedback("item-2", "not_spam", msg,123);
  const restored = b.getState();
  assert.deepEqual(b.feedback("item-2","not_spam",msg,123),restored);
  b.resetLearned();
  assert.equal(b.merge(voted).total_spam,0);
  assert.throws(()=>a.merge({...voted, next_seq:Number.MAX_SAFE_INTEGER+1}),/Lossy/);
  assert.throws(()=>a.merge({...voted, v:42}),/version/);
  assert.equal(a.score(msg,"item-1").user_verdict,"spam");
  a.close();
  a.close();
  b.close();
  assert.throws(()=>a.getState(), /closed/);
});

test("pre-indexed contacts produce the same verdicts on both input paths", () => {
  const knownCorrespondents=["Alex Green <alex@example.org>"];
  const input={from:"alex@example.org", subject:"Meeting", senderVerified:true};
  const scorer = new Scorer({knownCorrespondents});
  assert.deepEqual(scorer.score(input),score({...input,knownCorrespondents}));
  assert.deepEqual(
    scorer.classifyCategory(input),
    classifyCategory({...input,knownCorrespondents})
  );
  const raw="From: alex@example.org\r\nSubject: Meeting\r\n\r\nHello";
  assert.deepEqual(scorer.scoreEml(raw,{defaultAuth:"pass"}),
    scoreEml(raw,{defaultAuth:"pass",knownCorrespondents}));
  assert.deepEqual(
    scorer.classifyCategoryEml(raw,{defaultAuth:"pass"}),
    classifyCategoryEml(raw,{defaultAuth:"pass",knownCorrespondents})
  );
  assert.equal(scorer.scoreEml("").body_evaluated,false);
  scorer.close();
});
