from __future__ import annotations

import json
import pathlib
import re
import sys
import unittest
from typing import Any

HERE = pathlib.Path(__file__).resolve().parent
SRC = HERE.parent / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import mailmodel  # noqa: E402

FIXTURES = HERE.parents[2] / "tests" / "fixtures"

DOMAIN_REASON_CODES = {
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
}


def _redact_sample_verdict(file: str, label: str, verdict: dict[str, Any]) -> dict[str, Any]:
    reasons = list(verdict.get("phishing", {}).get("reasons", []))
    for r in verdict.get("spam", {}).get("reasons", []):
        if r not in reasons:
            reasons.append(r)
    clean_reasons = []
    for r in reasons:
        code = r["code"]
        params = r.get("params") or []
        if code in DOMAIN_REASON_CODES and params:
            clean_reasons.append({"code": code, "params": params})
        else:
            clean_reasons.append({"code": code})
    return {
        "file": file,
        "label": label,
        "level": verdict["phishing"]["level"],
        "score": verdict["phishing"]["score"],
        "flagged": verdict["spam"]["flagged"],
        "reasons": clean_reasons,
    }


def _load_sent_correspondents(sent_dir: pathlib.Path) -> list[str]:
    out: list[str] = []
    for p in sorted(sent_dir.iterdir()):
        if p.name.startswith("."):
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                break
            m = re.match(r"^(?:To|Cc):\s*(.+)$", line, flags=re.IGNORECASE)
            if m:
                out.extend(item.strip() for item in m.group(1).split(",") if item.strip())
    return out


class MailModelTests(unittest.TestCase):
    def test_engine_version(self) -> None:
        self.assertEqual(
            mailmodel.engine_version(),
            (mailmodel.VERDICT_VERSION, mailmodel.ENGINE_REV),
        )

    def test_structured_phishing_spam_and_transactional_guardrail(self) -> None:
        phish = mailmodel.score(
            subject="Urgent: verify your account",
            from_="PayPal Support <help@quick-panel.top>",
            html='<a href="http://198.51.100.7/login">https://www.paypal.com/signin</a>',
        )
        self.assertEqual(phish["phishing"]["level"], "high")
        self.assertTrue(mailmodel.has_phishing_warning(phish))

        spam = mailmodel.score(
            {
                "subject": "200 free spins waiting",
                "from": "Lucky Spin <bonus@spin-club.example>",
                "html": '<p>Deposit $10 and get a 500% casino bonus plus 200 free spins!</p><p><a href="https://spin-club.example/go">PLAY NOW</a></p>',
                "sender_verified": True,
            }
        )
        self.assertTrue(spam["spam"]["flagged"])

        receipt = mailmodel.score(
            {
                "subject": "Your invoice #1042 is ready",
                "from": "Billing <billing@xinghe-tech.example>",
                "html": '<p>Thank you for your payment of $29.00.</p><p><a href="https://xinghe-tech.example/invoices/1042">Download PDF receipt</a></p>',
                "sender_verified": True,
            }
        )
        self.assertEqual(receipt["phishing"]["level"], "none")
        self.assertFalse(receipt["spam"]["flagged"])
        self.assertTrue(receipt["spam"].get("protected_known_or_transactional"))

    def test_html_sanitizer(self) -> None:
        res = mailmodel.sanitize_html(
            '<div onclick="evil()"><span style="display:none">hidden</span><p>Visible copy</p><img src="https://img.example/p.png"></div>',
            allow_remote_images=False,
        )
        self.assertNotIn("onclick", res["html"])
        self.assertNotIn("hidden", res["html"])
        self.assertEqual(res["blocked_remote_images"], 1)
        self.assertIn("Visible copy", res["visible_text"])

    def test_concurrent_votes_and_undo(self) -> None:
        from concurrent.futures import ThreadPoolExecutor
        import time
        msg = {"from": "alex@example.org", "text": "Friday meeting", "rcpt_to": "me+work@example.com"}
        with mailmodel.OnlineLearner(seed="review-test") as a:
            with ThreadPoolExecutor(max_workers=8) as pool:
                list(pool.map(lambda i: a.record_feedback(str(i), "spam", msg), range(64)))
            self.assertEqual(a.state["total_spam"], 64)
            self.assertEqual(a.score(msg, message_id="5")["user_verdict"], "spam")
            start_day = int(time.time() // 86400)
            first = a.feedback("item", "not_spam", msg)
            self.assertEqual(a.feedback("item", "not_spam", msg), first)
            self.assertEqual(first["alias_profiles"][0]["domains"][0][1], 1)
            self.assertIn(first["recent_feedback"][-1]["day"], [start_day, int(time.time() // 86400)])
            restored = mailmodel.OnlineLearner(seed="review-test", state=json.loads(json.dumps(first)))
            self.assertEqual(restored.feedback("5", None, {})["total_spam"], 63)
            restored.reset_learned()
            self.assertEqual(restored.merge(first)["total_spam"], 0)
            restored.close()
            with self.assertRaises(ValueError):
                a.merge(dict(first, v=2))
            self.assertEqual(a.to_dict(), first)
        a.close()
        with self.assertRaises(RuntimeError):
            a.score(msg)

    def test_reusable_contacts(self) -> None:
        contacts = ["Alex Green <alex@example.org>"]
        msg = {"from": "alex@example.org", "subject": "Meeting", "sender_verified": True}
        raw = b"From: alex@example.org\r\nSubject: Meeting\r\n\r\nHello"
        with mailmodel.Scorer(known_correspondents=contacts) as scorer:
            self.assertEqual(scorer.score(msg), mailmodel.score(msg, known_correspondents=contacts))
            self.assertEqual(
                scorer.score(from_="alex@example.org", subject="Meeting", sender_verified=True),
                mailmodel.score(msg, known_correspondents=contacts),
            )
            self.assertEqual(
                scorer.classify_category(msg),
                mailmodel.classify_category(msg, known_correspondents=contacts),
            )
            self.assertEqual(
                scorer.classify_category(from_="alex@example.org", subject="Meeting", sender_verified=True),
                mailmodel.classify_category(msg, known_correspondents=contacts),
            )
            self.assertEqual(
                scorer.classify_category_eml(raw, default_auth="pass"),
                mailmodel.classify_category_eml(raw, default_auth="pass", known_correspondents=contacts),
            )
            self.assertFalse(scorer.score_eml(b"")["body_evaluated"])

    def test_null_fields_and_undecodable_text(self) -> None:
        message = {"from": "Billing <billing@xinghe-tech.example>", "subject": "Your invoice"}
        self.assertEqual(
            mailmodel.score(message, text=None, reply_to=None, attachments=None),
            mailmodel.score(message),
        )
        undecodable = b"Thanks \xff".decode("utf-8", "surrogateescape")
        self.assertEqual(
            mailmodel.score(message, text=undecodable), mailmodel.score(message, text="Thanks \ufffd")
        )
        page = mailmodel.sanitize_html(f"<p>{undecodable}</p>")
        self.assertEqual(page["visible_text"].strip(), "Thanks \ufffd")
        raw = "From: a@example.org\r\nContent-Type: text/plain; charset=gb18030\r\n\r\n".encode()
        raw += "您的账号异常，请立即验证".encode("gb18030")
        self.assertEqual(
            mailmodel.score_eml(raw.decode("utf-8", "surrogateescape")), mailmodel.score_eml(raw)
        )
        self.assertTrue(mailmodel.score_eml("Subject: \ud83d\r\n\r\nHello")["body_evaluated"])

    def test_trusted_authserv_ids(self) -> None:
        eml = (
            b"Authentication-Results: mx.attacker.example; dmarc=pass\r\n"
            b"From: Billing <billing@xinghe-tech.example>\r\n"
            b"Subject: Your invoice #1042 is ready\r\n\r\nThank you for your payment."
        )
        ours = {"trusted_authserv_ids": ["mx.victim.example"]}

        def protected(verdict) -> bool:
            return verdict["spam"].get("protected_known_or_transactional", False)

        self.assertTrue(protected(mailmodel.score_eml(eml)))
        self.assertFalse(protected(mailmodel.score_eml(eml, **ours)))
        mailmodel.classify_category_eml(eml, **ours)
        with mailmodel.Scorer(**ours) as scorer:
            self.assertFalse(protected(scorer.score_eml(eml)))
            scorer.classify_category_eml(eml, **ours)
        with mailmodel.Scorer() as scorer:
            self.assertFalse(protected(scorer.score_eml(eml, **ours)))
            self.assertTrue(protected(scorer.score_eml(eml)))
        with mailmodel.OnlineLearner(seed="authserv", **ours) as learner:
            self.assertFalse(protected(learner.score_eml(eml)))

    def test_online_learner_crdt_commutativity(self) -> None:
        a = mailmodel.OnlineLearner(seed="py-mailbox")
        b = mailmodel.OnlineLearner(seed="py-mailbox")
        offer = {
            "subject": "SEO guest post backlinks",
            "from": "Promo <sales@rank-booster.example>",
            "text": "We place guest posts and raise your domain rating. Reply for a price list.",
        }
        a.feedback("m1", "not_spam", offer)
        self.assertFalse(a.score(offer, message_id="m2")["spam"]["flagged"])

        b.feedback(
            "m3",
            "spam",
            {
                "subject": "Cheap pills",
                "from": "Meds <deals@bad-meds.example>",
                "text": "Cheap Viagra without prescription discreet shipping.",
            },
        )
        sa = a.to_dict()
        sb = b.to_dict()
        assert sa is not None and sb is not None
        a.merge(sb)
        b.merge(sa)
        self.assertEqual(a.to_dict(), b.to_dict())

    def test_all_76_eml_fixtures_match_verdicts_jsonl(self) -> None:
        correspondents = _load_sent_correspondents(FIXTURES / "sent")
        expected = [
            json.loads(line)
            for line in (FIXTURES / "verdicts.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        actual = []
        for label in ("ham", "spam", "phish"):
            folder = FIXTURES / label
            for eml_file in sorted(folder.glob("*.eml")):
                verdict = mailmodel.score_eml(
                    eml_file.read_bytes(),
                    default_auth="pass",
                    known_correspondents=correspondents,
                )
                actual.append(_redact_sample_verdict(eml_file.name, label, verdict))

        self.assertEqual(len(actual), 76)
        self.assertEqual(actual, expected)

    def test_six_gmail_categories(self) -> None:
        self.assertEqual(
            mailmodel.classify_category(
                subject="Re: Contract redlines",
                from_="Alice Chen <alice@partner.org>",
                text="Hi Bob, please see my notes inline.",
                has_thread_headers=True,
                sender_verified=True,
                known_correspondents=["Alice Chen <alice@partner.org>"],
            )["category"],
            "primary",
        )
        self.assertEqual(
            mailmodel.classify_category(
                subject="您的订单已发货",
                from_="商城 <orders@shop.example>",
                text="感谢您的购买，运单号 SF12345678，正在派送。",
                sender_verified=True,
            )["category"],
            "purchases",
        )
        self.assertEqual(
            mailmodel.classify_category(
                subject="Marta commented on your post",
                from_="Facebook <notification@facebookmail.com>",
                text="Marta Silva commented on your photo.",
                has_list_unsubscribe=True,
                sender_verified=True,
            )["category"],
            "social",
        )
        self.assertEqual(
            mailmodel.classify_category(
                subject="安全提醒：您的验证码为 391042",
                from_="安全中心 <noreply@cloud.example>",
                text="您的登录验证码为 391042，请勿泄露。",
                sender_verified=True,
            )["category"],
            "updates",
        )
        forum_eml = (
            b"From: Dev <dev@contributor.org>\r\n"
            b"To: users@tomcat.apache.org\r\n"
            b"Subject: [ANN] Tomcat connector tuning\r\n"
            b"List-Id: <users.tomcat.apache.org>\r\n"
            b"List-Post: <mailto:users@tomcat.apache.org>\r\n\r\n"
            b"Thread follow-up on NIO2 keepalive settings.\r\n"
        )
        self.assertEqual(
            mailmodel.classify_category_eml(forum_eml, default_auth="pass")["category"],
            "forums",
        )
        self.assertEqual(
            mailmodel.classify_category(
                subject="Limited time offer: 35% off Pro plan",
                from_="Marketing <promo@saas.example>",
                text="Use discount code PRO35 today to save 35% off.",
                has_list_unsubscribe=True,
                sender_verified=True,
            )["category"],
            "promotions",
        )


if __name__ == "__main__":
    unittest.main()
