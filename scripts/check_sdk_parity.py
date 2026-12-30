"""Check the complete public verdicts and a portable online snapshot after make build."""

import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python/mailmodel/src"))
import mailmodel  # noqa: E402


def main():
    files = [
        file.relative_to(ROOT).as_posix()
        for label in ("ham", "phish", "spam")
        for file in sorted((ROOT / "tests/fixtures" / label).glob("*.eml"))
    ]
    if len(files) != 76:
        raise SystemExit(f"Unexpected public corpus size {len(files)}")
    events = [
        {"from": "team@example.org", "subject": "Weekly summary", "text": "The agenda is attached."},
        {"from": "alex@example.com", "subject": "下周计划", "rcpt_to": "owner+news@example.org"},
    ]
    seed = "public-fixture-mailbox"
    with mailmodel.OnlineLearner(seed=seed) as learner:
        learner.record_feedback("a", "spam", events[0], now_days=20000)
        learner.record_feedback("b", "not_spam", events[1], now_days=20001)
        snapshot = learner.to_dict()
        wanted = learner.score(events[1], message_id="b")
    code = r"""
import { readFileSync } from "node:fs";
import { scoreEml, classifyCategoryEml, OnlineLearner } from "./packages/mailmodel/dist/index.js";
const { files, seed, events, snapshot } = JSON.parse(readFileSync(0, "utf8"));
const verdicts = ["none", "pass"].flatMap(defaultAuth => files.map(path => {
  const bytes = readFileSync(path);
  const result = scoreEml(bytes, { defaultAuth });
  const category = classifyCategoryEml(bytes, { defaultAuth });
  if (JSON.stringify(category) !== JSON.stringify(result.category)) throw Error(path);
  return result;
}));
const fresh = new OnlineLearner({ seed });
fresh.recordFeedback("a", "spam", events[0], 20000);
fresh.recordFeedback("b", "not_spam", events[1], 20001);
const restored = new OnlineLearner({ seed, state: snapshot });
const wanted = restored.score(events[1], "b");
restored.recordFeedback("a", null, {}, 20002);
console.log(JSON.stringify({verdicts, snapshot: fresh.getState(), wanted, undone: restored.getState()}));
restored.close();
fresh.close();
"""
    js = json.loads(subprocess.check_output(
        ["node", "--input-type=module", "-e", code],
        cwd=ROOT, text=True,
        input=json.dumps(dict(files=files, events=events, seed=seed, snapshot=snapshot)),
    ))
    if len(js["verdicts"]) != 2 * len(files):
        raise SystemExit("Incomplete WASM verdicts")
    for index, actual in enumerate(js["verdicts"]):
        auth = "none" if index < len(files) else "pass"
        path = files[index % len(files)]
        raw = (ROOT / path).read_bytes()
        expected = mailmodel.score_eml(raw, default_auth=auth)
        category = mailmodel.classify_category_eml(raw, default_auth=auth)
        if actual != expected or category != expected["category"]:
            raise SystemExit(f"SDK mismatch for {path} ({auth})")
    if js["snapshot"] != snapshot or js["wanted"] != wanted:
        raise SystemExit("SDK feedback snapshot or verdict mismatch")
    with mailmodel.OnlineLearner(seed=seed, state=js["undone"]) as restored:
        if restored.state["total_spam"] != 0 or restored.score(events[1], message_id="b") != wanted:
            raise SystemExit("Cross-SDK undo or restore mismatch")
    print("Native and WASM match on 152 complete verdicts, categories and portable feedback.")


if __name__ == "__main__":
    main()
