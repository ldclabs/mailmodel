"""Local warm-path timings for the native SDK. Run after make build."""

from pathlib import Path
from statistics import median
import sys
from time import perf_counter_ns

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python/mailmodel/src"))
import mailmodel  # noqa: E402


def measure(name, call, n=151):
    for _ in range(5):
        call()
    samples = []
    for _ in range(n):
        start = perf_counter_ns()
        call()
        samples.append((perf_counter_ns() - start) / 1000)
    print(f"{name:34} p50 {median(samples):9.2f} µs  p95 {sorted(samples)[int(n * 0.95)]:9.2f} µs")


def main():
    print("Engine", mailmodel.engine_version())
    msg = {
        "subject": "Tuesday agenda",
        "from": "Alex Smith <alex@example.org>",
        "text": "Hi John, are we still on for lunch tomorrow?",
    }
    measure("Short structured email", lambda: mailmodel.score(msg))
    contacts = [f"p{i}@company{i}.example" for i in range(1000)]
    with mailmodel.Scorer(known_correspondents=contacts) as context:
        def by_call():
            return mailmodel.score(msg, known_correspondents=contacts)

        assert context.score(msg) == by_call()
        measure("1,000 contacts, rebuilt", by_call, 51)
        measure("1,000 contacts, reused", lambda: context.score(msg))
    with mailmodel.OnlineLearner(seed="benchmark") as learner:
        measure("Empty learner", lambda: learner.score(msg))
        for n in range(1, 769):
            learner.record_feedback(str(n), "spam" if n % 2 == 0 else "not_spam", {
                "subject": "Monthly meeting next Friday",
                "from": f"team{n}@company{n}.example",
                "text": "Schedule for our next annual conference",
            }, now_days=20000)
            if n in (32, 256, 768):
                measure(f"Learner after {n} votes", lambda: learner.score(msg))
    header = b"From: Alex Smith <alex@example.org>\r\nSubject: Tuesday agenda\r\n"
    paragraph = (b'<p style="color: blue">Our monthly report for the team is available '
                 b'on Tuesday. Please share your notes.</p>')
    for count in (80, 1000):
        raw = (header + b"MIME-Version: 1.0\r\nContent-Type: text/html; charset=utf-8\r\n\r\n"
               + b"<html><body>" + paragraph * count + b"</body></html>")
        measure(f"{len(raw)} bytes, full EML", lambda: mailmodel.score_eml(raw), 51)
        measure(f"{len(raw)} bytes, category", lambda: mailmodel.classify_category_eml(raw), 51)


if __name__ == "__main__":
    main()
