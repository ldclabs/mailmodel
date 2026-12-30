"""Build candidate weights from the documented public corpus layout only."""

import argparse
import pathlib
import subprocess
import shutil
import tempfile

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("corpus", type=pathlib.Path)
parser.add_argument("output", type=pathlib.Path, help="A new candidate directory")
parser.add_argument("--cli", default="target/fast/mailmodel")
parser.add_argument("--model", choices=["spam", "category", "both"], default="both")
parser.add_argument("--single", action="store_true", help="Exploratory run without repeat check")
args = parser.parse_args()
root = args.corpus
lists = sorted((root / "apache").glob("*.mbox"))
if [p.name.split("@")[0] for p in lists] != ["announce", "dev", "issues", "notifications", "users"]:
    parser.error("expected the five documented public Apache lists")
rendered = root / "rendered"
ham = root / "extracted" / "spamassassin"
spam = root / "extracted" / "untroubled"
args.output.mkdir(parents=True, exist_ok=False)


def train(command, sources, filename):
    cmd = [args.cli, command, "--ignore", "bruce,untroubled"]
    for label, path, weight in sources:
        cmd.extend(["--" + label, path, "--weight", str(weight)])
    out = args.output / filename
    subprocess.run([*cmd, "--out", out], check=True)
    if not args.single:
        with tempfile.TemporaryDirectory() as temp:
            repeat = pathlib.Path(temp) / filename
            subprocess.run([*cmd, "--out", repeat], check=True)
            if out.read_bytes() != repeat.read_bytes():
                raise SystemExit(f"Inconsistent repeat training for {filename}")
            print(f"Repeat training matched {filename} byte for byte.")


original = pathlib.Path(__file__).resolve().parent.parent / "training" / "category"
labels = ("primary", "purchases", "social", "updates", "promotions")

if args.model != "category":
    train("train", [
        *(("ham", p, 1) for p in lists),
        ("ham", rendered / "keycloak", 1),
        ("ham", rendered / "gitea", 2),
        ("ham", rendered / "shopware", 3),
        ("ham", rendered / "ghost", 3),
        ("ham", ham / "20030228_easy_ham", 0.7),
        ("ham", ham / "20030228_easy_ham_2", 0.7),
        ("ham", ham / "20030228_hard_ham", 5),
        *(("spam", spam / year, 1) for year in ["2024", "2025"]),
        *(("spam", spam / f"2026-{month:02}", 1) for month in range(1, 10)),
    ], "spam_words.bin")

def category_templates(directory):
    # Classify by template purpose rather than assigning a single label to
    # every outgoing message of an e-commerce or newsletter platform.
    for product in ("shopware", "ghost"):
        for path in sorted((rendered / product).rglob("*.eml")):
            if product == "ghost":
                label = "promotions" if path.stem == "trial_promo_offer" else "updates"
            elif path.stem.startswith(("order", "delivery", "credit_note", "cancellation", "invoice")):
                label = "purchases"
            else:
                label = "updates"
            folder = directory / label
            folder.mkdir(exist_ok=True)
            shutil.copyfile(path, folder / f"{product}-{path.parent.name}-{path.name}")
    return [(label, directory / label, weight)
            for label, weight in (("purchases", 4), ("updates", 2), ("promotions", 3))]


if args.model != "spam":
    with tempfile.TemporaryDirectory() as temporary:
        train("train-category", [
            ("auto-split-ham", ham, 1),
            *((label, original / (label + ".mbox"), 4) for label in labels),
            ("forums", lists[1], 1),
            ("forums", lists[4], 1),
            ("updates", lists[2], 1),
            ("updates", lists[3], 1),
            ("updates", rendered / "keycloak", 3),
            ("updates", rendered / "gitea", 3),
            *category_templates(pathlib.Path(temporary)),
        ], "category_words.bin")
