#!/usr/bin/env python3
"""Update the version string across Cargo.toml, package.json, and pyproject.toml."""

from __future__ import annotations

import json
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent


def main() -> int:
    if len(sys.argv) != 2 or not re.match(r"^\d+\.\d+\.\d+(-[A-Za-z0-9.]+)?$", sys.argv[1]):
        print("Usage: python3 scripts/set_version.py X.Y.Z", file=sys.stderr)
        return 1
    version = sys.argv[1]

    cargo_path = ROOT / "Cargo.toml"
    cargo_txt = cargo_path.read_text(encoding="utf-8")
    cargo_txt = re.sub(
        r'(^\[workspace\.package\][\s\S]*?^version\s*=\s*)"[^"]+"',
        rf'\1"{version}"',
        cargo_txt,
        count=1,
        flags=re.MULTILINE,
    )
    cargo_path.write_text(cargo_txt, encoding="utf-8")

    pkg_path = ROOT / "packages/mailmodel/package.json"
    pkg = json.loads(pkg_path.read_text(encoding="utf-8"))
    pkg["version"] = version
    pkg_path.write_text(json.dumps(pkg, indent=2) + "\n", encoding="utf-8")

    py_path = ROOT / "python/mailmodel/pyproject.toml"
    py_txt = py_path.read_text(encoding="utf-8")
    py_txt = re.sub(
        r'(^version\s*=\s*)"[^"]+"',
        rf'\1"{version}"',
        py_txt,
        count=1,
        flags=re.MULTILINE,
    )
    py_path.write_text(py_txt, encoding="utf-8")

    print(f"Updated all manifests to v{version}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
