#!/usr/bin/env python3
"""Verify that Rust, TypeScript, and Python manifests share identical version and constants."""

from __future__ import annotations

import json
import pathlib
import re
import sys
import tomllib

ROOT = pathlib.Path(__file__).resolve().parent.parent


def main() -> int:
    workspace_toml = tomllib.loads((ROOT / "Cargo.toml").read_text(encoding="utf-8"))
    rs_version = workspace_toml["workspace"]["package"]["version"]
    ts_pkg = json.loads(
        (ROOT / "packages/mailmodel/package.json").read_text(encoding="utf-8")
    )
    ts_version = ts_pkg["version"]
    py_toml = tomllib.loads(
        (ROOT / "python/mailmodel/pyproject.toml").read_text(encoding="utf-8")
    )
    py_version = py_toml["project"]["version"]

    versions = {"rust": rs_version, "typescript": ts_version, "python": py_version}
    if len(set(versions.values())) != 1:
        print(f"Version mismatch across manifests: {versions}", file=sys.stderr)
        return 1

    types_rs = (ROOT / "crates/mailmodel/src/types.rs").read_text(encoding="utf-8")
    ts_idx = (ROOT / "packages/mailmodel/src/index.ts").read_text(encoding="utf-8")
    py_init = (ROOT / "python/mailmodel/src/mailmodel/__init__.py").read_text(
        encoding="utf-8"
    )

    rs_rev = int(re.search(r"pub const ENGINE_REV:\s*u16\s*=\s*(\d+);", types_rs).group(1))
    ts_rev = int(re.search(r"export const ENGINE_REV\s*=\s*(\d+);", ts_idx).group(1))
    py_rev = int(re.search(r"ENGINE_REV\s*=\s*(\d+)", py_init).group(1))

    if len({rs_rev, ts_rev, py_rev}) != 1:
        print(
            f"ENGINE_REV mismatch: rust={rs_rev}, ts={ts_rev}, py={py_rev}",
            file=sys.stderr,
        )
        return 1

    weights = ROOT / "crates/mailmodel/src/spam_words.bin"
    if not weights.is_file() or weights.stat().st_size < 65536:
        print(f"Missing or truncated weights file: {weights}", file=sys.stderr)
        return 1

    cat_weights = ROOT / "crates/mailmodel/src/category_words.bin"
    if not cat_weights.is_file() or cat_weights.stat().st_size < 32768:
        print(
            f"Missing or truncated category weights file: {cat_weights}",
            file=sys.stderr,
        )
        return 1

    root_readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for rel in (
        "crates/mailmodel/README.md",
        "packages/mailmodel/README.md",
        "python/mailmodel/README.md",
    ):
        p = ROOT / rel
        if not p.is_file() or len(p.read_text(encoding="utf-8").strip()) < 500:
            print(f"Missing or incomplete SDK README: {rel}", file=sys.stderr)
            return 1
        if p.read_text(encoding="utf-8") == root_readme:
            print(
                f"Sub-package README {rel} must be language-specific, not a copy of root README.md",
                file=sys.stderr,
            )
            return 1

    print(
        f"Consistency OK: mailmodel v{rs_version}, ENGINE_REV={rs_rev}, "
        f"spam_words={weights.stat().st_size}B, category_words={cat_weights.stat().st_size}B"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
