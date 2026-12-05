#!/usr/bin/env python3
"""Per-chapter prose length, using the same counting rule as probe.py.

Why a separate command: a writer needs to know whether *their* chapter is long
enough without reading the whole book's total, and the rule for what counts as
prose (lists, tables, code and headings excluded) lives in one place — probe.py.

Usage:  python3 scripts/chars.py [src/<dir> ...]
        (no arguments: every chapter, sorted)
Exit:   0 always; this is a measuring instrument, not a gate.
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import probe  # noqa: E402

ROOT = HERE.parent


def main(argv: list[str]) -> int:
    targets = [ROOT / a for a in argv] or sorted(ROOT.glob("src/[0-9][0-9]-*"))
    rows = []
    for d in targets:
        f = d / "index.md"
        if not f.exists():
            print(f"{d.name}: no index.md")
            continue
        md = f.read_text(encoding="utf-8")
        body_at = md.find("\n## ")
        rows.append((d.name, probe.prose_chars(md[body_at:] if body_at >= 0 else ""), probe.one(md, r"\*\*状态\*\*:\s*([^—\n]+)") or "?"))
    if not rows:
        print("nothing measured")
        return 0
    width = max(len(r[0]) for r in rows)
    total = 0
    for name, chars, status in rows:
        flag = "ok " if 3000 <= chars <= 4200 else ("LOW" if chars < 3000 else "HIGH")
        total += chars
        print(f"{name:<{width}}  {chars:>6} 汉字  [{flag}]  {status}")
    if len(rows) > 1:
        print(f"{'total':<{width}}  {total:>6} 汉字")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
