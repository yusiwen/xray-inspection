#!/usr/bin/env python3
"""Derive the book's counts and check its structural invariants.

Counts are claims (see src/appendix/conventions.md): chapter count, lab count and
planned word total are read off the tree here, never typed from memory. The same
script checks the two defects a doc set of this shape actually gets: a SUMMARY
entry that points at a missing file, and a table whose rows do not match its
header's pipe count.

Usage:  python3 scripts/probe.py [--quiet]
Exit:   0 clean, 1 defects found
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent / "src"
REQUIRED_BLOCK = ["**状态**", "**读者起点**", "**读完能做什么**", "**计划篇幅**", "**本章 Lab**"]


def chapter_dirs() -> list[Path]:
    return sorted(
        p for p in SRC.iterdir()
        if p.is_dir() and re.match(r"^\d{2}-", p.name) and (p / "index.md").exists()
    )


def one(md: str, pattern: str) -> str | None:
    m = re.search(pattern, md)
    return m.group(1).strip() if m else None


def check_tables(md: str, where: str) -> list[str]:
    """Every table row must carry the same number of pipes as its header row."""
    bad, in_fence, header_pipes = [], False, None
    for i, line in enumerate(md.splitlines(), 1):
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        if not line.strip().startswith("|"):
            header_pipes = None
            continue
        pipes = line.count("|")
        if header_pipes is None:
            header_pipes = pipes
        elif pipes != header_pipes:
            bad.append(f"{where}:{i}: {pipes} pipes, header has {header_pipes}")
    return bad


def main() -> int:
    quiet = "--quiet" in sys.argv
    problems: list[str] = []

    summary_path = SRC / "SUMMARY.md"
    summary = summary_path.read_text(encoding="utf-8")
    links = re.findall(r"\[([^\]]+)\]\(([^)]+)\)", summary)
    for _, target in links:
        if not (SRC / target).exists():
            problems.append(f"SUMMARY.md: link target missing: {target}")

    dirs = chapter_dirs()
    planned_words = 0
    labs = 0
    statuses: dict[str, int] = {}

    for d in dirs:
        md = (d / "index.md").read_text(encoding="utf-8")
        for token in REQUIRED_BLOCK:
            if token not in md:
                problems.append(f"{d.name}: opening block missing {token}")
        status = one(md, r"\*\*状态\*\*:\s*([^\-\n]+)")
        if status:
            statuses[status.split("—")[0].strip()] = statuses.get(status.split("—")[0].strip(), 0) + 1
        words = one(md, r"\*\*计划篇幅\*\*: 约 (\d+) 字")
        if words:
            planned_words += int(words)
        lab = one(md, r"\*\*本章 Lab\*\*: (.+)")
        if lab and not lab.startswith("无"):
            labs += 1
        problems += check_tables(md, d.name)

    for extra in ["index.md", "SUMMARY.md"] + [f"appendix/{p.name}" for p in (SRC / "appendix").glob("*.md")]:
        p = SRC / extra
        if p.exists():
            problems += check_tables(p.read_text(encoding="utf-8"), extra)

    if not quiet:
        print(f"chapters           {len(dirs)}")
        print(f"labs               {labs}")
        print(f"planned words      {planned_words}  (planning values, not measured)")
        print(f"appendix pages     {len(list((SRC / 'appendix').glob('*.md')))}")
        print(f"part pages         {sum(1 for p in SRC.iterdir() if p.is_dir() and (p / 'index.md').exists()) - len(dirs)}")
        print("status             " + ", ".join(f"{k}={v}" for k, v in sorted(statuses.items())))

    if problems:
        print(f"\n{len(problems)} problem(s):")
        for p in problems:
            print("  " + p)
        return 1

    print("\nclean")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
