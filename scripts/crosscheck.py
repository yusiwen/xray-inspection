#!/usr/bin/env python3
"""Cross-chapter consistency checks the per-chapter gate cannot see.

gate.py judges one page at a time: citations resolve, registered values are still
there, punctuation is Chinese. It cannot notice that chapter 5 writes `1819×11400`
while chapter 16 writes `1819*11400`, or that a chapter forward-references a
chapter number that does not exist. Those are whole-book defects, so they get a
whole-book check.

Checks:
  1. dimension spellings - the same WxH pair must be written the same way everywhere
  2. cross references     - every 「第 N 章」 resolves to an existing chapter
  3. leftovers            - TBD / TODO / 待补 / 待写 / 占位
  4. filler phrases       - the ones AUTHORING.md forbids
  5. the book's one wrong idea - any sentence that has B-class defects learned
     by a detector (the failure the whole book warns about)

Usage:  python3 scripts/crosscheck.py [--quiet]
Exit:   0 clean, 1 findings
"""

from __future__ import annotations

import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
DIM = re.compile(r"(\d{3,5})\s*([x×*])\s*(\d{3,5})")
REF = re.compile(r"第\s*(\d+)\s*章")
LEFTOVER = re.compile(r"\b(TBD|TODO|FIXME|XXX)\b|待补|待写|placeholder", re.I)
FILLER = [
    "众所周知", "随着技术的发展", "随着人工智能的发展", "非常重要的是", "值得注意的是",
    "不言而喻", "在当今", "愈来愈", "越来越受到关注", "具有重要意义",
]
BCLASS_WRONG = re.compile(r"B\s*类[^。；\n]{0,40}(检测器|目标检测|YOLO)[^。；\n]{0,20}(学|训练)")
# A sentence that names the mistake in order to forbid it is the book working.
NEGATED = re.compile(r"不要|不能|不许|不该|不应|禁止|而非|而不是|注定|必败|死法|错误|败|打转|卡住|上限|加数据没用")


def strip_code(md: str) -> str:
    """Blank fenced blocks and inline code, keeping line numbers aligned."""
    out, fence = [], False
    for line in md.splitlines():
        if line.lstrip().startswith("```"):
            fence = not fence
            out.append("")
            continue
        out.append("" if fence else re.sub(r"`[^`]*`", "", line))
    return "\n".join(out)


def files() -> list[Path]:
    return sorted(SRC.rglob("index.md"))


def main(argv: list[str]) -> int:
    quiet = "--quiet" in argv
    findings: list[str] = []
    dims: dict[tuple[str, str], dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    chapters = set()

    chapter_files = [p for p in files() if re.match(r"^\d{2}-", p.parent.name)]
    for p in chapter_files:
        chapters.add(int(p.parent.name[:2]))

    for p in files():
        rel = p.relative_to(SRC)
        text = strip_code(p.read_text(encoding="utf-8"))
        for i, line in enumerate(text.splitlines(), 1):
            for a, sep, b in DIM.findall(line):
                key = (a, b)
                dims[key][sep].append(f"{rel}:{i}")
            for num in REF.findall(line):
                if int(num) not in chapters:
                    findings.append(f"{rel}:{i}: 引用了不存在的第 {num} 章")
            if m := LEFTOVER.search(line):
                findings.append(f"{rel}:{i}: 残留占位符 {m.group(0)!r}")
            for phrase in FILLER:
                if phrase in line:
                    findings.append(f"{rel}:{i}: 填充语 {phrase!r}")
            if (m := BCLASS_WRONG.search(line)) and not NEGATED.search(line):
                findings.append(f"{rel}:{i}: B 类缺陷被写成用检测器学 —— {m.group(0)[:40]!r}")

    for (a, b), spellings in sorted(dims.items()):
        if len(spellings) > 1:
            where = "; ".join(f"{sep!r}: {', '.join(set(locs))}" for sep, locs in spellings.items())
            findings.append(f"同一尺寸 {a}×{b} 有多种写法 —— {where}")

    if not quiet:
        print(f"chapter files   {len(chapter_files)}")
        print(f"dimension pairs {len(dims)}")
        print(f"findings        {len(findings)}")

    if findings:
        print()
        for f in findings:
            print("  " + f)
        return 1
    print("\ncrosscheck clean")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
