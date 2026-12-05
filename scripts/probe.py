#!/usr/bin/env python3
"""Derive the book's counts, check its invariants, and regenerate the progress page.

Counts are claims (see src/appendix/conventions.md): chapter count, lab count,
planned and measured word totals are read off the tree here, never typed from
memory. The same script checks the two defects a doc set of this shape actually
gets: a SUMMARY entry pointing at a missing file, and a table whose rows do not
match its header's pipe count.

`--progress` rewrites the region between the markers in src/appendix/progress.md.
That page's prose is hand-written; every number in it is generated.

Usage:  python3 scripts/probe.py [--quiet] [--progress]
Exit:   0 clean, 1 defects found
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
PROGRESS = SRC / "appendix" / "progress.md"
BEGIN = "<!-- progress:begin"
END = "<!-- progress:end -->"
REQUIRED_BLOCK = ["**状态**", "**读者起点**", "**读完能做什么**", "**计划篇幅**", "**本章 Lab**"]
CJK = re.compile(r"[\u4e00-\u9fff]")
CHAPTER_DIR = re.compile(r"^(\d{2})-")
DONE = ("已写", "已复核")


def one(md: str, pattern: str, flags: int = 0) -> str | None:
    m = re.search(pattern, md, flags)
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


def read_summary() -> tuple[list[str], dict[int, str]]:
    """Return (part titles in order, chapter number -> part title)."""
    parts: list[str] = []
    part_of: dict[int, str] = {}
    current = ""
    for line in (SRC / "SUMMARY.md").read_text(encoding="utf-8").splitlines():
        m = re.match(r"^[-*] \[([^\]]+)\]\(([^)]+)\)", line)
        if m and m.group(2).endswith("/index.md") and not CHAPTER_DIR.match(Path(m.group(2)).parent.name):
            current = m.group(1)
            parts.append(current)
            continue
        m = re.match(r"^\s+[-*] \[第 (\d+) 章", line)
        if m and current:
            part_of[int(m.group(1))] = current
    return parts, part_of


def read_chapters() -> list[dict]:
    out = []
    for d in sorted(p for p in SRC.iterdir() if p.is_dir() and CHAPTER_DIR.match(p.name)):
        f = d / "index.md"
        if not f.exists():
            continue
        md = f.read_text(encoding="utf-8")
        body_at = md.find("\n## ")
        body = md[body_at:] if body_at >= 0 else ""
        out.append({
            "num": int(CHAPTER_DIR.match(d.name).group(1)),
            "dir": d.name,
            "title": one(md, r"^# 第 \d+ 章 · (.+)$", re.M) or d.name,
            "status": (one(md, r"\*\*状态\*\*:\s*([^—\n]+)") or "?").strip(),
            "planned": int(one(md, r"\*\*计划篇幅\*\*: 约 (\d+) 字") or 0),
            "lab": one(md, r"\*\*本章 Lab\*\*: (.+)") or "无",
            "measured": prose_chars(body),
        })
    return out


def prose_chars(body: str) -> int:
    """Count CJK characters in prose paragraphs only.

    Bullet lists, tables, headings, blockquotes and fenced code are excluded: an
    outline's checklist is a plan, and counting it would report a book as 6%
    written when no chapter has a sentence of exposition in it. The number this
    returns is meant to go up only when somebody writes paragraphs.
    """
    total, in_fence = 0, False
    for line in body.splitlines():
        s = line.strip()
        if s.startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence or not s:
            continue
        if s[0] in "-#>|" or re.match(r"^\d+\.", s):
            continue
        total += len(CJK.findall(s))
    return total


def render_progress(chapters: list[dict], part_of: dict[int, str]) -> str:
    count = lambda s: sum(1 for c in chapters if c["status"] == s)  # noqa: E731
    planned = sum(c["planned"] for c in chapters)
    measured = sum(c["measured"] for c in chapters)
    labs = sum(1 for c in chapters if not c["lab"].startswith("无"))
    pct = f"{measured * 100 / planned:.1f}%" if planned else "n/a"

    lines = [
        BEGIN + " — 由 scripts/probe.py --progress 生成，不要手改 -->",
        "",
        "| 指标 | 值 | 说明 |",
        "|---|---|---|",
        f"| 章节总数 | {len(chapters)} | 结构与要点清单已定 |",
        f"| 已复核 | {count('已复核')} | 冷读挑过错，可交付 |",
        f"| 已写 | {count('已写')} | 事实标了来源类型，Lab 的代码跑过 |",
        f"| 草稿 | {count('草稿')} | 正文成形，事实未核、代码未跑 |",
        f"| 大纲 | {count('大纲')} | 只有要点清单，没有成章正文 |",
        f"| 计划字数 | {planned} | 各章元信息里的计划值之和 |",
        f"| 实测字数（CJK） | {measured} | 只数各章正文汉字，不含代码块、表格、元信息 |",
        f"| 完成比例 | {pct} | 实测 ÷ 计划，按汉字计 |",
        f"| Lab 总数 | {labs} | 全书的 Lab 定义数 |",
        "",
        "| 章 | 部分 | 标题 | 状态 | 计划 | 实测 CJK | Lab |",
        "|---|---|---|---|---|---|---|",
    ]
    for c in chapters:
        lines.append(
            f"| {c['num']} | {part_of.get(c['num'], '?').split(' · ')[0]} | "
            f"[{c['title']}](../{c['dir']}/index.md) | {c['status']} | "
            f"{c['planned']} | {c['measured']} | {'有' if not c['lab'].startswith('无') else '—'} |"
        )
    lines += ["", END]
    return "\n".join(lines)


def write_progress(block: str) -> bool:
    md = PROGRESS.read_text(encoding="utf-8")
    start, end = md.find(BEGIN), md.find(END)
    if start < 0 or end < 0:
        raise SystemExit("progress.md: markers not found")
    end += len(END)
    new = md[:start] + block + md[end:]
    if new == md:
        return False
    PROGRESS.write_text(new, encoding="utf-8")
    return True


def main() -> int:
    quiet = "--quiet" in sys.argv
    problems: list[str] = []

    summary = (SRC / "SUMMARY.md").read_text(encoding="utf-8")
    for _, target in re.findall(r"\[([^\]]+)\]\(([^)]+)\)", summary):
        if not (SRC / target).exists():
            problems.append(f"SUMMARY.md: link target missing: {target}")

    chapters = read_chapters()
    parts, part_of = read_summary()

    for c in chapters:
        md = (SRC / c["dir"] / "index.md").read_text(encoding="utf-8")
        for token in REQUIRED_BLOCK:
            if token not in md:
                problems.append(f"{c['dir']}: opening block missing {token}")
        problems += check_tables(md, c["dir"])

    for extra in ["index.md", "SUMMARY.md"] + [f"appendix/{p.name}" for p in (SRC / "appendix").glob("*.md")]:
        p = SRC / extra
        if p.exists():
            problems += check_tables(p.read_text(encoding="utf-8"), extra)

    if "--progress" in sys.argv and PROGRESS.exists():
        changed = write_progress(render_progress(chapters, part_of))
        if not quiet:
            print(f"progress page  {'rewritten' if changed else 'unchanged'}")

    if not quiet:
        print(f"chapters       {len(chapters)}")
        print(f"parts          {len(parts)}")
        print(f"labs           {sum(1 for c in chapters if not c['lab'].startswith('无'))}")
        print(f"planned words  {sum(c['planned'] for c in chapters)}  (planning values, not measured)")
        print(f"measured words {sum(c['measured'] for c in chapters)}  (CJK chars in chapter bodies)")
        by_status: dict[str, int] = {}
        for c in chapters:
            by_status[c["status"]] = by_status.get(c["status"], 0) + 1
        print("status         " + ", ".join(f"{k}={v}" for k, v in sorted(by_status.items())))

    if problems:
        print(f"\n{len(problems)} problem(s):")
        for p in problems:
            print("  " + p)
        return 1

    print("\nclean")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
