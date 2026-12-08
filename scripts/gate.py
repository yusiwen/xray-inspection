#!/usr/bin/env python3
"""The book's quality gate: are the references and numbers still valid claims?

`scripts/probe.py` answers "is the structure intact" (links, table shapes, counts).
This answers the harder question: **can every external statement in the book be
traced to a registered source, and does the page still say what the registry says?**

Four things it checks that a spell-checker cannot:

1. **Facts registry** (`facts/refs.toml`, `facts/numbers.toml`): every reference has a
   kind, a url (unless it is a judgement), a quote, and a verification date that has not
   passed its recheck_by. Numbers point at a reference that exists.
2. **Citations resolve, both ways**: every `{R1}` in the prose names a registered
   reference, and every registered reference is cited at least once. A registry entry
   nobody cites is a dead claim; a citation nobody registered is an unwritten source.
3. **Value drift**: each registered number carries `expect` strings that must still be
   found verbatim on the page that cites it. Correcting 1905 to 1950 in the prose, or
   deleting the sentence, turns the gate red. This is the check that catches the most
   common real defect in a book like this: one place fixed, another left behind.
4. **Progress page in sync**: the generated region must equal what probe.py renders now,
   so the progress table cannot be hand-edited into optimism.

And two mechanical scans that this book has already needed once each: Chinese prose
using ASCII quotation marks, and table rows whose pipe count disagrees with the header.

What it does **not** do, stated here so nobody mistakes green for true:

- It does not prove a number is correct. It proves the page still says what was
  registered on the date in `verified`. Re-reading the source and moving that date
  forward is a human act; the gate only refuses to let a stale date pass silently.
- It does not notice a number that was never registered. A sentence quoting a figure
  with no `{Rn}` is invisible to it. The discipline is in conventions.md: external
  numbers get registered first, then written.
- It cannot tell whether a paper's own claim is right, or whether a licence page will
  change tomorrow. `recheck_by` exists because that is the only honest answer.

Usage:  python3 scripts/gate.py [--selftest] [--quiet]
Exit:   0 clean, 1 defects found
"""

from __future__ import annotations

import hashlib
import json
import datetime as dt
import re
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import probe  # noqa: E402  (same directory, imported for the progress renderer)

ROOT = HERE.parent
KINDS = {"dataset", "paper", "standard", "industry", "secondary", "judgement", "tool"}
NEEDS_URL = KINDS - {"judgement"}
REF_FIELDS = ["id", "kind", "title", "url", "verified", "recheck_by", "quote"]
REQ_FIELDS = ["id", "ref", "page", "expect"]
CITE = re.compile(r"\{([A-Z]\d+)\}")
CJK = re.compile(r"[\u4e00-\u9fff]")
CACHE: list[str] = []


def note(msg: str) -> None:
    CACHE.append(msg)


# --------------------------------------------------------------------------- helpers


def md_files(root: Path) -> list[Path]:
    """Enumerate the git index when there is one, else the filesystem.

    The promise is about what is committed: an ignored local file is not a defect,
    while a new file that has not been added yet still is (see repo-verification-gate).
    """
    try:
        out = subprocess.run(
            ["git", "-C", str(root), "ls-files", "-z", "--cached", "--others", "--exclude-standard", "*.md"],
            capture_output=True, text=True, check=True,
        ).stdout
        if out:
            return [root / p for p in out.split("\0") if p]
    except (OSError, subprocess.CalledProcessError):
        pass
    return sorted((root / "src").rglob("*.md"))


def strip_code(md: str) -> str:
    """Blank out fenced blocks and inline code spans, keeping line numbers aligned.

    Code is not prose: an id inside backticks (`{R99}`) is an example rather than a
    citation, and a quote character inside a code sample is not a typography defect.
    Dropping the lines would be simpler and would make every reported line number
    wrong, so fenced lines become empty strings instead.
    """
    out, fence = [], False
    for line in md.splitlines():
        if line.lstrip().startswith("```"):
            fence = not fence
            out.append("")
            continue
        out.append("" if fence else re.sub(r"`[^`]*`", "", line))
    return "\n".join(out)


def parse_date(s: str) -> dt.date | None:
    try:
        return dt.date.fromisoformat(s)
    except (TypeError, ValueError):
        return None


# ---------------------------------------------------------------------------- checks


def check_refs(root: Path) -> tuple[dict, list[str]]:
    bad: list[str] = []
    path = root / "facts" / "refs.toml"
    if not path.exists():
        return {}, [f"facts/refs.toml: missing"]
    refs = {}
    for r in tomllib.loads(path.read_text(encoding="utf-8")).get("ref", []):
        rid = r.get("id", "?")
        for f in REF_FIELDS:
            if f not in r:
                bad.append(f"facts/refs.toml: {rid} missing field {f}")
        if rid in refs:
            bad.append(f"facts/refs.toml: duplicate id {rid}")
        kind = r.get("kind", "")
        if kind not in KINDS:
            bad.append(f"facts/refs.toml: {rid} kind {kind!r} not in {sorted(KINDS)}")
        if kind in NEEDS_URL and not r.get("url", "").startswith("http"):
            bad.append(f"facts/refs.toml: {rid} kind={kind} needs an http(s) url")
        v, rc = parse_date(r.get("verified", "")), parse_date(r.get("recheck_by", ""))
        if not v:
            bad.append(f"facts/refs.toml: {rid} verified must be ISO date, got {r.get('verified')!r}")
        if not rc:
            bad.append(f"facts/refs.toml: {rid} recheck_by must be ISO date, got {r.get('recheck_by')!r}")
        elif rc < dt.date.today():
            bad.append(
                f"facts/refs.toml: {rid} recheck_by {rc} has passed — reopen {r.get('url') or 'the source'}, "
                f"confirm it still says what quote says, then move both dates forward"
            )
        if v and rc and rc <= v:
            bad.append(f"facts/refs.toml: {rid} recheck_by must be after verified")
        if len(r.get("quote", "")) < 20:
            bad.append(f"facts/refs.toml: {rid} quote too short to be evidence")
        refs[rid] = r
    return refs, bad


def check_numbers(root: Path, refs: dict) -> list[str]:
    bad: list[str] = []
    path = root / "facts" / "numbers.toml"
    if not path.exists():
        return [f"facts/numbers.toml: missing"]
    seen = set()
    for n in tomllib.loads(path.read_text(encoding="utf-8")).get("number", []):
        nid = n.get("id", "?")
        for f in REQ_FIELDS:
            if f not in n:
                bad.append(f"facts/numbers.toml: {nid} missing field {f}")
        if nid in seen:
            bad.append(f"facts/numbers.toml: duplicate id {nid}")
        seen.add(nid)
        if n.get("ref") not in refs:
            bad.append(f"facts/numbers.toml: {nid} ref {n.get('ref')!r} is not in refs.toml")
        page = root / n.get("page", "")
        if not page.exists():
            bad.append(f"facts/numbers.toml: {nid} page {n.get('page')!r} does not exist")
            continue
        text = page.read_text(encoding="utf-8")
        for want in n.get("expect", []):
            if want not in text:
                bad.append(
                    f"{n.get('page')}:{nid} expects {want!r} and it is gone — either the number drifted "
                    f"or the sentence was cut; fix one of them, do not delete the expectation"
                )
    return bad


def check_citations(root: Path, refs: dict) -> list[str]:
    bad: list[str] = []
    cited: dict[str, int] = {}
    for p in md_files(root):
        text = strip_code(p.read_text(encoding="utf-8"))
        for i, line in enumerate(text.splitlines(), 1):
            for m in CITE.finditer(line):
                rid = m.group(1)
                cited[rid] = cited.get(rid, 0) + 1
                if rid not in refs:
                    bad.append(f"{p.relative_to(root)}:{i}: citation {{{rid}}} is not registered in facts/refs.toml")
    for rid in refs:
        if rid not in cited and not refs[rid].get("cite_only_in_facts"):
            bad.append(f"facts/refs.toml: {rid} is registered but never cited — dead entry or a forgotten marker")
    return bad


def check_progress(root: Path) -> list[str]:
    page = root / "src" / "appendix" / "progress.md"
    if not page.exists():
        return []
    probe.SRC = root / "src"
    want = probe.render_progress(probe.read_chapters(), probe.read_summary()[1])
    md = page.read_text(encoding="utf-8")
    start, end = md.find(probe.BEGIN), md.find(probe.END)
    if start < 0 or end < 0:
        return ["src/appendix/progress.md: generation markers missing"]
    if md[start:end + len(probe.END)] != want:
        return ["src/appendix/progress.md: generated region is out of sync with the tree — run scripts/probe.py --progress"]
    return []


def check_charset(root: Path) -> list[str]:
    """ASCII punctuation in Chinese prose: the defect this book has already shipped once."""
    bad = []
    for p in md_files(root):
        rel = p.relative_to(root)
        for i, line in enumerate(strip_code(p.read_text(encoding="utf-8")).splitlines(), 1):
            for j, ch in enumerate(line):
                if ch not in "'\",;:":
                    continue
                before = line[j - 1] if j else ""
                after = line[j + 1] if j + 1 < len(line) else ""
                if CJK.search(before) or CJK.search(after):
                    bad.append(f"{rel}:{i}:{j + 1}: rule=ascii-punct-in-cjk {ch!r} next to Chinese text — use 「」 “” ，；：")
                    break  # one finding per line is enough to fix that line
    return bad[:20] + ([f"... and {len(bad) - 20} more charset findings"] if len(bad) > 20 else [])


def check_tables(root: Path) -> list[str]:
    bad = []
    for p in md_files(root):
        rel = p.relative_to(root)
        in_fence, header = False, None
        for i, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            if line.lstrip().startswith("```"):
                in_fence = not in_fence
                continue
            if in_fence:
                continue
            if not line.strip().startswith("|"):
                header = None
                continue
            n = line.count("|")
            if header is None:
                header = n
            elif n != header:
                bad.append(f"{rel}:{i}: table row has {n} pipes, header has {header}")
    return bad


def check_summary_links(root: Path) -> list[str]:
    summary = root / "src" / "SUMMARY.md"
    if not summary.exists():
        return []
    bad = []
    for _, target in re.findall(r"\[([^\]]+)\]\(([^)]+)\)", summary.read_text(encoding="utf-8")):
        if not (root / "src" / target).exists():
            bad.append(f"src/SUMMARY.md: link target missing: {target}")
    return bad


def check_page_links(root: Path) -> list[str]:
    """页内相对链接必须相对这一页自己的目录解析得到。

    这条规矩的由来是一次真实的坏页面：分部分首页写在 `src/part2-.../index.md`，
    里面的章节链接却按书根写（`09-digital-image-and-levels/index.md`）。mdBook 照
    源文件原样输出，于是浏览器请求 `part2-.../09-.../index.html`，落进 404。
    34 个链接、7 个分部分页，全都没人发现——因为它们既不在 SUMMARY 里，也不是
    「链接目标不存在」，而是「相对谁不存在」。

    SUMMARY.md 不在此列：它的链接本来就相对 `src/`。
    """
    bad: list[str] = []
    for p in md_files(root):
        if p.name == "SUMMARY.md" or p.suffix != ".md":
            continue
        rel = p.relative_to(root)
        if rel.parts[0] != "src":
            continue
        text = strip_code(p.read_text(encoding="utf-8"))
        for i, line in enumerate(text.splitlines(), 1):
            for m in re.finditer(r"\]\(([^)\s]+)\)", line):
                target = m.group(1)
                if target.startswith(("http://", "https://", "mailto:", "#", "/")):
                    continue
                path = target.split("#", 1)[0].split("?", 1)[0]
                if not path:
                    continue
                resolved = (p.parent / path)
                if path.endswith("/"):
                    resolved = resolved / "index.md"
                if not resolved.exists():
                    hint = ""
                    rootward = root / "src" / path
                    if rootward.exists():
                        hint = f" — 目标相对书根存在，这里应写 ../{path}"
                    bad.append(f"{rel}:{i}: link target resolves nowhere: {target}{hint}")
    return bad[:20] + ([f"... and {len(bad) - 20} more link findings"] if len(bad) > 20 else [])


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_figure_placement(root: Path) -> list[str]:
    """图必须出现在它被提到的地方附近，图注必须紧跟着图。

    这条规则的由来是第 14 章：正文在章首写「入库（图 14-1）」，图却排在
    180 行之后的要点 6 开头——读者按图号去找，翻两屏都找不到。SVG 图没有
    链接可点，图号就是唯一的线索，所以距离本身就是缺陷。

    80 行的上限是判断值：mdBook 正文一屏约 50–60 行，超过 80 行读者已经
    翻过一屏，这张图就不再是「跟着那句话」的了。
    """
    bad: list[str] = []
    for p in md_files(root):
        if p.suffix != ".md" or p.name == "SUMMARY.md":
            continue
        rel = p.relative_to(root)
        lines = p.read_text(encoding="utf-8").splitlines()
        caps: dict[str, int] = {}
        for i, line in enumerate(lines, 1):
            m = re.match(r"(图 \d+-\d+) ·", line.strip())
            if m and m.group(1) not in caps:
                caps[m.group(1)] = i
        for i, line in enumerate(lines, 1):
            s = line.strip()
            # 图注行、SVG 内的文字、aria-label 都不是「引用」
            if s.startswith("图 ") or "<text" in line or "aria-label" in line:
                continue
            for m in re.finditer(r"图 (\d+-\d+)", line):
                tag = f"图 {m.group(1)}"
                at = caps.get(tag)
                if at is None:
                    bad.append(f"{rel}:{i}: 引用了 {tag}，但全章没有它的图注")
                elif abs(at - i) > 80:
                    bad.append(f"{rel}:{i}: {tag} 的图注在 {at} 行，相距 {abs(at-i)} 行"
                               "（图要跟着提到它的那句）")
        # 图注必须紧跟在 <figure> 或图片行之后
        for tag, at in caps.items():
            window = lines[max(0, at - 5):at - 1]
            if not any("</figure>" in w or "</svg>" in w
                       or re.search(r"!\[[^\]]*\]\([^)]*\.png\)", w) for w in window):
                bad.append(f"{rel}:{at}: {tag} 的图注上方 3 行内没有 figure 或图片行")
    return bad[:20]


def check_figures(root: Path) -> list[str]:
    """正文引用的真实图像必须能追到来源：在 manifest 里、sha256 对得上、图注带引用标记。

    二进制文件不能 diff，所以「这张图是从哪张原图怎么裁的」只能靠
    `scripts/figures.py` 与 `src/figures/manifest.json` 保存。这条检查防的是三件事：
    图被换掉没人知道、图被手工截了一张塞进来、图注里没有数据来源（读者无法回查原图）。
    """
    man_path = root / "src" / "figures" / "manifest.json"
    # 没有 manifest 也要往下查：图存在却查不到来源，和文件缺失是两种不同的错
    manifest = {}
    referenced: set[str] = set()
    if man_path.exists():
        manifest = {f["name"]: f for f in json.loads(man_path.read_text(encoding="utf-8"))["figures"]}
    bad: list[str] = []
    for p in md_files(root):
        if p.suffix != ".md" or p.name == "SUMMARY.md":
            continue
        rel = p.relative_to(root)
        lines = strip_code(p.read_text(encoding="utf-8")).splitlines()
        for i, line in enumerate(lines, 1):
            for m in re.finditer(r"!\[[^\]]*\]\(([^)\s]+\.png)\)", line):
                target = m.group(1)
                path = (p.parent / target).resolve()
                name = path.name
                if not path.exists():
                    bad.append(f"{rel}:{i}: figure missing: {target}")
                    continue
                entry = manifest.get(name)
                if entry is None:
                    bad.append(f"{rel}:{i}: {name} 不在 src/figures/manifest.json（用 scripts/figures.py 生成）")
                    continue
                if _sha256(path) != entry["sha256"]:
                    bad.append(f"{rel}:{i}: {name} 与 manifest 的 sha256 不一致——图被改过或换过")
                    continue
                caption = next((l for l in lines[i:] if l.strip()), "")
                if "{R" not in caption:
                    bad.append(f"{rel}:{i}: {name} 的图注缺少来源标记 {{Rn}}")
                referenced.add(name)
    # 生成了却没人用的图同样是缺陷：manifest 会慢慢变成垃圾场
    unused = sorted(set(manifest) - referenced)
    for name in unused:
        bad.append(f"src/figures/manifest.json: {name} 已生成但正文没有引用")
    return bad[:20] + ([f"... and {len(bad) - 20} more figure findings"] if len(bad) > 20 else [])


def check_all(root: Path) -> list[str]:
    refs, bad = check_refs(root)
    bad += check_numbers(root, refs)
    bad += check_citations(root, refs)
    bad += check_progress(root)
    bad += check_charset(root)
    bad += check_tables(root)
    bad += check_summary_links(root)
    bad += check_page_links(root)
    bad += check_figures(root)
    bad += check_figure_placement(root)
    return bad


# -------------------------------------------------------------------------- selftest


CLEAN_REF = """
[[ref]]
id = "R1"
kind = "dataset"
title = "test dataset"
url = "https://example.org/data"
verified = "2026-12-06"
recheck_by = "2099-01-01"
quote = "This is a long enough quote to count as evidence for the test fixture."
"""

CLEAN_NUM = """
[[number]]
id = "N01"
ref = "R1"
page = "src/01-a/index.md"
expect = ["1905 张"]
"""


def fixture(tmp: Path, refs: str = CLEAN_REF, nums: str = CLEAN_NUM, page_body: str | None = None) -> Path:
    """A miniature book: one chapter page, one registry pair, a matching progress block."""
    (tmp / "facts").mkdir(parents=True)
    (tmp / "facts" / "refs.toml").write_text(refs, encoding="utf-8")
    (tmp / "facts" / "numbers.toml").write_text(nums, encoding="utf-8")
    (tmp / "src" / "01-a").mkdir(parents=True)
    body = page_body if page_body is not None else "# 第 1 章 · 测试\n\n> - **状态**: 大纲 —\n\n## 要点\n\n- [ ] 规模是 1905 张{R1}，引用正确。\n"
    (tmp / "src" / "01-a" / "index.md").write_text(body, encoding="utf-8")
    (tmp / "src" / "SUMMARY.md").write_text("# Summary\n\n- [第 1 章 · 测试](01-a/index.md)\n", encoding="utf-8")
    probe.SRC = tmp / "src"
    block = probe.render_progress(probe.read_chapters(), probe.read_summary()[1])
    (tmp / "src" / "appendix").mkdir()
    (tmp / "src" / "appendix" / "progress.md").write_text("# 进度\n\n" + block + "\n", encoding="utf-8")
    return tmp


def selftest() -> int:
    cases = []

    def case(name: str, expect: str, **kw):
        cases.append((name, expect, kw))

    case("clean tree", "", )
    case("dangling citation", "citation {R99} is not registered", page_body="# 第 1 章 · 测试\n\n> - **状态**: 大纲 —\n\n## 要点\n\n- [ ] 某个数{R99}。\n")
    case("value drifted on the page", "expects '1905 张' and it is gone",
         page_body="# 第 1 章 · 测试\n\n> - **状态**: 大纲 —\n\n## 要点\n\n- [ ] 规模是 1950 张{R1}。\n")
    case("stale recheck_by", "recheck_by 2020-01-01 has passed",
         refs=CLEAN_REF.replace("2099-01-01", "2020-01-01"))
    case("dataset without url", "needs an http(s) url",
         refs=CLEAN_REF.replace('url = "https://example.org/data"', 'url = ""'))
    case("registered but uncited", "R1 is registered but never cited",
         page_body="# 第 1 章 · 测试\n\n> - **状态**: 大纲 —\n\n## 要点\n\n- [ ] 没有引用。\n")
    case("ascii quote in chinese", "rule=ascii-punct-in-cjk",
         page_body="# 第 1 章 · 测试\n\n> - **状态**: 大纲 —\n\n## 要点\n\n- [ ] 把'缺陷检测'分成 1905 张{R1}。\n")
    case("table pipe mismatch", "table row has 4 pipes, header has 3",
         page_body="# 第 1 章 · 测试\n\n| a | b |\n|---|---|\n| 1905 张 | x | y |{R1}\n")
    case("summary link dangling", "link target missing", page_body="# 第 1 章 · 测试\n\n- [ ] 1905 张{R1}。\n")
    # 分部分首页写错过的那一类：链接按书根写，但页面在自己的目录里
    case("figure cited far from where it sits", "图要跟着提到它的那句",
         page_body="# 第 1 章 · 测试\n\n> - **状态**: 大纲 —\n\n## 要点\n\n"
                   "- [ ] 规模 1905 张{R1}，见（图 1-1）。\n\n"
                   + "\n".join(f"填充行 {i}" for i in range(90))
                   + "\n\n<figure>\n<svg viewBox=\"0 0 10 10\"></svg>\n</figure>\n\n"
                     "图 1-1 · 一张示意图。\n")
    case("figure without manifest entry", "figure missing",
         page_body="# 第 1 章 · 测试\n\n> - **状态**: 大纲 —\n\n## 要点\n\n"
                   "- [ ] 规模 1905 张{R1}。\n\n![图 1-1 · 一张图](../figures/none.png)\n\n图 1-1 · 说明{R1}。\n")
    case("link relative to the book root", "link target resolves nowhere",
         page_body="# 第 1 章 · 测试\n\n> - **状态**: 大纲 —\n\n## 要点\n\n"
                   "- [ ] 见[下一章](01-a/index.md)，规模 1905 张{R1}。\n")

    failures = 0
    for name, expect, kw in cases:
        with tempfile.TemporaryDirectory() as td:
            root = fixture(Path(td), **kw)
            if name == "summary link dangling":
                (root / "src" / "SUMMARY.md").write_text("# Summary\n\n- [x](01-b/index.md)\n", encoding="utf-8")
            problems = check_all(root)
            joined = "\n".join(problems)
            ok = (expect == "" and not problems) or (expect and expect in joined)
            print(f"  [{'ok' if ok else 'FAIL'}] {name}: {len(problems)} finding(s)")
            if not ok:
                failures += 1
                print(f"        expected {expect!r} in:\n        " + "\n        ".join(problems or ["<none>"]))
    print(f"  selftest: {len(cases) - failures}/{len(cases)} cases behaved as designed")
    return 1 if failures else 0


# ------------------------------------------------------------------------------ main


def main(argv: list[str]) -> int:
    if "--selftest" in argv:
        return selftest()

    problems = check_all(ROOT)
    if "--quiet" not in argv:
        refs, _ = check_refs(ROOT)
        nums = tomllib.loads((ROOT / "facts" / "numbers.toml").read_text(encoding="utf-8")).get("number", [])
        stamped = [r for r in refs.values() if r.get("recheck_by")]
        print(f"== quality gate ==")
        print(f"references   {len(refs)}  ({len([r for r in refs.values() if r.get('kind') == 'dataset'])} datasets, "
              f"{len([r for r in refs.values() if r.get('kind') == 'paper'])} papers, "
              f"{len([r for r in refs.values() if r.get('kind') == 'judgement'])} judgements)")
        print(f"numbers      {len(nums)}")
        print(f"recheck_by   earliest {min((r['recheck_by'] for r in stamped), default='—')}")

    if problems:
        print(f"\n{len(problems)} problem(s):")
        for p in problems:
            print("  " + p)
        return 1
    print("\nquality gate clean")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
