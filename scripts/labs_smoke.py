#!/usr/bin/env python3
"""Run every lab's self-test and report one line each.

The book says each Lab has an executable acceptance criterion. That claim is
either true or it is decoration, so it is checked here and wired into
verify.sh: a lab that cannot run turns the gate red.

Contract a lab directory owes this script:
  labs/NN-slug/labN_*.py       runnable with the repo venv, no arguments
  exit code 0 = the acceptance criterion passed, non-zero = it did not
  --selftest is passed when the file accepts it; otherwise it runs bare

The venv is invoked with PYTHONPATH stripped: on this host PYTHONPATH points at
another interpreter's site-packages, which shadows the venv's numpy and makes
every import fail with a mismatch that looks like a broken install.

A lab whose source imports torch runs only where torch is installed. Without it
the lab is reported as [SKIP] and named in the summary, never as a pass: CI has no
600 MB wheel and no GPU, and "14 ran, 2 skipped for lack of torch" is a true
sentence where "16 passed" would not be.

Usage:  python3 scripts/labs_smoke.py [--quiet] [--only N]
Exit:   0 all pass (skips allowed), 1 any failure or missing lab
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LABS = ROOT / "labs"
TIMEOUT = 300


EXPECTED = 16  # the book declares Lab 1..16; a missing one is a defect, not a gap

# Lab -> chapter that carries its code. The book promises the two are one file;
# this table is what makes that promise checkable.
LAB_CHAPTER = {
    1: "02-environment-and-first-image", 2: "06-what-gray-means",
    3: "08-inspectors-and-standards", 4: "09-digital-image-and-levels",
    5: "11-frequency-and-orientation", 6: "12-morphology-and-measurement",
    7: "13-registration-and-templates", 8: "15-annotation-spec-and-quality",
    9: "16-tiling-and-remapping", 10: "19-object-detection",
    11: "20-segmentation-and-measurement", 12: "21-anomaly-detection",
    13: "24-metrics", 14: "28-class-b-cord-geometry",
    15: "31-fusion-and-review-ui", 16: "34-rollout-strategy",
}


def _norm(text: str) -> str:
    return "\n".join(l.rstrip() for l in text.strip().splitlines())


def check_sync() -> list[str]:
    """The lab file and the chapter's ```python block must be the same code.

    Two chapters legitimately carry more than one block (Lab 10 concatenates
    two, Lab 11 has an extra four-line KSDD2 fragment that is not standalone),
    so for those the lab must be a subset of the chapter's code rather than
    equal to it. Everything else must match exactly.
    """
    bad = []
    for num, chapter in sorted(LAB_CHAPTER.items()):
        d = next((p for p in LABS.iterdir() if p.is_dir() and p.name.startswith(f"{num:02d}-")), None)
        if not d:
            continue
        f = next(iter(sorted(d.glob("lab*.py"))), None)
        if not f:
            continue
        page = ROOT / "src" / chapter / "index.md"
        if not page.exists():
            bad.append(f"Lab {num}: chapter {chapter} does not exist")
            continue
        blocks = re.findall(r"```python\n(.*?)```", page.read_text(encoding="utf-8"), re.S)
        lab, joined = _norm(f.read_text(encoding="utf-8")), _norm("\n".join(blocks))
        if lab == joined:
            continue
        if len(blocks) > 1 and all(l in joined for l in lab.splitlines() if l.strip()):
            continue
        bad.append(f"Lab {num}: {f.name} drifts from {chapter} (chapter has {len(blocks)} code block(s))")
    return bad


def find_labs() -> tuple[list[tuple[str, Path]], list[str]]:
    """Return (runnable labs, missing lab numbers).

    A lab directory either holds a labN_*.py that passes by exiting 0, or a
    NO_CODE.md explaining why the exercise has no code (Lab 16 is a document
    template). Silence is treated as missing: a declared lab that nobody can
    find is exactly the kind of promise this repo is supposed to keep.
    """
    out, present = [], set()
    for d in sorted(p for p in LABS.iterdir() if p.is_dir()):
        m = re.match(r"^(\d{2})-", d.name)
        if not m:
            continue
        num = int(m.group(1))
        scripts = sorted(p for p in d.glob("lab*.py") if p.name != "__init__.py")
        if scripts:
            # A lab may ship more than one script (Lab 10 now has a trainer and an
            # evaluator). Every one of them must pass; the book only quotes the
            # code of the one it prints, which is what check_sync compares.
            for sc in scripts:
                out.append((f"{d.name}/{sc.name}", sc))
            present.add(num)
        elif (d / "NO_CODE.md").exists():
            present.add(num)
    missing = [f"Lab {n}" for n in range(1, EXPECTED + 1) if n not in present]
    return out, missing


def python() -> str:
    venv = ROOT / ".venv" / "bin" / "python"
    return str(venv) if venv.exists() else sys.executable


def needs_torch(script: Path) -> bool:
    """A lab directory is one program split across files: lab10_eval imports eval,
    which imports torch, even though the entry script never names it. Scan the
    whole directory rather than the entry file."""
    for f in script.parent.rglob("*.py"):
        if "import torch" in f.read_text(encoding="utf-8", errors="ignore"):
            return True
    return False


def torch_available() -> bool:
    """Ask the interpreter that will run the labs, not this one: the answer must
    describe the environment the scripts get, and locally that is the venv."""
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    r = subprocess.run([python(), "-c", "import torch"], env=env, capture_output=True, text=True)
    return r.returncode == 0


def run_one(script: Path) -> tuple[int, str, float]:
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    # Each lab picks its own no-data mode; the smoke runner only needs to know
    # which flag that is. A lab that needs neither runs bare.
    body = script.read_text(encoding="utf-8", errors="ignore")
    flag = next((f for f in ("--selftest", "--synthetic", "--demo") if f in body), None)
    cmd = [python(), str(script)] + ([flag] if flag else [])
    t0 = time.time()
    try:
        r = subprocess.run(cmd, cwd=script.parent, env=env, capture_output=True, text=True, timeout=TIMEOUT)
        code = r.returncode
        tail = (r.stdout.strip().splitlines() or [""])[-1]
        if code != 0 and r.stderr.strip():
            tail = r.stderr.strip().splitlines()[-1]
    except subprocess.TimeoutExpired:
        code, tail = 124, f"timeout after {TIMEOUT}s"
    return code, tail[:110], time.time() - t0


def main(argv: list[str]) -> int:
    quiet = "--quiet" in argv
    only = None
    if "--only" in argv:
        only = argv[argv.index("--only") + 1].zfill(2)

    synced = check_sync()
    labs, missing = find_labs()
    if only:
        labs = [l for l in labs if l[0].startswith(only)]

    has_torch = torch_available()
    failures = []
    skipped = []
    rows = []
    for name, script in labs:
        if not has_torch and needs_torch(script):
            rows.append((name, -1, "needs torch, not installed", 0.0))
            skipped.append(name)
            continue
        code, tail, secs = run_one(script)
        # A script can reach torch through a sibling module, so the source scan
        # above is a hint, not proof; the import error is proof.
        if code != 0 and not has_torch and "No module named 'torch'" in tail:
            rows.append((name, -1, "needs torch, not installed", secs))
            skipped.append(name)
            continue
        rows.append((name, code, tail, secs))
        if code != 0:
            failures.append(name)

    if not quiet:
        width = max((len(r[0]) for r in rows), default=10)
        for name, code, tail, secs in rows:
            if code == -1:
                mark = "SKIP"
            else:
                mark = "ok  " if code == 0 else f"FAIL({code})"
            print(f"{name:<{width}}  {mark:9} {secs:5.1f}s  {tail}")
        ran = len(labs) - len(skipped)
        print(f"\n{ran - len(failures)}/{ran} scripts passed"
              + (f", {len(skipped)} skipped (no torch): " + ", ".join(skipped) if skipped else ""))
    elif skipped:
        # Quiet mode still names what it did not run: verify.sh calls this with
        # --quiet, and a CI log that says only "ok" would hide the gap.
        print(f"labs: {len(labs) - len(skipped)} ran, {len(skipped)} skipped (no torch): "
              + ", ".join(skipped))

    if not quiet:
        print(f"code sync: {len(LAB_CHAPTER) - len(synced)}/{len(LAB_CHAPTER)} labs match their chapter")
    for b in synced:
        print(b)
    if missing:
        print("missing or unaccounted for: " + ", ".join(missing))
    if failures or missing or synced:
        if failures:
            print("failed: " + ", ".join(failures))
        return 1
    if not rows:
        print("no labs found")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
