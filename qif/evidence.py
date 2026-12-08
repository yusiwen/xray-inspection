"""Evidence bundle: one JSON per run, and a verifier that refuses to trust it.

Every number this project reports has to be re-derivable. That means a run must
record what it ran on (git sha, config hash, dataset manifest), in which
environment, with which seeds, and what it concluded - in a shape a machine can
check. Four report formats grew here by accident (metrics.json, report.md,
multiseed.json, seg-multiseed.json); this is the one that survives.

`verify()` is deliberately paranoid about one specific thing: the acceptance
verdict. A verdict is the only field where a human edit could turn a failed lab
into a shipped one, so it is recomputed from `criteria` and `measured` and any
disagreement is an error.
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import time
from pathlib import Path

from qif import acceptance
from qif.evaluate.base import EvalResult
from qif.schema import file_sha256

SCHEMA = "qif/run@1"


class EvidenceError(RuntimeError):
    """The bundle is internally inconsistent or does not match the data on disk."""


def _git_sha(cwd: Path) -> tuple[str, bool]:
    try:
        sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=cwd,
                             capture_output=True, text=True, check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain"], cwd=cwd,
                                    capture_output=True, text=True).stdout.strip())
        return sha, dirty
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown", True


def env_fingerprint() -> dict:
    """Environment the run happened in.

    torch is optional on purpose. A measure or image-level run needs no training
    dependency, and a bundle that refuses to be written because torch is missing
    cannot describe such a run - which is exactly the run a CPU-only CI job makes.
    """
    out: dict = {"python": platform.python_version()}
    try:
        import torch
    except ModuleNotFoundError:
        return {**out, "torch": "absent", "cuda": None, "device": "cpu"}
    return {**out, "torch": torch.__version__, "cuda": torch.version.cuda,
            "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}


def verdict_of(criteria: dict, measured: dict) -> tuple[str, float]:
    """pass only if every criterion is met; gap = worst margin.

    The arithmetic lives in `qif.acceptance` because a bar is a product decision
    and this module is about a run; the wrapper stays so bundles written before
    that split keep verifying.
    """
    try:
        verdict, gap, _ = acceptance.evaluate(criteria, measured)
    except acceptance.AcceptanceError as e:
        raise EvidenceError(str(e)) from None
    return verdict, gap


class Run:
    """Accumulates one run's evidence, then writes it."""

    def __init__(self, config_path: str | Path, root: str | Path, seeds: list[int] | None = None) -> None:
        self.root = Path(root)
        cfg = Path(config_path)
        self.doc: dict = {
            "schema": SCHEMA,
            "run_id": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "git": dict(zip(("sha", "dirty"), _git_sha(self.root))),
            "env": env_fingerprint(),
            "config": {"path": str(cfg), "sha256": file_sha256(cfg) if cfg.exists() else ""},
            "data": {},
            "seeds": seeds or [],
            "results": [],
            "operating": {},
            "aggregate": {},
            "acceptance": {},
            "artifacts": [],
        }

    def add_data(self, name: str, manifest: dict) -> "Run":
        self.doc["data"][name] = {k: manifest[k] for k in
                                  ("sha", "n_files", "n_bytes", "splits", "skipped", "adapter")
                                  if k in manifest}
        return self

    def add_result(self, r: EvalResult) -> "Run":
        self.doc["results"].append(r.to_dict())
        return self

    def add_artifact(self, role: str, path: str | Path) -> "Run":
        p = Path(path)
        self.doc["artifacts"].append(
            {"role": role, "path": str(p), "sha256": file_sha256(p) if p.exists() else ""})
        return self

    def set_operating(self, d: dict) -> "Run":
        """Store the whole candidate set, not the winner.

        The losers are the audit trail: they are what makes "we chose this rule"
        a decision instead of a preference nobody can check.
        """
        keys = ("schema", "domain", "data_sha", "baseline", "chosen",
                "candidates", "comparison")
        self.doc["operating"] = {k: d[k] for k in keys if k in d}
        return self

    def set_aggregate(self, per_seed: list[dict]) -> "Run":
        """mean ± sd across seeds; also kept per seed in `per_seed`."""
        self.doc["aggregate"] = acceptance.aggregate(per_seed)
        self.doc["per_seed"] = per_seed
        return self

    def set_acceptance(self, criteria: dict, measured: dict) -> "Run":
        crit = acceptance.normalize(criteria)
        verdict, gap, gaps = acceptance.evaluate(criteria, measured)
        self.doc["acceptance"] = {
            "criteria": {m: c.to_dict() for m, c in crit.items()},
            "measured": dict(measured), "gaps": gaps,
            "verdict": verdict, "gap": gap,
            "rows": acceptance.rows(criteria, measured),
        }
        return self

    def write(self, out_dir: str | Path) -> Path:
        d = Path(out_dir)
        d.mkdir(parents=True, exist_ok=True)
        p = d / "run.json"
        p.write_text(json.dumps(self.doc, ensure_ascii=False, indent=1), encoding="utf-8")
        return p


def verify(path: str | Path, check_files: bool = True) -> dict:
    """Check the four things that make a bundle trustworthy. Raises on any failure."""
    p = Path(path)
    if not p.exists():
        raise EvidenceError(f"{p} does not exist")
    doc = json.loads(p.read_text(encoding="utf-8"))

    if doc.get("schema") != SCHEMA:
        raise EvidenceError(f"{p}: schema {doc.get('schema')!r} != {SCHEMA!r}")

    shas = {name: d.get("sha") for name, d in doc.get("data", {}).items()}
    if not shas:
        raise EvidenceError(f"{p}: no data manifest, numbers cannot be tied to inputs")

    for i, r in enumerate(doc.get("results", [])):
        if r.get("data_sha") not in shas.values():
            raise EvidenceError(
                f"{p}: result[{i}] ({r.get('domain')}) cites data_sha {str(r.get('data_sha'))[:12]}… "
                f"which is not any manifest in this run")

    for a in doc.get("artifacts", []):
        if not check_files:
            continue
        ap = Path(a["path"])
        if not ap.is_absolute():
            ap = p.parent / ap
        if not ap.exists():
            raise EvidenceError(f"{p}: artifact {a['role']} missing at {ap}")
        if a.get("sha256") and file_sha256(ap) != a["sha256"]:
            raise EvidenceError(f"{p}: artifact {a['role']} hash mismatch at {ap}")

    _check_operating(p, doc)

    acc = doc.get("acceptance") or {}
    if not acc:
        raise EvidenceError(f"{p}: no acceptance block; a run without a verdict is a draft")
    expected, gap = verdict_of(acc["criteria"], acc["measured"])
    if acc.get("verdict") != expected:
        raise EvidenceError(
            f"{p}: acceptance.verdict says {acc.get('verdict')!r} but criteria/measured "
            f"imply {expected!r} (gap {gap}) - verdict edited by hand?")
    if abs(float(acc.get("gap", 0)) - gap) > 1e-9:
        raise EvidenceError(f"{p}: acceptance.gap {acc.get('gap')} != recomputed {gap}")

    # 逐 seed 的均值是报告里的数，但它必须能回到每个 seed 上：只存均值等于
    # 把方差藏起来，而方差决定了 0.01 的差异算不算结论。
    seeds = doc.get("seeds") or []
    if len(seeds) > 1:
        agg = doc.get("aggregate") or {}
        per_seed = doc.get("per_seed") or []
        if not agg or not per_seed:
            raise EvidenceError(
                f"{p}: {len(seeds)} seeds but no aggregate/per_seed block; "
                f"a mean without its spread is a single number wearing a costume")
        if len(per_seed) != len(seeds):
            raise EvidenceError(
                f"{p}: {len(seeds)} seeds but {len(per_seed)} per-seed rows")
        for metric, m in (acc.get("measured") or {}).items():
            want = round(float(m), 4)
            got = agg.get(metric, {}).get("mean")
            if got is None or abs(float(got) - want) > 1e-9:
                raise EvidenceError(
                    f"{p}: acceptance.measured[{metric!r}]={m} is not the mean of the "
                    f"per-seed values ({got}); the bar is applied to the mean or not at all")
    return doc


def _check_operating(p: Path, doc: dict) -> None:
    """The candidate set is mandatory, and it must be internally ordered."""
    op = doc.get("operating") or {}
    if not op:
        raise EvidenceError(
            f"{p}: no operating block; a threshold without its losing candidates "
            f"cannot be audited (recalibrate with --calibrate)")
    cands = op.get("candidates") or []
    if len(cands) < 2:
        raise EvidenceError(
            f"{p}: operating.candidates holds {len(cands)} rule(s); "
            f"a single rule is a preference, not a calibration")
    chosen = op.get("chosen") or {}
    pairs = {(c.get("rule"), round(float(c.get("threshold", 0)), 6)) for c in cands}
    if (chosen.get("rule"), round(float(chosen.get("threshold", 0)), 6)) not in pairs:
        raise EvidenceError(
            f"{p}: operating.chosen ({chosen.get('rule')} @ {chosen.get('threshold')}) "
            f"is not among the recorded candidates - the winner was edited in")
    if op.get("baseline") not in {c.get("rule") for c in cands}:
        raise EvidenceError(
            f"{p}: operating.baseline {op.get('baseline')!r} is not a candidate; "
            f"a comparison needs a point to be compared against")
    if len(op.get("comparison") or []) != len(cands):
        raise EvidenceError(
            f"{p}: comparison has {len(op.get('comparison') or [])} rows for "
            f"{len(cands)} candidates")
