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
    import torch

    return {"python": platform.python_version(), "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}


def verdict_of(criteria: dict, measured: dict) -> tuple[str, float]:
    """pass only if every criterion is met; gap = worst margin."""
    if not criteria:
        raise EvidenceError("no acceptance criteria: a run without a bar cannot pass")
    gaps = []
    for k, bar in criteria.items():
        if k not in measured:
            raise EvidenceError(f"criterion {k!r} has no measured value")
        gaps.append(float(measured[k]) - float(bar))
    return ("pass" if all(g >= 0 for g in gaps) else "fail"), round(min(gaps), 4)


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

    def set_acceptance(self, criteria: dict, measured: dict) -> "Run":
        verdict, gap = verdict_of(criteria, measured)
        self.doc["acceptance"] = {"criteria": criteria, "measured": measured,
                                  "verdict": verdict, "gap": gap}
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
    return doc
