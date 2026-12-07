"""Operating points: the number that decides, and the domain it belongs to.

This module exists because of a measurement, not a preference. The tyre detector
moved to weld radiographs still ranked defects above OK at AUC 0.870 - and at the
tyre-calibrated threshold of 0.508 it flagged exactly nothing, defects included.
A framework that lets a threshold travel between domains will produce that
failure silently, in production, looking like an improvement in quality.

So: an operating point carries the domain and the data hash it was calibrated on,
and `require()` refuses anything else.

Second lesson, also measured: picking the threshold that maximises validation
Dice inside a false-alarm budget lost 0.049 Dice against a flat 0.50 across three
seeds, because 349 validation images hold only 49 defects and an argmax over a
noisy statistic picks the tail. Hence `candidates()` returns several rules rather
than assuming the clever one wins.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np


class UncalibratedDomain(RuntimeError):
    """No operating point matches this domain and data hash."""


@dataclass
class OperatingPoint:
    domain: str
    data_sha: str
    threshold: float
    budget: float
    chosen_on: str
    rule: str
    metrics_at_op: dict = field(default_factory=dict)
    notes: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def _quantile_threshold(neg: np.ndarray, budget: float) -> float:
    return float(np.percentile(neg, 100 * (1 - budget)))


def candidates(neg_scores, pos_scores, *, domain: str, data_sha: str,
               budgets: tuple[float, ...] = (0.01, 0.05, 0.10),
               chosen_on: str = "valid") -> list[OperatingPoint]:
    """Several defensible rules, all recorded.

    Keeping the losers is the point: when the chosen rule turns out to have cost
    accuracy, the alternative was already measured and stored.
    """
    neg = np.asarray(neg_scores, dtype=float)
    pos = np.asarray(pos_scores, dtype=float)
    out: list[OperatingPoint] = []
    for b in budgets:
        if len(neg) == 0:
            continue
        t = _quantile_threshold(neg, b)
        out.append(OperatingPoint(
            domain=domain, data_sha=data_sha, threshold=t, budget=b,
            chosen_on=chosen_on, rule=f"quantile_of_negatives@{b:.0%}",
            metrics_at_op={"recall": float((pos > t).mean()) if len(pos) else None,
                           "overkill": float((neg > t).mean())}))
    t5 = _quantile_threshold(neg, 0.05) if len(neg) else 0.5
    out.append(OperatingPoint(
        domain=domain, data_sha=data_sha, threshold=0.5, budget=0.05,
        chosen_on="fixed", rule="fixed_0.5",
        metrics_at_op={"recall": float((pos > 0.5).mean()) if len(pos) else None,
                       "overkill": float((neg > 0.5).mean()) if len(neg) else None},
        notes=f"平坦 0.5，仅供与分位数规则对比（预算下分位阈值为 {t5:.4f}）"))
    return out


def select(cands: list[OperatingPoint], rule: str | None = None) -> OperatingPoint:
    """Pick by rule name, defaulting to the 5% quantile (the book's budget)."""
    if not cands:
        raise UncalibratedDomain("no candidate operating points were produced")
    if rule is None:
        for c in cands:
            if c.rule == "quantile_of_negatives@5%":
                return c
        return cands[0]
    for c in cands:
        if c.rule == rule:
            return c
    raise KeyError(f"rule {rule!r} not among {[c.rule for c in cands]}")


def from_detection_sweep(sweep: dict, *, domain: str, data_sha: str,
                         budgets: tuple[float, ...] = (0.25, 0.5, 1.0),
                         chosen_on: str = "valid") -> list[OperatingPoint]:
    """Detection candidates come from the sweep, not from score quantiles.

    Detection has no "negatives" to take a percentile of: every image may contain
    several boxes, and a false positive is a box, not an image verdict. So the
    budget is FPPI (false boxes per image) and the rule is the one `labs/10` uses:
    highest recall among thresholds whose FPPI stays inside the budget.

    Ties go to the *higher* threshold, matching the lab (it prefers the more
    conservative of two equally good points).
    """
    thresholds = sweep["thresholds"]
    if not thresholds:
        raise UncalibratedDomain("empty sweep: no threshold can be calibrated from it")
    out: list[OperatingPoint] = []
    for budget in budgets:
        best = None
        for t, r, f in zip(thresholds, sweep["recall"], sweep["fppi"]):
            if f > budget:
                continue
            if best is None or r > best[0] + 1e-9 or (abs(r - best[0]) <= 1e-9 and t > best[1]):
                best = (r, t, f)
        if best is None:      # 预算内无解：与 labs 一样取最低误报那一点，而不是静默失败
            idx = min(range(len(thresholds)), key=lambda i: (sweep["fppi"][i], -sweep["recall"][i]))
            out.append(OperatingPoint(
                domain=domain, data_sha=data_sha, threshold=round(float(thresholds[idx]), 5),
                budget=budget, chosen_on=chosen_on, rule=f"lowest_fppi@{budget}FPPI",
                metrics_at_op={"recall": sweep["recall"][idx], "fppi": sweep["fppi"][idx]},
                notes="预算内无解，取最低误报点"))
            continue
        out.append(OperatingPoint(
            domain=domain, data_sha=data_sha, threshold=round(float(best[1]), 5),
            budget=budget, chosen_on=chosen_on, rule=f"max_recall_within_budget@{budget}FPPI",
            metrics_at_op={"recall": round(float(best[0]), 4),
                           "fppi": round(float(best[2]), 4)}))
    return out


def save(op: OperatingPoint, path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(op.to_dict(), ensure_ascii=False, indent=1), encoding="utf-8")
    return p


def load(path: str | Path) -> OperatingPoint:
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    return OperatingPoint(**d)


def require(path: str | Path, domain: str, data_sha: str) -> OperatingPoint:
    """Load an operating point, or explain how to make one.

    The error text is part of the contract: a refusal that does not say what to do
    next gets worked around by hardcoding a threshold.
    """
    p = Path(path)
    if not p.exists():
        raise UncalibratedDomain(
            f"no operating point at {p}\n"
            f"  calibrate with: python -m qif.runner --config <config> --calibrate\n"
            f"  (reason: a threshold calibrated on another domain silently flags nothing)")
    op = load(p)
    if op.domain != domain:
        raise UncalibratedDomain(
            f"operating point at {p} is for domain {op.domain!r}, not {domain!r}\n"
            f"  thresholds do not transfer between objects; recalibrate for {domain!r}")
    if op.data_sha != data_sha:
        raise UncalibratedDomain(
            f"operating point at {p} was calibrated on data {op.data_sha[:12]}…, "
            f"current data is {data_sha[:12]}…\n"
            f"  the dataset changed under the threshold; recalibrate")
    return op
