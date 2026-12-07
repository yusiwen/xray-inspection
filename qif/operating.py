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

Third: keeping the losers is a contract, not a courtesy. `doc()` bundles every
candidate with its distance from the naive baseline, and `require_doc()` refuses a
calibration carrying fewer than two rules. One rule recorded is a preference
someone had; two rules measured is a decision someone can audit.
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

    # 朴素的对照点：扫描网格上离 0.5 最近的那个。没有它，所有候选都是「聪明
    # 规则」，而上一节已经量过：聪明规则会输给平坦的 0.5。
    i = min(range(len(thresholds)), key=lambda j: abs(float(thresholds[j]) - 0.5))
    out.append(OperatingPoint(
        domain=domain, data_sha=data_sha, threshold=round(float(thresholds[i]), 5),
        budget=budget_of(out), chosen_on="fixed", rule="fixed_0.5",
        metrics_at_op={"recall": sweep["recall"][i], "fppi": sweep["fppi"][i]},
        notes=f"最接近 0.5 的扫描点（{thresholds[i]:.4f}），用于与预算内最大化对比"))
    return out


def from_measure_sweep(sweep: list[dict], *, domain: str, data_sha: str,
                       chosen_on: str = "valid",
                       baseline: float = 0.02) -> list[OperatingPoint]:
    """Measure candidates come from a detector-parameter sweep, not from scores.

    A measure item has no positives and negatives to take a quantile of: the
    quantity is a count or a length, and the detector has one knob. So the
    candidates are "the parameter that minimises each error" plus the flat choice
    a person would make without calibrating anything - the same shape as the
    detection sweep, including the baseline, because P2 measured that a smart
    rule can lose to a flat one.

    Metrics are kept as-is in `metrics_at_op` so a report can show what the
    rejected rules would have scored.
    """
    if not sweep:
        raise UncalibratedDomain("empty sweep: no detector parameter can be calibrated from it")

    def best_of(key: str, rule: str) -> OperatingPoint:
        row = min(sweep, key=lambda r: (r[key], -r["line_f1"]))
        return OperatingPoint(
            domain=domain, data_sha=data_sha, threshold=round(float(row["prominence"]), 5),
            budget=0.0, chosen_on=chosen_on, rule=rule,
            metrics_at_op={"turns_abs_err": round(row["turns_abs_err"], 4),
                           "pitch_rel_err": round(row["pitch_rel_err"], 4),
                           "length_rel_err": round(row["length_rel_err"], 4),
                           "line_f1": round(row["line_f1"], 4)})

    out = [
        best_of("turns_abs_err", "min_turns_err_then_line_f1"),
        best_of("pitch_rel_err", "min_pitch_err"),
        best_of("length_rel_err", "min_length_err"),
        OperatingPoint(
            domain=domain, data_sha=data_sha,
            threshold=round(float(min(sweep, key=lambda r: abs(r["prominence"] - baseline))["prominence"]), 5),
            budget=0.0, chosen_on="fixed", rule=f"fixed_prominence_{baseline:g}",
            metrics_at_op={k: round(float(min(sweep, key=lambda r: abs(r["prominence"] - baseline))[k]), 4)
                           for k in ("turns_abs_err", "pitch_rel_err", "length_rel_err", "line_f1")},
            notes="不标定、直接取 0.02 的朴素选择，用于与上述规则对比"),
    ]
    return out


def budget_of(cands: list[OperatingPoint]) -> float:
    """The first candidate's budget, for scripts that need one number."""
    return cands[0].budget if cands else 0.0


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


# ------------------------------------------------------------------ comparison


def from_segmentation_rows(rows, *, domain: str, data_sha: str, budget: float,
                           chosen_on: str = "valid") -> list[OperatingPoint]:
    """Segmentation candidate set, from `segmentation.choose_threshold()`'s sweep.

    rows: (thr, overkill, pixel_recall, dice, image_recall), one per grid point.
    Three rules, because the measured failure here is the same shape as elsewhere:
    the rule that maximises the headline metric is not reliably the right one.
    """
    if not rows:
        raise UncalibratedDomain("empty segmentation sweep")
    within = [r for r in rows if r[1] <= budget]
    picks: list[tuple[str, tuple]] = []
    if within:
        picks.append(("max_dice_within_budget", max(within, key=lambda r: (round(r[3], 5), -r[0]))))
        picks.append(("lowest_threshold_within_budget", within[0]))
    else:
        picks.append(("lowest_overkill", min(rows, key=lambda r: (r[1], -r[2]))))
    picks.append(("fixed_0.5", min(rows, key=lambda r: abs(r[0] - 0.5))))
    out = []
    for rule, r in picks:
        out.append(OperatingPoint(
            domain=domain, data_sha=data_sha, threshold=float(r[0]),
            budget=budget, chosen_on=chosen_on if rule != "fixed_0.5" else "fixed",
            rule=rule,
            metrics_at_op={"dice": round(float(r[3]), 4), "overkill": round(float(r[1]), 4),
                           "pixel_recall": round(float(r[2]), 4)}))
    return out


def compare(cands: list[OperatingPoint], baseline: str = "fixed_0.5") -> list[dict]:
    """Each candidate beside the naive baseline, on the metrics they share.

    The delta is the number the audit reads: if the chosen rule is worse than the
    baseline by more than the seed spread, the rule - not the model - is the
    defect, and the candidate table is where that shows up.
    """
    base = next((c for c in cands if c.rule == baseline), None)
    if base is None:
        raise KeyError(f"baseline rule {baseline!r} not among {[c.rule for c in cands]}")
    rows = []
    for c in cands:
        shared = [k for k, v in c.metrics_at_op.items()
                  if isinstance(v, (int, float)) and isinstance(base.metrics_at_op.get(k), (int, float))]
        rows.append({
            "rule": c.rule, "threshold": c.threshold,
            "metrics": dict(c.metrics_at_op),
            "delta_vs_baseline": {k: round(float(c.metrics_at_op[k]) - float(base.metrics_at_op[k]), 4)
                                  for k in shared},
            "is_baseline": c.rule == baseline,
        })
    return rows


def doc(*, domain: str, data_sha: str, chosen: OperatingPoint,
        cands: list[OperatingPoint], baseline: str = "fixed_0.5") -> dict:
    """The calibration record: the whole candidate set, not just the winner."""
    if len(cands) < 2:
        raise UncalibratedDomain(
            f"only {len(cands)} candidate rule(s); a calibration needs at least two "
            f"(the rule that lost is the evidence that the rule that won was chosen)")
    return {
        "schema": "qif/operating@2",
        "domain": domain, "data_sha": data_sha, "baseline": baseline,
        "chosen": chosen.to_dict(),
        "candidates": [c.to_dict() for c in cands],
        "comparison": compare(cands, baseline),
    }


def save_doc(d: dict, path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
    return p


def load_doc(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def doc_path(chosen_path: str | Path) -> Path:
    """`qif_runs/tire.json` -> `qif_runs/tire.candidates.json`."""
    p = Path(chosen_path)
    return p.with_name(p.stem + ".candidates.json")


def require_doc(path: str | Path, domain: str, data_sha: str) -> dict:
    """Like `require()`, but for the whole set: no candidates file, no evaluation."""
    p = Path(path)
    if not p.exists():
        raise UncalibratedDomain(
            f"no candidate set at {p}\n"
            f"  calibrate with: python -m qif.runner --config <config> --calibrate\n"
            f"  (reason: a threshold without its losers cannot be audited)")
    d = load_doc(p)
    if d.get("domain") != domain:
        raise UncalibratedDomain(
            f"candidate set at {p} is for domain {d.get('domain')!r}, not {domain!r}\n"
            f"  thresholds do not transfer between objects; recalibrate for {domain!r}")
    if d.get("data_sha") != data_sha:
        raise UncalibratedDomain(
            f"candidate set at {p} was calibrated on data {str(d.get('data_sha'))[:12]}…, "
            f"current data is {data_sha[:12]}…\n  the dataset changed under the threshold; recalibrate")
    if len(d.get("candidates", [])) < 2:
        raise UncalibratedDomain(
            f"candidate set at {p} holds {len(d.get('candidates', []))} rule(s); "
            f"a single rule is a preference, not a calibration")
    return d
