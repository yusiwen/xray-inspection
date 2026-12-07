"""Acceptance bars, where they came from, and the verdict they imply.

A bar is a product decision, not a property of a run. It has to exist before the
number does, or the number quietly becomes the bar - and a bar that was read off
the result is not a bar at all. So every criterion carries a `source` sentence
saying who decided it and why, and `require_sources()` refuses a config where a
bar arrived without one.

The verdict itself is arithmetic: all criteria met, gap = the worst margin. That
is deliberately dull, because the interesting part is the provenance, and because
`evidence.verify()` recomputes this from stored inputs, so a hand-edited verdict
is caught rather than trusted.

`direction` exists because not every bar is a floor. Accuracy, recall and AUC are
"higher is better"; a count error, a pitch error and a latency are ceilings. Scoring
an error metric as if it were a floor reports "turns_abs_err 1.29 vs bar 1.0 -
pass", which is the failure this field prevents. Default stays `max` so every
existing config keeps its meaning.
"""

from __future__ import annotations

import statistics
from dataclasses import asdict, dataclass
from typing import Any, Iterable, Mapping


class AcceptanceError(ValueError):
    """A bar is missing, unusable, or has no provenance."""


DIRECTIONS = ("max", "min")


@dataclass(frozen=True)
class Criterion:
    metric: str
    bar: float
    source: str = ""
    note: str = ""
    direction: str = "max"       # max = 下限（越高越好），min = 上限（误差类）

    def to_dict(self) -> dict:
        return asdict(self)

    def gap_of(self, measured: float) -> float:
        """正数表示达标，与方向无关——下游只看符号。"""
        return round(float(measured) - self.bar, 4) if self.direction == "max" \
            else round(self.bar - float(measured), 4)


def normalize(criteria: Mapping[str, Any]) -> dict[str, Criterion]:
    """Accept either `metric: 0.5` or `metric: {bar: 0.5, source: ...}`.

    The bare form is kept because a two-line config that has to spell out a dict
    per criterion discourages writing criteria at all; `require_sources()` is the
    place that insists on provenance, and the runner calls it.
    """
    if not criteria:
        raise AcceptanceError("no acceptance criteria: a run without a bar cannot pass")
    out: dict[str, Criterion] = {}
    for metric, spec in criteria.items():
        if isinstance(spec, Mapping):
            if "bar" not in spec:
                raise AcceptanceError(f"criterion {metric!r} has no 'bar'")
            direction = str(spec.get("direction", "max")).strip().lower()
            if direction not in DIRECTIONS:
                raise AcceptanceError(
                    f"criterion {metric!r}: direction {direction!r} not in {DIRECTIONS}")
            out[metric] = Criterion(metric=metric, bar=float(spec["bar"]),
                                    source=str(spec.get("source", "")).strip(),
                                    note=str(spec.get("note", "")).strip(),
                                    direction=direction)
        else:
            out[metric] = Criterion(metric=metric, bar=float(spec))
    return out


def require_sources(criteria: Mapping[str, Any]) -> dict[str, Criterion]:
    """Every bar must say where it came from. Called by the runner, not by verify:
    a bundle produced before this rule existed stays readable, it just cannot be
    produced again without provenance."""
    crit = normalize(criteria)
    missing = [c.metric for c in crit.values() if not c.source]
    if missing:
        raise AcceptanceError(
            "acceptance criteria without a source: " + ", ".join(sorted(missing))
            + "\n  write each bar as {bar: <value>, source: <who decided this and why>}"
            + "\n  (a bar read off this run's own result is not a bar)")
    return crit


def evaluate(criteria: Mapping[str, Any],
             measured: Mapping[str, float]) -> tuple[str, float, dict[str, float]]:
    """Return (verdict, worst gap, per-metric gap)."""
    crit = normalize(criteria)
    gaps: dict[str, float] = {}
    for metric, c in crit.items():
        if metric not in measured:
            raise AcceptanceError(f"criterion {metric!r} has no measured value")
        gaps[metric] = c.gap_of(float(measured[metric]))
    verdict = "pass" if all(g >= 0 for g in gaps.values()) else "fail"
    return verdict, min(gaps.values()), gaps


def rows(criteria: Mapping[str, Any], measured: Mapping[str, float]) -> list[dict]:
    """One row per criterion: bar, measured, gap, verdict - the shape a report wants."""
    crit = normalize(criteria)
    _, _, gaps = evaluate(criteria, measured)
    return [{"metric": m, "bar": c.bar, "measured": float(measured[m]), "gap": gaps[m],
             "direction": c.direction, "verdict": "pass" if gaps[m] >= 0 else "fail",
             "source": c.source}
            for m, c in crit.items()]


def aggregate(per_seed: Iterable[Mapping[str, float]]) -> dict[str, dict]:
    """mean ± sd across seeds, plus min/max.

    A single run is a sample from a seed distribution: the identical configuration
    moved test mAP from 0.3081 to 0.3004 on a rerun, and three segmentation seeds
    spanned 0.5207 to 0.6504. Reporting one number hides exactly the spread that
    decides whether a difference is real, so the aggregate always carries sd.
    """
    rows_ = [dict(r) for r in per_seed]
    if not rows_:
        raise AcceptanceError("no per-seed results to aggregate")
    keys = sorted(set().union(*[set(r) for r in rows_]))
    out: dict[str, dict] = {}
    for k in keys:
        vals = [float(r[k]) for r in rows_ if k in r and r[k] is not None]
        if not vals:
            continue
        out[k] = {"mean": round(statistics.fmean(vals), 4),
                  "sd": round(statistics.stdev(vals), 4) if len(vals) > 1 else 0.0,
                  "min": round(min(vals), 4), "max": round(max(vals), 4), "n": len(vals)}
    return out
