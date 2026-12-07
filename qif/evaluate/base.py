"""The single result shape every task reports into.

Detection, segmentation and image-level verdicts disagree about almost
everything except the questions a reader asks: how many samples, what is the
score, at which operating point, and on which data. So the result carries those
four plus a free-form `extras` for whatever is task-specific (width error
distributions, threshold sweeps, PR curves).

Rule: `metrics` holds scalars only. A distribution in `metrics` makes reports
incomparable and hides the sample size behind a number that looks precise.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

TASKS = ("detection", "segmentation", "image_level", "measure")


@dataclass
class EvalResult:
    task: str
    domain: str
    data_sha: str
    n: dict[str, int]
    metrics: dict[str, float]
    at_operating_point: dict[str, Any] = field(default_factory=dict)
    per_class: dict[str, Any] = field(default_factory=dict)
    extras: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.task not in TASKS:
            raise ValueError(f"unknown task {self.task!r}")
        if not self.domain:
            raise ValueError("domain is required: a metric without a domain is uncalibratable")
        if not self.data_sha:
            raise ValueError("data_sha is required: unversioned numbers cannot be compared later")
        bad = [k for k, v in self.metrics.items() if not isinstance(v, (int, float))]
        if bad:
            raise TypeError(f"metrics must be scalars; put distributions in extras: {bad}")

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "EvalResult":
        return cls(**d)

    def require(self, *names: str) -> None:
        """Assert the metrics a downstream report expects are present."""
        missing = [n for n in names if n not in self.metrics]
        if missing:
            raise KeyError(f"{self.task}/{self.domain}: missing metrics {missing}")
