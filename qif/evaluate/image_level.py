"""Image-level verdicts: can this score separate defective from OK at all?

Ported from `labs/10-detection-train/cross_domain/score_cross.py`, including its
tie-aware rank AUC. The reason this evaluator exists at all: two of the three
datasets in this project only say "this image has a defect", and a detector's
heatmap maximum is a perfectly usable score for that question.

Reported together on purpose:

* AUC - ranking quality, threshold-free, and the number that looks fine across
  domains while the system flags nothing.
* recall at fixed false-alarm budgets - what you actually get after
  recalibrating on the new domain, which is the only honest transfer number.
"""

from __future__ import annotations

import numpy as np

from qif.evaluate.base import EvalResult


def auc(neg: np.ndarray, pos: np.ndarray) -> float:
    """Rank AUC with average ranks for ties.

    Ties matter here: a detector that outputs a constant scores 0.5 by this
    definition and 1.0 by a naive implementation, which is the difference between
    "knows nothing" and "perfect".
    """
    if len(neg) == 0 or len(pos) == 0:
        return float("nan")
    allv = np.concatenate([neg, pos])
    order = allv.argsort()
    ranks = np.empty(len(allv), float)
    ranks[order] = np.arange(1, len(allv) + 1)
    _, inv, counts = np.unique(allv, return_inverse=True, return_counts=True)
    sums = np.zeros(len(counts))
    np.add.at(sums, inv, ranks)
    ranks = (sums / counts)[inv]
    r_pos = ranks[len(neg):].sum()
    return float((r_pos - len(pos) * (len(pos) + 1) / 2) / (len(neg) * len(pos)))


def evaluate(neg_scores, pos_scores, *, domain: str, data_sha: str,
             budgets: tuple[float, ...] = (0.01, 0.05, 0.10),
             labels: dict[str, np.ndarray] | None = None) -> EvalResult:
    """`labels` lets a caller report per-class AUC when the classes are separable."""
    neg = np.asarray(neg_scores, dtype=float)
    pos = np.asarray(pos_scores, dtype=float)
    recal = {}
    for b in budgets:
        if len(neg) == 0:
            continue
        t = float(np.percentile(neg, 100 * (1 - b)))
        recal[f"fp<={b:.0%}"] = {"threshold": round(t, 6),
                                 "recall": float((pos > t).mean()),
                                 "overkill_actual": float((neg > t).mean())}
    per_class = {}
    if labels:
        for name, sc in labels.items():
            per_class[name] = {"auc_vs_negatives": auc(neg, np.asarray(sc, dtype=float))}
    return EvalResult(
        task="image_level", domain=domain, data_sha=data_sha,
        n={"negative": int(len(neg)), "positive": int(len(pos))},
        metrics={"auc": auc(neg, pos),
                 "recall@5pct_overkill": recal.get("fp<=5%", {}).get("recall", float("nan"))},
        at_operating_point={"budget": 0.05, **recal.get("fp<=5%", {})},
        per_class=per_class,
        extras={"domain_calibrated": recal,
                "score_stats": {"neg_mean": float(neg.mean()) if len(neg) else None,
                                "pos_mean": float(pos.mean()) if len(pos) else None}},
    )
