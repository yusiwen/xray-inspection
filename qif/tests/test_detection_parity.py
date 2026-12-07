"""Parity: the framework's detection metrics must equal the lab's, number for number.

This is the cheapest way to keep two implementations honest. `labs/10/eval.py` is
the version the book explains line by line; `qif/evaluate/detection.py` is the
copy that production uses. If they ever disagree, either the book teaches
something the code does not do, or the framework silently changed the metric -
both are worse than a failing test.

Importing the lab needs its sibling modules (`dataset`, `model`) and torch, so the
path juggling below is intentional.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

from qif.evaluate import detection as qd

LAB = Path(__file__).resolve().parents[2] / "labs" / "10-detection-train"


@pytest.fixture(scope="module")
def lab_eval():
    if not (LAB / "eval.py").exists():
        pytest.skip("labs/10 not present")
    sys.path.insert(0, str(LAB))
    try:
        spec = importlib.util.spec_from_file_location("lab_eval", LAB / "eval.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        yield mod
    finally:
        sys.path.remove(str(LAB))


def synthetic(n_img: int = 9, n_cls: int = 4, seed: int = 0):
    """Deterministic fake detections + ground truth, including empty images."""
    rng = np.random.default_rng(seed)
    dets, gts = [], []
    for _ in range(n_img):
        n_gt = int(rng.integers(0, 3))
        g = []
        for _ in range(n_gt):
            c = int(rng.integers(0, n_cls))
            x1, y1 = rng.uniform(0, 0.6, 2)
            w, h = rng.uniform(0.05, 0.35, 2)
            g.append([c, x1, y1, x1 + w, y1 + h])
        gt = np.array(g, dtype=np.float32) if g else np.zeros((0, 5), np.float32)
        gts.append(gt)
        n_det = int(rng.integers(0, 5))
        boxes = np.clip(rng.uniform(0, 1, (n_det, 4)), 0, 1)
        boxes[:, 2:] = np.clip(boxes[:, 2:] + 0.05, 0, 1)
        dets.append({"boxes": boxes,
                     "scores": rng.uniform(0, 1, n_det).astype(np.float32),
                     "cls": rng.integers(0, n_cls, n_det).astype(np.int64)})
    # 让一部分预测正好盖住真值，否则 AP 全是 0，比对没有信息量
    for d, g in zip(dets, gts):
        if len(g) and len(d["boxes"]):
            d["boxes"][0] = g[0, 1:5]
            d["cls"][0] = int(g[0, 0])
            d["scores"][0] = 0.99
    return dets, gts


def test_ap_matches(lab_eval) -> None:
    dets, gts = synthetic()
    a = lab_eval.ap_per_class(dets, gts, num_classes=4)
    b = qd.ap_per_class(dets, gts, num_classes=4)
    assert a == b


def test_operating_point_matches(lab_eval) -> None:
    dets, gts = synthetic()
    thr = lab_eval.pick_threshold(dets, gts, budget=0.5, num_classes=4)["threshold"]
    assert lab_eval.operating_point(dets, gts, thr, num_classes=4) == \
        qd.operating_point(dets, gts, thr, num_classes=4)


def test_top1_matches(lab_eval) -> None:
    dets, gts = synthetic()
    assert lab_eval.top1_point(dets, gts) == qd.top1_point(dets, gts)


def test_sweep_matches(lab_eval) -> None:
    dets, gts = synthetic()
    assert lab_eval.sweep(dets, gts, num_classes=4) == qd.sweep(dets, gts, num_classes=4)


def test_size_bucket_matches_lab() -> None:
    from dataset import size_bucket as lab_bucket  # noqa: PLC0415  (需要 labs 在 path 上)

    for v in (0.0, 31.9, 32.0, 63.9, 64.0, 500.0):
        assert lab_bucket(v) == qd.size_bucket(v)


def test_evaluate_result_shape() -> None:
    dets, gts = synthetic()
    r = qd.evaluate(dets, gts, domain="tire/test", data_sha="a" * 64, num_classes=4)
    assert r.task == "detection"
    assert set(r.metrics) == {"map50", "recall@0.5fppi", "top1"}
    assert r.n["images"] == len(gts)
    assert "sweep" in r.extras
