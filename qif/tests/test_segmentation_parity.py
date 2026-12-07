"""Parity for segmentation: the framework's metrics must equal the lab's.

`labs/11-segmentation-train/lab11_unet.py` is the version the book walks through;
`qif/evaluate/segmentation.py` is the copy production uses. Synthetic probability
maps and masks are enough - the question is whether the two implementations agree,
not whether the model is good.

The lab's module is 700 lines with a `main()`, so importing it is cheap enough
(torch and cv2 are already loaded by the framework).
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

from qif.evaluate import segmentation as qs

LAB = Path(__file__).resolve().parents[2] / "labs" / "11-segmentation-train"


@pytest.fixture(scope="module")
def lab_seg():
    if not (LAB / "lab11_unet.py").exists():
        pytest.skip("labs/11 not present")
    spec = importlib.util.spec_from_file_location("lab11", LAB / "lab11_unet.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def synthetic(n: int = 8, h: int = 96, w: int = 224, seed: int = 0):
    """Random probability maps (uint8) and rectangular masks, both padded to PATCH."""
    rng = np.random.default_rng(seed)
    probs, items = [], []
    for i in range(n):
        defect = i % 3 != 0
        mask = np.zeros((h, qs.PATCH), bool)
        if defect:
            y0 = int(rng.integers(0, h - 20))
            x0 = int(rng.integers(0, w - 40))
            mask[y0:y0 + 12, x0:x0 + 30] = True
        p = (rng.random((h, qs.PATCH)) * 60).astype(np.uint8)
        if defect:                      # 让预测与真值大致重合，否则所有指标都是 0
            p[mask] = 220
        img = np.zeros((h, qs.PATCH, 3), np.uint8)
        probs.append(p)
        items.append({"name": f"s{i}", "img": img, "mask": mask, "H": h, "W": w,
                      "defect": defect})
    return probs, items


def test_evaluate_and_summarize_match(lab_seg) -> None:
    probs, items = synthetic()
    for thr in (0.3, 0.5, 0.7):
        a = lab_seg.summarize(lab_seg.evaluate(probs, items, thr))
        b = qs.summarize(qs.evaluate(probs, items, thr))
        assert a == b, f"threshold {thr} disagrees"


def test_width_stats_match(lab_seg) -> None:
    probs, items = synthetic()
    st_a = lab_seg.evaluate(probs, items, 0.5)
    st_b = qs.evaluate(probs, items, 0.5)
    a = lab_seg.width_stats(st_a, detected_only=True)
    b = qs.width_stats(st_b, detected_only=True)
    a.pop("err_px"), b.pop("err_px")
    assert a == b


def test_choose_threshold_matches(lab_seg) -> None:
    probs, items = synthetic()
    a = lab_seg.choose_threshold(probs, items, budget=0.05)
    b = qs.choose_threshold(probs, items, budget=0.05)
    assert a["thr"] == b["thr"] and a["thr_lowest"] == b["thr_lowest"]
    assert a["rows"] == b["rows"]


def test_max_width_matches(lab_seg) -> None:
    _, items = synthetic()
    for it in items:
        assert lab_seg.max_width_px(it["mask"]) == qs.max_width_px(it["mask"])


def test_eval_result_shape() -> None:
    probs, items = synthetic()
    r = qs.evaluate_probs(probs, items, domain="ksdd2/test", data_sha="0" * 64, thr=0.5)
    assert r.task == "segmentation"
    assert {"dice", "iou", "overkill", "width_abs_median_px"} <= set(r.metrics)
    assert r.n["defects"] + r.n["negatives"] == len(items)
