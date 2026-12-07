"""The regression gate: the framework must reproduce the lab's published numbers.

PLAN-QIF T10. The numbers below are already in the book, in `labs/*/report/*.json`
and in front of readers. A refactor that changes them has to be wrong, because
nothing about moving code between directories should change what a model predicts.

Evaluation is deterministic (same weights, same input, `model.eval()`); training is
not - the same config rerun moved mAP from 0.3081 to 0.3004 through cuDNN kernel
selection. So only eval-side numbers are pinned here.

If one of these fails: compare the intermediate quantities first (threshold, TP/FP
counts, per-class AP) before touching the expected values. The last time a number
moved in this project it was an evaluation bug - a missing `model.eval()` that
let BatchNorm rewrite its running statistics - not a worse model.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from qif import taxonomy
from qif.adapters.tire_yolo import TireYolo
from qif.evaluate import detection as qd
from qif.infer import ground_truth, predict
from qif.models.centernet_lite import CenterNetLite

ROOT = Path(__file__).resolve().parents[2]
LAB10 = ROOT / "labs" / "10-detection-train"
DATA = ROOT / "data" / "interim"

# labs/10/report/seed{0,1,2}.json，写进书里的那三行
EXPECTED = {
    0: {"map50": 0.3004, "top1": 0.3123, "recall_at_op": 0.0709},
    1: {"map50": 0.2952, "top1": 0.3228, "recall_at_op": 0.0814},
    2: {"map50": 0.3146, "top1": 0.3412, "recall_at_op": 0.0814},
}


def _ckpt(seed: int) -> Path:
    return LAB10 / "artifacts" / f"seed{seed}" / "best.pt"


@pytest.mark.parametrize("seed", sorted(EXPECTED))
def test_reproduces_published_numbers(seed: int) -> None:
    ck = _ckpt(seed)
    if not ck.exists() or not DATA.exists():
        pytest.skip(f"缺 {ck} 或数据（先跑 labs/10 的训练）")

    tax = taxonomy.load(ROOT / "taxonomy/tire.yaml")
    # drop_unlabelled=False 才能复现 labs 的枚举：那 4 张缺 label 的图当时进了训练，
    # 这里必须跟着进评估，否则分母不同、数字对不上。
    ad = TireYolo(DATA, tax, drop_unlabelled=False)

    blob = torch.load(ck, map_location="cpu")
    model = CenterNetLite(num_classes=blob["num_classes"], width=blob["width"])
    model.load_state_dict(blob["model"])

    size = blob["size"]
    keys = ad.splits()["test"]
    class_ids = {name: idx for idx, name in tax.id_map.items()}

    preds = predict(model, ad, keys, size=size,
                    device="cuda" if torch.cuda.is_available() else "cpu")
    gts = ground_truth(ad, keys, size, class_ids)

    # 阈值来自 labs 在 valid 上选出的那一个（见 seed*.json 的 eval.valid.thr）
    thr = torch.load(ck, map_location="cpu").get("thr_used")
    if thr is None:
        thr = _thr_from_labs(seed)
    r = qd.evaluate(preds, gts, domain="tire/test", data_sha="0" * 64,
                    num_classes=blob["num_classes"], thr=thr, size=size)

    got = {"map50": r.metrics["map50"], "top1": r.metrics["top1"],
           "recall_at_op": r.at_operating_point["recall"]}
    for k, want in EXPECTED[seed].items():
        assert got[k] == pytest.approx(want, abs=5e-5), \
            f"seed {seed} {k}: framework {got[k]} != published {want}"


def _thr_from_labs(seed: int) -> float:
    import json

    d = json.loads((LAB10 / "report" / f"seed{seed}.json").read_text(encoding="utf-8"))
    return float(d["eval"]["valid"]["thr"]["threshold"])
