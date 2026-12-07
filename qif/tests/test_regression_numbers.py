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


# ------------------------------------------------------- 跨域判别（第 23 章那三行）
# 用的是书里那次的权重 labs/10/artifacts/best.pt（valid mAP 0.323 → test 0.3081），
# 不是 seed0/。预处理必须与训练一致 —— 初版在这里漏了归一化，报出 0.870 / 0.792。
CROSS_EXPECTED = {"weld": 0.824, "ksdd2": 0.573}


@pytest.mark.parametrize("domain", sorted(CROSS_EXPECTED))
def test_cross_domain_auc_matches_book(domain: str) -> None:
    ck = LAB10 / "artifacts" / "best.pt"
    if not ck.exists():
        pytest.skip("缺书里那次的权重")

    from qif.adapters.ksdd2_mask import KSDD2Mask
    from qif.adapters.weld_folders import WeldFolders
    from qif.evaluate.image_level import evaluate
    from qif.infer import infer_positive_scores

    blob = torch.load(ck, map_location="cpu")
    model = CenterNetLite(num_classes=blob["num_classes"], width=blob["width"])
    model.load_state_dict(blob["model"])

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if domain == "weld":
        ad = WeldFolders(DATA / "riawelc", taxonomy.load(ROOT / "taxonomy/weld.yaml"))
        keys = [k for ks in ad.splits().values() for k in ks]
        pos = np.array([not ad.sample(k).is_negative for k in keys])
    else:
        ad = KSDD2Mask(DATA / "ksdd2", taxonomy.load(ROOT / "taxonomy/ksdd2.yaml"))
        keys = ad.splits()["test"]
        pos = np.array([ad.is_defective(k) for k in keys])

    s = infer_positive_scores(model, ad, keys, size=blob["size"], device=device, batch_size=64)
    r = evaluate(s[~pos], s[pos], domain=domain, data_sha="0" * 64)
    assert r.metrics["auc"] == pytest.approx(CROSS_EXPECTED[domain], abs=5e-4), \
        f"{domain}: AUC {r.metrics['auc']:.4f} != 书里 {CROSS_EXPECTED[domain]}"


# --------------------------------------------------- 分割（第 20 章那三行）
# labs/11 在 test 上的 Dice，阈值由各自的 valid 选出（0.42 / 0.92 / 0.96）。
# 这里固定用 labs 选出的阈值，只检验评估器是否逐位复现——标定逻辑本身由
# runner 的 --calibrate 负责，两者的口径差异在 qif/README 里写明。
SEG_EXPECTED = {
    "seed0": {"dice": 0.6504, "overkill": 0.0459, "thr": 0.42},
    "seed1": {"dice": 0.5852, "overkill": 0.0391, "thr": 0.92},
    "seed2": {"dice": 0.5207, "overkill": 0.0224, "thr": 0.96},
}
SEG_CKPTS = {
    "seed0": ROOT / "labs/11-segmentation-train/artifacts/best.pt",
    "seed1": ROOT / "labs/11-segmentation-train/artifacts/seed1/best.pt",
    "seed2": ROOT / "labs/11-segmentation-train/artifacts/seed2/best.pt",
}


@pytest.mark.parametrize("name", sorted(SEG_EXPECTED))
def test_segmentation_reproduces_published(name: str) -> None:
    from qif.adapters.ksdd2_mask import KSDD2Mask
    from qif.evaluate import segmentation as seg_eval
    from qif.models.unet import UNet

    ck = SEG_CKPTS[name]
    if not ck.exists():
        pytest.skip(f"缺 {ck}")

    ad = KSDD2Mask(DATA / "ksdd2", taxonomy.load(ROOT / "taxonomy/ksdd2.yaml"))
    keys = ad.splits()["test"]
    model = UNet(base=16, in_ch=3)
    model.load_state_dict(torch.load(ck, map_location="cpu"))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.eval().to(device)

    items = seg_eval.load_items(ad, keys)
    probs = seg_eval.collect_probs(model, items, device)
    want = SEG_EXPECTED[name]
    r = seg_eval.evaluate_probs(probs, items, domain="ksdd2/test", data_sha="0" * 64,
                                thr=want["thr"])
    # 书里的数是 4 位小数，四舍五入本身就有 5e-5 的不确定度
    assert r.metrics["dice"] == pytest.approx(want["dice"], abs=1e-4), \
        f"{name} dice {r.metrics['dice']:.4f} != 书里 {want['dice']}"
    assert r.metrics["overkill"] == pytest.approx(want["overkill"], abs=1e-4), \
        f"{name} overkill {r.metrics['overkill']:.4f} != 书里 {want['overkill']}"


def test_detection_calibration_matches_lab() -> None:
    """标定也要复现：labs 在 valid 上选出 0.49291（每图 0.5 假框预算），我们得选出同一个点。

    这条钉的是"工作点从哪来"，不是"模型多好"。评估器对了但选点规则错了，一样会在
    生产里把阈值放到别的分布上——跨域那次就是这么静默失效的。
    """
    from qif import operating

    ck = _ckpt(0)
    if not ck.exists() or not DATA.exists():
        pytest.skip("缺权重或数据")

    tax = taxonomy.load(ROOT / "taxonomy/tire.yaml")
    ad = TireYolo(DATA, tax, drop_unlabelled=False)
    blob = torch.load(ck, map_location="cpu")
    model = CenterNetLite(num_classes=blob["num_classes"], width=blob["width"])
    model.load_state_dict(blob["model"])

    size = blob["size"]
    class_ids = {name: idx for idx, name in tax.id_map.items()}
    keys = ad.splits()["valid"]
    preds = predict(model, ad, keys, size=size,
                    device="cuda" if torch.cuda.is_available() else "cpu")
    gts = ground_truth(ad, keys, size, class_ids)
    sw = qd.sweep(preds, gts, num_classes=blob["num_classes"])
    cands = operating.from_detection_sweep(sw, domain="tire/valid", data_sha="0" * 64,
                                          budgets=(0.25, 0.5, 1.0), chosen_on="valid")
    op = operating.select(cands, "max_recall_within_budget@0.5FPPI")
    assert op.threshold == pytest.approx(0.49291, abs=1e-5), \
        f"选点 {op.threshold} != labs 的 0.49291"
    assert op.metrics_at_op["recall"] == pytest.approx(0.084, abs=1e-3)
