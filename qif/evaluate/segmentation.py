"""Pixel-level segmentation metrics, ported verbatim from the segmentation lab.

Same status as the detection port: the book explains these functions line by line,
so a rewrite would be a second source of truth. `test_segmentation_parity.py`
imports the lab and compares.

The one thing to keep in mind when reading numbers from here: `predict_full()`
normalises with /255 only. That is correct *here* (the segmentation model was
trained that way) and wrong for the detector - the detection regression test
exists because that difference cost 0.17 AUC across domains.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
import cv2

from qif.evaluate.base import EvalResult

PATCH = 256
STRIDE = 160
MIN_AREA = 20
OVERKILL_BUDGET = 0.05
MM_PER_PX = 0.1          # 本书统一算术口径，不是 KSDD2 标定值

@torch.no_grad()
def predict_full(model, it, device):
    """滑窗拼接，原始分辨率输出概率图（float32, (H,W)）。"""
    H, W = it["H"], it["W"]
    ys = list(range(0, H - PATCH + 1, STRIDE))
    if ys[-1] != H - PATCH:
        ys.append(H - PATCH)
    x = np.stack([it["img"][y:y + PATCH] for y in ys])
    x = torch.from_numpy(x).float().div_(255.0).permute(0, 3, 1, 2)
    x = x.to(device).contiguous(memory_format=torch.channels_last)
    prob = torch.sigmoid(model(x)).float().cpu().numpy()[:, 0]      # (n, 256, 256)
    acc = np.zeros((H, PATCH), np.float32)
    cnt = np.zeros((H, PATCH), np.float32)
    for i, y in enumerate(ys):
        acc[y:y + PATCH] += prob[i]
        cnt[y:y + PATCH] += 1.0
    return (acc / np.maximum(cnt, 1.0))[:, :W]


def postprocess(mask: np.ndarray, min_area: int = MIN_AREA) -> np.ndarray:
    if not mask.any():
        return mask
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    keep = np.zeros_like(mask)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            keep[lab == i] = True
    return keep


def max_width_px(mask: np.ndarray, min_area: int = 0) -> float:
    """最大宽度 = 各连通域最小外接矩形短边的最大值（像素）。

    为什么不用“逐行游程最大值”：斜着的缺陷按行量会随角度虚胖/虚瘦。
    短边是旋转不变的，且和“最窄处能过什么”这条产线判据直接对应。
    """
    if not mask.any():
        return 0.0
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    best = 0.0
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < min_area:
            continue
        ys, xs = np.nonzero(lab == i)
        if xs.size < 3:
            best = max(best, float(max(xs.max() - xs.min() + 1, ys.max() - ys.min() + 1)))
            continue
        pts = np.stack([xs, ys], 1).astype(np.float32)
        (_c, (w, h), _a) = cv2.minAreaRect(pts)
        # minAreaRect 量的是像素中心坐标的跨度；+1 换成“覆盖多少个像素”，
        # 于是一条 6 px 宽的暗线读 6.0 而不是 5.0。GT 与 pred 同口径，不影响误差。
        best = max(best, float(min(w, h)) + 1.0)
    return best


def dice_iou(pred: np.ndarray, gt: np.ndarray):
    tp = float(np.logical_and(pred, gt).sum())
    fp = float(np.logical_and(pred, ~gt).sum())
    fn = float(np.logical_and(~pred, gt).sum())
    dice = 2 * tp / max(2 * tp + fp + fn, 1.0)
    iou = tp / max(tp + fp + fn, 1.0)
    return dice, iou


def pixel_recall(pred: np.ndarray, gt: np.ndarray) -> float:
    """池化到整张图：TP/(TP+FN)，只对缺陷像素有定义。"""
    tp = float(np.logical_and(pred, gt).sum())
    fn = float(np.logical_and(~pred, gt).sum())
    return tp / max(tp + fn, 1e-9)


# ----------------------------------------------------------------------------- evaluation
def collect_probs(model, items, device):
    """一次前向，概率存 uint8（1/255 量化，远小于任何阈值差）。

    调用方必须先 model.eval()：train 模式下的 BatchNorm 会用当前 batch 的统计量
    归一化、并顺带覆写 running_mean/var，概率图会整体漂移，评估数字完全不可信。
    """
    assert not model.training, "collect_probs() 需要 model.eval()（BatchNorm 会用 batch 统计量并污染 running stats）"
    probs = []
    for i, it in enumerate(items):
        p = predict_full(model, it, device)
        probs.append(np.clip(p * 255.0, 0, 255).astype(np.uint8))
        if (i + 1) % 200 == 0:
            print(f"    infer {i + 1}/{len(items)}", flush=True)
    return probs


def evaluate(probs, items, thr: float, min_area: int = MIN_AREA):
    """在原始分辨率上评估。probs 是 uint8 概率，thr 在 [0,1]。

    返回原始统计（含每张缺陷图的最大宽度），配 summarize()/width_stats() 使用。
    """
    t = int(round(thr * 255))
    st = {"thr": thr, "min_area": min_area, "dice": [], "iou": [], "rec": [],
          "gt_w": [], "pr_w": [], "names": [], "tp": 0.0, "fp": 0.0, "fn": 0.0,
          "n_def": 0, "n_norm": 0, "fp_img": 0, "flag_def": 0}
    for p8, it in zip(probs, items):
        gt = it["mask"][:, :it["W"]]
        pred = postprocess(p8[:, :it["W"]] >= t, min_area)
        if it["defect"]:
            st["n_def"] += 1
            st["flag_def"] += int(pred.any())
            d, j = dice_iou(pred, gt)
            st["dice"].append(d)
            st["iou"].append(j)
            st["rec"].append(pixel_recall(pred, gt))
            st["tp"] += float(np.logical_and(pred, gt).sum())
            st["fp"] += float(np.logical_and(pred, ~gt).sum())
            st["fn"] += float(np.logical_and(~pred, gt).sum())
            st["gt_w"].append(max_width_px(gt))
            st["pr_w"].append(max_width_px(pred, min_area))
            st["names"].append(it["name"])
        elif not np.asarray(it["mask"]).any():          # 正常图（GT 全空）
            st["n_norm"] += 1
            st["fp_img"] += int(pred.any())
    st["gt_w"] = np.array(st["gt_w"], np.float64)
    st["pr_w"] = np.array(st["pr_w"], np.float64)
    return st


def summarize(st: dict) -> dict:
    """把 evaluate() 的原始统计压成报告用的数（不含逐图数组）。"""
    tp, fp, fn = st["tp"], st["fp"], st["fn"]
    return {
        "thr": st["thr"], "min_area": st["min_area"],
        "dice": float(np.mean(st["dice"])) if st["dice"] else 0.0,      # 逐图平均（缺陷图）
        "dice_pooled": 2 * tp / max(2 * tp + fp + fn, 1e-9),             # 像素池化
        "iou": float(np.mean(st["iou"])) if st["iou"] else 0.0,
        "iou_pooled": tp / max(tp + fp + fn, 1e-9),
        "pix_recall": float(np.mean(st["rec"])) if st["rec"] else 0.0,
        "pix_recall_pooled": tp / max(tp + fn, 1e-9),
        "img_recall": st["flag_def"] / max(st["n_def"], 1),
        "overkill": st["fp_img"] / max(st["n_norm"], 1),
        "n_def": st["n_def"], "n_norm": st["n_norm"],
        "n_missed_img": st["n_def"] - st["flag_def"],
    }


def width_stats(st: dict, detected_only: bool = False):
    """最大宽度误差（px）。detected_only=True 时丢掉“整张图没检出”的样本——
    那些误差是 -GT 宽度，属于检出问题，不该混进测量误差的分布。"""
    g, p = st["gt_w"], st["pr_w"]
    ok = (g > 0) & ((p > 0) if detected_only else True)
    if ok.sum() == 0:
        return {"n": 0, "gt_width_median_px": 0.0, "pred_width_median_px": 0.0,
                "bias_median_px": 0.0, "abs_median_px": 0.0, "abs_p90_px": 0.0,
                "abs_p95_px": 0.0, "abs_median_mm": 0.0, "abs_p95_mm": 0.0,
                "bias_median_mm": 0.0, "frac_le_1px": 0.0, "frac_le_2px": 0.0,
                "frac_le_4px": 0.0, "frac_over_5px": 0.0,
                "missed_zero_width": int((g > 0).sum()), "err_px": np.zeros(0)}
    err = p[ok] - g[ok]
    a = np.abs(err)
    return {
        "n": int(ok.sum()),
        "gt_width_median_px": float(np.median(g[ok])),
        "pred_width_median_px": float(np.median(p[ok])),
        "bias_median_px": float(np.median(err)),
        "abs_median_px": float(np.median(a)),
        "abs_p90_px": float(np.percentile(a, 90)),
        "abs_p95_px": float(np.percentile(a, 95)),
        "abs_median_mm": float(np.median(a) * MM_PER_PX),
        "abs_p95_mm": float(np.percentile(a, 95) * MM_PER_PX),
        "bias_median_mm": float(np.median(err) * MM_PER_PX),
        "frac_le_1px": float((a <= 1).mean()),
        "frac_le_2px": float((a <= 2).mean()),
        "frac_le_4px": float((a <= 4).mean()),
        "frac_over_5px": float((a > 5).mean()),
        "missed_zero_width": int(((g > 0) & (p <= 0)).sum()),
        "err_px": err,
    }


# ----------------------------------------------------------------------------- training

def choose_threshold(probs, items, min_area=MIN_AREA, budget=OVERKILL_BUDGET):
    """只在 val 上选阈值，返回两条规则的点，和完整的扫描表。

    规则 B（部署用）：满足过杀预算的阈值里 val Dice 最高——把“要报的指标”
    直接当作目标，标准的有约束优化。
    规则 A（对照）：满足预算的最低阈值，即最灵敏的那个。它的毛病是总贴着
    网格下界跑，等于在用一个没有指标含义的极端值；本数据集上它还会在 test
    上越过预算（见 report 的反例）。
    """
    grid = [round(0.02 + 0.02 * i, 2) for i in range(49)]
    rows = []
    for t in grid:
        r = summarize(evaluate(probs, items, t, min_area))
        rows.append((t, r["overkill"], r["pix_recall_pooled"], r["dice"], r["img_recall"]))
    ok = [r for r in rows if r[1] <= budget]
    if ok:
        pick_b = max(ok, key=lambda r: (round(r[3], 5), -r[0]))
        pick_a = ok[0]
    else:
        pick_b = pick_a = min(rows, key=lambda r: (r[1], -r[2]))
    return {"thr": pick_b[0], "thr_lowest": pick_a[0], "rows": rows}


# ----------------------------------------------------------------------------- selftest

# --------------------------------------------------------------------------- 框架桥接
def load_items(adapter, keys) -> list[dict]:
    """Adapter samples -> the dict layout the ported functions expect.

    Padding to PATCH uses reflect for the image and zeros for the mask, exactly as
    the lab does: zero-padding the image creates a hard edge that the model reads
    as structure, and it then predicts a defect along that edge.
    """
    from PIL import Image

    out = []
    for k in keys:
        p = adapter.path_of(k)
        g = adapter.mask_of(k)
        im = np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8)
        m = np.asarray(Image.open(g).convert("L"), dtype=np.uint8)
        if m.shape != im.shape[:2]:
            m = cv2.resize(m, (im.shape[1], im.shape[0]), interpolation=cv2.INTER_NEAREST)
        H, W = im.shape[:2]
        if W > PATCH:
            im = cv2.resize(im, (PATCH, H), interpolation=cv2.INTER_AREA)
            m = cv2.resize(m, (PATCH, H), interpolation=cv2.INTER_NEAREST)
            W = PATCH
        pad = PATCH - W
        if pad > 0:
            im = np.pad(im, ((0, 0), (0, pad), (0, 0)), mode="reflect")
            m = np.pad(m, ((0, 0), (0, pad)), mode="constant")
        mb = m > 0
        out.append({"name": k, "img": im, "mask": mb, "H": H, "W": W,
                    "defect": bool(mb.any())})
    return out


def evaluate_probs(probs, items, *, domain: str, data_sha: str, thr: float,
                   min_area: int = MIN_AREA) -> EvalResult:
    st = evaluate(probs, items, thr, min_area)
    s = summarize(st)
    w = width_stats(st, detected_only=True)
    return EvalResult(
        task="segmentation", domain=domain, data_sha=data_sha,
        n={"images": len(items), "defects": s["n_def"], "negatives": s["n_norm"]},
        metrics={"dice": s["dice"], "iou": s["iou"], "img_recall": s["img_recall"],
                 "overkill": s["overkill"], "pix_recall": s["pix_recall_pooled"],
                 "width_abs_median_px": w["abs_median_px"], "width_abs_p95_px": w["abs_p95_px"]},
        at_operating_point={"threshold": thr, "min_area": min_area,
                            "dice": s["dice"], "overkill": s["overkill"]},
        per_class={"surface_defect": {"dice": s["dice"], "iou": s["iou"]}},
        extras={"dice_pooled": s["dice_pooled"], "iou_pooled": s["iou_pooled"],
                "width": {k: v for k, v in w.items() if k != "err_px"}},
    )
