#!/usr/bin/env python3
"""Lab 11 · KolektorSDD2 小型 U-Net：分割 → mask → 最大宽度实测。

纯 torch（不引入 torchvision）。只有 numpy / opencv / Pillow / torch 四个依赖。

用法（工作目录 = 仓库根，解释器用仓库 .venv）：
  # 1) 自检：合成张量前向+反向 1 step，断言损失有限
  .venv/bin/python labs/11-segmentation-train/lab11_unet.py --selftest
  # 2) 小样本烟测（30 张、1 epoch，确认数据管道通）
  .venv/bin/python labs/11-segmentation-train/lab11_unet.py --data data/interim/ksdd2 --smoke
  # 3) 真训 + 评估（test 只在前向一次后评，不参与选阈值/选权重）
  .venv/bin/python labs/11-segmentation-train/lab11_unet.py --data data/interim/ksdd2
  # 4) 只评估：读 best.pt 重跑，必须复现第 3 步的数字
  .venv/bin/python labs/11-segmentation-train/lab11_unet.py --data data/interim/ksdd2 --eval-only

产出：
  labs/11-segmentation-train/artifacts/{best.pt,train.log,val_curve.json,train_meta.json}  （权重与日志，进 .gitignore）
  labs/11-segmentation-train/report/{report.md,metrics.json}               （只写 metrics.json；report.md 手写）

数据假设：{data}/train 与 {data}/test，每张 <name>.png 配一张 <name>_GT.png（0/255）。
KSDD2 的 GT 对正常图也是空 mask，所以“缺陷图”= mask 有正像素的图。
"""

import argparse
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

PATCH = 256          # 输入图块边长
STRIDE = 160         # 全图滑窗步长（与 256 重叠 96 px，约 37%）
MIN_AREA = 20        # 后处理：去掉 <20 px 的碎点（0.1 mm/px 下 0.2 mm²）
MM_PER_PX = 0.1      # 本书统一算术口径，不是 KSDD2 标定值，见 report.md
OVERKILL_BUDGET = 0.05   # 固定过杀率：正常图被误报的比例 ≤5%

ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / "labs" / "11-segmentation-train"


# ----------------------------------------------------------------------------- utils
def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def now() -> float:
    return time.time()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ----------------------------------------------------------------------------- data
def index_split(d: Path):
    """返回 [(image_path, mask_path)]。丢掉 ' (copy)' 副本（KSDD2 包里有一对）。"""
    items = []
    for p in sorted(d.glob("*.png")):
        if " (copy)" in p.name or p.stem.endswith("_GT"):
            continue
        g = d / (p.stem + "_GT.png")
        if not g.exists():
            raise FileNotFoundError(f"缺 mask: {g}")
        items.append((p, g))
    return items


def load_item(p: Path, g: Path):
    """读一张图+mask，宽补到 PATCH（reflect 补图、mask 补 0），保留原始尺寸。"""
    im = np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8)
    m = np.asarray(Image.open(g).convert("L"), dtype=np.uint8)
    if m.shape != im.shape[:2]:
        m = cv2.resize(m, (im.shape[1], im.shape[0]), interpolation=cv2.INTER_NEAREST)
    H, W = im.shape[:2]
    if W > PATCH:                                  # 本数据集不会发生，留个明确出口
        im = cv2.resize(im, (PATCH, H), interpolation=cv2.INTER_AREA)
        m = cv2.resize(m, (PATCH, H), interpolation=cv2.INTER_NEAREST)
        W = PATCH
    pad = PATCH - W
    if pad > 0:
        im = np.pad(im, ((0, 0), (0, pad), (0, 0)), mode="reflect")
        m = np.pad(m, ((0, 0), (0, pad)), mode="constant")
    mb = m > 0
    ys, xs = np.nonzero(mb)
    return {
        "name": p.stem,
        "img": im,                     # (H, PATCH, 3) uint8
        "mask": mb,                    # (H, PATCH) bool
        "H": H, "W": W,
        "ys": ys.astype(np.int32), "xs": xs.astype(np.int32),
        "defect": bool(ys.size),
    }


def load_split(d: Path, limit: int | None = None, seed: int = 0):
    items = [load_item(p, g) for p, g in index_split(d)]
    if limit and limit < len(items):
        # 平衡抽样：一半缺陷图、一半正常图，保证烟测里两种样本都在
        rng = np.random.default_rng(seed)
        pos = [it for it in items if it["defect"]]
        neg = [it for it in items if not it["defect"]]
        npos = min(len(pos), max(1, limit // 2))
        pick = [pos[i] for i in rng.permutation(len(pos))[:npos]]
        pick += [neg[i] for i in rng.permutation(len(neg))[:limit - npos]]
        items = pick
    return items


def sample_patch(it, rng, positive: bool):
    """正样本：以随机缺陷像素为中心 ±96 px 抖动裁切（缺陷必在块内）。
    负样本：高度方向随机裁切。宽度方向已补满 PATCH，无横向裁切自由度。"""
    H = it["H"]
    if positive and it["ys"].size:
        k = int(rng.integers(it["ys"].size))
        y0 = int(np.clip(it["ys"][k] + rng.integers(-96, 97) - PATCH // 2, 0, H - PATCH))
    else:
        y0 = int(rng.integers(0, H - PATCH + 1))
    return it["img"][y0:y0 + PATCH], it["mask"][y0:y0 + PATCH]


def augment(img, mask, rng):
    if rng.random() < 0.5:
        img, mask = img[:, ::-1], mask[:, ::-1]
    if rng.random() < 0.5:
        img, mask = img[::-1], mask[::-1]
    x = img.astype(np.float32) / 255.0
    x = x * (1.0 + rng.uniform(-0.15, 0.15)) + rng.uniform(-0.08, 0.08)
    x = np.clip(x, 0.0, 1.0)
    return np.ascontiguousarray(x), mask


# ----------------------------------------------------------------------------- model
def conv_block(ci, co):
    return nn.Sequential(
        nn.Conv2d(ci, co, 3, padding=1, bias=False), nn.BatchNorm2d(co), nn.ReLU(inplace=True),
        nn.Conv2d(co, co, 3, padding=1, bias=False), nn.BatchNorm2d(co), nn.ReLU(inplace=True),
    )


class UNet(nn.Module):
    """3 下 3 上，base=16（16/32/64/128）。输出单通道 logit，与输入同尺寸。"""

    def __init__(self, base: int = 16, in_ch: int = 3):
        super().__init__()
        self.e1 = conv_block(in_ch, base)
        self.e2 = conv_block(base, base * 2)
        self.e3 = conv_block(base * 2, base * 4)
        self.b = conv_block(base * 4, base * 8)
        self.d3 = conv_block(base * 8 + base * 4, base * 4)
        self.d2 = conv_block(base * 4 + base * 2, base * 2)
        self.d1 = conv_block(base * 2 + base, base)
        self.out = nn.Conv2d(base, 1, 1)

    def forward(self, x):
        s1 = self.e1(x)
        s2 = self.e2(F.max_pool2d(s1, 2))
        s3 = self.e3(F.max_pool2d(s2, 2))
        b = self.b(F.max_pool2d(s3, 2))
        u = F.interpolate(b, scale_factor=2, mode="bilinear", align_corners=False)
        u = self.d3(torch.cat([u, s3], 1))
        u = F.interpolate(u, scale_factor=2, mode="bilinear", align_corners=False)
        u = self.d2(torch.cat([u, s2], 1))
        u = F.interpolate(u, scale_factor=2, mode="bilinear", align_corners=False)
        u = self.d1(torch.cat([u, s1], 1))
        return self.out(u)


def seg_loss(logit, target, eps: float = 1.0):
    """BCE + soft Dice，各 0.5。前景 <1% 时单用 BCE 会退化成全零（第 18 章）。"""
    bce = F.binary_cross_entropy_with_logits(logit, target)
    p = torch.sigmoid(logit)
    dims = (1, 2, 3)
    inter = (p * target).sum(dims)
    dice = 1.0 - ((2 * inter + eps) / (p.sum(dims) + target.sum(dims) + eps)).mean()
    return 0.5 * bce + 0.5 * dice


# ----------------------------------------------------------------------------- inference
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
def build_batch(pool_pos, pool_neg, rng, bs, pos_ratio=0.5):
    xs, ys = [], []
    npos = int(round(bs * pos_ratio))
    for i in range(bs):
        if i < npos and pool_pos:
            img, m = sample_patch(pool_pos[int(rng.integers(len(pool_pos)))], rng, True)
        else:
            img, m = sample_patch(pool_neg[int(rng.integers(len(pool_neg)))], rng, False)
        x, m = augment(img, m, rng)
        xs.append(x)
        ys.append(m.astype(np.float32))
    X = torch.from_numpy(np.stack(xs)).permute(0, 3, 1, 2)
    Y = torch.from_numpy(np.stack(ys)).unsqueeze(1)
    return X, Y


def split_train_val(items, val_frac=0.20, val_normals=300, seed=0):
    rng = np.random.default_rng(seed)
    defect = [it for it in items if it["defect"]]
    norm = [it for it in items if not it["defect"]]
    d_idx = rng.permutation(len(defect))
    n_def_val = max(1, int(round(len(defect) * val_frac)))
    val = [defect[i] for i in d_idx[:n_def_val]]
    train = [defect[i] for i in d_idx[n_def_val:]]
    n_idx = rng.permutation(len(norm))
    n_val = min(val_normals, len(norm) // 5)
    val += [norm[i] for i in n_idx[:n_val]]
    train += [norm[i] for i in n_idx[n_val:]]
    return train, val


def train(model, train_items, val_items, args, device, logf):
    pos_pool = [it for it in train_items if it["defect"]]
    neg_pool = train_items
    rng = np.random.default_rng(args.seed)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.005)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    best = {"dice": -1.0, "epoch": -1, "state": None}
    curve = []
    pos_frac, n_pix, n_pat, n_pos_pat = 0.0, 0, 0, 0
    t0 = now()
    for ep in range(1, args.epochs + 1):
        model.train()
        run, seen = 0.0, 0
        for _ in range(args.steps):
            X, Y = build_batch(pos_pool, neg_pool, rng, args.batch)
            X = X.to(device, non_blocking=True).contiguous(memory_format=torch.channels_last)
            Y = Y.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logit = model(X)
                loss = seg_loss(logit, Y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            run += float(loss.detach())
            seen += 1
            pos_frac += float(Y.sum())
            n_pix += Y.numel()
            n_pat += Y.shape[0]
            n_pos_pat += int((Y.sum((1, 2, 3)) > 0).sum())
        sched.step()
        model.eval()
        probs = collect_probs_quiet(model, val_items, device)
        raw = evaluate(probs, val_items, 0.5)
        v = summarize(raw)
        w = width_stats(raw, detected_only=True)
        curve.append({"epoch": ep, "lr": sched.get_last_lr()[0], "train_loss": run / seen,
                      "val_dice": v["dice"], "val_iou": v["iou"], "val_pix_recall": v["pix_recall"],
                      "val_overkill": v["overkill"], "val_width_abs_median_px": w["abs_median_px"]})
        line = (f"[ep {ep:02d}] loss {run/seen:.4f} val_dice {v['dice']:.4f} val_iou {v['iou']:.4f} "
                f"recall {v['pix_recall']:.4f} overkill {v['overkill']:.3f} "
                f"w_med {w['abs_median_px']:.2f}px  {now()-t0:.0f}s")
        print(line, flush=True)
        logf.write(line + "\n"); logf.flush()
        if v["dice"] > best["dice"] + 1e-4:
            best = {"dice": v["dice"], "epoch": ep,
                    "state": {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}}
        elif ep - best["epoch"] >= args.patience:
            print(f"early stop: {args.patience} epoch 无提升（best ep {best['epoch']}）", flush=True)
            break
    train_s = now() - t0
    model.load_state_dict(best["state"])
    return best, curve, train_s, {"patch_pos_pixel_frac": pos_frac / max(n_pix, 1),
                                 "patch_with_defect_frac": n_pos_pat / max(n_pat, 1)}


@torch.no_grad()
def collect_probs_quiet(model, items, device):
    return collect_probs(model, items, device)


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
def selftest(device):
    seed_all(0)
    model = UNet(base=16, in_ch=3).to(device)
    n_par = sum(p.numel() for p in model.parameters())
    x = torch.rand(2, 3, PATCH, PATCH, device=device)
    y = (torch.rand(2, 1, PATCH, PATCH, device=device) > 0.97).float()
    y[0, :, 100:130, 80:140] = 1.0                       # 保证有一块真前景
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    loss = seg_loss(model(x), y)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    gnorm = float(torch.sqrt(sum((p.grad ** 2).sum() for p in model.parameters() if p.grad is not None)))
    opt.step()
    out = model(x)
    print(f"selftest: params={n_par} out={tuple(out.shape)} loss={float(loss.detach()):.4f} grad_norm={gnorm:.4f}")
    assert tuple(out.shape) == (2, 1, PATCH, PATCH), out.shape
    assert torch.isfinite(loss), "loss 非有限"
    assert gnorm > 0 and np.isfinite(gnorm), f"grad 异常 {gnorm}"
    # 宽度函数自检：20×6 的矩形，短边应等于 6
    m = np.zeros((40, 40), bool); m[10:16, 5:25] = True
    w = max_width_px(m)
    print(f"selftest: max_width(20x6 rect) = {w:.3f} px")
    assert abs(w - 6.0) < 0.6, w
    # 后处理自检：1 px 碎点应被去掉
    m2 = np.zeros((40, 40), bool); m2[20, 20] = True
    assert not postprocess(m2).any()
    print("selftest: OK")
    return 0


# ----------------------------------------------------------------------------- main
def dataset_stats(items):
    """数据集层面的统计：正像素占比、缺陷面积、GT 最大宽度。"""
    pos = sum(int(it["mask"].sum()) for it in items)
    tot = sum(int(it["mask"].size) for it in items)
    d = [it for it in items if it["defect"]]
    area = np.array([it["mask"].sum() for it in d], np.float64)
    frac = np.array([it["mask"].sum() / it["mask"].size for it in d], np.float64)
    w = np.array([max_width_px(it["mask"]) for it in d], np.float64)
    return {
        "pos_pixel_frac": pos / max(tot, 1),
        "pos_pixels": int(pos), "pixels": int(tot),
        "n_defect_img": len(d),
        "defect_frac_median": float(np.median(frac)) if d else 0.0,
        "defect_area_px_median": float(np.median(area)) if d else 0.0,
        "defect_area_px_min": float(area.min()) if d else 0.0,
        "gt_width_px_median": float(np.median(w)) if d else 0.0,
        "gt_width_px_p10": float(np.percentile(w, 10)) if d else 0.0,
        "gt_width_px_p90": float(np.percentile(w, 90)) if d else 0.0,
        "gt_width_px_min": float(w.min()) if d else 0.0,
        "gt_width_px_max": float(w.max()) if d else 0.0,
    }
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--data", default=str(ROOT / "data/interim/ksdd2"))
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--smoke", action="store_true", help="小样本 1 epoch 烟测")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default=str(LAB / "artifacts"))
    ap.add_argument("--report-dir", default=str(LAB / "report"))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--eval-only", action="store_true", help="跳过训练，读 best.pt 只评估")
    args = ap.parse_args(argv)

    device = torch.device(args.device)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    if args.selftest:
        return selftest(device)

    if args.smoke:
        args.epochs, args.steps, args.limit = 1, 20, (args.limit or 40)
        if args.out == str(LAB / "artifacts"):
            args.out = str(LAB / "artifacts/smoke")
        if args.report_dir == str(LAB / "report"):
            args.report_dir = str(LAB / "artifacts/smoke")

    data = Path(args.data)
    root_train, root_test = data / "train", data / "test"
    if not root_train.is_dir():
        print(f"找不到 {root_train}；先解包 KolektorSDD2.zip 到 {data}", file=sys.stderr)
        return 2

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    rdir = Path(args.report_dir); rdir.mkdir(parents=True, exist_ok=True)
    seed_all(args.seed)
    print(f"device={device} torch={torch.__version__}", flush=True)

    t_load = now()
    train_all = load_split(root_train, args.limit, args.seed)
    test_items = load_split(root_test, args.limit if args.smoke else None, args.seed)
    load_s = now() - t_load
    n_def_tr = sum(it["defect"] for it in train_all)
    n_def_te = sum(it["defect"] for it in test_items)
    print(f"train {len(train_all)} 张（缺陷 {n_def_tr}）test {len(test_items)} 张（缺陷 {n_def_te}）"
          f" 载入 {load_s:.1f}s", flush=True)

    train_items, val_items = split_train_val(train_all, seed=args.seed)
    print(f"split: train {len(train_items)}（缺陷 {sum(i['defect'] for i in train_items)}）"
          f" val {len(val_items)}（缺陷 {sum(i['defect'] for i in val_items)}）", flush=True)

    model = UNet(base=16, in_ch=3).to(device)
    model = model.to(memory_format=torch.channels_last)   # 实测 142→91 ms/step（GB10）
    n_par = sum(p.numel() for p in model.parameters())
    ckpt = out / "best.pt"
    log_path = out / "train.log"

    if args.eval_only and ckpt.exists():
        model.load_state_dict(torch.load(ckpt, map_location=device))
        model.eval()      # 必须：train() 模式下 BatchNorm 用 batch 统计量、且会覆写 running 统计
        curve = []
        if (out / "val_curve.json").exists():
            curve = json.loads((out / "val_curve.json").read_text())
        best = {"dice": -1.0, "epoch": -1}
        for r in curve:                       # 与 train() 里的“提升即替换”判据完全一致
            if r["val_dice"] > best["dice"] + 1e-4:
                best = {"dice": r["val_dice"], "epoch": r["epoch"]}
        train_s, sample_stats = 0.0, {}
        # 训练期才有的统计（patch 采样分布）从旁文件恢复；重评估不该把它们清零
        meta_p = out / "train_meta.json"
        if meta_p.exists():
            _m = json.loads(meta_p.read_text())
            sample_stats = _m.get("sample_stats", {})
            if best["epoch"] < 0 and "best_epoch" in _m:
                best = {"dice": _m.get("best_val_dice", -1.0), "epoch": _m["best_epoch"]}

    else:
        with open(log_path, "a") as logf:
            best, curve, train_s, sample_stats = train(model, train_items, val_items, args, device, logf)
        torch.save(best["state"], ckpt)
        (out / "val_curve.json").write_text(json.dumps(curve, indent=1))
        (out / "train_meta.json").write_text(json.dumps(
            {"epochs_run": len(curve), "steps_per_epoch": args.steps, "batch": args.batch,
             "best_epoch": best["epoch"], "best_val_dice": best["dice"],
             "sample_stats": sample_stats}, indent=1, ensure_ascii=False))
    print(f"best epoch {best['epoch']} val_dice {best['dice']:.4f} 训练 {train_s:.0f}s", flush=True)

    # ---- val：选阈值（只用 val；test 不参与任何选择）
    t_inf = now()
    val_probs = collect_probs(model, val_items, device)
    t_thr0 = now()
    pick = choose_threshold(val_probs, val_items)
    thr, thr_low, thr_rows = pick["thr"], pick["thr_lowest"], pick["rows"]
    t_thr = now() - t_thr0
    val_inf_s = t_thr0 - t_inf
    val_sum = summarize(evaluate(val_probs, val_items, thr))
    val_sum_low = summarize(evaluate(val_probs, val_items, thr_low))
    print(f"val 选阈值 thr={thr:.2f}（规则 B：预算内 val Dice 最高）推理 {val_inf_s:.1f}s "
          f"val dice {val_sum['dice']:.4f} overkill {val_sum['overkill']:.3f}", flush=True)
    print(f"    对照规则 A（最低阈值）thr={thr_low:.2f} val dice {val_sum_low['dice']:.4f} "
          f"overkill {val_sum_low['overkill']:.3f}", flush=True)

    # ---- test：只前向一次，之后所有阈值共用这一份概率（不再回看 test 调参）
    t_te = now()
    test_probs = collect_probs(model, test_items, device)
    test_inf_s = now() - t_te

    raw_thr = evaluate(test_probs, test_items, thr)
    raw_low = evaluate(test_probs, test_items, thr_low)
    raw_half = evaluate(test_probs, test_items, 0.5)
    raw_noarea = evaluate(test_probs, test_items, thr, min_area=0)
    sum_thr, sum_low = summarize(raw_thr), summarize(raw_low)
    sum_half, sum_noarea = summarize(raw_half), summarize(raw_noarea)
    w_low = width_stats(raw_low)
    # 主口径：漏检的图宽度记 0（检出问题会经过宽度传下去）；附加口径：只统计检出的图
    w_all = width_stats(raw_thr)
    w_det = width_stats(raw_thr, detected_only=True)
    w_half_all = width_stats(raw_half)
    w_half_det = width_stats(raw_half, detected_only=True)
    print(f"test@thr{thr}: dice {sum_thr['dice']:.4f} iou {sum_thr['iou']:.4f} "
          f"img_recall {sum_thr['img_recall']:.3f} overkill {sum_thr['overkill']:.3f} "
          f"w_med {w_det['abs_median_px']:.2f}px w_p95 {w_det['abs_p95_px']:.2f}px", flush=True)

    sens = []
    for t in (0.3, 0.5, 0.7):
        raw = evaluate(test_probs, test_items, t)
        s = summarize(raw)
        w = width_stats(raw, detected_only=True)
        wa = width_stats(raw)
        sens.append({"thr": t, "dice": s["dice"], "dice_pooled": s["dice_pooled"],
                     "iou": s["iou"], "iou_pooled": s["iou_pooled"],
                     "pix_recall_pooled": s["pix_recall_pooled"], "img_recall": s["img_recall"],
                     "overkill": s["overkill"], "w_med_px": w["abs_median_px"],
                     "w_p95_px": w["abs_p95_px"], "w_med_px_all": wa["abs_median_px"],
                     "w_p95_px_all": wa["abs_p95_px"], "bias_median_px": w["bias_median_px"],
                     "frac_le_2px": w["frac_le_2px"], "missed": wa["missed_zero_width"]})
        print(f"  thr {t}: dice {s['dice']:.4f} iou {s['iou']:.4f} overkill {s['overkill']:.3f} "
              f"w_med {w['abs_median_px']:.2f} w_p95 {w['abs_p95_px']:.2f}", flush=True)

    # ---- 过杀率-召回曲线（test，同一份概率，纯后处理）
    curve_pts = []
    for t in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
        s = summarize(evaluate(test_probs, test_items, t))
        curve_pts.append({"thr": t, "overkill": s["overkill"],
                          "pix_recall_pooled": s["pix_recall_pooled"],
                          "img_recall": s["img_recall"], "dice": s["dice"]})

    total_s = load_s + train_s + val_inf_s + t_thr + test_inf_s

    per_image = [{"name": n, "gt_w_px": round(float(g), 2), "pred_w_px": round(float(q), 2)}
                 for n, g, q in zip(raw_thr["names"], raw_thr["gt_w"], raw_thr["pr_w"])]

    stats = {
        "data": {
            "path": str(data.relative_to(ROOT)) if str(data).startswith(str(ROOT)) else str(data),
            "zip_sha256": sha256_file(ROOT / "data/raw/KolektorSDD2.zip")
            if (ROOT / "data/raw/KolektorSDD2.zip").exists() else None,
            "zip_bytes": (ROOT / "data/raw/KolektorSDD2.zip").stat().st_size
            if (ROOT / "data/raw/KolektorSDD2.zip").exists() else None,
            "source_url": "https://data.vicos.si/datasets/KSDD/KolektorSDD2.zip",
            "train_images": len(train_all), "train_defect": n_def_tr,
            "test_images": len(test_items), "test_defect": n_def_te,
            "train_split": {"train": len(train_items),
                            "train_defect": sum(i["defect"] for i in train_items),
                            "val": len(val_items),
                            "val_defect": sum(i["defect"] for i in val_items)},
            "img_hw_range_train": [int(min(i["H"] for i in train_all)),
                                   int(max(i["H"] for i in train_all)),
                                   int(min(i["W"] for i in train_all)),
                                   int(max(i["W"] for i in train_all))],
            "stats_train": dataset_stats(train_all),
            "stats_test": dataset_stats(test_items),
        },
        "commands": {
            "selftest": "env -u PYTHONPATH .venv/bin/python labs/11-segmentation-train/lab11_unet.py --selftest",
            "train_eval": "env -u PYTHONPATH .venv/bin/python labs/11-segmentation-train/lab11_unet.py --data data/interim/ksdd2",
            "smoke": "env -u PYTHONPATH .venv/bin/python labs/11-segmentation-train/lab11_unet.py --data data/interim/ksdd2 --smoke",
            "argv": [str(a) for a in sys.argv],
        },
        "thr_rule": {"deployed": "B: argmax val Dice s.t. overkill<=budget",
                     "alternate": "A: lowest thr s.t. overkill<=budget",
                     "thr_A": thr_low, "thr_B": thr},
        "config": {"model": "UNet base16 3down/3up", "params": n_par, "in_ch": 3,
                   "patch": PATCH, "stride": STRIDE, "min_area": MIN_AREA,
                   "mm_per_px": MM_PER_PX, "overkill_budget": OVERKILL_BUDGET,
                   "loss": "0.5*BCE+0.5*softDice", "opt": "AdamW", "lr": args.lr,
                   "epochs_max": args.epochs, "steps_per_epoch": args.steps,
                   "batch": args.batch, "seed": args.seed,
                   "amp": "bf16 autocast (train only)", "channels_last": True,
                   "aug": "hflip/vflip + brightness/contrast jitter",
                   "sampling": "50% 缺陷像素中心 patch（±96 px 抖动）+ 50% 随机 patch",
                   **sample_stats},
        "val": val_sum,
        "val_rule_lowest": val_sum_low,
        "test_at_val_thr": sum_thr,
        "test_at_rule_lowest": {**sum_low, "width": {k: v for k, v in w_low.items() if k != "err_px"}},
        "test_at_0.5": sum_half,
        "width": {k: v for k, v in w_det.items() if k != "err_px"},
        "width_all": {k: v for k, v in w_all.items() if k != "err_px"},
        "width_0.5": {k: v for k, v in w_half_det.items() if k != "err_px"},
        "width_0.5_all": {k: v for k, v in w_half_all.items() if k != "err_px"},
        "threshold_sensitivity": sens,
        "min_area_ablation": {"thr": thr, "with_min_area": sum_thr, "no_min_area": sum_noarea},
        "pr_curve": curve_pts,
        "val_threshold_scan": [{"thr": r[0], "overkill": r[1], "pix_recall": r[2],
                                "dice": r[3], "img_recall": r[4]} for r in thr_rows],
        "timing_s": {"load": round(load_s, 1), "train_total": round(train_s, 1),
                     "val_inference": round(val_inf_s, 1), "threshold_scan": round(t_thr, 1),
                     "test_inference": round(test_inf_s, 1), "total": round(total_s, 1)},
        "device": {"name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
                   "torch": torch.__version__,
                   "cuda": torch.version.cuda if device.type == "cuda" else None},
        "best_epoch": best["epoch"], "best_val_dice": best["dice"],
        "val_curve": curve,
        "per_image_width": per_image,
    }
    (rdir / "metrics.json").write_text(json.dumps(stats, indent=1, ensure_ascii=False))
    print(f"写到 {rdir/'metrics.json'}；总耗时 {total_s:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())