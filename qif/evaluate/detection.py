"""Detection metrics: AP@0.5, recall at a fixed false-positive budget, per-size recall.

Ported from `labs/10-detection-train/eval.py` verbatim, on purpose. A byte-level
copy is the only way to be sure the framework and the book report the same number;
`qif/tests/test_detection_parity.py` imports the original and compares outputs, so
any future edit to either side that changes behaviour fails loudly.

Only three things changed: the torch `predict()` helper stays in the lab (it needs
a model), `size_bucket` moved in-tree, and `evaluate()` wraps the results into the
framework's EvalResult.
"""

from __future__ import annotations

import numpy as np

from qif.evaluate.base import EvalResult

IOU_THR = 0.5


def size_bucket(side: float) -> str:
    """与 labs/10 的 dataset.size_bucket 完全一致：分档边界改动会让两个实现的数字分叉。"""
    if side < 32:
        return "<32"
    if side < 64:
        return "32-64"
    return ">=64"


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a: (N,4) b: (M,4) 均为 x1,y1,x2,y2 -> (N,M)"""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    iw = np.clip(ix2 - ix1, 0, None)
    ih = np.clip(iy2 - iy1, 0, None)
    inter = iw * ih
    area_a = np.clip(a[:, 2] - a[:, 0], 0, None) * np.clip(a[:, 3] - a[:, 1], 0, None)
    area_b = np.clip(b[:, 2] - b[:, 0], 0, None) * np.clip(b[:, 3] - b[:, 1], 0, None)
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-9), 0.0).astype(np.float32)


def _match_class(dets: list[dict], gts: list[np.ndarray], c: int, thr: float) -> dict:
    """按分数降序贪心匹配，返回 tp/scores（同一顺序）、该类真值数、检出数。

    贪心顺序是「分数高的先挑」：一个真值只能被一个框认领，同一类里多出来的框
    记 FP，这些 FP 之后会被 FPPI 预算用掉。
    """
    items = []
    ngt = 0
    for i, (d, g) in enumerate(zip(dets, gts)):
        gg = g[g[:, 0] == c][:, 1:5] if len(g) else np.zeros((0, 4))
        ngt += len(gg)
        sel = np.where(d["cls"] == c)[0]
        for j in sel:
            items.append((float(d["scores"][j]), i, d["boxes"][j]))
    items.sort(key=lambda t: -t[0])
    tp = np.zeros(len(items), bool)
    used = {i: np.zeros(int((g[:, 0] == c).sum()) if len(g) else 0, bool)
            for i, g in enumerate(gts)}
    for j, (_s, i, b) in enumerate(items):
        gg = gts[i][gts[i][:, 0] == c][:, 1:5] if len(gts[i]) else np.zeros((0, 4))
        if len(gg) == 0:
            continue
        ious = iou_matrix(b[None], gg)[0]
        ious[used[i]] = -1.0
        k = int(np.argmax(ious))
        if ious[k] >= thr:
            used[i][k] = True
            tp[j] = True
    return {"tp": tp, "scores": np.array([t[0] for t in items], np.float32),
            "ngt": ngt, "ndet": len(items)}


def ap_per_class(dets: list[dict], gts: list[np.ndarray], num_classes: int = 4,
                 thr: float = IOU_THR) -> dict:
    """COCO 式全点插值 AP（每类各自排序，同一类的重复检测算 FP）。"""
    per = {}
    for c in range(num_classes):
        m = _match_class(dets, gts, c, thr)
        if m["ngt"] == 0:
            per[c] = {"ap": None, "n_gt": 0, "n_det": m["ndet"]}
            continue
        if m["ndet"] == 0:
            per[c] = {"ap": 0.0, "n_gt": m["ngt"], "n_det": 0, "recall_full": 0.0}
            continue
        ctp = np.cumsum(m["tp"])
        cfp = np.cumsum(~m["tp"])
        rec = ctp / m["ngt"]
        prec = ctp / np.maximum(ctp + cfp, 1e-9)
        mrec = np.concatenate(([0.0], rec, [1.0]))
        mpre = np.concatenate(([0.0], prec, [0.0]))
        for i in range(len(mpre) - 2, -1, -1):
            mpre[i] = max(mpre[i], mpre[i + 1])
        idx = np.where(mrec[1:] != mrec[:-1])[0]
        ap = float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))
        per[c] = {"ap": round(ap, 4), "n_gt": m["ngt"], "n_det": m["ndet"],
                  "recall_full": round(float(rec[-1]), 4)}
    vals = [v["ap"] for v in per.values() if v["ap"] is not None]
    return {"per_class": per, "map": round(float(np.mean(vals)) if vals else 0.0, 4)}


def sweep(dets: list[dict], gts: list[np.ndarray], num_classes: int = 4,
          thr: float = IOU_THR, n: int = 300) -> dict:
    """(阈值, 全类召回, 每图误报) 曲线。

    召回与误报都是全类汇总：同一类的重复框是误报，跨类别的框也是误报——评测器
    分不清「这是类 1 的缺陷」还是「类 2 的误报」，产线也不分。
    """
    nimg = len(gts)
    matched = {c: _match_class(dets, gts, c, thr) for c in range(num_classes)}
    ngt = sum(m["ngt"] for m in matched.values())
    flat = [(float(s), bool(t)) for m in matched.values()
            for s, t in zip(m["scores"], m["tp"])]
    if not flat:
        return {"thresholds": [], "recall": [], "fppi": [], "ngt": ngt, "nimg": nimg}
    flat.sort(key=lambda t: -t[0])
    sc = np.array([f[0] for f in flat])
    tpv = np.array([f[1] for f in flat])
    ctp, cfp = np.cumsum(tpv), np.cumsum(~tpv)
    rec = ctp / max(ngt, 1)
    fppi = cfp / max(nimg, 1)
    if len(sc) > n:
        pick = np.unique(np.linspace(0, len(sc) - 1, n).astype(int))
        sc, rec, fppi = sc[pick], rec[pick], fppi[pick]
    return {
        "thresholds": sc.round(5).tolist(),
        "recall": rec.round(5).tolist(),
        "fppi": fppi.round(5).tolist(),
        "ngt": ngt,
        "nimg": nimg,
    }


def pick_threshold(dets: list[dict], gts: list[np.ndarray], budget: float = 0.5,
                   num_classes: int = 4) -> dict:
    """在给定 split（valid）上挑阈值：每图误报 <= budget 的前提下召回最高。"""
    sw = sweep(dets, gts, num_classes=num_classes)
    if not sw["thresholds"]:
        return {"threshold": 1.0, "recall": 0.0, "fppi": 0.0, "ngt": sw["ngt"]}
    best = None
    for t, r, f in zip(sw["thresholds"], sw["recall"], sw["fppi"]):
        if f > budget:
            continue
        if best is None or r > best[0] + 1e-9 or (abs(r - best[0]) <= 1e-9 and t > best[1]):
            best = (r, t, f)
    if best is None:
        return {"threshold": 1.0, "recall": 0.0, "fppi": 0.0, "ngt": sw["ngt"]}
    return {"threshold": round(float(best[1]), 5), "recall": round(float(best[0]), 4),
            "fppi": round(float(best[2]), 4), "ngt": sw["ngt"]}


def operating_point(dets: list[dict], gts: list[np.ndarray], thr: float,
                    num_classes: int = 4, iou_thr: float = IOU_THR) -> dict:
    """固定阈值下的逐类召回 + 按缺陷尺寸分档召回（IoU>=0.5 算中）。"""
    per_cls = {}
    nfp_total = 0
    for c in range(num_classes):
        m = _match_class(dets, gts, c, iou_thr)
        kept = m["scores"] >= thr
        tp_kept = int(m["tp"][kept].sum())
        n_kept = int(kept.sum())
        nfp_total += n_kept - tp_kept
        per_cls[c] = {
            "recall": round(tp_kept / m["ngt"], 4) if m["ngt"] else None,
            "n_gt": m["ngt"],
            "n_det_above": n_kept,
            "n_fp_above": n_kept - tp_kept,
        }
    # 尺寸分档：逐 GT 看有没有同类、过阈值、IoU 达标的检出盖住它
    tallies = {"<32": [0, 0], "32-64": [0, 0], ">=64": [0, 0]}
    for d, g in zip(dets, gts):
        if len(g) == 0:
            continue
        for c, x1, y1, x2, y2 in g:
            side = float(np.sqrt(max((x2 - x1) * (y2 - y1), 0.0)))
            b = size_bucket(side)
            tallies[b][1] += 1
            sel = np.where((d["cls"] == c) & (d["scores"] >= thr))[0]
            if len(sel) == 0:
                continue
            ious = iou_matrix(d["boxes"][sel], np.array([[x1, y1, x2, y2]], np.float32))[:, 0]
            if ious.max() >= iou_thr:
                tallies[b][0] += 1
    by_size = {b: {"recall": round(h / t, 4) if t else None, "hit": h, "n_gt": t}
               for b, (h, t) in tallies.items()}
    hit = sum(v["hit"] for v in by_size.values())
    tot = sum(v["n_gt"] for v in by_size.values())
    return {
        "threshold": thr,
        "per_class_recall": per_cls,
        "by_size": by_size,
        "fppi": round(nfp_total / max(len(gts), 1), 4),
        "overall_recall": round(hit / max(tot, 1), 4),
    }


def top1_point(dets: list[dict], gts: list[np.ndarray], iou_thr: float = IOU_THR,
               size: int = 480) -> dict:
    """「每图只报分数最高的 1 个框」这个工作点。

    这份数据每图恰好 1 个框，所以这就是产线上会怎么用它：一张片子给一个结论。
    召回 = 框对且类别对的图占比；误报 = 报错的图数 / 总图数。
    """
    hit = fp = 0
    n = 0
    tallies = {"<32": [0, 0], "32-64": [0, 0], ">=64": [0, 0]}
    for d, g in zip(dets, gts):
        if len(g) == 0:
            continue
        n += 1
        sides = np.sqrt(np.clip((g[:, 3] - g[:, 1]) * (g[:, 4] - g[:, 2]), 0, None))
        for sd in sides:
            tallies[size_bucket(float(sd))][1] += 1
        if len(d["scores"]) == 0:
            fp += 1
            continue
        j = int(np.argmax(d["scores"]))
        ious = iou_matrix(d["boxes"][j:j + 1], g[:, 1:5])[0]
        same = np.where(g[:, 0].astype(int) == int(d["cls"][j]))[0]
        ok = len(same) > 0 and ious[same].max() >= iou_thr
        hit += int(ok)
        fp += int(not ok)
        if ok:
            tallies[size_bucket(float(sides[same[int(np.argmax(ious[same]))]]))][0] += 1
    return {"recall": round(hit / max(n, 1), 4), "hit": hit, "n_gt": n,
            "fppi": round(fp / max(len(gts), 1), 4),
            "by_size": {b: {"recall": round(h / t, 4) if t else None, "hit": h, "n_gt": t}
                        for b, (h, t) in tallies.items()},
            "note": "每图只输出 1 个框（与这份数据每图 1 个框的分布一致）"}


def baseline_detections(n_images: int, medians: dict, priors: dict,
                        num_classes: int = 4, size: int = 480) -> list[dict]:
    """平凡基线：每张图、每个类，都在训练集的中位位置画一个中位框，分数=类先验。

    分数在同一类内是常数，所以它的 PR 曲线只有一个台阶——这不是 bug，是基线的
    全部信息量所在：不看图、只押先验能拿到多少。
    """
    out = []
    for _ in range(n_images):
        boxes, scores, cls = [], [], []
        for c in range(num_classes):
            if c not in medians:
                continue
            cx, cy, w, h = medians[c]
            boxes.append([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])
            scores.append(priors[c])
            cls.append(c)
        b = np.array(boxes, np.float32).clip(0, size)
        out.append({"boxes": b, "scores": np.array(scores, np.float32),
                    "cls": np.array(cls, np.int64)})
    return out


# --------------------------------------------------------------------------- 框架入口
def evaluate(dets: list[dict], gts: list[np.ndarray], *, domain: str, data_sha: str,
             num_classes: int = 4, class_names: dict[int, str] | None = None,
             thr: float = IOU_THR, budget: float = 0.5, size: int = 480) -> EvalResult:
    """Run the four detection metrics and package them as one EvalResult.

    `thr` must come from a calibration step (see qif.operating), never from a
    default that happens to work on one dataset - that is exactly how the
    cross-domain experiment ended up flagging zero defects.
    """
    ap = ap_per_class(dets, gts, num_classes=num_classes)
    op = operating_point(dets, gts, thr, num_classes=num_classes)
    top1 = top1_point(dets, gts, size=size)
    sw = sweep(dets, gts, num_classes=num_classes)
    names = class_names or {c: str(c) for c in range(num_classes)}

    per_class = {}
    for c, rec in ap["per_class"].items():
        key = names[int(c)]
        per_class[key] = {
            "ap": rec.get("ap"),
            "n_gt": rec.get("n_gt"),
            "recall_at_op": op["per_class_recall"].get(str(c)) or op["per_class_recall"].get(c),
        }

    return EvalResult(
        task="detection", domain=domain, data_sha=data_sha,
        n={"images": len(gts),
           "defects": int(sum(len(g) for g in gts)),
           "negatives": int(sum(1 for g in gts if len(g) == 0))},
        metrics={"map50": ap["map"],
                 "recall@0.5fppi": op["overall_recall"],
                 "top1": top1["recall"]},
        at_operating_point={"threshold": thr, "budget_fppi": budget,
                            "fppi": op["fppi"], "recall": op["overall_recall"],
                            "top1": top1["recall"]},
        per_class=per_class,
        extras={"sweep": sw, "top1_by_size": top1["by_size"], "by_size": op["by_size"]},
    )
