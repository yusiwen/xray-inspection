#!/usr/bin/env python3
"""Score a trained tyre detector on a foreign domain and report what transfers.

The question this answers: train on one object (tyres), then point the same
weights at another object's radiographs. Does the "defectness" score still
separate defective from OK, or does it collapse to a coin flip?

Method: the detector's heatmap is a per-pixel defect score. Take its max over
the whole image as an image-level score, then compute AUC for "defect vs OK".
AUC is threshold-free, which matters because the tyre training set has no OK
images at all - there is no honest way to calibrate a threshold on tyre data.

Also reported, because a book reader will ask:
- the fraction of OK images flagged at the tyre-calibrated threshold
- per-class mean scores, which show whether the model ranks the foreign defect
  types the way a human would

Usage:
  python3 score_cross.py --ckpt artifacts/best.pt --dir <RIAWELC root> \
      --out report/cross_domain.json
  python3 score_cross.py --ckpt artifacts/best.pt --ksdd2 ../../data/interim/ksdd2

Labels are read from directory names: a path containing ND/LP/PO/CR (RIAWELC)
or defect/normal (KSDD2). Anything else is skipped, and the skip count is
printed - a scorer that silently drops half the data is worse than no scorer.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from model import CenterNetLite  # noqa: E402

SIZE = 480
MEAN, STD = 0.5, 0.25   # 与 labs/10 dataset.py 的训练预处理一致
TYRE_THR = 0.50805  # the operating point chosen on tyre valid, see report/report.md
# RIAWELC ships Italian folder names: NoDifetto / Difetto1 / Difetto2 / Difetto4.
# Order matters: nodifetto must be tested before difetto, and the regex below
# anchors on non-letters so "nodifetto" does not also match "difetto".
TOKENS = {"nodifetto": "ND", "difetto": "DEFECT",
          "normal": "ND", "defect": "DEFECT", "ok": "ND",
          "nd": "ND", "lp": "LP", "po": "PO", "cr": "CR"}


def label_of(path: Path, root: Path) -> str | None:
    parts = [p.lower() for p in path.relative_to(root).parts[:-1]]
    for p in parts:
        for tok, lab in TOKENS.items():
            if re.search(rf"(^|[^a-z]){tok}([^a-z]|$)", p):
                return lab
    return None


def gather_ksdd2(root: Path) -> tuple[list[tuple[Path, str]], int]:
    """KSDD2 names its masks `<id>_GT.png`; a label comes from the mask content.

    Paths carry no class word, so inferring from directory names (the RIAWELC
    convention) would silently skip the whole set and report nothing.
    """
    items, skipped = [], 0
    for p in sorted(root.rglob("*.png")):
        if p.name.endswith("_GT.png"):
            continue
        gt = p.with_name(p.stem + "_GT.png")
        if not gt.exists():
            skipped += 1
            continue
        m = np.asarray(Image.open(gt).convert("L"))
        items.append((p, "DEFECT" if (m > 0).any() else "ND"))
    return items, skipped


def gather(root: Path) -> tuple[list[tuple[Path, str]], int]:
    items, skipped = [], 0
    for p in sorted(root.rglob("*")):
        if p.suffix.lower() not in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}:
            continue
        lab = label_of(p, root)
        if lab is None:
            skipped += 1
            continue
        items.append((p, lab))
    return items, skipped


def load_model(ckpt: Path, device: str):
    """The trainer saves a dict with its own hyperparameters next to the weights.

    Read them instead of inferring: guessing width from a conv shape and getting
    it wrong produces a KeyError three frames later that looks like a corrupt
    checkpoint rather than a wrong guess.
    """
    blob = torch.load(ckpt, map_location=device)
    if isinstance(blob, dict) and "model" in blob:
        state = blob["model"]
        w, n_cls, size = blob["width"], blob["num_classes"], blob.get("size", SIZE)
        blocks = blob.get("blocks", 3)
    else:  # bare state_dict from an older run
        state, w, n_cls, size = blob, 64, blob["hm_head.2.bias"].shape[0], SIZE
        blocks = sum(1 for k in state if re.fullmatch(r"body\.\d+\.conv1\.weight", k)) // 2 or 3
    model = CenterNetLite(num_classes=n_cls, width=w, blocks=blocks).to(device).eval()
    model.load_state_dict(state)
    return model, n_cls, int(size)


@torch.no_grad()
def scores(model, paths: list[Path], device: str, batch: int = 16) -> np.ndarray:
    out = []
    for i in range(0, len(paths), batch):
        chunk = paths[i:i + batch]
        # 训练用的是 (x - 0.5) / 0.25，这里必须一致。第一版漏了这一步，
        # 于是「跨域」同时包含了两次改动（换工件 + 换预处理），AUC 被抬到 0.870，
        # 而正确值是 0.849。同一权重同一批图，只差这一行归一化。
        arr = np.stack([
            (np.asarray(Image.open(p).convert("RGB").resize((SIZE, SIZE), Image.Resampling.BILINEAR),
                        dtype=np.float32) / 255.0 - 0.5) / 0.25
            for p in chunk
        ])
        x = torch.from_numpy(arr).permute(0, 3, 1, 2).to(device)
        hm = torch.sigmoid(model(x)["hm"])
        out.append(hm.amax(dim=(2, 3)).max(dim=1).values.cpu().numpy())
        if (i // batch) % 20 == 0:
            print(f"    scored {i + len(chunk)}/{len(paths)}", flush=True)
    return np.concatenate(out) if out else np.zeros(0)


def auc(neg: np.ndarray, pos: np.ndarray) -> float:
    if len(neg) == 0 or len(pos) == 0:
        return float("nan")
    allv = np.concatenate([neg, pos])
    order = allv.argsort()
    ranks = np.empty(len(allv), float)
    ranks[order] = np.arange(1, len(allv) + 1)
    # average ranks for ties, otherwise a constant output scores above 0.5
    _, inv, counts = np.unique(allv, return_inverse=True, return_counts=True)
    sums = np.zeros(len(counts)); np.add.at(sums, inv, ranks)
    ranks = (sums / counts)[inv]
    r_pos = ranks[len(neg):].sum()
    return float((r_pos - len(pos) * (len(pos) + 1) / 2) / (len(neg) * len(pos)))


def report(items: list[tuple[Path, str]], sc: np.ndarray) -> dict:
    by = {}
    for (_, lab), s in zip(items, sc):
        by.setdefault(lab, []).append(float(s))
    neg = np.array(by.get("ND", []))
    pos = np.array([v for k, vs in by.items() if k != "ND" for v in vs])
    thr_tab = {}
    for t in (0.3, 0.5, TYRE_THR, 0.7):
        thr_tab[f"{t:.3f}"] = {
            "nd_flagged": float((neg > t).mean()) if len(neg) else None,
            "defect_flagged": float((pos > t).mean()) if len(pos) else None,
        }
    # Re-calibrating on the new domain is what a team would actually do after
    # transferring a model: the tyre threshold is meaningless here (scores drop
    # 30x), but the ranking may still be usable. Report what recall you get at
    # fixed false-alarm budgets set on the foreign domain's own OK images.
    recal = {}
    if len(neg) and len(pos):
        for budget in (0.01, 0.05, 0.10):
            t = float(np.percentile(neg, 100 * (1 - budget)))
            recal[f"fp<={budget:.0%}"] = {
                "threshold": round(t, 5),
                "recall": float((pos > t).mean()),
                "overkill_actual": float((neg > t).mean()),
            }
    return {
        "domain_calibrated": recal,
        "n": {k: len(v) for k, v in sorted(by.items())},
        "score_by_label": {k: {"mean": float(np.mean(v)), "p50": float(np.median(v)),
                               "p95": float(np.percentile(v, 95))} for k, v in sorted(by.items())},
        "auc_nd_vs_defect": auc(neg, pos),
        "auc_vs_each": {k: auc(neg, np.array(v)) for k, v in sorted(by.items()) if k != "ND"},
        "thresholds": thr_tab,
    }


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--dir", help="数据根目录；标签从上层目录名推断")
    ap.add_argument("--ksdd2", help="可选：KSDD2 根目录（二次对照，色图→X 光的更远域）")
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args(argv)

    model, n_cls, size = load_model(Path(a.ckpt), a.device)
    global SIZE
    SIZE = size
    print(f"model: classes={n_cls} width={model.width if hasattr(model, 'width') else '?'} "
          f"input={SIZE} device={a.device} thr_tyre={TYRE_THR:.3f}", flush=True)

    result = {"ckpt": str(a.ckpt), "device": a.device, "tyre_threshold": TYRE_THR, "domains": {}}

    targets = []
    if a.dir:
        targets.append(("foreign", Path(a.dir)))
    if a.ksdd2:
        targets.append(("ksdd2", Path(a.ksdd2)))
    if not targets:
        print("给 --dir 或 --ksdd2", file=sys.stderr)
        return 2

    for name, root in targets:
        items, skipped = (gather_ksdd2(root) if name == "ksdd2" else gather(root))
        print(f"[{name}] {len(items)} 张有标签，跳过 {skipped} 张（路径里没有类别词）", flush=True)
        if not items:
            print(f"[{name}] 没有可用样本，跳过", file=sys.stderr)
            continue
        sc = scores(model, [p for p, _ in items], a.device)
        r = report(items, sc)
        r["skipped"] = skipped
        r["root"] = str(root)
        result["domains"][name] = r
        print(f"[{name}] AUC(ND vs 缺陷) = {r['auc_nd_vs_defect']:.3f}", flush=True)
        for k, v in r.get("domain_calibrated", {}).items():
            print(f"     重标定 {k}: thr={v['threshold']:.4f} 召回={v['recall']:.3f} 实际过杀={v['overkill_actual']:.3f}", flush=True)
        for k, v in r["score_by_label"].items():
            print(f"     {k:7} n={r['n'][k]:6} mean={v['mean']:.4f} p50={v['p50']:.4f} p95={v['p95']:.4f}", flush=True)

    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(result, ensure_ascii=False, indent=1))
        print(f"写出 {a.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
