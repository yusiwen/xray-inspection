#!/usr/bin/env python3
"""Aggregate the multi-seed Lab 11 (segmentation) runs into mean / sd.

Reads labs/11-segmentation-train/report/seed{0,1,2}/metrics.json (seed 0 is the
archived original run), writes seg-multiseed.md / .json next to them.

The point is the same as in Lab 10: a segmentation Dice of 0.650 from one run
parts the seed noise poorly. Also reported is the overkill rate, because a Dice
that moves 0.01 is worth nothing if the false-alarm rate moves more than that.

Usage: python3 scripts/multiseed_summary_lab11.py [--seeds 0 1 2]
"""

from __future__ import annotations

import argparse
import json
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPORT = ROOT / "labs" / "11-segmentation-train" / "report"

ROWS = [
    ("test Dice（逐图均值）", lambda m: m["test_at_val_thr"]["dice"], 4),
    ("test Dice（像素池化）", lambda m: m["test_at_val_thr"]["dice_pooled"], 4),
    ("test IoU（逐图均值）", lambda m: m["test_at_val_thr"]["iou"], 4),
    ("像素召回", lambda m: m["test_at_val_thr"]["pix_recall"], 4),
    ("图像召回（缺陷图被报出）", lambda m: m["test_at_val_thr"]["img_recall"], 4),
    ("过杀率（正常图被报）", lambda m: m["test_at_val_thr"]["overkill"], 4),
    ("宽度误差 中位（px）", lambda m: m["width"]["abs_median_px"], 1),
    ("宽度误差 P95（px）", lambda m: m["width"]["abs_p95_px"], 1),
    ("best epoch", lambda m: m["best_epoch"], 0),
    ("best valid Dice", lambda m: m["best_val_dice"], 4),
    ("选定阈值", lambda m: m["test_at_val_thr"]["thr"], 2),
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    a = ap.parse_args()

    runs = {}
    for s in a.seeds:
        p = REPORT / f"seed{s}" / "metrics.json"
        if p.exists():
            runs[s] = json.loads(p.read_text())
        else:
            print(f"缺 seed{s}/metrics.json，跳过")
    if not runs:
        return 1

    body, agg = [], {}
    for name, fn, nd in ROWS:
        vals = []
        for m in runs.values():
            try:
                vals.append(float(fn(m)))
            except (KeyError, TypeError, ValueError):
                pass
        if not vals:
            continue
        mean = st.fmean(vals)
        sd = st.stdev(vals) if len(vals) > 1 else 0.0
        agg[name] = {"values": vals, "mean": mean, "sd": sd, "n": len(vals),
                     "min": min(vals), "max": max(vals)}
        body.append(f"| {name} | {mean:.{nd}f} | {sd:.{nd}f} | "
                    f"{min(vals):.{nd}f} – {max(vals):.{nd}f} | "
                    f"{' / '.join(f'{v:.{nd}f}' for v in vals)} |")

    md = [
        "# Lab 11 · 多 seed 汇总（分割）",
        "",
        f"seeds: {', '.join(str(s) for s in sorted(runs))}；同脚本、同数据、只改 `--seed`。",
        "",
        "| 指标 | 均值 | 标准差 | 范围 | 各 seed |",
        "|---|---|---|---|---|",
        *body,
        "",
        "读法：过杀率与宽度 P95 的标准差比 Dice 大得多，所以「Dice 涨了 0.01」在这套",
        "设置里说明不了任何事；要判断改动好坏，得同时看这三行的区间有没有分开。",
    ]
    (REPORT / "seg-multiseed.md").write_text("\n".join(md) + "\n")
    (REPORT / "seg-multiseed.json").write_text(json.dumps(agg, ensure_ascii=False, indent=1))
    print("\n".join(md[3:]))
    print(f"\n写出 {REPORT / 'seg-multiseed.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
