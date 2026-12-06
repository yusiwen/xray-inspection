#!/usr/bin/env python3
"""Aggregate the multi-seed Lab 10 runs into a mean / sd table.

Why this exists: a single-seed number cannot tell you whether a 0.01 difference
between two configurations is a real effect or noise. With three seeds you still
cannot resolve small effects, but you can at least see the spread, and that is
what makes the honest claim "this difference is inside the noise" possible.

Reads report/seed{0,1,2}.json (written by scripts/multiseed.sh), writes
report/multiseed.md and report/multiseed.json, and prints the table.

Usage:  python3 scripts/multiseed_summary.py [--seeds 0 1 2]
"""

from __future__ import annotations

import argparse
import json
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPORT = ROOT / "labs" / "10-detection-train" / "report"

METRICS = [
    ("test mAP@0.5", lambda m: m["eval"]["test"]["ap"]["map"], 4),
    ("test 召回 @0.5 假框/图", lambda m: m["eval"]["test"]["op"]["overall_recall"], 4),
    ("test 每图1框命中", lambda m: m["eval"]["test"]["top1"]["recall"], 4),
    ("valid mAP@0.5", lambda m: m["eval"]["valid"]["ap"]["map"], 4),
    ("best epoch", lambda m: m["train"]["best_epoch"], 0),
    ("训练秒数", lambda m: m["train"]["train_seconds"], 0),
]


def load(seeds: list[int]) -> dict[int, dict]:
    out = {}
    for s in seeds:
        p = REPORT / f"seed{s}.json"
        if not p.exists():
            print(f"缺 seed{s}.json，跳过（先跑 scripts/multiseed.sh）")
            continue
        out[s] = json.loads(p.read_text())
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    a = ap.parse_args()
    runs = load(a.seeds)
    if not runs:
        return 1

    rows, data = [], {}
    for name, fn, nd in METRICS:
        vals = []
        for m in runs.values():
            try:
                vals.append(float(fn(m)))
            except (KeyError, TypeError):
                pass
        if not vals:
            continue
        mean = st.fmean(vals)
        sd = st.stdev(vals) if len(vals) > 1 else 0.0
        data[name] = {"values": vals, "mean": mean, "sd": sd,
                      "min": min(vals), "max": max(vals), "n": len(vals)}
        if nd:
            rows.append(f"| {name} | {mean:.{nd}f} | {sd:.{nd}f} | "
                        f"{min(vals):.{nd}f} – {max(vals):.{nd}f} | "
                        f"{' / '.join(f'{v:.{nd}f}' for v in vals)} |")
        else:
            rows.append(f"| {name} | {mean:.0f} | {sd:.0f} | "
                        f"{min(vals):.0f} – {max(vals):.0f} | "
                        f"{' / '.join(f'{v:.0f}' for v in vals)} |")

    # 验收项在三个种子上是否稳定过线，比单次判定更有意义
    acc = []
    for s, m in sorted(runs.items()):
        a_ = m.get("acceptance", {})
        acc.append(f"| seed {s} | {a_.get('measured', {}).get('one_box_per_image_recall', float('nan')):.4f} "
                   f"| {a_.get('verdict', '?')} |")
    verdicts = {m.get("acceptance", {}).get("verdict") for m in runs.values()}
    verdict = "全部 PASS" if verdicts == {"pass"} else ("全部 FAIL" if verdicts == {"fail"} else "不一致")

    md = [
        "# Lab 10 · 多 seed 汇总",
        "",
        f"seeds: {', '.join(str(s) for s in sorted(runs))}；同一个训练脚本，只改 `--seed`。",
        "",
        "| 指标 | 均值 | 标准差 | 范围 | 各 seed |",
        "|---|---|---|---|---|",
        *rows,
        "",
        "## 验收项在种子间的稳定性",
        "",
        "| seed | 每图1框命中 | 判定 |",
        "|---|---|---|",
        *acc,
        "",
        f"结论：{verdict}。",
        "",
        "读法提醒：三个种子只能看量级，不能做显著性判断。均值差小于标准差时，",
        "任何「A 配置比 B 配置好」的说法都不成立——写进书里的数字要么带 sd，要么只报量级。",
    ]
    (REPORT / "multiseed.md").write_text("\n".join(md) + "\n")
    (REPORT / "multiseed.json").write_text(json.dumps(data, ensure_ascii=False, indent=1))
    print("\n".join(md[3:]))
    print(f"\n写出 {REPORT / 'multiseed.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
