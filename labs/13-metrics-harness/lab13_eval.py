#!/usr/bin/env python3
"""Lab 13：评测 harness。一个数据集目录进，一份 report.md 出。

  python3 eval.py --demo --out report.md       # 没有数据时先跑通报告形状
  python3 eval.py --data data/toy --out report.md

目录约定（--data）：manifest.csv 为 image,tire_id,spec；
labels/<stem>.txt 是 YOLO 标注 cls cx cy w h（归一化）；
preds/<stem>.txt 是 cls conf cx cy w h。
"""
import argparse
import hashlib
import random
from collections import defaultdict
from pathlib import Path

SEVERITY = {1: "severe", 2: "minor", 3: "watch"}   # 类号 → 等级，按你的检查项改
HIT = 0.40                                          # 覆盖 40% 即算命中
AREA_CAP = 3.0                                      # 框面积超过标注 3 倍就不算命中，挡大框刷分
FP_PER = 1000
LIST_CAP = 40                                       # 报告里只印前 40 条，全量写 CSV
TARGET = {"escape": 0.01, "fp": 15.0, "worst": 0.80}   # 验收线：三个数写进合同


def load_boxes(path, conf):
    """每行一个框：cls 后面 4 个数；预测多一列置信度，标注没有就补 1.0。"""
    out = []
    if not path.exists():
        return out
    for line in path.read_text().splitlines():
        f = line.split()
        if not f:
            continue
        v = [float(x) for x in f[1:]]
        if conf and len(v) == 4:            # 有的导出不带置信度：当成 1.0
            v = [1.0] + v
        if len(v) != (5 if conf else 4):
            raise SystemExit(f"{path}: 每行应有 {5 if conf else 4} 个数，读到 {len(v)}")
        out.append((int(f[0]), *(v if conf else [1.0] + v)))
    return out


def area(box):
    return box[4] * box[5]


def coverage(gt, pr):
    """标注框被检出框覆盖的面积比（IoA）。"""
    _, _, gx, gy, gw, gh = gt
    _, _, px, py, pw, ph = pr
    x1, y1 = max(gx - gw / 2, px - pw / 2), max(gy - gh / 2, py - ph / 2)
    x2, y2 = min(gx + gw / 2, px + pw / 2), min(gy + gh / 2, py + ph / 2)
    return max(0.0, x2 - x1) * max(0.0, y2 - y1) / (gw * gh + 1e-9)


def centered(gt, box):
    """框中心是否落在标注框里：挡“斜着盖一大块”的框，与面积上限是两条互相补位的规则。"""
    _, _, gx, gy, gw, gh = gt
    return abs(box[2] - gx) <= gw / 2 and abs(box[3] - gy) <= gh / 2


def best_for(gt, boxes, taken=None, same_class=True):
    """覆盖最大的那个框：默认只认同类，taken 里的框已经被别的标注吃掉了。"""
    best, best_cov = None, 0.0
    for i, box in enumerate(boxes):
        if taken and i in taken:
            continue
        if (same_class and box[0] != gt[0]) or area(box) > AREA_CAP * area(gt):
            continue
        if same_class and not centered(gt, box):
            continue
        c = coverage(gt, box)
        if c > best_cov:
            best, best_cov = i, c
    return best, best_cov


def evaluate(rows, gts, prs, thresh):
    cls_stat, lvl_stat = defaultdict(lambda: [0, 0]), defaultdict(lambda: [0, 0])
    missed, escaped, fp_tires = [], set(), set()
    for r in rows:
        stem = Path(r["image"]).stem
        p = sorted((b for b in prs.get(stem, []) if b[1] >= thresh), key=lambda b: -b[1])
        taken = set()
        for gt in gts.get(stem, []):
            lvl = SEVERITY.get(gt[0], "watch")
            cls_stat[gt[0]][1] += 1
            lvl_stat[lvl][1] += 1
            i, c = best_for(gt, p, taken)
            if i is not None and c >= HIT:
                taken.add(i)                        # 一个框只算一次命中，一个标注也只吃一个框
                cls_stat[gt[0]][0] += 1
                lvl_stat[lvl][0] += 1
            else:
                _, c_all = best_for(gt, p, same_class=False)   # 清单报最像的框（不分类），便于定位
                missed.append((r["tire_id"], stem, gt[0], round(c_all, 2)))
                if lvl == "severe":
                    escaped.add(r["tire_id"])
        if len(taken) < len(p):
            fp_tires.add(r["tire_id"])              # 误报按轮胎计：一条胎多几个框也只算一次复核
    return {"tires": len({r["tire_id"] for r in rows}), "images": len(rows),
            "cls": dict(cls_stat), "lvl": dict(lvl_stat),
            "escaped": sorted(escaped), "fp_tires": sorted(fp_tires), "missed": missed}


def pick_threshold(rows, gts, prs, budget):
    """在“每千条误报 ≤ budget”的约束下取召回最高的阈值（0.05 一格）。

    这一步只在验证集上做；测试集上只跑选好的这一个阈值（第 25 章）。
    """
    for i in range(1, 20):
        t = round(0.05 * i, 2)
        res = evaluate(rows, gts, prs, t)
        fp = len(res["fp_tires"]) * FP_PER / max(res["tires"], 1)
        if fp <= budget:
            return t, res, fp
    t = 0.95                                        # 连最高档都超预算：如实报红，不偷偷放宽
    res = evaluate(rows, gts, prs, t)
    return t, res, len(res["fp_tires"]) * FP_PER / max(res["tires"], 1)


def demo_dataset(n_tires=2000):
    """无真实数据时覆盖全流程：约 2000 条轮胎，三类植入错误各一处以上。"""
    rng, rows, gts, prs = random.Random(13), [], {}, {}
    for t in range(n_tires):
        for side in ("A", "B"):
            if rng.random() < 0.02:
                continue
            stem = f"T{t:04d}_{side}"
            rows.append({"image": stem + ".png", "tire_id": f"T{t:04d}"})
            g = [(rng.choice([1, 2, 3]), 1.0, rng.uniform(.2, .8), rng.uniform(.2, .8),
                  rng.uniform(.03, .08), rng.uniform(.03, .08)) for _ in range(rng.choice([0, 0, 1, 1, 2]))]
            conf = rng.uniform(.70, .99) if rng.random() < .96 else rng.uniform(.55, .70)
            prs[stem] = [(b[0], conf, b[2] + rng.gauss(0, b[4] * .08),
                          b[3] + rng.gauss(0, b[5] * .08), b[4], b[5]) for b in g if rng.random() < .97]
            if rng.random() < .03:          # 纹理上冒出来的低分框：拉出一条误报曲线
                prs[stem].append((rng.choice([1, 2, 3]), rng.uniform(.20, .70),
                                  rng.uniform(.1, .9), rng.uniform(.1, .9), .03, .03))
            gts[stem] = g
    for stem in [s for s in gts if any(b[0] == 1 for b in gts[s])][:2]:
        prs[stem] = [b for b in prs[stem] if b[0] != 1]           # 植入 1：严重档整框丢失
    for stem in [s for s in gts if gts[s] and gts[s][0][0] != 1][:3]:
        b = prs[stem][0]                                          # 植入 2：位置对、类号错
        prs[stem][0] = (b[0] % 3 + 1, b[1], b[2], b[3], b[4], b[5])
    for row, cls in ((rows[7], 2), (rows[130], 3)):               # 植入 3：纯假框
        prs[Path(row["image"]).stem].append((cls, .72, .5, .5, .04, .04))
    return rows, gts, prs


def load_dir(data):
    rows, gts, prs = [], {}, {}
    if not (data / "manifest.csv").exists():
        raise SystemExit(f"{data}/manifest.csv 不存在；没有数据时先用 --demo")
    for line in (data / "manifest.csv").read_text().splitlines()[1:]:
        if line.strip():
            img, tire = [x.strip() for x in line.split(",")[:2]]
            rows.append({"image": img, "tire_id": tire})
            stem = Path(img).stem
            gts[stem] = load_boxes(data / "labels" / f"{stem}.txt", False)
            prs[stem] = load_boxes(data / "preds" / f"{stem}.txt", True)
    return rows, gts, prs


def render(res, meta):
    def verdict(ok, line):
        return ("通过" if ok else "未通过") + f"（{line}）"

    n = max(res["tires"], 1)
    esc, fpk = len(res["escaped"]) / n, len(res["fp_tires"]) * FP_PER / n
    worst = min(((c, h / t) for c, (h, t) in res["cls"].items()), key=lambda x: x[1], default=(0, 1.0))
    lines = [f"# 评测报告 · {meta['run']}", "",
             f"模型 {meta['model']} · 数据 {meta['data']}@{meta['digest']} · 阈值 {meta['thresh']}",
             f"轮胎 {res['tires']} 条 / 图 {res['images']} 张 / 命中判据 覆盖 ≥{HIT} 且面积 ≤{AREA_CAP}×", "",
             "## 结论", "", "| 指标 | 值 | 判 |", "|---|---|---|",
             f"| 严重缺陷漏检（轮胎级） | {len(res['escaped'])}/{n} = {esc:.3f} | "
             f"{verdict(esc <= TARGET['escape'], '目标 ≤%.2f' % TARGET['escape'])} |",
             f"| 误报（每千条轮胎） | {fpk:.1f} | "
             f"{verdict(fpk <= TARGET['fp'], '预算 ≤%.0f' % TARGET['fp'])} |",
             f"| 最差逐类召回 | 类{worst[0]} {worst[1]:.3f} | "
             f"{verdict(worst[1] >= TARGET['worst'], '目标 ≥%.2f' % TARGET['worst'])} |"]
    for title, stat in (("逐类", res["cls"]), ("分级", res["lvl"])):
        lines += ["", f"## {title}", "", "| 键 | 召回 | 命中/总数 |", "|---|---|---|"]
        lines += [f"| {k} | {h / t:.3f} | {h}/{t} |" for k, (h, t) in sorted(stat.items())]
    lines += ["", "## 漏检清单", "", "| tire_id | image | 类 | 最大覆盖 |", "|---|---|---|---|"]
    lines += [f"| {a} | {b} | {c} | {d} |" for a, b, c, d in res["missed"][:LIST_CAP]]
    if len(res["missed"]) > LIST_CAP:
        rest = len(res["missed"]) - LIST_CAP
        lines.append(f"| … | 其余 {rest} 条见 {meta['csv']} | — | — |")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data")
    ap.add_argument("--out", default="report.md")
    ap.add_argument("--thresh", type=float, default=None)
    ap.add_argument("--fp-budget", type=float, default=TARGET["fp"])
    ap.add_argument("--demo", action="store_true")
    a = ap.parse_args()
    if not a.demo and not a.data:
        ap.error("要么 --demo，要么 --data <目录>")
    rows, gts, prs = demo_dataset() if a.demo else load_dir(Path(a.data))
    digest = hashlib.sha256("\n".join(sorted(r["image"] for r in rows)).encode()).hexdigest()[:12]
    if a.thresh is None:
        t, res, fpk = pick_threshold(rows, gts, prs, a.fp_budget)
        src = f"按预算 ≤{a.fp_budget:.0f}/千条、在 val 曲线上选"
    else:
        t, src = a.thresh, "手动指定"
        res = evaluate(rows, gts, prs, t)
        fpk = len(res["fp_tires"]) * FP_PER / max(res["tires"], 1)
    out = Path(a.out)
    csv = out.with_suffix(".missed.csv")
    csv.write_text("tire_id,image,cls,max_cov\n" +
                   "\n".join(",".join(map(str, r)) for r in res["missed"]) + "\n", encoding="utf-8")
    out.write_text(render(res, {"run": "demo" if a.demo else "local",
                                "model": "合成预测" if a.demo else a.data,
                                "data": "demo" if a.demo else a.data, "digest": digest,
                                "thresh": f"{t:.2f}（{src}）", "csv": csv.name}), encoding="utf-8")
    print(f"阈值 {t:.2f}：误报 {fpk:.1f}/千条，严重漏检 {len(res['escaped'])}/{res['tires']}")
    print(f"{out}: {res['tires']} 条轮胎, 严重漏检 {len(res['escaped'])} 条, "
          f"误报轮胎 {len(res['fp_tires'])} 条, 漏检 {len(res['missed'])} 处")


if __name__ == "__main__":
    main()
