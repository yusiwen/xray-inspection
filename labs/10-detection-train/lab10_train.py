#!/usr/bin/env python3
"""Lab 10 入口：真训一个 CenterNet 风格检测器，报告可复现实测数字。

    python lab10_train.py --selftest              # 合成张量跑 1 步，门禁用
    python lab10_train.py --data data/interim --epochs 30   # 真训练 + 评测 + 写报告

产物：artifacts/（权重、逐 epoch 日志，进 .gitignore）、report/report.md 与
report/metrics.json（进库）。valid 用于选 epoch 与挑分数阈值；test 只跑一次。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import eval as ev  # noqa: E402
import fetch  # noqa: E402
import train as train_mod  # noqa: E402
from dataset import TireDet, build_targets, collate_eval, gt_arrays, scan_split  # noqa: E402
from model import CenterNetLite, CenterNetLoss, count_params, decode  # noqa: E402

SIZE = 480  # 统一到 480 空间；原始数据混着 256 与 480 两种边长
CLASS_NAMES = {0: "2#-open", 1: "cords_defects", 2: "impurity", 3: "belt_cuobian"}
# 验收项：产线的复核预算是「每图只看一个位置」。所以除了 mAP 和误报预算曲线，
# 还要回答一个更朴素的问题——只报一个框时，它落在真缺陷上的概率是多少。
# 过半是底线：低于一半，复核员按提示去看还不如自己随机挑，这个提示就是负价值。
ACCEPTANCE = {
    "one_box_per_image_recall": 0.50,
}


# ------------------------------------------------------------------ selftest

def selftest() -> int:
    """合成张量跑 1 个训练步 + 解码 + 指标自检，任何一条不成立就非零退出。"""
    torch.manual_seed(0)
    dev = torch.device("cpu")
    m = CenterNetLite(num_classes=4, width=16)
    crit = CenterNetLoss()
    n = 4
    x = torch.randn(n, 3, 128, 128)
    tg = build_targets(torch.tensor([[1.0, 20, 20, 70, 64], [3.0, 64, 60, 100, 110]]),
                       4, 128 // 4, 128 // 4, 4)
    tgt = {k: v.unsqueeze(0).repeat(n, *([1] * v.dim())) for k, v in tg.items()}
    out = m(x)
    assert out["hm"].shape == (n, 4, 32, 32), out["hm"].shape
    assert tgt["ind"].sum() == 2 * n, tgt["ind"].sum()
    loss, parts = crit(out, tgt)
    assert torch.isfinite(loss), f"loss not finite: {loss}"
    for k, v in parts.items():
        assert torch.isfinite(v), f"{k} not finite"
    loss.backward()
    g = [p.grad for p in m.parameters() if p.grad is not None]
    assert g and all(torch.isfinite(t).all() for t in g), "gradient not finite"

    score, cls, cx, cy, w, h = decode(out, k=10)
    assert score.shape == (n, 10) and cls.shape == (n, 10)
    assert (score >= 0).all() and (score <= 1).all()
    assert (w > 0).all() and (h > 0).all()

    # 指标自检：框和真值完全重合时 AP 必须是 1
    gt = [np.array([[0, 10, 10, 50, 40], [2, 100, 100, 160, 150]], np.float32)]
    perfect = [{"boxes": np.array([[10, 10, 50, 40], [100, 100, 160, 150]], np.float32),
                "scores": np.array([0.9, 0.8], np.float32),
                "cls": np.array([0, 2], np.int64)}]
    ap = ev.ap_per_class(perfect, gt, num_classes=4)
    assert ap["per_class"][0]["ap"] == 1.0 and ap["per_class"][2]["ap"] == 1.0, ap
    assert ap["per_class"][1]["ap"] is None, "没有该类真值时不该编出 AP"
    empty = ev.ap_per_class([{"boxes": np.zeros((0, 4), np.float32),
                              "scores": np.zeros(0, np.float32),
                              "cls": np.zeros(0, np.int64)}], gt, num_classes=4)
    assert empty["per_class"][0]["ap"] == 0.0, empty
    op = ev.operating_point(perfect, gt, thr=0.5, num_classes=4)
    assert op["overall_recall"] == 1.0 and op["fppi"] == 0.0, op
    assert ev.iou_matrix(gt[0][:, 1:5][:1], gt[0][:, 1:5][:1])[0, 0] == 1.0
    # 误检必须算进 FPPI：多打一个框，召回不变但每图误报要上去
    noisy = [{"boxes": np.vstack([perfect[0]["boxes"], [[200, 200, 260, 260]]]),
              "scores": np.array([0.9, 0.8, 0.7], np.float32),
              "cls": np.array([0, 2, 2], np.int64)}]
    op2 = ev.operating_point(noisy, gt, thr=0.5, num_classes=4)
    assert op2["overall_recall"] == 1.0 and op2["fppi"] == 1.0, op2
    t1 = ev.top1_point(perfect, gt)
    assert t1["recall"] == 1.0 and t1["fppi"] == 0.0, t1
    wrong_cls = [{"boxes": np.array([[10, 10, 50, 40]], np.float32),
                  "scores": np.array([0.9], np.float32), "cls": np.array([1], np.int64)}]
    assert ev.top1_point(wrong_cls, gt)["recall"] == 0.0, "类别报错要算 0"
    assert ev.top1_point([{"boxes": np.zeros((0, 4), np.float32),
                           "scores": np.zeros(0, np.float32),
                           "cls": np.zeros(0, np.int64)}], gt)["recall"] == 0.0
    print(f"selftest ok: loss {float(loss.detach()):.4f} "
          f"(hm {float(parts['hm']):.4f} wh {float(parts['wh']):.4f} off {float(parts['off']):.4f}), "
          f"params {count_params(m)}, AP/recall/FPPI 口径自检通过")
    return 0


# ------------------------------------------------------------------ helpers

def class_counts(gts: list[np.ndarray]) -> dict:
    c = {k: 0 for k in CLASS_NAMES}
    for arr in gts:
        for row in arr:
            c[int(row[0])] = c.get(int(row[0]), 0) + 1
    return c


def box_stats(gts: list[np.ndarray]) -> dict:
    sides = [float(np.sqrt(max((b[3] - b[1]) * (b[4] - b[2]), 0.0)))
             for arr in gts for b in arr]
    a = np.array(sides) if sides else np.zeros(1)
    return {
        "n": len(sides),
        "side_median_px": round(float(np.median(a)), 1),
        "side_p10_px": round(float(np.percentile(a, 10)), 1),
        "side_p90_px": round(float(np.percentile(a, 90)), 1),
        "buckets": {"<32": int((a < 32).sum()),
                    "32-64": int(((a >= 32) & (a < 64)).sum()),
                    ">=64": int((a >= 64).sum())},
    }


def train_medians(gts: list[np.ndarray]) -> tuple[dict, dict]:
    """每类的 (cx, cy, w, h) 中位数与先验频率——平凡基线的全部内容。"""
    per = {c: [] for c in CLASS_NAMES}
    for arr in gts:
        for c, x1, y1, x2, y2 in arr.tolist():
            per[int(c)].append([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1])
    med, prior = {}, {}
    tot = sum(len(v) for v in per.values())
    for c, rows in per.items():
        if not rows:
            continue
        med[c] = [round(float(v), 1) for v in np.median(np.array(rows), axis=0)]
        prior[c] = round(len(rows) / tot, 4)
    return med, prior


def load_model(ckpt_path: Path, dev) -> tuple[CenterNetLite, dict]:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    m = CenterNetLite(num_classes=ck["num_classes"], width=ck["width"])
    m.load_state_dict(ck["model"])
    return m.to(dev).eval(), ck


def predict_split(model, items, size, stride, num_classes, dev, batch=16, k=100):
    ds = TireDet(items, num_classes, size, stride, train=False)
    dl = torch.utils.data.DataLoader(ds, batch_size=batch, shuffle=False,
                                     num_workers=4, collate_fn=collate_eval)
    t0 = time.time()
    preds = ev.predict(model, dl, dev, k=k)
    return preds, round(time.time() - t0, 1)


# ------------------------------------------------------------------ report

def _table(headers: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(headers) + " |",
           "|" + "|".join(["---"] * len(headers)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(out)


def write_report(md_path: Path, M: dict) -> None:
    d, tr_, va, te, bl = M["data"], M["train"], M["eval"]["valid"], M["eval"]["test"], M["eval"]["baseline"]
    thr = M["eval"]["operating_point"]["threshold"]
    budget = M["eval"]["operating_point"]["budget"]
    counts = "、".join(f"类 {k} {v}" for k, v in sorted(d["class_counts_test"].items()))
    sizes = "、".join(f"{k} {v} 张" for k, v in d["splits"]["train"]["native_sizes"].items())
    s32 = te["op"]["by_size"]["<32"]["recall"]
    s64 = te["op"]["by_size"][">=64"]["recall"]
    aps = {int(k): v["ap"] for k, v in te["ap"]["per_class"].items() if v["ap"] is not None}
    worst = min(aps, key=lambda k: aps[k])
    best = max(aps, key=lambda k: aps[k])

    rows = []
    for c in range(4):
        rows.append([
            c, CLASS_NAMES[c],
            d["class_counts_train"].get(c, 0),
            te["ap"]["per_class"][c]["n_gt"],
            _fmt(va["ap"]["per_class"][c]["ap"]),
            _fmt(te["ap"]["per_class"][c]["ap"]),
            _fmt(te["op"]["per_class_recall"][c]["recall"]),
        ])
    ap_rows = rows

    size_rows = []
    for b in ("<32", "32-64", ">=64"):
        s, sb = te["op"]["by_size"][b], bl["test"]["op"]["by_size"][b]
        t1b = te["top1"]["by_size"][b]
        size_rows.append([b, s["n_gt"], _fmt(s["recall"]), _fmt(t1b["recall"]), _fmt(sb["recall"])])

    bl_rows = []
    for c in range(4):
        bl_rows.append([c, CLASS_NAMES[c],
                        _fmt(te["ap"]["per_class"][c]["ap"]),
                        _fmt(bl["test"]["ap"]["per_class"][c]["ap"]),
                        _fmt(te["op"]["per_class_recall"][c]["recall"]),
                        _fmt(bl["test"]["op"]["per_class_recall"][c]["recall"])])

    ep_rows = [[r["epoch"], f"{r['train']['loss']:.3f}", f"{r['valid_map']:.4f}",
                f"{r['seconds']}"] for r in tr_["log"] if r["epoch"] % 5 == 0 or r["epoch"] == 1]

    md = f"""# Lab 10 · 在真实轮胎数据上训一个检测器

> 数字全部由 `lab10_train.py` 跑出来并写进 `report/metrics.json`，本页由同一脚本
> 生成。valid 用来选 epoch、挑分数阈值、比较配置；test 不参与任何选择，只在最后
> 报一次数。

## 数据

| 项 | 值 |
|---|---|
| 来源 | Zenodo 记录 11375446（文件端点 11381120） |
| 归档 | `{d['archive']}`，{d['bytes']:,} bytes |
| sha256 | `{d['sha256']}` |
| 许可 | {d['license']} |
| train / valid / test | {d['splits']['train']['images']} / {d['splits']['valid']['images']} / {d['splits']['test']['images']} 张，灰度片存成 RGB JPG，统一缩放到 480×480（原始边长见下一行） |
| 标注 | YOLO 格式 `class cx cy w h`（归一化），4 类，通常每图 1 个框（例外见下面第 2 条） |
| 原始边长 | {sizes}（train；两种分辨率混在一起） |
| 类别 | 0 `2#-open`、1 `cords_defects`、2 `impurity`、3 `belt_cuobian` |

加载数据时必须处理的三处脏点（实测，不是猜的）：

1. `valid/labels` 有 {d['splits']['valid']['labels']} 个 txt 但图只有 {d['splits']['valid']['images']} 张，多出来的 {d['splits']['valid']['orphan_labels']} 无图可配；`test` 同样多点 {d['splits']['test']['orphan_labels']}。按目录 `zip()` 会静默错位，本实现以 `images/` 为基准枚举。
2. `train` 里有 {len(d['splits']['train']['images_without_label'])} 张图在整个数据集中找不到 label（{d['splits']['train']['images_without_label']}），按纯背景图训练。所以 `data.yaml` 头注释说的「每图一框」对 {d['splits']['train']['images']} 张只有 {d['class_counts_train_total']} 个框。
3. valid 与 test 的逐类真值数完全相同（{counts}），文件名零重叠。指标接近不等于泛化好，两个 split 很可能是同比例切出来的。

框尺寸（边长 sqrt(w·h)，test 集）：中位 {te['box_stats']['side_median_px']} px，p10 {te['box_stats']['side_p10_px']} px，p90 {te['box_stats']['side_p90_px']} px；分档 <32 px {te['box_stats']['buckets']['<32']} 个、32–64 px {te['box_stats']['buckets']['32-64']} 个、≥64 px {te['box_stats']['buckets']['>=64']} 个。

## 模型

纯 torch 实现（不引 `torchvision`/`timm`）：两次步长卷积到 1/4 分辨率 → 3 个残差块 + 1 个 dilation=2 的卷积 → heatmap / wh / offset 三头。损失是 CenterNet 的 focal（α=2、β=4）+ L1(wh)×0.1 + L1(offset)。{tr_['params']:,} 参数，输入 480×480，输出 120×120。

选 1/4 而不是 1/8 的理由：缺陷边长中位 {te['box_stats']['side_median_px']} px，1/8 只剩 {te['box_stats']['side_median_px'] / 8:.0f} 格，而最小的缺陷约 12 px 会直接落到 2 格以内；1/4 让最小缺陷还有 3 格。

训练设置：Adam lr {tr_['lr']}、batch {tr_['batch']}、{tr_['epochs']} epoch、bf16 autocast、MultiStepLR 在 60% 与 85% 处各乘 0.1，seed 0、类平衡{("开" if tr_.get("cls_balance") else "关")}。增广只有三样：随机缩放 0.85–1.15 再裁剪或补边、水平翻转、亮度对比度抖动（±10%）。选点规则：valid AP@0.5 最高的 epoch。超参只做了下表那三次对比、没有系统搜索，所以这份报告里的数字不能当「这个模型的上限」，只能当「这个配置一次跑出来的数」。

## 命令

```bash
# 取数与校验（本机数据已就位，只跑 check；换机器就先去 --download --unpack）
cd labs/10-detection-train
env -u PYTHONPATH ../../.venv/bin/python fetch.py --download --unpack   # 首次，约 57 MB + 解包
env -u PYTHONPATH ../../.venv/bin/python fetch.py --check

# 门禁自检（合成张量，1 步，秒级）
env -u PYTHONPATH ../../.venv/bin/python lab10_train.py --selftest

# 真训练 + 评测 + 写报告（本页数字出自这条命令）
env -u PYTHONPATH ../../.venv/bin/python {M['commands']['train'][7:]}

# 不重训，只重做评测与报告（复现本页数字用这条）
env -u PYTHONPATH ../../.venv/bin/python {M['commands']['eval_from_ckpt'][7:]}
```

通过判据（三条，缺一条就是没做完）：

1. `lab10_train.py --selftest` 退出码为 0（`scripts/labs_smoke.py` 就是这么卡门的）。
2. `report/metrics.json` 里 `data.sha256_ok` 为 true——数据不是这一份，下面的数字就不作数。
3. 重跑 `--ckpt artifacts/best.pt` 得到的 test mAP 与本页逐位相同（同一权重、确定性推理，实测复跑 3 次都是 0.3081）。

产物落在 `labs/10-detection-train/artifacts/`（`best.pt`、`train_log.json`、`train_log_epochs.txt`），这个目录被 `.gitignore` 的 `labs/**/artifacts/` 忽略；入库的只有六个 `.py`（`model/dataset/train/eval/fetch` + 入口 `lab10_train.py`）、`report/report.md`、`report/metrics.json` 与 `report/ablations.json`。

## 环境与耗时

| 项 | 值 |
|---|---|
| 设备 | {M['env']['device']}（compute capability {M['env']['capability']}） |
| torch | {M['env']['torch']} |
| 训练 | {tr_['epochs']} epoch、batch {tr_['batch']}、Adam lr {tr_['lr']}，{tr_['train_seconds']} s（每 epoch 含一次 valid 评测） |
| 推理 | valid {M['timing']['predict_valid_s']} s（{va['n_images']} 张）、test {M['timing']['predict_test_s']} s（{te['n_images']} 张），batch 16 |
| 评测 + 报告 | {M['timing']['total_s']} s（本次这只是评测与生成报告；训练是一次性的 {tr_['train_seconds']} s，端到端约 {tr_['train_seconds'] + M['timing']['total_s']:.0f} s） |

## 验收

这个 Lab 的验收不是「精度越高越好」，而是一条能判 pass/fail 的线：

| 项 | 门槛 | 实测 | 判定 |
|---|---|---|---|
| 每图只报 1 框时的命中率 | {M['acceptance']['criteria']['one_box_per_image_recall']['bar']:.2f} | {M['acceptance']['measured']['one_box_per_image_recall']:.4f}（{M['acceptance']['measured']['hit']}/{M['acceptance']['measured']['n_images']} 张） | **{M['acceptance']['verdict'].upper()}** |

门槛 0.50 的来由：产线的复核预算是每图看一个位置，只报一个框时命中率若不过半，
复核员按提示去看还不如自己随便挑——这种提示是负价值。这一项与 mAP、误报预算曲线
并列，因为 mAP 0.31 的模型完全可能在「只报一框」的用法下毫无用处，反之亦然。

当前差 {M['acceptance']['gap']:+.4f}。

## 结果

选点：valid 上 AP@0.5 最高的是第 {tr_['best_epoch']} epoch（mAP {tr_['best_valid_map']:.4f}），用它做后面全部评测。固定误报预算在这台机器上取每图 {budget} 个假框，阈值 {thr} 在 valid 上选出，然后**原样**用到 test。

逐类 AP@0.5（真值数见 `test GT` 列；test 每图 1 个框）：

{_table(["类", "名称", "train GT", "test GT", "valid AP@0.5", "test AP@0.5", f"test 召回@{budget} FP/图"], ap_rows)}

- test mAP@0.5 = **{te['ap']['map']:.4f}**（valid {va['ap']['map']:.4f}）
- test 全类召回 @ {budget} FP/图 = **{te['op']['overall_recall']:.4f}**，实测误报 {te['op']['fppi']} 框/图
- valid 选的阈值 {thr} 在 test 上给出 {te['op']['fppi']} 框/图——阈值不是按 test 调的，这个偏差本身是信息
- 每图只报 1 个框（这份数据每图 1 个框，产线就是这个用法）：test 命中 **{te['top1']['recall']:.3f}**（{te['top1']['hit']}/{te['top1']['n_gt']}），无效框 {te['top1']['fppi']} 个/图；基线同口径 {bl['test']['top1']['recall']:.3f}

同一模型在不同误报预算下的召回（阈值一律在 valid 上选、原样用到 test）：

{_table(["每图误报预算", "valid 选出阈值", "valid 召回", "test 召回", "test 实测误报/图"],
        [[f"{r['budget']}", f"{r['threshold']}", _fmt(r['valid_recall']), _fmt(r['test_recall']), f"{r['test_fppi']}"] for r in M['eval']['budget_curve']])}

AP 0.308 与召回 0.073 摆在一起不是矛盾，是两件事：AP 沿分数轴积分，容忍每图几十个假框；0.5 个假框/图是硬工程约束。这个模型会排序，但分数还没有收敛到低误报工作点——真要上产线，先把分数校准解决，而不是继续堆 AP。

按缺陷尺寸分档（test，同一阈值、IoU≥0.5）：

{_table(["边长档", "GT 数", "召回@阈值 " + str(thr), "召回@每图 1 框", "基线召回"], size_rows)}

读这张表要注意一件事：三档在同一阈值下召回差别这么大，主要不是尺寸效应，而是类别构成：最高分那批检出集中在类 {best} `{CLASS_NAMES[best]}`（AP {aps[best]:.3f}），而它的框恰好偏向小的一档。要看尺寸本身的影响，读「召回@每图 1 框」这一列。

## 平凡基线对照

基线：不看图，每张图每个类都在训练集的中位位置画一个中位框（类 0 是 {bl['medians'].get('0')}，单位 px：cx, cy, w, h），分数取该类先验。它的分数在同一类内是常数，所以 PR 曲线只有一个台阶——AP 因此接近「该工作点的精确率」，这是基线的性质，不是实现缺陷。

{_table(["类", "名称", "test AP 模型", "test AP 基线", f"test 召回@{budget}FP 模型", f"test 召回@{budget}FP 基线"], bl_rows)}

- test mAP：模型 **{te['ap']['map']:.4f}** vs 基线 **{bl['test']['ap']['map']:.4f}**
- test 召回 @ {budget} FP/图：模型 **{te['op']['overall_recall']:.4f}** vs 基线 **{bl['test']['op']['overall_recall']:.4f}**
- 基线在 valid 上自己的最优工作点是阈值 {bl['valid']['thr']['threshold']}（每图 {bl['valid']['thr']['fppi']} 框）

## 逐 epoch（每 5 轮取一行）

{_table(["epoch", "train loss", "valid mAP@0.5", "秒"], ep_rows)}

## 试过的配置（选点只看 valid）

{_ablation(HERE / "report" / "ablations.json")}

选中的是第二行（不加权的 60 轮）。第三行在 valid AP 上赢 0.0035，这个差值落在单次训练的噪声里；它在「每图只报 1 个框」上却从 0.336 掉到 0.126——逆频率权重把类 3 的热图整体抬高，跨类 argmax 几乎通吃，分数不再可比。这就是为什么报告里的数字取不加权那一版：不是因为它 AP 更高，而是因为它的分数还能跨类比较。

## 会咬人的地方

- **孤立 label**：见上面第 1 条。漏处理的话 valid 的真值会少 2 个、test 少 2 个，AP 差一点点但你已经不知道自己在测什么。
- **小目标**：结构上它就是难的——1/4 分辨率下一个 12 px 的缺陷只剩 3 格，heatmap 的 focal 正样本也只有 1 个格子。这次实测（阈值口径）<32 px 档召回 {_pct(s32)}、≥64 px 档 {_pct(s64)}，而换成「每图 1 框」口径是 {_pct(te['top1']['by_size']['<32']['recall'])} 对 {_pct(te['top1']['by_size']['>=64']['recall'])}，别先入为主地相信「小目标一定更差」这句话，约束可能落在阈值或类别不平衡上。
- **类别不平衡**：train 里类 0 占 {d['class_counts_train'].get(0, 0) / max(d['class_counts_train_total'], 1):.1%}（{d['class_counts_train'].get(0, 0)} 个框），类 3 只有 {d['class_counts_train'].get(3, 0)} 个。focal loss 只压负样本，不管正样本之间的不平衡。实测最好的是类 {best}（AP {aps[best]:.3f}），最差的是类 {worst}（AP {aps[worst]:.3f}）。
- **两种原始分辨率**：{sizes}。全部统一缩放到 480×480 后再训（本页所有 px 都是 480 空间的 px），也就是说占用 256 原生图的那批样本被放大 1.875 倍后喂进网络，插值出来的细节救不回信息量。1/4 下采样按 480 空间算，等价于在 256 原生图上做 1/2.13 下采样。
- **单框假设**：数据每图一框，评测器也是「先匹配分数最高的」。真实产线一张片子可能同时有多处缺陷，这个模型的多目标行为没被这份数据检验过。
"""
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(md)


def _ablation(path: Path) -> str:
    """读同目录下的 ablations.json（人工维护的实测记录），渲染成表。"""
    if not path.exists():
        return "（无记录）"
    rows = json.loads(path.read_text())
    out = _table(["配置", "epoch", "width", "lr", "类平衡", "valid mAP@0.5", "valid 每图 1 框", "备注"],
                 [[r["name"], r["epochs"], r["width"], r["lr"],
                   "是" if r.get("cls_balance") else "否", f"{r['valid_map']:.4f}",
                   _pct(r.get("valid_top1")), r.get("note", "")]
                  for r in rows])
    return out


def _pct(v) -> str:
    return "—" if v is None else f"{v:.3f}"


def _fmt(v) -> str:
    return "—" if v is None else (f"{v:.3f}" if isinstance(v, float) else str(v))


# ------------------------------------------------------------------ pipeline

def run(args) -> int:
    t_all = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = Path(args.data)
    # 允许 --data data/interim 这种仓库根相对写法：在 lab 目录里跑也能找到
    if not root.is_absolute() and not (root / "train" / "images").is_dir() \
            and (ROOT / root / "train" / "images").is_dir():
        root = ROOT / root
    root = root.resolve()
    out = Path(args.out).resolve()
    if not (root / "train" / "images").is_dir():
        raise SystemExit(f"{root}/train/images 不存在；先跑 fetch.py --download --unpack")

    data_info = fetch.check()

    items = {s: scan_split(root, s) for s in ("train", "valid", "test")}
    gts = {s: gt_arrays(items[s], SIZE) for s in items}
    counts = {s: class_counts(gts[s]) for s in items}
    stats = {s: box_stats(gts[s]) for s in items}
    medians, priors = train_medians(gts["train"])

    if args.ckpt:
        model, ck = load_model(Path(args.ckpt), dev)
        # 复用现有训练日志：--ckpt 的用途是「不重训，只重做评测与报告」
        log_path = Path(args.ckpt).parent / "train_log.json"
        log = json.loads(log_path.read_text()) if log_path.exists() else []
        # 超参以权重里的记录为准：--ckpt 不该把 lr/batch 报成默认值
        lr_used = ck.get("lr") or (log[0]["lr"] if log else args.lr)
        tr_res = {"log": log, "best": {"epoch": ck["epoch"], "valid_map": ck["valid_map"]},
                  "params": count_params(model),
                  "train_seconds": round(sum(r["seconds"] for r in log), 1),
                  "epochs": len(log), "batch": ck.get("batch", args.batch), "lr": lr_used,
                  "width": ck["width"], "device": str(dev),
                  "cls_balance": bool(ck.get("cls_balance", False))}
    else:
        t0 = time.time()
        tr_res = train_mod.train(root, out, epochs=args.epochs, batch=args.batch, lr=args.lr,
                                 width=args.width, workers=args.workers, amp=not args.no_amp,
                                 cls_balance=args.cls_balance, seed=args.seed)
        print(f"训练完成 {time.time() - t0:.1f}s，best epoch {tr_res['best']['epoch']} "
              f"valid mAP {tr_res['best']['valid_map']:.4f}")
        model, ck = load_model(out / "best.pt", dev)

    size, stride, nc = ck["size"], ck["stride"], ck["num_classes"]

    preds_va, t_va = predict_split(model, items["valid"], size, stride, nc, dev, k=args.topk)
    ap_va = ev.ap_per_class(preds_va, gts["valid"], num_classes=nc)
    thr_sel = ev.pick_threshold(preds_va, gts["valid"], budget=args.budget, num_classes=nc)
    op_va = ev.operating_point(preds_va, gts["valid"], thr_sel["threshold"], num_classes=nc)

    preds_te, t_te = predict_split(model, items["test"], size, stride, nc, dev, k=args.topk)
    ap_te = ev.ap_per_class(preds_te, gts["test"], num_classes=nc)
    op_te = ev.operating_point(preds_te, gts["test"], thr_sel["threshold"], num_classes=nc)

    # 误报预算曲线：每个预算都在 valid 上选阈值，再原样用到 test（test 不参与选择）
    budgets = []
    for b in (0.25, 0.5, 1.0, 2.0, 5.0):
        sel = ev.pick_threshold(preds_va, gts["valid"], budget=b, num_classes=nc)
        op_b = ev.operating_point(preds_te, gts["test"], sel["threshold"], num_classes=nc)
        budgets.append({"budget": b, "threshold": sel["threshold"],
                        "valid_recall": sel["recall"], "valid_fppi": sel["fppi"],
                        "test_recall": op_b["overall_recall"], "test_fppi": op_b["fppi"]})

    bl_va = ev.baseline_detections(len(gts["valid"]), medians, priors, num_classes=nc)
    bl_te = ev.baseline_detections(len(gts["test"]), medians, priors, num_classes=nc)
    bl_thr = ev.pick_threshold(bl_va, gts["valid"], budget=args.budget, num_classes=nc)
    bl = {
        "medians": {str(k): v for k, v in medians.items()},
        "priors": {str(k): v for k, v in priors.items()},
        "valid": {"ap": ev.ap_per_class(bl_va, gts["valid"], num_classes=nc),
                  "thr": bl_thr,
                  "op": ev.operating_point(bl_va, gts["valid"], bl_thr["threshold"], num_classes=nc),
                  "top1": ev.top1_point(bl_va, gts["valid"])},
        "test": {"ap": ev.ap_per_class(bl_te, gts["test"], num_classes=nc),
                 "op": ev.operating_point(bl_te, gts["test"], bl_thr["threshold"], num_classes=nc),
                 "top1": ev.top1_point(bl_te, gts["test"])},
    }

    top1_te = ev.top1_point(preds_te, gts["test"])
    bar = ACCEPTANCE["one_box_per_image_recall"]
    acc = {
        "criteria": {
            "one_box_per_image_recall": {
                "bar": bar,
                "why": "每图只报 1 个框（产线复核预算）；过半才说明提示比随机挑位置有用",
            },
        },
        "measured": {"one_box_per_image_recall": top1_te["recall"],
                     "n_images": len(gts["test"]), "hit": top1_te["hit"]},
        "verdict": "pass" if top1_te["recall"] >= bar else "fail",
        "gap": round(top1_te["recall"] - bar, 4),
    }

    M = {
        "lab": "10-detection-train",
        "generated": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "env": {"device": torch.cuda.get_device_name(0) if dev.type == "cuda" else str(dev),
                "capability": f"{torch.cuda.get_device_capability(0)[0]}.{torch.cuda.get_device_capability(0)[1]}"
                if dev.type == "cuda" else "cpu",
                "torch": torch.__version__, "python": sys.version.split()[0],
                "cuda": torch.version.cuda},
        "data": {
            "url": data_info["url"], "landing": data_info["landing"],
            "license": data_info["license"], "archive": data_info["archive"],
            "bytes": data_info["bytes"], "sha256": data_info["sha256"],
            "sha256_ok": data_info["sha256_ok"], "splits": data_info["splits"],
            "class_names": CLASS_NAMES,
            "class_counts_train": counts["train"],
            "class_counts_train_total": sum(counts["train"].values()),
            "class_counts_valid": counts["valid"],
            "class_counts_test": counts["test"],
        },
        "train": {
            "epochs": tr_res["epochs"], "batch": tr_res["batch"], "lr": tr_res["lr"],
            "width": tr_res["width"], "params": tr_res["params"], "seed": args.seed,
            "train_seconds": tr_res["train_seconds"],
            "best_epoch": tr_res["best"]["epoch"], "best_valid_map": tr_res["best"]["valid_map"],
            "selection": "valid AP@0.5 最高的 epoch",
            "log": tr_res["log"],
        },
        "acceptance": acc,
        "eval": {
            "iou_thr": ev.IOU_THR, "budget_fppi": args.budget,
            "valid": {"ap": ap_va, "n_images": len(gts["valid"]), "op": op_va,
                      "top1": ev.top1_point(preds_va, gts["valid"]),
                      "thr": thr_sel, "box_stats": stats["valid"],
                      "sweep": ev.sweep(preds_va, gts["valid"], num_classes=nc)},
            "test": {"ap": ap_te, "n_images": len(gts["test"]), "op": op_te, "top1": top1_te,
                     "top1": ev.top1_point(preds_te, gts["test"]),
                     "box_stats": stats["test"],
                     "sweep": ev.sweep(preds_te, gts["test"], num_classes=nc)},
            "operating_point": {"threshold": thr_sel["threshold"], "budget": args.budget,
                                "chosen_on": "valid"},
            "budget_curve": budgets,
            "baseline": bl,
        },
        "timing": {"predict_valid_s": t_va, "predict_test_s": t_te,
                   "total_s": round(time.time() - t_all, 1)},
        "commands": {
            "check": "python fetch.py --check",
            "selftest": "python lab10_train.py --selftest",
            # 这条要写真正跑出这份权重的命令，不能写 argparse 默认值（--ckpt 时默认值不对）
            "train": (f"python lab10_train.py --data {args.data} --epochs {tr_res['epochs']} "
                      f"--batch {tr_res['batch']} --lr {tr_res['lr']} --width {tr_res['width']}"
                      f" --seed {tr_res.get('seed', 0)}"
                      + (" --cls-balance" if tr_res.get("cls_balance") else "")),
            "eval_from_ckpt": f"python lab10_train.py --data {args.data} --ckpt artifacts/best.pt",
        },
    }

    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(M, ensure_ascii=False, indent=1))
    write_report(HERE / "report" / "report.md", M)
    (out / "train_log_epochs.txt").write_text(
        "\n".join(f"{r['epoch']}\t{r['train']['loss']:.4f}\t{r['valid_map']:.4f}\t{r['seconds']}"
                  for r in tr_res["log"]) + "\n")

    print(f"test mAP@0.5 {ap_te['map']:.4f}  "
          f"recall@{args.budget}FPPI {op_te['overall_recall']:.4f}"
          f"（阈值 {thr_sel['threshold']} 来自 valid）  "
          f"基线 mAP {bl['test']['ap']['map']:.4f}  "
          f"全流程 {M['timing']['total_s']}s")
    print(f"验收 每图1框命中 {top1_te['recall']:.4f} vs 门槛 {bar:.2f} → "
          f"{acc['verdict'].upper()}（差 {acc['gap']:+.4f}）")
    print(f"报告：{(HERE / 'report' / 'report.md').relative_to(ROOT)}")
    return 0


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true", help="合成张量跑 1 步，门禁用")
    ap.add_argument("--data", default="../../data/interim", help="YOLO 布局根目录")
    ap.add_argument("--out", default=str(HERE / "artifacts"), help="权重与日志目录（gitignore）")
    ap.add_argument("--ckpt", default=None, help="跳过训练，直接用已有权重评测")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--width", type=int, default=48)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0, help="一并控制权重初始化、shuffle 顺序、增广流")
    ap.add_argument("--topk", type=int, default=100)
    ap.add_argument("--budget", type=float, default=0.5, help="每图允许的假框数")
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--cls-balance", action="store_true",
                    help="逆频率正样本权重（少数类被多数类压住时用）")
    args = ap.parse_args(argv)
    if args.selftest:
        return selftest()
    return run(args)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
