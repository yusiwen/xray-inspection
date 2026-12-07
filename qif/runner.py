"""Runner: one config in, one evidence bundle out.

    python -m qif.runner --config configs/tire.yaml --calibrate
    python -m qif.runner --config configs/tire.yaml --eval-only

`--eval-only` refuses to run without a calibrated operating point for the domain
it is about to evaluate. That refusal is the whole point (see qif.operating): a
threshold that travelled from another dataset produces a report full of passes.

P1 scope: detection (boxes) and image-level scoring. Pixel-level segmentation
reuses the same adapters and is the one P1 item still open; `--eval-only` says so
instead of silently returning image-level numbers for a mask dataset.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

from qif import evidence, operating, taxonomy
from qif.adapters.ksdd2_mask import KSDD2Mask
from qif.adapters.tire_yolo import TireYolo
from qif.adapters.weld_folders import WeldFolders
from qif.evaluate import detection as det_eval
from qif.evaluate import image_level as img_eval
from qif.evaluate import segmentation as seg_eval
from qif.infer import ground_truth, infer_positive_scores, predict
from qif.models.centernet_lite import CenterNetLite
from qif.models.unet import UNet

ROOT = Path(__file__).resolve().parent.parent
ADAPTERS = {"tire_yolo": TireYolo, "weld_folders": WeldFolders, "ksdd2_mask": KSDD2Mask}


def load_config(path: str | Path) -> dict:
    d = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    for key in ("domain", "adapter", "root", "taxonomy", "task"):
        if key not in d:
            raise KeyError(f"{path}: missing {key!r}")
    if d["adapter"] not in ADAPTERS:
        raise KeyError(f"{path}: unknown adapter {d['adapter']!r}")
    return d


def build_adapter(cfg: dict, drop_unlabelled: bool | None = None):
    tax = taxonomy.load(ROOT / cfg["taxonomy"])
    root = (ROOT / cfg["root"]).resolve()
    cls = ADAPTERS[cfg["adapter"]]
    if cls is TireYolo:
        # 默认 True（那 4 张缺 label 的图丢掉）；configs/tire.yaml 显式写 false 是为了
        # 复现 labs 的枚举，好让门禁能对上书里的数字。
        if drop_unlabelled is None:
            drop_unlabelled = bool(cfg.get("drop_unlabelled", True))
        return cls(root, tax, drop_unlabelled=drop_unlabelled), tax
    return cls(root, tax), tax


def load_model(ckpt: str | Path, cfg: dict):
    blob = torch.load(ckpt, map_location="cpu")
    if cfg["task"] == "segmentation":
        # labs/11 存的是裸 state_dict（没有元信息包一层），与检测那边的格式不同
        if not isinstance(blob, dict) or "e1.0.weight" not in blob:
            raise SystemExit(f"{ckpt}: 不是分割权重（缺 e1.0.weight）")
        model = UNet(base=16, in_ch=3)
        model.load_state_dict(blob)
        # runner 只做评估；这一步漏了会让 BatchNorm 用 batch 统计量并改写 running stats，
        # 概率图整体漂移。labs 里踩过一次（第 20 章复盘），segmentation.collect_probs
        # 现在有断言兜着，但正确做法是在这里就 eval()。
        return model.eval(), {"num_classes": 1, "size": 256, "seed": 0}
    model = CenterNetLite(num_classes=blob["num_classes"], width=blob["width"])
    model.load_state_dict(blob["model"])
    return model.eval(), blob


def _scores_by_split(model, cfg, ad, tax, keys_by_split, device):
    """Image-level score for every key, split by split."""
    size = cfg.get("input", {}).get("size", 480)
    out = {}
    for split, keys in keys_by_split.items():
        out[split] = infer_positive_scores(model, ad, keys, size=size, device=device)
    return out


def cmd_calibrate(cfg: dict, ckpt: Path, out_dir: Path) -> int:
    ad, tax = build_adapter(cfg)
    model, blob = load_model(ckpt, cfg)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(torch.device(device))
    split_name = cfg["operating_point"].get("chosen_on", "valid")
    splits = ad.splits()
    if split_name not in splits:
        raise SystemExit(f"标定 split {split_name!r} 不在数据里，可选 {sorted(splits)}")

    keys = splits[split_name]

    if cfg["task"] == "segmentation":
        items = seg_eval.load_items(ad, keys)
        probs = seg_eval.collect_probs(model, items, device)
        pick = seg_eval.choose_threshold(probs, items,
                                         budget=cfg["operating_point"]["budget"])
        op = operating.OperatingPoint(
            domain=f"{cfg['domain']}/{split_name}",
            data_sha=ad.manifest(hash_files=False)["sha"],
            threshold=float(pick["thr"]), budget=cfg["operating_point"]["budget"],
            chosen_on=split_name,
            rule="max_dice_within_budget",
            metrics_at_op={"thr_lowest_variant": float(pick["thr_lowest"])})
        p = operating.save(op, out_dir / f"{cfg['domain']}.json")
        print(f"标定完成：{cfg['domain']} 阈值 {op.threshold:.2f}（过杀预算 "
              f"{op.budget:.0%}）→ {p}")
        print(f"  对照规则（预算内最低阈值）：{pick['thr_lowest']:.2f}")
        return 0

    if ad.kind == "boxes":
        class_ids = {name: idx for idx, name in tax.id_map.items()}
        preds = predict(model, ad, keys, size=cfg.get("input", {}).get("size", 480), device=device)
        gts = ground_truth(ad, keys, cfg.get("input", {}).get("size", 480), class_ids)
        sw = det_eval.sweep(preds, gts, num_classes=int(blob["num_classes"]))
        budget = float(cfg["operating_point"]["budget"])
        cands = operating.from_detection_sweep(
            sw, domain=f"{cfg['domain']}/{split_name}",
            data_sha=ad.manifest(hash_files=False)["sha"],
            budgets=tuple(sorted({0.25, budget, budget * 2})), chosen_on=split_name)
        op = operating.select(cands, f"max_recall_within_budget@{budget}FPPI")
        p = operating.save(op, out_dir / f"{cfg['domain']}.json")
        print(f"标定完成：{cfg['domain']} 阈值 {op.threshold:.5f}（每图 {budget} 个假框预算，"
              f"valid 召回 {op.metrics_at_op['recall']}）→ {p}")
        for c in cands:
            print(f"  候选 {c.rule:38} thr={c.threshold:.5f} 召回={c.metrics_at_op.get('recall')} "
                  f"FPPI={c.metrics_at_op.get('fppi')}")
        return 0
    if ad.kind == "image_level":
        pos_mask = np.array([not ad.sample(k).is_negative for k in keys])
    elif ad.kind == "mask":
        pos_mask = np.array([ad.is_defective(k) for k in keys])
    else:
        raise SystemExit(f"不认识的标签制式 {ad.kind!r}")

    # 只有图像级/掩膜才走分位数标定；检测在上面就走掉了
    scores = _scores_by_split(model, cfg, ad, tax, {split_name: keys}, device)[split_name]
    cands = operating.candidates(scores[~pos_mask], scores[pos_mask],
                                 domain=f"{cfg['domain']}/{split_name}",
                                 data_sha=ad.manifest(hash_files=False)["sha"],
                                 chosen_on=split_name)
    op = operating.select(cands, cfg["operating_point"].get("rule"))
    p = operating.save(op, out_dir / f"{cfg['domain']}.json")
    print(f"标定完成：{cfg['domain']} 阈值 {op.threshold:.4f}（规则 {op.rule}）→ {p}")
    for c in cands:
        print(f"  候选 {c.rule:34} thr={c.threshold:.4f} 召回={c.metrics_at_op.get('recall')}")
    return 0


def cmd_eval_only(cfg: dict, ckpt: Path, out_dir: Path, all_splits: bool = False) -> int:
    ad, tax = build_adapter(cfg)
    manifest = ad.manifest(hash_files=False)
    op = operating.require(out_dir / f"{cfg['domain']}.json",
                           domain=f"{cfg['domain']}/{cfg['operating_point'].get('chosen_on', 'valid')}",
                           data_sha=manifest["sha"])

    model, blob = load_model(ckpt, cfg)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(torch.device(device))
    size = cfg.get("input", {}).get("size", 480)

    run = evidence.Run(config_path=ROOT / "configs" / f"{cfg['domain']}.yaml",
                       root=ROOT, seeds=[blob.get("seed", 0)])
    run.add_data(cfg["domain"], manifest)
    run.add_artifact("checkpoint", ckpt)

    splits = ad.splits()
    test_split = "test" if "test" in splits else sorted(splits)[-1]
    # 跨域实验报的是「整个数据集」的判别力（书里的 0.8704 就是这个口径），
    # 而域内评估只该看 test。两者分母不同，所以必须显式选，不能悄悄取一个。
    if all_splits:
        keys = [k for ks in splits.values() for k in ks]
    else:
        keys = splits[test_split]

    if cfg["task"] == "segmentation":
        items = seg_eval.load_items(ad, keys)
        probs = seg_eval.collect_probs(model, items, device)
        r = seg_eval.evaluate_probs(probs, items, domain=f"{cfg['domain']}/{test_split}",
                                    data_sha=manifest["sha"], thr=op.threshold)
        measured = {"dice": r.metrics["dice"]}
    elif cfg["task"] == "detection":
        class_ids = {name: idx for idx, name in tax.id_map.items()}
        preds = predict(model, ad, keys, size=size, device=device)
        gts = ground_truth(ad, keys, size, class_ids)
        r = det_eval.evaluate(preds, gts, domain=f"{cfg['domain']}/{test_split}",
                              data_sha=manifest["sha"], num_classes=blob["num_classes"],
                              thr=op.threshold, budget=cfg["operating_point"]["budget"],
                              size=size)
        measured = {"one_box_per_image_recall": r.metrics["top1"]}
    elif cfg["task"] == "image_level":
        scores = _scores_by_split(model, cfg, ad, tax, {test_split: keys}, device)[test_split]
        if ad.kind == "mask":
            pos_mask = np.array([ad.is_defective(k) for k in keys])
        else:
            pos_mask = np.array([not ad.sample(k).is_negative for k in keys])
        r = img_eval.evaluate(scores[~pos_mask], scores[pos_mask],
                              domain=f"{cfg['domain']}/{test_split}",
                              data_sha=manifest["sha"])
        measured = {"auc": r.metrics["auc"]}
    else:
        raise SystemExit(f"task {cfg['task']!r} 尚未实现（P1 余项：像素级分割）")

    run.add_result(r)
    run.set_acceptance(cfg.get("acceptance", {}), measured)
    p = run.write(out_dir / "runs" / run.doc["run_id"])
    evidence.verify(p)

    print(f"域 {r.domain}  指标 {json.dumps(r.metrics, ensure_ascii=False)}")
    print(f"工作点 阈值 {op.threshold:.4f}（{op.rule}，来自 {op.chosen_on}）")
    print(f"验收 {measured} → {run.doc['acceptance']['verdict'].upper()}"
          f"（gap {run.doc['acceptance']['gap']:+.4f}）")
    print(f"证据包 {p}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", default=None, help="默认用 configs 里记的 labs 权重")
    ap.add_argument("--out", default=str(ROOT / "qif_runs"), help="ops/ 与 runs/ 的落点")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--calibrate", action="store_true")
    g.add_argument("--eval-only", action="store_true")
    ap.add_argument("--all-splits", action="store_true",
                    help="图像级任务把整个数据集合成一个域（跨域实验的口径）")
    a = ap.parse_args(argv)

    cfg = load_config(a.config)
    ckpt = Path(a.ckpt) if a.ckpt else ROOT / cfg.get(
        "checkpoint", "labs/10-detection-train/artifacts/seed0/best.pt")
    out_dir = Path(a.out)
    if a.calibrate:
        return cmd_calibrate(cfg, ckpt, out_dir)
    return cmd_eval_only(cfg, ckpt, out_dir, all_splits=a.all_splits)


if __name__ == "__main__":
    raise SystemExit(main())
