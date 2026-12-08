"""Runner: one config in, one evidence bundle out.

    python -m qif.runner --config configs/tire.yaml --calibrate
    python -m qif.runner --config configs/tire.yaml --eval-only
    python -m qif.runner --config configs/tire.yaml --eval-only --seeds 0,1,2

`--eval-only` refuses to run without a calibrated operating point for the domain
and data it is about to evaluate, and refuses again if that calibration recorded
only one candidate rule. Both refusals are the point (see `qif.operating`): a
threshold that travelled from another dataset produces a report full of passes,
and a threshold chosen without a measured alternative is a preference.

Multi-seed: `--seeds` (or `seeds:` in the config) evaluates the same config over
several checkpoints and reports mean ± sd. One run is a sample from a seed
distribution - the identical configuration moved test mAP from 0.3081 to 0.3004
on a rerun - so the bundle carries the spread and the bar is applied to the mean.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

from qif import acceptance, evidence, operating, taxonomy
from qif.adapters.battery_unroll import BatteryUnroll
from qif.adapters.ksdd2_mask import KSDD2Mask
from qif.adapters.tire_yolo import TireYolo
from qif.adapters.weld_folders import WeldFolders
from qif.evaluate.base import EvalResult
from qif.evaluate import detection as det_eval
from qif.evaluate import image_level as img_eval
from qif.evaluate import measure as measure_eval
from qif.evaluate import segmentation as seg_eval
from qif.infer import (fit_patchcore, ground_truth, infer_patchcore_scores,
                       infer_positive_scores, predict)
from qif.models.centernet_lite import CenterNetLite
from qif.models.patchcore import PatchCore
from qif.models.unet import UNet

ROOT = Path(__file__).resolve().parent.parent
ADAPTERS = {"tire_yolo": TireYolo, "weld_folders": WeldFolders, "ksdd2_mask": KSDD2Mask,
            "battery_unroll": BatteryUnroll}
DEFAULT_CKPT = "labs/10-detection-train/artifacts/seed{seed}/best.pt"
# Where an image-level score comes from. "heatmap" reads a detector's peak, which
# needs weights; "patchcore" compares patches against a bank of normal images,
# which needs no weights at all - the artefact is the bank, and it remembers which
# images built it.
SCORE_SOURCES = ("heatmap", "patchcore")


def score_cfg(cfg: dict) -> dict:
    return dict(cfg.get("score") or {})


def needs_bank(cfg: dict) -> bool:
    return score_cfg(cfg).get("source") == "patchcore"


def bank_path(cfg: dict, out_dir: Path) -> Path:
    return out_dir / "banks" / f"{cfg['domain']}.npz"


def load_or_build_bank(cfg: dict, ad, out_dir: Path, *, split_name: str) -> tuple[PatchCore, Path]:
    """A bank is bound to a data hash, like an operating point is bound to a domain.

    Loading a bank built from a different tree is the quiet version of the wrong-
    threshold problem: nothing crashes, the scores are simply about another dataset.
    """
    sc = score_cfg(cfg)
    p = bank_path(cfg, out_dir)
    data_sha = ad.manifest(hash_files=False)["sha"]
    if p.exists():
        bank = PatchCore.load(p)
        recorded = bank.provenance.get("data_sha")
        if recorded and recorded != data_sha:
            raise SystemExit(f"{p}: 记忆库建于另一版数据（记录 {recorded[:12]}，现在 {data_sha[:12]}）"
                             "——删掉它重跑 --calibrate，不要用一份对不上数据的库打分")
        return bank, p
    bank = fit_patchcore(sc, ad, ad.splits()[split_name])
    bank.provenance.update({"data_sha": data_sha, "split": split_name})
    bank.save(p)
    return bank, p


def load_config(path: str | Path) -> dict:
    d = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    for key in ("domain", "adapter", "root", "taxonomy", "task"):
        if key not in d:
            raise KeyError(f"{path}: missing {key!r}")
    if d["adapter"] not in ADAPTERS:
        raise KeyError(f"{path}: unknown adapter {d['adapter']!r}")
    src = (d.get("score") or {}).get("source", "heatmap")
    if src not in SCORE_SOURCES:
        raise KeyError(f"{path}: unknown score source {src!r} (one of {SCORE_SOURCES})")
    if src == "patchcore" and d["task"] != "image_level":
        raise KeyError(f"{path}: patchcore 只产出图像级分数，task={d['task']!r} 需要逐框或逐像素")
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


def checkpoint_for(cfg: dict, seed: int, override: str | None = None) -> Path:
    """Resolve a checkpoint per seed.

    A config may template the seed (`.../seed{seed}/best.pt`) or pin one file, in
    which case every seed reads the same weights - legal, but then the run is one
    seed repeated and the spread will say so.
    """
    if override:
        return Path(override)
    tmpl = str(cfg.get("checkpoint", DEFAULT_CKPT))
    return ROOT / (tmpl.format(seed=seed) if "{seed}" in tmpl else tmpl)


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


def _scores(model, cfg, ad, keys, device):
    if needs_bank(cfg):
        return infer_patchcore_scores(model, ad, keys, size=int(score_cfg(cfg).get("size", 256)))
    size = cfg.get("input", {}).get("size", 480)
    return infer_positive_scores(model, ad, keys, size=size, device=device)


def _pos_mask(ad, keys) -> np.ndarray:
    if ad.kind == "mask":
        return np.array([ad.is_defective(k) for k in keys])
    return np.array([not ad.sample(k).is_negative for k in keys])


# ------------------------------------------------------------------ calibrate


def _measure_params(cfg: dict) -> dict:
    d = cfg.get("detector") or {}
    return {"family": str(d.get("family", "weaker")),
            "row_step": int(d.get("row_step", 16))}


def calibrate_measure(cfg: dict, ad, out_dir: Path) -> int:
    """measure 的「标定」是选检测器参数，不是选分数阈值。

    没有正负样本可量化，所以候选来自参数扫描：三个最小误差 + 一个朴素定点。
    落选的也要留在 doc 里——只留选中值，后来的人无法判断它赢得多难看。
    """
    params = _measure_params(cfg)
    op_cfg = cfg["operating_point"]
    split_name = op_cfg.get("chosen_on", "valid")
    splits = ad.splits()
    if split_name not in splits:
        raise SystemExit(f"标定 split {split_name!r} 不在数据里，可选 {sorted(splits)}")
    keys = splits[split_name]
    domain = f"{cfg['domain']}/{split_name}"
    data_sha = ad.manifest(hash_files=False)["sha"]

    rows = measure_eval.sweep(ad, keys, op_cfg["prominences"],
                              family=params["family"], row_step=params["row_step"])
    cands = operating.from_measure_sweep(rows, domain=domain, data_sha=data_sha,
                                         chosen_on=split_name)
    op = operating.select(cands, op_cfg.get("rule", "min_turns_err_then_line_f1"))
    d = operating.doc(domain=domain, data_sha=data_sha, chosen=op, cands=cands,
                      baseline="fixed_prominence_0.02")
    p = operating.save(op, out_dir / f"{cfg['domain']}.json")
    operating.save_doc(d, operating.doc_path(p))

    print(f"标定完成：{cfg['domain']} 检测参数 prominence={op.threshold:.4f}"
          f"（规则 {op.rule}，family={params['family']}）→ {p}")
    for r in rows:
        flag = "选" if abs(r["prominence"] - op.threshold) < 1e-9 else "  "
        print(f"  {flag} prominence={r['prominence']:.3f}  圈数差={r['turns_abs_err']:.2f}  "
              f"间距误差={r['pitch_rel_err']*100:.1f}%  长度误差={r['length_rel_err']*100:.1f}%  "
              f"线 F1={r['line_f1']:.3f}")
    for row in d["comparison"]:
        print(f"  {row['rule']:32} prominence={row['threshold']:.4f} 指标={row['metrics']}")
    print(f" 候选集 {len(d['candidates'])} 条规则 → {operating.doc_path(p)}")
    return 0


def cmd_calibrate(cfg: dict, ckpt: Path, out_dir: Path) -> int:
    ad, tax = build_adapter(cfg)
    if cfg["task"] == "measure":
        return calibrate_measure(cfg, ad, out_dir)
    if needs_bank(cfg):
        # The bank is built here, on the calibration split, from normal images only.
        # Labelling it with the data hash is what lets --eval-only refuse a stale one.
        build_from = str(score_cfg(cfg).get("build_from", "train"))
        model, bp = load_or_build_bank(cfg, ad, out_dir, split_name=build_from)
        prov = model.provenance
        print(f"记忆库：{prov['n_bank']} 个原型 / {prov['n_positions']} 个位置 / "
              f"{prov['n_images']} 张正常图（{prov['image_shapes']}）→ {bp}")
        blob = {"num_classes": 1}
        device = "cpu"
    else:
        model, blob = load_model(ckpt, cfg)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model.to(torch.device(device))
    split_name = cfg["operating_point"].get("chosen_on", "valid")
    splits = ad.splits()
    if split_name not in splits:
        raise SystemExit(f"标定 split {split_name!r} 不在数据里，可选 {sorted(splits)}")

    keys = splits[split_name]
    domain = f"{cfg['domain']}/{split_name}"
    data_sha = ad.manifest(hash_files=False)["sha"]
    budget = float(cfg["operating_point"]["budget"])
    size = cfg.get("input", {}).get("size", 480)

    if cfg["task"] == "segmentation":
        items = seg_eval.load_items(ad, keys)
        probs = seg_eval.collect_probs(model, items, device)
        pick = seg_eval.choose_threshold(probs, items, budget=budget)
        cands = operating.from_segmentation_rows(
            pick["rows"], domain=domain, data_sha=data_sha, budget=budget, chosen_on=split_name)
        rule = cfg["operating_point"].get("rule", "max_dice_within_budget")
    elif ad.kind == "boxes":
        class_ids = {name: idx for idx, name in tax.id_map.items()}
        preds = predict(model, ad, keys, size=size, device=device)
        gts = ground_truth(ad, keys, size, class_ids)
        sw = det_eval.sweep(preds, gts, num_classes=int(blob["num_classes"]))
        cands = operating.from_detection_sweep(
            sw, domain=domain, data_sha=data_sha,
            budgets=tuple(sorted({0.25, budget, budget * 2})), chosen_on=split_name)
        rule = cfg["operating_point"].get("rule", f"max_recall_within_budget@{budget}FPPI")
    else:
        scores = _scores(model, cfg, ad, keys, device)
        pos = _pos_mask(ad, keys)
        cands = operating.candidates(scores[~pos], scores[pos], domain=domain,
                                     data_sha=data_sha, chosen_on=split_name)
        rule = cfg["operating_point"].get("rule", "quantile_of_negatives@5%")

    op = operating.select(cands, rule)
    d = operating.doc(domain=domain, data_sha=data_sha, chosen=op, cands=cands)
    p = operating.save(op, out_dir / f"{cfg['domain']}.json")
    operating.save_doc(d, operating.doc_path(p))

    print(f"标定完成：{cfg['domain']} 阈值 {op.threshold:.5f}（规则 {op.rule}）→ {p}")
    for row in d["comparison"]:
        flag = "选" if row["rule"] == op.rule else ("基准" if row["is_baseline"] else "  ")
        delta = row["delta_vs_baseline"].get("recall", row["delta_vs_baseline"].get("dice"))
        print(f"  {flag} {row['rule']:38} thr={row['threshold']:.5f} "
              f"指标={row['metrics']} 相对基准 {delta:+}" if isinstance(delta, float)
              else f"  {flag} {row['rule']:38} thr={row['threshold']:.5f} 指标={row['metrics']}")
    print(f" 候选集 {len(d['candidates'])} 条规则 → {operating.doc_path(p)}")
    return 0


# ------------------------------------------------------------------- evaluate


def evaluate_measure(cfg: dict, ad, keys, *, split_name: str, data_sha: str,
                     threshold: float) -> tuple[EvalResult, dict]:
    """measure：没有模型，跑标定过的规则检测器，量圈数/间距/电极长度。"""
    params = _measure_params(cfg)
    domain = f"{cfg['domain']}/{split_name}"
    collected = measure_eval.collect(ad, keys, prominence=threshold,
                                     family=params["family"], row_step=params["row_step"])
    r = measure_eval.summarize(collected, domain=domain, data_sha=data_sha,
                               angle=f"prominence={threshold:.4f}",
                               family=params["family"])
    return r, {"turns_abs_err": r.metrics["turns_abs_err"],
               "pitch_rel_err": r.metrics["pitch_rel_err"],
               "length_rel_err": r.metrics["length_rel_err"],
               "line_f1": r.metrics["line_f1"]}


def evaluate_one(cfg: dict, ckpt: Path, ad, tax, keys, *, split_name: str,
                 data_sha: str, threshold: float, device: str) -> tuple[EvalResult, dict]:
    """One seed: load, infer, evaluate. Returns (EvalResult, measured metrics)."""
    model, blob = load_model(ckpt, cfg)
    model.to(torch.device(device))
    size = cfg.get("input", {}).get("size", 480)
    domain = f"{cfg['domain']}/{split_name}"

    if cfg["task"] == "segmentation":
        items = seg_eval.load_items(ad, keys)
        probs = seg_eval.collect_probs(model, items, device)
        r = seg_eval.evaluate_probs(probs, items, domain=domain, data_sha=data_sha, thr=threshold)
        return r, {"dice": r.metrics["dice"]}
    if cfg["task"] == "detection":
        class_ids = {name: idx for idx, name in tax.id_map.items()}
        preds = predict(model, ad, keys, size=size, device=device)
        gts = ground_truth(ad, keys, size, class_ids)
        r = det_eval.evaluate(preds, gts, domain=domain, data_sha=data_sha,
                              num_classes=blob["num_classes"], thr=threshold,
                              budget=cfg["operating_point"]["budget"], size=size)
        return r, {"one_box_per_image_recall": r.metrics["top1"], "map50": r.metrics["map50"]}
    scores = _scores(model, cfg, ad, keys, device)
    pos = _pos_mask(ad, keys)
    r = img_eval.evaluate(scores[~pos], scores[pos], domain=domain, data_sha=data_sha)
    return r, {"auc": r.metrics["auc"]}


def cmd_eval_only(cfg: dict, seeds: list[int], out_dir: Path,
                  ckpt_override: str | None = None, all_splits: bool = False) -> int:
    ad, tax = build_adapter(cfg)
    manifest = ad.manifest(hash_files=False)
    split_name = cfg["operating_point"].get("chosen_on", "valid")
    domain = f"{cfg['domain']}/{split_name}"

    # 候选集是硬门槛：没有它就不知道这个阈值赢过谁。
    doc = operating.require_doc(operating.doc_path(out_dir / f"{cfg['domain']}.json"),
                                domain=domain, data_sha=manifest["sha"])
    op = operating.OperatingPoint(**doc["chosen"])
    criteria = acceptance.require_sources(cfg.get("acceptance") or {})

    measure_mode = cfg["task"] == "measure"
    bank_mode = needs_bank(cfg)
    if measure_mode and len(seeds) > 1:
        # measure 是确定性的（规则检测器没有采样）：多种子跑出来的「方差」会是 0，
        # 那不是稳定，是同一件事被做了几遍。所以显式拦下，而不是让报告显示 sd=0。
        raise SystemExit("measure 任务不接受多种子：检测器是确定性的，sd 只会是 0")
    if bank_mode and len(seeds) > 1:
        raise SystemExit("patchcore 不接受多种子：记忆库是确定性构建的，sd 只会是 0"
                         "（要测方差，请改 coreset 的抽样种子并把它当成两个方法比较）")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    splits = ad.splits()
    test_split = "test" if "test" in splits else sorted(splits)[-1]
    # 跨域实验报的是「整个数据集」的判别力（书里的跨域 AUC 就是这个口径），
    # 而域内评估只该看 test。两者分母不同，所以必须显式选，不能悄悄取一个。
    keys = [k for ks in splits.values() for k in ks] if all_splits else splits[test_split]

    run = evidence.Run(config_path=ROOT / "configs" / f"{cfg['domain']}.yaml",
                       root=ROOT, seeds=seeds)
    run.add_data(cfg["domain"], manifest)
    run.set_operating(doc)

    if bank_mode:
        bank, bp = load_or_build_bank(cfg, ad, out_dir,
                                      split_name=str(score_cfg(cfg).get("build_from", "train")))
        run.add_artifact("patchcore_bank", bp)
        scores = _scores(bank, cfg, ad, keys, device)
        pos = _pos_mask(ad, keys)

    per_seed: list[dict] = []
    results = []
    for seed in seeds:
        if measure_mode:
            r, measured = evaluate_measure(cfg, ad, keys, split_name=test_split,
                                           data_sha=manifest["sha"], threshold=op.threshold)
        elif bank_mode:
            r = img_eval.evaluate(scores[~pos], scores[pos],
                                  domain=f"{cfg['domain']}/{test_split}",
                                  data_sha=manifest["sha"])
            measured = {"auc": r.metrics["auc"]}
        else:
            ckpt = checkpoint_for(cfg, seed, ckpt_override)
            if not ckpt.exists():
                raise SystemExit(f"seed {seed}: checkpoint 不存在 {ckpt}")
            r, measured = evaluate_one(cfg, ckpt, ad, tax, keys, split_name=test_split,
                                       data_sha=manifest["sha"], threshold=op.threshold,
                                       device=device)
            run.add_artifact(f"checkpoint_seed{seed}", ckpt)
        run.add_result(r)
        results.append(r)
        per_seed.append({"seed": seed, **measured})
        print(f"  seed {seed}: " + ", ".join(f"{k}={v:.4f}" for k, v in measured.items()))

    run.set_aggregate(per_seed)
    measured_mean = {m: run.doc["aggregate"][m]["mean"]
                     for m in criteria if m in run.doc["aggregate"]}
    missing = [m for m in criteria if m not in measured_mean]
    if missing:
        raise SystemExit(f"验收判据 {missing} 没有对应的测量值；配置与任务不匹配")
    run.set_acceptance(cfg["acceptance"], measured_mean)
    p = run.write(out_dir / "runs" / run.doc["run_id"])
    evidence.verify(p)

    print(f"域 {results[0].domain}  阈值 {op.threshold:.4f}（{op.rule}，来自 {op.chosen_on}）")
    if len(seeds) > 1:
        print("  跨 seed：" + ", ".join(
            f"{m} {a['mean']}±{a['sd']}" for m, a in run.doc["aggregate"].items()
            if m in criteria))
    acc = run.doc["acceptance"]
    print(f"  验收 {acc['verdict'].upper()}（gap {acc['gap']:+.4f}）")
    for row in acc["rows"]:
        print(f"    {row['metric']:28} bar={row['bar']} measured={row['measured']} "
              f"gap={row['gap']:+.4f} {row['verdict']}")
    print(f"  证据包 {p}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", default=None, help="覆盖配置里的 checkpoint（单 seed 用）")
    ap.add_argument("--out", default=str(ROOT / "qif_runs"), help="ops/ 与 runs/ 的落点")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--calibrate", action="store_true")
    g.add_argument("--eval-only", action="store_true")
    ap.add_argument("--seeds", default=None,
                    help="逗号分隔；默认取配置里的 seeds，否则 [权重里记的 seed]")
    ap.add_argument("--all-splits", action="store_true",
                    help="图像级任务把整个数据集合成一个域（跨域实验的口径）")
    a = ap.parse_args(argv)

    cfg = load_config(a.config)
    out_dir = Path(a.out)
    seeds = ([int(s) for s in a.seeds.split(",")] if a.seeds
             else [int(s) for s in (cfg.get("seeds") or [0])])

    if a.calibrate:
        # 标定用第一个 seed：阈值是「这个域」的属性，不是某一版权重的属性。
        # measure 没有权重，checkpoint_for 只用来占位，不读文件。
        ckpt = (Path("") if cfg["task"] == "measure" or needs_bank(cfg)
                else checkpoint_for(cfg, seeds[0], a.ckpt))
        return cmd_calibrate(cfg, ckpt, out_dir)
    return cmd_eval_only(cfg, seeds, out_dir, ckpt_override=a.ckpt, all_splits=a.all_splits)


if __name__ == "__main__":
    raise SystemExit(main())
