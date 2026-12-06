"""训练循环：30 epoch，每个 epoch 在 valid 上算一次 AP@0.5，存最好的那个。

valid 只用来选 epoch 和挑阈值；test 只在最后跑一次（见 lab10_train.py）。
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

import eval as ev
from dataset import TireDet, collate_eval, collate_train, gt_arrays, scan_split
from model import CenterNetLite, CenterNetLoss, count_params


def build_model(num_classes: int = 4, width: int = 48) -> CenterNetLite:
    torch.manual_seed(0)
    return CenterNetLite(num_classes=num_classes, width=width)


def class_weights(items, num_classes: int = 4, power: float = 1.0,
                  lo: float = 0.25, hi: float = 2.5) -> torch.Tensor:
    """逆频率正样本权重：少数类被多数类的背景峰压住时，用它给正样本加杠杆。"""
    cnt = np.zeros(num_classes, np.float64)
    for it in items:
        for row in it.boxes:
            cnt[int(row[0])] += 1
    f = cnt / max(cnt.sum(), 1)
    med = float(np.median(f[f > 0])) if (f > 0).any() else 1.0
    w = np.where(f > 0, (med / np.maximum(f, 1e-9)) ** power, 1.0)
    w = np.clip(w, lo, hi)
    w = w / w.mean()
    print("class weights", np.round(w, 3).tolist())
    return torch.tensor(w, dtype=torch.float32)


def train(root: Path, out_dir: Path, epochs: int = 30, batch: int = 12,
          lr: float = 3e-4, width: int = 48, workers: int = 6, size: int = 480,
          stride: int = 4, num_classes: int = 4, device: str | None = None,
          amp: bool = True, quiet: bool = False, cls_balance: bool = False,
          seed: int = 0) -> dict:
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if dev.type == "cuda":
        torch.backends.cudnn.benchmark = True
    # One seed drives all three: weight init, the shuffle order, and the
    # per-sample augmentation streams inside TireDet. Multi-seed runs are only
    # meaningful if a seed change reaches every one of them.
    torch.manual_seed(seed)
    np.random.seed(seed)

    out_dir.mkdir(parents=True, exist_ok=True)
    train_items = scan_split(root, "train")
    valid_items = scan_split(root, "valid")
    ds_tr = TireDet(train_items, num_classes, size, stride, train=True, seed=seed)
    ds_va = TireDet(valid_items, num_classes, size, stride, train=False)
    ds_va_eval = ds_va

    model = build_model(num_classes, width).to(dev)
    pw = class_weights(train_items, num_classes) if cls_balance else None
    crit = CenterNetLoss(pos_weight=pw)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.MultiStepLR(
        opt, milestones=[int(epochs * 0.6), int(epochs * 0.85)], gamma=0.1)

    log, best = [], {"valid_map": -1.0, "epoch": -1}
    t_start = time.time()
    for ep in range(1, epochs + 1):
        ds_tr.epoch = ep
        # 每 epoch 重建 loader：workers 是 fork 出来的副本，改 ds_tr.epoch 传不进去
        dl = DataLoader(ds_tr, batch_size=batch, shuffle=True, num_workers=workers,
                        collate_fn=collate_train, drop_last=True, pin_memory=True)
        model.train()
        agg = {"loss": 0.0, "hm": 0.0, "wh": 0.0, "off": 0.0}
        nb = 0
        t_ep = time.time()
        for b in dl:
            img = b["image"].to(dev, non_blocking=True)
            tgt = {k: b[k].to(dev, non_blocking=True) for k in ("hm", "ind", "wh", "off")}
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp and dev.type == "cuda"):
                out = model(img)
                loss, parts = crit(out, tgt)
            if not torch.isfinite(loss):
                raise RuntimeError(f"epoch {ep}: 损失非有限值（{loss.item()}），先关掉 --no-amp 再看")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            opt.step()
            agg["loss"] += float(loss.detach())
            for k, v in parts.items():
                agg[k] += float(v)
            nb += 1
        sched.step()
        for k in agg:
            agg[k] /= max(nb, 1)

        dl_va = DataLoader(ds_va_eval, batch_size=16, shuffle=False,
                           num_workers=max(2, workers // 2), collate_fn=collate_eval,
                           pin_memory=True)
        preds = ev.predict(model, dl_va, dev)
        gts = gt_arrays(valid_items, size)
        va = ev.ap_per_class(preds, gts, num_classes=num_classes)
        row = {"epoch": ep, "train": {k: round(v, 4) for k, v in agg.items()},
               "valid_map": va["map"], "lr": round(sched.get_last_lr()[0], 6),
               "seconds": round(time.time() - t_ep, 1)}
        log.append(row)
        if va["map"] > best["valid_map"]:
            best = {"valid_map": va["map"], "epoch": ep}
            torch.save({"model": model.state_dict(), "epoch": ep, "valid_map": va["map"],
                        "width": width, "num_classes": num_classes, "size": size,
                        "stride": stride, "batch": batch, "lr": lr,
                        "cls_balance": bool(cls_balance)},
                       out_dir / "best.pt")
        if not quiet:
            print(f"ep {ep:02d}/{epochs} loss {agg['loss']:.3f} "
                  f"(hm {agg['hm']:.3f} wh {agg['wh']:.3f} off {agg['off']:.3f}) "
                  f"valid mAP@0.5 {va['map']:.4f} {row['seconds']}s", flush=True)

    (out_dir / "train_log.json").write_text(json.dumps(log, indent=1))
    return {"log": log, "best": best, "params": count_params(model),
            "train_seconds": round(time.time() - t_start, 1),
            "epochs": epochs, "batch": batch, "lr": lr, "width": width,
            "cls_balance": bool(cls_balance),
            "device": torch.cuda.get_device_name(0) if dev.type == "cuda" else str(dev)}
