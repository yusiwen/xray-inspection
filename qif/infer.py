"""Inference: adapter samples in, per-image detections out.

Preprocessing is copied from `labs/10/dataset.py` including `MEAN, STD = 0.5, 0.25`
after the /255 - a normalisation that is easy to "tidy up" and that silently
costs a few points of mAP when you do. The regression test exists to catch exactly
that kind of tidy-up.

Coordinates: adapters hand out normalised boxes, so ground truth in the model's
input space is just `norm * size`. The lab multiplied pixels by `size / width`
instead; the two are algebraically the same, and `test_regression_numbers.py`
proves it by reproducing the lab's published numbers.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

import cv2
import numpy as np
import torch
from PIL import Image

from qif.adapters.base import Adapter
from qif.models.centernet_lite import decode
from qif.models.patchcore import PatchCore

MEAN, STD = 0.5, 0.25


def load_tensor(path: Path, size: int) -> np.ndarray:
    """HWC float32 in [0,1] normalised to (x - MEAN) / STD, resized to size x size."""
    with Image.open(path) as im:
        im = im.convert("RGB")
        if im.size != (size, size):
            im = im.resize((size, size), Image.Resampling.BILINEAR)
        arr = np.asarray(im, dtype=np.float32) / 255.0
    return (arr - MEAN) / STD


def batch(adapter: Adapter, keys: Sequence[str], size: int):
    arrs = np.stack([load_tensor(adapter.path_of(k), size) for k in keys])
    x = torch.from_numpy(np.ascontiguousarray(arrs.transpose(0, 3, 1, 2)))
    return x


def ground_truth(adapter: Adapter, keys: Sequence[str], size: int,
                 class_ids: dict[str, int]) -> list[np.ndarray]:
    """[cls_idx, x1, y1, x2, y2] in input-space pixels, the layout eval.py expects."""
    out: list[np.ndarray] = []
    for k in keys:
        s = adapter.sample(k)
        if not s.boxes:
            out.append(np.zeros((0, 5), np.float32))
            continue
        rows = [[class_ids[b.cls], b.x1 * size, b.y1 * size,
                 b.x2 * size, b.y2 * size] for b in s.boxes]
        out.append(np.array(rows, np.float32))
    return out


@torch.no_grad()
def predict(model, adapter: Adapter, keys: Sequence[str], *, size: int = 480,
            device: str = "cuda", batch_size: int = 16, k: int = 100) -> list[dict]:
    model.eval()
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    model.to(dev)
    preds: list[dict] = []
    for i in range(0, len(keys), batch_size):
        chunk = keys[i:i + batch_size]
        x = batch(adapter, chunk, size).to(dev)
        score, cls, cx, cy, w, h = decode(model(x), k=k)
        score = score.cpu().numpy()
        cls = cls.cpu().numpy().astype(np.int64)
        cx, cy, w, h = (t.cpu().numpy() for t in (cx, cy, w, h))
        boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=-1)
        boxes[:, :, 0::2] = boxes[:, :, 0::2].clip(0, size)
        boxes[:, :, 1::2] = boxes[:, :, 1::2].clip(0, size)
        for j in range(boxes.shape[0]):
            preds.append({"boxes": boxes[j], "scores": score[j], "cls": cls[j]})
    return preds


@torch.no_grad()
def infer_positive_scores(model, adapter: Adapter, keys: Iterable[str], *,
                          size: int = 480, device: str = "cuda",
                          batch_size: int = 16) -> np.ndarray:
    """Image-level score = max heatmap value. Used by the image-level evaluator.

    Deliberately not the max of the decoded boxes: taking the peak straight off the
    heatmap avoids `k` truncation turning a confident single-spike response into a
    missing one.
    """
    model.eval()
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    model.to(dev)
    out: list[np.ndarray] = []
    keys = list(keys)
    for i in range(0, len(keys), batch_size):
        x = batch(adapter, keys[i:i + batch_size], size).to(dev)
        hm = torch.sigmoid(model(x)["hm"])
        out.append(hm.amax(dim=(2, 3)).max(dim=1).values.cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0, np.float32)


def load_gray(path: Path, size: int) -> np.ndarray:
    """One image to a grey array at `size x size`, keeping 16-bit depth.

    Not `Image.convert("L")`: that truncates a 16-bit radiograph to 8 bits before a
    feature that exists to measure faint contrast ever sees it. cv2 resizes the
    native dtype and INTER_AREA averages instead of skipping pixels.
    """
    with Image.open(path) as im:
        a = np.array(im)
    if a.ndim == 3:
        a = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY if a.shape[2] == 3 else cv2.COLOR_RGBA2GRAY)
    if a.shape[:2] != (size, size):
        a = cv2.resize(a, (size, size), interpolation=cv2.INTER_AREA)
    return a


def infer_patchcore_scores(model, adapter: Adapter, keys: Iterable[str], *,
                           size: int = 256) -> np.ndarray:
    """Image-level scores from a PatchCore bank - no torch, no checkpoint.

    Same shape and meaning as `infer_positive_scores`: higher is more anomalous.
    Kept as a separate function rather than a branch inside the detector path
    because the two have different artefacts: one has weights, the other has a
    bank that remembers which normal images built it.
    """
    return np.array([model.score(load_gray(adapter.path_of(k), size)) for k in keys],
                    dtype=np.float64)


def fit_patchcore(bank_cfg: dict, adapter: Adapter, keys: Iterable[str]) -> PatchCore:
    """Build a bank from normal images only, and record which ones.

    `keys` are expected to be the negatives of the calibration split. Positives are
    dropped rather than trusted to be few: a bank that quietly contains one defect
    teaches the scorer that the defect is normal, and nothing downstream can see it.
    """
    n_max = int(bank_cfg.get("max_images", 60))
    size = int(bank_cfg.get("size", 256))
    picked = [k for k in keys if adapter.sample(k).is_negative][:n_max]
    if not picked:
        raise SystemExit("PatchCore: 标定 split 里没有正常样本，建不了记忆库")
    model = PatchCore(patch=int(bank_cfg.get("patch", 5)),
                      stride=int(bank_cfg.get("stride", 4)),
                      local_avg=int(bank_cfg.get("local_avg", 31)),
                      coreset=float(bank_cfg.get("coreset", 0.01)),
                      coreset_method=str(bank_cfg.get("coreset_method", "kcenter")),
                      knn=int(bank_cfg.get("knn", 1)),
                      top_frac=float(bank_cfg.get("top_frac", 0.01)),
                      seed=int(bank_cfg.get("seed", 0)))
    model.fit([load_gray(adapter.path_of(k), size) for k in picked])
    model.provenance["keys"] = picked
    return model
