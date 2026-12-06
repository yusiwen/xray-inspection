"""点击式数据集：按图名匹配图片与 YOLO 标注，跳过没图的孤立 label。

实测的坑（labs/DATA.md 里也写了）：valid/labels 有 383 个 txt 但只有 382 张图，
test 有 383 个 txt 却只有 381 张图；train 里另有 3 张图在整个数据集中都找不到
对应 label。所以这里一律以 images/ 为基准枚举，labels/ 里多出来的文件直接丢
（不打乱顺序，不静默错位），图没有 label 的当纯背景图。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")
MEAN, STD = 0.5, 0.25


@dataclass
class Item:
    image: Path
    boxes: torch.Tensor  # (N, 5) = cls, x1, y1, x2, y2（原始像素）
    size: tuple[int, int] = (480, 480)  # 原始宽高，缩放时要用


def _read_label(path: Path, w: int, h: int) -> torch.Tensor:
    if not path.exists():
        return torch.zeros((0, 5), dtype=torch.float32)
    rows = []
    for line in path.read_text().strip().splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        c = int(float(parts[0]))
        cx, cy, bw, bh = (float(v) for v in parts[1:5])
        rows.append([c, (cx - bw / 2) * w, (cy - bh / 2) * h,
                     (cx + bw / 2) * w, (cy + bh / 2) * h])
    if not rows:
        return torch.zeros((0, 5), dtype=torch.float32)
    t = torch.tensor(rows, dtype=torch.float32)
    t[:, 1:].clamp_(0, max(w, h))
    return t


def scan_split(root: Path, split: str) -> list[Item]:
    """以 images/ 为基准枚举；返回按文件名排序的列表。"""
    img_dir, lab_dir = root / split / "images", root / split / "labels"
    if not img_dir.is_dir():
        raise FileNotFoundError(f"{img_dir} 不存在，先跑 fetch.py --check")
    items = []
    for p in sorted(img_dir.iterdir()):
        if p.suffix.lower() not in IMG_EXT:
            continue
        with Image.open(p) as im:
            w, h = im.size
        items.append(Item(p, _read_label(lab_dir / (p.stem + ".txt"), w, h), (w, h)))
    return items


def gt_arrays(items: list[Item], size: int) -> list[np.ndarray]:
    """真值框换算到 size×size 空间，评测和训练目标用同一套坐标。"""
    out = []
    for it in items:
        b = it.boxes.numpy().copy()
        w, h = it.size
        if (w, h) != (size, size) and len(b):
            b[:, [1, 3]] *= size / w
            b[:, [2, 4]] *= size / h
        out.append(b.astype(np.float32))
    return out


def audit(root: Path) -> dict:
    """数一遍三个 split 的图、label、孤立 label、原始像素尺寸，写进报告用。"""
    out = {}
    for split in ("train", "valid", "test"):
        img_dir, lab_dir = root / split / "images", root / split / "labels"
        imgs = {p.stem for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXT}
        labs = {p.stem for p in lab_dir.glob("*.txt")}
        sizes: dict[str, int] = {}
        for p in img_dir.iterdir():
            if p.suffix.lower() in IMG_EXT:
                with Image.open(p) as im:
                    key = f"{im.size[0]}x{im.size[1]}"
                sizes[key] = sizes.get(key, 0) + 1
        out[split] = {
            "images": len(imgs),
            "labels": len(labs),
            "orphan_labels": sorted(labs - imgs),
            "images_without_label": sorted(imgs - labs),
            "native_sizes": dict(sorted(sizes.items(), key=lambda kv: -kv[1])),
        }
    return out


# ---------------------------------------------------------------- 目标构造

def gaussian_radius(h: float, w: float, min_overlap: float = 0.7) -> int:
    """CenterNet 的半径公式：让两个同框偏移一个半径后 IoU 仍不低于 min_overlap。"""
    a1, b1, c1 = 1, h + w, w * h * (1 - min_overlap) / (1 + min_overlap)
    r1 = (b1 - math.sqrt(max(b1**2 - 4 * a1 * c1, 0))) / 2
    a2, b2, c2 = 4, 2 * (h + w), (1 - min_overlap) * w * h
    r2 = (b2 - math.sqrt(max(b2**2 - 4 * a2 * c2, 0))) / 2
    a3, b3, c3 = 4 * min_overlap, -2 * min_overlap * (h + w), (min_overlap - 1) * w * h
    r3 = (b3 + math.sqrt(max(b3**2 - 4 * a3 * c3, 0))) / 2
    return max(0, int(min(r1, r2, r3)))


def _draw_gaussian(hm: np.ndarray, cx: int, cy: int, r: int) -> None:
    d = 2 * r + 1
    sigma = d / 6.0
    yy, xx = np.ogrid[-r:r + 1, -r:r + 1]
    g = np.exp(-(xx * xx + yy * yy) / (2 * sigma * sigma))
    h, w = hm.shape
    x0, x1 = max(cx - r, 0), min(cx + r + 1, w)
    y0, y1 = max(cy - r, 0), min(cy + r + 1, h)
    if x0 >= x1 or y0 >= y1:
        return
    sub = hm[y0:y1, x0:x1]
    np.maximum(sub, g[y0 - (cy - r):y1 - (cy - r), x0 - (cx - r):x1 - (cx - r)], out=sub)


def build_targets(boxes: torch.Tensor, num_classes: int, out_h: int, out_w: int,
                  stride: int) -> dict[str, torch.Tensor]:
    hm = np.zeros((num_classes, out_h, out_w), dtype=np.float32)
    ind = np.zeros((out_h, out_w), dtype=np.float32)
    wh = np.zeros((2, out_h, out_w), dtype=np.float32)
    off = np.zeros((2, out_h, out_w), dtype=np.float32)
    for c, x1, y1, x2, y2 in boxes.tolist():
        fw, fh = (x2 - x1) / stride, (y2 - y1) / stride
        if fw < 1 or fh < 1:
            continue
        cx, cy = (x1 + x2) / 2 / stride, (y1 + y2) / 2 / stride
        ix, iy = int(cx), int(cy)
        if not (0 <= ix < out_w and 0 <= iy < out_h):
            continue
        r = gaussian_radius(fh, fw)
        _draw_gaussian(hm[int(c)], ix, iy, r)
        ind[iy, ix] = 1.0
        wh[0, iy, ix], wh[1, iy, ix] = fw, fh
        off[0, iy, ix], off[1, iy, ix] = cx - ix, cy - iy
    return {
        "hm": torch.from_numpy(hm),
        "ind": torch.from_numpy(ind),
        "wh": torch.from_numpy(wh),
        "off": torch.from_numpy(off),
    }


# ---------------------------------------------------------------- Dataset

class TireDet(Dataset):
    """train 模式做增广并直接给训练目标；eval 模式不加增广，返回真值框。"""

    def __init__(self, items: list[Item], num_classes: int = 4, size: int = 480,
                 stride: int = 4, train: bool = False, seed: int = 0):
        self.items = items
        self.num_classes = num_classes
        self.size = size
        self.stride = stride
        self.train = train
        self.seed = seed   # 增广流的基种子；多 seed 实验靠它区分
        self.epoch = 0

    def __len__(self) -> int:
        return len(self.items)

    def _load(self, it: Item) -> tuple[np.ndarray, np.ndarray]:
        """统一缩放到 size×size。原始数据混着 256×256 和 480×480 两种尺寸，
        坐标一律换算到 480 空间，报告的 px 都是 480 空间里的 px。"""
        boxes = it.boxes.numpy().copy()
        with Image.open(it.image) as im:
            w, h = im.size
            im = im.convert("RGB")
            if (w, h) != (self.size, self.size):
                im = im.resize((self.size, self.size), Image.Resampling.BILINEAR)
                if len(boxes):
                    boxes[:, [1, 3]] *= self.size / w
                    boxes[:, [2, 4]] *= self.size / h
            arr = np.asarray(im, dtype=np.float32) / 255.0
        return arr, boxes

    def _augment(self, arr: np.ndarray, boxes: np.ndarray, rng: np.random.Generator):
        h, w = arr.shape[:2]
        s = self.size
        # 随机尺度 + 裁剪/补边：缺陷尺寸跨度大（12–410 px），缩放是最有效的正则
        scale = float(rng.uniform(0.85, 1.15))
        nw = max(8, int(round(w * scale)))
        arr = np.asarray(Image.fromarray((arr * 255).astype(np.uint8)).resize((nw, nw)),
                         dtype=np.float32) / 255.0
        boxes = boxes.copy()
        if len(boxes):
            boxes[:, 1:] *= scale
        if nw >= s:
            ox = int(rng.integers(0, nw - s + 1))
            oy = int(rng.integers(0, nw - s + 1))
            arr = arr[oy:oy + s, ox:ox + s]
            boxes[:, [1, 3]] -= ox
            boxes[:, [2, 4]] -= oy
        else:
            pad = np.zeros((s, s, 3), dtype=np.float32)
            ox = (s - nw) // 2
            oy = (s - nw) // 2
            pad[oy:oy + nw, ox:ox + nw] = arr
            arr = pad
            boxes[:, [1, 3]] += ox
            boxes[:, [2, 4]] += oy
        if len(boxes):
            boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, s)
            boxes[:, [2, 4]] = boxes[:, [2, 4]].clip(0, s)
            keep = (boxes[:, 3] - boxes[:, 1] >= 4) & (boxes[:, 4] - boxes[:, 2] >= 4)
            boxes = boxes[keep]
        if rng.random() < 0.5:
            arr = arr[:, ::-1]
            if len(boxes):
                x1 = boxes[:, 1].copy()
                boxes[:, 1] = s - boxes[:, 3]
                boxes[:, 3] = s - x1
        # 亮度/对比度抖动，幅值小：X 光片的灰度本身就有检出不敏感的业务含义
        a = float(rng.uniform(0.9, 1.1))
        b = float(rng.uniform(-0.05, 0.05))
        arr = np.clip(arr * a + b, 0.0, 1.0)
        return arr, boxes

    def __getitem__(self, i: int):
        it = self.items[i]
        arr, boxes = self._load(it)
        if self.train:
            rng = np.random.default_rng(self.seed + self.epoch * 100003 + i * 7919)
            arr, boxes = self._augment(arr, boxes, rng)
        x = torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1)))
        x = (x - MEAN) / STD
        out = {"image": x, "index": i}
        if self.train:
            t = build_targets(torch.from_numpy(boxes), self.num_classes,
                              self.size // self.stride, self.size // self.stride, self.stride)
            out.update(t)
        else:
            out["boxes"] = torch.from_numpy(boxes)
        return out


def collate_train(batch):
    out = {k: torch.stack([b[k] for b in batch]) for k in
           ("image", "hm", "ind", "wh", "off")}
    out["index"] = [b["index"] for b in batch]
    return out


def collate_eval(batch):
    return {
        "image": torch.stack([b["image"] for b in batch]),
        "boxes": [b["boxes"] for b in batch],
        "index": [b["index"] for b in batch],
    }


def size_bucket(side: float) -> str:
    if side < 32:
        return "<32"
    if side < 64:
        return "32-64"
    return ">=64"
