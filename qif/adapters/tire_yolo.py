"""Tyre X-ray set (Zenodo 11375446): YOLO txt boxes, one box per image.

Three pieces of dirt this adapter owns, all recorded in `skipped` instead of
being quietly absorbed:

* 4 images (3 train, 1 valid) have no label file. In a set where every image is
  supposed to be defective, a missing label most likely means a lost annotation,
  not a healthy tyre - so by default those images are dropped, not treated as
  negatives. `drop_unlabelled=False` reproduces what `labs/10` did (empty box
  list => negative) and exists only so the regression gate can reproduce those
  numbers exactly; it is the wrong default for production.
* 7 label files have no image (3 train, 2 valid, 2 test). Counting `zip(images,
  labels)` would silently pair the wrong files.
* images come in two sizes (256 and 480). Each sample records its own, and the
  contract test compares it against PIL.
"""

from __future__ import annotations

from pathlib import Path

from qif.adapters.base import IMAGE_SUFFIXES, Adapter
from qif.schema import Box, Sample

SPLITS = ("train", "valid", "test")


class TireYolo(Adapter):
    name = "tire_yolo"
    kind = "boxes"

    def __init__(self, root, tax, drop_unlabelled: bool = True) -> None:
        self.drop_unlabelled = drop_unlabelled
        self.clamped = 0
        self.degenerate = 0
        super().__init__(root, tax)

    def _scan(self) -> dict[str, list[str]]:
        out: dict[str, list[str]] = {}
        n_no_label = n_orphan = n_empty = 0
        for split in SPLITS:
            idir = self.root / split / "images"
            ldir = self.root / split / "labels"
            if not idir.is_dir():
                continue
            imgs = {p.stem: p for p in sorted(idir.iterdir()) if p.suffix.lower() in IMAGE_SUFFIXES}
            labs = {p.stem: p for p in sorted(ldir.glob("*.txt"))} if ldir.is_dir() else {}
            n_orphan += len(set(labs) - set(imgs))
            keys = []
            for stem in sorted(imgs):
                if stem not in labs:
                    n_no_label += 1
                    if self.drop_unlabelled:
                        continue
                if stem in labs and labs[stem].stat().st_size == 0:
                    n_empty += 1
                keys.append(f"{split}/{stem}")
            out[split] = keys
        self.skipped = {
            "images_without_label": n_no_label if self.drop_unlabelled else 0,
            "images_without_label_seen": n_no_label,
            "orphan_labels": n_orphan,
            "empty_label_files": n_empty,
        }
        return out

    def manifest(self, hash_files: bool = True) -> dict:
        m = super().manifest(hash_files=hash_files)
        m["skipped"]["boxes_clamped_to_image"] = self.clamped
        m["skipped"]["boxes_dropped_degenerate"] = self.degenerate
        return m

    def path_of(self, key: str) -> Path:
        split, stem = key.split("/", 1)
        idir = self.root / split / "images"
        for suf in IMAGE_SUFFIXES:
            p = idir / f"{stem}{suf}"
            if p.exists():
                return p
        raise FileNotFoundError(f"image for {key} not found under {idir}")

    def _build(self, key: str) -> Sample:
        split, stem = key.split("/", 1)
        img = self.path_of(key)
        ref = self._image_ref(img)
        lab = self.root / split / "labels" / f"{stem}.txt"
        boxes: list[Box] = []
        if not lab.exists():   # 仅 drop_unlabelled=False 时走到这里
            return Sample(key=key, image=ref, kind="boxes", boxes=(),
                          meta={"split": split, "size": [ref.width, ref.height],
                                "missing_label": True})
        for ln, line in enumerate(lab.read_text(encoding="utf-8").splitlines(), 1):
            parts = line.split()
            if not parts:
                continue
            if len(parts) != 5:
                raise ValueError(f"{lab}:{ln}: expected 5 fields, got {len(parts)}")
            idx = int(parts[0])
            cx, cy, bw, bh = (float(v) for v in parts[1:])
            cls = self.tax.resolve_id(idx)
            x1, y1 = cx - bw / 2, cy - bh / 2
            x2, y2 = cx + bw / 2, cy + bh / 2
            # 标注会轻微越界（实测有 x1 = -0.0002 的框）。裁剪到图像内并记账，
            # 别让它变成一条看不见的脏数据：不裁剪就抛 BadBox，整份数据集跑不起来；
            # 静默裁剪则没人知道边界上有多少框被改过。
            if min(x1, y1, x2, y2) < 0 or max(x1, y1, x2, y2) > 1:
                self.clamped += 1
                x1, y1 = max(0.0, x1), max(0.0, y1)
                x2, y2 = min(1.0, x2), min(1.0, y2)
                if x2 - x1 <= 1e-9 or y2 - y1 <= 1e-9:
                    self.degenerate += 1
                    continue
            boxes.append(Box(x1, y1, x2, y2, cls))
        return Sample(key=key, image=ref, kind="boxes", boxes=tuple(boxes),
                      meta={"split": split, "size": [ref.width, ref.height]})
