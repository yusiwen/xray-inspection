"""KolektorSDD2: flat directories of `<id>.png` plus `<id>_GT.png` masks.

Two details that are easy to get wrong and expensive to notice late:

* an image with an all-zero mask is a *negative*, and there are many; a reader
  that only iterates images with a mask file loses them and the false-alarm rate
  becomes unmeasurable.
* image sizes vary (597-665 x 184-241), so the sample has to carry its own shape.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from qif.adapters.base import IMAGE_SUFFIXES, Adapter
from qif.schema import Sample

SPLITS = ("train", "test")


class KSDD2Mask(Adapter):
    name = "ksdd2_mask"
    kind = "mask"

    def _scan(self) -> dict[str, list[str]]:
        out: dict[str, list[str]] = {}
        n_orphan = n_no_gt = 0
        for split in SPLITS:
            d = self.root / split
            if not d.is_dir():
                continue
            images = {p.stem: p for p in sorted(d.iterdir())
                      if p.suffix.lower() in IMAGE_SUFFIXES and not p.stem.endswith("_GT")}
            gts = {p.stem[:-3]: p for p in d.glob("*_GT.png")}
            n_orphan += len(set(gts) - set(images))
            keys = []
            for stem in sorted(images):
                if stem not in gts:
                    n_no_gt += 1
                    continue
                keys.append(f"{split}/{stem}")
            out[split] = keys
        self.skipped = {"images_without_mask": n_no_gt, "orphan_masks": n_orphan}
        return out

    def path_of(self, key: str) -> Path:
        split, stem = key.split("/", 1)
        d = self.root / split
        for suf in IMAGE_SUFFIXES:
            p = d / f"{stem}{suf}"
            if p.exists() and not p.stem.endswith("_GT"):
                return p
        raise FileNotFoundError(f"image for {key} not found under {d}")

    def mask_of(self, key: str) -> Path:
        split, stem = key.split("/", 1)
        return self.root / split / f"{stem}_GT.png"

    def _build(self, key: str) -> Sample:
        ref = self._image_ref(self.path_of(key))
        return Sample(key=key, image=ref, kind="mask", mask_path=self.mask_of(key),
                      meta={"split": key.split("/", 1)[0]})

    # 便捷方法，评估器与测试都用它，避免各自重写读取逻辑
    def load_mask(self, key: str) -> np.ndarray:
        m = np.asarray(Image.open(self.mask_of(key)).convert("L"))
        return m

    def is_defective(self, key: str) -> bool:
        return bool((self.load_mask(key) > 0).any())
