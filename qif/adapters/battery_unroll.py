"""18650 jelly-roll slices: unrolled X-ray CT, one line per winding.

Why this dataset is in the framework at all: it is the only public set this
project found where a `measure` item has a physical scale and a per-instance
label at the same time. Tyre boxes answer "where is the defect"; KSDD2 masks
answer "which pixels"; the weld folders answer "is this part acceptable". None of
them answers "how many, how far apart, how long" - the question a gauge answers.

Read from the dataset, not assumed (README.md in the package):

* rows are angles, 1024 rows over 360 degrees, and the last row continues into
  the first;
* columns are radii, column 0 is the cell centre, one column is nominally
  8.89 um - the crop differs per slice, which moves the step to 8.83-8.98 um on
  the labelled slices, so `um_per_col` carries that 1 % as a stated uncertainty
  rather than a precision claim;
* the label marks the anode's copper current collector, one band a few pixels
  wide per winding, and 59 of the 375 labels are identical to their network
  draft, so the labels are network-assisted - `pixels_changed` is carried into
  `meta` instead of being hidden.

The splits are the article's, not invented here: training 48, validation 12,
test 160, additional_test 155 slices, with `group` recording why a slice was
chosen. Cell identity is kept in `meta` so an evaluation can be reported per cell
type instead of pooling four chemistries into one number.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from PIL import Image

from qif.adapters.base import Adapter
from qif.schema import Sample

# 数据集自己的 set 名 -> 框架里的 split 名；顺序保留，便于报告按集合列出
SPLIT_ALIASES = {
    "training": "train",
    "validation": "valid",
    "test": "test",
    "additional_test": "additional_test",
}
UM_PER_COL = 8.89          # README：标称值
UM_PER_COL_RANGE = (8.83, 8.98)   # README：按切片的裁剪差异，约 1 %


class BatteryUnroll(Adapter):
    name = "battery_unroll"
    kind = "mask"

    def _scan(self) -> dict[str, list[str]]:
        csv_path = self.root / "slices.csv"
        if not csv_path.exists():
            raise FileNotFoundError(f"{csv_path} 不存在：这是 dataset 的索引，不是可选项")
        out: dict[str, list[str]] = {}
        n_missing_label = n_missing_image = n_unknown_set = 0
        seen: set[str] = set()
        with open(csv_path, newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                split = SPLIT_ALIASES.get(row["set"])
                if split is None:
                    n_unknown_set += 1
                    continue
                if not (self.root / row["image_file"]).exists():
                    n_missing_image += 1
                    continue
                if not (self.root / row["label_file"]).exists():
                    n_missing_label += 1
                    continue
                key = row["slice_id"]
                if key in seen:          # 一个 key 对应一张切片；重复说明索引坏了
                    raise ValueError(f"slices.csv: slice_id {key!r} 出现两次")
                seen.add(key)
                out.setdefault(split, []).append(key)
        self.skipped = {
            "missing_image": n_missing_image,
            "missing_label": n_missing_label,
            "unknown_set": n_unknown_set,
        }
        self._rows = {r["slice_id"]: r for r in csv.DictReader(
            open(csv_path, newline="", encoding="utf-8"))}
        return out

    def row_of(self, key: str) -> dict:
        if not hasattr(self, "_rows"):
            self.splits()
        return self._rows[key]

    def image_path(self, key: str) -> Path:
        return self.root / self.row_of(key)["image_file"]

    def path_of(self, key: str) -> Path:      # base 的抽象方法：manifest 与测试用它
        return self.image_path(key)

    def label_path(self, key: str) -> Path:
        return self.root / self.row_of(key)["label_file"]

    def load_image(self, key: str) -> np.ndarray:
        return np.asarray(Image.open(self.image_path(key)).convert("L"))

    def load_label(self, key: str) -> np.ndarray:
        return np.asarray(Image.open(self.label_path(key)).convert("L"))

    @property
    def um_per_col(self) -> float:
        return UM_PER_COL

    def _build(self, key: str) -> Sample:
        r = self.row_of(key)
        return Sample(
            key=key,
            image=self._image_ref(self.image_path(key)),
            kind="mask",
            mask_path=self.label_path(key),
            meta={
                "split": SPLIT_ALIASES[r["set"]],
                "cell_type": r["cell_type"],
                "cell": r["cell"],
                "z": int(r["z"]),
                "group": r["group"],
                "um_per_col": UM_PER_COL,
                # 标签不是独立真值：参考标签由网络草稿经标注员修正、专家批准，
                # 这个数字就是两者相差的像素数（中位 23，最大 6,500，59 张未改）
                "pixels_changed": int(r["pixels_changed"]),
                "label_sha256": r["label_sha256"],
                "image_sha256": r["image_sha256"],
            },
        )
