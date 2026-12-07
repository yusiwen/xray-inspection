"""The one representation every dataset has to fit into.

Three label regimes live in this project and they are not going away: the tyre
set has YOLO boxes, the weld set has only an image-level verdict, KSDD2 has pixel
masks. A framework that picks one of them and makes the others fake it will be
wrong for two thirds of the data, so all three are first class here.

Two rules that look fussy and are not:

1. Coordinates are normalised to [0, 1]. Adapters convert from pixels once, at
   the boundary. Everything downstream - augmentation, tiling, evaluation -
   then never has to ask "is this in original pixels, resized pixels, or feature
   map cells?", which is the bug this project has already paid for once.
2. Classes are strings. Integer ids exist only inside an evaluator, derived from
   the taxonomy. `CLASS_NAMES = {0: ...}` hardcoded in a training script is the
   single least portable thing in `labs/`.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

KIND = Literal["boxes", "mask", "image_level"]
KINDS: tuple[str, ...] = ("boxes", "mask", "image_level")

EPS = 1e-9


class SchemaError(ValueError):
    """Base class for anything wrong with a sample."""


class BadBox(SchemaError):
    """A box is outside the image or degenerate."""


class MixedLabelKind(SchemaError):
    """A sample claims one label kind but carries another kind's payload."""


class BadImage(SchemaError):
    """Image reference is unusable (missing file, non-positive size)."""


def file_sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


@dataclass(frozen=True)
class ImageRef:
    """Where an image is and what shape it is.

    `width/height` are the *original* pixel dimensions. They must match the file
    on disk; the adapter contract test checks it, because this project has
    already been bitten by images whose recorded size was another sample's
    (256x256 mixed with 480x480 in the same split).
    """

    path: Path
    width: int
    height: int
    sha256: str = ""

    def __post_init__(self) -> None:
        if self.width <= 0 or self.height <= 0:
            raise BadImage(f"non-positive size {self.width}x{self.height} for {self.path}")

    @property
    def aspect(self) -> float:
        return self.width / self.height


@dataclass(frozen=True)
class Box:
    """Normalised xyxy, class as a string."""

    x1: float
    y1: float
    x2: float
    y2: float
    cls: str

    def __post_init__(self) -> None:
        if not self.cls:
            raise BadBox("class name is empty")
        vals = (self.x1, self.y1, self.x2, self.y2)
        if any(v != v for v in vals):  # NaN
            raise BadBox(f"NaN coordinate in {vals}")
        if min(vals) < -EPS or max(vals) > 1 + EPS:
            raise BadBox(f"box outside unit square: {vals}")
        if self.x2 - self.x1 <= EPS or self.y2 - self.y1 <= EPS:
            raise BadBox(f"degenerate box: {vals}")

    @property
    def area(self) -> float:
        return (self.x2 - self.x1) * (self.y2 - self.y1)

    def to_pixels(self, width: int, height: int) -> tuple[float, float, float, float]:
        return (self.x1 * width, self.y1 * height, self.x2 * width, self.y2 * height)

    @classmethod
    def from_pixels(cls, x1: float, y1: float, x2: float, y2: float, name: str,
                    width: int, height: int) -> "Box":
        # 参数不能也叫 cls：会遮住 classmethod 的第一个参数，Python 里直接报重复声明
        return cls(x1 / width, y1 / height, x2 / width, y2 / height, name)


@dataclass(frozen=True)
class Sample:
    """One image plus whatever labels it has.

    Invariants enforced here rather than by convention:
      * `boxes` only for kind='boxes' (an empty tuple is legal: a negative image)
      * `mask_path` only for kind='mask', and it must be set
      * `label` only for kind='image_level'; None means "no defect"
    """

    key: str
    image: ImageRef
    kind: KIND
    boxes: tuple[Box, ...] = ()
    mask_path: Path | None = None
    label: str | None = None
    meta: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.key:
            raise SchemaError("sample key is empty")
        if self.kind not in KINDS:
            raise SchemaError(f"unknown kind {self.kind!r}")
        if self.kind == "boxes":
            if self.mask_path is not None or self.label is not None:
                raise MixedLabelKind(
                    f"{self.key}: kind='boxes' cannot carry mask_path/label")
        elif self.kind == "mask":
            if self.mask_path is None:
                raise MixedLabelKind(f"{self.key}: kind='mask' needs mask_path")
            if self.boxes or self.label is not None:
                raise MixedLabelKind(f"{self.key}: kind='mask' cannot carry boxes/label")
        else:  # image_level
            if self.boxes or self.mask_path is not None:
                raise MixedLabelKind(
                    f"{self.key}: kind='image_level' cannot carry boxes/mask_path")

    @property
    def is_negative(self) -> bool:
        """True when the sample carries no evidence of a defect."""
        if self.kind == "boxes":
            return len(self.boxes) == 0
        if self.kind == "image_level":
            return self.label is None
        return False  # a mask sample's positivity lives in the mask itself

    @property
    def classes(self) -> frozenset[str]:
        return frozenset(b.cls for b in self.boxes)

    def check_classes(self, allowed: frozenset[str]) -> None:
        """Fail loudly on a class the taxonomy does not know.

        Silently mapping unknown classes to a catch-all bucket is how a
        mis-wired label file survives all the way to a production report.
        """
        unknown = self.classes - allowed
        if unknown:
            raise SchemaError(f"{self.key}: classes not in taxonomy: {sorted(unknown)}")
        if self.kind == "image_level" and self.label is not None and self.label not in allowed:
            raise SchemaError(f"{self.key}: label {self.label!r} not in taxonomy")
