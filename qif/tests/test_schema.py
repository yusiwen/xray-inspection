"""Tests for the sample schema.

Three cases carry the contract: a well-formed sample of each kind, a sample that
mixes kinds (must raise), and a degenerate box (must raise). Everything else here
guards conversions that the adapters rely on.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from qif.schema import (
    BadBox,
    BadImage,
    Box,
    ImageRef,
    MixedLabelKind,
    Sample,
    SchemaError,
)


def ref(w: int = 480, h: int = 480) -> ImageRef:
    return ImageRef(path=Path("x.png"), width=w, height=h, sha256="0" * 64)


def test_three_kinds_construct() -> None:
    boxes = Sample("train/1", ref(), "boxes",
                   boxes=(Box(0.1, 0.1, 0.2, 0.2, "impurity"),))
    mask = Sample("test/2", ref(), "mask", mask_path=Path("2_GT.png"))
    level = Sample("Difetto1/3", ref(), "image_level", label="LP")
    normal = Sample("NoDifetto/4", ref(), "image_level", label=None)

    assert boxes.classes == {"impurity"}
    assert not boxes.is_negative
    assert normal.is_negative
    assert mask.is_negative is False, "mask positivity lives in the mask, not the sample"


@pytest.mark.parametrize("kwargs", [
    dict(kind="boxes", mask_path=Path("m.png")),
    dict(kind="boxes", label="LP"),
    dict(kind="mask"),
    dict(kind="mask", mask_path=Path("m.png"), boxes=(Box(0, 0, 1, 1, "x"),)),
    dict(kind="image_level", boxes=(Box(0, 0, 1, 1, "x"),)),
    dict(kind="image_level", mask_path=Path("m.png")),
])
def test_mixed_kinds_raise(kwargs) -> None:
    with pytest.raises(MixedLabelKind):
        Sample("k", ref(), **kwargs)


@pytest.mark.parametrize("box", [
    (0.2, 0.2, 0.1, 0.3, "x"),      # x2 < x1
    (0.1, 0.1, 0.1, 0.2, "x"),      # zero width
    (-0.1, 0.1, 0.2, 0.2, "x"),     # outside unit square
    (0.1, 0.1, 1.2, 0.2, "x"),
    (0.1, 0.1, 0.2, 0.2, ""),       # no class name
])
def test_bad_boxes_raise(box) -> None:
    with pytest.raises(BadBox):
        Box(*box)


def test_nan_raises() -> None:
    with pytest.raises(BadBox):
        Box(0.1, 0.1, float("nan"), 0.2, "x")


def test_bad_image_size_raises() -> None:
    with pytest.raises(BadImage):
        ImageRef(path=Path("x.png"), width=0, height=10)


def test_pixel_roundtrip() -> None:
    """Adapters convert once; the roundtrip must be exact enough to be invisible."""
    w, h = 640, 200
    b = Box.from_pixels(64.0, 20.0, 320.0, 100.0, "LP", w, h)
    assert b.to_pixels(w, h) == pytest.approx((64.0, 20.0, 320.0, 100.0))


def test_unknown_class_rejected() -> None:
    s = Sample("train/1", ref(), "boxes", boxes=(Box(0.1, 0.1, 0.2, 0.2, "typo"),))
    with pytest.raises(SchemaError):
        s.check_classes(frozenset({"impurity"}))
    s2 = Sample("d/1", ref(), "image_level", label="LP")
    with pytest.raises(SchemaError):
        s2.check_classes(frozenset({"PO"}))


def test_empty_key_rejected() -> None:
    with pytest.raises(SchemaError):
        Sample("", ref(), "image_level", label=None)
