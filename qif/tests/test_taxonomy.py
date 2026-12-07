"""Taxonomy loading: three real files, and the mistakes that must not pass.

The typo cases matter more than the happy path: a misspelled key silently
defaulting to something reasonable is how a taxonomy ends up disagreeing with
the dataset for a month.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from qif import taxonomy

ROOT = Path(__file__).resolve().parents[2]


def test_three_real_taxonomies_load() -> None:
    tire = taxonomy.load(ROOT / "taxonomy/tire.yaml")
    weld = taxonomy.load(ROOT / "taxonomy/weld.yaml")
    ksdd2 = taxonomy.load(ROOT / "taxonomy/ksdd2.yaml")

    assert tire.domain == "tire"
    assert tire.classes == {"open", "cords_defects", "impurity", "belt_cuobian",
                            "cord_angle", "missing_layer"}
    assert tire.resolve_id(0) == "open"
    assert tire.item_of("impurity").type == "box"

    # 焊缝：类型是「找东西」，粒度却只到图像级 —— 这两件事必须能同时成立
    assert weld.item_of("difetto1").type == "box"
    assert weld.item_of("difetto1").label_granularity == "image"
    assert weld.item_of("difetto1").kind == "image_level"

    assert ksdd2.item_of("surface_defect").kind == "mask"
    tire.check_kind("boxes")
    weld.check_kind("image_level")
    ksdd2.check_kind("mask")

    # 同一个域里两种粒度共存：A 类有框、C 类只有图像级判定
    assert tire.item_of("impurity").kind == "boxes"
    assert tire.item_of("missing_layer").kind == "image_level"
    tire.check_class_kind("impurity", "boxes")
    with pytest.raises(taxonomy.TaxonomyError):
        tire.check_class_kind("missing_layer", "boxes")


def test_kind_mismatch_raises() -> None:
    weld = taxonomy.load(ROOT / "taxonomy/weld.yaml")
    with pytest.raises(taxonomy.TaxonomyError):
        weld.check_kind("boxes")   # 焊缝 adapter 产出 image_level，不是 boxes


def test_unknown_class_raises() -> None:
    tire = taxonomy.load(ROOT / "taxonomy/tire.yaml")
    with pytest.raises(taxonomy.TaxonomyError):
        tire.item_of("nope")


def _write(tmp_path: Path, body: str) -> Path:
    p = tmp_path / "t.yaml"
    p.write_text(body, encoding="utf-8")
    return p


@pytest.mark.parametrize("body", [
    "domain: d\nitems: {}\n",                                              # 没有 items
    "items: {a: {type: box, classes: [x], metrics: [m]}}\n",                # 没有 domain
    "domain: d\nitems: {a: {type: find, classes: [x], metrics: [m]}}\n",    # type 非法
    "domain: d\nitems: {a: {type: box, classes: [], metrics: [m]}}\n",      # 空 classes
    "domain: d\nitems: {a: {type: box, classes: [x], metrics: [m], typo: 1}}\n",  # 未知键
    "domain: d\nitems: {a: {type: box, classes: [x], metrics: [m]},\n"
    "                b: {type: box, classes: [x], metrics: [m]}}\n",       # 类名重复
    "domain: d\nitems: {a: {type: box, classes: [x], metrics: [m]}}\nid_map: {0: y}\n",  # id_map 指向未声明类
])
def test_bad_taxonomies_raise(tmp_path: Path, body: str) -> None:
    with pytest.raises(taxonomy.TaxonomyError):
        taxonomy.load(_write(tmp_path, body))
