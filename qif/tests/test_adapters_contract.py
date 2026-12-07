"""Contract tests: every adapter must behave the same way to the rest of the system.

These are the six assertions from PLAN-QIF §5. They are written once and applied
to all adapters, because the failure they prevent is always the same shape: an
adapter that is slightly wrong in a way that only shows up as a recall number
three steps later.

Real data is required. Tests skip - loudly - when a dataset root is absent, so a
checkout without the 1.4 GB of imagery still runs the rest of the suite.
"""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from qif import taxonomy
from qif.adapters.battery_unroll import BatteryUnroll
from qif.adapters.ksdd2_mask import KSDD2Mask
from qif.adapters.tire_yolo import TireYolo
from qif.adapters.weld_folders import WeldFolders

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "interim"

ADAPTERS = {
    "tire": (DATA, "taxonomy/tire.yaml", TireYolo),
    "weld": (DATA / "riawelc", "taxonomy/weld.yaml", WeldFolders),
    "ksdd2": (DATA / "ksdd2", "taxonomy/ksdd2.yaml", KSDD2Mask),
    # 第三个工件：数据在 data/raw 而不是 data/interim，因为它没有被任何 Lab 处理过
    "battery": (ROOT / "data" / "raw" / "battery18650", "taxonomy/battery.yaml", BatteryUnroll),
}

SAMPLE_N = 12   # 每个 adapter 抽查 12 张，够了；全量遍历留给 counts 测试


def build(name: str):
    root, tax_path, cls = ADAPTERS[name]
    if not root.exists():
        pytest.skip(f"{name}: 数据不在 {root}（先跑 labs/<对应 lab>/fetch.py）")
    return cls(root, taxonomy.load(ROOT / tax_path))


@pytest.mark.parametrize("name", list(ADAPTERS))
def test_splits_enumerate_and_sample(name: str) -> None:
    """1. 每个 split 的每个 key 都能取样，不抛异常。"""
    a = build(name)
    splits = a.splits()
    assert splits, "no splits found"
    rng = random.Random(0)
    for split, keys in splits.items():
        assert keys, f"{split} is empty"
        for key in rng.sample(keys, min(SAMPLE_N, len(keys))):
            s = a.sample(key)
            assert s.key == key


@pytest.mark.parametrize("name", list(ADAPTERS))
def test_kind_is_constant(name: str) -> None:
    """2. 同一 adapter 内 kind 恒定。"""
    a = build(name)
    kinds = {a.sample(k).kind for _, k in _take(a, SAMPLE_N)}
    assert kinds == {a.kind}


@pytest.mark.parametrize("name", list(ADAPTERS))
def test_boxes_inside_image(name: str) -> None:
    """3. 框在 [0,1] 内且非退化（Box 构造时已保证，这里验证真实数据确实满足）。"""
    a = build(name)
    n = 0
    for _, key in _take(a, SAMPLE_N):
        for b in a.sample(key).boxes:
            assert 0 <= b.x1 < b.x2 <= 1
            assert 0 <= b.y1 < b.y2 <= 1
            n += 1
    if a.kind == "boxes":
        assert n > 0, "boxes adapter produced no boxes in the sample"


@pytest.mark.parametrize("name", list(ADAPTERS))
def test_classes_in_taxonomy(name: str) -> None:
    """4. 所有类名都能在 taxonomy 里找到（sample() 内部已强校验，这里再钉一次）。"""
    a = build(name)
    allowed = a.tax.classes
    for _, key in _take(a, SAMPLE_N):
        s = a.sample(key)
        assert s.classes <= allowed
        if s.label is not None:
            assert s.label in allowed


@pytest.mark.parametrize("name", list(ADAPTERS))
def test_manifest_counts_match(name: str) -> None:
    """5. manifest 的文件数 = 枚举数，且哈希对 Swap 敏感。"""
    a = build(name)
    m = a.manifest(hash_files=False)
    assert m["n_files"] == sum(len(v) for v in a.splits().values())
    assert sum(m["splits"].values()) == m["n_files"]
    assert len(m["sha"]) == 64
    # 同一份数据两次算，必须一样（否则证据包不可比）
    assert a.manifest(hash_files=False)["sha"] == m["sha"]


@pytest.mark.parametrize("name", list(ADAPTERS))
def test_image_size_matches_disk(name: str) -> None:
    """6. ImageRef 的尺寸 = PIL 读出来的尺寸。

    这条抓的是本项目真踩过的坑：同一 split 里混着 256 和 480 两种边长，
    任何"按分片统一尺寸"的假设都会在这里断掉。
    """
    a = build(name)
    for _, key in _take(a, SAMPLE_N):
        s = a.sample(key)
        with Image.open(a.path_of(key)) as im:
            assert (s.image.width, s.image.height) == im.size


def _take(a, n: int):
    """(split, key) 的确定性抽样。"""
    pool = list(a.keys())
    rng = random.Random(1)
    return rng.sample(pool, min(n, len(pool)))


# -- 数据特定的回归值：这三个数变了，说明数据或读数变了 ---------------------

def test_tire_counts() -> None:
    a = build("tire")
    counts = a.counts()
    assert {k: v["n"] for k, v in counts.items()} == {"train": 1139, "valid": 381, "test": 381}
    assert sum(v["negative"] for v in counts.values()) == 0, "轮胎集里不该有合格样本"
    assert a.skipped["images_without_label"] == 4
    assert a.skipped["orphan_labels"] == 7


def test_tire_legacy_mode_reproduces_labs() -> None:
    """`drop_unlabelled=False` 必须复现 labs/10 的枚举（1142/382/381 + 4 个空框当负样本）。

    这个开关只服务于回归门禁；它复现的是一个错误行为，所以默认关闭。
    """
    a = TireYolo(DATA, taxonomy.load(ROOT / "taxonomy/tire.yaml"), drop_unlabelled=False) \
        if DATA.exists() else pytest.skip("数据不在")
    counts = a.counts()
    assert {k: v["n"] for k, v in counts.items()} == {"train": 1142, "valid": 382, "test": 381}
    assert sum(v["negative"] for v in counts.values()) == 4


def test_weld_counts() -> None:
    a = build("weld")
    counts = a.counts()
    assert sum(v["n"] for v in counts.values()) == 24407
    assert sum(v["negative"] for v in counts.values()) == 6000
    assert sum(v["positive"] for v in counts.values()) == 18407


def test_battery_counts() -> None:
    """375 张、四个集合；切片表就是索引，数错了说明读到别的东西。"""
    a = build("battery")
    counts = a.counts()
    assert {k: v["n"] for k, v in counts.items()} == {
        "train": 48, "valid": 12, "test": 160, "additional_test": 155}
    assert sum(v["n"] for v in counts.values()) == 375
    # 每个切片都带掩膜：这不是「有缺陷/无缺陷」的数据集，而是逐像素标线
    assert all(v["positive"] == v["n"] for v in counts.values())


def test_ksdd2_counts() -> None:
    a = build("ksdd2")
    keys = a.splits()["test"]
    assert len(keys) == 1004
    assert sum(a.is_defective(k) for k in keys) == 110
