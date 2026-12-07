"""Measure-task tests: the geometry has to be right before the detector matters.

These check the parts that can be checked without data - counting from a mask,
period estimation from peaks, the weaker-of-a-pair rule, the band filter - plus
the two things that only real slices can settle: the adapter's contract and the
numbers this detector actually produces.

The synthetic cases are drawn, not photographed, so a failure says "the arithmetic
broke", not "the dataset moved".
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from qif import acceptance, taxonomy
from qif.adapters.battery_unroll import BatteryUnroll
from qif.evaluate import measure as M

ROOT = Path(__file__).resolve().parents[2]
BATTERY = ROOT / "data" / "raw" / "battery18650"


def draw_lines(shape: tuple[int, int], cols: list[int], width: int = 5) -> np.ndarray:
    """竖线掩膜：角度轴上是连通的，和真实标签同构。"""
    m = np.zeros(shape, np.uint8)
    for c in cols:
        m[:, max(0, c - width // 2): c + width // 2 + 1] = 255
    return m


def draw_profile(pairs: list[tuple[int, float]], size: int = 1024,
                 sigma: float = 2.0) -> np.ndarray:
    """按 (列, 高度) 画高斯脊，用来测「成对脊里选哪一条」。"""
    x = np.arange(size, dtype=np.float32)
    p = np.zeros(size, np.float32)
    for c, h in pairs:
        p += h * np.exp(-0.5 * ((x - c) / sigma) ** 2)
    return p


# ------------------------------------------------------------------ reference side

def test_count_and_radii_from_mask() -> None:
    cols = [200, 240, 280, 320]
    mask = draw_lines((1024, 1024), cols, width=5)
    assert M.count_windings(mask) == 4

    radii = M.winding_radii(mask, um_per_col=10.0)
    assert radii.shape == (4,)
    np.testing.assert_allclose(radii, np.asarray(cols, float) * 10.0, atol=1e-6)


def test_electrode_length_is_the_sum_of_circumferences() -> None:
    cols = [100, 200, 300]
    mask = draw_lines((256, 512), cols, width=3)
    st = M.winding_stats(mask, um_per_col=10.0)
    expected = sum(2 * np.pi * c * 10.0 for c in cols) / 1e6
    assert st["turns"] == 3
    assert st["length_m"] == pytest.approx(expected, rel=1e-9)
    assert st["pitch_um"] == pytest.approx(100 * 10.0, rel=1e-9)


def test_mask_fragments_below_min_area_are_not_windings() -> None:
    mask = draw_lines((1024, 1024), [300], width=5)
    mask[0:2, 700:703] = 255          # 3x2 碎屑，面积远小于阈值
    assert M.count_windings(mask) == 1


# ------------------------------------------------------------------- detector side

def test_period_is_twice_the_median_gap() -> None:
    # 每周期两条脊，探到的峰两两相距 20 px，周期是 40 px
    peaks = np.arange(0, 400, 20)
    assert M.row_period(peaks) == pytest.approx(40.0)


def test_weaker_family_matches_the_labelled_ridge() -> None:
    """标签标的是较弱的那条脊：选对族能命中，选错族几乎全错。"""
    centres = [int(c) for c in np.arange(200, 800, 40)]
    pairs = []
    for c in centres:
        pairs += [(int(c), 0.55), (int(c) + 20, 0.30)]   # 左侧较亮，右侧较弱
    row = draw_profile(pairs)

    weak = M.detect_row(row, prominence=0.01, family="weaker")
    strong = M.detect_row(row, prominence=0.01, family="stronger")
    assert weak.size >= 10 and strong.size >= 10

    hit_weak = np.mean([np.min(np.abs(weak - (c + 20))) <= 3 for c in centres])
    hit_strong = np.mean([np.min(np.abs(strong - (c + 20))) <= 3 for c in centres])
    assert hit_weak > 0.9
    assert hit_strong < 0.2


def test_band_filter_drops_peaks_off_the_periodic_grid() -> None:
    grid = np.arange(200, 800, 40).astype(float)
    with_outsiders = np.concatenate(([15.0], grid, [1010.0]))
    band = M.band_of_consistent_pairs(with_outsiders)
    np.testing.assert_allclose(band, grid)


def test_band_filter_keeps_a_peak_that_lands_within_15_percent() -> None:
    """已知局限：距带端不足 15 % 一个周期的带外峰会被保留。

    收紧到 ±10 % 会把 LFP 的真线也切掉（其间距本身波动 6 %），所以这里选择宽的一侧，
    并把这条局限用测试固定下来——它是有意的取舍，不是没发现的 bug。
    """
    grid = np.arange(200, 800, 40).astype(float)
    band = M.band_of_consistent_pairs(np.concatenate(([155.0], grid)))
    assert 155.0 in set(band.tolist())


def test_measure_slice_uses_the_even_spacing_model() -> None:
    """检测到的线按等距建模：圈数由首末位置与间距决定，不受单行丢线影响。"""
    row = draw_profile([(c, 0.6) for c in np.arange(200, 800, 40)]
                       + [(c + 20, 0.3) for c in np.arange(200, 800, 40)])
    img = np.tile(row, (64, 1))
    got = M.measure_slice(img, um_per_col=10.0, prominence=0.01, row_step=1)
    # 较弱的脊在 220, 260, ..., 780 共 15 条；间距 40 px = 400 µm，内半径 2200 µm
    assert got["turns"] == 15
    assert got["pitch_um"] == pytest.approx(400.0, rel=1e-6)
    assert got["inner_um"] == pytest.approx(2200.0, abs=10.0)


def test_line_scores_respects_tolerance() -> None:
    ref = np.array([100.0, 200.0])
    assert M.line_scores(np.array([101.0, 205.0]), ref, tol=3) == (1, 1, 1)
    assert M.line_scores(np.array([100.0, 200.0]), ref, tol=3) == (2, 0, 0)
    assert M.line_scores(np.empty(0), ref, tol=3) == (0, 0, 2)


# --------------------------------------------------------------------- acceptance

def test_ceiling_criteria_are_not_scored_as_floors() -> None:
    """错误类指标的 gap 方向：越小越好。把这件事算反，报告会把失败写成通过。"""
    crit = {"turns_abs_err": {"bar": 1.0, "source": "x", "direction": "min"}}
    verdict, gap, gaps = acceptance.evaluate(crit, {"turns_abs_err": 1.29})
    assert verdict == "fail" and gap == pytest.approx(-0.29, abs=1e-6)

    verdict, gap, _ = acceptance.evaluate(crit, {"turns_abs_err": 0.4})
    assert verdict == "pass" and gap == pytest.approx(0.6, abs=1e-6)


def test_unknown_direction_is_rejected() -> None:
    with pytest.raises(acceptance.AcceptanceError):
        acceptance.evaluate({"m": {"bar": 1.0, "direction": "sideways"}}, {"m": 1.0})


# --------------------------------------------------- real slices (regression pin)

def _mixed_subset(ad) -> list[str]:
    """每个电芯类型取前 3 张 test 切片：混合子集才代表整个集合。"""
    out: list[str] = []
    for cell_type in ("LFP-A", "LFP-B", "NMC", "NCA"):
        out += [k for k in ad.splits()["test"]
                if ad.sample(k).meta["cell_type"] == cell_type][:3]
    return out


def test_regression_numbers_on_twelve_real_slices() -> None:
    """钉住 12 张（3+3+3+3）切片的实测值：数据、检测规则或求和方式变了就会红。

    另一个数字值得留在注释里：LFP 两种电芯的**线级 F1 ≈ 0.01**，而它们的圈数误差 0,
    间距误差 1-2 %、长度误差 1.5-2.3 %。位置错、量对——检测器锁在成对脊的另一条上，
    对「长度」这种整体量无害，对「线在哪」是错的。这就是为什么 measure 任务不能只报
    一个汇总指标：汇总会把「错在位置」和「错在数量」混成一个不好看的数。
    """
    if not BATTERY.exists():
        pytest.skip(f"battery 数据不在 {BATTERY}")
    ad = BatteryUnroll(BATTERY, taxonomy.load(ROOT / "taxonomy/battery.yaml"))
    keys = _mixed_subset(ad)
    assert len(keys) == 12
    r = M.summarize(M.collect(ad, keys, prominence=0.002, family="weaker", row_step=16),
                    domain="battery/test", data_sha="0" * 64)
    assert r.metrics["turns_abs_err"] == pytest.approx(1.25, abs=0.02)
    assert r.metrics["pitch_rel_err"] == pytest.approx(0.0064, abs=0.002)
    assert r.metrics["length_rel_err"] == pytest.approx(0.0245, abs=0.004)
    assert r.metrics["line_f1"] == pytest.approx(0.4316, abs=0.02)
    assert r.per_class["NMC"]["line_f1"] > 0.8          # 位置对
    assert r.per_class["LFP-A"]["line_f1"] < 0.1        # 位置错，但量对
    assert r.per_class["LFP-A"]["turns_abs_err_median"] == 0
