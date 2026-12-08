"""PatchCore: the bank has to be the same method as Lab 12, and survive a disk.

Two kinds of test here:

* Parity. `lab12_anomaly.py` prints seven numbers and chapter 21 quotes them
  (0.486 per pixel of phase drift, 0.151 for a 35% broken cord, 0.093 normal
  median). The framework version must reproduce them, or "we moved the method"
  is a claim nobody checked. The generator below is the lab's, copied, because a
  shared fixture would let a change to the generator silently move both sides.
* Behaviour. A bank that saves and reloads to different scores is a bank that
  cannot be audited; a single hot pixel must not outrank a real region; k-center
  must keep the rare normal patch that a random draw drops.

The one place parity stops short is the broken-cord AUROC: 25 x 30 comparisons
of a case that sits at 0.575, i.e. barely above chance. This implementation
computes sqrt(2 - 2 a.b) in float64 where the lab expanded the norms in float32;
a couple of near-ties swap rank and the number lands at 0.573. The tolerance says
so instead of pretending to the third decimal.
"""

from __future__ import annotations

import numpy as np
import pytest

import cv2

from qif.models.patchcore import BANK_SCHEMA, PatchCore, to_gray

H = W = 192
STRIDE = 4
P, THETA = 12.0, 20.0
PX = P / np.cos(np.deg2rad(THETA))


def cord(seed: int, defect: str | None = None, strength: float = 0.35,
         dphase: float = 0.0, x0: float = 0.0) -> np.ndarray:
    """Synthetic cord radiograph - the lab's generator, verbatim."""
    g = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    t = np.deg2rad(THETA)
    u = (xx + x0) * np.cos(t) + yy * np.sin(t)
    img = 150 + 14.0 * np.cos(2 * np.pi * u / P + g.uniform(0, 2 * np.pi) + dphase) \
        + g.normal(0, 3.0, (H, W))
    if defect == "blob":                      # foreign body: denser, so darker
        cx, cy = g.integers(50, 142, 2)
        m = np.zeros((H, W), np.float32)
        cv2.circle(m, (int(cx), int(cy)), 3, 1.0, -1)
        img = img - 30.0 * cv2.GaussianBlur(m, (0, 0), 1.0)
    elif defect == "break":                   # a stretch of cord loses contrast
        cx, cy = g.integers(50, 142, 2)
        m = np.zeros((H, W), np.float32)
        cv2.ellipse(m, (int(cx), int(cy)), (4, 9), 20, 0, 360, 1.0, -1)
        m = cv2.GaussianBlur(m, (0, 0), 1.2) * strength
        img = img * (1 - m) + (150 + g.normal(0, 3.0, (H, W))) * m
    return np.clip(img, 0, 255).astype(np.uint8)


def lab_features(img: np.ndarray) -> np.ndarray:
    """`f_patch` from labs/12-anomaly-detection, kept as the reference."""
    x = img.astype(np.float32) / 255.0
    x = x - cv2.blur(x, (31, 31))
    p = cv2.blur(x, (5, 5))
    n = (H - 4) // STRIDE
    v = np.stack([p[i:i + STRIDE * n:STRIDE, j:j + STRIDE * n:STRIDE]
                  for i in range(5) for j in range(5)], -1)
    v = v.reshape(-1, 25)
    return v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-6)


def lab_bank(n: int = 40, seed: int = 0) -> PatchCore:
    """Lab 12's build(): 40 normal images, coreset = random 8%, seed 0."""
    return PatchCore(patch=5, stride=4, local_avg=31, coreset=0.08,
                     coreset_method="random", seed=seed).fit(cord(s) for s in range(n))


# ----------------------------------------------------------------- parity with the lab


def test_features_are_the_labs_feature() -> None:
    m = PatchCore(patch=5, stride=4, local_avg=31)
    np.testing.assert_allclose(m.features(cord(0)), lab_features(cord(0)), atol=1e-6)


def test_phase_drift_matches_chapter_21() -> None:
    """0.486 per pixel, and 1.986 at a full cord period - the chapter's phase trap."""
    m = PatchCore(patch=5, stride=4, local_avg=31)
    base = m.features(cord(0))
    got = {}
    for k in (0, 1, 2, 6):
        d = np.linalg.norm(base - m.features(cord(0, dphase=2 * np.pi * k / PX)), axis=1)
        got[k] = round(float(d.mean()), 3)
    assert got == {0: 0.0, 1: 0.486, 2: 0.941, 6: 1.986}


def test_defect_strength_matches_chapter_21() -> None:
    """A 35% broken cord moves the worst patch by 0.151, which is 9.3x a quarter
    period of phase drift - the comparison that section makes."""
    m = PatchCore(patch=5, stride=4, local_avg=31)
    base = m.features(cord(0))
    got = {}
    for st in (0.15, 0.35, 0.60):
        d = np.linalg.norm(base - m.features(cord(0, defect="break", strength=st)), axis=1)
        got[st] = round(float(d.max()), 3)
    assert got == {0.15: 0.056, 0.35: 0.151, 0.60: 0.330}


def test_image_level_auc_matches_chapter_21() -> None:
    """Foreign bodies separate (1.000); broken cords do not (0.575 on synthetic
    cords, 0.573 here - see the module docstring)."""
    bank = lab_bank()
    sn = np.array([bank.score(cord(1000 + s)) for s in range(30)])
    assert round(float(np.median(sn)), 3) == 0.093

    blob = np.array([bank.score(cord(2000 + s, defect="blob")) for s in range(25)])
    assert float(np.mean(blob[:, None] > sn[None, :])) == 1.0

    brk = np.array([bank.score(cord(2000 + s, defect="break")) for s in range(25)])
    assert float(np.mean(brk[:, None] > sn[None, :])) == pytest.approx(0.575, abs=0.01)


def test_small_bank_is_what_makes_normals_look_abnormal() -> None:
    """Three images cover a fraction of the phase, so a normal image reads 0.174
    against 40 images at 0.093 - the chapter's 'the bank has to remember enough'."""
    three = lab_bank(n=3)
    assert round(float(np.median([three.score(cord(1000 + s)) for s in range(30)])), 3) == 0.174


# ------------------------------------------------------------------------ behaviour


def test_bank_roundtrip_is_bit_identical(tmp_path) -> None:
    m = lab_bank(n=5)
    p = m.save(tmp_path / "bank")
    assert p.suffix == ".npz" and p.exists()

    back = PatchCore.load(p)
    img = cord(777, defect="blob")
    assert back.score(img) == m.score(img)
    assert back.provenance["n_images"] == 5
    assert back.provenance["feature"] == {"patch": 5, "stride": 4, "local_avg": 31}
    assert back.provenance["coreset"]["kept_ratio"] == pytest.approx(0.08, abs=0.01)


def test_a_single_hot_pixel_does_not_outrank_a_region() -> None:
    """top_frac averaging is why: one hot pixel moves 1 of 2209 numbers, a 10x10
    region moves a hundred. Compared as excess over the untouched image, because
    the baseline score of a normal-looking frame is not zero."""
    m = lab_bank(n=5)
    base = m.score(cord(900))
    hot = cord(900).copy()
    hot[96, 96] = 0
    region = cord(900).copy()
    region[88:98, 88:98] = 0
    assert m.score(region) - base > 10 * (m.score(hot) - base)


def test_a_flat_region_is_normal_not_maximally_abnormal() -> None:
    """Every radiograph has flat regions, and a flat patch has no high-pass content.

    Normalising a zero vector leaves it at distance sqrt(2) from other flat patches,
    so a bank built on flat areas would flag them all. The bank maps them to the
    all-ones direction instead (high-passed patches sum to zero, so it is
    orthogonal to texture): flat vs flat = 0, and a real mark on a flat background
    is still far away.
    """
    flat = np.full((40, 40), 128, np.uint8)
    other = np.full((40, 40), 200, np.uint8)          # a different level, same zero texture
    m = PatchCore(patch=5, stride=4, local_avg=31).fit([flat])
    assert m.score(other) < 0.05

    marked = flat.copy()
    marked[18:22, 18:22] = 40                          # 4x4 mark, darker than the plate
    assert m.score(marked) > 0.2


def test_gray_keeps_16_bit_depth() -> None:
    a = np.array([[0, 4000], [8000, 65535]], np.uint16)
    g = to_gray(a)
    assert g.dtype == np.float32 and g.max() == pytest.approx(1.0)
    # already-normalised floats must not be divided by 255 a second time
    f = np.array([[0.0, 1.0]], np.float32)
    assert to_gray(f).max() == pytest.approx(1.0)


def test_schema_is_recorded() -> None:
    m = lab_bank(n=3)
    assert m.provenance["n_bank"] == int(0.08 * m.provenance["n_positions"])
    assert BANK_SCHEMA == "qif/patchcore-bank@1"
