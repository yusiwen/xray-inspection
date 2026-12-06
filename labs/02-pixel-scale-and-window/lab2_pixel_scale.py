"""Lab 2：像素当量标定 + 窗宽窗位。只依赖 numpy 与 Pillow。"""
import argparse

import numpy as np
from PIL import Image

I0 = 40000.0              # 无工件时的光子数（counts）
MU_RUBBER = 0.030         # 橡胶有效衰减系数，1/mm（能谱平均）
PX_X, PX_Y = 4.00, 4.01   # 隐真值：周向、径向像素当量，px/mm


def make_phantom(path="lab2_phantom.npz", seed=7):
    """合成一张带标定丝的 16 bit 图：两根竖丝、两根横丝、两处同样的减薄。"""
    rng = np.random.default_rng(seed)
    h, w = 600, 900
    y = np.arange(h)[:, None] * np.ones((1, w))
    x = np.ones((h, 1)) * np.arange(w)[None, :]
    thick = 5.0 + 20.0 * y / (h - 1)          # 橡胶厚度 5→25 mm，沿径向变化
    p = MU_RUBBER * thick                      # p = -ln(I/I0)，即衰减积分
    for cx in (120.0, 120.0 + 100.0 * PX_X):   # 两根 φ2 mm 钨丝，中心距 100 mm
        p += 2.0 * np.exp(-4.0 * np.log(2) * ((x - cx) / (2 * PX_X)) ** 2)
    for cy in (100.0, 100.0 + 100.0 * PX_Y):   # 两根横丝，用来单独标径向
        p += 2.0 * np.exp(-4.0 * np.log(2) * ((y - cy) / (2 * PX_Y)) ** 2) * (x > 650)
    for cy in (55.0, 545.0):                   # 同一处 1 mm 减薄，亮区暗区各一个
        p -= 0.030 * (((x - 380.0) ** 2 + (y - cy) ** 2) < 14.0 ** 2)
    gain = 1.0 + 0.015 * np.sin(2 * np.pi * x / 37.0) + 0.006 * rng.standard_normal((h, w))
    raw = rng.poisson(I0 * gain * np.exp(-p)) + rng.normal(0, 8, (h, w)) + 200.0
    dark = rng.normal(200.0, 6.0, (h, w))
    flat = rng.poisson(I0 * gain) + rng.normal(0, 8, (h, w)) + 200.0
    np.savez(path,
             raw=raw.clip(0, 65535).astype(np.uint16),
             dark=dark.clip(0, 65535).astype(np.uint16),
             flat=flat.clip(0, 65535).astype(np.uint16))
    return path


def load(path="lab2_phantom.npz"):
    d = np.load(path)
    return d["raw"].astype(np.float64), d["dark"].astype(np.float64), d["flat"].astype(np.float64)


def to_penetration(raw, dark=None, flat=None):
    """counts → 衰减积分 p = -ln(I/I0)；给了暗场亮场就先做平场校正。"""
    if dark is None:
        return -np.log(np.maximum(raw, 1.0) / I0)
    f = np.maximum(flat - dark, 1.0)
    return -np.log(np.maximum((raw - dark) / f, 1e-6))


def subpixel_centers(profile, bg=None):
    """在一维衰减剖面上找暗带中心，返回前两条带的亚像素位置。"""
    bg = np.median(profile) if bg is None else bg
    sig = np.clip(profile - bg, 0, None)      # 衰减图里，暗带是 p 的高处
    if sig.max() <= 0:
        return []
    mask = sig > 0.35 * sig.max()
    runs, i = [], 0
    while i < len(mask):
        if mask[i]:
            j = i
            while j + 1 < len(mask) and mask[j + 1]:
                j += 1
            runs.append((i, j))
            i = j + 1
        else:
            i += 1
    found = []
    for a, b in runs:
        a, b = max(a - 2, 0), min(b + 2, len(profile) - 1)
        wts = sig[a:b + 1]
        idx = np.arange(a, b + 1)
        found.append(float((wts * idx).sum() / wts.sum()))
    return found[:2]


def measure_px_per_mm(p):
    cols = subpixel_centers(p[240:470, :].mean(axis=0))   # 避开 y=501 那根横丝
    rows = subpixel_centers(p[:, 660:860].mean(axis=1))   # 避开两根竖丝
    return abs(cols[1] - cols[0]) / 100.0, abs(rows[1] - rows[0]) / 100.0


def noise_sigma(patch):
    """相邻行之差除掉沿径向的厚度梯度，剩下的就是噪声：σ = std(diff)/√2。"""
    return float(np.diff(patch, axis=0).std() / np.sqrt(2.0))


def cnr(p, cy, half=10):
    roi = p[cy - half:cy + half, 380 - half:380 + half]
    bgp = p[cy - half:cy + half, 300:330]
    return (np.median(bgp) - np.median(roi)) / noise_sigma(bgp)


def stripe(p, y0=200):
    """干净区域的列均值抖动：平场做得好不好，看这个数。"""
    return p[y0:y0 + 60, 700:860].mean(axis=0).std()


def sigma(p, y0):
    return noise_sigma(p[y0:y0 + 30, 700:760])


def show(p, level, width):
    v = np.clip((p - (level - width / 2)) / width, 0, 1)
    return v, (v * 255).round().astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--phantom", default="lab2_phantom.npz")
    a = ap.parse_args()

    make_phantom(a.phantom)
    raw, dark, flat = load(a.phantom)
    p_raw = to_penetration(raw)
    p_cor = to_penetration(raw, dark, flat)

    px0, py0 = measure_px_per_mm(p_raw)
    px1, py1 = measure_px_per_mm(p_cor)
    print(f"未做平场：x {px0:.4f} px/mm  y {py0:.4f} px/mm")
    print(f"平场之后：x {px1:.4f} px/mm  y {py1:.4f} px/mm  （真值 {PX_X} / {PX_Y}）")
    print(f"周向误差 {abs(px1 - PX_X) / PX_X * 100:.3f}%  "
          f"径向误差 {abs(py1 - PX_Y) / PX_Y * 100:.3f}%  "
          f"各向异性 {(px1 / py1 - 1) * 100:+.3f}%")

    print(f"条纹幅度（列均值 σ）：未平场 {stripe(p_raw):.4f}  平场后 {stripe(p_cor):.4f}")
    print(f"噪声 σ：暗区 {sigma(p_cor, 560):.5f}  亮区 {sigma(p_cor, 20):.5f}  "
          f"比值 {sigma(p_cor, 560) / sigma(p_cor, 20):.2f}")
    print(f"同一缺陷的 CNR：暗区 {cnr(p_cor, 545):.2f}  亮区 {cnr(p_cor, 55):.2f}")

    print("\n窗宽窗位（在暗区那个缺陷上量对比度，真值 0.0300）")
    print(f"{'W':>6} {'L':>6} {'量化步长':>9} {'截断像素':>9} {'测出对比度':>10} {'误差':>7}")
    results = {}
    for level, width in ((0.45, 0.60), (0.69, 0.12), (0.69, 0.03)):
        v, img = show(p_cor, level, width)
        Image.fromarray(img).save(f"lab2_W{width:.2f}_L{level:.2f}.png")
        roi_v = v[545 - 10:545 + 10, 380 - 10:380 + 10]
        clipped = float(((roi_v <= 0) | (roi_v >= 1)).mean())
        p_rec = level - width / 2 + img.astype(np.float64) / 255.0 * width
        c = float(np.median(p_rec[545 - 10:545 + 10, 300:330])
                  - np.median(p_rec[545 - 10:545 + 10, 370:390]))
        err = abs(c - 0.03) / 0.03 * 100
        results[width] = (clipped, c, err)
        print(f"{width:>6.2f} {level:>6.2f} {width / 255:>9.5f} {clipped * 100:>8.1f}% "
              f"{c:>10.4f} {err:>6.1f}%")

    if a.selftest:
        assert abs(px1 - PX_X) / PX_X < 0.002, "x 方向标定误差超过 0.2%"
        assert abs(py1 - PX_Y) / PX_Y < 0.002, "y 方向标定误差超过 0.2%"
        assert sigma(p_cor, 560) / sigma(p_cor, 20) > 1.15, "暗区噪声没有明显高于亮区"
        assert results[0.03][0] > 0.25, "窄窗本应削顶，却没有截断像素"
        assert results[0.12][2] < 3.0, "常规窗下对比度误差过大"
        assert stripe(p_raw) > 5 * stripe(p_cor), "平场没有把条纹压下去"
        print("\nSELFTEST OK")


if __name__ == "__main__":
    main()
