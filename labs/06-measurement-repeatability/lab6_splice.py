"""lab6_splice.py — 测搭接宽度并给出重复性。依赖：numpy、opencv-python。"""
import sys
import numpy as np
import cv2

SCALE = 0.1   # mm/px
TRUE_MM = 8.46


def synth(width_px=84.6, x_left=110.4, contrast=18.0, tex=25.0, blur=1.5,
          noise=2.0, seed=0, h=360, w=400):
    """合成搭接：宽 width_px 的暗带（两层帘布重叠），叠一层斜帘线纹理。
    两条边界用 sigmoid 造，保证真实边界在 x_left 与 x_left+width 处精确落点。"""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    sig = lambda z: 1.0 / (1.0 + np.exp(np.clip(-z / 0.35, -60, 60)))
    band = sig(xx - x_left) - sig(xx - (x_left + width_px))
    img = 150.0 - contrast * band
    t = np.deg2rad(20)
    ph = (2 * np.pi / 15) * (-np.sin(t) * xx + np.cos(t) * yy)
    img = img - tex * (0.5 + 0.5 * np.cos(ph)) ** 4 + tex / 2
    img = cv2.GaussianBlur(img, (0, 0), blur)
    return img + rng.normal(0, noise, img.shape)


def _edge_cen(prof, lo, hi, rising, half=6):
    """梯度质心的亚像素边界位置。rising 表示灰度沿 x 递增。"""
    d = np.diff(prof[lo:hi])
    k = int(np.argmax(d)) if rising else int(np.argmin(d))
    a, b = max(k - half, 0), min(k + half + 1, len(d))
    wgt = np.abs(d[a:b])
    if wgt.sum() <= 0:
        return None
    return lo + a + (np.arange(b - a) * wgt).sum() / wgt.sum() + 0.5


def _edge_p50(prof, lo, hi, rising):
    """50% 交点 + 线性插值。"""
    seg = prof[lo:hi]
    thr = 0.5 * (np.percentile(seg, 5) + np.percentile(seg, 95))
    s = seg - thr
    for i in np.where(np.diff(np.signbit(s)))[0]:
        if rising and s[i] < 0 <= s[i + 1]:
            return lo + i + (-s[i]) / (s[i + 1] - s[i])
        if (not rising) and s[i] >= 0 > s[i + 1]:
            return lo + i + s[i] / (s[i] - s[i + 1])
    return None


def _edge_int(prof, lo, hi, rising):
    d = np.diff(prof[lo:hi])
    k = int(np.argmax(d)) if rising else int(np.argmin(d))
    return lo + k + 0.5


def width_mm(img, sigma=2.0, method="cen", project="median", margin=40):
    """沿边投影成一维剖面，测两次边界，返回宽度 mm。"""
    a = img.astype(np.float32)[margin:-margin]
    prof = np.median(a, axis=0) if project == "median" else a.mean(axis=0)
    prof = cv2.GaussianBlur(prof.reshape(1, -1), (0, 0), sigma).ravel()
    f = {"cen": _edge_cen, "p50": _edge_p50, "int": _edge_int}[method]
    left = f(prof, 60, 200, False)
    right = f(prof, 160, 340, True)
    if left is None or right is None:
        return None
    return (right - left) * SCALE


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        img = synth()
        print(f"{'方法':<8}{'σs':>5}{'宽度 mm':>10}{'偏差 mm':>10}")
        for method in ("cen", "p50", "int"):
            for sigma in (1.0, 2.0, 4.0):
                v = width_mm(img, sigma, method)
                print(f"{method:<8}{sigma:5.1f}{v:10.3f}{v-TRUE_MM:+10.3f}")

        print("\n参数扰动下的重复性（同一张图，σs 1/2/4）：")
        for method in ("cen", "p50", "int"):
            vals = np.array([width_mm(img, s, method) for s in (1.0, 2.0, 4.0)])
            print(f"  {method:<4} 均值 {vals.mean():.3f}，极差 {vals.max()-vals.min():.3f} mm")

        print("\n噪声重复性（10 个种子，σs=2）：")
        for method in ("cen", "p50", "int"):
            vals = np.array([width_mm(synth(seed=s), 2.0, method) for s in range(10)])
            print(f"  {method:<4} {vals.mean():.3f} ± {vals.std():.4f} mm，"
                  f"最大偏差 {np.abs(vals - TRUE_MM).max():.3f}")

        print("\n高噪声（σn=12，10 个种子）：")
        for method in ("cen", "p50", "int"):
            vals = np.array([width_mm(synth(noise=12.0, seed=s), 2.0, method) for s in range(10)])
            print(f"  {method:<4} {vals.mean():.3f} ± {vals.std():.4f} mm")

        v = width_mm(img, 2.0, "cen")
        ok = abs(v - TRUE_MM) <= 0.03
        print("\nPASS" if ok else "\nFAIL")
        sys.exit(0 if ok else 1)

    path = next((s for s in sys.argv[1:] if not s.startswith("-")), None)
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE).astype(np.float32) if path else synth()
    print(f"搭接宽度 {width_mm(img):.3f} mm")
