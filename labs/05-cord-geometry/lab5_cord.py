"""lab5_cord.py — 测帘线角度、间距与方向连续性。依赖：numpy、opencv-python。"""
import sys
import numpy as np
import cv2

SCALE = 0.1  # mm/px，像素当量；换机器必须重标


def synth_cord(h=512, w=512, angle_deg=20.0, pitch_px=15.0,
               contrast=45.0, bg=150.0, sigma=6.0, seed=0):
    """合成帘线图：与周向（x 轴）夹角 angle_deg、垂直间距 pitch_px。"""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    t = np.deg2rad(angle_deg)
    phase = (2 * np.pi / pitch_px) * (-np.sin(t) * xx + np.cos(t) * yy)
    img = bg - contrast * (0.5 + 0.5 * np.cos(phase)) ** 4   # 窄暗线，带谐波
    img += np.random.default_rng(seed).normal(0, sigma, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def _parab(y0, y1, y2):
    d = y0 - 2 * y1 + y2
    return 0.0 if abs(d) < 1e-12 else 0.5 * (y0 - y2) / d


def measure(img, pad=4, pmin=5.0, pmax=40.0):
    """返回 (角度度, 垂直间距 px, 峰值/中位)。角度以周向为 0°。"""
    a = img.astype(np.float32)
    a = a - a.mean()                                    # 去直流，否则零频压过一切
    h, w = a.shape
    win = np.outer(np.hanning(h), np.hanning(w)).astype(np.float32)
    P = np.abs(np.fft.fftshift(np.fft.fft2(a * win, s=(h * pad, w * pad))))
    H, W = P.shape
    cy, cx = H // 2, W // 2
    yy, xx = np.mgrid[0:H, 0:W]
    dv0, du0 = yy - cy, xx - cx
    r = np.hypot(dv0, du0)
    band = (r > (h * pad) / pmax) & (r < (h * pad) / pmin) & (dv0 > 0)
    k = np.unravel_index(np.argmax(np.where(band, P, 0.0)), P.shape)
    y, x = int(k[0]), int(k[1])
    if not (0 < y < H - 1 and 0 < x < W - 1):
        raise RuntimeError("峰值落在频谱边界：检查 pmin/pmax 是否覆盖真实间距")

    L = np.log(P[y - 1:y + 2, x] + 1e-9)
    K = np.log(P[y, x - 1:x + 2] + 1e-9)
    dv = (y - cy) + _parab(L[0], L[1], L[2])
    du = (x - cx) + _parab(K[0], K[1], K[2])
    ang = np.degrees(np.arctan2(-du, dv))
    pitch = (h * pad) / float(np.hypot(du, dv))          # 垂直于帘线的间距
    return ang, pitch, float(P[y, x] / np.median(P[r > (h * pad) / pmax]))


def measure_columns(img, pmin=5.0, pmax=40.0):
    """错的做法：只取中间一列做 1D FFT，把沿 y 的视周期直接当间距。"""
    col = img[:, img.shape[1] // 2].astype(np.float32)
    col = (col - col.mean()) * np.hanning(len(col))
    F = np.abs(np.fft.rfft(col, n=len(col) * 8))
    f = np.fft.rfftfreq(len(col) * 8, d=1.0)
    band = (f > 1 / pmax) & (f < 1 / pmin)
    return 1.0 / f[np.argmax(np.where(band, F, 0))]


def cord_energy(img, angle_deg, pitch_px, win=31):
    """方向能量：与帘线同频同向的 Gabor 响应，按 win×win 平滑后的相对最低值。"""
    lam, sigma = pitch_px, 0.56 * pitch_px
    k = int(6 * sigma) | 1
    g = cv2.getGaborKernel((k, k), sigma, np.deg2rad(angle_deg + 90), lam, 0.5, 0,
                           ktype=cv2.CV_32F)      # OpenCV 的 theta 是载波方向＝垂直于帘线
    resp = np.abs(cv2.filter2D(img.astype(np.float32), cv2.CV_32F, g))
    e = cv2.blur(resp, (win, win))
    core = e[win:-win, win:-win]
    iy, ix = np.unravel_index(np.argmin(core), core.shape)
    return float(core.min() / np.median(core)), (int(ix) + win, int(iy) + win)


def selftest():
    worst_a = worst_p = 0.0
    print(f"{'θ真':>6}{'θ测':>8}{'Δθ':>7} | {'s真':>6}{'s测':>7}{'Δs mm':>7} | {'列FFT mm':>9}")
    for ang in (-30, -15, -5, 0, 5, 15, 20, 30, 40):
        for pitch in (9.0, 15.0, 22.0):
            img = synth_cord(angle_deg=ang, pitch_px=pitch)
            a, p, _ = measure(img)
            da, dp = abs(a - ang), abs(p - pitch) * SCALE
            worst_a, worst_p = max(worst_a, da), max(worst_p, dp)
            print(f"{ang:6.1f}{a:8.2f}{a-ang:+7.2f} | {pitch:6.1f}{p:7.2f}{dp:7.3f} | "
                  f"{measure_columns(img)*SCALE:9.3f}")
    print(f"\n27 组：最差角度误差 {worst_a:.2f}°，最差间距误差 {worst_p:.3f} mm")

    print("\n方向能量（θ=20°，p=15）：")
    intact = synth_cord(angle_deg=20, pitch_px=15, sigma=3, seed=1)
    broken = intact.copy()
    yy, xx = np.mgrid[0:512, 0:512]
    t = np.deg2rad(20)
    across = -np.sin(t) * (xx - 300) + np.cos(t) * (yy - 256)
    along = np.cos(t) * (xx - 300) + np.sin(t) * (yy - 256)
    broken[(np.abs(across) < 22) & (np.abs(along) < 30)] = 150
    for name, im in (("完好", intact), ("断 3 根 60 px", broken)):
        r, pos = cord_energy(im, 20.0, 15.0)
        print(f"  {name}: 最低能量比 {r:.3f}，位置 {pos}")

    ok = worst_a <= 0.2 and worst_p <= 0.02
    print("\nPASS" if ok else "\nFAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        sys.exit(selftest())
    path = next((s for s in sys.argv[1:] if not s.startswith("-")), None)
    if path is None:
        img = synth_cord()
    else:
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            sys.exit(f"读不到 {path}")
        n = min(img.shape)
        img = img[:n, :n]
    a, p, snr = measure(img)
    print(f"角度 {a:.2f}°  间距 {p:.2f} px = {p*SCALE:.3f} mm  峰值/中位 {snr:.1f}")
    print(f"连续性最低能量比 {cord_energy(img, a, p)[0]:.3f}")
