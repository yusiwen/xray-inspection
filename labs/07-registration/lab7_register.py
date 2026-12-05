"""lab7_register.py — 配准、残差与偏移定位。依赖：numpy、opencv-python。"""
import sys
import numpy as np
import cv2

SCALE = 0.1  # mm/px


def synth(step_px=0.0, x0=300, x1=420, angle=20.0, pitch=15.0, tilt=4.0,
          seed=0, h=512, w=512, noise=3.0):
    """合成展开图：上下边界、倾斜的带束边、帘线、一条接头、两块厚薄斑。
    step_px 把 x0..x1 这一段带束边整体下移，用来注入「带束偏移」。"""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    th = np.deg2rad(angle)
    ph = (2 * np.pi / pitch) * (-np.sin(th) * xx + np.cos(th) * yy)
    cord = 22 * (0.5 + 0.5 * np.cos(ph)) ** 4 - 11
    e = 230 + np.tan(np.deg2rad(tilt)) * (xx - 256) + step_px * ((xx >= x0) & (xx < x1))
    sig = lambda z: 1.0 / (1.0 + np.exp(np.clip(-z, -40, 40)))
    splice = 14 * sig((xx - 138) / 0.8) - 14 * sig((xx - 156) / 0.8)
    blob = 12 * np.exp(-(((xx - 380) ** 2 + (yy - 120) ** 2) / (2 * 30.0 ** 2)))
    blob2 = 9 * np.exp(-(((xx - 90) ** 2 + (yy - 390) ** 2) / (2 * 22.0 ** 2)))
    img = (165 - 20 * sig((yy - 45) / 1.0) - 18 * sig((470 - yy) / 1.0)
           - 20 * sig(yy - e) - cord - splice - blob - blob2)
    return img + rng.normal(0, noise, img.shape)


def shift_img(img, dx, dy, flag=cv2.INTER_CUBIC):
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(img, M, (img.shape[1], img.shape[0]),
                          flags=flag, borderMode=cv2.BORDER_REFLECT)


def _ncc(A, B):
    A = A - A.mean()
    B = B - B.mean()
    d = np.sqrt((A * A).sum() * (B * B).sum())
    return float((A * B).sum() / d) if d > 0 else -1.0


def _par(v1, v0, v2):
    d = v1 - 2 * v0 + v2
    return 0.0 if abs(d) < 1e-12 else 0.5 * (v1 - v2) / d


def ncc_shift(a, b, max_shift=40, coarse=4, m=48, pre=6.0):
    """返回把 b 平移 (dx, dy) 像素能对上 a。粗搜用模糊+降采样，精搜全分辨率。"""
    h, w = a.shape
    a4 = cv2.resize(cv2.GaussianBlur(a, (0, 0), pre), (w // coarse, h // coarse),
                    interpolation=cv2.INTER_AREA)
    b4 = cv2.resize(cv2.GaussianBlur(b, (0, 0), pre), (w // coarse, h // coarse),
                    interpolation=cv2.INTER_AREA)
    m4 = m // coarse
    ref4 = a4[m4:-m4, m4:-m4]
    rh4, rw4 = ref4.shape
    R = min(max_shift // coarse, m4 - 1)
    best = (-2.0, 0, 0)
    for dy in range(-R, R + 1):
        for dx in range(-R, R + 1):
            v = _ncc(ref4, b4[m4 + dy:m4 + dy + rh4, m4 + dx:m4 + dx + rw4])
            if v > best[0]:
                best = (v, dx, dy)
    cx, cy = best[1] * coarse, best[2] * coarse

    ref = a[m:-m, m:-m]
    rh, rw = ref.shape
    sc = {}
    for dy in range(cy - coarse, cy + coarse + 1):
        for dx in range(cx - coarse, cx + coarse + 1):
            sc[(dx, dy)] = _ncc(ref, b[m + dy:m + dy + rh, m + dx:m + dx + rw])
    (px, py), v = max(sc.items(), key=lambda kv: kv[1])
    return (px + _par(sc[(px - 1, py)], v, sc[(px + 1, py)]),
            py + _par(sc[(px, py - 1)], v, sc[(px, py + 1)]), v)


def phase_shift(a, b, pad=4):
    """教科书相位相关（白化互谱）。峰值给的是「b 需要移动多少」，与 ncc_shift 同约定。"""
    h, w = a.shape
    win = np.outer(np.hanning(h), np.hanning(w)).astype(np.float32)
    A = np.fft.fft2((a - a.mean()) * win)
    B = np.fft.fft2((b - b.mean()) * win)
    R = A * np.conj(B)
    R /= np.abs(R) + 1e-12
    r = np.fft.ifft2(R, s=(h * pad, w * pad)).real
    y, x = np.unravel_index(np.argmax(r), r.shape)
    y = int(np.clip(y, 1, r.shape[0] - 2))
    x = int(np.clip(x, 1, r.shape[1] - 2))
    L = np.log(np.abs(r[y - 1:y + 2, x]) + 1e-12)
    K = np.log(np.abs(r[y, x - 1:x + 2]) + 1e-12)
    sx = (x + _par(*K)) / pad
    sy = (y + _par(*L)) / pad
    if sx > w / 2:
        sx -= w
    if sy > h / 2:
        sy -= h
    return -sx, -sy


def warp_to(a, b, dx, dy):
    return cv2.warpAffine(b, np.float32([[1, 0, dx], [0, 1, dy]]),
                          (a.shape[1], a.shape[0]),
                          flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)


def residual_stats(a, bw, m=24):
    res = a - bw
    return float(np.std(res[m:-m, m:-m])), res


def locate_offset(res, m=24, k=3.0, open_px=5):
    """在残差里找最大的一块异常，返回它覆盖的列带与两条边的行位置。"""
    core = res[m:-m, m:-m]
    s = 1.4826 * np.median(np.abs(core - np.median(core)))
    mask = (np.abs(core) > k * s).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((open_px, open_px), np.uint8))
    n, lab, st, cen = cv2.connectedComponentsWithStats(mask, 8)
    if n <= 1:
        return None
    i = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    x, y, w0, h0 = st[i, :4]
    return x + m, x + m + w0, y + m, y + m + h0


def edge_row(prof, lo, hi):
    """由亮到暗的边：梯度负峰 + 质心，返回亚像素行位置。"""
    d = np.diff(prof[lo:hi])
    k = int(np.argmin(d))
    a, b = max(k - 5, 0), min(k + 6, len(d))
    wgt = np.abs(d[a:b])
    return lo + a + (np.arange(b - a) * wgt).sum() / wgt.sum() + 0.5


def selftest():
    A = synth(step_px=0.0, seed=1)
    errs = []
    print("已知平移（px），误差 = 估计 − 真值：")
    for dx, dy in ((13.4, -7.6), (0.0, 0.0), (-9.7, 4.2)):
        B = shift_img(A, dx, dy)
        x, y, _ = ncc_shift(A, B)
        px, py = phase_shift(A, B)
        errs.append(max(abs(x - dx), abs(y - dy)))
        print(f"  ({dx:+6.1f},{dy:+5.1f})  NCC ({x:+7.3f},{y:+6.3f}) e=({x-dx:+.3f},{y-dy:+.3f})"
              f"  phase ({px:+8.2f},{py:+7.2f})")

    print("\n含 20 px 局部偏移的两图：")
    B = shift_img(synth(step_px=20.0, seed=2), 13.4, -7.6)
    x, y, v = ncc_shift(A, B)
    Bw = warp_to(A, B, -x, -y)
    rms_b = float(np.std(A[24:-24, 24:-24] - B[24:-24, 24:-24]))
    rms_a, res = residual_stats(A, Bw)
    print(f"  平移估计 ({x:+.3f},{y:+.3f})，误差 ({x-13.4:+.3f},{y+7.6:+.3f})，NCC 峰值 {v:.3f}")
    print(f"  残差 RMS {rms_b:.2f} → {rms_a:.2f} DN")
    x0, x1, y0, y1 = locate_offset(res)
    pa = A[:, x0:x1].mean(axis=1)
    pb = Bw[:, x0:x1].mean(axis=1)
    ea, eb = edge_row(pa, 180, 320), edge_row(pb, 180, 320)
    print(f"  热点列带 x={x0}..{x1}（注入 300..420）")
    print(f"  带束边在 A 的 y={ea:.2f}，在 B 的 y={eb:.2f}，差 {eb-ea:+.2f} px "
          f"= {(eb-ea)*SCALE:+.2f} mm")
    px, py = phase_shift(A, B)
    print(f"  同一对图用相位相关：({px:+.2f},{py:+.2f})，真值 (−13.40,+7.60)")

    bad = synth(angle=28.0, seed=5)
    rms_bad, _ = residual_stats(A, warp_to(A, bad, -x, -y))
    print(f"  无关图（角度差 8°）配准后残差 RMS {rms_bad:.2f} DN，是好对的 {rms_bad/rms_a:.1f} 倍")

    ok = (max(errs) <= 0.5 and abs((eb - ea) - 20) <= 1 and rms_a < 6.0
          and rms_bad > 2 * rms_a)
    print("\nPASS" if ok else "\nFAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        sys.exit(selftest())
    A = synth(step_px=0.0, seed=1)
    B = shift_img(synth(step_px=20.0, seed=2), 13.4, -7.6)
    x, y, _ = ncc_shift(A, B)
    _, res = residual_stats(A, warp_to(A, B, -x, -y))
    x0, x1, y0, y1 = locate_offset(res)
    print(f"配准 ({x:+.2f},{y:+.2f}) px；残差热点 x={x0}..{x1}，偏移段在此处")
