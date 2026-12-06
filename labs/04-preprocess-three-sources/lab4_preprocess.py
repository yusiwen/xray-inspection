"""Lab 4：三种来源 → 统一张量。只依赖 numpy 与 Pillow。"""
from pathlib import Path

import numpy as np
from PIL import Image

H, W = 600, 900
RESAMPLE = Image.Resampling


def make_sources(seed=3):
    """造三种来源：16 bit 原始计数、8 bit 彩色导出图、8 bit 低对比度灰度图。"""
    rng = np.random.default_rng(seed)
    y = np.arange(H)[:, None] * np.ones((1, W))
    p = 0.03 * (5.0 + 20.0 * y / (H - 1))
    p += 2.0 * np.exp(-4 * np.log(2) * ((np.arange(W)[None, :] - 450.0) / 8.0) ** 2)
    p -= 0.03 * (((np.arange(W)[None, :] - 380.0) ** 2 + (y - 300) ** 2) < 14 ** 2)
    raw = rng.poisson(40000 * np.exp(-p)) + 200.0
    Image.fromarray(raw.clip(0, 65535).astype(np.uint16)).save("src_A_16bit.png")

    g8 = (raw / 65535 * 255).round().clip(0, 255).astype(np.uint8)
    rgb = np.dstack([g8, np.clip(g8.astype(int) + 3, 0, 255).astype(np.uint8), g8])
    Image.fromarray(rgb).save("src_B_rgb8.png")

    small = np.asarray(Image.fromarray(g8).resize((W * 4 // 3, H * 4 // 3), RESAMPLE.BILINEAR))
    Image.fromarray((60 + small * 0.35).astype(np.uint8)).save("src_C_low8.png")
    return ["src_A_16bit.png", "src_B_rgb8.png", "src_C_low8.png"]


def load_any(path):
    """读任意位深/通道数的图，返回 float32 灰度与元信息。"""
    im = Image.open(path)
    arr = np.asarray(im)
    meta = {"path": path, "dtype": str(arr.dtype), "shape": arr.shape,
            "levels": int(np.unique(arr).size), "channel_spread": 0.0}
    if arr.ndim == 3:
        meta["shape"] = arr.shape[:2]
        spread = arr.max(axis=2).astype(int) - arr.min(axis=2).astype(int)
        meta["channel_spread"] = float(spread.mean())
        arr = arr.mean(axis=2)
    scale = 65535.0 if arr.dtype == np.uint16 else 255.0
    return arr.astype(np.float32) / scale, meta


def quantile_stretch(x, lo=0.5, hi=99.5):
    a, b = np.percentile(x, [lo, hi])
    return np.clip((x - a) / max(b - a, 1e-6), 0, 1).astype(np.float32)


def to_penetration(x, eps=2e-3):
    """线性强度 → 衰减积分；先夹住 0 附近，否则对数会炸。"""
    return -np.log(np.clip(x, eps, 1.0)).astype(np.float32)


def resize_area(x, factor):
    im = Image.fromarray(x.astype(np.float32), mode="F")
    return np.asarray(im.resize((x.shape[1] // factor, x.shape[0] // factor), RESAMPLE.BOX))


def preprocess(path, size=512, factor=2, mm_per_px=0.25, trace=None):
    x, meta = load_any(path)
    steps = {"1_linear": x}
    x = to_penetration(quantile_stretch(x))
    steps["2_log"] = quantile_stretch(x)
    x = quantile_stretch(x)
    x = resize_area(x, factor)
    x = np.asarray(Image.fromarray(x, mode="F").resize((size, size), RESAMPLE.BILINEAR))
    x = np.clip(x, 0, 1)[None].astype(np.float32)
    if trace:
        for name, img in steps.items():
            Image.fromarray((img * 255).astype(np.uint8)).save(
                Path(trace) / f"{Path(path).stem}_{name}.png")
    meta.update(out_shape=x.shape, out_dtype=str(x.dtype), out_min=float(x.min()),
                out_max=float(x.max()), out_levels=int(np.unique(x).size),
                mm_per_px=mm_per_px * meta["shape"][1] / size)
    return x, meta


if __name__ == "__main__":
    Path("trace").mkdir(exist_ok=True)
    paths = make_sources()
    print(f"{'来源':<18}{'dtype':>9}{'原始尺寸':>13}{'灰度级':>7}"
          f"{'通道差':>7}{'输出':>15}{'mm/px':>7}")
    outs = []
    for p in paths:
        x, m = preprocess(p, trace="trace")
        outs.append(x)
        print(f"{p:<18}{m['dtype']:>9}{str(m['shape']):>13}{m['levels']:>7}"
              f"{m['channel_spread']:>7.2f}{str(m['out_shape']):>15}{m['mm_per_px']:>7.3f}")
    for x in outs:
        assert x.dtype == np.float32 and x.shape == (1, 512, 512)
        assert np.isfinite(x).all() and 0.0 <= x.min() and x.max() <= 1.0
    assert outs[0].std() > 0.05, "统一之后的图不该是一片平"
    print("OK：三路输出都是 float32 (1, 512, 512)，值域 [0, 1]")
