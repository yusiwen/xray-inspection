#!/usr/bin/env python3
"""Regenerate every real-data figure in the book, deterministically.

The rule this script exists for: a figure may only be claimed if it can be
rebuilt. So every figure here names the exact sample it uses (file name, slice
id, cell type), and the crop box, window/level and zoom are literals in this
file rather than numbers typed into a caption. Running it writes
`src/figures/manifest.json` with a sha256 per image, and `scripts/gate.py`
refuses a chapter that cites an image which is not in that manifest.

Two rules that show up over and over:

* **Never upscale to fake detail.** The tyre set is 256x256 and 480x480 mixed,
  welds are 227x227, the cell slices are 1024x1024. Scaling up is always nearest
  neighbour and the caption says so.
* **Never draw what the data does not contain.** There is no public C-class
  sample, no 16-bit field image, and no second human annotator, so no figure
  pretends to show one.

    python scripts/figures.py               # all
    python scripts/figures.py --only 04     # one
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))          # 脚本能直接 import qif，不依赖安装
TYRE_ROOT = ROOT / "data" / "interim"
WELD_ROOT = ROOT / "data" / "interim" / "riawelc"
KSDD2_ROOT = ROOT / "data" / "interim" / "ksdd2"
CELL_ROOT = ROOT / "data" / "raw" / "battery18650"
OUT = ROOT / "src" / "figures"

DET_CKPT = ROOT / "labs" / "10-detection-train" / "artifacts" / "seed0" / "best.pt"
SEG_CKPT = ROOT / "labs" / "11-segmentation-train" / "artifacts" / "best.pt"
WORKING_THRESHOLD = 0.49291      # 附录 I 里框架标定选中的工作点
LAB_THRESHOLD = 0.50805          # labs/10 自己扫出的同一条规则的点（第 19 章用的是这个）

PANEL_PAD = 10
GREEN = (20, 160, 30)      # RGB；cv2 要 BGR，用 _bgr() 转
RED = (205, 40, 40)
BLUE = (40, 70, 200)
ORANGE = (220, 130, 20)
GREY = (110, 110, 110)
BG = 245


# --------------------------------------------------------------------- helpers

def _bgr(rgb: tuple[int, int, int]) -> tuple[int, int, int]:
    """恒等：本脚本的数组是 RGB，cv2 只是把元组按通道顺序写进去，不再换序。

    早先这里做过 BGR→RGB 的换序，结果红线画出来是蓝的——cv2 的「BGR」约定
    只对从文件读进来的图成立，对我们自己拼的 RGB 数组，元组就是 R、G、B。
    """
    return rgb


def _rgb(a: np.ndarray) -> np.ndarray:
    if a.ndim == 2:
        return cv2.cvtColor(a.astype(np.uint8), cv2.COLOR_GRAY2RGB)
    return a.astype(np.uint8)


FONT_CANDIDATES = [
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    "/System/Library/Fonts/PingFang.ttc",
]
_FONT: ImageFont.FreeTypeFont | None = None
_FONT_PATH: str = ""


def _font(size: int) -> ImageFont.FreeTypeFont:
    """中文字形只有系统字体里有；cv2 的 Hershey 字体只能画 ASCII。"""
    global _FONT, _FONT_PATH
    if _FONT is None:
        for cand in FONT_CANDIDATES:
            if Path(cand).exists():
                _FONT_PATH = cand
                _FONT = ImageFont.truetype(cand, size)
                break
        else:
            raise SystemExit("找不到中文字体：装 fonts-noto-cjk，或改 FONT_CANDIDATES")
    if _FONT.size != size:
        _FONT = ImageFont.truetype(_FONT_PATH, size)
    return _FONT


def _text(img: np.ndarray, s: str, xy=(10, 6), size: int = 22, color=(20, 20, 20)) -> None:
    """在 RGB 数组上写一行字（支持中文）。xy 是文字左上角。"""
    pil = Image.fromarray(img)
    ImageDraw.Draw(pil).text((int(xy[0]), int(xy[1])), s, font=_font(int(size)), fill=color)
    img[:] = np.asarray(pil)


def _panel(img: np.ndarray, title: str, sub: str | None = None, *,
           color=(20, 20, 20)) -> np.ndarray:
    """图 + 顶部标题条。标题写在条带里，不压在数据上，也不会被裁掉。

    条带高度由字号反算：同一张图既可能被缩到 340 宽，也可能原样保留，
    写死高度总有一种情况会把第二行切掉。
    """
    img = _rgb(img)
    w = img.shape[1]
    size = int(max(15, min(28, w / 26.0)))
    title_y = 6
    sub_y = title_y + int(size * 1.15)
    bar = (sub_y + int(size * 0.9) + 6) if sub else (title_y + int(size * 1.25) + 6)
    out = np.full((img.shape[0] + bar, w, 3), 255, np.uint8)
    out[bar:] = img
    _text(out, title, (10, title_y), size, color)
    if sub:
        _text(out, sub, (10, sub_y), int(size * 0.78), (80, 80, 80))
    return out


def _pad(img: np.ndarray, h: int, w: int) -> np.ndarray:
    out = np.full((h, w, 3), BG, np.uint8)
    out[:img.shape[0], :img.shape[1]] = img[:h, :w]
    return out


def _uniform(panels: list[np.ndarray], gap: int = PANEL_PAD) -> list[np.ndarray]:
    """把一组面板补到同一尺寸（不放大图像，只补浅灰边），并加 1px 边框。"""
    h = max(p.shape[0] for p in panels)
    w = max(p.shape[1] for p in panels)
    out = []
    for p in panels:
        canvas = np.full((h, w, 3), BG, np.uint8)
        canvas[:p.shape[0], :p.shape[1]] = p
        cv2.rectangle(canvas, (0, 0), (w - 1, h - 1), (200, 200, 200), 1)
        out.append(canvas)
    return out


def _hstack(panels: list[np.ndarray], gap: int = PANEL_PAD) -> np.ndarray:
    h = max(p.shape[0] for p in panels)
    parts = []
    for p in panels:
        parts.append(_pad(p, h, p.shape[1]))
        parts.append(np.full((h, gap, 3), BG, np.uint8))
    return np.hstack(parts[:-1])


def _vstack(panels: list[np.ndarray], gap: int = PANEL_PAD) -> np.ndarray:
    w = max(p.shape[1] for p in panels)
    parts = []
    for p in panels:
        parts.append(_pad(p, p.shape[0], w))
        parts.append(np.full((gap, w, 3), BG, np.uint8))
    return np.vstack(parts[:-1])


def _fit(img: np.ndarray, width: int) -> np.ndarray:
    """按宽度等比缩放（缩小用面积平均，保持可读）；不放大。"""
    if img.shape[1] <= width:
        return img
    f = width / img.shape[1]
    return cv2.resize(img, (width, int(round(img.shape[0] * f))), interpolation=cv2.INTER_AREA)


def _box(img: np.ndarray, xyxy, color=(0, 160, 0), text: str = "") -> None:
    x1, y1, x2, y2 = [int(round(v)) for v in xyxy]
    cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
    if text:
        cv2.putText(img, text, (x1 + 3, max(14, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, color, 1, cv2.LINE_AA)


def _save(name: str, img: np.ndarray, *, refs: list[str], note: str, native: str,
          params: dict) -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    arr = _rgb(img)
    path = OUT / name
    Image.fromarray(arr).save(path, format="PNG", optimize=True)
    size = path.stat().st_size
    if size > 300_000:
        raise SystemExit(f"{name}: {size/1024:.0f} KB 超过 300 KB 上限，先裁小或降位深")
    return {
        "name": name,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "bytes": size,
        "refs": refs,
        "native": native,
        "note": note,
        "params": params,
    }


# --------------------------------------------------------------- data plumbing

def _tyre():
    from qif import taxonomy
    from qif.adapters.tire_yolo import TireYolo

    return TireYolo(TYRE_ROOT, taxonomy.load(ROOT / "taxonomy" / "tire.yaml"))


def _cells():
    from qif import taxonomy
    from qif.adapters.battery_unroll import BatteryUnroll

    return BatteryUnroll(CELL_ROOT, taxonomy.load(ROOT / "taxonomy" / "battery.yaml"))


def _tyre_image(ad, key: str) -> np.ndarray:
    # copy：PIL 出来的数组是只读的，cv2 画字会拒绝
    return np.array(Image.open(ad.sample(key).image.path).convert("L"), dtype=np.uint8)


def _pick(ad, split: str, predicate, limit: int = 400) -> str:
    """确定性选样：按 key 排序取第一张满足条件的，不随机。"""
    for key in ad.splits()[split][:limit]:
        if predicate(ad, key):
            return key
    raise SystemExit(f"没有找到满足条件的样本（{split}）")


def _iou(a, b) -> float:
    xx1, yy1 = max(a[0], b[0]), max(a[1], b[1])
    xx2, yy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, xx2 - xx1) * max(0.0, yy2 - yy1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


# ------------------------------------------------------------------- figures

def fig_02_first_scan() -> list[dict]:
    """第 2 章：读者见到的第一张真实轮胎 X 光片，原样、不标注。"""
    ad = _tyre()
    key = _pick(ad, "test", lambda a, k: a.sample(k).image.width == 480)
    panel = _panel(_tyre_image(ad, key), "轮胎 X 光片 · 480×480 · 原始尺寸，未裁未标注",
                   f"{key}")
    return [_save("02-first-tire-scan.png", panel, refs=["R1"], native="480x480",
                  note="第一张真实轮胎 X 光片，原尺寸，未裁未标注",
                  params={"sample": key, "split": "test"})]


def fig_03_cord_texture() -> list[dict]:
    """第 3 章：帘线纹理在真实图上是什么样子，以及 480 px 的图放大后能看见多少。"""
    ad = _tyre()
    key = _pick(ad, "test", lambda a, k: a.sample(k).image.width == 480)
    img = _tyre_image(ad, key)
    h, w = img.shape
    y0, x0 = h // 2 - 60, w // 2 - 60
    crop = img[y0:y0 + 120, x0:x0 + 120]
    zoom = cv2.resize(crop, (480, 480), interpolation=cv2.INTER_NEAREST)

    marked = _rgb(img)
    cv2.rectangle(marked, (x0, y0), (x0 + 120, y0 + 120), _bgr(GREEN), 2)
    left = _panel(marked, "原图 480×480，绿框是取块位置")
    right = _panel(zoom, "取块 120×120，最近邻放大 4 倍", "放大只让像素变大，不增加信息")
    return [_save("03-cord-texture-zoom.png", _hstack([left, right]), refs=["R1"],
                  native="480x480",
                  note="左：原图与取块位置；右：取块最近邻放大 4 倍，只看纹理，不代表更高分辨率",
                  params={"sample": key, "crop": [x0, y0, 120, 120], "zoom": 4,
                          "interpolation": "nearest"})]


def fig_04_defect_families() -> list[dict]:
    """第 4 章：四类缺陷各一张真图，绿框是数据集自带的框。"""
    ad = _tyre()
    classes = ["open", "cords_defects", "impurity", "belt_cuobian"]
    panels, used = [], {}
    for cls in classes:
        key = _pick(ad, "test", lambda a, k, c=cls: any(b.cls == c for b in a.sample(k).boxes))
        img = _tyre_image(ad, key)
        H, W = img.shape
        rgb = _rgb(img)
        for b in ad.sample(key).boxes:
            if b.cls == cls:
                _box(rgb, (b.x1 * W, b.y1 * H, b.x2 * W, b.y2 * H), _bgr(GREEN))
                break
        panels.append(_panel(rgb, cls, key))
        used[cls] = key
    panels = _uniform([_fit(x, 360) for x in panels])
    grid = _vstack([_hstack(panels[:2]), _hstack(panels[2:])])
    return [_save("04-defect-families.png", grid, refs=["R1"], native="480x480",
                  note="四类标注缺陷各一张真实图，绿框来自数据集标注（每图 1 框）",
                  params={"samples": used, "split": "test"})]


def fig_05_three_geometries() -> list[dict]:
    """第 5 章：三种成像几何各一张，按原生尺寸并置。

    焊缝那张要挑一张有结构的：RIAWELC 里有不少接近空白的裁块，随手取第一张
    会得到一块灰板。这里按灰度标准差取最"有内容"的一张（确定性排序）。
    """
    ad = _tyre()
    tyre_key = _pick(ad, "test", lambda a, k: a.sample(k).image.width == 480)
    tyre = _panel(_fit(_tyre_image(ad, tyre_key), 400), "轮胎 · 条带展开", f"原生 480×480")

    cand = sorted(WELD_ROOT.glob("DB - Copy/testing/*/*.png"))[:200]
    scored = [(float(np.asarray(Image.open(f).convert("L")).std()), f) for f in cand]
    weld_file = max(scored, key=lambda x: x[0])[1]
    weld_img = np.array(Image.open(weld_file).convert("L"))
    weld = _panel(_fit(weld_img, 400), "焊缝 · 平板裁块", "原生 227×227")

    cells = _cells()
    cell_key = _pick(cells, "test", lambda a, k: a.sample(k).meta["cell_type"] == "NMC")
    cell_img = _fit(_rgb(cells.load_image(cell_key)), 400)
    h, w = cell_img.shape[:2]
    LIGHT = (150, 255, 160)
    cv2.arrowedLine(cell_img, (30, h - 26), (170, h - 26), LIGHT, 3, tipLength=0.08)
    cv2.arrowedLine(cell_img, (w - 40, h - 120), (w - 40, h - 260), LIGHT, 3, tipLength=0.08)
    _text(cell_img, "列 = 半径 →", (30, h - 70), 20, LIGHT)
    _text(cell_img, "行 = 角度 ↑", (w - 168, h - 292), 20, LIGHT)
    cell = _panel(cell_img, "电芯 · 极坐标展开", "原生 1024×1024，行=角度 列=半径")
    return [_save("05-three-geometries.png", _hstack(_uniform([tyre, weld, cell])),
                  refs=["R1", "R14", "R15"],
                  native="480x480 / 227x227 / 1024x1024",
                  note="三种成像几何并置：条带展开、平板裁块、极坐标展开（行角度、列半径）",
                  params={"tyre": tyre_key, "weld": weld_file.name, "cell": cell_key,
                          "weld_choice": "max grey std among first 200 testing crops"})]


def fig_06_window_levels() -> list[dict]:
    """第 6 章：同一张真实图的三种窗宽窗位，说明「灰度可调，厚度不可调」。"""
    ad = _tyre()
    key = _pick(ad, "test", lambda a, k: a.sample(k).image.width == 480)
    img = _tyre_image(ad, key).astype(np.float32)
    p2, p98 = float(np.percentile(img, 2)), float(np.percentile(img, 98))
    mid = 0.5 * (p2 + p98)
    panels = []
    for frac, name in ((1.0, "窗宽=全范围"), (0.45, "窗宽=45%"), (0.18, "窗宽=18%")):
        w = max(1.0, (p98 - p2) * frac)
        lo, hi = mid - w / 2, mid + w / 2
        out = np.clip((img - lo) / (hi - lo) * 255, 0, 255).astype(np.uint8)
        panels.append(_panel(out, name, f"窗口 {lo:.0f}–{hi:.0f}"))
    panels = [_fit(x, 360) for x in panels]
    return [_save("06-window-levels.png", _hstack(_uniform(panels)), refs=["R1"], native="480x480",
                  note="同一张图三种窗宽：显示变了，像素里的信息没变，厚度更不能从灰度直接读",
                  params={"sample": key, "percentile": [2, 98],
                          "windows": [1.0, 0.45, 0.18], "method": "linear clip to 0..255"})]


def fig_07_abc_coverage() -> list[dict]:
    """第 7 章：三类检查项在公开数据上的真实覆盖——A 有样本，B 有标度，C 只剩层可见。"""
    ad = _tyre()
    a_key = _pick(ad, "test", lambda a, k: len(a.sample(k).boxes) > 0)
    a_img = _tyre_image(ad, a_key)
    H, W = a_img.shape
    a_rgb = _rgb(a_img)
    b0 = ad.sample(a_key).boxes[0]
    _box(a_rgb, (b0.x1 * W, b0.y1 * H, b0.x2 * W, b0.y2 * H), _bgr(GREEN))
    a_panel = _panel(a_rgb, "A 类 · 找东西", "有真实框标注")

    from qif.evaluate import measure as me

    cells = _cells()
    b_key = _pick(cells, "test", lambda a, k: a.sample(k).meta["cell_type"] == "NMC")
    b_img = _rgb(cells.load_image(b_key))
    mask = cells.load_label(b_key)
    for c in me.line_centres(mask[512]):
        cv2.line(b_img, (int(c), 0), (int(c), 1023), _bgr(GREEN), 1)
    ref = me.winding_stats(mask, cells.um_per_col)
    b_panel = _panel(b_img, "B 类 · 量尺寸", f"绿线=标注的绕组线，间距 {ref['pitch_um']:.0f} µm")

    band = _rgb(cells.load_image(b_key)[:, 180:420])
    band = cv2.resize(band, (480, 512), interpolation=cv2.INTER_NEAREST)
    c_panel = _panel(band, "C 类 · 判结构", "层界可数，但没有缺陷标注")

    panels = [_fit(x, 400) for x in (a_panel, b_panel, c_panel)]
    return [_save("07-abc-coverage.png", _hstack(_uniform(panels)), refs=["R1", "R15"],
                  native="480x480 / 1024x1024",
                  note="A 类有真实标注；B 类可量（绿线为标签线位置）；C 类的层在电池展开图上可见却无缺陷标注",
                  params={"a": a_key, "b": b_key, "band_cols": [180, 420], "zoom": 2})]


def fig_09_bit_depth() -> list[dict]:
    """第 9 章：把真实 8 bit 图重量化到 4 与 6 bit，看位深到底损失了什么。"""
    ad = _tyre()
    key = _pick(ad, "test", lambda a, k: a.sample(k).image.width == 480)
    img = _tyre_image(ad, key)
    y0, x0 = 140, 160
    crop = img[y0:y0 + 200, x0:x0 + 200]
    panels = []
    for bits in (8, 6, 4):
        levels = 2 ** bits
        q = np.round(crop.astype(np.float32) / 255 * (levels - 1)) / (levels - 1) * 255
        big = cv2.resize(q.astype(np.uint8), (400, 400), interpolation=cv2.INTER_NEAREST)
        panels.append(_panel(big, f"{bits} bit", f"{levels} 级灰度"))
    return [_save("09-bit-depth.png", _hstack(_uniform(panels)), refs=["R1"], native="480x480",
                  note="真实 8 bit 图重量化到 8/6/4 bit，200x200 取块最近邻放大 2 倍；原始数据没有更高位深可供对照",
                  params={"sample": key, "crop": [x0, y0, 200, 200], "bits": [8, 6, 4], "zoom": 2})]


def fig_11_cord_spectrum() -> list[dict]:
    """第 11 章：帘线是周期信号——真实取块的频谱与主峰。"""
    ad = _tyre()
    key = _pick(ad, "test", lambda a, k: a.sample(k).image.width == 480)
    img = _tyre_image(ad, key).astype(np.float32)
    y0, x0, n = 160, 160, 192
    crop = img[y0:y0 + n, x0:x0 + n]
    crop = crop - crop.mean()
    win = np.outer(np.hanning(n), np.hanning(n))
    spec = np.abs(np.fft.fftshift(np.fft.fft2(crop * win)))
    logspec = np.log1p(spec)
    logspec = (logspec / logspec.max() * 255).astype(np.uint8)
    spec_rgb = cv2.cvtColor(cv2.applyColorMap(logspec, cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)
    s = logspec.copy()
    c = n // 2
    s[c - 12:c + 13, c - 12:c + 13] = 0
    py, px = np.unravel_index(int(np.argmax(s)), s.shape)
    dy, dx = int(py) - c, int(px) - c
    period = n / max(1e-6, float(np.hypot(dy, dx)))
    angle = float(np.degrees(np.arctan2(dy, dx)))
    cv2.circle(spec_rgb, (int(px), int(py)), 9, (255, 255, 255), 2)

    left = _panel(cv2.resize(crop.astype(np.uint8), (256, 256), interpolation=cv2.INTER_NEAREST),
                  f"取块 {n}×{n}", "真实帘线纹理")
    right = _panel(spec_rgb, "对数幅度谱", f"主峰：周期 {period:.1f} px，方向 {angle:.0f}°")
    return [_save("11-cord-spectrum.png", _hstack(_uniform([left, right])), refs=["R1"], native="480x480",
                  note="左：真实取块；右：对数幅度谱，白圈为主峰——周期与角度就是能直接从频谱读出的两个数",
                  params={"sample": key, "crop": [x0, y0, n], "window": "hann",
                          "peak": {"period_px": round(period, 2), "angle_deg": round(angle, 1)}})]


def fig_12_subpixel_fit() -> list[dict]:
    """第 12 章：亚像素不是魔法——真实标注框边缘的灰度剖面与 50% 交点。"""
    ad = _tyre()
    key = _pick(ad, "test", lambda a, k: len(a.sample(k).boxes) > 0)
    img = _tyre_image(ad, key).astype(np.float32)
    b = max(ad.sample(key).boxes, key=lambda x: x.area)
    H, W = img.shape
    x1, y1, x2, y2 = b.x1 * W, b.y1 * H, b.x2 * W, b.y2 * H
    row = min(max(int(round((y1 + y2) / 2)), 30), H - 31)
    # 取框左边缘两侧各 25 列：交点在剖面中间，不在画面边上
    x_start = int(round(x1)) - 25
    x_start = min(max(x_start, 2), W - 52)
    prof = img[row, x_start:x_start + 50]
    lo, hi = float(prof.min()), float(prof.max())
    half = 0.5 * (lo + hi)
    cross = None
    for i in range(len(prof) - 1):
        if (prof[i] - half) * (prof[i + 1] - half) <= 0:
            f = (half - prof[i]) / (prof[i + 1] - prof[i] + 1e-9)
            cross = i + f
            break

    crop = _rgb(np.array(img[row - 30:row + 30, x_start:x_start + 50], dtype=np.uint8))
    cv2.line(crop, (0, 30), (49, 30), _bgr(GREEN), 1)
    crop_panel = _panel(cv2.resize(crop, (400, 480), interpolation=cv2.INTER_NEAREST),
                        "取的这一行与 50 列", f"第 {row} 行，第 {x_start}–{x_start+49} 列")

    plot_h, plot_w = 320, 560
    plot = np.full((plot_h, plot_w, 3), 255, np.uint8)
    norm = (prof - lo) / max(1e-6, hi - lo)
    xs = np.linspace(50, plot_w - 30, len(prof))
    ys = plot_h - 45 - norm * (plot_h - 95)
    for i in range(len(prof) - 1):
        cv2.line(plot, (int(xs[i]), int(ys[i])), (int(xs[i + 1]), int(ys[i + 1])), (60, 60, 60), 2)
    yh = int(plot_h - 45 - 0.5 * (plot_h - 95))
    cv2.line(plot, (50, yh), (plot_w - 30, yh), _bgr(GREEN), 1)
    if cross is not None:
        cx = int(xs[int(cross)] + (xs[1] - xs[0]) * (cross - int(cross)))
        cv2.line(plot, (cx, 45), (cx, plot_h - 45), _bgr(BLUE), 2)
        _text(plot, f"50% 交点 · 第 {x_start + cross:.2f} 列", (min(cx + 6, plot_w - 240), 30), 18, BLUE)
    plot_panel = _panel(plot, "这一段的灰度剖面", "横轴 50 列，纵轴归一化；绿线是 50%，蓝线是它落在哪一列")
    return [_save("12-subpixel-fit.png", _vstack(_uniform([crop_panel, plot_panel])),
                  refs=["R1"], native="480x480",
                  note="上：真实图里跨过标注框左边的一行；下：这 50 列的灰度剖面与 50% 交点——亚像素定位的对象就是这条曲线",
                  params={"sample": key, "row": row, "x_start": x_start, "width": 50,
                          "threshold": "50% of local min..max",
                          "crossing_col": round(float(x_start) + float(cross or 0), 3)})]


def fig_19_predictions() -> list[dict]:
    """第 19 章：真实检测器在工作点上的输出——命中、假框、漏检同框。"""
    import torch

    from qif.infer import ground_truth, predict
    from qif.models.centernet_lite import CenterNetLite

    ad = _tyre()
    keys = ad.splits()["test"][:60]
    blob = torch.load(DET_CKPT, map_location="cpu")
    model = CenterNetLite(num_classes=blob["num_classes"], width=blob["width"])
    model.load_state_dict(blob["model"])
    model.eval()
    preds = predict(model, ad, keys, size=480, device="cpu")
    gts = ground_truth(ad, keys, 480, {n: i for i, n in ad.tax.id_map.items()})

    # 工作点 0.49291 下召回只有 8.4%：优先找一张「至少命中一个、同时有错」的图，
    # 找不到再退到只有漏检的图。不为了图好看去降阈值。
    def score(i: int):
        pr = preds[i]
        boxes = pr["boxes"][pr["scores"] >= LAB_THRESHOLD]
        g = np.asarray(gts[i]).reshape(-1, 5)
        if len(g) == 0:
            return None
        matched = [False] * len(boxes)
        tp = 0
        for gb in g:
            for j, pb in enumerate(boxes):
                if not matched[j] and _iou(pb[:4], gb[:4]) > 0.5:
                    matched[j] = True
                    tp += 1
                    break
        fp, fn = len(boxes) - tp, len(g) - tp
        return (0 if tp else 1, abs(fp + fn - 2), -tp), (boxes, g, matched)

    best = None
    for i, k in enumerate(keys):
        s = score(i)
        if s is None:
            continue
        rank, payload = s
        if best is None or rank < best[0]:
            best = (rank, k, payload)
        if tp_wanted := (rank[0] == 0 and rank[1] <= 1):
            break
    if best is None:
        raise SystemExit("没有找到可用的测试图")
    _, best_key, payload = best
    boxes, g, matched = payload
    key = best_key
    img = _tyre_image(ad, key)
    H, W = img.shape
    panel = _rgb(img)
    sx, sy = W / 480.0, H / 480.0
    tp = 0
    for j, pb in enumerate(boxes):
        color = _bgr(GREEN) if matched[j] else _bgr(RED)
        tp += int(matched[j])
        _box(panel, (pb[0] * sx, pb[1] * sy, pb[2] * sx, pb[3] * sy), color,
             ("TP " if matched[j] else "FP ") + f"{pb[4]:.2f}")
    fn = 0
    for gb in g:
        hit = any(_iou(boxes[j][:4], gb[:4]) > 0.5 for j in range(len(boxes)) if matched[j])
        if not hit:
            fn += 1
            _box(panel, (gb[0] * sx, gb[1] * sy, gb[2] * sx, gb[3] * sy), _bgr(ORANGE), "FN")
    titled = _panel(panel, f"阈值 {LAB_THRESHOLD}（Lab 10）：绿=命中 红=假框 橙=漏检",
                    f"{key}   TP={tp}  FP={len(boxes)-tp}  FN={fn}")
    return [_save("19-predictions.png", titled, refs=["R1"], native="480x480",
                  note="真实检测器在 Lab 10 工作点上的输出：绿为命中、红为假框、橙为漏检；这张图上标注没被命中",
                  params={"sample": key, "checkpoint": str(DET_CKPT.relative_to(ROOT)),
                          "threshold": LAB_THRESHOLD, "iou": 0.5, "size": 480,
                          "tp": tp, "fp": len(boxes) - tp, "fn": fn})]


def fig_20_mask_overlay() -> list[dict]:
    """第 20 章：分割的输出与标注差在哪——GT 红色轮廓、预测绿色轮廓。"""
    import torch

    from qif import taxonomy
    from qif.adapters.ksdd2_mask import KSDD2Mask
    from qif.evaluate import segmentation as seg
    from qif.models.unet import UNet

    ad = KSDD2Mask(KSDD2_ROOT, taxonomy.load(ROOT / "taxonomy" / "ksdd2.yaml"))
    keys = [k for k in ad.splits()["test"] if ad.is_defective(k)][:3]
    item = seg.load_items(ad, keys[:1])[0]
    blob = torch.load(SEG_CKPT, map_location="cpu")
    model = UNet(base=16, in_ch=3)
    model.load_state_dict(blob)
    model.eval()
    prob = seg.predict_full(model, item, "cpu")
    pred = prob >= 0.5
    gt = item["mask"][:, : item["W"]] > 0
    img = np.array(item["img"][:, : item["W"]], dtype=np.uint8)   # 已经是 RGB
    # 这张 KSDD2 图原样很暗，轮廓看不见；按 1–99 百分位拉伸只为显示，图注里写明
    flat = img.reshape(-1, 3).mean(axis=1)
    lo, hi = float(np.percentile(flat, 1)), float(np.percentile(flat, 99))
    graded = np.clip((img.astype(np.float32) - lo) / max(1e-6, hi - lo) * 255, 0, 255).astype(np.uint8)
    # 转灰度再画轮廓：这张图是彩色表面图，但本章只看轮廓是否重合，灰度也把文件压到 300 KB 以内
    panel = _rgb(cv2.cvtColor(graded, cv2.COLOR_RGB2GRAY))
    for m, color in ((gt.astype(np.uint8), _bgr((255, 70, 70))), (pred.astype(np.uint8), _bgr((70, 230, 70)))):
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(panel, cnts, -1, color, 2)
    inter = float(np.logical_and(pred, gt).sum())
    dice = 2 * inter / max(1.0, float(pred.sum() + gt.sum()))
    titled = _panel(panel, f"红=标注 绿=预测 · Dice {dice:.3f}", keys[0])
    return [_save("20-mask-overlay.png", titled, refs=["R5"], native=f"{item['W']}x{item['H']}",
                  note="KSDD2 真实图上的标注轮廓与 U-Net 预测轮廓（显示：1–99 百分位拉伸后转灰度，只为看清轮廓）；两条线不重合的地方就是误差",
                  params={"sample": keys[0], "checkpoint": str(SEG_CKPT.relative_to(ROOT)),
                          "threshold": 0.5, "dice": round(dice, 4),
                          "display": "percentile stretch 1-99, shown in grey"})]


def fig_21_cord_phase() -> list[dict]:
    """第 21 章：两张不同轮胎的同尺度取块——帘线相位在正常样本之间就是不同的。"""
    ad = _tyre()
    picked: list[str] = []
    prefixes: set[str] = set()
    for key in ad.splits()["test"][:40]:
        prefix = key.split("-")[0]
        if prefix in prefixes:
            continue
        prefixes.add(prefix)
        picked.append(key)
        if len(picked) == 2:
            break
    panels = []
    for key in picked:
        img = _tyre_image(ad, key)
        crop = cv2.resize(img[200:320, 200:320], (360, 360), interpolation=cv2.INTER_NEAREST)
        rgb = _rgb(crop)
        cv2.line(rgb, (0, 0), (0, 359), _bgr(GREEN), 2)
        panels.append(_panel(rgb, key, "左缘绿线为同一参考，相位不同"))
    return [_save("21-cord-phase.png", _hstack(_uniform(panels)), refs=["R1"], native="480x480",
                  note="两张不同轮胎的同尺度取块：帘线相位在合格品之间本来就是随机的，所以相位不能当特征",
                  params={"samples": picked, "crop": [200, 200, 120, 120], "zoom": 3})]


def fig_28_winding() -> list[dict]:
    """第 28 章：电池绕组的两个峰族——标签标的是暗的那条，检测器容易锁错。"""
    from qif.evaluate import measure as me

    cells = _cells()
    key = _pick(cells, "test", lambda a, k: a.sample(k).meta["cell_type"] == "NMC")
    img = cells.load_image(key)
    mask = cells.load_label(key)
    row = 512
    band = cv2.resize(_rgb(np.array(img[row - 60:row + 60])), (1024, 300), interpolation=cv2.INTER_NEAREST)
    for c in me.line_centres(mask[row]):
        cv2.line(band, (int(c), 0), (int(c), 299), _bgr(GREEN), 1)
    top = _panel(band, "标注（绿线）：每条绕组里较暗的那条铜箔", f"{key}  第 {row} 行 ±60")

    band2 = cv2.resize(_rgb(np.array(img[row - 60:row + 60])), (1024, 300), interpolation=cv2.INTER_NEAREST)
    weak = me.detect_row(img[row], prominence=me.DEFAULT_PROMINENCE, family="weaker")
    strong = me.detect_row(img[row], prominence=me.DEFAULT_PROMINENCE, family="stronger")
    for c in strong:
        cv2.line(band2, (int(c), 0), (int(c), 299), _bgr(RED), 1)
    for c in weak:
        cv2.line(band2, (int(c), 0), (int(c), 299), _bgr(GREEN), 1)
    bottom = _panel(band2, "检测：绿=弱峰族 红=强峰族", "红族整体偏移半个间距——锁错族，间距看着仍合理")
    return [_save("28-winding-two-families.png", _vstack(_uniform([top, bottom])), refs=["R15"],
                  native="1024x1024",
                  note="同一行：上为标注线（每条绕组里较暗的铜箔），下为检测器取到的两族位置，红族整体偏移半个间距",
                  params={"sample": key, "row": row, "band": [row - 60, row + 60],
                          "prominence": me.DEFAULT_PROMINENCE,
                          "weak": [round(float(x), 1) for x in weak[:12]],
                          "strong": [round(float(x), 1) for x in strong[:12]]})]


def fig_16_tile_crossing() -> list[dict]:
    """第 16 章：一个真实缺陷横跨两块切片，两块各自只看到一部分。

    公开图只有 480 px，放不下书里 512 的块，所以整条链按同一比例缩到
    tile 224 / stride 168（重叠 56，仍是 25%），起点算法与 labs/09 的
    `starts()` 一致：块数按 stride 定，均匀摊开。图注写明这是缩尺示例。
    """
    ad = _tyre()
    TILE, STRIDE = 224, 168
    W = H = 480

    def starts(length: int) -> list[int]:
        if length <= TILE:
            return [0]
        n = int(np.ceil((length - TILE) / STRIDE)) + 1
        return [int(round(i * (length - TILE) / (n - 1))) for i in range(n)]

    def ioa(x1, y1, x2, y2, tile) -> float:
        tx1, ty1, tx2, ty2 = tile
        iw = max(0.0, min(x2, tx2) - max(x1, tx1))
        ih = max(0.0, min(y2, ty2) - max(y1, ty1))
        area = max(1e-6, (x2 - x1) * (y2 - y1))
        return iw * ih / area

    xs, ys = starts(W), starts(H)
    tiles = [(x, y, x + TILE, y + TILE) for y in ys for x in xs]

    # 选样与选块都确定性：按 key 排序，取第一个「框被竖直网格线切过」的样本
    key = best = None
    for k in ad.splits()["test"][:200]:
        s = ad.sample(k)
        if s.image.width != W:
            continue
        for b in s.boxes:
            x1, y1, x2, y2 = b.x1 * W, b.y1 * H, b.x2 * W, b.y2 * H
            bw, bh = x2 - x1, y2 - y1
            # 要一块「紧凑」的缺陷：横贯整幅的长条框跨不跨块没意义
            if not (0.03 * W < bw < 0.45 * W and 0.03 * H < bh < 0.45 * H):
                continue
            if any(x1 + 3 < tx < x2 - 3 for tx in xs[1:]):
                pair = sorted(
                    ((ioa(x1, y1, x2, y2, tl), tl) for tl in tiles
                     if 0.2 < ioa(x1, y1, x2, y2, tl) < 0.8),
                    key=lambda t: -t[0],
                )[:2]
                if len(pair) == 2:
                    key, best = k, (b, (x1, y1, x2, y2), pair)
                    break
        if key:
            break
    if key is None:
        raise SystemExit("没有找到跨切片的标注框（第 16 章那张图）")

    box, xyxy, pair = best
    img = _tyre_image(ad, key)
    full = _rgb(img)
    for tl in tiles:                                  # 全部网格：细灰线
        cv2.rectangle(full, (tl[0], tl[1]), (tl[2] - 1, tl[3] - 1), _bgr((200, 200, 200)), 1)
    for _, tl in pair:                                # 两块只看到一部分的块
        cv2.rectangle(full, (tl[0], tl[1]), (tl[2] - 1, tl[3] - 1), _bgr(ORANGE), 2)
    x1, y1, x2, y2 = [int(round(v)) for v in xyxy]
    cv2.rectangle(full, (x1, y1), (x2, y2), _bgr(GREEN), 2)
    lx, ly = min(x1 + 2, W - 40), (y1 - 20 if y1 > 26 else y1 + 2)
    cv2.rectangle(full, (lx - 3, ly - 2), (lx + 34, ly + 18), (255, 255, 255), -1)
    _text(full, "缺陷", (lx, ly), 14, GREEN)
    panels = [_panel(full, "原图 480×480", f"tile 224 / stride 168（重叠 56），共 {len(tiles)} 块")]

    for i, (val, tl) in enumerate(pair):
        crop = np.array(img[tl[1]:tl[3], tl[0]:tl[2]], dtype=np.uint8)
        rgb = _rgb(crop)
        lx1, ly1 = max(0, x1 - tl[0]), max(0, y1 - tl[1])
        lx2 = min(TILE - 1, x2 - tl[0])
        ly2 = min(TILE - 1, y2 - tl[1])
        cv2.rectangle(rgb, (lx1, ly1), (lx2, ly2), _bgr(GREEN), 2)
        panels.append(_panel(rgb, f"块 {'AB'[i]} · 这块含缺陷的 {val:.0%}", "框的其余部分在另一块里"))

    panels = _uniform([_fit(x, 320) for x in panels])
    grid = _hstack(panels)
    return [_save("16-tile-crossing.png", grid, refs=["R1"], native="480x480",
                  note="一个真实缺陷横跨两块切片，两块各自只看到一部分（tile 224 / stride 168 为 480 px 公开图的缩尺示例）",
                  params={"sample": key, "tile": TILE, "stride": STRIDE,
                          "ioa": [round(v, 3) for v, _ in pair],
                          "box": [round(v, 1) for v in xyxy]})]


FIGURES = {
    "02": fig_02_first_scan,
    "03": fig_03_cord_texture,
    "04": fig_04_defect_families,
    "05": fig_05_three_geometries,
    "06": fig_06_window_levels,
    "07": fig_07_abc_coverage,
    "09": fig_09_bit_depth,
    "11": fig_11_cord_spectrum,
    "12": fig_12_subpixel_fit,
    "16": fig_16_tile_crossing,
    "19": fig_19_predictions,
    "20": fig_20_mask_overlay,
    "21": fig_21_cord_phase,
    "28": fig_28_winding,
}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--only", default=None, help="只重建某一张，例如 04")
    a = ap.parse_args(argv)

    targets = {a.only: FIGURES[a.only]} if a.only else FIGURES
    manifest_path = OUT / "manifest.json"
    old = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {"figures": []}
    keep = [f for f in old["figures"] if f["name"].split("-")[0] not in targets]

    entries = list(keep)
    total = 0
    for tag, fn in targets.items():
        for e in fn():
            entries.append(e)
            total += e["bytes"]
            print(f"  {e['name']:32} {e['bytes']/1024:6.1f} KB  refs={','.join(e['refs'])}")
    entries.sort(key=lambda e: e["name"])
    manifest_path.write_text(json.dumps({"generated_by": "scripts/figures.py",
                                         "font": {"path": _FONT_PATH,
                                                  "sha256": hashlib.sha256(Path(_FONT_PATH).read_bytes()).hexdigest()
                                                  if _FONT_PATH else ""},
                                         "figures": entries}, ensure_ascii=False, indent=1),
                             encoding="utf-8")
    print(f"{len(entries)} 张图，合计 {total/1024:.0f} KB → {manifest_path}")
    if total > 2_500_000:
        print("超过 2.5 MB 预算")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
