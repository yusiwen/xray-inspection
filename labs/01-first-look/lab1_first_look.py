#!/usr/bin/env python3
"""Lab 1：一张轮胎 X 光图 -> 直方图 PNG、缩略图、分区标注 JSON。

在仓库根执行：
    python3 labs/01-first-look/lab1_first_look.py data/raw/tire.png --out artifacts/01-first-look
    python3 labs/01-first-look/lab1_first_look.py --synthetic --out artifacts/01-first-look
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

# 断面方向（列）自上而下的七个带：key、起止比例、中文名
BANDS = [
    ("bead_upper", 0.00, 0.10, "胎圈区"),
    ("sidewall_upper", 0.10, 0.26, "胎侧"),
    ("carcass_upper", 0.26, 0.38, "帘布层区"),
    ("belt_tread", 0.38, 0.62, "带束层区与胎冠"),
    ("carcass_lower", 0.62, 0.74, "帘布层区"),
    ("sidewall_lower", 0.74, 0.90, "胎侧"),
    ("bead_lower", 0.90, 1.00, "胎圈区"),
]


def load_gray(path: Path) -> np.ndarray:
    """读成二维数组，保留原始位深。彩色图先转灰度并告警，绝不切通道。"""
    raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise SystemExit(f"读不到 {path}：路径错，或格式不被 OpenCV 支持")
    if raw.ndim == 3:
        print(f"warning    输入是 {raw.shape[2]} 通道，已用 BGR2GRAY 转换；不要用 [:,:,0] 当灰度")
        raw = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)
    rows, cols = raw.shape
    if cols > rows:  # 本书约定：行 = 周向（长边），列 = 断面
        raw = raw.T
        print(f"warning    输入宽于高（{cols} > {rows}），已转置成行 = 周向")
    return np.ascontiguousarray(raw)


def levels(a: np.ndarray) -> dict:
    """分位数与饱和占比：判断这张图能不能判，而不是靠眼睛。"""
    step = max(1, a.shape[0] // 2000, a.shape[1] // 2000)
    s = a[::step, ::step].astype(np.float64)
    p00, p01, p50, p99, p999 = np.percentile(s, [0.1, 1, 50, 99, 99.9])
    full = 65535.0 if a.dtype == np.uint16 else 255.0
    sat = float((s >= full).mean())
    span = (p999 - p00) / full
    if sat > 0.005:
        verdict = "饱和占比过高：降 mAs 或缩短曝光后重拍"
    elif span < 0.30:
        verdict = "动态范围不足：查平场是否过期、曝光是否偏低"
    elif span > 0.90:
        verdict = "接近满量程：注意削顶，缺陷边界会被压平"
    else:
        verdict = "可判"
    return {
        "p001": round(float(p00), 2), "p01": round(float(p01), 2), "p50": round(float(p50), 2),
        "p99": round(float(p99), 2), "p999": round(float(p999), 2),
        "full_scale": full, "span_fraction": round(float(span), 4),
        "saturated_fraction": round(sat, 6), "verdict": verdict,
    }


def to8(a: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """按分位数拉伸到 8 位。lo/hi 来自 levels()，所以是确定性的。"""
    scaled = (a.astype(np.float32) - lo) * (255.0 / max(hi - lo, 1e-6))
    return np.clip(scaled, 0, 255).astype(np.uint8)


def stretch_thumbnail(a: np.ndarray, lo: float, hi: float, max_side: int = 1024) -> np.ndarray:
    rows, cols = a.shape
    scale = max_side / max(rows, cols)
    size = (max(1, round(cols * scale)), max(1, round(rows * scale)))
    return cv2.resize(to8(a, lo, hi), size, interpolation=cv2.INTER_AREA)


def zone_rows(a: np.ndarray) -> list[dict]:
    """按列切七个带，每带给中位数与 p5/p95（原始灰度，不做拉伸）。"""
    rows, cols = a.shape
    out, prev = [], 0
    for key, x0, x1, label in BANDS:
        c0, c1 = int(round(x0 * cols)), int(round(x1 * cols))
        block = a[:: max(1, rows // 1500), c0:max(c1, c0 + 1)].astype(np.float64)
        out.append({
            "name": key, "label": label, "x0": x0, "x1": x1, "col0": c0, "col1": c1,
            "median": round(float(np.median(block)), 1),
            "p05": round(float(np.percentile(block, 5)), 1),
            "p95": round(float(np.percentile(block, 95)), 1),
        })
        assert c0 == prev, "分区必须首尾相接"
        prev = c1
    assert prev == cols, "分区必须覆盖整个断面"
    return out


def draw_histogram(img8: np.ndarray, out: Path) -> tuple[int, int]:
    hist = np.bincount(img8.ravel(), minlength=256).astype(np.float64)
    bar = (np.log1p(hist) / np.log1p(hist).max() * 200).astype(np.int32)
    canvas = np.full((240, 256, 3), 255, np.uint8)
    for x in range(256):
        cv2.line(canvas, (x, 235), (x, 235 - int(bar[x])), (60, 60, 60), 1)
    canvas = cv2.resize(canvas, (1024, 960), interpolation=cv2.INTER_NEAREST)
    pil = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil)
    draw.text((12, 12), "log count vs level 0..255 (after percentile stretch)", fill=(0, 0, 0))
    pil.save(out)
    return pil.size


def synthetic(rows: int = 2400, cols: int = 760) -> np.ndarray:
    """没有真实数据时的替身：有断面厚度、带束层交叉帘线、胎体帘线、胎圈钢丝。"""
    rng = np.random.default_rng(0)
    y = np.arange(rows, dtype=np.float64)[:, None]
    x = np.arange(cols, dtype=np.float64)[None, :]
    img = np.full((rows, cols), 62000.0)
    img -= 13000.0 + 12000.0 * np.exp(-((x - cols / 2) ** 2) / (2 * (cols * 0.34) ** 2))
    img -= 3000.0 * np.sin(2 * np.pi * y / 900.0)
    belt = np.abs(x - cols / 2) < cols * 0.22
    for ang in (22.0, -22.0):
        phase = 2 * np.pi * (y + np.tan(np.deg2rad(ang)) * x) / 17.0
        img -= 15000.0 * (0.5 + 0.5 * np.cos(phase)) ** 8 * belt
    carcass = (np.abs(x - cols / 2) > cols * 0.30) & (np.abs(x - cols / 2) < cols * 0.44)
    img -= 7000.0 * (0.5 + 0.5 * np.cos(2 * np.pi * x / 9.0)) ** 6 * carcass
    bead = (x < cols * 0.10) | (x > cols * 0.90)
    img -= 22000.0 * (0.5 + 0.5 * np.cos(2 * np.pi * x / 26.0)) ** 4 * bead
    img += rng.normal(0, 200, (rows, cols))
    return np.clip(img, 0, 65535).astype(np.uint16)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("image", nargs="?", help="输入图；配合 --synthetic 时可省略")
    ap.add_argument("--synthetic", action="store_true", help="生成一张合成图当输入")
    ap.add_argument("--out", default="artifacts/01-first-look", help="输出目录")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    if args.synthetic:
        gray, src, sha = synthetic(), "synthetic", ""
    else:
        if not args.image:
            raise SystemExit("给一张图，或加 --synthetic")
        p = Path(args.image)
        gray, src, sha = load_gray(p), str(p), hashlib.sha256(p.read_bytes()).hexdigest()

    lv = levels(gray)
    thumb = stretch_thumbnail(gray, lv["p01"], lv["p99"])
    cv2.imwrite(str(out / "thumb.png"), thumb)
    hist_size = draw_histogram(to8(gray, lv["p01"], lv["p99"]), out / "histogram.png")
    zones = zone_rows(gray)

    report = {
        "input": {"source": src, "sha256": sha, "dtype": str(gray.dtype),
                  "shape": list(gray.shape), "axes": {"rows": "周向", "cols": "断面"}},
        "levels": lv, "zones": zones,
    }
    (out / "zones.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print(f"input      {src}  {gray.shape[1]} x {gray.shape[0]}  {gray.dtype}  rows=周向 cols=断面")
    print(f"levels     p0.1={lv['p001']}  p50={lv['p50']}  p99.9={lv['p999']}  "
          f"span={lv['span_fraction']:.2f}  sat={lv['saturated_fraction']:.4f}")
    print(f"verdict    {lv['verdict']}")
    print(f"zones      {len(zones)} 段  {zones[0]['col0']}..{zones[-1]['col1']} 列  "
          f"belt_med={zones[3]['median']}")
    print(f"wrote      {out}/histogram.png  {hist_size[0]}x{hist_size[1]}")
    print(f"wrote      {out}/thumb.png  {thumb.shape[1]}x{thumb.shape[0]}")
    print(f"wrote      {out}/zones.json  {(out / 'zones.json').stat().st_size} B")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
