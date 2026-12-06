"""最小判定系统：一张展开图进，JSON 判定 + 标注图 + 报告出。

用法：
    python3 lab15_min_system.py --selftest             # 合成 5 张图，跑通整条链路并自检
    python3 lab15_min_system.py path/to/img.png        # 跑一张真图
    python3 lab15_min_system.py --batch dir/           # 跑一个目录，打印结论分布
    python3 lab15_min_system.py path/to/img.png --observe   # 降级：只记录，不拦
依赖：numpy、opencv-python。产物：out/results/*.json、*_marked.png、*_report.md。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

MM_PER_PX = 0.2  # 像素当量，来自标定记录 calib-2026-11.yaml

SPEC = {
    "spec": "12R22.5-16PR",
    "checks": [
        {"id": "splice_gap", "name": "接头开口", "unit": "mm", "cmp": "≤",
         "roi": [200, 150, 280, 240], "limit": 1.0, "warn_at": 0.8},
        {"id": "belt_offset", "name": "带束层偏移", "unit": "mm", "cmp": "±",
         "roi": [40, 100, 200, 320], "ref_edge": 140, "limit": 1.5, "warn_at": 1.0},
        {"id": "edge_serration", "name": "边部锯齿", "unit": "mm", "cmp": "≤",
         "roi": [40, 200, 200, 320], "limit": 1.0, "warn_at": 0.7},
    ],
}


def _sigma(prof: np.ndarray) -> float:
    """用二阶差分的稳健估计量测噪声，避免把台阶本身当成噪声。"""
    d = np.diff(prof, 2)
    return float(np.median(np.abs(d)) / 0.6745 / np.sqrt(6.0)) or 1e-6


def _subpix(prof: np.ndarray, i: int, level: float, upward: bool) -> float:
    """在 i 与相邻点之间对 level 做线性插值，返回亚像素下标。"""
    j = min(max(i + (1 if upward else -1), 0), len(prof) - 1)
    a, b = float(prof[i]), float(prof[j])
    if b == a:
        return float(i)
    return i + (level - a) / (b - a) * (j - i)


def measure_gap(g: np.ndarray, roi: list[int], mmpp: float):
    """接头开口：ROI 内按列求均值，取亮缝的半高宽（FWHM）。"""
    x0, y0, x1, y1 = roi
    prof = g[y0:y1, x0:x1].mean(axis=0)
    if prof.size < 8:
        return None, None
    base = float(np.percentile(prof, 20))
    hi = float(prof.max())
    half = (base + hi) / 2.0
    above = np.flatnonzero(prof > half)
    if above.size == 0 or hi - base < 8 * _sigma(prof):
        return None, None  # 对比度不足 8σ，拒测而不是硬给一个数
    left, right = int(above[0]), int(above[-1])
    if left == 0 or right == prof.size - 1:
        return None, None
    xl = _subpix(prof, left, half, upward=False)
    xr = _subpix(prof, right, half, upward=True)
    return (xr - xl) * mmpp, [int(x0 + xl), y0, int(x0 + xr) + 1, y1]


def measure_belt_offset(g: np.ndarray, roi: list[int], ref_edge: int, mmpp: float):
    """带束层偏移：ROI 内按行求均值，找暗带上边缘，与模板参考边比差。"""
    x0, y0, x1, y1 = roi
    prof = g[y0:y1, x0:x1].mean(axis=1)
    prof = cv2.GaussianBlur(prof.reshape(-1, 1), (1, 9), 0).ravel()
    base = float(np.percentile(prof, 90))
    lo = float(prof.min())
    if base - lo < 8 * _sigma(prof):
        return None, None
    half = (base + lo) / 2.0
    below = np.flatnonzero(prof < half)
    if below.size == 0 or below[0] == 0:
        return None, None
    top = _subpix(prof, int(below[0]), half, upward=False)
    abs_top = y0 + top
    off = (abs_top - ref_edge) * mmpp
    return off, [x0, int(abs_top) - 4, x1, int(abs_top) + 4]


def measure_serration(g: np.ndarray, roi: list[int], mmpp: float):
    """边部锯齿：逐列找暗带下边缘，去掉慢变趋势，取 P95-P5 作起伏幅度。"""
    x0, y0, x1, y1 = roi
    edge = []
    for x in range(x0, x1):
        col = g[y0:y1, x].astype(float)
        col = cv2.GaussianBlur(col.reshape(-1, 1), (1, 5), 0).ravel()
        base = float(np.percentile(col, 95))
        lo = float(col.min())
        if base - lo < 8 * _sigma(col):
            edge.append(np.nan)
            continue
        half = (base + lo) / 2.0
        below = np.flatnonzero(col < half)
        if below.size == 0 or below[-1] >= col.size - 1:
            edge.append(np.nan)
            continue
        edge.append(y0 + _subpix(col, int(below[-1]), half, upward=True))
    e = np.asarray(edge, dtype=float)
    if not np.isfinite(e).any() or np.isnan(e).mean() > 0.2:
        return None, None
    idx = np.arange(e.size)
    ok = np.isfinite(e)
    e = np.interp(idx, idx[ok], e[ok])
    # 二次多项式去掉胎体轮廓的慢变，保留 5–25 mm 波长带的起伏
    trend = np.polyval(np.polyfit(idx, e, 2), idx)
    resid = e - trend
    inner = resid[25:-25] if resid.size > 60 else resid
    amp = (np.percentile(inner, 95) - np.percentile(inner, 5)) * mmpp
    return float(amp), [x0, int(np.nanmin(e)) - 2, x1, int(np.nanmax(e)) + 2]


def level_of(value: float | None, chk: dict) -> str:
    if value is None:
        return "unmeasured"
    v = abs(value) if chk["id"] == "belt_offset" else value
    if v > chk["limit"]:
        return "ng"
    if v > chk["warn_at"]:
        return "warn"
    return "ok"


def run_one(img_path: Path, out_dir: Path, observe: bool = False) -> dict:
    g = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    if g is None:
        raise SystemExit(f"读不到图：{img_path}")
    mea = {
        "splice_gap": lambda c: measure_gap(g, c["roi"], MM_PER_PX),
        "belt_offset": lambda c: measure_belt_offset(g, c["roi"], c["ref_edge"], MM_PER_PX),
        "edge_serration": lambda c: measure_serration(g, c["roi"], MM_PER_PX),
    }
    checks = []
    for c in SPEC["checks"]:
        val, box = mea[c["id"]](c)
        checks.append({
            "id": c["id"], "name": c["name"],
            "value": None if val is None else round(float(val), 2),
            "unit": c["unit"], "limit": c["limit"], "cmp": c["cmp"],
            "level": level_of(val, c), "evidence": box,
        })
    levels = [c["level"] for c in checks]
    if observe:  # 设备不稳时的整体降级：只记录，不拦
        verdict, grade = "复核", "观察·设备降级"
    elif "ng" in levels:
        verdict, grade = "不合格", "严重·拦"
    elif "warn" in levels or "unmeasured" in levels:
        verdict, grade = "复核", "轻微·复核"
    else:
        verdict, grade = "合格", "无"
    rec = {"image": img_path.name, "spec": SPEC["spec"], "pixel_mm": MM_PER_PX,
           "verdict": verdict, "grade": grade, "checks": checks,
           "version": {"config": "spec-12R22.5.yaml@3", "code": "lab15-1.0"}}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{img_path.stem}.json").write_text(
        json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
    color = {"不合格": (0, 0, 255), "复核": (0, 165, 255), "合格": (0, 160, 0)}[verdict]
    vis = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
    for c in checks:
        if c["evidence"] is None:
            continue
        x0, y0, x1, y1 = c["evidence"]
        cc = {"ng": (0, 0, 255), "warn": (0, 165, 255),
              "unmeasured": (255, 0, 255), "ok": (0, 160, 0)}[c["level"]]
        cv2.rectangle(vis, (x0, y0), (x1, y1), cc, 1)
        s = "NA" if c["value"] is None else f"{c['value']:.2f}"
        tx = min(x0, vis.shape[1] - 130)          # 别让标签跑出右边界
        mark = {"≤": "<=", "±": "+/-"}.get(c["cmp"], c["cmp"])   # Hershey 没有 ≤ 与 ±
        cv2.putText(vis, f"{c['id']} {s}/{mark}{c['limit']}", (tx, max(y0 - 4, 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, cc, 1, cv2.LINE_AA)
    tag = {"不合格": "NG", "复核": "REVIEW", "合格": "OK"}[verdict]   # Hershey 字体无中文
    cv2.putText(vis, f"{tag}  {img_path.name}", (6, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)
    cv2.imwrite(str(out_dir / f"{img_path.stem}_marked.png"), vis)
    lines = [f"# 判定报告 · {img_path.name}", "",
             f"- 规格：{SPEC['spec']}", f"- 结论：**{verdict}**（{grade}）",
             f"- 像素当量：{MM_PER_PX} mm/px", "",
             "| 检查项 | 实测 | 公差 | 等级 |", "|---|---|---|---|"]
    for c in checks:
        v = "不可测" if c["value"] is None else f"{c['value']} {c['unit']}"
        lines.append(f"| {c['name']} | {v} | {c['cmp']}{c['limit']} {c['unit']} | {c['level']} |")
    lines += ["", "## 依据", ""]
    for c in checks:
        if c["level"] == "ok":
            continue
        if c["value"] is None:
            lines.append(f"- {c['name']}：ROI 内对比度不足 8σ，无法测量，转人工。")
        else:
            d = "超公差" if c["level"] == "ng" else "接近公差上限"
            lines.append(f"- {c['name']}：实测 {c['value']} {c['unit']}，"
                         f"公差 {c['cmp']}{c['limit']} {c['unit']}，{d}。")
    (out_dir / f"{img_path.stem}_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return rec


def synth(gap_px: int, off_px: int, amp_px: int, seed: int = 0) -> np.ndarray:
    """合成一张展开图：帘线纹理 + 暗带（带束层）+ 接头暗缝 + 带束层下边缘正弦起伏。"""
    rng = np.random.default_rng(seed)
    h, w = 480, 320
    img = np.full((h, w), 170.0)
    img += 8 * np.sin(np.arange(w)[None, :] * 2 * np.pi / 12.0)
    xs = np.arange(w)[None, :]
    rows = np.arange(h)[:, None]
    edge = 250 + amp_px * np.sin(2 * np.pi * xs / 60.0)   # 下边缘正弦起伏
    band = (rows >= 140 + off_px) & (rows < edge)          # 带束层：更厚、更暗
    img = np.where(band, img - 40, img)
    if gap_px > 0:
        c = 240
        img[150:240, c - gap_px // 2:c - gap_px // 2 + gap_px] = 230  # 少了钢丝 → 更亮
    img += rng.normal(0, 3.0, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


CASES = [(3, 0, 1, "合格"), (8, 0, 1, "不合格"),
         (3, 10, 1, "不合格"), (3, 0, 6, "不合格"), (3, 6, 1, "复核")]


def selftest() -> int:
    out = Path("out")
    out.mkdir(exist_ok=True)
    imgs = []
    for i, (gap, off, amp, want) in enumerate(CASES, 1):
        p = out / f"synth{i:02d}.png"
        cv2.imwrite(str(p), synth(gap, off, amp, seed=i))
        imgs.append((p, want))
    bad = 0
    print(f"{'图':<12}{'开口 mm':>9}{'偏移 mm':>9}{'锯齿 mm':>9}  判定")
    for p, want in imgs:
        r = run_one(p, out / "results")
        v = {c["id"]: c["value"] for c in r["checks"]}
        print(f"{p.name:<12}{v['splice_gap']!s:>9}{v['belt_offset']!s:>9}"
              f"{v['edge_serration']!s:>9}  {r['verdict']}")
        if r["verdict"] != want:
            bad += 1
            print(f"  !! 期望 {want}")
    print(f"selftest: {len(imgs) - bad}/{len(imgs)} 与期望一致")
    return 1 if bad else 0


def batch(paths: list[Path], observe: bool) -> None:
    tally = {}
    for p in paths:
        r = run_one(p, Path("out/results"), observe)
        tally[r["verdict"]] = tally.get(r["verdict"], 0) + 1
        print(f"{p.name:<24}{r['verdict']}")
    print("合计", tally)


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if "--selftest" in sys.argv:
        raise SystemExit(selftest())
    ob = "--observe" in sys.argv
    if "--batch" in sys.argv:
        batch(sorted(Path(args[0]).glob("*.png")), ob)
    else:
        rec = run_one(Path(args[0] if args else "out/synth01.png"), Path("out/results"), ob)
        print(json.dumps({k: rec[k] for k in ("image", "verdict", "grade")},
                         ensure_ascii=False))
