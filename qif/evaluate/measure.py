"""Measure metrics: counting and radial geometry, not pixel overlap.

The third workpiece's check item is type `measure` - "how many windings, how far
apart, how long is the electrode", not "which pixels are the defect". Its label
happens to be a mask, and that is the trap: a mask evaluator reports Dice and
looks fine while the number the domain wants is off by a winding.

Four properties of this data decide the design. All four are measured, and each is
a way a generic pipeline reports a plausible number that is wrong:

1. A pixel is not a shape. Rows are angles and columns are radii (8.89 um per
   column nominal, 8.83-8.98 by slice), and each winding drifts a few columns
   across the angle axis, so the honest position of a line is its median column,
   not any single cross-section.
2. Two ridges per period. Every period holds the anode's copper collector and the
   cathode's aluminium collector; the label marks the copper one, which in these
   scans is the *weaker* pair member (0.233 vs 0.306 on a 0..1 profile, weaker in
   98 % of 13,170 sampled lines). A detector tuned for "bright ridges" lands half
   a pitch away and still reports a believable pitch: line F1 0.07 at prominence
   0.08, ~0.95 once the family is chosen on purpose. `family="weaker"` is that
   choice and it is falsifiable - flip it to `"stronger"` and the score collapses.
3. The period is 31-40 px, not 16. Detected peaks come in pairs, so their median
   gap is half a period; the period is twice that. Feeding a half period into the
   pairing window makes "the weaker of a pair" keep almost nothing, which is how
   the first version of this module under-counted every LFP cell by 10 windings.
4. Electrode length is `L = sum 2*pi*r_i` over the winding radii, and the windings
   are evenly spaced, so the length is a fit - inner radius, pitch, count - rather
   than a pixel count. Two masks can differ in 60 % of their pixels and agree on L
   to 1 %; that is exactly why this task cannot be scored with Dice.

What this detector is and is not: a rule-based gauge, no learning, no checkpoint.
On the validation split it recovers the pitch to about 1 % and the electrode length
to a few percent, and it *under-counts* on the LFP cells, whose denser windings are
the harder case. That is reported as a measured failure; the bars are not tuned to
hide it.

The tolerance in pixels for "these are the same line" is a judgement value; the
article's own tolerance is not public (its repository sits behind a bot wall), so
it is a named constant here rather than a copied number.
"""

from __future__ import annotations

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

from qif.evaluate.base import EvalResult

LINE_TOL_PX = 3        # 「同一根线」的容差，判断值；文章的容差未公开
DEFAULT_PROMINENCE = 0.005
DEFAULT_DISTANCE = 5
MIN_COMPONENT_PX = 200          # 一条绕组线横跨 1024 行，远大于此；滤掉碎屑
PERIOD_PX_RANGE = (20.0, 90.0)  # 280-350 µm / 8.89 µm ≈ 31-40 px，留裕量
PAIR_FRAC = (0.3, 0.7)          # 配对窗 = 这些比例的周期
PAIR_GAP_TOL = (0.85, 1.15)     # 带内相邻线间距允许的相对偏差（实测 0.9-1.1 会切掉 LFP 的真线）


# ---------------------------------------------------------------- reference side

def line_centres(mask_row: np.ndarray) -> np.ndarray:
    """一行里每段连续像素的中心（列坐标）。"""
    cols = np.flatnonzero(np.asarray(mask_row) > 0)
    if cols.size == 0:
        return np.empty(0)
    edges = np.flatnonzero(np.diff(cols) > 1)
    starts = np.concatenate(([0], edges + 1))
    ends = np.concatenate((edges, [len(cols) - 1]))
    return (cols[starts] + cols[ends]) / 2.0


def count_windings(mask: np.ndarray, min_component: int = MIN_COMPONENT_PX) -> int:
    """绕组数 = 面积够大的连通域数（角度轴首尾相接，一条线就是一个域）。"""
    binary = np.asarray(mask) > 0
    if not binary.any():
        return 0
    _n, _lab, stats, _ = cv2.connectedComponentsWithStats(binary.astype(np.uint8), connectivity=8)
    areas = stats[1:, cv2.CC_STAT_AREA]
    return int((areas >= min_component).sum())


def winding_radii(mask: np.ndarray, um_per_col: float, row_step: int = 16) -> np.ndarray:
    """每根绕组线的半径（µm）：逐行取线心，再对角度取中位。

    中位而不是均值：一行里偶尔多出的碎段会把均值拽走，中位不会。
    """
    per_row = []
    for r in range(0, np.asarray(mask).shape[0], row_step):
        c = line_centres(np.asarray(mask)[r])
        if c.size:
            per_row.append(c)
    if not per_row:
        return np.empty(0)
    n = min(len(x) for x in per_row)
    if n == 0:
        return np.empty(0)
    stacked = np.stack([x[:n] for x in per_row]) * um_per_col
    return np.median(stacked, axis=0)


def winding_stats(mask: np.ndarray, um_per_col: float) -> dict:
    """参考量：圈数、半径序列、间距、电极总长（全部来自标签）。"""
    radii = winding_radii(mask, um_per_col)
    turns = count_windings(mask)
    pitch = float(np.median(np.diff(radii))) if radii.size > 1 else 0.0
    length_m = float(np.sum(2 * np.pi * radii) / 1e6) if radii.size else 0.0
    return {"turns": turns, "radii_um": radii, "pitch_um": pitch, "length_m": length_m}


# ----------------------------------------------------------------- detector side

def row_period(peaks: np.ndarray) -> float:
    """一行里绕组周期的估计：峰值成对出现，中位间距的两倍。

    中位间距的稳健性在这里比自相关更可靠：同一行上自相关会在 25 与 39 px 之间跳，
    用坏掉的周期去配对只会配出一半的线。
    """
    if peaks.size < 4:
        return 0.0
    return float(2.0 * np.median(np.diff(peaks)))


def band_of_consistent_pairs(kept: np.ndarray,
                             tol: tuple[float, float] = PAIR_GAP_TOL) -> np.ndarray:
    """只保留「至少一侧与邻线成等间距」的线。

    多出来的峰坐在绕组带之外（中心孔、外壳），间距不成周期性；带内的线两两间距都在
    周期附近。这条规则不用标签，也不必知道绕组从哪一列开始，而且不像「最长连续段」
    那样把带的端头截掉——截掉端头正是第一版在 LFP 上少算 3-10 圈的原因。

    已知的局限，写下来而不是假装没有：落在周期 ±15 % 之内的带外峰会被保留。收紧到
    ±10 % 反而更差（LFP 的间距本身波动 6 %，真线被切掉），所以这里选宽的一侧，剩下的
    由「等距模型」在切片层面吸收。
    """
    kept = np.asarray(sorted(kept), dtype=float)
    if kept.size < 3:
        return kept
    gaps = np.diff(kept)
    pitch = float(np.median(gaps))
    if pitch <= 0:
        return kept
    ok = (gaps >= tol[0] * pitch) & (gaps <= tol[1] * pitch)
    inside = np.zeros(kept.size, dtype=bool)
    inside[:-1] |= ok
    inside[1:] |= ok
    band = kept[inside]
    return band if band.size >= 3 else np.empty(0)


def detect_row(row: np.ndarray, prominence: float = DEFAULT_PROMINENCE,
               distance: int = DEFAULT_DISTANCE, family: str = "weaker",
               smooth: float = 1.5) -> np.ndarray:
    """一行的绕组线位置。

    `family` 不是调参开关而是物理选择：一个周期里有铜箔和铝箔两条亮脊，标签标的是
    较暗的铜箔（见模块 docstring）。`weaker` 只保留成对脊里较暗的那条；`stronger`
    是它的对照，用来说明「选错族」时分数会掉到 0.07；`none` 保留全部峰。
    """
    prof = gaussian_filter1d(np.asarray(row, dtype=np.float32), smooth)
    span = float(np.ptp(prof))
    if span <= 0:
        return np.empty(0)
    prof = (prof - float(prof.min())) / span
    peaks, _ = find_peaks(prof, prominence=prominence, distance=distance)
    if family == "none":
        return peaks.astype(float)
    if family not in ("weaker", "stronger"):
        raise ValueError(f"family must be weaker/stronger/none, got {family!r}")
    if peaks.size < 4:
        return np.empty(0)

    period = row_period(peaks)
    if not (PERIOD_PX_RANGE[0] <= period <= PERIOD_PX_RANGE[1]):
        return np.empty(0)
    lo, hi = PAIR_FRAC[0] * period, PAIR_FRAC[1] * period
    heights = prof[peaks]
    keep = []
    for i, q in enumerate(peaks):
        partners = [j for j, s in enumerate(peaks)
                    if j != i and lo <= abs(float(s) - float(q)) <= hi]
        if not partners:        # 没有配对的脊不是绕组线（中心孔、外壳上的假脊）
            continue
        if family == "weaker" and heights[i] < min(heights[j] for j in partners):
            keep.append(float(q))
        elif family == "stronger" and heights[i] > max(heights[j] for j in partners):
            keep.append(float(q))
    if len(keep) < 4:
        return np.empty(0)
    return band_of_consistent_pairs(np.asarray(keep, dtype=float))


def measure_slice(img: np.ndarray, um_per_col: float, prominence: float,
                  family: str = "weaker", row_step: int = 16) -> dict:
    """按等距模型量这一片：内半径、周期、圈数、电极长度。

    模型而不是逐行计数：角度轴上偶有一行丢线，逐行计数会把那一行算成少一圈；绕组在
    物理上是等距的，所以「首线 + 末线 + 间距」是这一片唯一稳的量法，也是产线上量具
    的做法。
    """
    per_row = []
    for r in range(0, img.shape[0], row_step):
        c = detect_row(img[r], prominence=prominence, family=family)
        if c.size >= 3:
            per_row.append(c)
    empty = {"turns": 0, "radii_um": np.empty(0), "pitch_um": 0.0, "length_m": 0.0,
             "inner_um": 0.0, "rows_used": len(per_row)}
    if not per_row:
        return empty
    starts = float(np.median([c[0] for c in per_row]))
    ends = float(np.median([c[-1] for c in per_row]))
    pitches = [float(np.median(np.diff(c))) for c in per_row if len(c) > 1]
    pitch = float(np.median(pitches)) if pitches else 0.0
    if pitch <= 0:
        return empty
    turns = int(round((ends - starts) / pitch)) + 1
    radii = (starts + np.arange(turns) * pitch) * um_per_col
    return {
        "turns": turns,
        "radii_um": radii,
        "pitch_um": pitch * um_per_col,
        "length_m": float(np.sum(2 * np.pi * radii) / 1e6),
        "inner_um": starts * um_per_col,
        "rows_used": len(per_row),
    }


def line_scores(pred: np.ndarray, ref: np.ndarray, tol: int = LINE_TOL_PX) -> tuple[int, int, int]:
    """一行内一对一匹配的 (tp, fp, fn)。"""
    if ref.size == 0 and pred.size == 0:
        return 0, 0, 0
    used = np.zeros(ref.size, dtype=bool)
    tp = 0
    for p in pred:
        d = np.abs(ref - p).copy()
        d[used] = np.inf
        j = int(np.argmin(d)) if ref.size else -1
        if j >= 0 and d[j] <= tol:
            used[j] = True
            tp += 1
    return tp, int(pred.size - tp), int((~used).sum())


# -------------------------------------------------------------------- evaluation

def relative(a: float, b: float) -> float:
    """相对误差；分母为 0 时退回 0（没有可比的量）。"""
    return float(abs(a - b) / b) if b else 0.0


def collect(ad, keys, prominence: float, family: str = "weaker", row_step: int = 16) -> dict:
    """把每张切片的参考量与检测量配对收集起来，供 summarize/sweep 复用。"""
    rows = []
    for k in keys:
        img = ad.load_image(k)
        ref_mask = ad.load_label(k)
        um = float(ad.sample(k).meta.get("um_per_col", ad.um_per_col))
        ref = winding_stats(ref_mask, um)
        got = measure_slice(img, um, prominence=prominence, family=family, row_step=row_step)
        tp = fp = fn = 0
        for r in range(0, img.shape[0], row_step):
            t, f, m = line_scores(detect_row(img[r], prominence=prominence, family=family),
                                  line_centres(ref_mask[r]))
            tp += t
            fp += f
            fn += m
        rows.append({
            "key": k,
            "cell_type": ad.sample(k).meta.get("cell_type", "?"),
            "turns_ref": ref["turns"],
            "turns_pred": got["turns"],
            "pitch_ref_um": ref["pitch_um"],
            "pitch_pred_um": got["pitch_um"],
            "length_ref_m": ref["length_m"],
            "length_pred_m": got["length_m"],
            "tp": tp, "fp": fp, "fn": fn,
        })
    return {"rows": rows}


def _line_scores_of(rows: list[dict]) -> tuple[float, float, float]:
    tp = sum(r["tp"] for r in rows)
    fp = sum(r["fp"] for r in rows)
    fn = sum(r["fn"] for r in rows)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return prec, rec, f1


def summarize(collected: dict, *, domain: str, data_sha: str, angle: str = "",
              family: str = "weaker") -> EvalResult:
    """标量与分布分开：metrics 只放标量，分布进 extras。"""
    rows = collected["rows"]
    if not rows:
        raise ValueError("no rows collected: cannot report a measurement")
    prec, rec, f1 = _line_scores_of(rows)

    turns_err = [abs(r["turns_pred"] - r["turns_ref"]) for r in rows]
    pitch_rel = [relative(r["pitch_pred_um"], r["pitch_ref_um"]) for r in rows if r["pitch_ref_um"]]
    length_rel = [relative(r["length_pred_m"], r["length_ref_m"]) for r in rows if r["length_ref_m"]]

    per_type: dict[str, dict] = {}
    for t in sorted({r["cell_type"] for r in rows}):
        sub = [r for r in rows if r["cell_type"] == t]
        t_prec, t_rec, t_f1 = _line_scores_of(sub)
        per_type[t] = {
            "n": len(sub),
            "line_f1": t_f1,
            "line_precision": t_prec,
            "line_recall": t_rec,
            "turns_ref_median": float(np.median([r["turns_ref"] for r in sub])),
            "turns_abs_err_median": float(np.median([abs(r["turns_pred"] - r["turns_ref"]) for r in sub])),
            "pitch_ref_um_median": float(np.median([r["pitch_ref_um"] for r in sub])),
            "length_ref_m_median": float(np.median([r["length_ref_m"] for r in sub])),
            "length_rel_err_median": float(np.median([relative(r["length_pred_m"], r["length_ref_m"]) for r in sub])),
        }

    return EvalResult(
        task="measure",
        domain=domain,
        data_sha=data_sha,
        n={"slices": len(rows), "lines_matched": sum(r["tp"] for r in rows)},
        metrics={
            "turns_abs_err": float(np.mean(turns_err)),
            "turns_exact": float(np.mean([1.0 if e == 0 else 0.0 for e in turns_err])),
            "pitch_rel_err": float(np.median(pitch_rel)) if pitch_rel else 0.0,
            "length_rel_err": float(np.median(length_rel)) if length_rel else 0.0,
            "line_recall": rec,
            "line_precision": prec,
            "line_f1": f1,
        },
        at_operating_point={"detector_family": family, "angle": angle} if angle
                           else {"detector_family": family},
        per_class=per_type,
        extras={
            "turns_abs_err_p90": float(np.percentile(turns_err, 90)) if turns_err else 0.0,
            "turns_abs_err_max": float(max(turns_err)) if turns_err else 0.0,
            "pitch_rel_err_p90": float(np.percentile(pitch_rel, 90)) if pitch_rel else 0.0,
            "length_rel_err_p90": float(np.percentile(length_rel, 90)) if length_rel else 0.0,
            "line_tol_px": LINE_TOL_PX,
            "worst_slices": sorted(
                ({"key": r["key"], "turns_ref": r["turns_ref"], "turns_pred": r["turns_pred"],
                  "length_rel_err": relative(r["length_pred_m"], r["length_ref_m"])} for r in rows),
                key=lambda x: (x["length_rel_err"], abs(x["turns_pred"] - x["turns_ref"])),
                reverse=True)[:5],
        },
    )


def sweep(ad, keys, prominences, *, family: str = "weaker", row_step: int = 16) -> list[dict]:
    """扫检测阈值：每个候选都记下三项误差，落选的要留在记录里。"""
    out = []
    for p in prominences:
        rows = collect(ad, keys, prominence=p, family=family, row_step=row_step)["rows"]
        turns_err = [abs(r["turns_pred"] - r["turns_ref"]) for r in rows]
        pitch_rel = [relative(r["pitch_pred_um"], r["pitch_ref_um"]) for r in rows if r["pitch_ref_um"]]
        length_rel = [relative(r["length_pred_m"], r["length_ref_m"]) for r in rows if r["length_ref_m"]]
        prec, rec, f1 = _line_scores_of(rows)
        out.append({
            "prominence": float(p),
            "turns_abs_err": float(np.mean(turns_err)),
            "pitch_rel_err": float(np.median(pitch_rel)) if pitch_rel else 0.0,
            "length_rel_err": float(np.median(length_rel)) if length_rel else 0.0,
            "line_f1": f1,
            "line_precision": prec,
            "line_recall": rec,
        })
    return out
