"""tiler.py — 切片器、四个坐标矩阵、七条断言。依赖 numpy 与 opencv-python。

运行： python3 tiler.py            # 跑全部断言
       python3 tiler.py --dump     # 额外写出 index.jsonl
"""
import json
import sys

import cv2
import numpy as np

# 坐标约定：整数坐标指向像素中心；矩阵 3x3 作用在 (x, y, 1) 上。
# 轴约定：x = 列 = 断面方向（1819），y = 行 = 周向（11400），与 Lab 1 一致。


def shift(dx, dy):
    """纯平移。M2 切片与 letterbox 的居中填充都用它。"""
    return np.array([[1.0, 0.0, dx], [0.0, 1.0, dy], [0.0, 0.0, 1.0]])


def scale(s):
    """等比缩放，带半像素规则：像素中心 (x+0.5) 缩放后减回 0.5。"""
    t = 0.5 * s - 0.5
    return np.array([[s, 0.0, t], [0.0, s, t], [0.0, 0.0, 1.0]])


def rot180(w, h):
    """绕图像中心转 180°：x' = (w-1) - x。写成 w 就整体差一个像素。"""
    return np.array([[-1.0, 0.0, w - 1.0], [0.0, -1.0, h - 1.0], [0.0, 0.0, 1.0]])


def chain(crop, flip, s1, origin, tile, input_size):
    """返回 (M1, M2, M3, M4)：原图→展开图→tile→模型输入，以及三者的乘积。"""
    x0, y0, x1, y1 = crop
    w1, h1 = int((x1 - x0) * s1), int((y1 - y0) * s1)
    m1 = scale(s1) @ shift(-x0, -y0)      # 展开：裁剪 + 可选重采样 + 可选 180°
    if flip:
        m1 = rot180(w1, h1) @ m1
    m2 = shift(-origin[0], -origin[1])     # 切片：只平移，不缩放
    s2 = input_size / tile
    pad = (input_size - tile * s2) / 2.0
    m3 = shift(pad, pad) @ scale(s2)       # 归一：等比缩放 + 居中填充
    return m1, m2, m3, m3 @ m2 @ m1        # M4 总矩阵，端到端回投用它


def apply(m, box):
    """轴对齐框过矩阵：四角变换后取外接框。整数平移时结果仍是整数。"""
    x0, y0, x1, y1 = box
    pts = np.array([[x0, y0, 1.0], [x1, y0, 1.0],
                    [x0, y1, 1.0], [x1, y1, 1.0]]) @ m.T
    return np.array([pts[:, 0].min(), pts[:, 1].min(),
                     pts[:, 0].max(), pts[:, 1].max()])


def starts(length, tile, stride):
    """一维起点：块数按 stride 定，均匀摊开，最后一块贴边，不产生重复块。"""
    if length <= tile:
        return [0]
    n = int(np.ceil((length - tile) / stride)) + 1
    return [int(round(i * (length - tile) / (n - 1))) for i in range(n)]


def unfold(img, crop, flip):
    x0, y0, x1, y1 = crop
    out = img[y0:y1, x0:x1]
    return np.ascontiguousarray(out[::-1, ::-1]) if flip else out


def tiler(img, anns, cfg):
    """img 是原图，anns 是原图坐标下的标注。返回 (tiles, index 行)。"""
    unf = unfold(img, cfg["crop"], cfg["flip"])
    h1, w1 = unf.shape
    tile, stride = cfg["tile"], cfg["stride"]
    tiles, rows = {}, []
    for ty in starts(h1, tile, stride):
        for tx in starts(w1, tile, stride):
            m1, m2, m3, m4 = chain(cfg["crop"], cfg["flip"], 1.0, (tx, ty), tile, cfg["input"])
            tid = f"{tx:05d}_{ty:05d}"
            tiles[tid] = unf[ty:ty + tile, tx:tx + tile]
            labels, ignore = [], []
            for a in anns:
                b1 = apply(m1, a["box"])                      # 标注 → 展开图
                inter = (max(0.0, min(b1[2], tx + tile) - max(b1[0], tx)) *
                         max(0.0, min(b1[3], ty + tile) - max(b1[1], ty)))
                ioa = inter / ((b1[2] - b1[0]) * (b1[3] - b1[1]))
                if ioa <= 0.0:
                    continue                                   # 没进这块：当负样本
                b2 = apply(m2, b1)
                box = [round(max(b2[0], 0.0), 6), round(max(b2[1], 0.0), 6),
                       round(min(b2[2], tile - 1.0), 6), round(min(b2[3], tile - 1.0), 6)]
                if ioa >= cfg["min_ioa"]:
                    labels.append({"ann_id": a["id"], "cls": a["cls"], "ioa": round(ioa, 6),
                                   "box": box})
                else:
                    ignore.append({"ann_id": a["id"], "ioa": round(ioa, 6), "box": box})
            rows.append({"tile_id": tid, "origin": [tx, ty], "labels": labels,
                         "ignore": ignore, "m4": m4.tolist()})
    return tiles, rows


def a_remap(cfg, anns):
    """断言 1：整条落在某块内的标注，块内坐标映回原图与原框逐坐标相等。

    被块裁过的框不在此列：裁过的框与原框本来就不相等，它由断言 5 的像素比对兜底。
    """
    worst = 0.0
    for ty in starts(cfg["h"], cfg["tile"], cfg["stride"]):
        for tx in starts(cfg["w"], cfg["tile"], cfg["stride"]):
            m1, m2 = chain(cfg["crop"], cfg["flip"], 1.0, (tx, ty), cfg["tile"], cfg["input"])[:2]
            back = np.linalg.inv(m2 @ m1)
            for a in anns:
                b2 = apply(m2, apply(m1, a["box"]))
                if not (0 <= b2[0] <= b2[2] <= cfg["tile"] and 0 <= b2[1] <= b2[3] <= cfg["tile"]):
                    continue                                   # 框没整条落进这块，跳过
                worst = max(worst, np.abs(apply(back, b2) - np.array(a["box"])).max())
    assert worst == 0.0, f"回映射误差 {worst}"
    return worst


def a_coverage(rows, anns, cfg):
    """断言 2：每条标注被看到至少一次，且并集覆盖 100%（有重叠时 IoA 之和必然大于 1）。"""
    m1 = chain(cfg["crop"], cfg["flip"], 1.0, (0, 0), cfg["tile"], cfg["input"])[0]
    for a in anns:
        total = sum(l["ioa"] for r in rows for l in r["labels"] if l["ann_id"] == a["id"])
        assert total >= 1.0 - 1e-9, f"{a['id']} 只被看到 {total:.3f} 次"
        need = np.zeros((cfg["h"], cfg["w"]), bool)
        x0, y0, x1, y1 = apply(m1, a["box"]).round().astype(int)
        need[y0:y1, x0:x1] = True
        seen = np.zeros((cfg["h"], cfg["w"]), bool)
        for r in rows:
            tx, ty = r["origin"]
            seen[ty:ty + cfg["tile"], tx:tx + cfg["tile"]] = True
        assert not (need & ~seen).any(), f"{a['id']} 有像素没有任何一块看到"


def a_inside(rows, cfg):
    """断言 3：标签与忽略区的坐标都在块内，框不为负。"""
    for r in rows:
        for l in r["labels"] + r["ignore"]:
            x0, y0, x1, y1 = l["box"]
            assert 0 <= x0 <= x1 <= cfg["tile"] - 1, l
            assert 0 <= y0 <= y1 <= cfg["tile"] - 1, l


def a_count(rows, cfg):
    """断言 4：块数等于网格数，tile_id 不重复。"""
    nx = len(starts(cfg["w"], cfg["tile"], cfg["stride"]))
    ny = len(starts(cfg["h"], cfg["tile"], cfg["stride"]))
    assert len(rows) == nx * ny, (len(rows), nx * ny)
    assert len({r["tile_id"] for r in rows}) == len(rows)


def a_content(tiles, rows, cfg, img):
    """断言 5：块里的像素，确实是矩阵指向的那块原图像素。位置错了这里第一个炸。"""
    for r in rows:
        tx, ty = r["origin"]
        m1, m2 = chain(cfg["crop"], cfg["flip"], 1.0, (tx, ty), cfg["tile"], cfg["input"])[:2]
        x0, y0, x1, y1 = apply(np.linalg.inv(m2 @ m1), [0, 0, cfg["tile"] - 1, cfg["tile"] - 1])
        xs, ys = int(round(x0)), int(round(y0))
        want = img[ys:ys + cfg["tile"], xs:xs + cfg["tile"]]
        if cfg["flip"]:
            want = want[::-1, ::-1]
        assert np.array_equal(tiles[r["tile_id"]], want), f"{r['tile_id']} 内容对不上"


def a_anchor():
    """断言 6：半像素约定。亮点放大 4 倍后，重心必须落在矩阵预测的位置。"""
    side, s = 160, 4
    img = np.zeros((side, side), np.uint8)
    img[11, 17] = 255                                    # 像素中心在 (17, 11)
    big = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_NEAREST)
    ys, xs = np.nonzero(big)
    pred = scale(s) @ np.array([17.0, 11.0, 1.0])        # 预测 (69.5, 45.5)
    naive = (17.0 * s, 11.0 * s)                         # 漏掉半像素规则的写法
    got = (xs.mean(), ys.mean())
    assert abs(got[0] - pred[0]) < 0.05 and abs(got[1] - pred[1]) < 0.05, (got, pred)
    assert abs(got[0] - naive[0]) > 1.0, "半像素约定没被测出来"
    return got, pred


def a_chain():
    """断言 7：s1 与 s2 都不是 1 时的复合链，逐点回投误差 < 1e-9。"""
    rng = np.random.default_rng(0)
    worst = 0.0
    for _ in range(200):
        p = np.array([float(rng.integers(300, 1500)), float(rng.integers(200, 11000)), 1.0])
        m1, m2, m3, m4 = chain((200, 100, 1619, 11300), True, 0.5, (0, 0), 512, 640)
        worst = max(worst, np.abs(np.linalg.inv(m4) @ (m4 @ p) - p).max())
    assert worst < 1e-9, worst
    return worst


def run(flip):
    cfg = dict(crop=(200, 100, 1619, 11300), flip=flip, tile=512,
               stride=384, input=640, min_ioa=0.3)
    # 合成原图：行 = 周向 11400，列 = 断面 1819，省掉下载真实数据
    img = np.full((11400, 1819), 128, np.uint8)
    cv2.rectangle(img, (1000, 3000), (1300, 3120), 20, -1)      # 300x120 的横条，跨块
    cv2.rectangle(img, (900, 11000), (948, 11039), 20, -1)      # 48x39，中位尺寸
    anns = [{"id": "d1", "cls": "wire_defect", "box": [1000, 3000, 1300, 3120]},
            {"id": "d2", "cls": "blister", "box": [900, 11000, 948, 11039]}]

    tiles, rows = tiler(img, anns, cfg)
    h1, w1 = unfold(img, cfg["crop"], cfg["flip"]).shape
    cfg.update(h=h1, w=w1)

    a_remap(cfg, anns)
    a_coverage(rows, anns, cfg)
    a_inside(rows, cfg)
    a_count(rows, cfg)
    a_content(tiles, rows, cfg, img)
    a_anchor()
    a_chain()

    pos = sum(1 for r in rows if r["labels"])
    print(f"flip={flip!s:<5} unfolded {w1}x{h1}  tiles {len(rows)}  "
          f"grid {len(starts(w1, 512, 384))}x{len(starts(h1, 512, 384))}  "
          f"positive {pos} ({100 * pos / len(rows):.2f}%)  "
          f"labels {sum(len(r['labels']) for r in rows)}  "
          f"ignore {sum(len(r['ignore']) for r in rows)}  remap {a_remap(cfg, anns):.1f}")
    return rows


def main():
    run(False)
    run(True)
    got, pred = a_anchor()
    print(f"anchor      got {got[0]:.1f},{got[1]:.1f}  pred {pred[0]:.1f},{pred[1]:.1f}")
    print(f"chain .5x   {a_chain():.1e}")
    print("all 7 assertions passed")
    if "--dump" in sys.argv:
        rows = run(False)
        with open("index.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
