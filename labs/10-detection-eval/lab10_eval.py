import glob, os, cv2, xml.etree.ElementTree as ET

def read_voc(path):
    """返回 [(x1, y1, x2, y2)]；不同镜像若用别的字段名，改这四个键。"""
    boxes = []
    for bb in ET.parse(path).getroot().iter("bndbox"):
        x1, y1, x2, y2 = (float(bb.find(k).text) for k in ("xmin", "ymin", "xmax", "ymax"))
        boxes.append((x1, y1, x2, y2))
    return boxes

for xml in glob.glob("data/gdxray/Castings/**/*.xml", recursive=True):
    img = xml[:-4] + ".png"                  # 有的镜像用 .tif，按实际改
    if not os.path.exists(img):
        continue
    h, w = cv2.imread(img, 0).shape
    lines = []
    for x1, y1, x2, y2 in read_voc(xml):
        cx, cy = (x1 + x2) / 2 / w, (y1 + y2) / 2 / h
        bw, bh = (x2 - x1) / w, (y2 - y1) / h
        lines.append(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    with open(os.path.splitext(xml)[0] + ".txt", "w") as f:
        f.write("\n".join(lines) + "\n")

import numpy as np
import csv

def load_dets(path):
    """dets.csv -> {图片: [(x1, y1, x2, y2, 分数)]}；image 列要写成与标注一致的文件名主干。"""
    det = {}
    for r in csv.DictReader(open(path)):
        if not r.get("image"):
            continue
        det.setdefault(r["image"], []).append(
            tuple(float(r[k]) for k in ("x1", "y1", "x2", "y2", "score")))
    return det

def ioa(d, g):
    """检出框 d 落在标注框 g 内的面积比（相交比，第 24 章的口径）"""
    ix = max(0.0, min(d[2], g[2]) - max(d[0], g[0]))
    iy = max(0.0, min(d[3], g[3]) - max(d[1], g[1]))
    return ix * iy / max((d[2] - d[0]) * (d[3] - d[1]), 1e-6)

def sweep(gt_by_img, det_by_img, ioa_thr=0.3, n=60):
    """返回 [(score_thr, recall, fp_per_image)]，按分数阈值降序扫"""
    scores = np.array([d[4] for v in det_by_img.values() for d in v])
    rows = []
    for t in np.quantile(scores, np.linspace(0.0, 0.995, n)):
        tp = ngt = fp = 0
        for img, gts in gt_by_img.items():
            ngt += len(gts)
            used = [False] * len(gts)
            for d in sorted([x for x in det_by_img.get(img, []) if x[4] >= t], key=lambda z: -z[4]):
                best, bi = 0.0, -1
                for i, g in enumerate(gts):
                    if not used[i] and ioa(d, g) > best:
                        best, bi = ioa(d, g), i
                if best >= ioa_thr:
                    used[bi] = True
                    tp += 1
                else:
                    fp += 1
        rows.append((float(t), tp / max(ngt, 1), fp / max(len(gt_by_img), 1)))
    return rows

def at_budget(rows, fp_budget):
    """在 每图误报 <= budget 的约束下取召回最高的工作点"""
    ok = [r for r in rows if r[2] <= fp_budget]
    return max(ok, key=lambda r: r[1]) if ok else (1.0, 0.0, 0.0)

def bucket_recall(gt_by_img, det_by_img, thr, lo, hi, ioa_thr=0.3):
    hit = tot = 0
    for img, gts in gt_by_img.items():
        for g in gts:
            s = min(g[2] - g[0], g[3] - g[1])
            if not (lo <= s < hi):
                continue
            tot += 1
            if any(ioa(d, g) >= ioa_thr and d[4] >= thr for d in det_by_img.get(img, [])):
                hit += 1
    return hit, tot

# 没有 GDXray 时用合成预测跑通评估器本身：
def synth(n_img=60, seed=0):
    rng = np.random.default_rng(seed)
    gt, det = {}, {}
    for i in range(n_img):
        boxes = []
        for _ in range(rng.integers(1, 4)):
            s = float(rng.integers(8, 90))
            w, h = s * rng.uniform(1.0, 1.6), s
            x, y = rng.uniform(0, 500 - w), rng.uniform(0, 500 - h)
            boxes.append((x, y, x + w, y + h))
        gt[i] = boxes
        ds = []
        for b in boxes:
            if rng.random() < 0.95 * np.exp(-12.0 / min(b[2] - b[0], b[3] - b[1])):
                j = rng.normal(0, 1.5, 4)
                ds.append((b[0] + j[0], b[1] + j[1], b[2] + j[2], b[3] + j[3], float(rng.uniform(0.3, 0.99))))
        for _ in range(rng.poisson(0.8)):
            x, y = rng.uniform(0, 450, 2)
            ds.append((x, y, x + 30, y + 30, float(rng.uniform(0.1, 0.7))))
        det[i] = ds
    return gt, det

if __name__ == "__main__":
    gt, det = synth()      # 真实数据：gt 用第 2 步的 read_voc 按文件名建字典，det 用 load_dets("dets.csv")
    rows = sweep(gt, det)
    thr, rec, fp = at_budget(rows, 0.5)
    print(f"全局: FP<=0.5/图 时 阈值={thr:.3f} 召回={rec:.2f} 实际误报={fp:.2f}")
    for lo, hi, name in ((0, 32, "<32 px"), (32, 64, "32-64 px"), (64, 10**4, "64+ px")):
        h, t = bucket_recall(gt, det, thr, lo, hi)
        print(f"{name}  标注 {t}  命中 {h}  召回 {h / max(t, 1):.2f}")
