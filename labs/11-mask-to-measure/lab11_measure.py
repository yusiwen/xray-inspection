import numpy as np, cv2
from skimage.morphology import skeletonize

def measures(mask):
    """四种度量，全部以像素为单位；mask 为非零即前景。"""
    m = (mask > 0).astype(np.uint8)
    dist = cv2.distanceTransform(m, cv2.DIST_L2, 5)
    ys, xs = np.nonzero(m)
    if len(xs) == 0:
        return dict(area=0.0, width=0.0, rect=0.0, length=0.0)
    (_, _), (w, h), _ = cv2.minAreaRect(np.c_[xs, ys].astype(np.float32))
    return dict(area=float(m.sum()),
                width=2.0 * float(dist.max()),          # 最大内切圆直径
                rect=float(min(w, h)),                  # 最小外接矩形短边
                length=float(skeletonize(m > 0).sum())) # 骨架长度

def rect_mask(w, h, H=230, W=630):
    m = np.zeros((H, W), np.uint8)
    m[H // 2 - h // 2:H // 2 + h // 2, W // 2 - w // 2:W // 2 + w // 2] = 255
    return m

def disc_mask(d, H=230, W=630):
    m = np.zeros((H, W), np.uint8)
    cv2.circle(m, (W // 2, H // 2), d // 2, 255, -1)
    return m

if __name__ == "__main__":
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    print("4x150 矩形:", {a: round(v, 2) for a, v in measures(rect_mask(4, 150)).items()})
    for name, m in (("缝隙 2 px", rect_mask(2, 150)), ("气泡 30 px", disc_mask(30))):
        base = measures(m)
        print(f"\n{name}  基准 {base['width']:.2f} / {base['rect']:.2f}")
        for tag, mm in (("膨胀 1 px", cv2.dilate(m, k)), ("腐蚀 1 px", cv2.erode(m, k))):
            v = measures(mm)
            print(f"  {tag}: 内切圆 {v['width']:5.2f} ({100*(v['width']-base['width'])/base['width']:+6.1f}%)"
                  f"  外接矩形 {v['rect']:5.2f} ({100*(v['rect']-base['rect'])/base['rect']:+6.1f}%)"
                  f"  骨架 {v['length']:5.0f} ({100*(v['length']-base['length'])/max(base['length'],1):+5.1f}%)")
