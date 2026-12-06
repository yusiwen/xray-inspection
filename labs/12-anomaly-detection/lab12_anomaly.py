import numpy as np, cv2

H = W = 192
STRIDE = 4
P, THETA = 12.0, 20.0
PX = P / np.cos(np.deg2rad(THETA))          # 帘线沿 x 的表观周期

def cord(seed, defect=None, strength=0.35, dphase=0.0, x0=0.0):
    """合成帘线图。dphase 只改相位；x0 只改采样起点（模拟换切片原点）。"""
    g = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    t = np.deg2rad(THETA)
    u = (xx + x0) * np.cos(t) + yy * np.sin(t)
    img = 150 + 14.0 * np.cos(2 * np.pi * u / P + g.uniform(0, 2 * np.pi) + dphase) + g.normal(0, 3.0, (H, W))
    if defect == "blob":                     # 异物：金属，材料多，按第 6 章约定偏暗
        cx, cy = g.integers(50, 142, 2)
        m = np.zeros((H, W), np.float32)
        cv2.circle(m, (int(cx), int(cy)), 3, 1.0, -1)
        img = img - 30.0 * cv2.GaussianBlur(m, (0, 0), 1.0)
    elif defect == "break":                  # 断线：一段帘线的对比度被抹掉
        cx, cy = g.integers(50, 142, 2)
        m = np.zeros((H, W), np.float32)
        cv2.ellipse(m, (int(cx), int(cy)), (4, 9), 20, 0, 360, 1.0, -1)
        m = cv2.GaussianBlur(m, (0, 0), 1.2) * strength
        img = img * (1 - m) + (150 + g.normal(0, 3.0, (H, W))) * m
    return np.clip(img, 0, 255).astype(np.uint8)

def f_patch(img):                            # patch 描述子：5x5 灰度块，去低频后 L2 归一
    x = img.astype(np.float32) / 255.0
    x = x - cv2.blur(x, (31, 31))
    p = cv2.blur(x, (5, 5))
    n = (H - 4) // STRIDE
    v = np.stack([p[i:i+STRIDE*n:STRIDE, j:j+STRIDE*n:STRIDE] for i in range(5) for j in range(5)], -1)
    v = v.reshape(-1, 25)
    return v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-6)

def build(n=40, seed=0):
    """用 n 张正常图建库，返回打分函数。coreset 取 8%：合成图小，取 1% 邻居太稀。"""
    rng = np.random.default_rng(seed)
    bank = np.concatenate([f_patch(cord(s)) for s in range(n)])
    bank = bank[rng.choice(len(bank), max(1, int(0.08 * len(bank))), replace=False)]
    def score(img):
        f = f_patch(img)
        d = (f * f).sum(1)[:, None] + (bank * bank).sum(1)[None, :] - 2 * f @ bank.T
        d = np.sqrt(np.clip(d, 0, None)).min(1)
        return float(np.sort(d)[-max(1, int(len(d) * 0.01)):].mean())
    return score

print("A 相位位移（同一张图，只改相位，不插值）")
base = f_patch(cord(0))
for k in (0, 1, 2, 6):
    d = np.linalg.norm(base - f_patch(cord(0, dphase=2 * np.pi * k / PX)), axis=1).mean()
    print(f"   {k:>2} px   {d:.3f}")
print("B 缺陷强度（全图最大距离）")
for st in (0.15, 0.35, 0.60):
    d = np.linalg.norm(base - f_patch(cord(0, defect="break", strength=st)), axis=1)
    print(f"   {int(st*100):>2}%   {d.max():.3f}")

sc = build()
sn = np.array([sc(cord(1000 + s)) for s in range(30)])
for kind, label in (("blob", "异物"), ("break", "断线")):
    d = np.array([sc(cord(2000 + s, defect=kind)) for s in range(25)])
    auc = np.mean(d[:, None] > sn[None, :])
    ops = "  ".join(f"FP{int(f*100)}%→R{(d > np.quantile(sn, 1-f)).mean():.2f}" for f in (0.01, 0.05, 0.10))
    print(f"C {label} 正常p50 {np.median(sn):.3f} 缺陷p50 {np.median(d):.3f} AUROC {auc:.3f} {ops}")

print("D 换切片起点（同一张图，窗口右移 2 px，不插值）")
for dx in (0.0, 2.0):
    print(f"   {dx:.1f} px   {np.mean([sc(cord(4000 + s, x0=dx)) for s in range(8)]):.3f}")

print("E 库里有几张正常图（相位覆盖）")
for n in (3, 10, 40):
    s2 = build(n=n)
    n2 = np.array([s2(cord(1000 + s)) for s in range(30)])
    d2 = np.array([s2(cord(2000 + s, defect="break")) for s in range(25)])
    print(f"   n={n:>2}  正常p50 {np.median(n2):.3f}  断线p50 {np.median(d2):.3f}")
