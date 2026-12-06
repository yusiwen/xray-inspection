"""Lab 3：同一批图判两遍，算一致性（Cohen's kappa）。"""
import numpy as np


def kappa(a, b):
    a, b = np.asarray(a), np.asarray(b)
    po = float((a == b).mean())
    pe = float(sum((a == k).mean() * (b == k).mean() for k in np.unique(np.r_[a, b])))
    return po, pe, (po - pe) / (1.0 - pe)


def ci(po, pe, n):
    """近似标准误：sqrt(po(1-po) / (n(1-pe)^2))，够用来判断样本量。"""
    return float(np.sqrt(po * (1 - po) / (n * (1 - pe) ** 2)))


def report(a, b, ids=None):
    ids = ids or [f"{i:03d}" for i in range(len(a))]
    po, pe, k = kappa(a, b)
    bad = [i for i, x, y in zip(ids, a, b) if x != y]
    print(f"n={len(a)}  一致率 {po:.3f}  偶然一致 {pe:.3f}  kappa={k:.3f}")
    print(f"不一致 {len(bad)} 张：" + "、".join(bad))
    print(f"n={len(a)} 时 95% 区间 ±{1.96 * ci(po, pe, len(a)):.3f}；"
          f"n=500 时 ±{1.96 * ci(po, pe, 500):.3f}")
    return k


if __name__ == "__main__":
    a = np.array([1] * 12 + [0] * 8)      # 第一遍：12 张判缺陷
    b = a.copy()
    b[[2, 5]] = 0                          # 第二遍改了两张：1→0
    b[[15]] = 1                            # 一张：0→1
    k = report(a, b)
    assert k > 0.6, "低于 0.6：先重写标注规范，再标第二批，别急着上模型"
    print("OK：一致性达标，可以统计失误模式了")
