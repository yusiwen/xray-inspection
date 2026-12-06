import csv
import io
from collections import Counter

# 合成示例数据（不是实测）：两轮双标，第二轮只在修订 splice_opening 的边界规则后重标。
# 真实项目里这份 CSV 从标注工具导出，字段相同。
V1 = """image,item,ann_a,ann_b
img_01,splice_opening,1,1
img_02,splice_opening,1,0
img_03,splice_opening,0,0
img_04,splice_opening,1,1
img_05,splice_opening,0,0
img_06,splice_opening,1,1
img_07,splice_opening,0,0
img_08,splice_opening,1,0
img_09,splice_opening,0,0
img_10,splice_opening,1,1
img_11,splice_opening,0,0
img_12,splice_opening,1,1
img_13,splice_opening,0,0
img_14,splice_opening,0,0
img_15,splice_opening,1,0
img_16,splice_opening,0,0
img_17,splice_opening,0,0
img_18,splice_opening,0,1
img_19,splice_opening,0,1
img_20,splice_opening,0,0
img_01,foreign_object,0,0
img_02,foreign_object,0,0
img_03,foreign_object,1,1
img_04,foreign_object,0,0
img_05,foreign_object,0,0
img_06,foreign_object,0,0
img_07,foreign_object,1,1
img_08,foreign_object,0,0
img_09,foreign_object,1,0
img_10,foreign_object,0,0
img_11,foreign_object,0,0
img_12,foreign_object,0,0
img_13,foreign_object,1,1
img_14,foreign_object,0,0
img_15,foreign_object,1,0
img_16,foreign_object,1,1
img_17,foreign_object,0,0
img_18,foreign_object,0,0
img_19,foreign_object,0,0
img_20,foreign_object,0,0
"""

V2 = """image,item,ann_a,ann_b
img_01,splice_opening,1,1
img_02,splice_opening,1,0
img_03,splice_opening,0,0
img_04,splice_opening,1,1
img_05,splice_opening,1,1
img_06,splice_opening,1,1
img_07,splice_opening,0,0
img_08,splice_opening,1,1
img_09,splice_opening,0,0
img_10,splice_opening,1,1
img_11,splice_opening,0,0
img_12,splice_opening,1,1
img_13,splice_opening,0,0
img_14,splice_opening,0,0
img_15,splice_opening,1,1
img_16,splice_opening,0,0
img_17,splice_opening,0,0
img_18,splice_opening,0,1
img_19,splice_opening,0,0
img_20,splice_opening,0,0
img_01,foreign_object,0,0
img_02,foreign_object,0,0
img_03,foreign_object,1,1
img_04,foreign_object,0,0
img_05,foreign_object,0,0
img_06,foreign_object,0,0
img_07,foreign_object,1,1
img_08,foreign_object,0,0
img_09,foreign_object,1,0
img_10,foreign_object,0,0
img_11,foreign_object,0,0
img_12,foreign_object,0,0
img_13,foreign_object,1,1
img_14,foreign_object,0,0
img_15,foreign_object,1,0
img_16,foreign_object,1,1
img_17,foreign_object,0,0
img_18,foreign_object,0,0
img_19,foreign_object,0,0
img_20,foreign_object,0,0
"""

THRESHOLD = {"splice_opening": 0.75, "foreign_object": 0.60}


def kappa(a, b):
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / (n * n)
    return (po - pe) / (1 - pe), po, pe


def report(title, text):
    print(f"\n== {title} ==")
    rows = list(csv.DictReader(io.StringIO(text)))
    ok = True
    for item in sorted({r["item"] for r in rows}):
        sub = [r for r in rows if r["item"] == item]
        k, po, pe = kappa([r["ann_a"] for r in sub], [r["ann_b"] for r in sub])
        need = THRESHOLD.get(item, 0.60)
        bad = [r["image"] for r in sub if r["ann_a"] != r["ann_b"]]
        flag = "PASS" if k >= need else "FAIL"
        ok &= k >= need
        print(f"{item:<16} n={len(sub):>3}  p_o={po:.3f}  p_e={pe:.3f}  "
              f"kappa={k:.3f}  需要>={need:.2f}  {flag}")
        print(f"{'':<16} 分歧 {len(bad)} 张：{', '.join(bad) if bad else '无'}")
    print(f"整批：{'全部达标' if ok else '未达标，按分歧清单改规范'}")
    return ok


report("第一轮（规范 v1）", V1)
report("第二轮（改过 splice_opening 边界规则后）", V2)
