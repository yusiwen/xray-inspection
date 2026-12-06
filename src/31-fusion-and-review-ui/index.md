# 第 31 章 · 融合、分级、阈值标定与复核界面

> - **状态**: 已复核 — 冷读挑过 12 处，其中 10 处改动正文
> - **读者起点**: 有一个个孤立的检查项
> - **读完能做什么**: 能搭出最小可用系统：一张图进，一个带依据的判定出来，并带复核界面
> - **计划篇幅**: 约 3600 字（计划值，非实测）
> - **本章 Lab**: Lab 15：搭最小系统，图进 → JSON 判定 + 标注图 + 报告，跑通 20 张真实样本

## 这一章讲什么

到这一章，你手上有一堆各自为政的检查项：开口 0.6 mm、偏移 −0.1 mm、带束层区数到 7 层、边部弯曲度 2.3%。每一个都算出数了，但没有一个能直接交给车间——车间要的是一句话：这条胎拦不拦。

把数变成一句话，中间隔着三件事。第一件是融合：七八个检查项的结论怎么合成一个，谁有否决权。第二件是标定：阈值定在哪儿，这个位置是被算出来的还是被感觉出来的。第三件是复核：判错了人能不能在十五秒内看懂并改掉。这三件事任何一件没做对，系统的下场都一样——上线两周，车间把它关掉，理由通常不是“不准”，而是“没法用”。

这一章把这三件事做完，并给出一个能真跑的最小系统：一张图进，一份 JSON 判定、一张标注图、一份报告出。代码不长，但它把前面所有章节的产出串成了一条完整的链路，也把“判定必须可溯源”这条不变量落到了字段上。

## 要点

- [ ] 证据融合的三种做法与各自的前提
- [ ] 分级：严重拦、轻微复核、观察记录
- [ ] 阈值标定：五步，最后一步是冻结
- [ ] 复核界面要素：十五秒内看懂并改掉
- [ ] 改判数据：唯一的高质量困难样本来源
- [ ] 审计与留痕：谁在什么时候改了什么
- [ ] 批量与单张、以及“今天设备不稳”的开关
- [ ] 最小系统的验收：二十张图，十八条一致

### 要点 1 · 证据融合的三种做法与各自的前提

**规则优先**。任何一项判不合格，轮胎就是不合格；全部合格才是合格。它不产生新信息，只是给检查项排序，把否决权交给最硬的那条。前提有两条：每条判据是单调的（数越差、结论越坏），检查项之间不互斥。B 类与 C 类基本都适用这条，因为它们的判据本身就是“超公差即不合格”。C 类的层数与层序谓词只有 ng/ok 两态，照样进同一张表，冲突时按第 30 章的分级——结构类（层数、层序）压过形态类（蛇形、锯齿）。

**加权投票**。同一个检查项由多个模型或多个视角各投一票，按验证集上的表现给权重，超过阈值即报警。前提是各票近似独立——两个在同一批数据上训、共享同一份预处理的模型，误差是相关的，加权之后只是把同一个错误放大了两遍。

**学习融合**。把各检查项的输出当特征，用轮胎级结论训一个小模型。前提最苛刻：至少数千条带结论的胎，而且结论是人给的、人之间还得一致。样本不够时它学到的不是缺陷规律，是批次与机台的偏置。

| 做法 | 前提 | 需要的数据 | 典型出错方式 |
|---|---|---|---|
| 规则优先 | 判据单调、项间不互斥 | 只需公差 | 单条误报直接拦停 |
| 加权投票 | 各票近似独立且已校准 | 每模型的验证集 | 相关误差被当独立累加 |
| 学习融合 | 轮胎级标签一致 | 数千条带结论的胎 | 学到批次与机台偏置 |

规则优先与学习融合给出相反结论时听谁的？听规则。规则优先的结论可以被逐项复核——“开口 1.62 mm，公差 1.0”，任何人拿卡尺都能验；学习融合给出的是一个分数，你无法向客户解释它为什么是 0.83。所以学习融合只能用于规则覆盖不到的区域（第 30 章要点 7），一旦两者冲突，记下这条样本，它通常是训练集缺了某个工况，而不是规则错了。

融合最容易犯的错是“加权平均分数”。设想三个检查项，其中一项严重超差、分数 0.9，另两项正常、各 0.3，平均下来 0.5，刚好压在工作点下面，于是放行。平均这个动作本身就在假设“一项差可以被两项好抵消”，而几何公差没有这个性质。要平均也只能平均同类证据，不能跨检查项平均。

### 要点 2 · 分级：严重拦、轻微复核、观察记录

分级不是为了好看，是为了把误报的处置成本降下来，而不动漏检。三个等级的处置不同：

**严重**：超公差且证据充分，直接拦停或隔离，不进复核队列。
**轻微**：接近公差上限，或测量值落在“公差 ± 不确定度”这条带里，进复核队列，等人看。
**观察**：合格但趋势可疑（连续多张同向漂移），只记录，不拦。

关键的一句话：分级不能改变漏检。把边界值降级到“观察”，等价于把阈值放大了不确定度那一截，漏检会跟着上去。所以降级只能在“测量不确定度带”内做，带宽由第 29 章那张误差预算表给出，不能凭手感放宽。

分级不要手写，让它跟公差与不确定度绑定：超过公差是严重，落在“公差减一倍不确定度 U”到公差之间是轻微，其余合格。这样公差一动，三档自动跟着动，不会出现“阈值改了、分级忘了改”的错位。Lab 15 还没有 U 字段，用配置里的 warn_at 顶替（开口 0.8、偏移 1.0）；按第 29 章的 U≈0.07 mm，“公差减 U”应是 0.93 和 1.43，warn_at 把这一步提前了，复核带从 0.07 mm 宽到 0.2 mm（算术）——这是把误报往复核推、不往放行推的取舍。U 用真图标定出来之后，应删掉 warn_at，改由 limit−U 生成。

反例很常见：为了“减少误报”，把所有不合格都改成轻微，复核队列一天涨到八百条。复核员一开始认真看，第三天开始全点通过，第四天系统实际上已经失效——它把拦截动作外包给了一个已经不看的人。分级的目标是让复核队列的长度稳定在一个人一天能真正看完的量级，超出就必须回头调阈值或改算法，而不是继续降级。

### 要点 3 · 阈值标定：五步，最后一步是冻结

标定不是“试几个数看哪个顺眼”，它有固定顺序，每一步都有产出物。

**第一步，定误报预算。** 行业对这类系统的期望是把误报压在 5% 以下{R9}，但分母必须先写死：是每条轮胎、每张图，还是每个检查项（第 24 章要点 4 专门警告过这件事）。按轮胎口径读，日产 2500–3000 条{R8}，5% 就是每天 125–150 条进复核，折合每千条 50 个（算术）。复核一条 15 秒是界面做好后的目标，合计 31–37 分钟；界面没做好时按第 24 章的 40 秒算，是 83–100 分钟（算术）——同一个 5%，差近三倍。第 24 章示例里的每千条 12–15 个是项目自选的更严工作点，单位相同、松紧不同，报告一律用“每千条”就不会打架。

**第二步，准备标定集。** 至少 200 条合格胎加 30 条已知缺陷胎，且独立于训练集，缺陷那一侧要覆盖你要拦的每一类，否则你标出来的是“对常见缺陷的工作点”。口径与第 24 章一致：这就是你的验证集，曲线在它上面算，工作点在它上面定，测试集只跑一次。

**第三步，扫阈值。** 在 20 个候选阈值上各跑一遍，记录每个阈值下的误报数与命中数。别只记一个 F1，F1 把两种错误的代价当成一样，而这里不一样。

**第四步，反解工作点。** 在满足误报预算的阈值里，选漏检最少的那个；如果全都漏得太多，说明问题不在阈值，在算法或成像，回去改那两样。

**第五步，冻结并记录。** 阈值、标定集清单、代码版本、日期，一起存档。之后任何一次改动都要重跑这五步，不能“顺手调一下”。

反例：在训练集上标定。训练集里没有换班后的曝光漂移，也没有那批表面发亮的胎，所以标出来的误报率总是低得好看；上产线后翻十倍也不奇怪。原因不是模型退化，是标定集与产线分布不同——这也是为什么第二步强调“独立于训练集”，而不是“够大就行”。

### 要点 4 · 复核界面要素：十五秒内看懂并改掉

复核员不是你的用户，是你的验收人。界面上少一个要素，他就得多花一分钟。

**原图定位**：一张缩略全图，上面一个红框标出问题位置，旁边给周向毫米数（第 30 章的 `at_mm` 就是它）。整幅图高 11400 px {R11}，直接铺开显示，滚到位置要三分钟。

**证据视图**：这一项的剖面曲线或热图，标出阈值线与实测点。数字要有形状支撑，否则复核员只能选择信或不信。

**判定依据文字**：一句人话，包含检查项、实测值、公差、结论。例如“接头开口 1.62 mm，公差 1.0 mm，超公差”。

**相似历史案例**：同一检查项近 30 天被改判的 3–5 张图。人判断靠比较，给他参照物比给他规则快。

**一键改判**：键盘 1/2/3 对应合格、轻微、严重，改判必须选原因码。鼠标点击是最后的选择，不是第一选择。

布局上把缩略图放左上、证据曲线放右上、依据文字放中间、改判按钮放右下：复核员扫一眼是从左上到右下的顺序，四个要素按这个顺序摆，眼睛不用来回跳（判断，来自我看过的几套同类界面的共同做法）。界面上不要显示 0.83 这样的置信度小数，显示“严重”或“轻微”就够——复核员要的是判断，不是概率；概率会引诱他去猜阈值。

这五样凑齐，一条 15 秒是能做到的；缺任何一样，就会变成 40 秒，一天两百条就是两个多小时。界面还应该显示当前用的规则与模型版本——复核员有权知道自己在复核哪一版系统。

### 要点 5 · 改判数据：唯一的高质量困难样本来源

产线上最贵的不是合格图，是“系统判错、人改对了”的那些图。它们自带真实标签、自带困难属性、自带分布信息，任何主动采样都采不到。

所以要记三样：改判方向（放宽还是加严）、原因码（成像问题、定义问题、算法问题）、以及改判人。每周汇总一次，按原因码排序，前三条就是下周要修的东西。

改判率本身是个指标。正常范围大致在 5%–10%（判断：按复核工作量与判据稳定性估的经验区间）；到 30% 说明三件事之一：阈值太松、判据定义与质检员不一致、或者界面让人看不出关键证据。按这个顺序查，前两个是配置问题，第三个是界面问题，都不该靠重训模型解决。

但不能直接回流训练。原因很简单：只有被报警的图才会被改判，这是一个有偏样本——模型没报警的漏检永远进不了这个池子。正确做法是每周从“判合格”的图里随机抽 200 张做盲复核，把那里的错也捞出来，两部分合起来才接近真实分布。

还有一个更隐蔽的偏差：改判数据里的“合格”往往是被放宽的边界样本。拿它训模型，模型会系统性偏向宽松，一两轮之后漏检率悄悄上升，而误报率看起来漂亮得很。

### 要点 6 · 审计与留痕：谁在什么时候改了什么

审计日志要能回答四个问题：谁、什么时候、把什么改成了什么、为什么。四个字段缺一个，这条日志在争议时就没用。

查询要按三个维度建索引：时间、批次、规则版本。最常用的一句是“这一版规则从哪天开始生效、生效后改判率变了吗”，没有版本索引这句话就查不出来。保存期限至少一年，跨年度的客户投诉往往要翻到上一年的记录。

技术上就是一张只追加的表：判定 id、时间、操作人、原结论、新结论、原因码、自由文本、规则版本、模型版本。不许更新、不许删除，只许插入。存储成本可以忽略——一条几百字节，一天几千条也就几兆。

它服务三件事：客户追责时能回放；模型迭代时能算“这一版改了多少人的判断”；出了批量事故时能定位是哪一版规则从哪天开始生效。第 1 章那条“判定必须可溯源”的不变量，最终就是落在这张表上。

一个容易忽略的细节：系统自动降级（比如切到观察模式）也要写进同一张表，操作人写“system”。否则事后复盘时，你会发现有一批判定的结论异常宽松，却找不到任何人为记录。

### 要点 7 · 批量与单张、以及“今天设备不稳”的开关

两种模式的契约完全不同，代码可以共用，语义不能混。

**单张（在线）**：一张图进来，2 秒内给出结论，超时按“不可判定”处理并放行到复核，不能卡住产线。它的输出直接驱动拦截动作。

**批量（离线）**：一夜跑完一个班次的图，输出统计报表与待复核清单。它允许慢，但不允许错——批量结果会进质量报表，被签字。

延迟预算要拆开看，才知道 2 秒花在哪：读一张 4000×3000 的 PNG 是数百毫秒，走 raw 加 mmap 才是 8 ms（第 32 章要点 6）；三项测量合计 200 ms；JSON 与报告各几毫秒，标注图要把整幅图编码成 PNG，几十到几百毫秒（判断，取决于尺寸与压缩）。也就是说算法本身占不到两成，真要提速先去查编码与队列，而不是优化卷积。

**降级开关**：当参考件自检失败、或连续 20 张的异常率超过 20%，系统应自动切到观察模式：所有判定只记录、不拦截，同时把状态推到看板上。这个开关必须人能一键切回，也必须能被远程触发——设备不稳的时候，没人有空跑到工位上去点鼠标。

开关的设计原则是“降级要显式、恢复要确认”。自动降级可以，自动恢复不行：必须有人看过自检结果再手动恢复，否则系统会在设备还没稳的时候自己回到拦截状态，然后拦下一整批好胎。

### 要点 8 · 最小系统的验收：二十张图，十八条一致

验收不是“跑起来没报错”，是三条可数的标准：

一、20 张真实样本，系统的结论与人一致不少于 18 张。剩下 2 张要能说清差在哪：是定义不同、测量不可靠，还是人看错了。
二、每一条判定都能读出依据：哪个检查项、实测多少、公差多少。
三、单张耗时 ≤2 秒（含读图与写产物），产物齐全：JSON、标注图、报告。

第一条容易被高估，所以把话说明白：18/20 是 0.90，但 n=20 的 95% 置信区间是 0.70–0.97（算术，Wilson 区间），真实水平可能只有七成。这二十张过的是“链路通、字段对、产物齐”，不是“准确率达标”；后者得按第 24 章的 harness 在几百条上算，再按第 25 章给区间。把 20 张的验收写成“准确率 90%”，是这套系统里最容易被合同抓住的一句话。

下面这个程序就是最小系统，仓库里的 `labs/15-min-system/lab15_min_system.py` 就是它（本章代码块与那个文件逐字一致）。它做四件事：按配置测三个检查项、按规则优先融合、写 JSON 与报告、在图上画框。三个测量函数与第 29 章的定义一一对应，融合与分级对应本章要点 1、2。

```python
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
```

跑它：

```bash
python3 labs/15-min-system/lab15_min_system.py --selftest
```

预期输出（本机实跑，OpenCV 5.1.0，numpy 2.5.x）：

```text
图               开口 mm    偏移 mm    锯齿 mm  判定
synth01.png      0.61     -0.1     0.27  合格
synth02.png      1.62     -0.1     0.27  不合格
synth03.png      0.61      1.9     0.28  不合格
synth04.png      0.61     -0.1     2.48  不合格
synth05.png      0.61      1.1     0.29  复核
selftest: 5/5 与期望一致
```

通过标准三条，缺一条都不算跑通：退出码为 0；`selftest: 5/5`；五张图的判定与最后一列逐字相同。若数值有小幅出入（±0.02 mm），检查 OpenCV 版本——不同版本的高斯核实现差一点点，不影响结论。

标注图上的结论标签是 ASCII 的 `NG`、`REVIEW`、`OK`，不是中文：OpenCV 的 Hershey 字体没有中文字形，`putText` 写中文会变成一串问号。公差符号同理，`≤` 与 `±` 在标签里被换成 `<=` 与 `+/-`；JSON 与报告用原符号，图上的字只做定位用——这条经验值得记住，很多人的第一版标注图就是这么翻车的。

`out/results/synth04.json` 里那条不合格长这样（为省篇幅只留了一条检查项，完整文件三条都在），注意每个字段都在回答“凭什么”：

```json
{"image": "synth04.png", "spec": "12R22.5-16PR", "pixel_mm": 0.2,
 "verdict": "不合格", "grade": "严重·拦",
 "checks": [{"id": "edge_serration", "name": "边部锯齿", "value": 2.48,
             "unit": "mm", "limit": 1.0, "cmp": "≤", "level": "ng",
             "evidence": [40, 241, 200, 257]}],
 "version": {"config": "spec-12R22.5.yaml@3", "code": "lab15-1.0"}}
```

真图这样跑：把展开图放进任意一个目录，`python3 labs/15-min-system/lab15_min_system.py --batch 该目录/`，每张图产出三个文件，终端打印结论分布。手上没有真图时，`--selftest` 用合成图把链路跑通——合成图能验证坐标、单位、融合、输出格式，验证不了真实成像下的对比度，那一部分只能等数据到手再补。设备不稳想演练降级，加 `--observe`，所有结论变成“复核”，日志照记。

## 读完后你应该能回答

1. 规则优先与学习融合，在什么情况下会给出相反的结论？这时该听谁的，依据是什么？
2. 复核员改了 30% 的判定，说明什么？你会先查哪三件事？

## 与前后章的关系

本章把前面四章的检查项合成一个结论，并给出了一个能跑的最小系统。第 32 章开始把它送进产线：延迟预算、部署形态、模型与规则的版本如何一起发布；第 33 章处理集成与失效安全，也就是这个系统挂了以后产线怎么走。
