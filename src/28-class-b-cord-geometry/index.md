# 第 28 章 · B 类实战一：帘线角度、间距与弯曲

> - **状态**: 已复核 — 冷读挑过 11 处，其中 11 处改动正文；补写 2026-12-07（增加焊缝作为第二工件的对照）；补写 2026-12-08（增加第三工件：电池卷绕的 measure 实测）
> - **读者起点**: 会算 FFT 峰值
> - **读完能做什么**: 能搭一个帘线几何测量模块，输出角度、间距、方向一致性三个可直接判定的数
> - **计划篇幅**: 约 3600 字（计划值，非实测）
> - **本章 Lab**: Lab 14：把 Lab 5 的测量接进检查项配置，输出 JSON 判定并在图上标出超差区域

## 这一章讲什么

从这一章开始，判定不再靠「模型觉得这里像缺陷」，而是靠一个数：角度偏离了多少、间距偏大还是偏小、方向在多大一块面积上不一致。这类检查项的好处是可以被人在图上核对——质检员不信置信度，但他会信一条指向 22° 的箭头。

难的地方有三处。整图 FFT 给出的一个全局角度，在真实图上是错的，因为一块区域弯曲不会移动全局峰值；像素当量在两个方向上不相等，会让「看起来 22°」变成「实际 25.9°」，直接吃掉公差；方向一致性掉下去时，可能是缺陷，也可能是配准失败或纹理糊了——这两种情况在数值上几乎一样，在处置上一个要报警、一个要重测。

这一章先给出三个可判定的量各自的定义与公差，再把测量拆成局部方向场与间距两条路，然后讲怎么把它们变成判定、怎么控制误报、怎么让质检员相信这个数。最后一节是 Lab 14：把整套流程接进第 26 章的检查项配置，输出 JSON，并在图上标出超差区域。

## 要点

- [ ] 测量对象与公差：角度允差（常见 ±1°–2°）、间距允差、局部弯曲的判据
- [ ] 局部方向场：结构张量/梯度方向在滑窗上的统计，处理展开不均匀
- [ ] 间距测量：投影法、峰值检测、亚像素拟合；跳纱与双线的处理
- [ ] 弯曲/交叉/稀疏的判定：方向一致性指标、局部频率突变、连通域骨架分析
- [ ] 测量与检测的分工：先用几何模块给出可疑区域，再让检测器确认
- [ ] 误报控制：叠层区、接头附近、边缘区单独设阈值
- [ ] 公差的来源与文档化：把“±1°”写进配置而不是代码
- [ ] 可视化：方向场箭头图、频率热图，让质检员相信这个数

### 要点 1 · 测量对象与公差：角度允差（常见 ±1°–2°）、间距允差、局部弯曲的判据

三个量，每个都要有名义值与公差，且**以物理单位存、以物理单位判**。

**帘线角度（cord angle）** 是帘线与周向的夹角，带束层常见 15°–30°（第 6 章）。厂里的允差常见 ±1°–2°（判断：这是我在轮胎项目上见到的量级，具体值必须向客户的标准要，见要点 7）。

**帘线间距** 在 0.1 mm/px 的图上通常是 12–16 px，也就是 1.2–1.6 mm（算术）。允差常见 ±0.15 mm 量级（判断，同上）。这个量的特殊之处在于它是**周期量**：跳一根线（跳纱）会让相邻峰间距突然变成两倍，那不是「间距变大」，那是缺线事件——两者的处置完全不同。

**局部弯曲** 没有独立的单位，它是一条复合判据：局部方向与全局角偏差超过 3°，且这样的像素连成面积大于 400 px（在 0.1 mm/px 下是 4 mm²，算术）。两个条件缺一不可——只要偏差不要面积，噪声会让每张图都报弯曲；只要面积不要偏差，正常的层间过渡带会被误报。

为什么不追单根帘线。二值化后逐根追踪、拟合每条线的角度再平均，在合成图上完美，在真实图上死于三件事：断线让追踪断在中途；叠层区两线交叠会串线；端点处理的误差比区域统计大一个量级。**区域统计对缺失、交叠与端点都不敏感**，代价是只能得到「这一块的平均方向」。对判定来说，够了。

三个量里，角度与间距是**测量**，方向一致性是**质量指标**：它不判合格，它决定另两个数能不能用（要点 4）。

### 要点 2 · 局部方向场：结构张量/梯度方向在滑窗上的统计，处理展开不均匀

局部方向场（orientation field）的算法是结构张量（structure tensor）。取图像梯度 ∇I = (Ix, Iy)，在窗口内做加权平均，得到 2×2 的矩阵：

```text
J = [[Jxx, Jxy], [Jxy, Jyy]],  Jxx = G * Ix²,  Jyy = G * Iy²,  Jxy = G * Ix·Iy
```

它的主方向就是梯度的主方向，而帘线的方向垂直于梯度：

```text
theta_grad = 0.5 · atan2(2·Jxy, Jxx − Jyy),   theta_line = theta_grad + 90°
coherence  = sqrt((Jxx − Jyy)² + 4·Jxy²) / (Jxx + Jyy)
```

`0.5 · atan2` 这个写法不是数学装饰：它把方向表示成倍角，从而自动处理 ±180° 的周期性。同理，求区域内的平均方向时**不能算算术平均**——一组 89° 和 −89° 的算术平均是 0°，真实平均是 90°。正确做法是把每个像素的 `sin 2θ` 与 `cos 2θ` 按相干性加权求和，再取 `0.5 · atan2`，Lab 里的 `dominant_angle` 就是这么写的。

**窗口大小是被测对象的函数，不是超参数。** 取帘线间距的 2 到 3 倍：间距 14 px 就用 31 px 的窗（2.2 倍）。窗口太小，一个窗里不到两个周期，方向估计的方差大到真实图上会出假弯曲；窗口太大，它会把弯曲平均掉。这个损失是可测的：同一块尺度 22 px 的弯曲，窗宽 15 px 时最大偏差 8.87°，31 px 时 7.12°，51 px 时只剩 4.76°（实测，Lab 的代码改 `win_px` 一个参数就能复现）。你的阈值是 3°，窗宽两倍于扰动尺度时信号已经掉了一半——**窗口与被测尺度必须匹配，这一条比换算法重要**。

整图 FFT 为什么不行，可以说清了：它把全图压成一个主方向，5% 面积上的弯曲挪不动那个峰；图上同时有叠层区（两个方向）和接头端部（方向反转），频谱会出现多个峰，取哪一个取决于哪块面积大。只有逐像素的方向场才回答「哪里偏了多少」。

**展开不均匀是这类测量的头号系统误差。** 两个方向上的像素当量不等时，图像空间的角度与物理角度不是一个数：周向 0.10 mm/px、径向 0.12 mm/px 的图上，看起来 22° 的帘线在物理上是 25.9°，偏差 3.9°（算术，tan22° × 1.2 再取反正切）。而公差只有 ±1°–2°，这个误差足以把合格品判成超差。

修法有两条，选一条，别混着用：**在梯度上归一**（先把 Ix 除以 sx、Iy 除以 sy，让张量在物理尺度上算），或者**测完再换算**（在图像空间测，输出前按 `atan(tanθ · sy / sx)` 转到物理角）。Lab 用的是后者，因为它把「图像测量」和「物理解释」分成两步，出问题时能立刻定位是哪一步错了。

### 要点 3 · 间距测量：投影法、峰值检测、亚像素拟合；跳纱与双线的处理

间距的测法来自一个观察：帘线是周期结构，沿帘线方向平均之后，剩下的就是一维的周期信号。

**投影**：把坐标旋到帘线的法线方向上，沿帘线方向（长度取图的三到六成）求平均，得到一条一维灰度剖面。沿帘线平均的好处是信噪比随平均长度按 √N 上升（常识），而且不依赖任何单根帘线的连续性——断了一根，平均值只掉一点点。

**峰值与亚像素**：剖面上找峰，峰间距就是间距。整像素的峰位置不够准，用三点抛物线插值：给定峰及其左右邻点 y0、y1、y2，峰的亚像素位置是 `k + 0.5·(y0 − y2) / (y0 − 2y1 + y2)`。在合成图上这个做法给出 0.04 px 的误差（实测，Lab 的输出），是公差 0.15 mm（1.5 px）的百分之三。

**跳纱与双线**要分别处理，因为它们破坏的是「峰间距」这个假设：

- 跳纱（少一根线）：相邻峰间距约等于 2p。用「相邻间距的平均」当间距，一段里只有十根线时均值就偏大 10%（算术，1 ÷ 10），方差还突然变大；判成间距超差是**误报**，真实缺陷是缺线。
- 双线（两根并在一起）：相邻峰间距约等于 0.5p，均值被拉小。

两种情况的正确做法都是**不要用相邻差的平均**。要么用峰序号对位置的稳健斜率（中位数斜率，或 RANSAC 拟合一条直线，斜率就是平均间距，个别离群点不影响），要么用自相关——自相关的第一个峰就是主周期，缺一个峰只是让那个峰低一点，位置不变。Lab 用的是自相关，因为它要的是一个全局值；如果你要的是「沿周向逐段的间距」，那就得用峰拟合加滑窗，那时跳纱与双线要单独记成事件，而不是让它们污染间距。

别忽略亚像素这一步：不插值时量化误差是 ±0.5 px，也就是 ±0.05 mm，占掉 ±0.15 mm 公差的三分之一（算术）。

### 要点 4 · 弯曲/交叉/稀疏的判定：方向一致性指标、局部频率突变、连通域骨架分析

三个指标分别捕捉三种不同的异常，判定时要一起看。

**方向一致性**：区域内的相干性均值，以及局部方向与全局角的偏差分布（看 P95，不看均值——均值会被大片正常区稀释）。

**局部频率突变**：滑窗算出的间距与全局间距的差。稀疏区表现为间距持续偏大、相干性中等；弯曲区表现为间距基本正常、方向偏差大。

**连通域骨架**：二值化加骨架化（第 12 章），数端点与分支点。断线是一对端点，交叉是一个分支点，稀疏是骨架间距变大。这一路只在需要区分「断」与「弯」时才用，它比前两个指标贵得多。

组合起来的判定表是这样：

| 方向偏差 | 相干性 | 间距 | 判定 |
|---|---|---|---|
| 大 | 高 | 正常 | 弯曲，进复核或拦截 |
| 大 | 低 | 正常 | 测量无效，重测或转人工 |
| 小 | 中 | 偏大 | 稀疏，进复核 |
| 任意 | 很低 | 任意 | 纹理不足，该区域不参与统计 |

**第二行是这张表的重点。** 方向一致性掉到阈值以下时，默认判「弯曲」是错的：配准失败、运动模糊、叠层、平场残留，都会让相干性掉下去，而它们的偏差图看起来和弯曲一模一样。真弯曲是帘线真的转了方向，帘线仍然清晰、仍然周期性，所以相干性保持在高位；配准失败或糊了，梯度方向本身就乱了，相干性会掉到 0.3 以下。

这条区分不是学术洁癖，它直接决定误报率：把第二行当第一行处理，每张有轻微运动模糊的图都会报弯曲。反过来，把第一行当第二行处理，真弯曲全部转人工，检查项等于没做。Lab 里的判据是 `coh > 0.35` 才参与弯曲统计，这个 0.35 要在你的图上扫一遍定，不是抄的。

### 要点 5 · 测量与检测的分工：先用几何模块给出可疑区域，再让检测器确认

几何模块能告诉你「这里方向偏了 7°」，但它不能告诉你「这里该不该判不合格」。弯曲可能是缺陷，也可能是层间过渡的正常形态。反过来，检测器能判语义，但对 20 px 尺度的方向变化基本无感。

所以分工是固定的：**几何模块出候选区，检测器做确认，几何量做分级。**

流程三步。第一步，方向偏差图取连通域（Lab 的 `bend_regions`），得到候选区、大小与最大偏差。第二步，把候选区外扩 32 px 裁成 128×128 的小块，送一个小分类器判「是不是缺陷形态」——这一步的样本需求比检测器小得多，因为候选区已经很少了。第三步，用几何量分级：偏差多少度、面积多大，映射到拦截还是复核。

反过来的用法也成立，而且更常见：检测器给出的框，用几何模块复核它的方向与长度，用来定级。一个「异物」的框，量出的长径是三毫米还是不到一毫米，等级完全不同。

**红线再写一遍：不要用检测器学角度。** 三个理由，每个都够。角度是连续量，框标签表达不了「24.3°」；公差从 ±2° 改成 ±1° 时，模型要重训，而配置改一行就够；出了问题你无法解释「为什么判 24°」——检测器只会给你一个框和 0.83。

### 要点 6 · 误报控制：叠层区、接头附近、边缘区单独设阈值

几何测量的误报和 A 类不一样：它不是「假缺陷」，而是**「真测量，但那个地方不该测」**。三个区域各有各的原因。

**叠层区**：两层帘布叠在一起，方向场里出现两个主方向，`0.5 · atan2` 给出的是两者的加权平均——一个既不是这层也不是那层的角度。判别方法是看方向直方图是否双峰：主峰能量占比低于 0.6 的像素不参与统计（判断：0.6 这个数要在你的图上扫，双峰明显的区域通常低于 0.5）。

**接头附近**：帘布端部的方向会反转，这是几何事实，不是缺陷。规则是接头位置 ±20 mm 内不判角度，只判开口（第 29 章）。接头位置从规格模板来，写在规格层。

**边缘区**：展开扫描在胎侧边缘有拉伸与增亮，当量和方向都不稳。距 ROI 边界 15 px 以内的像素不参与角度统计；靠边的候选降为「观察」。

三条规则的共同点：**位置来自规格，不来自图像**，所以写在规格层——换一个规格，叠层位置、接头位置、有效区边界全变。这就是第 27 章「位置过滤优于形态过滤」在 B 类上的复用。

### 要点 7 · 公差的来源与文档化：把“±1°”写进配置而不是代码

公差不是算法定的，是客户的企业标准或工艺卡定的。你要做的是把它搬进配置，并且搬得能追溯。

一条公差记录至少六个字段：`nominal`（名义值）、`tol_plus` 与 `tol_minus`（上下偏差，很多检查项不对称）、`unit`、`source`（标准号或工艺卡编号）、`owner`（谁改的）、`effective_date`（从哪天起生效）。Lab 14 为了短只写了对称的 `tol`；接生产时换成上下两个字段，`judge` 里把一次绝对值比较改成两次区间比较。

`effective_date` 看着多余，实际是最有用的一栏：判定记录里存了配置哈希，但没有生效日期，你无法回答「这条胎判定时用的公差是哪一版」。

两个实践细节。**测量值的精度要比公差多一位**：公差 0.5 mm 时，测量值存到 0.01 mm，否则四舍五入会把边界样本判反。**测量不确定度要小于公差的三分之一**（判断：常用的经验是 1/3 到 1/10，具体取决于客户对误判率的容忍度）；不确定度接近公差时，系统判的其实是抛硬币，这时该做的是改采集或改算法，而不是调阈值。

反例：公差写死在代码里。客户把 ±2° 收到 ±1°，你发一版，三个规格一起变，其中两个的工艺其实没变——一次发版同时引入两个不该有的变更。写进配置，改一行，改一个规格。

**B 类检查项在真实数据上有一次很干脆的碰壁，值得先知道。** 本书用的轮胎公开数据集四类标签全是「找东西」（异物、断线、杂质、边部变形），**没有一个帘线角度或间距的标注**。焊缝那份第二数据集更少，只有合格与不合格两堆图。也就是说，本章讲的所有测量，在公开数据上都无从验证——所以配置里那条 `cord_geometry` 的备注写的是「尚未在公开数据上验证」，而不是报一个漂亮的误差数。

这不是数据不好，是 B 类与 A 类的落地顺序不同。A 类先有标注再选模型；B 类先有**测量程序与公差**，数据只是用来验证程序对不对。原因很实在：角度允差 ±1° 这种要求，靠标注框学不出来，得靠一次能复算的几何计算，再加上标定过的像素当量。所以 B 类更像仪器，A 类更像模型——接新工件时，先问这台设备的像素当量是多少、公差来自哪张工艺卡，再谈要不要训模型。

对应的工程判据是**标签粒度**：量尺寸的检查项至少要实例级或掩膜级标签，只有图像级标签的工件做不了 B 类。碰上这种工件只有两条正路——补标注，或者把检查项降级成「这块区域可疑」的图级判定。第三条路是把图像级标签硬当实例用，那样得到的误差数没有任何意义，却会一路写进验收报告。

**电池卷绕把间距这件事换了个载体。**同一份 CT 数据（375 张切片、68 只电芯）反解到极坐标展开，行是角度、列是半径，每列 8.89 µm；帘线的纹理周期换成金属箔的周期，绕组间距 280 到 350 µm，自相关与亚像素这一套不用改（引用 {R15}）。变的是要点 3 里只当例外处理的双线，在这里成了常态：一个周期里有两条亮脊，标签画在负极的铜集流体上，而那条更暗（0.233 对 0.306，98%）。照「找最亮的」去锁，锁到半间距外的伙伴脊，线级 F1 只有 0.07；先问「一个周期里我标的是哪一条」，才回到 0.95（实测，见附录 I）。间距反而好交差：160 张 test 上相对误差 0.74%，但 8.89 µm 这个标度按切片在 8.83 到 8.98 之间浮动，本身就有 1% 的不确定度——误差已小于标尺漂移，改算法没有用。这正是要点 7 那句：先有标定过的当量，才有可谈的公差。

图 28-1 把两族排在同一行：上带绿线是标注的暗铜箔，下带绿线是弱峰族、红线是强峰族；红族偏了半个间距，锁错族时间距看着依旧合理。

![电池绕组的两条亮脊与两族检测线](../figures/28-winding-two-families.png)

图 28-1 · 同一行两带：上带是标注线（每条绕组里较暗的铜箔），下带绿是弱峰族、红是强峰族，红族整体偏移半个间距。照「找最亮的」去锁就锁到红族，间距看着依旧合理——这就是 0.07 与 0.95 的差别。电池展开 CT{R15}，CC BY 4.0（数据集 README），原生 1024×1024。

### 要点 8 · 可视化：方向场箭头图、频率热图，让质检员相信这个数

质检员不信一个数，他信一张能自己核对的图。三张图各有各的用处。

**方向场箭头图**：每 24 px 画一根短线，方向是局部帘线方向，长度按相干性。这张图回答「你说的 22° 是从哪来的」——他能一眼看出箭头是不是真的顺着帘线走，也能看出哪一块的箭头是乱的（那里相干性低，测量无效）。

**间距热图**：把局部间距映射成颜色，回答「间距在哪一段变了」。比一条间距曲线直观，因为它保留了位置。

**超差区域的框加数值标签**：框住区域，标上偏差度数、面积、阈值。这是唯一会被放进判定记录的一张图。

三张图对应三个问题：数值从哪来、哪里不对、依据是什么。**一张图只回答一个问题**。

Lab 14 的输出图就是第一张与第三张的合并：黄色箭头铺满纹理区，红框套住超差区，左上角三行字写角度、间距与结论。打开 `verdict_T-bend.png` 你会看到红框正好套在那束被弯过的帘线上，而框外所有箭头都平行——这张图就是「为什么判复核」的全部依据。

## Lab 14 · 把测量接进检查项配置

目标：把第 11 章 Lab 5 的测量包成一个第 26 章定义的检查项——三层配置在文件开头，`measure` 只读配置，`judge` 只读规则表，`run` 产出一条能进判定记录的 JSON，并在图上标出超差区域。

把下面的代码存成 `labs/14-cord-item/lab14_cord_geometry.py`，依赖只有 `numpy` 与 `opencv-python`。整份 223 行，从配置到判定到出图，没有省略。

```python
"""Lab 14：把帘线几何测量接进检查项配置，输出 JSON 判定。"""
import json
import hashlib
import numpy as np
import cv2

DEVICE = {"device_id": "X1", "pixel_scale_x": 0.10, "pixel_scale_y": 0.10,
          "marker_mask": []}
SPEC = {"spec_id": "205-55R16", "roi": [0, 0, 320, 320], "template_version": "t-3"}
ITEM = {"item_id": "cord_geometry", "name": "帘线角度与间距", "class": "B",
        "algo": {"module": "cord_geometry",
                 "params": {"win_px": 31, "min_coherence": 0.35, "bend_tol_deg": 3.0,
                            "min_area_px": 400, "merge_gap_px": 24}},
        "rules": [{"field": "angle_deg", "nominal": 22.0, "tol": 1.5, "unit": "deg", "grade": "block"},
                  {"field": "pitch_mm", "nominal": 1.40, "tol": 0.15, "unit": "mm", "grade": "block"},
                  {"field": "bend_max_deg", "nominal": 0.0, "tol": 3.0, "unit": "deg", "grade": "review"}]}


def config_hash(*cfs):
    return hashlib.sha256(json.dumps(cfs, sort_keys=True, ensure_ascii=False)
                          .encode("utf-8")).hexdigest()[:12]


def synth(angle_deg=22.0, pitch_px=14.0, size=(320, 320), bend=None, seed=0):
    """合成帘线图。bend=(cx, cy, sigma_px, amp_px)：沿法线位移，模拟局部弯曲。"""
    h, w = size
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    t = np.deg2rad(angle_deg)
    dx = dy = np.zeros_like(xx)
    if bend is not None:
        cx, cy, sig, amp = bend
        g = np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * sig ** 2)))
        dx, dy = -np.sin(t) * amp * g, np.cos(t) * amp * g
    phase = ((xx + dx) * -np.sin(t) + (yy + dy) * np.cos(t)) / pitch_px
    img = 205.0 - 95.0 * (0.5 + 0.5 * np.cos(2 * np.pi * phase))
    img = cv2.GaussianBlur(img.astype(np.float32), (0, 0), 1.0)
    img += np.random.default_rng(seed).normal(0.0, 3.0, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def orientation_field(gray, win_px):
    """结构张量：返回帘线方向（弧度，模 pi）与相干性，两者都逐像素。"""
    g = gray.astype(np.float32)
    gx, gy = cv2.Scharr(g, cv2.CV_32F, 1, 0), cv2.Scharr(g, cv2.CV_32F, 0, 1)
    s = win_px / 3.0
    jxx = cv2.GaussianBlur(gx * gx, (0, 0), s)
    jyy = cv2.GaussianBlur(gy * gy, (0, 0), s)
    jxy = cv2.GaussianBlur(gx * gy, (0, 0), s)
    theta_grad = 0.5 * np.arctan2(2 * jxy, jxx - jyy)
    coh = np.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2) / (jxx + jyy + 1e-6)
    return theta_grad + np.pi / 2.0, coh


def wrap_pi(a):
    return (a + np.pi / 2.0) % np.pi - np.pi / 2.0


def dominant_angle(theta_line, coh, mask, min_coh):
    sel = mask & (coh > min_coh)
    if int(sel.sum()) < 200:
        return None
    t, w = theta_line[sel], coh[sel]
    return 0.5 * np.arctan2((w * np.sin(2 * t)).sum(), (w * np.cos(2 * t)).sum())


def cord_pitch(gray, angle_img, scale_normal):
    """沿帘线法线投影成一维，自相关第一个峰 + 抛物线亚像素插值。"""
    h, w = gray.shape
    ux, uy = np.cos(angle_img), np.sin(angle_img)
    s = np.linspace(-0.3 * min(h, w), 0.3 * min(h, w), 48)
    d = np.arange(-0.45 * w, 0.45 * w, 1.0)
    S, D = np.meshgrid(s, d)
    samp = cv2.remap(gray.astype(np.float32),
                     (w / 2.0 + S * ux - D * uy).astype(np.float32),
                     (h / 2.0 + S * uy + D * ux).astype(np.float32), cv2.INTER_LINEAR)
    prof = samp.mean(axis=1)
    prof = prof - prof.mean()
    ac = np.correlate(prof, prof, mode="full")[len(prof) - 1:]
    lo, hi = 4, len(prof) // 3
    k = lo + int(np.argmax(ac[lo:hi]))
    y0, y1, y2 = ac[k - 1], ac[k], ac[k + 1]
    lag = k + 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2)
    return float(lag), float(lag * scale_normal)


def merge_regions(regions, gap_px):
    """同类合并：包围盒间隙不超过 gap_px 的两块并成一块。"""
    merged = []
    for r in sorted(regions, key=lambda r: -r["area_px"]):
        for m in merged:
            ax, ay, aw, ah = m["bbox"]
            bx, by, bw, bh = r["bbox"]
            if max(ax - (bx + bw), bx - (ax + aw), ay - (by + bh), by - (ay + ah)) <= gap_px:
                wa, wb = m["area_px"], r["area_px"]
                m["centroid_px"] = [(m["centroid_px"][k] * wa + r["centroid_px"][k] * wb) / (wa + wb)
                                    for k in (0, 1)]
                m["bbox"] = [min(ax, bx), min(ay, by),
                             max(ax + aw, bx + bw) - min(ax, bx), max(ay + ah, by + bh) - min(ay, by)]
                m["area_px"], m["max_dev_deg"] = wa + wb, max(m["max_dev_deg"], r["max_dev_deg"])
                break
        else:
            merged.append(dict(r))
    return merged


def bend_regions(theta_line, coh, angle_ref, mask, p):
    """方向偏差超过 bend_tol_deg 的连通域，过滤小面积后合并。"""
    dev = np.abs(wrap_pi(theta_line - angle_ref))
    cand = ((dev > np.deg2rad(p["bend_tol_deg"])) & (coh > p["min_coherence"]) & mask).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    cand = cv2.morphologyEx(cv2.morphologyEx(cand, cv2.MORPH_CLOSE, k), cv2.MORPH_OPEN, k)
    n, lab, stats, cents = cv2.connectedComponentsWithStats(cand, 8)
    out = []
    for i in range(1, n):
        if int(stats[i, cv2.CC_STAT_AREA]) >= p["min_area_px"]:
            out.append({"area_px": int(stats[i, cv2.CC_STAT_AREA]),
                        "centroid_px": [float(cents[i][0]), float(cents[i][1])],
                        "max_dev_deg": float(np.degrees(dev[lab == i].max())),
                        "bbox": [int(stats[i, m]) for m in (cv2.CC_STAT_LEFT, cv2.CC_STAT_TOP,
                                                            cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT)]})
    return merge_regions(out, p["merge_gap_px"])


def measure(gray, device, spec, item):
    p = item["algo"]["params"]
    x0, y0, x1, y1 = spec["roi"]
    roi = gray[y0:y1, x0:x1]
    mask = np.ones(roi.shape, np.uint8)
    for poly in device["marker_mask"]:
        cv2.fillPoly(mask, [np.array(poly, np.int32)], 0)
    # 这里只应用了 marker_mask；叠层区与边缘静默区（要点 6）接生产时按 spec 的
    # layer_zones 与 edge_px 补在这里，补法是把对应像素置 0
    mask = mask.astype(bool)
    sx, sy = device["pixel_scale_x"], device["pixel_scale_y"]

    theta_line, coh = orientation_field(roi, p["win_px"])
    a_img = dominant_angle(theta_line, coh, mask, p["min_coherence"])
    if a_img is None:                       # 纹理不足：不许当成「没缺陷」
        return None, None
    angle_deg = float(np.degrees(np.arctan(np.tan(a_img) * sy / sx)))
    a_phys = float(np.arctan(np.tan(np.deg2rad(angle_deg)) * sx / sy))
    scale_normal = float(np.hypot(-np.sin(a_phys) * sx, np.cos(a_phys) * sy))
    pitch_px, pitch_mm = cord_pitch(roi, a_phys, scale_normal)
    regions = bend_regions(theta_line, coh, a_phys, mask, p)
    values = {"angle_deg": round(angle_deg, 2), "pitch_px": round(pitch_px, 2),
              "pitch_mm": round(pitch_mm, 3), "coherence_mean": round(float(coh[mask].mean()), 3),
              "bend_max_deg": round(max([r["max_dev_deg"] for r in regions], default=0.0), 2)}
    return values, {"theta_line": theta_line, "coh": coh, "regions": regions}


def judge(values, item):
    checks, verdict = [], "OK"
    for r in item["rules"]:
        ok = bool(abs(values[r["field"]] - r["nominal"]) <= r["tol"])
        checks.append({"field": r["field"], "value": values[r["field"]], "nominal": r["nominal"],
                       "tol": r["tol"], "unit": r["unit"], "ok": ok, "grade": r["grade"]})
        if not ok:
            verdict = "NG" if r["grade"] == "block" else ("REVIEW" if verdict == "OK" else verdict)
    return verdict, checks


def render(gray, spec, aux, values, verdict, path):
    vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    x0, y0, x1, y1 = spec["roi"]
    cv2.rectangle(vis, (x0, y0), (x1 - 1, y1 - 1), (0, 160, 0), 1)
    th, coh = aux["theta_line"], aux["coh"]
    for yy in range(16, th.shape[0] - 16, 24):          # 方向场箭头，长度按相干性
        for xx in range(16, th.shape[1] - 16, 24):
            if coh[yy, xx] > 0.4:
                L, dx, dy = 9.0 * coh[yy, xx], np.cos(th[yy, xx]), np.sin(th[yy, xx])
                cv2.line(vis, (x0 + xx - int(L * dx), y0 + yy - int(L * dy)),
                         (x0 + xx + int(L * dx), y0 + yy + int(L * dy)), (0, 200, 255), 1)
    for r in aux["regions"]:                            # 超差区域框
        bx, by, bw, bh = r["bbox"]
        cv2.rectangle(vis, (x0 + bx, y0 + by), (x0 + bx + bw, y0 + by + bh), (0, 0, 255), 2)
    for i, txt in enumerate(["angle=%.1f deg" % values["angle_deg"],
                             "pitch=%.2f mm" % values["pitch_mm"], "verdict=" + verdict]):
        cv2.putText(vis, txt, (6, 16 + 14 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 0), 3)
        cv2.putText(vis, txt, (6, 16 + 14 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1)
    cv2.imwrite(path, vis)


def run(tire_id, gray, device=DEVICE, spec=SPEC, item=ITEM, out_png=None):
    values, aux = measure(gray, device, spec, item)
    if values is None:
        return {"tire_id": tire_id, "verdict": "REVIEW", "reason": "too_few_texture_pixels"}
    verdict, checks = judge(values, item)
    rec = {"tire_id": tire_id, "spec": spec["spec_id"], "device": device["device_id"],
           "item": item["item_id"], "config_hash": config_hash(device, spec, item),
           "values": values, "checks": checks, "verdict": verdict,
           "regions": [{"area_px": r["area_px"], "centroid_px": [round(c) for c in r["centroid_px"]],
                        "max_dev_deg": round(r["max_dev_deg"], 2), "bbox": r["bbox"]}
                       for r in aux["regions"]]}
    if out_png:
        render(gray, spec, aux, values, verdict, out_png)
    return rec


if __name__ == "__main__":
    cases = [("T-ok", dict(angle_deg=22.0, pitch_px=14.0), 22.0, 14.0, "OK"),
             ("T-angle", dict(angle_deg=26.0, pitch_px=14.0), 26.0, 14.0, "NG"),
             ("T-pitch", dict(angle_deg=22.0, pitch_px=16.0), 22.0, 16.0, "NG"),
             ("T-bend", dict(angle_deg=22.0, pitch_px=14.0, bend=(170, 150, 22.0, 6.0)), 22.0, 14.0, "REVIEW")]
    hit, worst_ang, worst_pitch = 0, 0.0, 0.0
    for i, (tid, kw, true_ang, true_pitch, want) in enumerate(cases):
        rec = run(tid, synth(seed=i, **kw), out_png="verdict_%s.png" % tid)
        v = rec["values"]
        d_ang, d_pitch = v["angle_deg"] - true_ang, v["pitch_px"] - true_pitch
        worst_ang, worst_pitch = max(worst_ang, abs(d_ang)), max(worst_pitch, abs(d_pitch))
        hit += rec["verdict"] == want
        print("%-7s angle=%6.2f (%+5.2f)  pitch=%6.2f px (%+5.2f)  bend=%5.2f  %-6s want %s"
              % (tid, v["angle_deg"], d_ang, v["pitch_px"], d_pitch, v["bend_max_deg"], rec["verdict"], want))
    dev = dict(DEVICE, pixel_scale_y=0.12)      # 各向异性当量：物理 22°/1.40 mm 在图上呈 18.61°/11.93 px
    rec = run("T-aniso", synth(angle_deg=18.61, pitch_px=11.93, seed=9), device=dev)
    a, pm = rec["values"]["angle_deg"], rec["values"]["pitch_mm"]
    print("T-aniso angle=%.2f (want 22.00)  pitch=%.2f mm (want 1.40)  -> %s" % (a, pm, rec["verdict"]))
    ok = (hit == len(cases) and worst_ang <= 1.0 and worst_pitch <= 1.0
          and abs(a - 22) <= 0.5 and abs(pm - 1.40) <= 0.02)
    print("verdict %d/%d  误差上限 角度 %.2f° 间距 %.2f px  %s"
          % (hit, len(cases), worst_ang, worst_pitch, "PASS" if ok else "FAIL"))
    print(json.dumps(run("T-bend", synth(seed=3, angle_deg=22.0, pitch_px=14.0,
                                         bend=(170, 150, 22.0, 6.0))), ensure_ascii=False, indent=1))
    raise SystemExit(0 if ok else 1)          # 退出码才是验收判据，人看输出只用来核对
```

### 期望输出

`python3 labs/14-cord-item/lab14_cord_geometry.py` 在 320×320 的合成图上跑五个案例，输出六行摘要加一条完整 JSON。你会看到（实测，opencv 5.1.0、numpy 2.5.5）：

```text
T-ok    angle= 21.88 (-0.12)  pitch= 13.97 px (-0.03)  bend= 0.00  OK     want OK    
T-angle angle= 25.89 (-0.11)  pitch= 13.97 px (-0.03)  bend= 0.00  NG     want NG    
T-pitch angle= 21.90 (-0.10)  pitch= 16.01 px (+0.01)  bend= 0.00  NG     want NG    
T-bend  angle= 21.89 (-0.11)  pitch= 13.96 px (-0.04)  bend= 7.12  REVIEW want REVIEW
T-aniso angle=21.85 (want 22.00)  pitch=1.41 mm (want 1.40)  -> OK
verdict 4/4  误差上限 角度 0.12° 间距 0.04 px  PASS
```

括号里是测量值减真值。`T-ok` 偏 −0.12° 与 −0.03 px，判 `OK`；`T-angle` 真值 26°、量出 25.89°，与名义 22° 差 3.89° 超过 ±1.5°，判 `NG`；`T-pitch` 真值 16 px（1.60 mm），1.60 − 1.40 = 0.20 mm 超过 ±0.15 mm，判 `NG`；`T-bend` 两个数都对，注入的弯曲把局部偏差推到 7.12°，超过 3°，判 `REVIEW`。

`T-aniso` 验各向异性：物理 22°、1.40 mm 的帘线，在 0.10/0.12 mm/px 下呈现为 18.61° 与 11.93 px（算术：θ = atan(tan22°·0.10/0.12)，p = 1.40 ÷ hypot(sin22°·0.10, cos22°·0.12)），代码换算回 21.85° 与 1.41 mm；不做换算是 18.5°，差 3.4°。

最后那段 JSON 是 `T-bend` 的完整判定记录，关键几项：

```json
{
 "tire_id": "T-bend",
 "spec": "205-55R16",
 "device": "X1",
 "item": "cord_geometry",
 "config_hash": "5d369ae39747",
 "values": {
  "angle_deg": 21.89,
  "pitch_px": 13.96,
  "pitch_mm": 1.396,
  "coherence_mean": 0.974,
  "bend_max_deg": 7.12
 },
 "checks": [
  {
   "field": "angle_deg",
   "value": 21.89,
   "nominal": 22.0,
   "tol": 1.5,
   "unit": "deg",
   "ok": true,
   "grade": "block"
  },
  {
   "field": "pitch_mm",
   "value": 1.396,
   "nominal": 1.4,
   "tol": 0.15,
   "unit": "mm",
   "ok": true,
   "grade": "block"
  },
  {
   "field": "bend_max_deg",
   "value": 7.12,
   "nominal": 0.0,
   "tol": 3.0,
   "unit": "deg",
   "ok": false,
   "grade": "review"
  }
 ],
 "verdict": "REVIEW",
 "regions": [
  {
   "area_px": 4284,
   "centroid_px": [
    170,
    151
   ],
   "max_dev_deg": 7.12,
   "bbox": [
    122,
    112,
    97,
    79
   ]
  }
 ]
}
```

`config_hash` 改任何一个阈值都会变；`regions` 里 `area_px` 4284、质心 (170, 151)——注入的弯曲中心是 (170, 150)，差 1 px。

### 验证命令与通过标准

```bash
python3 labs/14-cord-item/lab14_cord_geometry.py
```

通过标准三条，全部满足才算过（退出码 0 才算过）：

1. 输出的第 6 行是 `verdict 4/4`，四个案例的判定与预期全部一致。
2. 角度误差上限不超过 1.00°、间距误差上限不超过 1.00 px（本次实测 0.12° 与 0.04 px，还差一个数量级的余量）。
3. `T-aniso` 的角度落在 22.0 ± 0.5°、间距落在 1.40 ± 0.02 mm。

再加一条自查，比上面三条更能说明你理解了代码：把 `T-aniso` 的 `pixel_scale_y` 改回 0.10，重跑，那一行应该变成 18.5° 左右并被判 `NG`。换算一拿掉，图像角与物理角就差 3.4°，这正是要点 2 那个偏差在另一个方向上的样子。

### 没有真实图怎么办

`synth()` 就是为此写的：真值（角度、间距、弯曲位置）是构造出来的，测量与判定都能验证。换成真实图只要三步：用 `cv2.imread(path, cv2.IMREAD_GRAYSCALE)` 读图替换 `synth(...)`；把 `SPEC["roi"]` 改成你图上帘线区的矩形；把 `DEVICE` 的两个当量改成第 6 章标定出来的值。真值从哪来：按 Lab 5 的做法，20 张图人工标定角度与间距，取其均值当真值，再用本章的代码去比。

真实图上会立刻遇到合成图里没有的两件事：边缘区相干性低（要点 6 的 15 px 规则），平场残留造成周期条纹（在间距测量里出现假的短周期）。两件都不是算法错，是区域选择错。

### 一个已知偏差，写在这里免得你去查

角度有约 0.12° 的系统偏差（实测），来源是梯度算子的方向依赖：3×3 的 Sobel 给 0.29°–0.30°，换成 Scharr 降到 0.12°，同一批合成图上只改了这一行。所以**角度输出前减去一个标定出来的常数偏移**，偏移写在设备层配置里（第 26 章设备层的 `angle_bias_deg`），别写在代码里。

## 读完后你应该能回答

1. 为什么整图 FFT 测角度在真实图上会失败？
2. 方向一致性掉到阈值以下，你会判「弯曲」还是「该区域配准失败」？凭什么区分？
3. 为什么间距不能用「相邻峰间距的平均」来算？

## 与前后章的关系

这一章把「测出来的数」变成了判定，用的是模板加公差加测量，没有用检测器。第 29 章处理另外两类更贵的几何量：接头与搭接、带束层偏移与边部锯齿——它们比帘线角度多一个前提，必须先配准到模板上。这类「量一个数」的检查项在框架里叫 `measure`，见附录 I。
