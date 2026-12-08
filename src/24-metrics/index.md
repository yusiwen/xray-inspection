# 第 24 章 · 指标：从像素一路算到轮胎

> - **状态**: 已复核 — 冷读挑过 8 处，其中 8 处改动正文（harness 的命中改为同类一对一、误报改按轮胎计、加 --fp-budget 按预算选阈值、补框中心判据、demo 埋入三类错误并重跑对齐三行数字、加数据哈希、四处算术标注）；补写 2026-12-08（增加第二、第三工件对照）
> - **读者起点**: 只会看 accuracy 和 mAP
> - **读完能做什么**: 能写出一个评测 harness，输出客户能直接读懂的那几个数
> - **计划篇幅**: 约 3600 字（计划值，非实测）
> - **本章 Lab**: Lab 13：写评测 harness，输入数据集目录 → 输出 report.md（逐类召回、轮胎级漏检@误报、漏检清单带图）

## 这一章讲什么

模型训完，你会得到一串数：mAP 0.74、准确率 95%、F1 0.81。这三句话在会议室里都活不过一个追问。mAP 是在什么 IoU 上算的、阈值取了多少、平均是把哪些类平均掉的；准确率的分母里有多少合格品；F1 假设漏检与误报代价相同，而它们差一个量级。指标不是越大越好，是指标与你的判定方式对得上才算数。

一个具体的失真：缺陷率 2% 的时候，一个永远输出“合格”的模型准确率是 98%（算术）。它一个缺陷都没找到，却在准确率上赢过你辛苦训出来的 95%。这就是为什么这个数不能进报告——不是它错，是它不携带信息。

这一章从最小单位往上走：像素、框、图、轮胎。每一层给出定义、用它的理由、以及它怎么骗你。最后落到一份报告的形状：一页纸、五个固定字段、一条命令生成。Lab 13 就是那个 harness——它输出的不是指标，是一个能签字的东西。

## 要点

- [ ] 像素级：IoU、Dice；框级：IoU、IoA（重叠面积占标注面积比）
- [ ] 为什么轮胎场景常用“命中即可”的判定：检出框覆盖缺陷 40% 就算命中
- [ ] PR 曲线与工作点选择：不是取 F1 最大，而是按漏检目标定阈值
- [ ] 核心指标：轮胎级漏检率（escapes）@ 每千条误报数；两数一起报才有意义
- [ ] 分级指标：严重/轻微/观察三档各自的召回目标
- [ ] 混淆矩阵与逐类召回：掩盖在平均值下的某一类崩塌
- [ ] 人工基线与现有软件基线：两组数并列，谁也没被平均掉
- [ ] 报告的形状：一页纸、固定字段、可机器生成，不允许手写拼凑
- [ ] 「数」的指标不是 AP 也不是 Dice：误差是上限、带单位、跨工件不可比

### 要点 1 · 像素级：IoU、Dice；框级：IoU、IoA（重叠面积占标注面积比）

四个数，两对。像素级的 IoU 是交集像素除以并集像素；Dice 是两倍交集除以两边面积之和。框级的 IoU 把面积换成框；IoA（intersection over area，有的文献写作 IoR，intersection over reference）是交集除以**标注**面积，分母只有一边。本书统一叫 IoA，因为第 16 章已经把“交集 ÷ 块面积”另叫 IoF，两个数不能同名。

| 指标 | 定义 | 用在哪 | 什么时候骗你 |
|---|---|---|---|
| 像素 IoU | 交像素 ÷ 并像素 | 分割、mask 标注 | 小目标上差 1 px 就掉一半，数值看着很差 |
| Dice | 2×交 ÷ (预+真) | 分割、医学影像 | 总比 IoU 高（IoU 0.5 时高 17 个点），混报会显得更好 |
| 框 IoU | 交框面积 ÷ 并框面积 | 检测器训练与通用评测 | 大缺陷框松、小缺陷框紧，同一模型两个极端 |
| 框 IoA | 交面积 ÷ 标注面积 | “看到就算”的工业判定 | 一个盖住整幅图的大框也能拿高分 |

最后一行是这一节唯一的坑：IoA 的分母只有标注，所以“框得越大，IoR 越高”。单用 IoR 的 harness 会被一个巨型框打穿，召回 1.0 而实际什么都没定位。两个补丁必须同时上：框面积不超过标注面积的 3 倍，且框中心落在缺陷区域内。这两条不是数学，是工程约定——Lab 13 里它们分别是 `AREA_CAP` 与 `centered()`。

像素级指标在轮胎项目里用得少，原因很朴素：你的标注是框，不是 mask。要报 Dice 就得先有像素级标注，而给 300 个缺陷描边的工作量，抵得上再标两千个框。想做分割的检查项（例如分层、走向）另说，那是第 20 章与第 30 章的事。

### 要点 2 · 为什么轮胎场景常用“命中即可”的判定：检出框覆盖缺陷 40% 就算命中

因为你要判的是“这条轮胎上有没有这个缺陷”，不是“框得多准”。缺陷的边界本来就模糊：开口是一条渐变的缝，异物与周围橡胶的过渡有十几像素，两个标注员画出来的框能差 20%。用 IoU 0.5 去卡，惩罚的是标注噪声，不是模型错误。

所以工业界常用的判据是覆盖：检出框盖住标注面积的比例达到阈值（本项目取 0.40）就算命中。这个数是约定，不是定理；0.4 的好处是容得下框的尺度分歧，同时挡得住“只碰到一点边”的假命中。

配三条规则，缺一条这个指标就会被玩坏。**一个标注只算一次命中**：同一处缺陷被三个框命中，多出来的两个算误报框（报告里按轮胎汇总，一条胎只开一次复核）。**面积比上限 3 倍**，见上一节。**同一张图上的多个标注各自独立计**，不合并成“这张图有缺陷”。

反例值得记住：一条宽 8 px、长 200 px 的开口，检出框（尺寸完全正确）只要沿宽度方向偏 3 px，框 IoU 就从 1.0 掉到 0.45；偏 5 px 掉到 0.23（算术，按框长宽都对、只沿宽度平移计）。用 IoU 0.5 卡，这两次“明明看见了”的检出都算漏检。而覆盖比分别是 0.63 与 0.38——前者命中，后者不命中，这个判据的分辨力正好落在你想区分的地方。

### 要点 3 · PR 曲线与工作点选择：不是取 F1 最大，而是按漏检目标定阈值

扫一遍阈值，每个阈值给你一对数：召回，以及每千条轮胎的误报数。把这对数画出来就是 PR 曲线（更准确说是召回与误报的关系曲线，因为分母不是“所有负样本”而是“每条轮胎”）。工作点就是你在曲线上选的那个点。

选点的规则不是 F1 最大。F1 假设漏检与误报代价相同，而它们的代价差一到两个量级：漏检是召回、索赔、安全事故，误报是复核工时。正确顺序是：先定误报预算，再在曲线上读这个预算下的召回，然后冻结阈值。

误报预算怎么定？把它翻译成工时。假设一条线每天 2700 条（按日产 2500–3000 条取中值，算术），允许每千条 12 个误报，就是每天 32 个复核任务，每个 40 秒共 21 分钟（算术，2700×12÷1000≈32 条，32×40÷60≈21 分钟）——一个班次的零头都不到。放到每千条 60 个，就是每天 108 分钟，需要专职一个人。这条换算比任何“业务方说能接受多少”都更能定下阈值。

Lab 13 把这个动作写成了一个参数：`--fp-budget 15` 会让 harness 从 0.05 扫到 0.95，取第一个满足预算的阈值。阈值不是拍出来的，是从预算里读出来的；这也是“漏检 @ 固定误报”里“固定”二字的实现方式。

三条纪律：曲线在验证集上算，阈值在验证集上定，测试集上只跑一次。阈值在测试集上扫过之后，报出来的指标就带上了一个你自己制造的乐观偏差，第 25 章会量化它有多大。曲线本身要留档，因为三个月后有人问“为什么是 0.31”，你得能翻出那张图。Lab 13 的 demo 只有一份数据，选点与报数不得不用同一份，正文里说清这一点，比假装它是 val 干净。

曲线在小样本上会有锯齿：相邻阈值点之间召回可能跳 5 个点，因为一个阈值只移动了三个缺陷的判定。这时不要取“曲线上的最高点”，那是在拟合噪声；按误报预算取交点，然后四舍五入到一个整数阈值，并在报告里写清“阈值 0.30，取自 val 上每千条 12 个误报的交点”。

### 要点 4 · 核心指标：轮胎级漏检率（escapes）@ 每千条误报数；两数一起报才有意义

轮胎级漏检率的定义：一条轮胎上至少有一个该等级的缺陷没被任何框命中，这条轮胎就算一次漏检（escape）。漏检率 = 漏检轮胎数 ÷ 总轮胎数。分母是轮胎，不是图，也不是缺陷。

这两个数必须取自同一个工作点：先按误报预算在曲线上定阈值，再在这个阈值上数漏检轮胎与误报轮胎。阈值换了，两个数一起变——Lab 13 的 demo 里，预算从每千条 15 放到 30，阈值从 0.65 掉到 0.50，轮胎级漏检从 3.8% 降到 2.1%，误报从 10.0 涨到 25.0。这就是为什么单点数字没有意义：它背后藏着一次没人写出来的取舍。

<svg viewBox="0 0 720 366" role="img" xmlns="http://www.w3.org/2000/svg">
<text x="80" y="30" font-size="13" fill="currentColor">漏检率 %</text>
<text x="660" y="292" font-size="13" fill="currentColor" text-anchor="end">每千条误报（个）</text>
<line x1="80" y1="182" x2="660" y2="182" stroke="currentColor" stroke-opacity="0.15" stroke-dasharray="2 5"/>
<line x1="80" y1="114" x2="660" y2="114" stroke="currentColor" stroke-opacity="0.15" stroke-dasharray="2 5"/>
<line x1="80" y1="46" x2="660" y2="46" stroke="currentColor" stroke-opacity="0.15" stroke-dasharray="2 5"/>
<line x1="273" y1="46" x2="273" y2="250" stroke="currentColor" stroke-opacity="0.15" stroke-dasharray="2 5"/>
<line x1="467" y1="46" x2="467" y2="250" stroke="currentColor" stroke-opacity="0.15" stroke-dasharray="2 5"/>
<line x1="80" y1="250" x2="660" y2="250" stroke="currentColor" stroke-opacity="0.85"/>
<line x1="80" y1="46" x2="80" y2="250" stroke="currentColor" stroke-opacity="0.85"/>
<line x1="76" y1="250" x2="80" y2="250" stroke="currentColor" stroke-opacity="0.85"/>
<text x="72" y="254" font-size="12" fill="currentColor" text-anchor="end">0</text>
<line x1="76" y1="182" x2="80" y2="182" stroke="currentColor" stroke-opacity="0.85"/>
<text x="72" y="186" font-size="12" fill="currentColor" text-anchor="end">2</text>
<line x1="76" y1="114" x2="80" y2="114" stroke="currentColor" stroke-opacity="0.85"/>
<text x="72" y="118" font-size="12" fill="currentColor" text-anchor="end">4</text>
<line x1="76" y1="46" x2="80" y2="46" stroke="currentColor" stroke-opacity="0.85"/>
<text x="72" y="50" font-size="12" fill="currentColor" text-anchor="end">6</text>
<line x1="80" y1="250" x2="80" y2="254" stroke="currentColor" stroke-opacity="0.85"/>
<text x="80" y="268" font-size="12" fill="currentColor" text-anchor="middle">0</text>
<line x1="273" y1="250" x2="273" y2="254" stroke="currentColor" stroke-opacity="0.85"/>
<text x="273" y="268" font-size="12" fill="currentColor" text-anchor="middle">10</text>
<line x1="467" y1="250" x2="467" y2="254" stroke="currentColor" stroke-opacity="0.85"/>
<text x="467" y="268" font-size="12" fill="currentColor" text-anchor="middle">20</text>
<line x1="660" y1="250" x2="660" y2="254" stroke="currentColor" stroke-opacity="0.85"/>
<text x="660" y="268" font-size="12" fill="currentColor" text-anchor="middle">30</text>
<line x1="370" y1="46" x2="370" y2="250" stroke="currentColor" stroke-opacity="0.75" stroke-dasharray="5 4"/>
<text x="370" y="40" font-size="12" fill="currentColor" text-anchor="middle">误报预算 15</text>
<path d="M 150 74 C 170 82, 236 109, 273 121 C 310 133, 338 141, 370 148 C 402 155, 435 160, 467 165 C 499 170, 534 175, 563 179 C 592 183, 627 186, 640 187" fill="none" stroke="currentColor" stroke-width="2"/>
<circle cx="273" cy="121" r="4.5" fill="currentColor"/>
<circle cx="563" cy="179" r="4.5" fill="currentColor"/>
<text x="273" y="107" font-size="13" fill="currentColor" text-anchor="middle">①</text>
<text x="563" y="165" font-size="13" fill="currentColor" text-anchor="middle">②</text>
<text x="80" y="326" font-size="13" fill="currentColor">① 阈值 0.65：漏检 3.8%，每千条误报 10.0 —— 在预算内，选它</text>
<text x="80" y="350" font-size="13" fill="currentColor">② 阈值 0.50：漏检 2.1%，每千条误报 25.0 —— 超预算，不放</text>
</svg>

图 24-1 · 同一个模型把阈值从 0.65 放到 0.50，工作点沿曲线向右下滑：误报从每千条 10.0 涨到 25.0，越过预算线，只换回 1.7 个点的漏检。选点先看预算线，再看线内的召回。

为什么按轮胎：客户按条赔钱，不按图。同一条轮胎有四张片子，图级指标会把一次漏检稀释成四分之一，而事故不会因为你拍了四张就变小。

为什么两个数必须一起报：它们是一对坐标。只看漏检，你可以把阈值压到 0，每条轮胎报一百个框，漏检接近零；只看误报，你可以什么都不报，误报为零。任何单个数字都可以被另一个方向的极端取值刷出来，所以“漏检 3.8% @ 每千条 10.0 个误报”才是完整的一句话，缺一半就没有意义。同一个道理也解释了 mAP：两个 mAP 都是 0.74 的模型，在同一个固定误报预算上可以差 4 个点的轮胎级漏检，因为 mAP 把整条曲线压成了一个数。

误报的单位同样要说死：一条胎上冒五个假框，复核员只开一次单，所以本项目按**轮胎**计误报，一条胎只算一次。框级计数会大好几倍，第 19 章算过两者能差一个量级，混着用就是两份报告各说各话。

行业材料里的期望也是成对出现的：误报率低于 5%，同时更期望漏报为零{R9}。这句话有两个坑：一个是“零漏报”没法验收——任何测试集都有一个由样本量决定的分辨下限，小到一定程度你就只能写“未检出”（第 25 章给算法），另一个是 5% 的分母没写——是每条轮胎、每张图，还是每个检查项？不问清，验收时一定吵架。我的写法是把分母写死在自己的报告里（每千条轮胎），再问对方的口径。

三个层次的指标各有归属：像素级回答“分割得好不好”，图级回答“这一块有没有问题”，轮胎级回答“这条能不能放行”。报告里只放第三个，前两个放附录。

### 要点 5 · 分级指标：严重/轻微/观察三档各自的召回目标

同一个缺陷，判成“严重”还是“轻微”，决定了它是停机还是记录。所以召回不能只有一个数，要按等级分开报。

三档的定义来自第 7 章的检查项表，这里只说指标形状。严重档是安全相关（开口、缺层、自由钢丝），漏一个就是事故；轻微档是外观与客户投诉（气泡、杂质）；观察档是趋势与工艺反馈（局部稀疏、轻微偏移）。目标值我按这个顺序提：严重 ≥0.98、轻微 ≥0.90、观察 ≥0.70（判断：这是我在合同里会写的目标，具体数字要按你的误报预算和人工基线重算，不能照抄）。

分级最实际的作用是分配误报预算。每千条 15 个误报不该平均分给三档：严重档可以占 10 个，因为它值这个复核成本；观察档占 1 个，多了就直接降级成“只记录不报警”。这样阈值可以按档分别定，而不是一个全局数硬扛三个不同的代价。

反例是把分级做成事后贴标签：模型只输出“有缺陷”，等级由复核员填。结果是复核员要给每一条报警判等级，工时降不下来，系统上线三个月后被关掉。分级必须是模型输出的一部分，才有资格进入融合与排序（第 31 章）。

还有一种更贵的错误：把严重判成观察。它不表现为漏检，表现为“系统报了，但没人当回事”，比漏检更难查。

### 要点 6 · 混淆矩阵与逐类召回：掩盖在平均值下的某一类崩塌

平均值是这个行业最有效的谎话。某篇论文的工业数据集有 8326 张图、58 类缺陷{R10}，平均下来每类 143 张（算术）。平均值掩盖的是长尾：有些类几百张，有些类只有个位数。把 58 个类的召回平均，等于让样本多的类替样本少的类背书。

所以报告里必须有逐类召回，而且必须有“最差那一类”。我建议在结论区直接放一行“最差逐类召回”，因为它是唯一不会被平均值洗掉的信号。

混淆矩阵的读法是两件事。对角线看每类的召回；非对角看谁被误判成谁。非对角上的大块往往不是模型问题，是**标注口径问题**：两类缺陷在标注规范里本来就重叠，标注员自己都分不清。这时正确动作是回去改口径（第 15 章），或者把两类合并成一个检查项，而不是加数据。

一条可执行的判定顺序：逐类召回低于 0.6 的类，先看样本数（少于 50 就补样本），再看混淆对（和谁混就查那一对的标注规范），最后才怀疑模型。顺序反了，你会用三个月调一个本来就该合并的类。

逐类召回必须带分母，写成“0.60（3/5）”而不是“0.60”。3 个命中里的 2 个差异是噪声，300 个命中里的差异才是信号；同一个数字 0.6，前者什么都不能说明，后者能说明很多。这也是第 25 章要接的地方：表格里的每一格都要能读出它的不确定度。

### 要点 7 · 人工基线与现有软件基线：两组数并列，谁也没被平均掉

你要证明系统有用，参照物只有两个：人工，和厂里已经在用的那套软件。两个基线都要在同一份测试集上跑，并且**用同一套指标**。

人工基线的做法：抽一批图，让两位质检员独立判，不给模型输出，按产线节拍限时（每张 20–30 秒{R8}），再由第三人仲裁分歧。两位质检员之间的一致性用 Kappa 度量，工业视觉里通常落在 0.6 到 0.75（判断：这是经验区间{J1}，你的项目必须自己实测）。一致性不到 0.6 的话，先别比模型，先修标注规范——你连“正确答案”都没有。

现有软件基线的做法更简单也更难：让对方导出他们同一批图的判定结果。拿不到导出，就用屏幕截图人工转录，五十条也够。

三方并列的表长这样，注意它没有任何平均值：

| 主体 | 严重档漏检 | 每千条误报 | 与仲裁的一致性 |
|---|---|---|---|
| 人工（限时、盲判） | 待测 | 不适用 | Kappa 待测 |
| 现有软件 | 待测 | 待测 | 待测 |
| 你的系统 | 待测 | 待测 | 待测 |

不适用比编一个数诚实。表里每个“待测”都必须由同一次 harness 跑出来，这就是 Lab 13 存在的理由：报告不能手写。

### 要点 8 · 报告的形状：一页纸、固定字段、可机器生成，不允许手写拼凑

一份能被签字的报告有五个固定段落，顺序不变：**头**（run 标识、模型版本、数据版本与哈希、阈值）、**结论**（三行，每行带通过与不通过）、**逐类**（召回与命中数）、**分级**（三档召回）、**漏检清单**（每条带轮胎号、图名、类、最大覆盖；清单只印前 40 条，全量写同名 CSV，这样报告才真的是一页纸）。一页纸，前两段必须能在十秒内读完。

四条硬规矩。**机器生成**：报告由 harness 写文件，人不编辑；手改过一次，这份报告的解释权就没了。**字段固定**：字段名进文档，所有报告同名同义，可以横向比较。**带版本**：模型与数据的哈希写进头，半年后能复现。**带判定**：每个数旁边写目标与通过与否，不留给读者自己判断——读者通常没空判断。

Lab 13 就是这条命令的实现。它不依赖模型框架，只吃两个目录：标注与预测，都是 YOLO 格式的文本。这样任何模型、任何语言写的推理都能接进来。头一行里的数据哈希是图像清单的 sha256 前 12 位，换过数据它就变，这是“半年后能复现”那一条的最低成本做法。

```python
#!/usr/bin/env python3
"""Lab 13：评测 harness。一个数据集目录进，一份 report.md 出。

  python3 eval.py --demo --out report.md       # 没有数据时先跑通报告形状
  python3 eval.py --data data/toy --out report.md

目录约定（--data）：manifest.csv 为 image,tire_id,spec；
labels/<stem>.txt 是 YOLO 标注 cls cx cy w h（归一化）；
preds/<stem>.txt 是 cls conf cx cy w h。
"""
import argparse
import hashlib
import random
from collections import defaultdict
from pathlib import Path

SEVERITY = {1: "severe", 2: "minor", 3: "watch"}   # 类号 → 等级，按你的检查项改
HIT = 0.40                                          # 覆盖 40% 即算命中
AREA_CAP = 3.0                                      # 框面积超过标注 3 倍就不算命中，挡大框刷分
FP_PER = 1000
LIST_CAP = 40                                       # 报告里只印前 40 条，全量写 CSV
TARGET = {"escape": 0.01, "fp": 15.0, "worst": 0.80}   # 验收线：三个数写进合同


def load_boxes(path, conf):
    """每行一个框：cls 后面 4 个数；预测多一列置信度，标注没有就补 1.0。"""
    out = []
    if not path.exists():
        return out
    for line in path.read_text().splitlines():
        f = line.split()
        if not f:
            continue
        v = [float(x) for x in f[1:]]
        if conf and len(v) == 4:            # 有的导出不带置信度：当成 1.0
            v = [1.0] + v
        if len(v) != (5 if conf else 4):
            raise SystemExit(f"{path}: 每行应有 {5 if conf else 4} 个数，读到 {len(v)}")
        out.append((int(f[0]), *(v if conf else [1.0] + v)))
    return out


def area(box):
    return box[4] * box[5]


def coverage(gt, pr):
    """标注框被检出框覆盖的面积比（IoA）。"""
    _, _, gx, gy, gw, gh = gt
    _, _, px, py, pw, ph = pr
    x1, y1 = max(gx - gw / 2, px - pw / 2), max(gy - gh / 2, py - ph / 2)
    x2, y2 = min(gx + gw / 2, px + pw / 2), min(gy + gh / 2, py + ph / 2)
    return max(0.0, x2 - x1) * max(0.0, y2 - y1) / (gw * gh + 1e-9)


def centered(gt, box):
    """框中心是否落在标注框里：挡“斜着盖一大块”的框，与面积上限是两条互相补位的规则。"""
    _, _, gx, gy, gw, gh = gt
    return abs(box[2] - gx) <= gw / 2 and abs(box[3] - gy) <= gh / 2


def best_for(gt, boxes, taken=None, same_class=True):
    """覆盖最大的那个框：默认只认同类，taken 里的框已经被别的标注吃掉了。"""
    best, best_cov = None, 0.0
    for i, box in enumerate(boxes):
        if taken and i in taken:
            continue
        if (same_class and box[0] != gt[0]) or area(box) > AREA_CAP * area(gt):
            continue
        if same_class and not centered(gt, box):
            continue
        c = coverage(gt, box)
        if c > best_cov:
            best, best_cov = i, c
    return best, best_cov


def evaluate(rows, gts, prs, thresh):
    cls_stat, lvl_stat = defaultdict(lambda: [0, 0]), defaultdict(lambda: [0, 0])
    missed, escaped, fp_tires = [], set(), set()
    for r in rows:
        stem = Path(r["image"]).stem
        p = sorted((b for b in prs.get(stem, []) if b[1] >= thresh), key=lambda b: -b[1])
        taken = set()
        for gt in gts.get(stem, []):
            lvl = SEVERITY.get(gt[0], "watch")
            cls_stat[gt[0]][1] += 1
            lvl_stat[lvl][1] += 1
            i, c = best_for(gt, p, taken)
            if i is not None and c >= HIT:
                taken.add(i)                        # 一个框只算一次命中，一个标注也只吃一个框
                cls_stat[gt[0]][0] += 1
                lvl_stat[lvl][0] += 1
            else:
                _, c_all = best_for(gt, p, same_class=False)   # 清单报最像的框（不分类），便于定位
                missed.append((r["tire_id"], stem, gt[0], round(c_all, 2)))
                if lvl == "severe":
                    escaped.add(r["tire_id"])
        if len(taken) < len(p):
            fp_tires.add(r["tire_id"])              # 误报按轮胎计：一条胎多几个框也只算一次复核
    return {"tires": len({r["tire_id"] for r in rows}), "images": len(rows),
            "cls": dict(cls_stat), "lvl": dict(lvl_stat),
            "escaped": sorted(escaped), "fp_tires": sorted(fp_tires), "missed": missed}


def pick_threshold(rows, gts, prs, budget):
    """在“每千条误报 ≤ budget”的约束下取召回最高的阈值（0.05 一格）。

    这一步只在验证集上做；测试集上只跑选好的这一个阈值（第 25 章）。
    """
    for i in range(1, 20):
        t = round(0.05 * i, 2)
        res = evaluate(rows, gts, prs, t)
        fp = len(res["fp_tires"]) * FP_PER / max(res["tires"], 1)
        if fp <= budget:
            return t, res, fp
    t = 0.95                                        # 连最高档都超预算：如实报红，不偷偷放宽
    res = evaluate(rows, gts, prs, t)
    return t, res, len(res["fp_tires"]) * FP_PER / max(res["tires"], 1)


def demo_dataset(n_tires=2000):
    """无真实数据时覆盖全流程：约 2000 条轮胎，三类植入错误各一处以上。"""
    rng, rows, gts, prs = random.Random(13), [], {}, {}
    for t in range(n_tires):
        for side in ("A", "B"):
            if rng.random() < 0.02:
                continue
            stem = f"T{t:04d}_{side}"
            rows.append({"image": stem + ".png", "tire_id": f"T{t:04d}"})
            g = [(rng.choice([1, 2, 3]), 1.0, rng.uniform(.2, .8), rng.uniform(.2, .8),
                  rng.uniform(.03, .08), rng.uniform(.03, .08)) for _ in range(rng.choice([0, 0, 1, 1, 2]))]
            conf = rng.uniform(.70, .99) if rng.random() < .96 else rng.uniform(.55, .70)
            prs[stem] = [(b[0], conf, b[2] + rng.gauss(0, b[4] * .08),
                          b[3] + rng.gauss(0, b[5] * .08), b[4], b[5]) for b in g if rng.random() < .97]
            if rng.random() < .03:          # 纹理上冒出来的低分框：拉出一条误报曲线
                prs[stem].append((rng.choice([1, 2, 3]), rng.uniform(.20, .70),
                                  rng.uniform(.1, .9), rng.uniform(.1, .9), .03, .03))
            gts[stem] = g
    for stem in [s for s in gts if any(b[0] == 1 for b in gts[s])][:2]:
        prs[stem] = [b for b in prs[stem] if b[0] != 1]           # 植入 1：严重档整框丢失
    for stem in [s for s in gts if gts[s] and gts[s][0][0] != 1][:3]:
        b = prs[stem][0]                                          # 植入 2：位置对、类号错
        prs[stem][0] = (b[0] % 3 + 1, b[1], b[2], b[3], b[4], b[5])
    for row, cls in ((rows[7], 2), (rows[130], 3)):               # 植入 3：纯假框
        prs[Path(row["image"]).stem].append((cls, .72, .5, .5, .04, .04))
    return rows, gts, prs


def load_dir(data):
    rows, gts, prs = [], {}, {}
    if not (data / "manifest.csv").exists():
        raise SystemExit(f"{data}/manifest.csv 不存在；没有数据时先用 --demo")
    for line in (data / "manifest.csv").read_text().splitlines()[1:]:
        if line.strip():
            img, tire = [x.strip() for x in line.split(",")[:2]]
            rows.append({"image": img, "tire_id": tire})
            stem = Path(img).stem
            gts[stem] = load_boxes(data / "labels" / f"{stem}.txt", False)
            prs[stem] = load_boxes(data / "preds" / f"{stem}.txt", True)
    return rows, gts, prs


def render(res, meta):
    def verdict(ok, line):
        return ("通过" if ok else "未通过") + f"（{line}）"

    n = max(res["tires"], 1)
    esc, fpk = len(res["escaped"]) / n, len(res["fp_tires"]) * FP_PER / n
    worst = min(((c, h / t) for c, (h, t) in res["cls"].items()), key=lambda x: x[1], default=(0, 1.0))
    lines = [f"# 评测报告 · {meta['run']}", "",
             f"模型 {meta['model']} · 数据 {meta['data']}@{meta['digest']} · 阈值 {meta['thresh']}",
             f"轮胎 {res['tires']} 条 / 图 {res['images']} 张 / 命中判据 覆盖 ≥{HIT} 且面积 ≤{AREA_CAP}×", "",
             "## 结论", "", "| 指标 | 值 | 判 |", "|---|---|---|",
             f"| 严重缺陷漏检（轮胎级） | {len(res['escaped'])}/{n} = {esc:.3f} | "
             f"{verdict(esc <= TARGET['escape'], '目标 ≤%.2f' % TARGET['escape'])} |",
             f"| 误报（每千条轮胎） | {fpk:.1f} | "
             f"{verdict(fpk <= TARGET['fp'], '预算 ≤%.0f' % TARGET['fp'])} |",
             f"| 最差逐类召回 | 类{worst[0]} {worst[1]:.3f} | "
             f"{verdict(worst[1] >= TARGET['worst'], '目标 ≥%.2f' % TARGET['worst'])} |"]
    for title, stat in (("逐类", res["cls"]), ("分级", res["lvl"])):
        lines += ["", f"## {title}", "", "| 键 | 召回 | 命中/总数 |", "|---|---|---|"]
        lines += [f"| {k} | {h / t:.3f} | {h}/{t} |" for k, (h, t) in sorted(stat.items())]
    lines += ["", "## 漏检清单", "", "| tire_id | image | 类 | 最大覆盖 |", "|---|---|---|---|"]
    lines += [f"| {a} | {b} | {c} | {d} |" for a, b, c, d in res["missed"][:LIST_CAP]]
    if len(res["missed"]) > LIST_CAP:
        rest = len(res["missed"]) - LIST_CAP
        lines.append(f"| … | 其余 {rest} 条见 {meta['csv']} | — | — |")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data")
    ap.add_argument("--out", default="report.md")
    ap.add_argument("--thresh", type=float, default=None)
    ap.add_argument("--fp-budget", type=float, default=TARGET["fp"])
    ap.add_argument("--demo", action="store_true")
    a = ap.parse_args()
    if not a.demo and not a.data:
        ap.error("要么 --demo，要么 --data <目录>")
    rows, gts, prs = demo_dataset() if a.demo else load_dir(Path(a.data))
    digest = hashlib.sha256("\n".join(sorted(r["image"] for r in rows)).encode()).hexdigest()[:12]
    if a.thresh is None:
        t, res, fpk = pick_threshold(rows, gts, prs, a.fp_budget)
        src = f"按预算 ≤{a.fp_budget:.0f}/千条、在 val 曲线上选"
    else:
        t, src = a.thresh, "手动指定"
        res = evaluate(rows, gts, prs, t)
        fpk = len(res["fp_tires"]) * FP_PER / max(res["tires"], 1)
    out = Path(a.out)
    csv = out.with_suffix(".missed.csv")
    csv.write_text("tire_id,image,cls,max_cov\n" +
                   "\n".join(",".join(map(str, r)) for r in res["missed"]) + "\n", encoding="utf-8")
    out.write_text(render(res, {"run": "demo" if a.demo else "local",
                                "model": "合成预测" if a.demo else a.data,
                                "data": "demo" if a.demo else a.data, "digest": digest,
                                "thresh": f"{t:.2f}（{src}）", "csv": csv.name}), encoding="utf-8")
    print(f"阈值 {t:.2f}：误报 {fpk:.1f}/千条，严重漏检 {len(res['escaped'])}/{res['tires']}")
    print(f"{out}: {res['tires']} 条轮胎, 严重漏检 {len(res['escaped'])} 条, "
          f"误报轮胎 {len(res['fp_tires'])} 条, 漏检 {len(res['missed'])} 处")


if __name__ == "__main__":
    main()
```

写进 `eval.py`，先在没有数据的情况下跑：

```bash
python3 eval.py --demo --out report.md
wc -l report.missed.csv       # 201 = 表头 + 200 条漏检
```

你会看到 `report.md: 1999 条轮胎, 严重漏检 75 条, 误报轮胎 20 条, 漏检 200 处`，报告里结论区三行长这样：

```text
| 严重缺陷漏检（轮胎级） | 75/1999 = 0.038 | 未通过（目标 ≤0.01） |
| 误报（每千条轮胎） | 10.0 | 通过（预算 ≤15） |
| 最差逐类召回 | 类1 0.929 | 通过（目标 ≥0.80） |
```

这三行是这一章最重要的输出形态：逐类召回 0.93 到 0.95 全部通过、误报 10.0 也通过，而轮胎级漏检 3.8% 不通过。如果只报逐类召回，这个模型会被放行；只报漏检，你又会误以为它全面不行。判断通过的标准是三条同时满足目标，任何一条红就是红。`--demo` 的数字是固定的（种子写死），所以你可以对着上面的三行逐字核对你的输出；对不上，说明你改坏了哪一处。

demo 里埋了三种错误，正好各对应报告里的一列：两处严重档的框被整个删掉（进漏检清单，最大覆盖 0.0）；三处框位置对、类号错（也进清单，但最大覆盖是 0.86 以上——**这就是清单里那个高覆盖却算漏检的读法**，先查类号，别急着调阈值）；两个纯假框（只进误报的那一行，因为它们所在的轮胎上没有任何标注，不构成漏检）。

接真实数据时按目录约定放三个东西：`manifest.csv`（image、tire_id、spec 三列）、`labels/`、`preds/`。数据还没到手时，用 `--demo` 跑通形状，先让报告进你的发布流程；有数据之后只换 `--data`，报告结构一行不改。这一步的顺序很重要——先有报告格式，再谈指标好坏，反过来你会得到一份每次都不一样的手工 PPT。

### 要点 9 · 「数」的指标不是 AP 也不是 Dice

数的指标不是 AP。AP 与 Dice 都是比值，取值压在 0 到 1 之间，「越大越好」由定义自带，方向不用另写；圈数、间距、电极长度是带量纲的测量值，判据是误差的上限，越低越好。方向必须写进判据，否则默认比较是「大于门槛即通过」，1.2875 会被判成达标（实测，见附录 I）。第三个工件接入时第一次踩到这个坑：换个域，失败就被刷成绿色。

单位也不能省。圈、µm、m 各有各的标尺，同一张表里并列，只能在同一工件、同一指标上横向比。跨工件不可比；也不能和 Dice 放进同一张表——一个是无量纲的重叠比，一个是物理量，平均到一起没有意义。

未达标就写未达标。160 张 test 切片上，圈数绝对误差 1.2875 圈，门槛 1.0；但一只电芯差 1.29 圈不是「大概对」：少一圈，电极长度就差约 2%。间距 0.74%、电极长度 3.45% 都过了 5% 的门槛（实测，见附录 I），三个数各有单位，各判各的，不摊成一句「测量精度良好」。

## 读完后你应该能回答

1. 为什么“准确率 95%”在缺陷率 2% 的场景里毫无信息量？把它换算成“永远判合格”的准确率。
2. 两个模型 mAP 一样，怎么用“漏检 @ 固定误报”把它们区分开？
3. 你的报告里为什么必须同时出现漏检率与每千条误报？只报一个会发生什么？

## 与前后章的关系

划分（第 23 章）保证测试集干净，这一章把干净的数据算成客户认的数，第 25 章回答“这两个数的差是不是真的”。指标定义一旦定下来就该写进文档与合同，因为它会被后面每一个报告、每一次验收引用。
