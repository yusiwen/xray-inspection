# 第 12 章 · 形态学、骨架化与亚像素测量

> - **状态**: 已复核 — 冷读挑过 11 处，其中 10 处改动正文（自适应阈值理论值多乘了 2、SE 尺寸与开运算反例的机制写错、整像素误差上界按一条边算、误差预算 0.02 应为 0.03、要点 5 的 C=5 与要点 1 的实测冲突、Lab 6 高噪声段补成 10 个种子）；补写 2026-12-08（增加第二、第三工件对照）；扩写 2026-12-08（补原理层：给零基础读者的推导与手算）
> - **读者起点**: 会二值化
> - **读完能做什么**: 能量出一条带误差预算的测量流水线（宽度、间距、偏移），并说明每一步的误差来源
> - **计划篇幅**: 约 3600 字（计划值，非实测）
> - **本章 Lab**: Lab 6：测量一个“搭接宽度”，并给出测量重复性（同一张图不同参数下标准差）

## 这一章讲什么

前面两章都在回答“这段区域的纹理对不对”。这一章回答另一个问题，而且它是 B 类检查项的全部：**这个量是多少毫米**。搭接宽度、接头开口、带束偏移、边部锯齿幅度，都属于这一类。它们不需要缺陷样本，只需要一个模板、一个公差，和一条能量出数的流水线。

难点不在“怎么量”，在“量出来的数凭什么可信”。一条 4 mm 的搭接，用整像素方法测出 3.94 mm，用亚像素方法测出 4.00 mm——两个数都“看起来”对，差别是 0.06 mm，而公差可能是 0.3 mm。如果你不知道这个偏差从哪来、量级多少，你就没法回答客户那句“你的系统准不准”。所以本章的产出不是一条流水线，是**一条带误差预算的流水线**：每个环节贡献多少不确定度，写在一张表里，加起来和公差比。

三件事按顺序讲：先把灰度变成区域（阈值），再把区域变成形状（形态学、骨架），最后把形状变成数（亚像素）。每一节都给一个“你会看到的错误”，因为这三步的错误都不会报错。

**阈值把灰度变成「是/不是」。** 之后所有几何量都从这张二值图长出来：面积是数点，宽度是两列坐标相减，线状物是骨架。阈值错一步，后面每一步都在错的形状上算准——误差不报错，只进预算。

**形态学是拿一个小形状去试探图。** 腐蚀问的是「B 能不能放进亮区」，这句话带进了形状约束：3 px 的亮线放不下 5×5 方块，被删；20 px 的亮块放得下，留下。阈值只分灰度，分不出细与粗。

**像素级边缘本身就带 ±0.5 px 的不确定度。** 整像素的边只能落在网格上，上界半个像素（要点 4 算得 1/√12 ≈ 0.29 px）。亚像素能压到 0.1 px，却压不过系统误差：尺子、模糊、阈值偏差都不会因为多测几张而变小。

## 要点

- [ ] 阈值策略：全局 Otsu、局部自适应、双阈值滞后；低对比度下的替代方案
- [ ] 形态学：开闭、顶帽/黑帽（分离细线与背景）、连通域筛选
- [ ] 骨架化与细化：端点、分支、断点，正好对应“断线”这类缺陷
- [ ] 亚像素：边缘模型、灰度矩、拟合；为什么 1 px 误差在 0.1 mm/px 下就是 0.1 mm
- [ ] 测量流水线示例：接头开口宽度 = 两端点距离，怎么排除端部毛刺
- [ ] 误差预算：采集模糊 + 分割偏差 + 拟合残差，写成一张表
- [ ] 公差的来源：工艺公差不是算法定的，要向客户要
- [ ] 测量精度先被标定卡住：误差预算的第一项是标尺，不是算法

### 要点 1 · 阈值策略：全局 Otsu、局部自适应、双阈值滞后；低对比度下的替代方案

Otsu 做的事是：在所有可能的阈值里，选那个让“两类之间的方差”最大的。写成式子就是最大化 σ_b² = ω₀ω₁(μ₀ − μ₁)²，ω 是两类的像素占比，μ 是两类的均值。它有一个隐含假设：直方图是双峰的。真实图上很少是。

实测两个失手场景（合成图，背景 150、σ=3、缺陷占 3.1%）：

- 图里多了一条 210 的亮边（夹具、标记、条码都长这样）。Otsu 阈值落在 164，判为前景的比例是 **0.913**，真值是 0.031——多判了 30 倍，整幅图几乎全被当成缺陷。
- 缺陷对比度降到 10 DN。Otsu 阈值落在 148，前景 0.277，仍然多判 9 倍。原因不是对比度低，是缺陷类的方差被 σ=3 的噪声撑大，类间方差公式更愿意把阈值放在“背景内部”而不是两类之间。

局部自适应阈值（`adaptiveThreshold`，邻域均值减常数 C）解决的是“背景亮度不均”，代价是它把噪声也当成信号。实测：一张纯平场（σ=3），blockSize=31、C=5 时假前景占 **7.0%**（实测）。单侧正态的理论值 Φ(−C/σ) 只有 4.8%，实测高出一半——窗口均值自己带噪声、阈值又按 uint8 取整，理论值只能当量级参考，别拿它定阈值。C 是唯一要紧的旋钮：同一张图 C 从 5 加到 10，实测假前景掉到 0.1%。也就是说在一片什么都没有的区域，它会稳定地产出一层细胞状的斑点，面积、周长、连通域数全部不为零。任何“最小面积 20 px”的过滤都挡不住它，因为斑点连成片。

双阈值滞后（hysteresis）是唯一对低对比度有效的阈值类方法：高阈值取“确定是缺陷”的种子，低阈值取“可能是”，只有与种子连通的低阈值像素才保留。它等价于形态学的条件膨胀，代价是要两个阈值，而且两个都要标定。

低对比度到阈值根本不成立时（缺陷与背景差 1–2 DN，噪声 σ=3），正确的做法是**别做阈值**：用模板差（第 13 章）、用梯度而不是灰度、用相位一致性。这不是妥协，是承认“分割”这个动作需要信噪比，而你没有。

| 方法 | 依赖的假设 | 典型失手 | 用在哪 |
|---|---|---|---|
| 全局 Otsu | 双峰直方图 | 有第三条灰度时全图判前景 | 均匀背景、单一批次 |
| 局部自适应 | 局部背景比目标亮 | 平坦区产斑点 | 背景渐变、大 ROI |
| 双阈值滞后 | 缺陷与种子连通 | 孤立小缺陷丢失 | 低对比度、弱边界 |
| 模板差 | 有对齐的模板 | 换规格要重建模板 | 一切 B 类项 |

**常见错法**：把 Otsu 阈值当「最佳阈值」写进文档，却不写它定在哪张图上——换批次、背景漂 20 DN，阈值跟着漂。第二种是在阈值前加 3×3 均值滤波「压噪」：噪声压下去了，1–2 px 的缺陷也一起糊掉。第三种是照抄 `adaptiveThreshold` 的默认 C：σ=3 的平场上 C=2 的理论假前景是 Φ(−2/3) ≈ 25%（算术），实测更高。

### 要点 2 · 形态学：开闭、顶帽/黑帽（分离细线与背景）、连通域筛选

开运算（先腐蚀后膨胀）删掉比结构元小的亮结构，闭运算删掉比结构元小的暗结构；顶帽是原图减开运算（留下小亮物），黑帽是闭运算减原图（留下小暗物）。四个操作里，轮胎图上最有用的是黑帽——帘线是暗线。

开闭的几何意义：**腐蚀 = 把亮区按 B 的形状收缩一个 B 的半径**。5×5 SE 腐蚀一次，亮区每条边向里退 2 px，比 5 px 细的东西直接消失。开运算去掉比 B 细的亮突出物，大块只磨圆角；闭运算填掉比 B 窄的暗缺口，含孔、缝与两块亮区之间的窄缝。顶帽 = 原图 − 开运算，只剩比 B 细的亮结构；黑帽留下比 B 窄的暗结构。

构造的例子（数字是假设的）：背景 100 DN，一根 3 px 宽、10 px 长的亮线，一块 5 px 宽的亮块，都是 200 DN，外加 1 px 噪点。5×5 方形 SE 开运算：方块放不进 3 px 的线，线整段消失，输出 100 DN；亮块恰好放得下（腐蚀剩 1×1，膨胀长回 5 px），仍是 200 DN；噪点也消失。顶帽：线处 200 − 100 = 100 DN，块处 200 − 200 = 0 DN（算术）。输出只剩「宽度小于 5 px 的亮结构」。

<svg viewBox="0 0 720 250" width="100%" role="img" xmlns="http://www.w3.org/2000/svg">
<text x="24" y="22" font-size="13" fill="currentColor">原图</text>
<rect x="24" y="36" width="198" height="108" fill="currentColor" fill-opacity="0.33"/>
<rect x="42" y="36" width="9" height="9" fill="currentColor" fill-opacity="0.75"/>
<rect x="60" y="45" width="27" height="9" fill="currentColor" fill-opacity="0.67"/>
<rect x="195" y="45" width="9" height="9" fill="currentColor" fill-opacity="0.78"/>
<rect x="60" y="54" width="27" height="9" fill="currentColor" fill-opacity="0.67"/>
<rect x="60" y="63" width="27" height="9" fill="currentColor" fill-opacity="0.67"/>
<rect x="141" y="63" width="45" height="9" fill="currentColor" fill-opacity="0.67"/>
<rect x="60" y="72" width="27" height="9" fill="currentColor" fill-opacity="0.67"/>
<rect x="141" y="72" width="45" height="9" fill="currentColor" fill-opacity="0.67"/>
<rect x="60" y="81" width="27" height="9" fill="currentColor" fill-opacity="0.67"/>
<rect x="141" y="81" width="45" height="9" fill="currentColor" fill-opacity="0.67"/>
<rect x="60" y="90" width="27" height="9" fill="currentColor" fill-opacity="0.67"/>
<rect x="141" y="90" width="45" height="9" fill="currentColor" fill-opacity="0.67"/>
<rect x="60" y="99" width="27" height="9" fill="currentColor" fill-opacity="0.67"/>
<rect x="141" y="99" width="45" height="9" fill="currentColor" fill-opacity="0.67"/>
<rect x="60" y="108" width="27" height="9" fill="currentColor" fill-opacity="0.67"/>
<rect x="141" y="108" width="45" height="9" fill="currentColor" fill-opacity="0.67"/>
<rect x="60" y="117" width="27" height="9" fill="currentColor" fill-opacity="0.67"/>
<rect x="141" y="117" width="45" height="9" fill="currentColor" fill-opacity="0.67"/>
<rect x="204" y="117" width="9" height="9" fill="currentColor" fill-opacity="0.7"/>
<rect x="60" y="126" width="27" height="9" fill="currentColor" fill-opacity="0.67"/>
<rect x="24" y="36" width="198" height="108" fill="none" stroke="currentColor" stroke-opacity="0.35"/>
<text x="261" y="22" font-size="13" fill="currentColor">开运算 5×5</text>
<rect x="261" y="36" width="198" height="108" fill="currentColor" fill-opacity="0.33"/>
<rect x="378" y="63" width="45" height="9" fill="currentColor" fill-opacity="0.67"/>
<rect x="378" y="72" width="45" height="9" fill="currentColor" fill-opacity="0.67"/>
<rect x="378" y="81" width="45" height="9" fill="currentColor" fill-opacity="0.67"/>
<rect x="378" y="90" width="45" height="9" fill="currentColor" fill-opacity="0.67"/>
<rect x="378" y="99" width="45" height="9" fill="currentColor" fill-opacity="0.67"/>
<rect x="378" y="108" width="45" height="9" fill="currentColor" fill-opacity="0.67"/>
<rect x="378" y="117" width="45" height="9" fill="currentColor" fill-opacity="0.67"/>
<rect x="261" y="36" width="198" height="108" fill="none" stroke="currentColor" stroke-opacity="0.35"/>
<text x="498" y="22" font-size="13" fill="currentColor">顶帽</text>
<rect x="516" y="36" width="9" height="9" fill="currentColor" fill-opacity="0.42"/>
<rect x="534" y="45" width="27" height="9" fill="currentColor" fill-opacity="0.33"/>
<rect x="669" y="45" width="9" height="9" fill="currentColor" fill-opacity="0.45"/>
<rect x="534" y="54" width="27" height="9" fill="currentColor" fill-opacity="0.33"/>
<rect x="534" y="63" width="27" height="9" fill="currentColor" fill-opacity="0.33"/>
<rect x="534" y="72" width="27" height="9" fill="currentColor" fill-opacity="0.33"/>
<rect x="534" y="81" width="27" height="9" fill="currentColor" fill-opacity="0.33"/>
<rect x="534" y="90" width="27" height="9" fill="currentColor" fill-opacity="0.33"/>
<rect x="534" y="99" width="27" height="9" fill="currentColor" fill-opacity="0.33"/>
<rect x="534" y="108" width="27" height="9" fill="currentColor" fill-opacity="0.33"/>
<rect x="534" y="117" width="27" height="9" fill="currentColor" fill-opacity="0.33"/>
<rect x="678" y="117" width="9" height="9" fill="currentColor" fill-opacity="0.37"/>
<rect x="534" y="126" width="27" height="9" fill="currentColor" fill-opacity="0.33"/>
<rect x="498" y="36" width="198" height="108" fill="none" stroke="currentColor" stroke-opacity="0.35"/>
<rect x="51" y="63" width="45" height="45" fill="none" stroke="currentColor" stroke-opacity="0.85" stroke-dasharray="3 3"/>
<line x1="60" y1="156" x2="87" y2="156" stroke="currentColor" stroke-opacity="0.8"/>
<line x1="60" y1="153" x2="60" y2="159" stroke="currentColor" stroke-opacity="0.8"/>
<line x1="87" y1="153" x2="87" y2="159" stroke="currentColor" stroke-opacity="0.8"/>
<text x="73" y="172" font-size="11" fill="currentColor" text-anchor="middle">3 px</text>
<line x1="141" y1="156" x2="186" y2="156" stroke="currentColor" stroke-opacity="0.8"/>
<line x1="141" y1="153" x2="141" y2="159" stroke="currentColor" stroke-opacity="0.8"/>
<line x1="186" y1="153" x2="186" y2="159" stroke="currentColor" stroke-opacity="0.8"/>
<text x="163" y="172" font-size="11" fill="currentColor" text-anchor="middle">5 px</text>
<text x="24" y="182" font-size="11" fill="currentColor">SE 5×5</text>
<rect x="24" y="188" width="7" height="7" fill="currentColor" fill-opacity="0.8"/>
<rect x="31" y="188" width="7" height="7" fill="currentColor" fill-opacity="0.8"/>
<rect x="38" y="188" width="7" height="7" fill="currentColor" fill-opacity="0.8"/>
<rect x="45" y="188" width="7" height="7" fill="currentColor" fill-opacity="0.8"/>
<rect x="52" y="188" width="7" height="7" fill="currentColor" fill-opacity="0.8"/>
<rect x="24" y="195" width="7" height="7" fill="currentColor" fill-opacity="0.8"/>
<rect x="31" y="195" width="7" height="7" fill="currentColor" fill-opacity="0.8"/>
<rect x="38" y="195" width="7" height="7" fill="currentColor" fill-opacity="0.8"/>
<rect x="45" y="195" width="7" height="7" fill="currentColor" fill-opacity="0.8"/>
<rect x="52" y="195" width="7" height="7" fill="currentColor" fill-opacity="0.8"/>
<rect x="24" y="202" width="7" height="7" fill="currentColor" fill-opacity="0.8"/>
<rect x="31" y="202" width="7" height="7" fill="currentColor" fill-opacity="0.8"/>
<rect x="38" y="202" width="7" height="7" fill="currentColor" fill-opacity="0.8"/>
<rect x="45" y="202" width="7" height="7" fill="currentColor" fill-opacity="0.8"/>
<rect x="52" y="202" width="7" height="7" fill="currentColor" fill-opacity="0.8"/>
<rect x="24" y="209" width="7" height="7" fill="currentColor" fill-opacity="0.8"/>
<rect x="31" y="209" width="7" height="7" fill="currentColor" fill-opacity="0.8"/>
<rect x="38" y="209" width="7" height="7" fill="currentColor" fill-opacity="0.8"/>
<rect x="45" y="209" width="7" height="7" fill="currentColor" fill-opacity="0.8"/>
<rect x="52" y="209" width="7" height="7" fill="currentColor" fill-opacity="0.8"/>
<rect x="24" y="216" width="7" height="7" fill="currentColor" fill-opacity="0.8"/>
<rect x="31" y="216" width="7" height="7" fill="currentColor" fill-opacity="0.8"/>
<rect x="38" y="216" width="7" height="7" fill="currentColor" fill-opacity="0.8"/>
<rect x="45" y="216" width="7" height="7" fill="currentColor" fill-opacity="0.8"/>
<rect x="52" y="216" width="7" height="7" fill="currentColor" fill-opacity="0.8"/>
<text x="68" y="202" font-size="12" fill="currentColor">SE 5×5 px ≈ 0.5 mm · 虚线方框是 SE 的位置</text>
<text x="68" y="220" font-size="12" fill="currentColor">亮线 3 px · 亮块 5 px · 噪点 1 px</text>
</svg>

图 12-2 · 同一段帘线上的原图、开运算、顶帽。同一灰度标尺：3 px 亮线、5 px 亮块、1 px 噪点；SE 5×5（0.1 mm/px 下 0.5 mm）放不进线、放得进块，所以开运算删线留块，顶帽再减回去。构造示意，数字与正文一致；浅色主题下为负像。

但结构元的尺寸不能拍脑袋，它由两个几何量夹住。SE 的直径必须**大于帘线宽度**（否则开闭不起作用，帘线被整体保留），又不能让闭运算吃掉帘线之间的间隙。0.1 mm/px 下，帘线直径 0.3–0.6 mm 即 3–6 px，间距 1.5 mm 即 15 px，所以 SE 直径取 8–10 px（圆盘半径 4–5）。这个区间是量出来的：同一张图（帘线对比度 61 DN），黑帽输出能提亮多少——SE 5 px 是 28 DN、9 px 是 47 DN、15 px 是 52 DN（实测）。5 px 提不干净，9 px 已经到 47 DN，再往上加几乎不涨；而 15 px 时闭运算把 11 px 的亮间隙整个填平，闭运算输出自己的对比度从 61 DN 掉到 8 DN（实测，SE 15 px）。代价不是“黑帽变成一团”（它照样是一根根线），而是黑帽此时提亮的是**所有小于 SE 的暗结构**：帘线和同尺寸的真缺陷混在同一层，按尺寸分不开。

把它写成通用规则：**大于要删掉的东西、不大于要保住的东西**。量出最细目标宽度 w、要保留的最小间隙 g、噪声斑点直径 d，取 max(w, d) 与 g 之间的一档整数，再验：SE 往上加而输出对比度不再涨的那一档就是下限。帘线的 8–10 px 就是这样定的。

连通域筛选是最后一道闸，用的量有四个：面积、外接框长宽比、填充率（面积除以框面积）、以及到 ROI 边界的距离。四条经验规则：面积小于 20 px 的一律丢（噪声与斑点）；填充率大于 0.9 的丢（那是背景分区，不是物体）；长宽比大于 20 的保留但标记为“线状”，因为帘线本身就是线状；贴到 ROI 边界的一律转人工，因为它的真实尺寸在视野外。

反例值得单独说：用 5×5 开运算“去噪”。它删的是比 SE 小的**亮**斑点，而帘线是暗的——清理对象根本不对。它真正动到的是线的边缘：实测一张 4 px 宽的帘线，5×5 开运算之后按 50% 阈值量出的线宽变成 3 px，对比度从 61 DN 掉到 52 DN（实测，椭圆与方形 SE 结果相同）。也就是说“去噪”的代价是线宽系统性变窄 25%，而图看起来只是“干净了一点”。判断方法很便宜，但要知道它的盲区：开运算前后各算一次纹理的频谱峰值（第 11 章），这个例子里峰值只掉 8.2%（实测）——频谱看不出问题，线宽已经错了 25%。几何量必须自己测，别指望频谱替你看着。

### 要点 3 · 骨架化与细化：端点、分支、断点，正好对应“断线”这类缺陷

骨架化（skeletonization，也叫细化 thinning）把一条有宽度的带压成 1 px 宽的中线，保持拓扑（连通性、孔洞数）。Zhang-Suen 是经典算法，`skimage.morphology.skeletonize` 是它的稳健实现。压成 1 px 之后，三类拓扑特征就能直接数出来：端点是只有一个邻居的像素，分支点有三个以上邻居，断点是两条骨架的端点彼此靠近。

邻居数用一次 3×3 卷积就够：`nb = filter2D(sk, ones(3,3)) - sk`，值 1 是端点，值 ≥3 是分支点。

这里有一个必须知道的系统偏差：**骨架化会让两端各向里缩约 1.5 px，合计半个线宽**。实测（6 px 宽的线段，断口 20 px 与 60 px 两种）：骨架端点距离分别是 23 px 与 63 px，都比真值大 3 px（实测）。3 px 正好是线宽的一半。0.1 mm/px 下就是 0.3 mm——如果公差是 0.3 mm，这一个偏差就吃掉了全部预算。

修法有两条，选一条并写进文档：测完之后两端各加半个线宽（用二值图的距离变换取局部最大，得到线宽）；或者不用骨架端点，改用二值掩膜的端面（对每个连通域取最靠内的边界点）。前者快，后者稳。两条都要求你先知道线宽——所以“线宽”这个量要么从规格来，要么单独测。

骨架还会被边界毛刺污染：二值化之后的锯齿会在骨架上长出 1–5 px 的短枝，每个短枝都是一个假端点。所以顺序是：先开运算（3×3，去掉 1 px 锯齿）、再骨架化、最后剪枝（删掉长度小于 5 px 且不与其他骨架相连的分支）。这三步的先后不能换：先骨架化再开运算，短枝已经把拓扑改了，剪不干净。

### 要点 4 · 亚像素：边缘模型、灰度矩、拟合；为什么 1 px 误差在 0.1 mm/px 下就是 0.1 mm

一个理想的阶跃边缘被光学系统模糊之后，剖面是 erf 形状：I(x) = A + B·Φ((x − x₀)/σ_b)。这个模型有两个可用的性质：拐点在 x₀（也就是 50% 灰度处），而且对称。于是“50% 交点 + 线性插值”就是无偏的——erf 在拐点处的二阶导数为零，线性插值的一阶误差项消失。

50% 从哪来？最浅的解释：把边缘看成两种灰度之间的线性过渡。设四列灰度 40、60、120、140（构造的），两侧平台 40 与 140，50% 即 (40 + 140)/2 = 90；90 落在 60 与 120 之间，插值 (90 − 60)/(120 − 60) = 0.5，边界落在 60 与 120 之间、距 60 半列处（算术）。线性模型下过渡带中点就是两条区域的几何分界。

但它是**约定**，不是物理定律：只有过渡关于分界对称，半高点才等于几何边界。真实边缘常不对称（运动模糊、斜视角、焦外）。用 σ 左 1.5、右 1.0 px 的不对称核卷积理想阶跃，50% 交点偏离真实边界 0.32 px，偏向糊得更狠的一侧（算术）；偏移约为 σ 差的 0.63 倍（σ 差 0.5 px 即 0.32 px）。0.1 mm/px 下是 0.032 mm，比分割偏差小，但不为零。

对比三种估计器，同一张合成图（真实宽度 8.46 mm，模糊 σ=1.5，纹理对比度 25 DN，噪声 σ=2）：

| 估计器 | 偏差（σs=2） | 10 个种子的标准差 | 参数 σs 从 1 到 4 的极差 |
|---|---|---|---|
| 整像素 argmax | −0.060 mm | 0.050 mm | 0.000 mm |
| 50% 交点 + 插值 | −0.002 mm | 0.0055 mm | 0.004 mm |
| 梯度质心（±6 px） | −0.012 mm | 0.0096 mm | 0.031 mm |

（全部为实测。）整像素的稳定性最好（极差 0），但有一个固定的 −0.6 px 系统偏差：两条边各自被吸附到采样网格上，宽度就少了 0.6 px。这个偏差对**同一位置**的边是常数，换一个亚像素位置它就换一个值，平均为 0、单张不为 0——所以它不能被“多测几次平均”消掉，只能靠亚像素方法或标定。

梯度质心对窗口和模糊尺度敏感（σs 从 1 到 4 漂了 0.031 mm），因为窗口截断会不对称地切掉峰值的一侧。50% 交点最稳，因为它只用了剖面本身的两个平台值，不依赖窗口。

0.1 mm/px 的当量下，1 px 误差就是 0.1 mm。这句话的杀伤力在于和公差比：搭接公差常见 ±0.5 mm（判断：据以往经验与行内惯例，工艺卡多在这个量级，你的值必须来自工艺卡，见要点 7），1 px 是它的 20%，而 0.1 mm 的判据线是很常见的——也就是说**一个像素的疏忽就能让判定翻转**。这也是为什么第 9 章要求像素当量必须标定，而不是从图纸上抄。

反过来说，亚像素不是免费的，噪声越大它的优势越小。实测 10 个种子的标准差：噪声 σ=2 时 50% 交点是 0.0055 mm、整像素是 0.050 mm，差 9 倍；σ=12 时变成 0.027 与 0.040，只差 1.5 倍（实测）。整像素的误差有一个上界——一条边的位置被吸附到网格上，误差在 ±0.5 px 内均匀分布，标准差 1/√12 = 0.29 px，也就是 0.029 mm；但**宽度是两条边之差**，两个量化误差独立相加，宽度的标准差上界是 √2 × 0.029 = 0.041 mm（算术），噪声再大也不会更差。实测 σ=12 时整像素是 0.0400 mm，正好压在这个界上。而亚像素估计器的方差随噪声继续恶化，两条线迟早会交叉。所以噪声大就用整像素加多次平均，噪声小就用亚像素——这是取舍，不是教条。

**常见错法**：拿固定灰度 128 当 50%。中点要按两侧平台现算：平台 60 与 150 DN 时真中点是 105，过渡带 4 px 内走完，用 128 去截偏 (128 − 105)/(150 − 60) × 4 = 1.02 px（算术），0.1 mm/px 下 0.10 mm，比拟合残差大一个数量级，却不出现在表里。第二个错法是只取一条扫描线，沿边法向投影 20–50 列、取中位数才稳。

真实图上的这条曲线长什么样：图 12-1 上图画的是取的那一行，下图是这 50 列的剖面。

![图 12-1 · 一行 50 列的灰度剖面与 50% 交点](../figures/12-subpixel-fit.png)

图 12-1 · 上：真实图上跨过标注框左边的那一行（第 358 行，第 2–51 列）；下：这 50 列的归一化灰度与 50% 交点，蓝线落在第 42.30 列。亚像素定位的对象是这条曲线，不是某一个像素点——曲线穿过 50% 的位置落在两列之间。数据：Tyre defect data set（{R1}），CC BY 4.0；原生 480×480。

### 要点 5 · 测量流水线示例：接头开口宽度 = 两端点距离，怎么排除端部毛刺

接头开口（splice opening）的测量是这条链路的典型：帘布两端之间有一道缝，缝宽超公差就是缺陷。流水线是五步：ROI、平滑（σ=2）、阈值（局部自适应；C 要按要点 1 的方法在你的图上标——σ=3 时 C=5 就产 7% 假前景，C=10 才降到 0.1%）、骨架化、配对端点求距离。

配对不是“找最近的两个端点”——一根帘线断成两段会有四个端点（每段两个）。规则要写成三条：两个端点分属不同的连通域；两点距离小于 25 px（超过就不是开口，是两根不相干的线）；两点连线与两侧骨架的走向夹角小于 30°。三条同时满足才配对，否则这一对不成立、转人工。

端部毛刺是这条链路上最大的误差源。毛刺长度通常 3–8 px，方向随机。不剪枝的后果：开口量出来的宽度包含了毛刺长度，多 5 px 就是 0.5 mm。剪枝的规则：删掉长度小于 5 px 的分支，或者要求端点在剪枝后的骨架上重新计算。剪枝之后还要加一句“毛刺长度”作为附带输出——工艺上毛刺本身也是一种缺陷，别把它扔掉。

用第 3 条那个 3 px 的骨架收缩偏差修正之后，整条链路在合成图上的偏差可以压到 ±0.05 mm 以内（判断，按本章实测的 0.3 mm 收缩量线性修正）。这个数不是实测的最终精度，因为合成图没有真实的接头形状——真实图上必须做一次人工比对，见要点 7。

### 要点 6 · 误差预算：采集模糊 + 分割偏差 + 拟合残差，写成一张表

误差预算的做法是把每个环节的不确定度写成毫米，按平方和开根号合成（假设彼此独立）。不确定度分两类：随机的（多次测量会变，靠平均能压）和系统的（不变，只能靠标定消）。**系统的那些必须单独列，因为它们不会因为多测几次而变小**。

合成只有两条公式。**随机误差按平方和开根** √(σ₁² + σ₂² + …)，它们方向互不相关，最坏情况同时发生的概率很低；**系统偏差直接相加**，它们不会互相抵消，符号未知时也按同向算（判断：报价与验收唯一站得住的算法）。三项的例子：标定 0.02、分割 0.05、拟合 0.03 mm，平方和 √(0.0004 + 0.0025 + 0.0009) = 0.062 mm，线性相加 0.10 mm，差六成。

跟公差比、做能力分析（Cg、Cgk）用方和根，前提是各项独立且以随机为主；写进合同的最坏情况用线性相加。稳妥是两个都报，写成「0.06–0.10 mm」，并点名系统项。

随机项还要拆成两个名字。**重复性**是同一台设备、同一人、同一套参数、短时间内重测同一张图的标准差，只含随机项；**再现性**是换设备、换人、换班之后的差异。再现性常为重复性的 2–3 倍（判断）：重复性 0.006 mm 的系统，换台机器常变成 0.015–0.020 mm。只报重复性会在现场被打脸：客户换个车间、换个班次复测，拿到的是再现性；重复性里也没有标定与阈值这两项系统偏差（下表合计 0.18 mm）。

| 来源 | 类型 | 量级 | 怎么得到 |
|---|---|---|---|
| 采集模糊（σ_b=1.5 px） | 随机 | 0.03 mm | 边缘位置不确定度 ≈ σ_b/SNR，SNR 取 5，1.5/5 = 0.3 px（算术） |
| 分割阈值偏差 | 系统 | 0.03 mm | 不同阈值下同一张图的宽度极差 |
| 拟合/插值残差 | 随机 | 0.01 mm | 10 个种子的标准差（本章实测 0.0055） |
| 几何标定（当量本身） | 系统 | 0.15 mm | 0.5% × 30 mm 的视场跨度（算术） |
| 骨架端点收缩 | 系统 | 0.30 mm | 半个线宽，未修正时 |

未修正时合成：√(0.03² + 0.03² + 0.01² + 0.15² + 0.30²) = 0.34 mm（算术）。修正骨架收缩之后降到 0.16 mm，其中 0.15 mm 来自标定——**预算是被最大项决定的，不是被项数决定的**。

这条预算给两个结论。第一，如果公差是 0.5 mm，未修正的 0.34 mm 已经超过“测量不确定度不超过公差三分之一”这条通用判据（判断：量具选择的常用经验，客户另有验收规范时以其为准），系统不合格；修掉骨架收缩后 0.16 mm 才勉强过线（0.5/3 = 0.167）。第二，想再提高精度，只能去动标定（0.15 mm 那一项），换更好的亚像素算法是白费力气——把 0.01 压到 0.001，总预算只从 0.155 变到 0.154。

**常见错法**：所有项一律按平方和开根，系统项被当随机项压小——0.10 mm 会被报成 0.062 mm，正好糊过 0.1 mm 那条线。第二种是把同一张图连测 30 次的标准差当「系统精度」：图不动，标定与阈值的偏差也不动，量到的只是重复性。第三种是忘掉最大项：表按量级排序，先看 0.30 mm 的骨架收缩。

**Lab 6 · 测一个搭接宽度，并给出重复性。** 它测的是搭接带**本身**的宽度（两条边界之间的距离），不是要点 5 那个开口宽度——开口要配对两段骨架、还要剪枝，搭接只要两条边。先用简单的那条把误差预算走通，再上骨架。把下面的代码存成 `lab6_splice.py`，在仓库根目录跑 `python3 lab6_splice.py --selftest`。它合成一张 8.46 mm 宽的搭接（两条 sigmoid 边界，叠加 20° 帘线纹理、1.5 px 模糊、2 DN 噪声），用三种估计器各测一遍，再扫参数、噪声和平滑尺度。

```python
"""lab6_splice.py — 测搭接宽度并给出重复性。依赖：numpy、opencv-python。"""
import sys
import numpy as np
import cv2

SCALE = 0.1   # mm/px
TRUE_MM = 8.46


def synth(width_px=84.6, x_left=110.4, contrast=18.0, tex=25.0, blur=1.5,
          noise=2.0, seed=0, h=360, w=400):
    """合成搭接：宽 width_px 的暗带（两层帘布重叠），叠一层斜帘线纹理。
    两条边界用 sigmoid 造，保证真实边界在 x_left 与 x_left+width 处精确落点。"""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    sig = lambda z: 1.0 / (1.0 + np.exp(np.clip(-z / 0.35, -60, 60)))
    band = sig(xx - x_left) - sig(xx - (x_left + width_px))
    img = 150.0 - contrast * band
    t = np.deg2rad(20)
    ph = (2 * np.pi / 15) * (-np.sin(t) * xx + np.cos(t) * yy)
    img = img - tex * (0.5 + 0.5 * np.cos(ph)) ** 4 + tex / 2
    img = cv2.GaussianBlur(img, (0, 0), blur)
    return img + rng.normal(0, noise, img.shape)


def _edge_cen(prof, lo, hi, rising, half=6):
    """梯度质心的亚像素边界位置。rising 表示灰度沿 x 递增。"""
    d = np.diff(prof[lo:hi])
    k = int(np.argmax(d)) if rising else int(np.argmin(d))
    a, b = max(k - half, 0), min(k + half + 1, len(d))
    wgt = np.abs(d[a:b])
    if wgt.sum() <= 0:
        return None
    return lo + a + (np.arange(b - a) * wgt).sum() / wgt.sum() + 0.5


def _edge_p50(prof, lo, hi, rising):
    """50% 交点 + 线性插值。"""
    seg = prof[lo:hi]
    thr = 0.5 * (np.percentile(seg, 5) + np.percentile(seg, 95))
    s = seg - thr
    for i in np.where(np.diff(np.signbit(s)))[0]:
        if rising and s[i] < 0 <= s[i + 1]:
            return lo + i + (-s[i]) / (s[i + 1] - s[i])
        if (not rising) and s[i] >= 0 > s[i + 1]:
            return lo + i + s[i] / (s[i] - s[i + 1])
    return None


def _edge_int(prof, lo, hi, rising):
    d = np.diff(prof[lo:hi])
    k = int(np.argmax(d)) if rising else int(np.argmin(d))
    return lo + k + 0.5


def width_mm(img, sigma=2.0, method="cen", project="median", margin=40):
    """沿边投影成一维剖面，测两次边界，返回宽度 mm。"""
    a = img.astype(np.float32)[margin:-margin]
    prof = np.median(a, axis=0) if project == "median" else a.mean(axis=0)
    prof = cv2.GaussianBlur(prof.reshape(1, -1), (0, 0), sigma).ravel()
    f = {"cen": _edge_cen, "p50": _edge_p50, "int": _edge_int}[method]
    left = f(prof, 60, 200, False)
    right = f(prof, 160, 340, True)
    if left is None or right is None:
        return None
    return (right - left) * SCALE


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        img = synth()
        print(f"{'方法':<8}{'σs':>5}{'宽度 mm':>10}{'偏差 mm':>10}")
        for method in ("cen", "p50", "int"):
            for sigma in (1.0, 2.0, 4.0):
                v = width_mm(img, sigma, method)
                print(f"{method:<8}{sigma:5.1f}{v:10.3f}{v-TRUE_MM:+10.3f}")

        print("\n参数扰动下的重复性（同一张图，σs 1/2/4）：")
        for method in ("cen", "p50", "int"):
            vals = np.array([width_mm(img, s, method) for s in (1.0, 2.0, 4.0)])
            print(f"  {method:<4} 均值 {vals.mean():.3f}，极差 {vals.max()-vals.min():.3f} mm")

        print("\n噪声重复性（10 个种子，σs=2）：")
        for method in ("cen", "p50", "int"):
            vals = np.array([width_mm(synth(seed=s), 2.0, method) for s in range(10)])
            print(f"  {method:<4} {vals.mean():.3f} ± {vals.std():.4f} mm，"
                  f"最大偏差 {np.abs(vals - TRUE_MM).max():.3f}")

        print("\n高噪声（σn=12，10 个种子）：")
        for method in ("cen", "p50", "int"):
            vals = np.array([width_mm(synth(noise=12.0, seed=s), 2.0, method) for s in range(10)])
            print(f"  {method:<4} {vals.mean():.3f} ± {vals.std():.4f} mm")

        v = width_mm(img, 2.0, "cen")
        ok = abs(v - TRUE_MM) <= 0.03
        print("\nPASS" if ok else "\nFAIL")
        sys.exit(0 if ok else 1)

    path = next((s for s in sys.argv[1:] if not s.startswith("-")), None)
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE).astype(np.float32) if path else synth()
    print(f"搭接宽度 {width_mm(img):.3f} mm")
```

**期望输出**（约 1 秒；仓库里也有一份：`labs/06-measurement-repeatability/lab6_splice.py`）：九行精度表。`cen` 在 σs=1/2/4 下是 8.461 / 8.448 / 8.429，`p50` 是 8.455 / 8.458 / 8.459，`int` 三行全是 8.400（实测）。重复性一节：`cen` 均值 8.446、极差 0.031 mm；`p50` 均值 8.457、极差 0.004 mm；`int` 极差 0.000 mm。噪声一节：`cen` 8.459 ± 0.0096，`p50` 8.461 ± 0.0055，`int` 8.450 ± 0.0500（实测，mm）。高噪声一节（σn=12，10 个种子）：`cen` 8.450 ± 0.0361、`p50` 8.455 ± 0.0267、`int` 8.420 ± 0.0400 mm——亚像素与整像素的差距从 9 倍缩到 1.5 倍，正是要点 4 说的交叉。最后一行 `PASS`。

**通过标准**：`p50` 或 `cen` 的偏差 ≤ 0.03 mm（实测 0.002 与 0.012）；参数扰动极差 ≤ 0.05 mm（实测 0.004 与 0.031）；10 个种子的标准差 ≤ 0.02 mm（实测 0.0055 与 0.0096）。看到 `int` 那一列的 −0.060 mm 才是这一节的重点——它是系统的，不是随机的。

**没有真实图怎么办**：`synth()` 就是数据源，`TRUE_MM` 是它的真值。有真实图时 `python3 lab6_splice.py 图.png` 会走同一条链路，但 ROI 的 x 范围要按你的图改（代码里写死在 60–200 与 160–340），而且没有真值可比，只能看重复性——这时重复性就是全部的验收依据。

### 要点 7 · 公差的来源：工艺公差不是算法定的，要向客户要

公差来自设计：搭接量的设计值写在工艺文件里，不是算法工程师能推出来的（举例：一条乘用胎线的工艺卡写 8 mm ± 0.5 mm，这是示例值，不是行业标准）。这一条听起来像废话，但它是项目里最常见的返工点：算法做完了，客户说“其实我们判 7.5 到 9”，或者两个车间的公差不一样，或者同一个规格不同批次的口径也在变。

正确做法是**在写第一行代码之前要到三样东西**：公差值、公差的来源文件（工艺卡、控制计划、检验规范都行，要有文号）、以及“超公差之后会发生什么”（返修、降级、报废）。第三样决定了阈值该留多少余量——返修的成本低，阈值可以贴边；报废的成本高，阈值要往里收。

客户给不出公差时，退而求其次的做法是用历史数据的分布反推：取合格品这个量的 P0.5 与 P99.5 分位点作为“实际控制限”，并明确标注这是**数据推断，不是设计公差**。这两者的法律含义完全不同，写进报告时要分开写。

最后是验收指标。B 类（测量型）检查项的验收不是 mAP、不是召回率，是两个数：**重复性**（同一张图、参数扰动下的标准差，本章 Lab 6 测的就是它）和**偏差**（与人工测量的一致性，用 20–30 个样本做 Bland-Altman 或者简单的均值差）。检测型的指标在第 24 章，两者不要混用——一个能测准 8 mm 的系统，召回率可能是 0，因为它根本没在找“异常”，它在算数。

### 要点 8 · 测量精度先被标定卡住：误差预算的第一项是标尺，不是算法

这一章的量最终都乘一个像素当量换成毫米。要点 6 的预算表里，标定那一行是 0.15 mm，比采集、阈值、拟合三项加起来还大；换成锂电芯的展开切片，同一件事摊得更干净。

第 11 章那个绕组工件是现成的例子：切片 1024×1024，列即半径，标称 8.89 µm 每列，而数据集 README 自己写明按切片是 8.83 到 8.98 µm——标度本身就有约 1% 的不确定度{R15}。本书在这份数据上量绕组间距，160 张 test 切片的相对误差是 0.74%（实测，见附录 I），已经小于那 1%。两个数同量级不是巧合：算法这一侧的误差已经被压到标定之下，再往下压，尺子上也看不见。

换成同一把尺子更清楚。间距 31–39 px 时，1% 的标度不确定度就是 0.3 到 0.4 px；而要点 4 里 50% 交点加插值的重复性是 0.0055 mm，也就是 0.055 px（实测）——算法那一项比标定小了一个量级。两者按平方和合成，1% 与 0.1% 得到 1.005%，就算把 0.1% 压到 0.01%，结果还是 1.0005%（算术）。

所以误差预算的第一项是标定，不是算法。想让测量更准，先改标定与像素当量：换更高分辨率的扫描、在已知尺寸的标样上重标、把每列的 µm 数按切片逐个核。改算法只能把误差从标定线上方挪到下方一点，压不动标定本身（判断）——本章前面那些亚像素技巧，全都发生在一条已经画好的尺子上。

## 读完后你应该能回答

1. 为什么亚像素在高噪声图上可能比整像素更差？
2. 测量型检查项的验收指标和检测型有什么不同？
3. 你的误差预算里最大的一项是哪一个？它能不能靠改算法变小？

## 与前后章的关系

到这里你已经能测出一个数并说清它的误差。但这个数默认“两张图是同一个坐标系”——事实上不是。第 13 章处理所有测量与检测的共同前提：配准。没有它，上面每一个偏差都只是“在错误的坐标系里算得很准”，而错位本身可能是几十个像素。
