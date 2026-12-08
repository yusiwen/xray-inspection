# 第 16 章 · 切片、回映射与样本配比

> - **状态**: 已复核 — 冷读挑过 15 处，其中 15 处改动正文；补写 2026-12-08（增加第二、第三工件对照）
> - **读者起点**: 直接把整张图 resize 到 640×640
> - **读完能做什么**: 能写一个切片器，把 1800×11400 的图切成可训练的块，并保证标注坐标零误差回映射
> - **计划篇幅**: 约 3600 字（计划值，非实测）
> - **本章 Lab**: Lab 9：实现 tiler，输入原图 + 标注，输出 tile 数据集 + 索引；用断言验证回映射误差为 0

## 这一章讲什么

一张产线原图是 1819×11400（引用，{R11}），缺陷框的中位尺寸是 48×39 px（引用，{R2}）。这两个数放在一起，决定了这一章的全部内容：按论文报告的整幅扫描中位尺寸 2469×7777（引用，{R2}）算，一个中位缺陷只占宽度的 1.9%、高度的 0.5%，面积约万分之一（算术）。整图缩放会把缺陷缩没，整图进网络会把显存吃光，所以你只能切片。

切片本身是十行代码。难的是切片之后，坐标还在不在。一条缺陷被切成两块、两块各出一个框、两个框回投到原图变成两条记录——这中间任何一步差一个像素，B 类几何度量就少了 20% 的公差余量（算术：按 0.1 mm/px 的当量，1 px 折 0.1 mm，而搭接公差是 0.5 mm），而所有指标看起来都正常。

先立三个直觉，后面的细节都挂在这三根钉子上。

第一，切片不是为了省显存。省显存只是顺带的好处；真正的理由是让缺陷在模型眼里有上下文。一张 11400 px 长的图缩进 640 的网络，中位缺陷只剩两个多像素，网络看到的是一个点，不是一条裂纹；512 的块里，缺陷周围还留着几百像素的正常帘线，模型才有得比较——「这里和旁边不一样」比「这里有个点」好学得多。

第二，每一次坐标变换都是一次除法加一次取整。原图到展开图是裁剪加缩放，展开图到 tile 是一次减法，tile 到模型输入是乘以 1.25。三次里只要有一步先取整，小数就被丢掉；丢掉的不是那半个像素，而是误差的记账方式，后面的断言再也补不回来。

第三，重叠保证每条缺陷至少整条落进一块，代价是同一个缺陷被看很多次。重叠 128、缺陷长 48 时，一条缺陷平均落在两块里；重叠加到 256，就落在三块甚至四块里。你买到的是一致性，付出的是算力，这笔账要按块数算，不能凭感觉。

这一章给出四个矩阵，把原图、展开图、tile、模型输入四个坐标系钉死；给出 IoA/IoR 的用途分工；最后给一个带七条断言的切片器。断言不是装饰：我在写这一章时把 180° 旋转矩阵里的 `w-1` 写成 `w`，回映射断言仍然报 0.0 误差，只有像素内容断言抓住了它，而且只在 flip=True 那一支暴露（实测，代码见 Lab 9）。

## 要点

- [ ] 为什么必须切片：显存、感受野、缺陷只占 1.9%×0.5% 的面积
- [ ] 滑窗参数：tile 尺寸、stride、重叠率，以及缺陷尺寸分布如何决定它们
- [ ] 跨切片缺陷：裁边规则、标签推导（IoA 收标签、IoF 排难例）、同一缺陷被切成两块的合并
- [ ] 坐标变换的四个矩阵：原图 ↔ 展开图 ↔ tile ↔ 模型输入，谁负责哪个
- [ ] 负样本配比与难例挖掘：全图 99% 是背景，怎么采样才不偏
- [ ] 数据增强的物理一致性：翻转会破坏帘线方向，旋转会破坏周向周期，只有少数增强合法
- [ ] 切片器的单元测试：人造缺陷坐标已知，回映射误差必须为 0
- [ ] 切片在极坐标上不成立：行是角度、列是半径，切块切出的是一段角度

### 要点 1 · 为什么必须切片：显存、感受野、缺陷只占 1.9%×0.5% 的面积

先把「直接 resize」这条路算死。把 11400 的长边缩到 640，缩放系数 0.056，一个 48×39 的缺陷变成 2.7×2.2 像素（算术）。现代检测器的最细特征图步长普遍是 8 到 16，一个 2.7 像素宽的目标连一个格子都填不满，回归分支连它是圆是方都分不出来。更糟的是，它在缩图后与旁边正常纹理的差值也被平均掉了——缺陷不是变小，是消失了。

再看「整图进网络」。1819×11400 的单通道 float32 输入是 83 MB，三通道 249 MB；第一层 stride 2 的 32 通道特征图就要 0.66 GB（算术，910×5700×32×4 字节）。这还只是一条样本、一层。批大小 8 的话光输入就是 2 GB，加上梯度和优化器状态，24 GB 的卡连第一个 epoch 都跑不到。

第三个数最容易被忽略：面积占比。整幅图 2469×7777（中位尺寸，引用，{R2}）里，一个中位缺陷占 0.0097%，约万分之一。如果把它当检测任务直接训，损失函数里 99.99% 的项来自背景，模型最快的收敛路径是「全部判背景」，然后你的 mAP 是 0，而训练曲线看起来很平滑。

这三条合起来只有一个结论：把图切成缺陷相对于块足够大的小块，让每个块里缺陷占比接近真实任务里「局部看起来像不像缺陷」这个尺度。512×512 的块里，一个中位缺陷占 0.71% 的面积（算术，48×39 ÷ 512²），这是整图占比的 73 倍（算术，0.71% ÷ 0.0097%）——差别不在信息量，在信噪比。

### 要点 2 · 滑窗参数：tile 尺寸、stride、重叠率，以及缺陷尺寸分布如何决定它们

三个参数，按这个顺序定，不要反过来。

**先定 tile 尺寸。** 它由缺陷尺寸分布的上限决定，不由显存决定：tile 边长不小于缺陷 P99 边长的 4 倍，缺陷在块里才有上下文（判断：4 倍是我在几个项目里用的经验值，太少模型分不清缺陷与正常纹理，太多则缺陷占比又被稀释）。另一个硬约束是 tile 边长必须是网络总步长的整数倍，否则最后一层特征图会丢边。

**再定重叠。** 重叠不小于最大缺陷边长，是「每条缺陷至少完整落进一块」的充分条件：一条长 L 的缺陷，只要 L 不超过重叠，无论落点在哪都至少整条落在某一块里。按 B 类几何量测的要求，就该按这个口径取。重叠小于 L 时未必丢标签——要点 3 的 IoA 0.3 门槛会救回「某块看到三成以上」的那部分——但救不回长条：一块最多看到 tile 边长，长度超过 tile ÷ 0.3 的缺陷在任何块里都过不了 0.3（512 的块是 1707 px）。先量一遍缺陷长度分布的 P100，超过这个数的要么加大 tile，要么单独走整幅推理。

**最后定 stride。** stride 等于 tile 减去重叠，块数随之确定。下表是按展开图 1419×11200 算的（算术，块数由 Lab 9 的 `starts()` 逐轴算出）：

| tile | stride | 重叠 | 每图块数 | 中位缺陷落入 | 正样本占比 | 每图前向 |
|---|---|---|---|---|---|---|
| 512 | 512 | 0 | 66 | 1 到 2 块 | 3.0% | 66 |
| 512 | 384 | 128（25%） | 116 | 2 块 | 1.7% | 116 |
| 512 | 256 | 256（50%） | 215 | 2 块 | 0.9% | 215 |
| 512 | 128 | 384（75%） | 765 | 2 块 | 0.3% | 765 |
| 768 | 576 | 192（25%） | 60 | 1 到 2 块 | 3.3% | 60 |
| 1024 | 768 | 256（25%） | 30 | 1 到 2 块 | 6.7% | 30 |

读这张表只需看两列的关系：重叠翻倍，块数接近翻倍，推理时间跟着翻倍；而 tile 变大，块数下降、缺陷占比上升，代价是小缺陷在下采样后更小。512/128 是 75% 重叠的极端：765 块，是 512/384 的 6.6 倍（算术，765 ÷ 116），而中位缺陷照样只落在 2 块里，正样本占比因此掉到 0.3%——多出来的算力全花在重复看同一段上。512/384 这一行是我最常用的起点（判断）：重叠 128 大于中位缺陷 48，中位缺陷无论落在哪儿都整条在某一块里；块数 116 在单卡上跑得动。

块数不是估的，是算的。一维起点数由边长、tile 与 stride 决定：

n = ⌈(L − tile) ÷ stride⌉ + 1

展开图高 11200、tile 512、stride 384：⌈(11200 − 512) ÷ 384⌉ + 1 = ⌈10688 ÷ 384⌉ + 1 = 28 + 1 = 29。宽 1419 同式：⌈(1419 − 512) ÷ 384⌉ + 1 = ⌈907 ÷ 384⌉ + 1 = 3 + 1 = 4。29 × 4 = 116 块，与上表 512/384 一行对得上。

重叠从 128 提到 256，stride 降到 256：⌈10688 ÷ 256⌉ + 1 = 42 + 1 = 43 个纵向起点；列向 ⌈907 ÷ 256⌉ + 1 = 4 + 1 = 5，43 × 5 = 215 块。只按纵向乘原来的 4 列会得到 172 块，这是最容易犯的估算错误——列向同时多了一个起点。215 ÷ 116 = 1.85，重叠翻倍，块数也接近翻倍，推理时间跟着涨。这就是「多出来的算力花在重复看同一段」的定量版本。

参数一旦定了就写进配置并冻结。训练用 512/384、推理用 512/512 是最常见的低级事故：模型在推理时看到的上下文与训练时不一样，边界处的框会系统性偏移，而你会在误报率上看到它，却找不到原因。

### 要点 3 · 跨切片缺陷：裁边规则、标签推导（IoA 收标签、IoR 排难例）、同一缺陷被切成两块的合并

一条缺陷落在两块里，两块都要有它的标签，否则模型会把可见的那半条学成背景。判定「这块要不要这条标签」用 IoA，不用 IoU，理由是算术：

```text
IoA = 交面积 / 标注面积     这条缺陷有几成在这块里
IoF = 交面积 / 块面积       这块里有几成是缺陷（fill，填充率）
IoU = 交面积 / 并面积       框与框吻合到什么程度（留给评估用）
```

设一条 1024 px 长、10 px 宽的缺陷横跨 512 的块。最好的一块里它可见 512 px，IoA = 5120 ÷ 10240 = 0.5；同一块里 IoU = 5120 ÷（10240 + 512² − 5120）= 0.019（算术）。两个数差 26 倍，原因是分母：IoA 只除标注面积，缺陷看得见一半就是 0.5，过任何 0.3 的门槛；IoU 的分母里塞进了整块背景，缺陷越细越长掉得越狠，常用阈值一个都过不去。用 IoU 决定收不收标签，长缺陷在任何块里都不算正样本。它从此系统性漏检，而你的评估集里它们还在，所以指标会告诉你「漏检集中在长缺陷」，却不会告诉你原因在标签推导。

![图 16-1 · 一个缺陷落在两块里](../figures/16-tile-crossing.png)

图 16-1 · 一个缺陷落在两块里：左格是 480×480 的原图与 tile 网格，两块橙色是相邻切片；右格把这两块单独取出，同一个缺陷在两块里分别可见 80% 与 76%。数据：Tyre defect data set（{R1}，上海大学，Zenodo 11375446），CC BY 4.0；原生 480×480。图中 224/168 是公开小图上的缩尺示例，书上配置是 512/384，两者比例同为 25% 重叠。同一个缺陷在两块里各出现一次，所以必须跨块合并。

换成更接近现场的尺寸。一条 300×40 的缺陷横跨两块：左块看到 180×40，右块看到 120×40。标注面积 300 × 40 = 12000，左块交面积 180 × 40 = 7200，IoA = 7200 ÷ 12000 = 0.6；右块交面积 120 × 40 = 4800，IoA = 4800 ÷ 12000 = 0.4。两块都过 0.3，所以两块都收标签，模型在两边都能看到正样本；去重成一条缺陷记录时保留 IoA 最大的左块，右块只作为旁证。两块 IoA 之和 0.6 + 0.4 = 1.0，正好等于 1，说明这条缺陷被完整看到了一次，没有像素漏在任何块外。

反例更能说明门槛画在哪。一条 200×40 的缺陷（面积 200 × 40 = 8000），某块只看到 40×40 = 1600，IoA = 1600 ÷ 8000 = 0.2，不到 0.3，不进正样本标签。但它不该被扔掉：这一块里缺陷占了 1600 ÷ 512² = 0.61% 的面积，比随机负块高得多，应该进难例池。这就是 IoF（有的文献写 IoR）的用处——它回答「这块有多像缺陷」，不回答「这条缺陷收不收」。两个问题混用，要么漏标，要么把半条缺陷教成背景。

规则定三条：IoA 不低于 0.3 的块收下这条标签，框裁到块边界；IoA 在 0 到 0.3 之间的块不标正样本，但把重叠区标成忽略区（ignore），不参与损失；IoA 为 0 的块当负样本，正常参与。

IoF 没有阈值，这一点常被误抄成「IoA 与 IoF 都过 0.3 才收」。IoF 是给采样用的排序信号（要点 5），拿它判定收不收标签，密集小缺陷那一块会被整块判负——一块里缺陷只占 0.5%，IoR 只有 0.005，但那块确实该出三个框。

忽略区在数据格式上就是一列 mask 或一个 ignore 标志位，别试图用「把框裁小」来近似。裁小的框会让模型学到「缺陷的边界就在这」，而真实边界在块外；等同一缺陷在另一块里完整出现时，模型给出的框会莫名其妙地缩水，你在评估里看到的是定位精度掉，却找不到原因。

| 指标 | 分母 | 回答的问题 | 用在哪 |
|---|---|---|---|
| IoA | 标注面积 | 这条缺陷有几成看得见 | 决定这块收不收标签 |
| IoF | 块面积 | 这块里有多少是缺陷 | 采样权重、难例排序 |
| IoU | 并集面积 | 检出框与标注框多吻合 | 评估与后处理合并 |

合并发生在推理侧：同一 `ann_id` 在多块里各出一个框，回映射到原图后按 IoU 合并、取最高分。所以 tile 索引里必须带全局 `ann_id`，不能只带块内序号。反例很具体：用块内序号时，同一个缺陷在复核界面上出现两次，缺陷计数翻倍，而客户的质量报表立刻对不上。

还有一种更隐蔽的错法——按「框中心落在哪块」归属。一个 300 px 的横条中心落在 B 块，A 块里看得见它的前 200 px，但那 200 px 没有标签，于是被当作负样本。模型学到的是「半边缺陷不算缺陷」，上线后所有跨块缺陷的检出都被推迟到整条进入视野的那一块，表现为边界处漏检。

### 要点 4 · 坐标变换的四个矩阵：原图 ↔ 展开图 ↔ tile ↔ 模型输入，谁负责哪个

四个坐标系，每个都有明确的所有者，谁也不许兼职：

| 坐标系 | 是什么 | 尺寸例 | 谁产生 |
|---|---|---|---|
| F0 原图 | 探测器给的那张长条，行是周向 | 1819×11400 | 采集端（第 14 章） |
| F1 展开图 | 裁掉边缘无效区、按胎侧方向统一转 180°、可选重采样 | 1419×11200 | 规格配置 + 标定表 |
| F2 tile | 展开图上的一个正方形块，块内坐标从 0 开始 | 512×512 | 切片器 |
| F3 模型输入 | 训练/推理真正吃进去的张量，等比缩放加居中填充 | 640×640 | 训练配置 |

把四个坐标系串成一条链，每一层标出自己的维度和进入它的那次变换：

<figure>
<svg viewBox="0 0 900 230" width="100%" role="img" aria-label=" 四个坐标系一条链，每一步都要能逆 ">
<defs>
<marker id="a162" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
<path d="M0,0 L10,5 L0,10 Z" fill="currentColor"/>
</marker>
</defs>
<text x="450" y="24" font-size="13" fill="currentColor" text-anchor="middle">每一步都要能逆，整条链回投误差应在 0.5 px 内</text>
<rect x="20" y="48" width="170" height="104" fill="currentColor" fill-opacity="0.08" stroke="currentColor" stroke-width="1.6"/>
<rect x="250" y="48" width="170" height="104" fill="currentColor" fill-opacity="0.08" stroke="currentColor" stroke-width="1.6"/>
<rect x="480" y="48" width="170" height="104" fill="currentColor" fill-opacity="0.08" stroke="currentColor" stroke-width="1.6"/>
<rect x="710" y="48" width="170" height="104" fill="currentColor" fill-opacity="0.08" stroke="currentColor" stroke-width="1.6"/>
<line x1="190" y1="100" x2="246" y2="100" stroke="currentColor" stroke-width="1.4" marker-end="url(#a162)"/>
<line x1="420" y1="100" x2="476" y2="100" stroke="currentColor" stroke-width="1.4" marker-end="url(#a162)"/>
<line x1="650" y1="100" x2="706" y2="100" stroke="currentColor" stroke-width="1.4" marker-end="url(#a162)"/>
<text x="105" y="76" font-size="13" fill="currentColor" text-anchor="middle">F0 原图</text>
<text x="105" y="104" font-size="14" fill="currentColor" text-anchor="middle">11400×1819</text>
<text x="105" y="132" font-size="12" fill="currentColor" text-anchor="middle" opacity="0.8">采集端输出</text>
<text x="335" y="76" font-size="13" fill="currentColor" text-anchor="middle">F1 展开图</text>
<text x="335" y="104" font-size="14" fill="currentColor" text-anchor="middle">1419×11200</text>
<text x="335" y="132" font-size="12" fill="currentColor" text-anchor="middle" opacity="0.8">M1 重映射与缩放</text>
<text x="565" y="76" font-size="13" fill="currentColor" text-anchor="middle">F2 tile</text>
<text x="565" y="104" font-size="14" fill="currentColor" text-anchor="middle">512×512</text>
<text x="565" y="132" font-size="12" fill="currentColor" text-anchor="middle" opacity="0.8">M2 取块</text>
<text x="795" y="76" font-size="13" fill="currentColor" text-anchor="middle">F3 模型输入</text>
<text x="795" y="104" font-size="14" fill="currentColor" text-anchor="middle">640×640</text>
<text x="795" y="132" font-size="12" fill="currentColor" text-anchor="middle" opacity="0.8">M3 缩放 + 填充</text>
<text x="450" y="184" font-size="12" fill="currentColor" text-anchor="middle">回投 = 逆(M3·M2·M1)：四个矩阵只能由分量相乘得到，不许手写</text>
<text x="450" y="210" font-size="12" fill="currentColor" text-anchor="middle" opacity="0.8">上限按整条链算：三层各差 1 px，回投后可以到 2 到 3 px</text>
</svg>
</figure>

图 16-2 · 四个坐标系：原图 → 展开图 → tile → 模型输入。四个方框各标自己的维度和进入它的那一次变换：M1 重映射与缩放、M2 取块、M3 缩放加填充。每一步都要能逆，误差应在 0.5 px 内——这个上限说的是整条链回投之后，不是每一层各自的上限。

<figure>
<svg viewBox="0 0 900 430" width="100%" role="img" aria-label=" 四个坐标系与四个变换矩阵 M1 到 M4 ">
<defs>
<marker id="a161" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
<path d="M0,0 L10,5 L0,10 Z" fill="currentColor"/>
</marker>
</defs>
<text x="357" y="30" font-size="12" fill="currentColor" text-anchor="middle">M4 = M3 · M2 · M1（F0 → F3，端到端回投用它）</text>
<path d="M 87 66 L 87 40 L 626 40 L 626 132" fill="none" stroke="currentColor" stroke-width="1.2" stroke-dasharray="5 4" marker-end="url(#a161)"/>
<rect x="60" y="66" width="54" height="174" fill="currentColor" fill-opacity="0.10" stroke="currentColor" stroke-width="1.6"/>
<rect x="228" y="80" width="54" height="150" fill="currentColor" fill-opacity="0.10" stroke="currentColor" stroke-width="1.6"/>
<rect x="396" y="136" width="78" height="78" fill="currentColor" fill-opacity="0.10" stroke="currentColor" stroke-width="1.6"/>
<rect x="576" y="136" width="100" height="100" fill="currentColor" fill-opacity="0.10" stroke="currentColor" stroke-width="1.6"/>
<line x1="116" y1="150" x2="224" y2="150" stroke="currentColor" stroke-width="1.4" marker-end="url(#a161)"/>
<text x="170" y="140" font-size="13" fill="currentColor" text-anchor="middle">M1 展开</text>
<line x1="284" y1="155" x2="392" y2="168" stroke="currentColor" stroke-width="1.4" marker-end="url(#a161)"/>
<text x="338" y="143" font-size="13" fill="currentColor" text-anchor="middle">M2 切片</text>
<line x1="476" y1="175" x2="572" y2="182" stroke="currentColor" stroke-width="1.4" marker-end="url(#a161)"/>
<text x="524" y="163" font-size="13" fill="currentColor" text-anchor="middle">M3 归一</text>
<text x="87" y="260" font-size="12" fill="currentColor" text-anchor="middle">F0 原图</text>
<text x="87" y="276" font-size="12" fill="currentColor" text-anchor="middle" opacity="0.85">1819×11400</text>
<text x="87" y="292" font-size="12" fill="currentColor" text-anchor="middle" opacity="0.7">采集端</text>
<text x="255" y="260" font-size="12" fill="currentColor" text-anchor="middle">F1 展开图</text>
<text x="255" y="276" font-size="12" fill="currentColor" text-anchor="middle" opacity="0.85">1419×11200</text>
<text x="255" y="292" font-size="12" fill="currentColor" text-anchor="middle" opacity="0.7">规格配置 + 标定表</text>
<text x="435" y="260" font-size="12" fill="currentColor" text-anchor="middle">F2 tile</text>
<text x="435" y="276" font-size="12" fill="currentColor" text-anchor="middle" opacity="0.85">512×512</text>
<text x="435" y="292" font-size="12" fill="currentColor" text-anchor="middle" opacity="0.7">切片器</text>
<text x="626" y="260" font-size="12" fill="currentColor" text-anchor="middle">F3 模型输入</text>
<text x="626" y="276" font-size="12" fill="currentColor" text-anchor="middle" opacity="0.85">640×640</text>
<text x="626" y="292" font-size="12" fill="currentColor" text-anchor="middle" opacity="0.7">训练配置</text>
<text x="60" y="324" font-size="12" fill="currentColor">M1：裁剪 + 可选 180°（平移项 w−1）+ 可选重采样，s1 为 1 时不缩放</text>
<text x="60" y="348" font-size="12" fill="currentColor">M2：纯整数平移 shift(−tx, −ty)，不缩放，所以回映射误差应当是位零 0.0</text>
<text x="60" y="372" font-size="12" fill="currentColor">M3：scale(1.25) + 居中填充（正方形输入时填充项为 0），平移项 0.5·s − 0.5</text>
<text x="60" y="396" font-size="12" fill="currentColor">逆矩阵不是第五个矩阵：回映射 = 逆(M4)，断言 1 钉 0.0，断言 7 钉复合链小于 1e-9</text>
</svg>
</figure>

图 16-3 · 看一张标注从 F0 走到 F3 要过哪三道手：M1 改内容（裁剪、可能 180°、可能重采样），M2 只做整数平移，M3 只缩放加填充。M4 是这三者的乘积，所以它只能被算出来，不能被手写——手写的那份迟早和分量对不上。


四个矩阵分别是：**M1 展开**（F0→F1，裁剪、可选 180°、可选重采样）、**M2 切片**（F1→F2，纯整数平移）、**M3 归一**（F2→F3，等比缩放加填充）、**M4 总矩阵**（F0→F3，等于 M3·M2·M1）。M4 不是新变换，它是前三者的乘积；写它的唯一理由是端到端回投和校验，凡是手写一遍 M4 的代码，最后多半和三个分量对不上（判断）。图 16-3 把它画成一条链：三个分量矩阵各自只做一件事。

本节的 tile 与模型输入都是正方形，所以 M3 里的填充项恒为 0（640 = 512 × 1.25）；公式里留着它，是为了你换成 640×384 这类非正方形输入时不用改代码。

两条约定必须写进代码注释，否则一定会错。第一，非整数坐标指的是像素中心，所以缩放的平移项是 `0.5*s - 0.5`，不是 0；漏掉它，s=1.25 时全图偏移 0.125 px。第二，180° 旋转的平移项是 `w-1`，不是 `w`；写成 `w` 整体差一个像素。

把这条链手算一遍，比看图可靠。设展开图上一点 (u, v) = (7000, 300)，它落在起点为 (6912, 0) 的那一块里，tile 512、stride 384、模型输入 640。

块内坐标是一次减法：x = 7000 − 6912 = 88，y = 300 − 0 = 300。

模型输入是一次乘法：640 ÷ 512 = 1.25，x' = 88 × 1.25 = 110.0，y' = 300 × 1.25 = 375.0。这一点在模型输入里是 (110.0, 375.0)。

逆回去：110.0 ÷ 1.25 = 88，6912 + 88 = 7000；375.0 ÷ 1.25 = 300，0 + 300 = 300。回到 (7000, 300)，误差 0.0。

严格按半像素约定，M3 的平移项是 0.5 × 1.25 − 0.5 = 0.125，正向得到 (110.125, 375.125)；逆向先减 0.125 再除以 1.25，仍然回到 (7000, 300)。这 0.125 px 不影响结论，但它必须一正一反成对出现，否则整幅图会稳定偏八分之一个像素。

那为什么不能先把浮点坐标取整再变换？假设每一层取整最多丢 1 px：第一层丢 1 px，第二层在已经偏了 1 px 的坐标上再取整，最坏偏到 2 px，第三层最坏 3 px。三层下来 2 到 3 px 是常态，而 B 类公差只有 0.5 mm，按 0.1 mm/px 算就是 5 px——误差已经吃掉一半预算。正确做法是整条链都保留浮点，只在最后写标签时取整一次。

一个像素值多少钱：像素当量 0.1 mm/px 时，1 px 等于 0.1 mm，而接头开口的公差是 0.5 mm（第 29 章），一个符号错就吃掉 20% 的公差。这类错误不会让训练报错，也不会让 mAP 明显下降——它只会让测量值稳定地偏一点，而偏的那一点刚好在公差附近。

工程上把这四个矩阵放在两处：索引文件里每块存一行 M4，判定记录里存配置版本与 M4 的哈希。存 M4 而不是每次重算，是因为重算要原始配置、标定表、代码版本三样同时在手，而现场排障时你手上往往只有索引文件。一行矩阵加一行版本号，才让三年后的某一次判定可以被复算出来（判断，与第 17 章的数据版本是同一套逻辑）。

### 要点 5 · 负样本配比与难例挖掘：全图 99% 是背景，怎么采样才不偏

切完片，每图 116 块，正样本 2 块（上表 512/384 那一行）。98% 是负样本，直接全量训练，模型会先学会「这些都是背景」，前几个 epoch 的损失下降全部来自负样本，正样本梯度被淹没。可行的配比是每块正样本配 1 到 3 块负样本（判断），一个 epoch 每图取 4 到 8 块。

把两个比例放在一起看。全图正样本像素占 1.9% × 0.5% = 0.0095%，约万分之一；按块看，512/384 下一个正块占 1.7%（上表），也就是 116 块里约 2 块有缺陷。若每个正块配 3 个负块，训练集的正负比就是 1 比 3，每图取 8 块；不配比直接全量，比例是 2 比 114，约 1 比 57。这就是为什么「损失曲线很平滑」常常是坏消息：平滑说明梯度被多数类接管了。

配比只能在训练侧做，评估侧必须用真实分布。训练时 1 比 3 改变的是梯度权重，不是数据分布；评估时仍要把每图 116 块全测，正负比 2 比 114，否则 mAP 会被采样后的 1 比 3 抬高，而线上你面对的是 1 比 57。报告里这两件事必须分开写，混在一起，读者会以为模型在真实分布上也有同样的精度。

负样本怎么选，决定误报长什么样。三种混着用：**随机负**（覆盖各种正常纹理，防止模型对没见过的纹理过敏）、**难负**（上一轮模型打分最高的负块，通常是帘布边缘、搭接台阶、异物状的气泡阴影）、**边界负**（裁到块边上的半个缺陷，专门教模型「不完整的不算」）。三者比例可以按 1 比 2 比 1 起步（判断），难负占比过高会让模型对正常变异也报警。

难例挖掘要按轮次做，并且只用训练集挖。用验证集挖难负，等于把验证集的信息漏进训练，指标会好看而线上不会。做法很朴素：每轮训练后在训练集上跑一遍，取每图打分最高的 3 个负块进下一轮采样池，池子容量按图数乘 3 估。

最后一条纪律：采样比例固定写进配置，不要在训练中途凭感觉调。配比一改，同一份权重的含义就变了，你后面所有对比实验都失去可比性。

### 要点 6 · 数据增强的物理一致性：翻转会破坏帘线方向，旋转会破坏周向周期，只有少数增强合法

图像增强的默认做法是从自然图像借来的，而自然图像没有物理。轮胎展开图有：帘线有固定角度（带束层 15° 到 30°，常识），周向有周期，轴向有层序，左右胎侧不对称。

| 增强 | 合法 | 理由 | 对谁致命 |
|---|---|---|---|
| 亮度、对比度、伽马 | 是 | 曝光与平场本来就有漂移 | 无 |
| 高斯噪声、轻微模糊 | 是 | 模拟球管老化与散射 | 无（注意别过强） |
| 小角度旋转（±2°） | 有条件 | 相当于校正配准残差，超过就改了角度分布 | 帘线角度测量 |
| 平移、随机裁切 | 是 | 缺陷位置本来就随机 | 无 |
| 水平翻转（轴向） | **否** | 帘线角度 θ 变 −θ，层序左右互换，等于造了一个不存在的胎 | 角度、层序、接头 |
| 垂直翻转（周向） | 有条件 | 周向是周期方向，翻转等价于反向扫描，纹理上可接受；但缺陷的前后缘关系变了 | 方向性缺陷 |
| 旋转 90° | **否** | 周向周期与轴向层结构互换，模型学到的是另一种纹理 | 全部 |
| 缩放 | **否** | 改了 mm/px，B 类度量全部失真 | 搭接、角度、偏移 |
| 跨图 mosaic 拼接 | 谨慎 | 拼出层序不连续的假图，会让模型对层边界脱敏 | 层序、缺层 |

判断方法很简单：问一句「这个变换在真实产线上会不会发生」。曝光会变、位置会变、噪声会变，所以这三种合法；而一条胎不会左右互换，也不会被旋转 90° 再拍一次。

### 要点 7 · 切片器的单元测试：人造缺陷坐标已知，回映射误差必须为 0

切片器的测试不能用真实数据靠眼睛看，因为眼睛看不出 1 px。做法是造一张已知坐标的图：白底上画一个矩形，坐标写死，跑切片，然后断言七件事。

1. **回映射**：整条落在一块里的标注，块内坐标映回原图与原框逐坐标相等，误差 0.0。被块裁过的框不在这条断言的管辖内——裁过的框与原框本来就不相等，那部分由第 5 条（像素）兜底。
2. **覆盖**：每条标注被至少一块看到（IoA 之和不少于 1），且并集覆盖 100%。
3. **块内**：标签与忽略区的坐标都落在 `[0, tile-1]`，框不为负。
4. **计数**：块数等于网格数，`tile_id` 不重复。
5. **内容**：块里的像素等于矩阵指向的原图那块像素。
6. **锚点**：一个亮点放大 4 倍后，重心落在矩阵预测的位置（半像素约定）。
7. **复合链**：M1 与 M3 的缩放都不是 1 时，M4 逐点回投误差小于 1e-9。

第 1 条是必要条件，不是充分条件，这一点必须记住。任何可逆矩阵和它的逆都是一对，回映射自然给出 0——包括那个写错成 `w` 的 180° 矩阵。真正抓住约定错误与轴序错误的是第 5 条：它不看矩阵，只看像素。第 4 条抓的是「块数对了但漏了一块」这类索引 bug，第 7 条抓的是「只在 s=1 时成立」的伪正确。

### 要点 8 · 切片在极坐标上不成立：行是角度、列是半径，切块切出的是一段角度

轮胎的切片是笛卡尔平面上的矩形块（常识），回映射只需把框坐标加回块的偏移，M2 就是一次纯整数平移。电池不一样。电池那组公开数据里，375 张切片是把圆柱电芯的截面按极坐标反解出来的展开图：行是角度、列是半径，一列 8.89 µm（引用，{R15}），所以一张图不是平面，而是一圈卷起来的带子（常识）。横着切一块，切出来的是一段角度；这段角度一旦跨过 0 度与 360 度的接缝，块里的内容就有两截分别来自图像的两头，回映射时一半的框会落到对面的边上（常识）。

处理办法是在切之前把首尾各补一段，让接缝落在某一块内部，回映射时把跨接缝的目标拆成两段分别投，再按角度合并（判断）。不做这一步，切片器不报错，指标也不立刻塌，只是接缝附近的目标稳定地量错，而接缝在角度上是均匀的一条线，缺陷落在那里只是概率问题。

落点：切片器的假设是平面、偏移可加，这条假设在轮胎上成立，在极坐标展开图上不成立（判断）。换工件时先问一句，这张图的两个方向里哪一个首尾相接。

## Lab 9 · 切片器与回映射零误差断言

目标：把 1819×11400 的原图切成 512 的块，导出 tile 与索引，用七条断言证明坐标没丢。索引里每块一行，同时带 `labels`、`ignore` 和 `m4`——要点 3 与要点 4 的产物都落在这同一行里。

```python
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
```

期望输出（实测：Python 3.12 与 3.14 上逐字相同，numpy 2.5 + OpenCV，用时 0.3 秒）：

```text
flip=False unfolded 1419x11200  tiles 116  grid 4x29  positive 4 (3.45%)  labels 4  ignore 1  remap 0.0
flip=True  unfolded 1419x11200  tiles 116  grid 4x29  positive 4 (3.45%)  labels 4  ignore 1  remap 0.0
anchor      got 69.5,45.5  pred 69.5,45.5
chain .5x   9.1e-13
all 7 assertions passed
```

两个 `flip` 分支都跑，是因为 180° 旋转是四类约定错误里最难发现的一类：它不改变形状，只改变位置。`ignore 1` 是 d1 落在 `00302_02672` 块里的残片：只剩 14×120 px，IoA 0.047，按要点 3 只进忽略区、不进标签，所以那块不算正样本。`remap 0.0` 是断言 1 的结果，`chain .5x 9.1e-13` 是断言 7 的浮点残差——`9.1e-13` 不是零，因为矩阵求逆有浮点舍入；它比 0.5 px 小十二个数量级，所以标准写成小于 1e-9 而不是等于 0。

验证命令与通过标准：

```bash
python3 tiler.py            # 断言失败会抛 AssertionError 并以非零码退出
echo "exit=$?"             # 必须打印 exit=0
```

三条通过标准，缺一条都不算做完：所有断言通过且退出码为 0；`remap` 必须是 `0.0` 而不是 `1e-9`（整数平移下它就该是位零，出现小数说明某处用了除法）；`positive` 是 4 块（3.45%）：这张图有 2 个标注，每个落在 2 块里，与上表「中位缺陷落入 2 块」对得上；只有 1 个缺陷的图会是 2 块 1.7%。差一个数量级说明 IoA 阈值或块数算错了。

没有真实数据时的做法就是这个脚本本身：它用 `np.full` 造一张 1819×11400 的灰图，用 `cv2.rectangle` 画两个已知坐标的「缺陷」，所以不依赖任何下载。换成真图只改三行：`cv2.imread` 读图、标注从第 15 章的字典表读、`crop` 从规格配置读。跑通之后第一件事是用真图跑一遍断言 5——真实数据里边缘无效区、平场残差都会让「内容对不上」以另一种方式暴露出来。

## 读完后你应该能回答

1. 为什么水平翻转对轮胎图是危险增强？哪些增强是安全的，判断依据是什么？
2. 重叠率从 1/2 提到 3/4，训练时间与漏检率各会怎么变？为什么块数会增加而正样本占比会下降？
3. 回映射误差为 0，为什么仍然不能证明切片器是对的？哪一条断言能补上这个缺口？

## 与前后章的关系

第 15 章产出的标注活在原图坐标里，这一章把它搬到块坐标并保证搬得回来；第 17 章给这份数据上版本、上许可、上访问控制。再往后第 19 章的检测器、第 24 章的指标，都默认这里四个矩阵是对的——它们不会替你检查。
