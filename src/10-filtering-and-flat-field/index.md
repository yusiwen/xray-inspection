# 第 10 章 · 滤波、增强与噪声

> - **状态**: 已复核 — 冷读挑过 6 处，其中 5 处改动正文（代码可跑、Anscombe 数值换成可复现的一组、截距算法写清）；扩写 2026-12-08（补原理层：给零基础读者的推导与手算）
> - **读者起点**: 知道卷积是什么
> - **读完能做什么**: 能针对噪声类型选对滤波器，并解释为什么“先增强再检测”常常是错的
> - **计划篇幅**: 约 3600 字（计划值，非实测）
> - **本章 Lab**: 无（Lab 5 在第 11 章）

## 这一章讲什么

一张展开图到你手上之前，已经发生过三件事：X 光子被计数（有泊松涨落）、闪烁体把每个光子摊成一小片光斑（模糊）、拼接和增益校正留下残余的竖条。这三件事的统计性质完全不同，所以“先做个滤波把图弄干净”这句话在工程上不成立——**没有哪个滤波器同时对三种噪声都最优**，选错的代价不是图难看，而是测量偏了 0.3 个像素，而你以为偏的是算法。

更麻烦的是增强。对比度受限自适应直方图均衡（CLAHE, contrast limited adaptive histogram equalization）、锐化、超分辨，都会让图看起来更清楚，质检员也确实喜欢看清楚的图。但它们改的是灰度映射关系，不是信噪比。在一张 CLAHE 过的图上标定的阈值，换一批图就失效；在一张锐化过的图上量出的 4 px 线宽，会窄成 2.93 px（本章实测）。判定用的图和显示用的图必须是两份，这是本章最想让你记住的一句话。

下面按“噪声从哪来、用什么滤、什么不能做”走，最后给一条滤波顺序。数字都标了来源：能在这台机器上跑出来的写实测，能从假设推出来的写算术。

先立三个直觉。

**滤波就是用邻域重新算每个像素。** 输出图某点的灰度，是它周围一小片像素的加权和，那组权重就是核（kernel）。整幅图做的事，是同一组 9 个或 25 个数滑过去、每步只做乘加。所以它压什么、抹什么、边界错多少，全从权重推得出来。

**核的形状就是它的频率响应。** 盒核（权重全相等）的响应是 sinc 形，主瓣窄、旁瓣长，压噪声的同时在通带里留振铃；高斯核的响应还是高斯，没有旁瓣。形状决定哪些频率通过，“压噪声但保住 3 px 的线”因此是个具体问题：那条线的频率落在曲线的哪里。

**去噪与保分辨率不可兼得。** 滤波器只做一件事：把邻域混起来。混得越多，噪声越干净，细节也被混掉得越多，它分不清哪个是信号。选核因此是一次交换，汇率（权重平方和、边缘被抹宽几像素）后面给。

## 要点

- [ ] 卷积与相关、边界处理、可分离核
- [ ] 线性滤波：均值、高斯、Sobel；非线性：中值、双边、非局部均值
- [ ] 噪声模型匹配：泊松噪声用方差稳定变换（Anscombe），椒盐用中值，条纹用频域陷波
- [ ] 条纹与拼接缝：方向性频域滤波、列均值扣除、条纹检测指标
- [ ] 增强的代价：CLAHE 会放大噪声、改变局部对比度，让跨批次阈值失效
- [ ] 锐化与超分辨的诱惑：为什么工业检测里几乎不该用
- [ ] 滤波顺序的经验法则：先校正、后去噪、最后才做局部增强

### 要点 1 · 卷积与相关、边界处理、可分离核

工业视觉里被叫成“卷积”的操作，八成是相关（correlation）。两者的区别只有一个动作：卷积要把核翻转 180° 再乘加。对高斯、均值这类中心对称的核，翻不翻结果一样，所以区别被忽略了；到 Sobel 这种反对称核上，区别就是一个负号——`cv2.filter2D` 算的是相关，你的“由暗到亮为正”的约定就与教科书反了。

一个直接的后果出在第 12 章：我要判断一条边是“由亮到暗”还是“由暗到亮”，靠的就是导数符号；符号约定搞反，两条边会被同时认成同一种，宽度算出来是 0。这类错误不会报错，只会给一个安静的错数。

先手算一遍。图 10-1 左边是一块 5×5 的合成小块（合成，教学用，非实测）：第一行 20 40 60 40 20，第二行 40 80 120 80 40，第三行 60 120 180 120 60，第四、五行同第二、一行。

算中心像素，把 3×3 的核盖在中心九格上，对应相乘再相加。均值核每个权重 1/9，九项和 80+120+80+120+180+120+80+120+80 = 980，除以 9 得 108.9，那个 180 被拉低 71.1。换高斯核（四角 1/16、边中 2/16、中心 4/16）：4×80 + 4×(2×120) + 4×180 = 2000，除以 16 得 125.0。同一位置差 16.1：均值削 71.1，高斯只削 55.0，因为中心权重是 0.111 对 0.25（算术）——峰保得多，是因为混进来的邻域少，噪声也就压得少。

这两个核中心对称，翻不翻一个样，卷积与相关给同一个数——很多人因此没发现两个词不同。换不对称的核就露馅：一维信号 10、50、20 配核 1、2、3，相关给 10×1 + 50×2 + 20×3 = 170，卷积把核翻成 3、2、1，给 150，差 20（算术）。`cv2.filter2D` 默认算相关。

<svg viewBox="0 0 780 330" width="100%" role="img" aria-label=" 一次 3×3 卷积的手算 " xmlns="http://www.w3.org/2000/svg">
<text x="24" y="40" font-size="12" fill="currentColor" fill-opacity="0.65">输入 5×5</text>
<text x="300" y="40" font-size="12" fill="currentColor" fill-opacity="0.65">核 3×3</text>
<text x="500" y="40" font-size="12" fill="currentColor" fill-opacity="0.65">输出</text>
<rect x="24" y="54" width="190" height="190" fill="none" stroke="currentColor" stroke-opacity="0.55"/>
<line x1="62" y1="54" x2="62" y2="244" stroke="currentColor" stroke-opacity="0.22"/>
<line x1="100" y1="54" x2="100" y2="244" stroke="currentColor" stroke-opacity="0.22"/>
<line x1="138" y1="54" x2="138" y2="244" stroke="currentColor" stroke-opacity="0.22"/>
<line x1="176" y1="54" x2="176" y2="244" stroke="currentColor" stroke-opacity="0.22"/>
<line x1="24" y1="92" x2="214" y2="92" stroke="currentColor" stroke-opacity="0.22"/>
<line x1="24" y1="130" x2="214" y2="130" stroke="currentColor" stroke-opacity="0.22"/>
<line x1="24" y1="168" x2="214" y2="168" stroke="currentColor" stroke-opacity="0.22"/>
<line x1="24" y1="206" x2="214" y2="206" stroke="currentColor" stroke-opacity="0.22"/>
<rect x="62" y="92" width="114" height="114" fill="currentColor" fill-opacity="0.06" stroke="currentColor" stroke-dasharray="4 3"/>
<text x="43" y="78" font-size="13" fill="currentColor" text-anchor="middle">20</text>
<text x="81" y="78" font-size="13" fill="currentColor" text-anchor="middle">40</text>
<text x="119" y="78" font-size="13" fill="currentColor" text-anchor="middle">60</text>
<text x="157" y="78" font-size="13" fill="currentColor" text-anchor="middle">40</text>
<text x="195" y="78" font-size="13" fill="currentColor" text-anchor="middle">20</text>
<text x="43" y="116" font-size="13" fill="currentColor" text-anchor="middle">40</text>
<text x="81" y="116" font-size="13" fill="currentColor" text-anchor="middle">80</text>
<text x="119" y="116" font-size="13" fill="currentColor" text-anchor="middle">120</text>
<text x="157" y="116" font-size="13" fill="currentColor" text-anchor="middle">80</text>
<text x="195" y="116" font-size="13" fill="currentColor" text-anchor="middle">40</text>
<text x="43" y="154" font-size="13" fill="currentColor" text-anchor="middle">60</text>
<text x="81" y="154" font-size="13" fill="currentColor" text-anchor="middle">120</text>
<text x="119" y="154" font-size="13" fill="currentColor" text-anchor="middle" font-weight="600">180</text>
<text x="157" y="154" font-size="13" fill="currentColor" text-anchor="middle">120</text>
<text x="195" y="154" font-size="13" fill="currentColor" text-anchor="middle">60</text>
<text x="43" y="192" font-size="13" fill="currentColor" text-anchor="middle">40</text>
<text x="81" y="192" font-size="13" fill="currentColor" text-anchor="middle">80</text>
<text x="119" y="192" font-size="13" fill="currentColor" text-anchor="middle">120</text>
<text x="157" y="192" font-size="13" fill="currentColor" text-anchor="middle">80</text>
<text x="195" y="192" font-size="13" fill="currentColor" text-anchor="middle">40</text>
<text x="43" y="230" font-size="13" fill="currentColor" text-anchor="middle">20</text>
<text x="81" y="230" font-size="13" fill="currentColor" text-anchor="middle">40</text>
<text x="119" y="230" font-size="13" fill="currentColor" text-anchor="middle">60</text>
<text x="157" y="230" font-size="13" fill="currentColor" text-anchor="middle">40</text>
<text x="195" y="230" font-size="13" fill="currentColor" text-anchor="middle">20</text>
<rect x="300" y="92" width="114" height="114" fill="none" stroke="currentColor" stroke-opacity="0.55"/>
<line x1="338" y1="92" x2="338" y2="206" stroke="currentColor" stroke-opacity="0.22"/>
<line x1="376" y1="92" x2="376" y2="206" stroke="currentColor" stroke-opacity="0.22"/>
<line x1="300" y1="130" x2="414" y2="130" stroke="currentColor" stroke-opacity="0.22"/>
<line x1="300" y1="168" x2="414" y2="168" stroke="currentColor" stroke-opacity="0.22"/>
<text x="319" y="116" font-size="13" fill="currentColor" text-anchor="middle">1</text>
<text x="357" y="116" font-size="13" fill="currentColor" text-anchor="middle">1</text>
<text x="395" y="116" font-size="13" fill="currentColor" text-anchor="middle">1</text>
<text x="319" y="154" font-size="13" fill="currentColor" text-anchor="middle">1</text>
<text x="357" y="154" font-size="13" fill="currentColor" text-anchor="middle" font-weight="600">1</text>
<text x="395" y="154" font-size="13" fill="currentColor" text-anchor="middle">1</text>
<text x="319" y="192" font-size="13" fill="currentColor" text-anchor="middle">1</text>
<text x="357" y="192" font-size="13" fill="currentColor" text-anchor="middle">1</text>
<text x="395" y="192" font-size="13" fill="currentColor" text-anchor="middle">1</text>
<text x="300" y="224" font-size="11" fill="currentColor" fill-opacity="0.65">总和 9，每个 1/9</text>
<line x1="218" y1="149" x2="288" y2="149" stroke="currentColor" stroke-opacity="0.8"/>
<polyline points="284,145 292,149 284,153" fill="none" stroke="currentColor" stroke-opacity="0.8"/>
<text x="218" y="139" font-size="10.5" fill="currentColor" fill-opacity="0.7">盖上去</text>
<line x1="420" y1="149" x2="490" y2="149" stroke="currentColor" stroke-opacity="0.8"/>
<polyline points="486,145 494,149 486,153" fill="none" stroke="currentColor" stroke-opacity="0.8"/>
<text x="418" y="139" font-size="10.5" fill="currentColor" fill-opacity="0.7">相乘求和</text>
<rect x="500" y="114" width="256" height="70" fill="none" stroke="currentColor" stroke-opacity="0.55"/>
<text x="512" y="158" font-size="13" fill="currentColor">980 ÷ 9 =</text>
<text x="596" y="160" font-size="24" fill="currentColor" font-weight="600">108.9</text>
<text x="500" y="214" font-size="11.5" fill="currentColor">换成高斯核（1 2 1 / 2 4 2 / 1 2 1）：2000 ÷ 16 = 125.0</text>
<text x="24" y="302" font-size="11" fill="currentColor" fill-opacity="0.7">九项和 80+120+80+120+180+120+80+120+80 = 980</text>
</svg>

图 10-1 · 均值核（每格 1/9）盖上去，九项相加除以 9 就是中心像素的新灰度；虚线框是核盖住的 3×3。换成高斯核同一位置给 125.0——差 16.1 来自中心权重：1/9 对 4/16。

边界处理是第二个不报错的坑。默认的 `BORDER_CONSTANT` 用 0 填充，而展开图的有效灰度大多落在 100–180（判断：我手上这台机器的观测范围，换机器先看直方图再套），等于在图像四周贴了一圈黑边。9×9 均值滤波时，边缘像素的窗口只有 5 行落在图内，值会被拉低 44%（算术：5/9）。做全图统计时这会污染列均值，进而污染条纹校正的基准。用 `BORDER_REFLECT` 或 `BORDER_REPLICATE`。做完滤波再看一眼四边 8 px 的均值与中心均值是否一致，能抓到这个错误。

三种边界的偏差方向不同，各算一遍。取顶边中格（第一行第三个，值 60）：窗内两行六个数，和 420，均值 70.0。补零凑满九格，420÷9 = 46.7，暗 33%（算术，正好 2/3）；复制边缘再数一遍第一行，560÷9 = 62.2，暗 11%；镜像拿第二行当窗外那行，700÷9 = 77.8，亮 11%。补零偏差最大、方向固定，最容易被全图统计抓住；镜像与复制把窗外梯度带进窗口，符号随坡向变，更难发现。

第三个是可分离性，它决定你的预处理能不能在节拍里跑完。k×k 的核拆成两个 1D 核，乘加次数从 k² 降到 2k：3×3 从 9 降到 6，5×5 从 25 降到 10（算术）。产线图 3328×14600（引用，论文口径{R2}），9×9 核：整幅 3.9×10⁹ 次乘加，拆开后 8.7×10⁸ 次（算术，3328×14600×81 与 ×18）。OpenCV 的 `GaussianBlur`、`blur`、`boxFilter` 内部已经是可分离的，自己写 `filter2D` 的 9×9 不是。

### 要点 2 · 线性滤波：均值、高斯、Sobel；非线性：中值、双边、非局部均值

先记住一个数：**滤波对噪声的抑制能力，等于它的权重平方和的平方根**。均值滤波 9×9 的权重都是 1/81，噪声标准差降为原来的 1/9；高斯 σ=2 的权重平方和是 1/(4πσ²)，噪声降为 0.14 倍（算术）。但抑制噪声的另一面是把边缘抹成斜坡，斜坡半宽约等于核半径，于是 9×9 均值把 9 px 以下的窄特征抹平——0.1 mm/px 下就是 0.9 mm。

Sobel 是相反的方向：它放大噪声。3×3 的 Sobel x 核六个非零权重是 {−1, −2, −1, 1, 2, 1}，权重平方和 12，所以它把白噪声放大 √12 ≈ 3.5 倍（算术）。这也解释了为什么 Sobel 之前必须先平滑——不是习惯，是噪声预算。

中值滤波是唯一能真正干掉脉冲的：3×3 窗口 9 个值，脉冲只要占到 5 个，中位数就变成脉冲本身；占 4 个及以下会被完全剔除。也就是说 3×3 中值能吃掉面积不超过 4 px 的坏点，5×5 能吃到 12 px。X 光图上的椒盐来自探测器坏点和闪烁体上的灰尘，形状固定、位置固定，所以更好的做法是把它当**标定**而不是滤波：拍一张暗场，把偏亮偏暗的固定点登记成坏点表，逐像素替换成邻域中位数，一次标定长期使用。

双边滤波（bilateral）的卖点是保边，代价是参数不可迁移。它有空间 σ_s 和值域 σ_r 两个参数，值域那一项让“灰度差大于 σ_r”的像素不参与平均。问题在于泊松噪声的幅度随灰度变：灰度 60 处 σ=7.7，灰度 200 处 σ=14（算术，σ=√μ）。同一个 σ_r=10，在暗区几乎不过滤，在亮区把边缘也一起抹了。要用就得让 σ_r 随局部灰度变，那就不是“调一个参数”的事了。

非局部均值（NLM, non-local means）在轮胎图上有个专门的坏处：它按 patch 相似度找“别处的自己”来平均，而帘线是周期纹理，**别处真的有长得一样的 patch**。于是它会把相邻几根帘线的信息混进来，纹理被抹平、间距被抹匀，测出来的间距比真实值更“整齐”。这不是理论担心：第 11 章的 Lab 5 里，间距测量对纹理的局部相位很敏感。

| 滤波器 | 抑制什么 | 主要代价 | 什么时候害你 |
|---|---|---|---|
| 均值 9×9 | 白噪声（÷9） | 边缘抹宽 4 px | 量窄特征、量线宽 |
| 高斯 σ=2 | 白噪声（×0.14） | 边缘抹宽 2 px | 同上，但可控 |
| Sobel | 不抑制，放大 3.5 倍 | 噪声进导数 | 低对比度图直接求梯度 |
| 中值 3×3 | 脉冲 ≤4 px | 细线被吃掉 | 帘线本身只有 3–6 px 宽 |
| 双边 | 白噪声且保边 | σ_r 随灰度失效 | 亮暗差大的图 |
| NLM | 白噪声 | 周期纹理被抹平 | 一切有周期纹理的图 |

**常见错法：按“图看起来干净”选核。** 干净只是均匀化的别名：9×9 均值让 9 px 以下的窄特征不可测，帘线只有 3–6 px 宽，0.1 mm/px 下是 0.3–0.6 mm。顺序要反过来：先定最小特征宽度 w，核半径不超过 w/2（判断）；不够就加曝光，不是换更大的核。

### 要点 3 · 噪声模型匹配：泊松噪声用方差稳定变换（Anscombe），椒盐用中值，条纹用频域陷波

判断噪声类型不需要猜，做一次回归就行：把图切成 16×16 小块，算每块的均值 μ 与方差 σ²，拟合 σ² = a·μ + b。斜率 a 是增益（一个灰度单位对应多少光电子），截距 b 是读出噪声的平方。泊松噪声的判据是 a ≈ 1 且 b ≪ μ；如果 a ≈ 0 而 b 是常数，那是纯高斯噪声（多见于已经做过对数变换或归一化的图）。

这一步有个容易被结构污染的陷阱：块内如果有真实的灰度变化（边缘、纹理），那部分方差会被算进噪声里，把截距抬高。我在合成图上验证过：真值 a=1、b=9，用块方差直接回归得到 a=0.918、b=21.0，截距虚高 12；改用两端各 15% 分位点的均值与方差做两点斜率，斜率回来到 a=1.006，但截距变成 29.0——因为块方差没做高通，块内的结构被算进了截距（实测）。截距是这么来的：用低分位那一端回代 b = v_lo − a·m_lo；两端分位只保证斜率不受中间那些结构块的拉扯，截距仍然建在同一个被污染的方差上。结论：**斜率可信，截距要靠暗场单独测**。

还有一条前提比方法本身更容易被忽略：**μ 必须铺开**。回归要在“均值从低到高”的块之间比方差，如果整幅图只有一个灰度（平场、刚做过平场校正的图），μ 的跨度只有块均值自身的噪声，斜率和截距根本不可识别——实测在纯 150 的泊松平场上，同一段代码给出 a=1.6、b=−85（实测，16×16 块），负截距一眼就知道没意义。所以先看图的灰度范围：跨 60 个灰度以上再回归，否则先去拍一组不同剂量的平场。

三类东西物理上不是一回事。泊松噪声来自光子计数：曝光内数到 N 个光子，N 的方差等于均值（光子统计，常识），所以 σ = √μ——灰度 100 处 σ = 10，10000 处 σ = 100。亮区颗粒粗、暗区干净，同一个绝对阈值在两端不等价，都是这一条的后果。

方差稳定变换（variance stabilizing transform）解决的是另一个问题：泊松噪声的 σ 随灰度变，同一个阈值在暗区和亮区对应的显著性不同。Anscombe 变换 f(x) = 2√(x + 3/8) 把“方差等于均值”变成“方差恒为 1”。实测（合成图：泊松(μ) 加高斯读出噪声 σ=3，16×16 块取标准差的中位数）：灰度 79、112、144 三档的局部标准差是 9.3、10.9、12.4，变换后是 1.05、1.03、1.03——跨灰度的差异从 33% 压到 2%。理论值也落在同一处：变换后的残余起伏约为 √(1 + σ_r²/μ)，79 处 1.06、144 处 1.03，两者之所以还随灰度略降，正是那点没被变换掉的读出噪声。

用它的前提必须写清楚：**x 必须是光子计数（或与之成固定比例的 DN），且 a ≈ 1**。如果前面做过对数变换、增益归一化、或者 CLAHE，Anscombe 就失效了，因为方差与均值的关系已经被改掉。a 明显不等于 1 时，先把 x 除以 a 换成电子数再用，这一步等价于广义 Anscombe。

读出噪声是加性高斯、与信号无关、方差恒定：低灰度处它占主导，高灰度处被泊松淹没——它就是回归里那个截距 b。散射线根本不是噪声：散射光子照样被计数，只是走错路径，在图上是一层低频的雾，把灰度抬高、对比度压低，形状确定，不是随机涨落。

**常见错法：把三类东西交给同一个滤波。** 泊松要拉平方差，读出噪声不用理，散射线要先估计再减。一个高斯核糊上去，暗区噪声还在、亮区细节被抹平、雾照旧：它恰恰保低频，核从 5×5 加到 15×15 雾不动，边缘倒是糊了。量级自己可以测：同工件同曝光，加与不加防散射栅各拍一张，低频差就是它。

椒盐用中值，条纹用频域陷波。陷波（notch）的原理是把频谱上代表条纹的那条线乘 0，再逆变换回去。它对“整幅图里严格竖直”的缝有效；缝一旦有 0.5° 的倾斜，能量就从一条线散成一片扇形，陷波要么打不干净，要么连帘线的谐波一起打掉。所以第 4 条会给一个更稳的做法。

```python
import numpy as np

# 没有真实图时先合成一张：μ 从 60 到 200 缓慢变化，加泊松涨落与读出噪声 σ=3
# 真值 a=1（一个 DN 对应一个光电子）、b=9（读出噪声 3 DN 的平方）
rng = np.random.default_rng(0)
xx = np.mgrid[0:512, 0:512][1].astype(np.float32)
img = (rng.poisson(60 + 140 * xx / 512.0).astype(np.float32)
       + rng.normal(0, 3.0, (512, 512)))

def noise_model(img, p=16):
    """回归 var = a*mean + b：a 是增益，b 是读出噪声平方。"""
    m, v = [], []
    for y in range(0, img.shape[0] - p, p):
        for x in range(0, img.shape[1] - p, p):
            blk = img[y:y+p, x:x+p].astype(np.float64)
            m.append(blk.mean()); v.append(blk.var())
    A = np.c_[np.array(m), np.ones(len(m))]
    (a, b), *_ = np.linalg.lstsq(A, np.array(v), rcond=None)
    return a, b

a, b = noise_model(img)            # 期望 a≈1，b 在 10 上下
print(f"a={a:.3f}  b={b:.1f}")
f = 2.0 * np.sqrt(np.maximum(img, 0) + 3.0 / 8.0)   # 变换后局部 σ 应≈1
```

**期望输出**：`a=0.970  b=13.5`（实测）。b 比真值 9 高一点是回归本身的衰减偏差——块的均值自己也带噪声，相当于自变量有测量误差，斜率被压、截距被抬；量级对上就够用，要精确的 b 还是拍暗场。把这张图的 μ 换成常数（纯平场），同一段代码会给 `a=1.6  b=−85`，负的读出噪声平方就是“μ 没有跨度、参数不可识别”的信号。变换后的 `f` 在 16×16 块上标准差约 1.03。

### 要点 4 · 条纹与拼接缝：方向性频域滤波、列均值扣除、条纹检测指标

展开图是绕胎旋转扫描、按周向拼接出来的，所以缝一定是“沿径向不变、沿周向突变”的一条竖线。这个几何事实决定它在频域里的位置：沿 y 不变的信号，其傅里叶变换只在 v=0 这条横线上有能量。而帘线在径向有周期 p，能量在 v ≈ ±H/p 处（第 11 章会把这个关系写全）。**两者在频域里不重叠**，陷波打 v=0 不会伤帘线——这是它唯一的安全前提，前提是缝真的竖直。

工程上我更推荐列均值扣除（column gain correction），因为它可解释、可验证、不依赖缝是否竖直。做法：取全图的列均值 prof，用 prof 的均值归一化成增益曲线，逐列除回去。实测（合成图，2% 列增益误差）：列均值的标准差从 1.97 DN 降到 0.000 DN，而帘线的频谱峰值从 5.31×10⁵ 变成 5.32×10⁵，没有损失（实测）。

它为什么不会伤到帘线？因为帘线是斜的，一列里的相位是变的。倾斜 θ 时，一列跨过的周期数是 H·tanθ/p；我的参数是 512 行、20°、p=15 px，跨 12.4 个周期，列均值的周期性残留约为 1/(2π·12.4) ≈ 1.3%（算术），落到 40 DN 的纹理对比度上就是 0.5 DN。也就是说这条操作抹掉的是千分之几的真实信号，换来的是 100% 的条纹——很划算，但不是零代价，写报告时要承认。

条纹检测指标用来回答“校干净了没有”，也用来在没人看图的时候拦下异常卷。三个可用的量：列均值的稳健标准差（1.4826×MAD），合格线取 0.5 DN；v=0 横线上的能量占比；以及相邻列差分的绝对值中位数——最后这个对“单列跳变”（典型拼接缝）最敏感，因为它只看相邻两列。三个指标都低于阈值才放行，任一个超标就把这张图标记成“图像质量问题”，转人工，而不是把条纹当缺陷报出去。

一个常见的错法：对整幅图做 FFT，看到一条亮线就陷波。展开图在生成时被旋转过，缝在频谱里的角度取决于旋转角度，不一定是水平的；打偏了就是“条纹留着、帘线谐波掉一半”，而这两件事在逆变换后的图上是看不出来的。正确顺序是先测缝的方向（对列均值的差分做 Hough，或者直接看 v=0 附近能量的角分布），再决定陷波的角度。

### 要点 5 · 增强的代价：CLAHE 会放大噪声、改变局部对比度，让跨批次阈值失效

CLAHE 的机理是：把图分成若干 tile（默认 8×8），对每个 tile 单独做直方图均衡，用 clipLimit 限制单个灰度级的拉伸倍数，再在 tile 之间双线性插值。它的“自适应”是指**映射曲线按 tile 的直方图定**，这句话就是它全部问题的来源：同一个输入灰度，落在不同 tile 里会被映射成不同的输出。

实测：一张 150 灰度的平场，tile(0,0) 里放了一块 112 的暗区，其余照常。同一个 150 的像素，在 tile 0 里输出 158.0，在 tile 1 里输出 162.0——tile 边界上凭空出现一条 4.0 DN 的台阶（实测，clipLimit=2.0，8×8 tile）。台阶的大小取决于相邻两个 tile 的直方图差多少：同一段代码在 tile 里含 112 暗区、全图再叠一层 σ=3 噪声时，边界内侧 130、外侧 150，台阶到 20 DN（实测）。所以别去记 4.0 这个数，记机制——tile 边界一定有台阶，量级在 1–20 DN 之间，随配方漂。4.0 DN 听起来不大，但缺陷对比度量级是 20–40 DN，它相当于 10% 的假对比度，而 20 DN 就是一半，而且形状是**规则直线**，正好是一类缺陷（边部锯齿、层间线）的样子。

噪声放大更直接。同一张 σ=3 的平场：clipLimit=2.0 时输出 σ=9.05，4.0 时 14.07，8.0 时 24.90（实测）。三倍到八倍的放大，意味着你后面所有的阈值、形态学核尺寸、最小面积判据都要重来一遍。

所以结论不是“不许用 CLAHE”，而是**用在最后一米**：判定链路吃原始图（或只做平场校正的图），CLAHE 只作用在给复核员看的显示副本上，并且显示副本的参数与判定无关。反过来说，如果你发现判定指标只有开了 CLAHE 才能达标，那不是增强起了作用，是阈值在补偿映射曲线——换一批亮度分布不同的图就会崩。

### 要点 6 · 锐化与超分辨的诱惑：为什么工业检测里几乎不该用

锐化（unsharp mask，USM）的形式是 I + a·(I − blur(I))，本质是加了一份高通。它不增加信息：系统的调制传递函数（MTF）已经把高频压掉了，锐化只是把剩下的高频乘大。实测（a=1.0，σ=1.0）：平坦区噪声从 σ=3.00 变成 5.54，放大 1.85 倍；一条 4 px 宽的暗线，按 50% 阈值量出的宽度从 3.31 px 变成 2.93 px，窄了 0.38 px（实测，合成图，0.1 mm/px 下是 0.038 mm）。

0.38 px 在检测任务里无所谓，在测量任务里是 11% 的系统偏差，而且方向永远一致（永远偏窄）。它还会在边缘两侧造过冲：平台 150 的图，锐化后峰值 150.9（实测），过冲宽度等于核半径。两条平行边之间的过冲叠加，会把中间的低谷填平——细线在图上“消失”，阈值法直接测不到。

超分辨（super-resolution）更彻底：它输出的像素值不满足 I = I₀·exp(−μt) 的物理关系（常识，X 射线衰减的指数律，第 6 章），是网络按训练分布“编”出来的高频。对检测，编出来的纹理可能骗过阈值；对测量，它是不可追溯的——你没法回答“这个 0.3 mm 的间隙在探测器上到底有没有”。而且训练对里的“清晰版”通常是拿合成核退化出来的，网络学到的是那个核的逆，不是物理。

**常见错法：把增强过的图当标定集。** 锐化把 4 px 的线量成 2.93 px（实测），偏差乘性、方向固定；在锐化图上标的线宽判据，换到不加锐化的链路，同一批会整体“变宽”11%，你会以为工艺变了。规矩只有一条：标定与判定走同一条链。

唯一的例外是给人看的显示副本。那就大方地用，但要在界面和报告里标明“显示增强，非原始数据”，并且保证复核员可以一键切回原图。第 31 章的复核界面会把这条写成要素。

### 要点 7 · 滤波顺序的经验法则：先校正、后去噪、最后才做局部增强

顺序不是风格问题，每一步都在改下一步的输入分布。合理的顺序是：

| 步骤 | 做什么 | 为什么必须在这个位置 | 顺序错的后果 |
|---|---|---|---|
| 1 | 平场校正（暗场/亮场） | 增益误差是确定性的，能被精确除掉 | 先滤波再校正，等于用近似方法处理可精确消除的量 |
| 2 | 坏点表替换 | 坏点是固定位置的极值 | 去噪会把坏点摊成一片，再也找不回来 |
| 3 | 保边去噪（中值/高斯） | 在原始灰度域做，噪声模型才成立 | 先量化后去噪，1 DN 的量化台阶被当成噪声 |
| 4 | 量化到 8 位（仅显示） | 显示需要窄动态范围 | 判定用 8 位图，暗区只有 20 个灰度级可用 |
| 5 | 局部增强（仅显示） | 只影响人眼，不影响判定 | 增强参与判定，阈值跨批次失效 |

第一步值得单独展开，它是链上唯一能精确除掉的量。模型 I_raw = G·(Φ + S) + D：G 是像素增益（发光效率、二极管响应、放大器增益之积），Φ 是到达探测器的光子通量，S 是散射线，D 是暗电流与读出偏置。两张参考图把 G 与 D 都消掉：关 X 光、空载、曝光同工件，得暗场 D；开 X 光、不放工件，得亮场 F = G·Φ_flat + D。

<svg viewBox="0 0 780 410" width="100%" role="img" aria-label=" 平场校正的信号流 " xmlns="http://www.w3.org/2000/svg">
<rect x="30" y="30" width="150" height="44" rx="3" fill="none" stroke="currentColor" stroke-opacity="0.55"/>
<text x="105" y="58" font-size="13" fill="currentColor" text-anchor="middle">X 光管</text>
<line x1="180" y1="52" x2="200" y2="52" stroke="currentColor" stroke-opacity="0.8"/>
<polyline points="196,48 204,52 196,56" fill="none" stroke="currentColor" stroke-opacity="0.8"/>
<rect x="206" y="30" width="130" height="44" rx="3" fill="none" stroke="currentColor" stroke-opacity="0.55"/>
<text x="271" y="58" font-size="13" fill="currentColor" text-anchor="middle">工件</text>
<line x1="336" y1="52" x2="356" y2="52" stroke="currentColor" stroke-opacity="0.8"/>
<polyline points="352,48 360,52 352,56" fill="none" stroke="currentColor" stroke-opacity="0.8"/>
<rect x="362" y="30" width="150" height="44" rx="3" fill="none" stroke="currentColor" stroke-opacity="0.55"/>
<text x="437" y="58" font-size="13" fill="currentColor" text-anchor="middle">探测器</text>
<line x1="512" y1="52" x2="532" y2="52" stroke="currentColor" stroke-opacity="0.8"/>
<polyline points="528,48 536,52 528,56" fill="none" stroke="currentColor" stroke-opacity="0.8"/>
<rect x="538" y="30" width="190" height="44" rx="3" fill="none" stroke="currentColor" stroke-opacity="0.55"/>
<text x="633" y="58" font-size="12.5" fill="currentColor" text-anchor="middle">原始图 I_raw</text>
<line x1="437" y1="74" x2="437" y2="104" stroke="currentColor" stroke-opacity="0.8"/>
<line x1="265" y1="104" x2="545" y2="104" stroke="currentColor" stroke-opacity="0.8"/>
<text x="30" y="124" font-size="10.5" fill="currentColor" fill-opacity="0.65">两张参考图：同温、同几何</text>
<line x1="265" y1="104" x2="265" y2="130" stroke="currentColor" stroke-opacity="0.8"/>
<polyline points="261,126 265,134 269,126" fill="none" stroke="currentColor" stroke-opacity="0.8"/>
<line x1="545" y1="104" x2="545" y2="130" stroke="currentColor" stroke-opacity="0.8"/>
<polyline points="541,126 545,134 549,126" fill="none" stroke="currentColor" stroke-opacity="0.8"/>
<rect x="170" y="134" width="190" height="54" rx="3" fill="none" stroke="currentColor" stroke-opacity="0.55"/>
<text x="178" y="158" font-size="12.5" fill="currentColor" font-weight="600">暗场 D</text>
<text x="178" y="178" font-size="10.5" fill="currentColor" fill-opacity="0.75">X 光关、空载</text>
<rect x="450" y="134" width="190" height="54" rx="3" fill="none" stroke="currentColor" stroke-opacity="0.55"/>
<text x="458" y="158" font-size="12.5" fill="currentColor" font-weight="600">亮场 F</text>
<text x="458" y="178" font-size="10.5" fill="currentColor" fill-opacity="0.75">X 光开、无工件</text>
<line x1="265" y1="188" x2="265" y2="242" stroke="currentColor" stroke-opacity="0.8"/>
<polyline points="261,238 265,246 269,238" fill="none" stroke="currentColor" stroke-opacity="0.8"/>
<line x1="545" y1="188" x2="545" y2="242" stroke="currentColor" stroke-opacity="0.8"/>
<polyline points="541,238 545,246 549,238" fill="none" stroke="currentColor" stroke-opacity="0.8"/>
<line x1="690" y1="74" x2="690" y2="242" stroke="currentColor" stroke-opacity="0.55" stroke-dasharray="5 3"/>
<polyline points="686,238 690,246 694,238" fill="none" stroke="currentColor" stroke-opacity="0.55"/>
<rect x="40" y="250" width="700" height="66" rx="3" fill="none" stroke="currentColor" stroke-opacity="0.7"/>
<text x="56" y="280" font-size="15" fill="currentColor">I<tspan font-size="10" dy="4">corr</tspan><tspan font-size="15" dy="-4"> = (I</tspan><tspan font-size="10" dy="4">raw</tspan><tspan font-size="15" dy="-4"> − D) / (F − D) × m</tspan></text>
<text x="56" y="302" font-size="10.5" fill="currentColor" fill-opacity="0.7">m = mean(F − D)，只做标度</text>
<line x1="390" y1="316" x2="390" y2="344" stroke="currentColor" stroke-opacity="0.8"/>
<polyline points="386,340 390,348 394,340" fill="none" stroke="currentColor" stroke-opacity="0.8"/>
<rect x="280" y="348" width="220" height="44" rx="3" fill="none" stroke="currentColor" stroke-opacity="0.55"/>
<text x="390" y="376" font-size="13" fill="currentColor" text-anchor="middle">校正图</text>
</svg>

图 10-2 · 原始图与两张参考图出自同一个探测器：相减除偏置，相除除增益，乘 m 只拉回量级。

I_corr = (I_raw − D) / (F − D) × m

逐项说：先减 D 拿掉偏置；再除以 (F − D)，把每个像素的 G 连同光场不均匀（足跟效应、闪烁体厚度差）除掉；乘 m = mean(F − D) 只是标度，把结果拉回原灰度——不乘就落在 0 到 1 附近，所有以 DN 计的阈值都得重标。

两张参考图必须与工件同温同几何，理由不是谨慎而是物理：G 随温度漂（发光效率与暗电流都随温度变），几何一变（管电压、滤过、SID、探测器位置），光场与散射路径也变，那张增益图描述的是另一个配置。这是有偏的误差，多拍平均不掉。

增益图要先平滑再除，理由是纯算术的放大：参考图每像素 100 个光子、工件 1000 个时，除完的噪声是原图的 √(1 + 1000/100) = √11 ≈ 3.3 倍（算术）。参考图的噪声被乘进每张成品，而且是乘性的，此后再滤波也分不开。平滑（64×64 窗平均或按列拟合低阶多项式）把随机部分压掉 64 倍而增益缓变、几乎不动：4096 个像素等效 4.1×10⁵ 个光子，倍数降到 √(1 + 1000/409600) ≈ 1.00（算术）。前提是增益真缓变，坏点先按表插值掉。

三条判断依据值得单独说。**先校正后去噪**：平场校正是逐像素的乘加，它改变的是增益，不改变噪声的统计结构；而滤波会改变方差，先滤波再回归噪声模型，得到的 a、b 是滤波后的等效参数，用来定阈值就会偏。**坏点必须在去噪前处理**：中值滤波确实能吃掉 4 px 以下的坏点，但它同时会吃掉宽度 3–6 px 的帘线（第 2 条的表格），所以坏点要用标定表精确替换，不能指望滤波顺手解决。**量化的位置**：8 位量化步长是 1 DN，当噪声 σ 小于 0.5 DN 时，量化会把连续噪声变成 0 和 1 交替的花纹，任何基于方差的阈值都不再成立。

回到本章开头的第一个问题：去噪之后阈值要不要重标？要，除非你把阈值写成**噪声的倍数**而不是绝对灰度值。σ 从 3 降到 1，绝对阈值 120 的含义就全变了，而 `mean + 3σ` 会自动跟着变——这就是为什么全书后面所有阈值都写成 kσ 或者写成“在合格品分布上的分位数”，不写成一个灰度数。

最后一个反例值得记住：先 CLAHE 再去噪。噪声被放大 3 倍（第 5 条），要压回原来的水平就得用 3 倍大的核，边缘被抹宽 3 倍，而你要测的正是边缘位置。这条链路上每一步都“看起来合理”，合起来把测量精度吃掉了。

## 读完后你应该能回答

1. 同一张图，去噪前后阈值要不要重标？为什么？
2. 拼接缝在频域里长什么样？怎么抑制而不伤帘线？
3. 为什么 CLAHE 之后的阈值不能跨批次沿用？

## 与前后章的关系

这一章处理的是“图本身不干净”这一类问题，前提是你已经知道灰度的物理含义（第 6 章）和位深怎么规范（第 9 章）。第 11 章换一个角度：不再逐像素看，而是把整幅图当成信号，问它的周期性结构告诉了我们什么——帘线的角度和间距就在频谱里。
