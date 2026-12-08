# 第 18 章 · 神经网络的最小必要知识

> - **状态**: 已复核 — 冷读挑过 3 处，其中 3 处改动正文
> - **读者起点**: 听过 CNN，没训过模型
> - **读完能做什么**: 能从零写出一个训练循环，并通过 loss 曲线判断过拟合、欠拟合还是数据问题
> - **计划篇幅**: 约 3600 字（计划值，非实测）
> - **本章 Lab**: 无（本部分的其他章节有 Lab）

## 这一章讲什么

你不需要自己推反向传播。你需要四件能算出来的判断：这个模型看不看得见 39 px 的缺陷、这个损失函数在优化什么、学习率把权重推到了哪里、这条曲线说明该改数据还是改模型。这四件事里没有一件靠直觉，全部可以用十来行代码算出来或从日志里读出来。

这一章的写法是反的：不先讲网络结构，先讲三个你能在训练之前就量出来的数——感受野、有效下采样倍数、正负样本比。这三个数错了，后面调什么都是白调。然后给一个 40 行的训练循环模板、一张曲线诊断表，最后是一节“不要做的事”，因为这一行最常见的浪费不是模型太小，是在 40 个缺陷样本上把超参调到小数点后两位。

本章没有 Lab。训练循环需要 PyTorch，它不在本书 Lab 的依赖白名单里（白名单只有 numpy、opencv、Pillow、scikit-image），所以这一章的代码是模板加一个纯 Python 的可算脚本，你能立刻验证的是感受野那个数。

在动手之前先给三个直觉，后面八节都在展开它们。

**网络做的事，说到底就是重复的「降采样 + 通道变多」。** 每过一级，特征图的边长减半、通道翻倍，模型在越来越粗的网格上看越来越抽象的图案。这意味着缺陷会随层数变深而越来越小，到某一层之后小到认不出。你要能说出它在第几层之后小于几个格子，而不是笼统地相信「网络应该能学到」。

**参数量与显存的大头在卷积核的通道维，不在空间维。** 3×3 核比 1×1 核只多一圈邻居，参数量却是它的九倍；而通道数一翻倍，两种核的参数量都跟着翻倍。显存也主要被通道维吃掉。知道这一点，模型调不动时你就知道先动哪里。

**训练不稳的绝大多数原因在归一化与学习率，不在网络结构。** 结构只决定模型能不能表达某个东西；loss 炸掉、概率图漂移、验证集一夜之间崩掉，几乎都出在 BN 的模式、批大小、学习率这几处。先查这三样，再怀疑结构。

## 要点

- [ ] 张量、卷积、步长、填充、感受野：为什么感受野决定了模型能“看到”多大的缺陷
- [ ] 池化与下采样、BatchNorm、残差连接：各自的真实作用
- [ ] 损失函数：分类交叉熵、回归 L1、分割 Dice/Focal，各自对应什么任务
- [ ] 优化器与学习率：SGD/Adam/AdamW、warmup、余弦退火，小数据集上的实际建议
- [ ] 过拟合的三种表现与对策：数据不够、增强不当、模型过大
- [ ] 训练循环模板：数据加载、混合精度、checkpoint、日志
- [ ] 怎么读 loss 曲线：训练降验证不降、两者都不降、两者剧烈震荡分别说明什么
- [ ] 不要做的事：在缺陷集上调超参到小数点后两位

### 要点 1 · 张量、卷积、步长、填充、感受野：为什么感受野决定了模型能“看到”多大的缺陷

张量（tensor）是带轴名的数组。图像批次是 `(N, C, H, W)`，四个轴依次是样本、通道、高、宽；特征图也是这四个轴，只是 H、W 变小、C 变大。一次 3×3 卷积把 `(N, C, H, W)` 变成 `(N, C', H', W')`，其中 `H' = (H + 2p - k) / s + 1`，k 是核宽、p 是填充、s 是步长。取 k=3、p=1、s=1，尺寸不变；取 s=2，尺寸减半。这就是“下采样”的全部来源。

感受野（receptive field）是输出特征图上一个格子对应原图多大的区域。它有两个递推量：输出步长 j 和感受野 r，每过一层 `r ← r + (k - 1) · j`，然后 `j ← j · s`。跑一遍就明白了：

```python
def walk(layers):
    """layers = [(kernel, stride), ...] 按前向顺序；返回每一层之后的（步长, 理论感受野）。"""
    r, j = 1, 1
    for k, s in layers:
        r, j = r + (k - 1) * j, j * s
        yield j, r

stage = [(3, 2), (3, 1)]                 # 一级：两个 3x3，先步长 2
for i, (j, r) in enumerate(walk(stage * 3), 1):
    print(f"layer {i:>2}  stride={j:>2}  rf={r:>3}")
```

在我这台机器上跑出来的最后一行是 `layer 6  stride= 8  rf= 43`（实测，命令就是上面这段）。三级下采样之后，一个特征格子对应原图 8 px，感受野 43 px。继续下采样到五级，感受野 187 px、步长 32 px。

| 下采样级数 | 输出步长 | 理论感受野 | 39 px 的缺陷在特征图上占几格 |
|---|---|---|---|
| 2 | 4 | 11 | 9.8 |
| 3 | 8 | 43 | 4.9 |
| 4 | 16 | 91 | 2.4 |
| 5 | 32 | 187 | 1.2 |

现在回答那个问题：缺陷框中位 48×39 px{R2}，四级下采样（步长 16 px）的模型能可靠检出吗？不能，两个理由都能量化。一是格子数：39 px 只摊到 2.4 个格子，缺陷最多落在两三个格子里，每个格子的输入有一半来自帘线背景；定位的量化误差还有 ±8 px。二是理论感受野 91 px 是最乐观的估计，中心像素的权重远高于边缘，经验上真正起作用的那一圈只有理论值的三分之一左右（判断，来自我在自己数据上的观察），折下来约 30 px，仍小于缺陷短边。要检出 39 px 的东西，步长不要超过短边的四分之一，约 10 px，也就是三级下采样；感受野同时要覆盖两倍短边，接近 80 px。这两个条件一起，把你锁在“三级下采样加更深的核堆叠”这个区间里，而这也正是第 19 章讲小目标检测的起点。

先把两笔账手算出来，再说判据：一笔是参数量，一笔是形状。

**参数量这笔账。** 一个 3×3 卷积、64 个输入通道、128 个输出通道，权重有多少个？3×3×64×128 + 128 = 73,728 + 128 = 73,856（算术，最后加 128 是偏置）。换成 1×1 核：1×1×64×128 + 128 = 8,192 + 128 = 8,320（算术），只有前者的九分之一（算术，73,856 ÷ 8,320 ≈ 8.9）。差的这八倍全在空间维：3×3 的核每个输入输出通道对要算 9 个位置，1×1 只算 1 个。所以显存不够时先减通道、后减核。

**形状链这笔账。** 输入 2000×2000，四次 stride 2 逐层折半：2000 ÷ 2 = 1000，1000 ÷ 2 = 500，500 ÷ 2 = 250，250 ÷ 2 = 125（算术，逐层）。特征图边长剩 125。中位缺陷 48×39 px 落到这张 /16 图上：48 ÷ 16 = 3，39 ÷ 16 = 2.44（算术），也就是横 3 格、竖不到 2.5 格，写作 3×2 格。这就是「我的缺陷经过这个网络后还剩几个像素」的完整答案——不是 48 个像素，是三个格子的宽度。短边若只有 16 px，在这张图上就只剩 1 格，模型基本看不见它。

<svg viewBox="0 0 820 352" width="100%" role="img" aria-label=" 同一个 48 px 缺陷在四层特征图上的大小 " xmlns="http://www.w3.org/2000/svg">
<text x="20" y="75" font-size="13" fill="currentColor">原图 2000 px</text>
<text x="20" y="91" font-size="11" fill="currentColor" fill-opacity="0.6">缺陷 48 px</text>
<rect x="150" y="64" width="576" height="24" fill="currentColor" fill-opacity="0.22"/>
<rect x="150" y="64" width="576" height="24" fill="none" stroke="currentColor" stroke-opacity="0.6"/>
<line x1="162" y1="64" x2="162" y2="88" stroke="currentColor" stroke-opacity="0.30"/>
<line x1="174" y1="64" x2="174" y2="88" stroke="currentColor" stroke-opacity="0.30"/>
<line x1="186" y1="64" x2="186" y2="88" stroke="currentColor" stroke-opacity="0.30"/>
<line x1="198" y1="64" x2="198" y2="88" stroke="currentColor" stroke-opacity="0.30"/>
<line x1="210" y1="64" x2="210" y2="88" stroke="currentColor" stroke-opacity="0.30"/>
<line x1="222" y1="64" x2="222" y2="88" stroke="currentColor" stroke-opacity="0.30"/>
<line x1="234" y1="64" x2="234" y2="88" stroke="currentColor" stroke-opacity="0.30"/>
<line x1="246" y1="64" x2="246" y2="88" stroke="currentColor" stroke-opacity="0.30"/>
<line x1="258" y1="64" x2="258" y2="88" stroke="currentColor" stroke-opacity="0.30"/>
<line x1="270" y1="64" x2="270" y2="88" stroke="currentColor" stroke-opacity="0.30"/>
<line x1="282" y1="64" x2="282" y2="88" stroke="currentColor" stroke-opacity="0.30"/>
<line x1="294" y1="64" x2="294" y2="88" stroke="currentColor" stroke-opacity="0.30"/>
<line x1="306" y1="64" x2="306" y2="88" stroke="currentColor" stroke-opacity="0.30"/>
<line x1="318" y1="64" x2="318" y2="88" stroke="currentColor" stroke-opacity="0.30"/>
<line x1="330" y1="64" x2="330" y2="88" stroke="currentColor" stroke-opacity="0.30"/>
<line x1="342" y1="64" x2="342" y2="88" stroke="currentColor" stroke-opacity="0.30"/>
<line x1="354" y1="64" x2="354" y2="88" stroke="currentColor" stroke-opacity="0.30"/>
<line x1="366" y1="64" x2="366" y2="88" stroke="currentColor" stroke-opacity="0.30"/>
<line x1="378" y1="64" x2="378" y2="88" stroke="currentColor" stroke-opacity="0.30"/>
<line x1="390" y1="64" x2="390" y2="88" stroke="currentColor" stroke-opacity="0.30"/>
<line x1="402" y1="64" x2="402" y2="88" stroke="currentColor" stroke-opacity="0.30"/>
<line x1="414" y1="64" x2="414" y2="88" stroke="currentColor" stroke-opacity="0.30"/>
<line x1="426" y1="64" x2="426" y2="88" stroke="currentColor" stroke-opacity="0.30"/>
<line x1="438" y1="64" x2="438" y2="88" stroke="currentColor" stroke-opacity="0.30"/>
<line x1="450" y1="64" x2="450" y2="88" stroke="currentColor" stroke-opacity="0.30"/>
<line x1="462" y1="64" x2="462" y2="88" stroke="currentColor" stroke-opacity="0.30"/>
<line x1="474" y1="64" x2="474" y2="88" stroke="currentColor" stroke-opacity="0.30"/>
<line x1="486" y1="64" x2="486" y2="88" stroke="currentColor" stroke-opacity="0.30"/>
<line x1="498" y1="64" x2="498" y2="88" stroke="currentColor" stroke-opacity="0.30"/>
<line x1="510" y1="64" x2="510" y2="88" stroke="currentColor" stroke-opacity="0.30"/>
<line x1="522" y1="64" x2="522" y2="88" stroke="currentColor" stroke-opacity="0.30"/>
<line x1="534" y1="64" x2="534" y2="88" stroke="currentColor" stroke-opacity="0.30"/>
<line x1="546" y1="64" x2="546" y2="88" stroke="currentColor" stroke-opacity="0.30"/>
<line x1="558" y1="64" x2="558" y2="88" stroke="currentColor" stroke-opacity="0.30"/>
<line x1="570" y1="64" x2="570" y2="88" stroke="currentColor" stroke-opacity="0.30"/>
<line x1="582" y1="64" x2="582" y2="88" stroke="currentColor" stroke-opacity="0.30"/>
<line x1="594" y1="64" x2="594" y2="88" stroke="currentColor" stroke-opacity="0.30"/>
<line x1="606" y1="64" x2="606" y2="88" stroke="currentColor" stroke-opacity="0.30"/>
<line x1="618" y1="64" x2="618" y2="88" stroke="currentColor" stroke-opacity="0.30"/>
<line x1="630" y1="64" x2="630" y2="88" stroke="currentColor" stroke-opacity="0.30"/>
<line x1="642" y1="64" x2="642" y2="88" stroke="currentColor" stroke-opacity="0.30"/>
<line x1="654" y1="64" x2="654" y2="88" stroke="currentColor" stroke-opacity="0.30"/>
<line x1="666" y1="64" x2="666" y2="88" stroke="currentColor" stroke-opacity="0.30"/>
<line x1="678" y1="64" x2="678" y2="88" stroke="currentColor" stroke-opacity="0.30"/>
<line x1="690" y1="64" x2="690" y2="88" stroke="currentColor" stroke-opacity="0.30"/>
<line x1="702" y1="64" x2="702" y2="88" stroke="currentColor" stroke-opacity="0.30"/>
<line x1="714" y1="64" x2="714" y2="88" stroke="currentColor" stroke-opacity="0.30"/>
<line x1="150" y1="76" x2="726" y2="76" stroke="currentColor" stroke-opacity="0.30"/>
<text x="740" y="81" font-size="13" fill="currentColor">剩 48 格</text>
<text x="20" y="151" font-size="13" fill="currentColor">÷4 → 500 px</text>
<text x="20" y="167" font-size="11" fill="currentColor" fill-opacity="0.6">缺陷 12 px</text>
<rect x="150" y="140" width="144" height="24" fill="currentColor" fill-opacity="0.22"/>
<rect x="150" y="140" width="144" height="24" fill="none" stroke="currentColor" stroke-opacity="0.6"/>
<line x1="162" y1="140" x2="162" y2="164" stroke="currentColor" stroke-opacity="0.30"/>
<line x1="174" y1="140" x2="174" y2="164" stroke="currentColor" stroke-opacity="0.30"/>
<line x1="186" y1="140" x2="186" y2="164" stroke="currentColor" stroke-opacity="0.30"/>
<line x1="198" y1="140" x2="198" y2="164" stroke="currentColor" stroke-opacity="0.30"/>
<line x1="210" y1="140" x2="210" y2="164" stroke="currentColor" stroke-opacity="0.30"/>
<line x1="222" y1="140" x2="222" y2="164" stroke="currentColor" stroke-opacity="0.30"/>
<line x1="234" y1="140" x2="234" y2="164" stroke="currentColor" stroke-opacity="0.30"/>
<line x1="246" y1="140" x2="246" y2="164" stroke="currentColor" stroke-opacity="0.30"/>
<line x1="258" y1="140" x2="258" y2="164" stroke="currentColor" stroke-opacity="0.30"/>
<line x1="270" y1="140" x2="270" y2="164" stroke="currentColor" stroke-opacity="0.30"/>
<line x1="282" y1="140" x2="282" y2="164" stroke="currentColor" stroke-opacity="0.30"/>
<line x1="150" y1="152" x2="294" y2="152" stroke="currentColor" stroke-opacity="0.30"/>
<text x="308" y="157" font-size="13" fill="currentColor">剩 12 格</text>
<text x="20" y="227" font-size="13" fill="currentColor">÷8 → 250 px</text>
<text x="20" y="243" font-size="11" fill="currentColor" fill-opacity="0.6">缺陷 6 px</text>
<rect x="150" y="216" width="72" height="24" fill="currentColor" fill-opacity="0.22"/>
<rect x="150" y="216" width="72" height="24" fill="none" stroke="currentColor" stroke-opacity="0.6"/>
<line x1="162" y1="216" x2="162" y2="240" stroke="currentColor" stroke-opacity="0.30"/>
<line x1="174" y1="216" x2="174" y2="240" stroke="currentColor" stroke-opacity="0.30"/>
<line x1="186" y1="216" x2="186" y2="240" stroke="currentColor" stroke-opacity="0.30"/>
<line x1="198" y1="216" x2="198" y2="240" stroke="currentColor" stroke-opacity="0.30"/>
<line x1="210" y1="216" x2="210" y2="240" stroke="currentColor" stroke-opacity="0.30"/>
<line x1="150" y1="228" x2="222" y2="228" stroke="currentColor" stroke-opacity="0.30"/>
<text x="236" y="233" font-size="13" fill="currentColor">剩 6 格</text>
<text x="20" y="303" font-size="13" fill="currentColor">÷16 → 125 px</text>
<text x="20" y="319" font-size="11" fill="currentColor" fill-opacity="0.6">缺陷 3 px</text>
<rect x="150" y="292" width="36" height="24" fill="currentColor" fill-opacity="0.22"/>
<rect x="150" y="292" width="36" height="24" fill="none" stroke="currentColor" stroke-opacity="0.6"/>
<line x1="162" y1="292" x2="162" y2="316" stroke="currentColor" stroke-opacity="0.30"/>
<line x1="174" y1="292" x2="174" y2="316" stroke="currentColor" stroke-opacity="0.30"/>
<line x1="150" y1="304" x2="186" y2="304" stroke="currentColor" stroke-opacity="0.30"/>
<text x="200" y="309" font-size="13" fill="currentColor">剩 3 格</text>
<text x="20" y="340" font-size="11" fill="currentColor" fill-opacity="0.6">一格 = 特征图上的一个像素；条带宽度就是缺陷宽度，不是整幅图。</text>
</svg>

图 18-1 · 同一个 48 px 缺陷在四层特征图上的大小。原图上它占 48 个像素；四次折半后特征图边长 125，它只剩 3 格宽、约 2 格高——右边那个「格」就是特征图的分辨率，不是原图像素。

**感受野那张表。** 把章首的递推用在一个三层的小例子上：每层都是 3×3 核、步长 2。从 r = 1、j = 1 出发，第一层 r = 1 + (3 − 1)×1 = 3、j = 2；第二层 r = 3 + 2×2 = 7、j = 4；第三层 r = 7 + 2×4 = 15、j = 8（算术）。

| 层 | 步长 j | 感受野 r |
|---|---|---|
| 输入 | 1 | 1 |
| 第 1 层 | 2 | 3 |
| 第 2 层 | 4 | 7 |
| 第 3 层 | 8 | 15 |

注意这个例子和前面 `walk` 的差别：那边每级堆了两个 3×3（先步长 2 再步长 1），所以三级给 r = 43；这里每级只放一个卷积，三级给 r = 15。层数一样，感受野差近三倍——所以「下采样几级」和「感受野多大」是两个独立的数，不能互相代替。

判据不是 r 的绝对值，是 r 与缺陷尺寸的比。三层之后 r = 15 px，对 39 px 的短边只有 0.38 倍（算术，15 ÷ 39），模型的一个输出格看不到缺陷全貌；要到 r 约等于两倍短边（约 80 px），得再堆到五级，可步长也涨到 32 px，格子又太粗。r 太小看不见整体，j 太大定位不准，两个比要一起看——这是把「能不能看见」变成一个可以算的问题的全部。

### 要点 2 · 池化与下采样、BatchNorm、残差连接：各自的真实作用

池化（pooling）最常被解释成“降维”，这个解释没有指导意义。它真正的三个作用是：把计算量按面积压下去、给下一层等效地放大感受野、换来一点平移容差——2×2 最大池化后，原图上 1 px 的位移在特征图上只值半格。代价同样具体：最大池化只保留窗口内最大的响应，弱信号在它旁边有强信号时会被吃掉。这就是为什么在要检弱对比缺陷时，把 maxpool 换成步长 2 的卷积（stride convolution，可学习）常常立刻见效，而换更深的网络没效果。

批归一化（BatchNorm）在训练时用当前批的均值方差，推理时用训练期累积的滑动平均。这句话有两个工程后果。批小于 8 时，批统计的噪声大到让损失抖动，此时换 GroupNorm 或把批加到 16 更省事。更要紧的是：推理时它用的是训练集的灰度分布。你的训练图来自某台机器的某个窗宽窗位，测试图的灰度整体偏移 10% 时，BN 的归一化会把偏移放大成特征偏移——这是工业场景最常见的一种“训练好好的，上线就崩”。本书的做法是把归一化常数钉死在图像统计上（第 9 章的平场校正与窗宽窗位），而不是交给 BN 去学。

这不是假想的风险，本书 Lab 11 的复盘里记着一次真事。同一份权重，只把推理代码里的 `model.eval()` 漏掉，BN 就退回训练模式：它不再用训练期累积的 running 统计，而是用当前这张图（推理时 batch = 1）的均值方差归一化，还顺手把 running 统计改写掉。实测下来，验证集概率均值从 0.0027 抬到 0.0322，涨了近 12 倍（算术，0.0322 ÷ 0.0027 ≈ 11.9）；概率大于 0.5 的像素占比从 0.26% 升到 2.95%，过杀率冲到 100%；跑完一次验证前向，某一层 BN 的 running_var 均值从 0.002922 变成 0.001221，被改掉近六成（算术，1 − 0.001221 ÷ 0.002922 ≈ 0.58）。两句话的结论：BN 的行为依赖训练/推理模式，`model.eval()` 不是可选项；batch 很小时（推理单张就是 batch 1），批统计量根本不可用。

残差连接（residual connection）解决的是梯度能不能传到底层。它在本书场景里还有一个更实际的作用：让 30 层以上的网络在两千张图上仍然训得动。没有残差，深网在小数据上连训练损失都降不下去，你会误判成“任务太难”。判断方法很简单——看训练集损失，如果训练损失停在 0.3 不动，先怀疑优化而不是泛化。

**常见错法：把 BN 当成一个可以随便加的层。** 在 batch 只有 4–8 的检测或分割任务里加 BN，你会看到 loss 抖、验证指标忽高忽低；正确做法是换 GroupNorm，或把 batch 加到 16 以上。另一个错法是在推理脚本里忘了切 `eval()`，上面那组数字就是代价。还有人在小数据上把 BN 的 `momentum` 调到 0.001 想「稳一点」，结果 running 统计追不上真实分布，等于没归一化。

### 要点 3 · 损失函数：分类交叉熵、回归 L1、分割 Dice/Focal，各自对应什么任务

损失函数只回答一个问题：模型在为什么样的错误付代价。选错了，模型会精确地优化一个你不关心的目标。

| 任务 | 输出 | 常用损失 | 什么时候必须换 |
|---|---|---|---|
| 整图分类（这个 tile 有缺陷吗） | 2 类概率 | 交叉熵（CE） | 正样本低于 5% 时加类别权重或换 Focal |
| 多类缺陷分类 | C 类概率 | 交叉熵 | 类间极不平衡（1 比 50）时按类加权 |
| 框回归 | 4 个数 | L1 或 smooth L1 | 小框定位要求高时换 IoU 类损失 |
| 像素分割 | 每像素概率 | BCE 加 Dice，各一半 | 前景低于 1% 时单用 BCE 会学成全零 |
| 异常检测 | 没有损失 | 只有距离 | 记住它不属于监督学习 |

分割那一行值得展开。二值交叉熵（BCE）对每个像素独立计分，前景占 1% 时，把全部像素判成背景就能拿到 0.99 的损失值——数字好看，模型什么都没学。Dice 的分母是预测与标注的面积之和，天然按目标大小归一，前景再小也不会被背景淹没。两者各占一半是实践中的稳妥起点，因为 BCE 提供稳定的逐像素梯度，Dice 提供对面积比例的敏感。

框回归那一行也有个坑：L1 损失对 48 px 见方的框差 4 px 只算 8% 的误差，对 12 px 的小框差 4 px 就是 33%，而损失函数对两者一视同仁。小目标定位要求高时，把损失换成 IoU 类的（GIoU、CIoU），它按重叠比例计分，小框的偏移自然被放大。

反例值得记住：一个只有 5 个缺陷样本的分割任务，有人在 2000 个 tile 上直接用 BCE 训了 20 个 epoch，报告“loss 降到 0.008”。这个 0.008 的含义是模型学会了输出全零，因为背景占 99.2%。这不是模型好坏的问题，是损失函数选错了的问题——你会因此得出“数据不够”的错误结论，然后去买更多标注。

### 要点 4 · 优化器与学习率：SGD/Adam/AdamW、warmup、余弦退火，小数据集上的实际建议

三个优化器的差别可以压成一句话：SGD 加动量对每个参数用同一个步长，Adam 按每个参数的历史梯度自适应缩放步长，AdamW 在此基础上把权重衰减从梯度里拿出来单独做。小数据集上我建议直接用 AdamW，理由不是它更先进，是它对学习率的容忍区间更宽——你只有两千张图，没有预算去扫学习率。

一组能直接抄的起点：AdamW，学习率 3e-4，权重衰减 0.01，批 16，训练 40 个 epoch，前 3 个 epoch 线性 warmup，之后余弦退火到 1e-6。从预训练权重微调时学习率降到 3e-5。这些数不是最优，是在“两百到两千张图”这个量级上不容易翻车的值。

warmup 为什么必要：训练前几百步，批统计还没稳、梯度方向还很乱，用满学习率会把权重推进一个坏区域，之后再怎么退火也回不来。余弦退火的作用是让训练末期步长足够小，权重能落到一个平坦的极小值附近——平坦的极小值对测试集的灰度偏移更宽容，这一点在换规格时比在验证集上更明显。

批大小和学习率是一对，不能分开调。一条经验规则叫线性缩放：批大小翻倍，学习率也翻倍。理由是批越大，梯度的噪声越小、方向越准，同样的步长可以迈得更大而不越过极小值。它是常识级的经验，不是定理，失效条件也明确：批大到几千以后梯度几乎不再随批增大而变准，再线性放大学习率只会发散。小数据集上更稳的做法是先把批固定在你显存放得下的最大值，再单独扫学习率。

学习率大没大，看前 200 步的 loss 就够。曲线一路向下、偶有小起伏，正常；出现 NaN 或 inf，说明步长已经把权重推到数值边界，立刻降一个数量级；loss 在头 20 步内上下摆动的幅度超过它下降的幅度（比如从 0.7 掉到 0.5 又弹回 0.7），也是太大——这种震荡不会自己收敛，只会把 running 统计带偏。判据是相对摆动，不是绝对值：同样 ±0.05 的抖动，在 0.6 附近是噪声，在 0.06 附近就是发散的前兆。

小数据集上真正该扫的只有三个量，而且每个都有物理含义：输入尺度（模型看到的分辨率）、tile 尺寸（上下文范围）、正负样本比（模型见到的先验）。学习率、权重衰减、dropout 这些放在默认值上，不要动。理由在要点 8。

**常见错法：把学习率当成一个越小越稳的旋钮。** 学习率太小，你会看到 loss 缓慢下降、40 个 epoch 后还没到平台期，然后误判成模型容量不够去加深网络。另一个错法是 batch 改了却不改学习率：批从 16 调到 64，学习率还留在 3e-4，训练会慢四倍；反过来批减半、学习率不减，就容易震荡。这两个错都不报错，只让你多花几天。

### 要点 5 · 过拟合的三种表现与对策：数据不够、增强不当、模型过大

“过拟合”是个被用滥的词。三种病看起来都像过拟合，药完全不同。

| 曲线形态 | 真实原因 | 先做什么 |
|---|---|---|
| 训练损失 0.01，验证 0.15，第 5 个 epoch 后差距持续拉大 | 容量相对样本过大 | 冻结主干、减宽度、加增强 |
| 训练损失停在 0.3 不降 | 欠拟合，或标签有噪声 | 查标签、查输入归一化、加容量、查学习率 |
| 训练损失 ±0.2 剧烈抖 | 批太小、学习率太大、或标注互相矛盾 | 加批、降学习率、抽 20 张图重看标注 |
| 训练降、验证先降后升 | 真过拟合，且验证集可能泄漏 | 早停、加数据、查划分 |

最后一行要拆开说。验证损失先降后升，最常见的解释是过拟合，但在多数轮胎项目里，更常见的是划分泄漏：同一张原图的相邻 tile、同一条胎的不同段、同一卷帘布裁出来的样本，被随机分到了训练和验证两侧。这时验证集不是“没见过的数据”，而是“见过的数据的近亲”，曲线会给出一个漂亮的假象，然后上线崩掉。第 23 章专门处理这件事。

数据不够的对策有明确顺序（判断）：先查标注错误与划分泄漏，这两件事零成本；再去找现有数据（同规格的历史图、其他机台的数据）；然后才考虑增强；最后才是换更小的模型。多数人从最后一步开始，因为它最能带来“我在做事”的感觉。

早停的参数也要写清楚，否则它会变成另一个拍脑袋的旋钮：patience 取 8 到 10 个 epoch，判据用验证召回而不是验证损失，保留的 checkpoint 是“验证召回最高”的那个而不是“最后一个”。这三个选择加起来，能让你在训练跑完之前就知道该不该继续。

增强的物理一致性是这一行的硬约束：水平翻转会把帘线方向从 +20° 变成 −20°，模型学到的角度先验就废了；随机旋转会破坏周向的周期性；亮度整体缩放会破坏你辛苦标定好的灰度阈值。合法的是小幅平移、轻微对比度抖动、加性噪声——它们对应探测器与工装真实会发生的波动。

### 要点 6 · 训练循环模板：数据加载、混合精度、checkpoint、日志

下面这段是能直接用的骨架，依赖 PyTorch。它读一个两列的 `tiles.csv`（`path,label`），这正是第 16 章的切片器应该产出的东西；没有就先手写三行跑通流程。

```python
import csv, torch, torch.nn as nn, torchvision
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import torchvision.transforms as T

class Tiles(Dataset):
    def __init__(self, csv_path, size=512):
        self.rows = [(r["path"], int(r["label"])) for r in csv.DictReader(open(csv_path))]
        self.tf = T.Compose([T.Grayscale(num_output_channels=3), T.Resize((size, size)), T.ToTensor()])
    def __len__(self): return len(self.rows)
    def __getitem__(self, i):
        path, y = self.rows[i]
        return self.tf(Image.open(path)), torch.tensor(y)

def train(csv_train, csv_val, epochs=40, bs=16, lr=3e-4, warm=3):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dl = DataLoader(Tiles(csv_train), batch_size=bs, shuffle=True, num_workers=4, drop_last=True)
    dv = DataLoader(Tiles(csv_val), batch_size=bs)
    model = torchvision.models.resnet18(weights="IMAGENET1K_V1")
    model.fc = nn.Linear(model.fc.in_features, 2)
    model.to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    steps = len(dl) * epochs
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps,
                                                pct_start=warm/epochs, anneal_strategy="cos",
                                                final_div_factor=300)   # 退火终点 1e-6
    amp = dev == "cuda"
    lossf, scaler, best = nn.CrossEntropyLoss(), torch.amp.GradScaler("cuda", enabled=amp), -1.0
    for ep in range(epochs):
        model.train()
        for x, y in dl:
            x, y = x.to(dev), y.to(dev)
            with torch.autocast(dev, dtype=torch.float16, enabled=amp):
                loss = lossf(model(x), y)
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
        model.eval(); tp = n = 0
        with torch.no_grad():
            for x, y in dv:
                pred = model(x.to(dev)).argmax(1).cpu()
                tp += int(((pred == 1) & (y == 1)).sum()); n += int((y == 1).sum())
        rec = tp / max(n, 1)
        print(f"ep {ep:>2}  lr {sched.get_last_lr()[0]:.2e}  val_recall {rec:.3f}")
        if rec > best:                      # 按召回存，不按 loss 存
            best = rec; torch.save(model.state_dict(), "best.pt")

train("data/tiles_train.csv", "data/tiles_val.csv")
```

数据加载上有三个参数值得写进配置：`num_workers` 取 CPU 核数的四分之一，太大反而在 I/O 上互相拖；`drop_last=True` 避免最后一个不满批把批统计拉偏；灰度图必须用 `Grayscale(num_output_channels=3)` 转成三通道复制，而不是三通道读入再取平均，后者的加权系数不同，预训练主干第一层看到的亮度会差几个百分点。只给一个通道也不行：ResNet 的第一层是 3 通道卷积，通道数对不上，第一个批就报维度错。

三处容易漏。第一，checkpoint 按验证集召回存，不按验证 loss 存——第 1 章那条“漏检优先于误报”在这里落地。第二，混合精度只在 GPU 上有意义，CPU 上要关掉，否则慢一倍还不稳。第三，日志必须记 epoch、学习率、验证召回、验证 loss 四列，少了学习率这一列，你事后无法判断某次抖动是不是退火造成的。

混合精度里还有一件必须知道的事：loss scale。fp16 能表示的最小正规数比 fp32 大得多，很多梯度在 fp16 下会直接下溢成 0，训练就白跑。`GradScaler` 的做法是先把 loss 乘一个大系数（初始 65536）再反传，让梯度落进 fp16 能表示的范围，更新前再除回去。你会在日志里看到两种信号：scale 突然减半（说明上一步的梯度出了 inf 或 NaN，这一步被跳过），以及 loss 在某个 batch 突然变成 NaN（scale 已经降到 1 还在溢出，通常是学习率太大或数据里有坏值）。确认方法很土但有效：把 `scaler.get_scale()` 和累计跳过的步数打进日志，正常训练的 scale 应该缓慢上升或稳定，跳过步数应该只占很小一部分；如果一半的步都在跳，先降学习率，不要先怪 AMP。

**常见错法：在 CPU 上开 AMP，或者把 `scaler.step(opt)` 写成 `opt.step()`。** CPU 上 fp16 没有加速硬件，开了只会更慢、更容易数值不稳；绕过 scaler 直接 `opt.step()` 则等于没做反缩放，梯度全是放大过的，一步就把权重推飞。

### 要点 7 · 怎么读 loss 曲线：训练降验证不降、两者都不降、两者剧烈震荡分别说明什么

曲线是唯一能在训练中途告诉你“该不该停”的信号。四种形态对应四种动作：

**训练降、验证不降。** 模型在记训练集。先看差距出现的 epoch：第 2 个 epoch 就分开，样本量或增强有问题；第 20 个 epoch 才分开，正常过拟合，早停即可。

**两者都不降。** 三种可能，按排查成本排序：输入归一化错了（最常见，把 0–255 直接喂给期望 0–1 的预训练主干）、标签错了（顺序错位、类别映射反了）、学习率太小。注意这时训练损失也会停在一个不低的位置，和“过拟合”恰好相反。

**两者剧烈震荡。** 批太小（小于 8）或学习率太大。判别方法：把批翻倍，如果抖动幅度减半，就是批的问题。

**训练降、验证先降后升。** 真过拟合，或者划分泄漏。看一眼验证集里有没有和训练集同源（同一条胎、同一张原图的相邻 tile）的样本，有就先修划分。

把这三种形态写成数，方便对照（以下三组都是构造的教学例子，不是某次实测）。**过拟合**：训练 loss 从 0.35 一路降到 0.05，验证 loss 先从 0.42 降到 0.38、随后回升到 0.45。**欠拟合**：训练和验证都停在 0.6 附近，两条线几乎重合、都不再下降，说明模型连训练集都没学会。**学习率过大**：loss 在 0.5 上下以 ±0.15 的幅度来回摆，既不下降也不发散。三者的区别是趋势，不是绝对值——0.45 的验证 loss 在过拟合里是「回升的终点」，在欠拟合里可能只是「还没开始降」。读曲线先看方向，再看两条线的距离，最后才看具体数字。

曲线的采样密度也有讲究。按 epoch 记一次，一百步以内的抖动会被平均掉，你看到的是趋势；按每 100 步记一次，能看到 warmup 结束那一下的跳变，那是学习率切换的正常现象，不是发散。两种粒度都记不贵，一份 CSV 两列而已。

还有一个跨章通用的判断：当 loss 曲线与逐类召回曲线不一致时，以召回为准。你会遇到这种情况——总损失继续降，但小尺寸那一档的召回在第 20 个 epoch 就见顶了。原因是模型在优化已经学会的大目标，长尾那部分梯度被平均掉了。第 19 章的 Lab 10 会把召回按短边尺寸分档报出来，小档的数字通常明显低于大档，那就是平均损失看不见的那部分。

### 要点 8 · 不要做的事：在缺陷集上调超参到小数点后两位

你有 40 个缺陷样本。一个样本翻转，召回就动 2.5 个百分点（算术：1 ÷ 40）。你扫 30 组超参、挑验证集上最好的那一组，赢下来的 3 个百分点完全可能是噪声。更糟的是这个选择过程本身会污染你的判断：你从此相信这组超参更好，而它只是恰好在这 40 个样本上更好。

四件不该做的事，每件都有替代方案：

**不要在测试集上选模型。** 测试集只用一次。选模型用验证集，验证集的每一次使用都在消耗它（第 25 章讲怎么算这笔账）。

**不要用改阈值代替改模型。** 阈值属于上线参数，它的取值由误报预算决定（第 31 章），不是模型能力的一部分。把阈值调到某个数让验证集好看，等于把未来的误报挪到了看不见的地方。

**不要不记录数据版本就开训。** 三天后你复现不出这个结果，因为切片参数、标注版本、排除掉的坏图都没记。第 17 章给的做法是数据目录加哈希，训练脚本把哈希写进日志第一行。

**不要在 40 个样本上做消融。** 消融需要每个配置都能分辨出差异，40 个样本分辨不出 3 个点。要消融就先攒样本，或者用交叉验证报区间而不是单点。

替代做法很短：固定一组默认超参（要点 4 那组），只扫三个有物理意义的量，每个配置跑三个随机种子，报均值与区间。看起来慢，但它给出的结论能被复现，也能被同事质疑——这比一个漂亮的小数点后两位有用得多。

## 读完后你应该能回答

1. 四级下采样（步长 16 px）的模型，能可靠检出 48×39 px 的缺陷吗？为什么？
2. 验证集 loss 先降后升，你的三个动作是什么？

## 与前后章的关系

第 19 章把这个基础用到检测任务上：感受野与步长那两个数，会变成“tile 尺寸乘以下采样倍数”的三角关系，直接决定小目标能不能被检出来。
