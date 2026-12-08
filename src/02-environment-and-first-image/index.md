# 第 2 章 · 跑通环境，看懂第一张 X 光片

> - **状态**: 已复核 — 冷读挑过 10 处，其中 10 处改动正文
> - **读者起点**: 装过 Python 包，没处理过 16 位灰度大图
> - **读完能做什么**: 能在自己的机器上读入一张轮胎 X 光图，输出直方图、缩略图和分区标注
> - **计划篇幅**: 约 3600 字（计划值，非实测）
> - **本章 Lab**: Lab 1：环境自检 + 一张图的三件产物（直方图 PNG、缩略图、分区标注 JSON）

## 这一章讲什么

这一章只有一个产出：在你自己的机器上，一条命令把一张 X 光图变成三个文件——直方图、缩略图、分区标注。这三个文件是后面三十几章的调试现场。你每次说「模型不准」，都要先回到它们：图本身能不能判、灰度分布对不对、分区边界有没有偏。

难的地方不在代码量，在于默认行为会骗你。库会把 16 位图静默降到 8 位；缩略图会把 48 像素的缺陷压成 6 个像素；一张图不会告诉你像素当量是多少、哪一段是胎圈。你不主动把这些量出来，就只能看着缩略图下判断，而缩略图恰恰是唯一看不见小缺陷的那个视图。

读完这一章，你要能回答两件事：这张图能不能判，以及这条结论是怎么跑出来的、别人能不能重跑一遍。

## 要点

- [ ] 项目骨架：uv 管理、目录约定、配置与代码分离
- [ ] 依赖清单与取舍：numpy / opencv / scikit-image / torch，CPU 也能跑完前四部分
- [ ] 三套公开数据的获取方式与许可
- [ ] 读图的三个坑：位深、方向、通道
- [ ] 一张轮胎 X 光图的分区与检查项
- [ ] 用直方图和分位数判断能不能判
- [ ] 把实验记录成可复现的形式，并跑通 Lab 1

### 要点 1 · 项目骨架：uv 管理、目录约定、配置与代码分离

骨架先于第一行代码，理由不是洁癖。后面每次争「模型为什么不准」，最后都会回到同一个问题——处理前那张图长什么样。只有把原图放在一个谁都不写的地方，这个问题才有答案。

四个目录，四条规矩。`data/raw` 只读，进来之后连改名都不做；`data/interim` 放中间结果，随时可以整目录删掉重建；`data/processed` 是给人看的（8 位、调过窗、画了网格），永远不喂模型，因为它已经被改过一轮；`artifacts` 每次运行新建一个子目录，从不覆盖上一次。最常见的破坏是第三条：有人把调过窗的图存回 raw，两周后没人说得清哪张是原始数据，也没法重跑。

配置与代码分离，落到一个具体形状：一个规格一份 YAML，里面放分区边界、ROI、模板路径、公差、阈值。代码里出现 0.38 这种数字就是 bug——第二个规格上线时你要改代码、发版、回归；放进配置，工艺员改一行就能试。这是第 1 章第四条不变量的落地形式，第 26 章给完整骨架。

环境用 uv 管：`uv init`、`uv add numpy opencv-python-headless Pillow scikit-image`、`uv lock`，`uv.lock` 进 git。换一台机器 `uv sync` 得到同一套版本，这是把「我这能跑」变成「谁都能跑」的最小代价。用 pip 加全钉死的 requirements.txt 同样成立，前提是所有版本都写死。

产物目录这样命名：`artifacts/01-first-look-2026-12-06-3f2a1c/`，日期加 git 短哈希。三个月后有人问「这个结论是哪版代码跑的」，目录名就答了。反过来，把时间戳写进 JSON 内容会让两次运行的产物无法逐字节比较，第 7 节要用到这一点。

骨架合不合格，有个便宜测试：把 `data/raw` 整个换成另一批图，代码一行不改，能不能重跑出结构相同的 artifacts。能，骨架就对了；不能，说明有状态漏在代码里——某个路径写死了、某个中间文件被当成输入了。这个测试在第一个规格上做，比在第十个规格上做便宜一个数量级。

### 要点 2 · 依赖清单与取舍：numpy / opencv / scikit-image / torch，CPU 也能跑完前四部分

四个包各干一件事，别混着用。numpy 管数组与统计，分位数、阈值、掩膜都在这一层；opencv 管读图、几何变换、滤波、形态学，速度最快；scikit-image 补 opencv 没有的算法，比如 measure 里的形状因子、transform 里的极坐标变换、rank 里的局部排序滤波；torch 从第五部分才开始出场。前四部分的所有 Lab 都能在 CPU 上跑完，一台没有显卡的笔记本就够。

装 opencv 要装 headless 版本。`opencv-python` 带 GUI 依赖，在没装图形库的服务器上 import 就报 `libGL.so.1` 找不到；`opencv-python-headless` 去掉 GUI 部分，函数名完全一样，只是不能 `imshow`。本书所有代码都不 `imshow`，图一律写成 PNG 再看——在无头机器上，写文件才是能复现的做法。

内存要算一遍。产线原图 1819×11400{R11} 的 uint16 数组是 1819×11400×2 字节，约 41 MB（算术）；转成 float32 就是 83 MB；一次切片、一次 resize 各留一份拷贝，峰值到 300 MB 很常见。这不是劝你优化，是让你在 16 GB 的机器上别同时开五个进程。

版本钉死比追新重要。opencv 与 scikit-image 的 `resize` 默认插值不同，同一条管线里混用两个库做缩放，结果会差一点；差一点落在阈值附近就是漏检。约定：缩放只用 `cv2`，skimage 只做 `cv2` 没有的算法，两者都要在 README 里写版本号。

读图也有取舍。PIL 对 16 位 TIFF 的处理比 opencv 稳，但 `Image.open` 给的不是数组，要 `np.array` 转一次，还要留意它把你的图报成 `I;16` 还是 `I`；opencv 对 16 位 PNG 直接给 `uint16`，代价是对某些 TIFF 压缩方式不认。约定：X 光原图用 opencv 读，给文档和汇报用的导出图用 PIL 读（它顺手能处理 EXIF）。

不要装全家桶。matplotlib、albumentations、tqdm 都能提高舒服度，但每一个都往 lock 文件里塞一串传递依赖，而版本冲突最后总是落在 numpy 上。前四部分的书里代码只依赖那三个包：直方图用 PIL 画，进度用 print，增强算法自己写十行——这些恰好也是你需要看懂的部分。

torch 什么时候装：第 18 章。在那之前装它，只会让你把时间花在核对 CUDA 版本上。

| 包 | 职责 | 装错或不装的症状 | 什么时候才需要 |
|---|---|---|---|
| numpy | 数组、分位数、阈值、掩膜 | 无（其余三个都依赖它） | 一直 |
| opencv-python-headless | 读写、缩放、滤波、形态学 | 装成带 GUI 的版本，无头服务器 import 报 libGL 缺失 | 一直 |
| scikit-image | 形状因子、极坐标变换、排序滤波 | 少数算法要手写，多花半天 | 第 11 到 13 章 |
| torch | 网络训练与推理 | 前四部分用不到，装了只会纠结 CUDA 版本 | 第 18 章起 |

### 要点 3 · 三套公开数据的获取方式与许可

三套数据分工不同。Zenodo 上那份轮胎数据集是唯一一份真实的轮胎 X 光缺陷数据，1905 张、480×480、四类缺陷、CC BY 4.0，署名即可用{R1}；它是裁好的小块，够你把管线跑通，不够训一个能上线的检测器。GDXray 是 X 光图像本身最好的教材，19407 张，其中铸件 2727 张、焊缝 88 张带 mask，整包 3.5 GB{R4}，适合练平场校正、伪影识别和缺陷分割。KolektorSDD2 是表面缺陷的小样本数据集，356 张有缺陷、2979 张正常，图像约 230×630{R5}，用来练异常检测的评估口径。

许可是红线，不是礼貌。GDXray 的说明写得很直接：仅限研究与教育目的，禁止再分发与商用{R3}。这意味着它不能进你的商业产品、不能放进给客户的交付物、不能出现在投标演示的截图里。把这条写进 README 和数据集清单（附录 C），别靠记忆；换人接手时，记忆会消失，文件还在。

下载之后先做三件小事，每件一分钟：数文件数、打印尺寸分布、把 sha256 记进 README。这三件事抓住过最多的事故，而事故几乎都不是数据坏了，是「你以为下的是 A 类，其实目录名反了」。数完再动手，比训一周再怀疑人生便宜得多。

数据集目录通常是训练、验证、测试三段加类别子目录。别直接用它，先做一次 inventory：把每个文件的路径、尺寸、位深、类别写成一张 CSV。后面所有划分、抽样、指标都从这张 CSV 出发，第 23 章会把它变成数据版本的一部分。没有这张 CSV，你无法回答「测试集里到底有几张带缺陷」。

三套数据各放一个子目录，目录名带来源与下载日期，比如 `data/raw/zenodo-11375446-2026-12-06/`。不要混放，也不要改文件名——别人拿到你的仓库时，靠目录名就能找到原始页面。许可的实操判断只有一条：能进交付物的只有你自己采的数据和带署名的 CC BY 数据；GDXray 只能留在内部机器上做评测。

| 数据集 | 规模 | 能练什么 | 许可红线 |
|---|---|---|---|
| Zenodo 轮胎数据 | 1905 张，480×480，4 类{R1} | 整条管线的端到端验证 | CC BY 4.0，署名即可 |
| GDXray 铸件与焊缝 | 19407 张，铸件 2727，焊缝 88 张带 mask，3.5 GB{R4} | 平场、伪影识别、分割 | 仅研究与教育，禁止再分发与商用{R3} |
| KolektorSDD2 | 356 缺陷 / 2979 正常，约 230×630{R5} | 异常检测的评估口径 | 研究用途，见原页 |

### 要点 4 · 读图的三个坑：位深、方向、通道

第一个坑是位深。`cv2.imread` 默认按彩色 8 位读，一张 16 位灰度图会被压到 0–255，12 位探测器的 4096 级直接变成 256 级，细小的对比度差在这一步就没了。必须写 `cv2.imread(path, cv2.IMREAD_UNCHANGED)`，然后检查 dtype。判据很硬：正确读出的 16 位图 dtype 是 uint16、最大值明显超过 255；如果拿到 uint8 且 max 恰好 255，那不是一张暗图，是 16 位被截断了。

后果比听起来严重。有人用「灰度大于 200 判饱和」写检查，在 8 位图上一片白，在 12 位图上一片黑——因为 12 位的白在 3500 附近，200 只是橡胶的暗部。阈值和位深必须一起写、一起版本化，分开就一定会错位。

第二个坑是方向。JPEG 的方向存在 EXIF 里，OpenCV 从 3.4 起默认按 EXIF 旋转，PIL 默认不转，要用 `ImageOps.exif_transpose`。于是同一张图，`cv2.imread` 给你正的，`Image.open` 给你躺着的；你用 PIL 画框、用 cv2 读像素，标注就和图错开 90 度。X 光原图多是 16 位 PNG 或 TIFF，没有 EXIF；但截图、翻拍、从 PDF 里导出的图会有。

第三个坑是通道。三通道图不要用 `[:, :, 0]` 当灰度——那是 B 通道；四通道 PNG 的第四个是 alpha，切到它你会得到一张几乎全白的图。正确写法是 `cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)`。反例很常见：有人把 BGR 数组当 RGB 存回去，缩略图红蓝互换，然后对着图认真地标了「此处偏红」。

三个坑的共同点是都不报错。代码跑完，文件生成，图能打开，结论是错的。所以第 7 节那三件产物的第一个作用是自证：位深、形状、通道数写进 JSON，下次打开就能对照，而不是靠记性。

位深还有一个更隐蔽的版本：数据是 12 位，却存在 `uint16` 容器里，最大值只有 4095。这时「满量程」不是 65535，按 65535 算动态范围会得出 6% 这种荒谬的结论，图明明正常却被判成曝光不足。Lab 1 的脚本按 dtype 取满量程，是个近似；真实满量程要问设备厂商或看探测器的位深设置（判断：先问，别猜，猜错的表现是整批图被判重拍）。

| 坑 | 症状 | 一行检查 |
|---|---|---|
| 位深 | 16 位被压成 8 位，暗部细节消失 | 打印 dtype 与 max，max 恰为 255 就是读错了 |
| 方向 | 两个库读同一张 JPEG 差 90 度 | 比较 cv2 与 PIL 读出的 shape |
| 通道 | 用 `[:, :, 0]` 当灰度，拿到的是 B 通道 | 打印 ndim，等于 3 就先 cvtColor |

### 要点 5 · 一张轮胎 X 光图的分区与检查项

展开图的行是周向，列是断面：从一侧胎圈出发，经过胎侧、帘布层区、带束层与胎冠，再到另一侧胎圈。五个区、七个带（左右对称），每个带对应固定的检查项。分区的含义就这一句：不是为了切图训练，是为了让每个检查项只在自己那一段里做判断。

默认边界取归一化列坐标：胎圈 0.00–0.10、胎侧 0.10–0.26、帘布层 0.26–0.38、带束层与胎冠 0.38–0.62，另一侧镜像。这些比例是 Lab 1 的默认值，不是行业标准；断面宽和扁平比一变，边界就得重标，标法在本节末尾。

各区检查项与判别类型：胎圈区看反包端高度、钢丝圈散丝、圈间间隙（B 类，量高度和间隙）；胎侧看异物、气泡、压伤（A 类，纹理异常）；帘布层区看帘线角度、密度、断线、搭接（角度与搭接是 B 类，断线是 A 类）；带束层区看层间偏移、等角、边缘折叠、层间气泡（偏移是 B 类，折叠同时破坏纹理与结构）；胎冠看异物、缺胶、花纹区气泡（A 类）。B 类一律靠配准加测量，不要交给检测器去学，这是第 1 章第三条。

为什么分区能省事：不同区的像素统计完全不同。真实图上胎圈区因为钢丝圈厚，中位灰度比带束层区低三成（判断：结构决定的，钢丝的吸收远高于橡胶，第 3 章第 5 条算这笔账）。用你自己的图跑一遍，Lab 1 的 `zones.json` 里就能直接读到这个差。同一个「偏离局部中位数 15%」的阈值，在胎圈区抓的是钢丝，在带束层区抓的才是气泡；一个全局阈值必然在一个区过检、另一个区漏检。注意 `--synthetic` 的替身是反的：本次实测 `bead_upper` 的中位数 40569 高于 `belt_tread` 的 33753，因为它画的是灰度而不是衰减——合成图只能验骨架，不能用来标定分区之间的对比度。

反例是不分区的整幅检测器。带束层角度偏 3°，在 1819×11400{R11} 的图上是几列像素的相位漂移；一个 48×39 像素{R2}的气泡只占整幅面积的 0.009%（算术：1872 ÷ 20,736,600）。检测器在整幅图上看到的是万分之一量级的目标，训练时正负样本比就是万分之一，它学到的最优解是「全判正常」。

边界不要凭感觉画线。取列均值曲线，帘线方向变化处会出现斜率突变，胎圈区起始处有一个台阶；把台阶位置除以图宽，就是这条规格的边界比例。每个规格标一次、存进配置，第二个规格来了只改 YAML。

| 区 | 归一化范围 | 典型检查项 | 判别类型 |
|---|---|---|---|
| 胎圈区 | 0.00–0.10 与 0.90–1.00 | 反包端高度、钢丝圈散丝、圈间间隙 | B 类为主 |
| 胎侧 | 0.10–0.26 与 0.74–0.90 | 异物、气泡、压伤 | A 类 |
| 帘布层区 | 0.26–0.38 与 0.62–0.74 | 帘线角度、密度、断线、搭接 | B 类加 A 类 |
| 带束层区与胎冠 | 0.38–0.62 | 层间偏移、等角、边缘折叠、层间气泡、花纹区缺胶 | B 类加 A 类 |

### 要点 6 · 用直方图和分位数判断能不能判

先说为什么不能凭眼睛。11400 像素高的图在 1440 像素宽的屏幕上是 1 比 8 的缩放，48 像素{R2}的缺陷变成 6 个像素，比一条抗锯齿边缘还细。你在缩略图上看到的「没问题」，等价于「没有大到在缩略图上看得见的问题」——这不是判断，是同义反复。

把这张图按原尺寸摊开，才是「第一张图」真实的样子（图 2-1）：灰度、横向密排的帘线，没有框也没有标注。

![图 2-1 · 一张真实轮胎 X 光片的原样](../figures/02-first-tire-scan.png)

图 2-1 · 轮胎 X 光片原样：灰度、等距横向暗线是帘线，未裁未标。数据：Tyre defect data set（{R1}，上海大学，Zenodo 11375446），CC BY 4.0；原生 480×480。

四个量足够判断：p0.1、p99.9、p50、饱和占比。p0.1 到 p99.9 的跨度除以满量程，是这张图实际用掉的动态范围；跨度低于 30% 说明曝光偏低或平场过期，高于 90% 说明接近削顶；饱和占比超过 0.5% 直接判重拍，因为削顶区里缺陷边界被压平，任何算法都救不回来。p50 用来对照历史：同规格、同机台，p50 的日间漂移应该在一个百分点量级。

分位数还有一个用处：它决定缩略图怎么拉伸。用固定值（比如 0 到 65535）拉伸，图基本是黑的；用 p1 到 p99 拉伸，橡胶与帘线的对比才出得来。这一步就是窗宽窗位。医学影像里由医生手调，工业里必须自动且可复现，否则每人看到的图不一样，讨论就没有共同对象。

直方图整体平移，工程上有四个常见原因：管电压设置被改过（换规格时最常发生）、球管老化导致输出下降、探测器增益随温度漂移、工件厚度或规格变了。第五个原因不在设备上：平场图过期，用三个月前的空场去校正今天的探测器。按这个顺序排查，比先怀疑算法快得多。注意这个列表里没有算法，这是故意的：灰度整体平移时先调阈值，等于把设备问题改写成模型问题，而模型问题会跟着你到下一个规格。

反例是把「看起来正常」写进验收。有人做过一版自动调窗，标准是「质检员看了说可以」，结果三位质检员调出三套参数，同一批图三种灰度，模型在三种输入上训练，离线指标好看，产线上随机失效。判据必须是数：跨度、饱和占比、p50 漂移，三个数进日志，谁看都一样。

| 指标 | 算式 | 越过就停 |
|---|---|---|
| 动态范围 | (p99.9 - p0.1) / 满量程 | 低于 0.30 查曝光与平场 |
| 饱和占比 | 等于满量程的像素数 / 抽样像素数 | 高于 0.005 重拍 |
| 中位灰度漂移 | 同规格历史 p50 的相对变化 | 超过 1% 查设备 |
| 缩略图有效像素 | 缺陷尺寸 × 缩放比 | 小于 8 像素就别在缩略图上判断 |

### 要点 7 · 把实验记录成可复现的形式，并跑通 Lab 1

可复现的最小形式是三条：一条命令、一个输出目录、一份 README。命令写在 README 第一行，任何人复制粘贴就能重跑；输出目录名带日期和 git 短哈希；README 里五件事——命令、输入文件 sha256、库版本、产出文件清单、这次的判定。少一件，三个月后你自己也复现不了。

为什么不用 notebook 做 Lab：不是 notebook 不好，是它的执行顺序不可见。一个跑通的 notebook 和一个看起来一样的 notebook，差别只在于第七个 cell 是不是在改完参数后又跑了一遍。Lab 用脚本加参数，顺序由代码决定，重跑一次就能验证。

库版本必须记，因为分位数、resize、直方图都可能随版本变。三行就够：python、numpy、opencv。记在 README，不记在脑子里。

**Lab 1：环境自检 + 一张图的三件产物**

- 输入：`data/raw` 里任意一张灰度 X 光图；没有就加 `--synthetic`，脚本生成一张 760×2400 的替身（断面厚度、±22° 交叉带束、胎体帘线、两侧胎圈钢丝）。
- 产出：`artifacts/01-first-look/` 下的 `histogram.png`（1024×960，对数计数）、`thumb.png`（长边 1024，按 p1 到 p99 拉伸）、`zones.json`（位深、形状、五个分位数、七段分区统计）。
- 脚本里有两条断言：七段首尾相接、七段覆盖全部列；外加一条约定：输入宽于高时先转置成行等于周向。断言不成立时脚本直接抛异常，不会给你一个看起来对的 JSON。

```python
#!/usr/bin/env python3
"""Lab 1：一张轮胎 X 光图 -> 直方图 PNG、缩略图、分区标注 JSON。

在仓库根执行：
    python3 labs/01-first-look/lab1_first_look.py data/raw/tire.png --out artifacts/01-first-look
    python3 labs/01-first-look/lab1_first_look.py --synthetic --out artifacts/01-first-look
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

# 断面方向（列）自上而下的七个带：key、起止比例、中文名
BANDS = [
    ("bead_upper", 0.00, 0.10, "胎圈区"),
    ("sidewall_upper", 0.10, 0.26, "胎侧"),
    ("carcass_upper", 0.26, 0.38, "帘布层区"),
    ("belt_tread", 0.38, 0.62, "带束层区与胎冠"),
    ("carcass_lower", 0.62, 0.74, "帘布层区"),
    ("sidewall_lower", 0.74, 0.90, "胎侧"),
    ("bead_lower", 0.90, 1.00, "胎圈区"),
]


def load_gray(path: Path) -> np.ndarray:
    """读成二维数组，保留原始位深。彩色图先转灰度并告警，绝不切通道。"""
    raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise SystemExit(f"读不到 {path}：路径错，或格式不被 OpenCV 支持")
    if raw.ndim == 3:
        print(f"warning    输入是 {raw.shape[2]} 通道，已用 BGR2GRAY 转换；不要用 [:,:,0] 当灰度")
        raw = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)
    rows, cols = raw.shape
    if cols > rows:  # 本书约定：行 = 周向（长边），列 = 断面
        raw = raw.T
        print(f"warning    输入宽于高（{cols} > {rows}），已转置成行 = 周向")
    return np.ascontiguousarray(raw)


def levels(a: np.ndarray) -> dict:
    """分位数与饱和占比：判断这张图能不能判，而不是靠眼睛。"""
    step = max(1, a.shape[0] // 2000, a.shape[1] // 2000)
    s = a[::step, ::step].astype(np.float64)
    p00, p01, p50, p99, p999 = np.percentile(s, [0.1, 1, 50, 99, 99.9])
    full = 65535.0 if a.dtype == np.uint16 else 255.0
    sat = float((s >= full).mean())
    span = (p999 - p00) / full
    if sat > 0.005:
        verdict = "饱和占比过高：降 mAs 或缩短曝光后重拍"
    elif span < 0.30:
        verdict = "动态范围不足：查平场是否过期、曝光是否偏低"
    elif span > 0.90:
        verdict = "接近满量程：注意削顶，缺陷边界会被压平"
    else:
        verdict = "可判"
    return {
        "p001": round(float(p00), 2), "p01": round(float(p01), 2), "p50": round(float(p50), 2),
        "p99": round(float(p99), 2), "p999": round(float(p999), 2),
        "full_scale": full, "span_fraction": round(float(span), 4),
        "saturated_fraction": round(sat, 6), "verdict": verdict,
    }


def to8(a: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """按分位数拉伸到 8 位。lo/hi 来自 levels()，所以是确定性的。"""
    scaled = (a.astype(np.float32) - lo) * (255.0 / max(hi - lo, 1e-6))
    return np.clip(scaled, 0, 255).astype(np.uint8)


def stretch_thumbnail(a: np.ndarray, lo: float, hi: float, max_side: int = 1024) -> np.ndarray:
    rows, cols = a.shape
    scale = max_side / max(rows, cols)
    size = (max(1, round(cols * scale)), max(1, round(rows * scale)))
    return cv2.resize(to8(a, lo, hi), size, interpolation=cv2.INTER_AREA)


def zone_rows(a: np.ndarray) -> list[dict]:
    """按列切七个带，每带给中位数与 p5/p95（原始灰度，不做拉伸）。"""
    rows, cols = a.shape
    out, prev = [], 0
    for key, x0, x1, label in BANDS:
        c0, c1 = int(round(x0 * cols)), int(round(x1 * cols))
        block = a[:: max(1, rows // 1500), c0:max(c1, c0 + 1)].astype(np.float64)
        out.append({
            "name": key, "label": label, "x0": x0, "x1": x1, "col0": c0, "col1": c1,
            "median": round(float(np.median(block)), 1),
            "p05": round(float(np.percentile(block, 5)), 1),
            "p95": round(float(np.percentile(block, 95)), 1),
        })
        assert c0 == prev, "分区必须首尾相接"
        prev = c1
    assert prev == cols, "分区必须覆盖整个断面"
    return out


def draw_histogram(img8: np.ndarray, out: Path) -> tuple[int, int]:
    hist = np.bincount(img8.ravel(), minlength=256).astype(np.float64)
    bar = (np.log1p(hist) / np.log1p(hist).max() * 200).astype(np.int32)
    canvas = np.full((240, 256, 3), 255, np.uint8)
    for x in range(256):
        cv2.line(canvas, (x, 235), (x, 235 - int(bar[x])), (60, 60, 60), 1)
    canvas = cv2.resize(canvas, (1024, 960), interpolation=cv2.INTER_NEAREST)
    pil = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil)
    draw.text((12, 12), "log count vs level 0..255 (after percentile stretch)", fill=(0, 0, 0))
    pil.save(out)
    return pil.size


def synthetic(rows: int = 2400, cols: int = 760) -> np.ndarray:
    """没有真实数据时的替身：有断面厚度、带束层交叉帘线、胎体帘线、胎圈钢丝。"""
    rng = np.random.default_rng(0)
    y = np.arange(rows, dtype=np.float64)[:, None]
    x = np.arange(cols, dtype=np.float64)[None, :]
    img = np.full((rows, cols), 62000.0)
    img -= 13000.0 + 12000.0 * np.exp(-((x - cols / 2) ** 2) / (2 * (cols * 0.34) ** 2))
    img -= 3000.0 * np.sin(2 * np.pi * y / 900.0)
    belt = np.abs(x - cols / 2) < cols * 0.22
    for ang in (22.0, -22.0):
        phase = 2 * np.pi * (y + np.tan(np.deg2rad(ang)) * x) / 17.0
        img -= 15000.0 * (0.5 + 0.5 * np.cos(phase)) ** 8 * belt
    carcass = (np.abs(x - cols / 2) > cols * 0.30) & (np.abs(x - cols / 2) < cols * 0.44)
    img -= 7000.0 * (0.5 + 0.5 * np.cos(2 * np.pi * x / 9.0)) ** 6 * carcass
    bead = (x < cols * 0.10) | (x > cols * 0.90)
    img -= 22000.0 * (0.5 + 0.5 * np.cos(2 * np.pi * x / 26.0)) ** 4 * bead
    img += rng.normal(0, 200, (rows, cols))
    return np.clip(img, 0, 65535).astype(np.uint16)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("image", nargs="?", help="输入图；配合 --synthetic 时可省略")
    ap.add_argument("--synthetic", action="store_true", help="生成一张合成图当输入")
    ap.add_argument("--out", default="artifacts/01-first-look", help="输出目录")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    if args.synthetic:
        gray, src, sha = synthetic(), "synthetic", ""
    else:
        if not args.image:
            raise SystemExit("给一张图，或加 --synthetic")
        p = Path(args.image)
        gray, src, sha = load_gray(p), str(p), hashlib.sha256(p.read_bytes()).hexdigest()

    lv = levels(gray)
    thumb = stretch_thumbnail(gray, lv["p01"], lv["p99"])
    cv2.imwrite(str(out / "thumb.png"), thumb)
    hist_size = draw_histogram(to8(gray, lv["p01"], lv["p99"]), out / "histogram.png")
    zones = zone_rows(gray)

    report = {
        "input": {"source": src, "sha256": sha, "dtype": str(gray.dtype),
                  "shape": list(gray.shape), "axes": {"rows": "周向", "cols": "断面"}},
        "levels": lv, "zones": zones,
    }
    (out / "zones.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print(f"input      {src}  {gray.shape[1]} x {gray.shape[0]}  {gray.dtype}  rows=周向 cols=断面")
    print(f"levels     p0.1={lv['p001']}  p50={lv['p50']}  p99.9={lv['p999']}  "
          f"span={lv['span_fraction']:.2f}  sat={lv['saturated_fraction']:.4f}")
    print(f"verdict    {lv['verdict']}")
    print(f"zones      {len(zones)} 段  {zones[0]['col0']}..{zones[-1]['col1']} 列  "
          f"belt_med={zones[3]['median']}")
    print(f"wrote      {out}/histogram.png  {hist_size[0]}x{hist_size[1]}")
    print(f"wrote      {out}/thumb.png  {thumb.shape[1]}x{thumb.shape[0]}")
    print(f"wrote      {out}/zones.json  {(out / 'zones.json').stat().st_size} B")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

**期望输出**（实测，合成图 760×2400，opencv 5.1.0 + numpy 2.5.4；本次复核重跑，逐字相同）：

```text
input      synthetic  760 x 2400  uint16  rows=周向 cols=断面
levels     p0.1=7272.0  p50=37640.0  p99.9=47526.0  span=0.61  sat=0.0000
verdict    可判
zones      7 段  0..760 列  belt_med=33753.0
wrote      artifacts/01-first-look/histogram.png  1024x960
wrote      artifacts/01-first-look/thumb.png  324x1024
wrote      artifacts/01-first-look/zones.json  1941 B
```

你会看到的缩略图：两侧靠近边缘各有一组竖直的暗带（胎圈钢丝），中间偏亮的竖条带是胎侧，中央是交叉的斜向网格（±22° 带束层），网格两侧的等距细竖线是近 90° 的胎体帘线。这张图不该有细节噪声——有就说明拉伸区间取错了。

**验证命令**：

```bash
python3 -c "import json;d=json.load(open('artifacts/01-first-look/zones.json'));z=d['zones'];assert len(z)==7 and z[0]['col0']==0 and z[-1]['col1']==d['input']['shape'][1];print('lab1 ok',d['input']['shape'],d['levels']['verdict'])"
```

通过标准：打印 `lab1 ok [2400, 760] 可判`；连跑两次，`zones.json` 的 sha256 相同（实测两次相同，说明没有任何时间戳或随机种子漏进产物）；`thumb.png` 长边正好 1024。

**没下载数据怎么办**：什么都不用下，`--synthetic` 就是为这种情况写的。合成图不是真实图像，不能用来调缺陷阈值，但它能验证位深、通道、方向、分区骨架这四件事，也就是 Lab 1 要验的全部。若你已经下了 Zenodo 那份 480×480 的小图，直接把它喂进去：图是正方形，不会触发转置，脚本能完整跑完；但它是裁好的缺陷小块，七个带在它上面没有物理意义，这次运行只证明管线通，`verdict` 不要当成这张图能不能判的结论。

## 读完后你应该能回答

1. 为什么大图必须先看分位数再看图，而不是直接 `imshow`？
2. 同一台设备不同日期拍的图直方图整体平移，最可能的三个原因是什么？

## 与前后章的关系

这一章只把地基铺到「一张图能变成三个文件」。第 3 章补第一层的功课：轮胎里到底有什么。因为分区边界和检查项都来自结构，不来自图像。后面的 Lab 2 到 Lab 4 都跑在这个骨架上，每次只加一段代码。
