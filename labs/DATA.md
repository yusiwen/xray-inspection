# 数据溯源

每份下载下来的数据都要有这三样，缺一样三个月后就说不清它从哪来：**来源 URL、获取日期、内容哈希**。哈希比 URL 重要，URL 会失效，`sha256` 不会。

`data/` 整个目录不进版本库（见 `.gitignore`），这里只记“怎么拿到它、拿到的是哪一份”。

## 轮胎 X 光缺陷（Lab 10 用）

| 项 | 值 |
|---|---|
| 来源 | `https://zenodo.org/api/records/11381120/files/tire_defects_datasets.7z/content` |
| 落地页 | `https://zenodo.org/records/11375446`（Zenodo 11375446，v2，2024-05-29） |
| 原始出处 | 上海大学网络控制中心；上游为百度 AI Studio 数据集 215731 |
| 获取日期 | 2026-12-06 |
| 字节数 | 57,280,630 |
| sha256 | `c7c4cadcfb38a75430c6f33708c0404fa701771da2d914c2b4d00f3d8d85af3b` |
| 许可 | CC BY 4.0（允许商用，需署名） |
| 解包到 | `data/interim/{train,valid,test}/{images,labels}/` |

解包后的实测形状：1905 张 JPG，标注为 YOLO 格式的 `class cx cy w h`（归一化），**每图 1 个框**，4 类。train 的类别分布是 606 / 235 / 162 / 139（类 0–3）。

Zenodo 记录写的是 480×480，**实测不是**：1142 张训练图里 745 张是 256×256、397 张是 480×480。训练脚本统一缩放到 480，报告里所有 px 都是 480 空间的口径。

两个会咬人的地方，加载数据时必须处理：

1. **孤立标注**：`train` 有 3 张图没有 label（实际只有 1139 个框），`valid` 与 `test` 各有 383 个 txt 而图只有 382 / 381 张。按文件名对齐时两个方向都会掉数据，直接 `zip()` 两个目录会静默错位。
2. **类别分布巧合**：valid 与 test 的类别分布完全相同（203 / 54 / 79 / 47），文件名却零重叠。不是泄漏，但也说明这两个 split 很可能是按同一比例切出来的——不要拿“valid 和 test 指标接近”当成泛化好的证据。

## KolektorSDD2（Lab 11 用）

| 项 | 值 |
|---|---|
| 来源 | `https://data.vicos.si/datasets/KSDD/KolektorSDD2.zip`（`https://go.vicos.si/kolektorsdd2` 301 到这里） |
| 落地页 | `https://www.vicos.si/resources/kolektorsdd2/` |
| 获取日期 | 2026-12-06 |
| 字节数 | 853,126,555（`Content-Length` 实测） |
| sha256 | `edcdb486809b24f1d17b785e30c52fafc5999554dd5fe18ddf77b61ceb6f36a8` |
| 许可 | 研究用途（见原页条款）；本书只用它做方法验证，不用于交付 |
| 解包到 | `data/interim/ksdd2/` |

形状：356 张有缺陷（带像素级 mask）、2979 张正常。论文与二手资料写 230×630，**实测高 597–665、宽 184–241 px**（竖幅，不是横幅）。

## 未采用的公开数据

GDXray、MVTec AD、Severus 等见[附录 C](../src/appendix/datasets.md)。选择用上面两份而不是 GDXray 的理由：同主题（真轮胎）、标注现成、许可允许商用；GDXray 只允许研究与教育用途，作为“可选第二数据集”保留在正文里。

## RIAWELC（焊缝 X 光，跨域对照用）

| 项 | 值 |
|---|---|
| 来源 | `https://raw.githubusercontent.com/stefyste/RIAWELC/master/Dataset_partitioned/RIAWELC_dataset.partNN.rar`（19 卷，每卷 26,214,400 字节） |
| 落地页 | `https://github.com/stefyste/RIAWELC` |
| 获取日期 | 2026-12-06 |
| 总量 | 483 MB（19 卷） |
| 清单哈希 | 待解包后按「文件名 + 字节数」排序再哈希（多卷 RAR 单卷哈希没有意义） |
| 许可 | 作者声明 freely released，使用时需引 ICMECE 2022 与 Manufacturing Letters 两篇论文 |
| 解包到 | `data/interim/riawelc/` |

形状：24,407 张 224×224 8-bit PNG，4 类：LP（lack of penetration）、PO（porosity）、CR（cracks）、ND（无缺陷）。

解包注意：本机 p7zip 23.01 解这套 RAR5 时对 23130 个成员报 `Unsupported Method`，解出来全是 0 字节文件（文件数对、大小不对，最容易骗过人）。换 `unrar 7.00` 后 24,407 张全部正常，510 MB。**校验方式不是数文件个数，是数“大于 1 KB 的文件个数”。**

目录名是意大利语：`DB - Copy/{training,validation,testing}/{Difetto1,Difetto2,Difetto4,NoDifetto}`。README 里的 LP/PO/CR 与 Difetto1/2/4 的对应关系没有给出，本书只用「有缺陷 vs 无缺陷」二分类，所以不需要这个映射。

**为什么用它而不是 GDXray**：GDXray 的全部下载链接在 2026-12-06 实测已失效——README 里的 `Castings.zip` 返回 Dropbox `File Deleted`，官网 `domingomery.ing.uc.cl/material/gdxray` 指向的共享文件夹同样已删。RIAWELC 是同一模态（X 光透射）、不同工件（焊缝），而且**有 ND 类**，这是公开数据里少见的、能量误报的合格品样本。

## 一次重要提醒：数据集链接会死

GDXray 的例子不是孤例。这两个数据集的 `recheck_by` 都设了 6 个月，到期时先做的事是**打开链接看还在不在**，而不是改日期。
