# xray-inspection

[![Publish the book](https://github.com/yusiwen/xray-inspection/actions/workflows/pages.yml/badge.svg)](https://github.com/yusiwen/xray-inspection/actions/workflows/pages.yml)

**线上阅读：<https://yusiwen.cn/xray-inspection/>**（每次 push 到 `master` 自动构建并发布到 GitHub Pages）

用一个工件讲清工业质检系统从零到上线的全过程，再用另外两个工件检验这套方法换得换不得；最后把方法固化成能接更多工件的代码。书里用**三个工件**当实例：**轮胎 X 光片**是主线，从制造工艺到帘线几何，框、掩膜、几何量三类检查项都落在它身上；**焊缝射线片**（RIAWELC）只给合格与不合格两堆图，没有框也没有掩膜，用来回答「同一套方法换一个工件还站不站得住」；**电池卷绕**的 18650 切片反解到极坐标展开，每列带物理标度 8.89 µm，是全书唯一能验「量尺寸」的数据。

这个仓库交付两件产物，另带一组图，它们共用一份契约：

| 产物 | 内容 | 给你什么 |
|---|---|---|
| **书** `src/` | 《X 光缺陷检测：从零到上线》，36 章、8 个部分、10 个附录、约 17.4 万汉字 | 一条从认识工件、学会测量、处理数据，到算法、评测、系统、上线与合同的完整路径；轮胎为主线，焊缝与电池卷绕做对照 |
| **框架** `qif/` | 24 个模块、3,703 行（连同 9 个测试文件共 33 个 `.py`、5,083 行）、120 个测试 | 把书里的方法变成配置驱动的骨架：四种任务（框 / mask / 图像级 / 量尺寸）、工作点标定、证据包、回归门禁；异常分数现在由框架自己算（PatchCore），不再只评别人给的分 |
| **图** `src/figures/` | 14 张真实数据图（外加 22 张内联 SVG） | 轮胎、焊缝、电芯的真实像素；`scripts/figures.py` 可原样重建，`manifest.json` 记 sha256 与来源 |

书教方法，框架复现书里的数字。两边靠 `qif/tests/test_regression_numbers.py` 对齐：七个 checkpoint（检测三个种子 + 书里那一次的权重、分割三个种子）、十九个已发布数字逐位一致。设计取舍见[附录 I](src/appendix/framework.md)。

## 快速开始

```bash
git clone git@github.com:yusiwen/xray-inspection.git
cd xray-inspection

# 1. 跑配套代码（16 个 Lab，每个自己判定通过与否）
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r pyproject.toml   # 依赖只在这里写一份
.venv/bin/python scripts/labs_smoke.py

# 2. 读或构建书（mdBook 0.5+）
mdbook serve --open
nix develop --command mdbook serve --open   # 没有 mdbook 时用 flake 里的

# 3. 全部检查（六步门禁）
bash scripts/verify.sh
```

训练类 Lab（10 与 11）还要 `torch`（`uv pip install --python .venv/bin/python -r pyproject.toml --extra torch`），并且需要 GPU 与 `data/`（数据不入库，获取方式见 [labs/DATA.md](labs/DATA.md)）。

## 目录

```
src/            书的正文：36 章 + 10 附录，SUMMARY.md 是唯一目录
labs/           16 个 Lab，一个主题一个目录，正文代码块与这里逐行一致
qif/            通用质检框架：schema、taxonomy、adapters、evaluate、operating、evidence、runner
configs/        五份配置：轮胎（检测）、焊缝（图像级）、焊缝+PatchCore、KSDD2（分割）、电池（量尺寸）
taxonomy/       四份检查项声明：类型、类名、标签粒度、指标
facts/          外部数字与许可的登记表（正文里的 {R1} 指这里）
scripts/        门禁、探针、字数、多 seed 汇总、Lab 冒烟
```

## 框架怎么用（qif）

框架**不带训练**。它假定你已经有权重（或者一条规则检测器）和一份已经标好的数据，
然后回答三件事：这个域的工作点定在哪、定在别的域会不会翻车、这次的判定能不能被复核。

一条命令一个动作。`--config` 必填，`--calibrate` 与 `--eval-only` 二选一，其余参数是选择：
`--seeds 0,1,2`（默认取配置里的）、`--all-splits`（图像级任务把整个数据集合成一个域，
跨域实验的口径）、`--ckpt`（临时覆盖配置里的权重）、`--out`（默认 `qif_runs/`）。

```bash
env -u PYTHONPATH .venv/bin/python -m qif.runner --config configs/tire.yaml --calibrate
env -u PYTHONPATH .venv/bin/python -m qif.runner --config configs/tire.yaml --eval-only
env -u PYTHONPATH .venv/bin/python -m qif.runner --config configs/tire.yaml --eval-only --seeds 0,1,2
```

`--calibrate` 在配置里 `chosen_on` 指定的 split（默认 valid）上扫候选规则，选出工作点，
**把落选的也一起写下来**；`--eval-only` 只在 test 上跑，写证据包并自校验。

产物（`--out` 默认 `qif_runs/`，已 gitignore）：

| 文件 | 内容 |
|---|---|
| `qif_runs/<域>.json` | 选中的工作点：阈值、规则、预算、数据哈希、选点时的指标 |
| `qif_runs/<域>.candidates.json` | 全部候选规则的对比，含基准与每条相对基准的差 |
| `qif_runs/banks/<域>.npz` | PatchCore 的记忆库 + 它用了哪几张正常图 + 建库时的数据哈希 |
| `qif_runs/runs/<时间戳>/run.json` | 证据包：git sha、环境指纹、数据哈希、每种子结果、聚合、验收判定、产物 sha256 |

**三次拒绝都是设计**，不是没写完：

1. 没有对应域与数据哈希的工作点 → 拒绝评估（阈值跨域搬过来会产出一份全是 PASS 的报告）；
2. 候选规则只有一条 → 拒绝（没量过替代方案，选的不是工作点，是偏好）；
3. PatchCore 的记忆库记着另一版数据 → 拒绝打分（库对不上数据，分数就属于另一个数据集）。

五个配置、四个域，各一条命令：

| 域 | task | 前置 |
|---|---|---|
| `tire` | 检测 | 三个 checkpoint（`labs/10-detection-train/artifacts/`）+ `data/interim/` |
| `weld` | 图像级 | 同一个检测器的热力图峰值，不要新权重 |
| `weld_patchcore` | 图像级 | 无权重；`--calibrate` 会用 training 里的 NoDifetto 建记忆库 |
| `ksdd2` | 分割 | `labs/11-segmentation-train/artifacts/best.pt` + KSDD2 |
| `battery` | 量尺寸 | 无权重（规则检测器）+ 18650 切片 |

**它不做的事**：训练（在 `labs/`）、单图判定的命令行入口（`qif/infer.py` 里有逐图推理的
函数，但 runner 只吃整份测试集，没有 `--image` 这种开关）、服务化、复核界面。后三件等第二个
真实客户——理由见 [PLAN-QIF.md](PLAN-QIF.md) §10。

## 验证

一个入口，任一失败即非零退出并打印失败步骤名：

```bash
bash scripts/verify.sh              # 六步，约 15 秒
bash scripts/verify.sh --with-qif   # 追加框架回归，约 4 分钟（需要 GPU 与数据）
```

| 步骤 | 管什么 |
|---|---|
| `gate.py --selftest` | 12 个用例，证明十条检查每一条都真的会报错 |
| `gate.py` | 引用双向解析、数值漂移、复核到期、进度同步、中文标点、表格与链接 |
| `crosscheck.py` | 跨章一致性：尺寸写法、章号、占位符、填充语、B 类误用 |
| `probe.py` | 章节数、Lab 数、计划与实测字数，全部从目录树数出来 |
| `labs_smoke.py` | 16 个 Lab 全部退出码 0，且与正文代码块逐行一致 |
| `mdbook build` | 书还能不能构建成静态站点 |
| `pytest qif/tests` | 框架从 checkpoint 复算书里已发布的数字（只有 `--with-qif` 时才跑，所以不在那六步里） |

CI 跑的是同一份 `verify.sh`（`.github/workflows/pages.yml`）：门禁、结构、Lab、构建，通过后把 `book/` 发布到 Pages。CI 里没有 GPU，也没有装 torch，所以两个需要 torch 的 Lab 会打印 `[SKIP]` 并在摘要里被点名——**跳过的 Lab 不算通过**，这是那行日志存在的理由。

**这些数字没有一个是手写的。** 章节数、字数、Lab 数来自 `scripts/probe.py`；进度页由 `--progress` 生成，手改会被下一次生成覆盖。正文里每个外部数字都要在 `facts/` 里先登记再引用，门禁会检查它是否还在页面上、复核日期是否已过。

## 许可

| 范围 | 许可 | 文件 |
|---|---|---|
| **代码** `labs/` `qif/` `scripts/` `configs/` `taxonomy/` | Apache-2.0：可商用、可修改、保留声明 | [`LICENSE`](LICENSE) |
| **书稿** `src/` 全部正文、图与附录 | CC BY-NC-SA 4.0：署名、非商业、相同方式共享 | [`LICENSE-BOOK.md`](LICENSE-BOOK.md) |

代码用 Apache-2.0，是为了让 `qif` 能被别的产线项目直接拿走；书用 NC，是因为正文里的判断与案例属于作者。引用书里的数字、结论与图做研究与教学是允许的，按上面三条走即可。

**第三方数据不在这两套许可之内**：各数据集的条款见[附录 C](src/appendix/datasets.md)，其中 GDXray 只允许研究与教育用途、禁止再分发与商用。本仓库不含任何数据集图片或模型权重。

## 这本书能信到什么程度

三层，别混着看：

- **机器证明过的**：结构、引用双向解析、构建通过、CI 每次 push 跑同一份 `verify.sh`；框架里不需要 GPU 与数据的 70 个测试在 CI 里跑（另 30 个因缺 torch 或数据被跳过，三份需要 torch 的测试文件按名排除）；框架复算的十九个已发布数字逐位一致（`--with-qif`，需要 GPU 与 1.4 GB 数据，只在作者机器上跑）；CI 里 13 个 Lab 退出码 0，两个需要 torch 的 Lab（四个脚本）具名跳过。
- **只是内部自洽**：14 个 Lab 的精度数字来自合成图——图像由章节推导的同一套机制生成，证明公式与代码自洽，不证明真实 X 光图上可行。
- **没人做过的**：没有第三方审阅；没有在任何真实产线上跑过；框架的回归门禁（七个 checkpoint、十九个已发布数字）仍不在 CI 里（`verify.sh --with-qif` 需要 GPU 与 1.4 GB 数据），那部分绿灯只来自作者机器。

真实数据上跑过的是 Lab 10 与 Lab 11：1905 张公开轮胎 X 光片训练检测器（mAP@0.5 0.3034 ± 0.0100，三个种子），KSDD2 上训练分割（Dice 0.5854 ± 0.065）。数字偏低，照实写了，因为「够训，不够用」本身就是这本书要教的结论之一。

完整的分级与盲区见[交付报告](DELIVERY.md)与[附录 H · 质量门禁](src/appendix/gate.md)；写作与格式约定见[附录 A](src/appendix/conventions.md)。
