# 轮胎 X 光缺陷检测：从零到上线

> 项目名 **xray-inspection**。这个仓库交付两件产物：
>
> 1. **一本书**（`src/`）：从认识轮胎与缺陷开始，造出能进产线的 X 光缺陷检测系统。
> 2. **一个通用质检框架**（`qif/`）：把书里的方法固化成能接第二个工件的代码。轮胎是实例 1，焊缝与表面缺陷是已经接进去的实例 2、3。设计见[附录 I](src/appendix/framework.md)。
>
> 书教方法，框架复现书里的数字——两者靠 `qif/tests/test_regression_numbers.py` 对齐，六个 checkpoint、八个已发布数字逐位一致。

## 许可

两件产物两套许可，因为它们的用途不同：

| 范围 | 许可 | 文件 |
|---|---|---|
| **代码**：`labs/`、`qif/`、`scripts/`、`configs/`、`taxonomy/` | Apache-2.0（可商用、可修改、需保留声明） | [`LICENSE`](LICENSE) |
| **书稿**：`src/` 下的全部正文、图与附录 | CC BY-NC-SA 4.0（署名、非商业、相同方式共享） | [`LICENSE-BOOK.md`](LICENSE-BOOK.md) |

代码用 Apache-2.0 是为了让 `qif` 能被别的产线项目直接拿去用；书用 NC 是因为正文里的判断与案例属于作者，不希望被整本搬进付费课程。**引用书里的数字、结论与图做研究与教学是允许的**，只要署名并保持同样条款。

第三方数据不在这两套许可之内：数据集各自的条款见[附录 C](src/appendix/datasets.md)，其中 GDXray 明确禁止再分发与商用。本仓库不含任何数据集图片或权重。

一本中文教学书：从认识轮胎与缺陷开始，一步步造出能进轮胎厂产线的 X 光缺陷检测系统。

面向的读者是会一点 Python、没做过工业视觉、也没在轮胎厂待过的人。

**状态与验收**：见[交付报告](DELIVERY.md)（写清了哪些结论有机器证据、哪些没有）。全书按真实项目的顺序组织——先认识对象，再学测量，再处理数据，然后才是算法，最后是评测、系统、上线与合同。

## 现状

36 章正文已写完（约 14.2 万汉字），35 章经一轮冷读；10 个附录全部为实页；7 张内联 SVG 插图；16 个 Lab 有可执行验收，其中 Lab 10、11 已在真实数据上训练并各跑三个种子，其余 Lab 的精度数字仍来自合成图。**先读[交付报告](DELIVERY.md)**——它写清了这本书能信到什么程度、哪些还没做。进度见[附录 G](src/appendix/progress.md)，依据与盲区见[附录 H](src/appendix/gate.md)。

## 读

- [全书目录](src/SUMMARY.md)
- [序言：这本书要造什么，怎么读](src/index.md)
- [写作与格式约定](src/appendix/conventions.md)

## 构建

需要 mdBook 0.5+（`book.toml` 用了 `smart-punctuation`，0.4.x 会拒绝读取）。已用 mdbook 0.5.4 构建通过：51 个页面（36 章 + 8 个部分首页 + 7 个附录 + 首页与打印页）。

```bash
mdbook serve --open                        # 已有 mdbook 时
nix develop --command mdbook serve --open  # flake 固定了 nixpkgs，devShell 带 mdbook
```

## 检查

```bash
bash scripts/verify.sh                # 唯一入口：门禁自测 → 质量门禁 → 结构检查 → 构建
python3 scripts/probe.py --progress   # 单独重写附录 G 的进度表
```

四项按顺序跑，任一失败即非零退出并打印失败的步骤名：

| 步骤 | 脚本 | 管什么 |
|---|---|---|
| 门禁自测 | `gate.py --selftest` | 九条规则都会真的报错（其中八条是反例） |
| 质量门禁 | `gate.py` | 引用双向解析、数值漂移、复核到期、进度同步、中文标点、表格与链接 |
| 结构检查 | `probe.py` | 章节数、Lab 数、计划与实测字数，全部从目录树数出来 |
| 构建 | `mdbook build` | 书还能不能构建成静态站点 |

**进度不手写。** 每章页首的 `**状态**` 是唯一的人工输入，[附录 G · 书写进度](src/appendix/progress.md) 里的表由 `--progress` 生成，页面上标了生成区间，手改会被下次生成覆盖。

**引用与数字先登记再落笔。** 来源在 `facts/refs.toml`，数值在 `facts/numbers.toml`，正文用 `{R1}` 标记；门禁会检查标记能否解析、登记过的值是否还在页面上、复核日期是否已过。规则与盲区见[附录 H · 质量门禁](src/appendix/gate.md)。

**当前没有接 CI**：`verify.sh` 是为 CI 写的（无参数、无网络、只写 `book/`），但仓库还没有远端与工作流。本地通过不等于 CI 通过，这句话不能省。


## 跑配套代码

16 个 Lab 在 `labs/`，每个都能独立运行并自己判定通过与否：

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python numpy opencv-python-headless pillow scikit-image
python3 scripts/labs_smoke.py          # 全部跑一遍，缺一个或挂一个都返回非零
```

代码与正文的代码块是同一份，`labs_smoke.py` 会逐行比对两边。

## 从案例到框架

`labs/` 是教学代码，一个 Lab 一个主题，故意摊开写；它不承担「能接第二个工件」的责任。
把同一套方法固化成可复用框架的方案在 [PLAN-QIF.md](PLAN-QIF.md)：三种标签制式统一成一份样本表示、
评估结果统一成一种 schema、工作点与域绑定、证据包唯一出口。第一阶段（P1）的验收标准是
**从现有 checkpoint 复算出的数字与 `labs/*/report/seed*.json` 逐位相同**，不是「架构更漂亮」。

## 约定

正文中文，代码与路径英文。每条事实标注来源类型（实测 / 算术 / 引用 / 常识 / 判断），每个数字都能指回它的出处。细则见[写作与格式约定](src/appendix/conventions.md)。
