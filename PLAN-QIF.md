# PLAN-QIF · 从轮胎案例到通用质检框架

> 状态：**P1 完成**（T1–T12 全部落地，无留白，见 §14）；**P2 完成**（§10）；**P3-lite 已落地**——异常分数由框架自己算（§「P3 探针二」），服务化与复核 UI 仍属 P3，等第二个真实客户。
> 关联：`DELIVERY.md`（现有能力边界）、`AUTHORING.md`（写作纪律）、`labs/*/report/`（全部实测数字）。
> 结论先行：**做，但拆成两件产物、一份契约；第一阶段的验收标准是「数字逐位不变」，不是「架构更漂亮」。**

---

## 0. 一页结论

| 问题 | 答案 |
|---|---|
| 能不能升级成通用框架 | 能。书里 8 个部分有 5 个已经是领域无关的，代码层缺的只是把它们变成可 import 的契约 |
| 最划算的第一步 | 不是写训练框架，而是先落 **schema + evidence + operating point** 三件套，用三个现存数据集反过来压它 |
| 最大的坑 | 把 `labs/` 重构成框架 —— 会同时毁掉教学价值和 `code-sync` 门禁（16/16） |
| 工期 | P1 5–7 人日，P2 5 人日，P3 3 周+（不建议现在做） |
| 验收方式 | P1 结束时，`qif` 从现有 checkpoint 复算出的数字必须与 `report/seed*.json` **逐位相同** |

---

## 1. 目标与非目标

### 1.1 目标（P1 范围，只做这些）

1. 一个 `qif/` 包，能把**三种标签制式**（框 / 像素 mask / 图像级）统一成同一份样本表示。
2. 一个统一的**评估结果 schema**，检测、分割、图像级判别三种任务的输出可以并排放进同一份报告。
3. 一个**证据包**（`run.json`）：环境、git、数据哈希、种子、指标、验收 verdict 一次写全。
4. 一个**工作点（operating point）契约**：阈值与域绑定、带数据哈希；换域没标定就拒绝启动。
5. 三个 adapter：`tire_yolo`、`weld_folders`、`ksdd2_mask`，把现有三家数据接进来。
6. 一条命令复现现有全部数字：
   ```bash
   env -u PYTHONPATH .venv/bin/python -m qif.runner --config configs/tire.yaml --eval-only
   ```

### 1.2 非目标（现在不做，写下来防止蔓延）

| 不做 | 原因 |
|---|---|
| 模型插件化 / 注册表 | 两个模型、三种任务，抽象收益为负 |
| 训练循环通用化 | 三种任务的 loss、增广、调度差异大，过早统一会把差异藏起来 |
| 服务化 / HTTP API / 队列 | 属于 P3，且与框架契约无关 |
| 复核 UI 重写 | Lab 15 的最小系统够用，P3 再说 |
| 多租户、权限、任务编排 | 没有第二个客户之前都是想象需求 |
| 把 `labs/` 改成调用 `qif` | **见 §9 决策 D1**，这是本方案最容易被做错的地方 |

---

## 2. 现状证据（实测，不是估计）

| 项 | 实测值 |
|---|---|
| 配套代码 | 23 个 py 文件，4,656 行，**无任何共享包** |
| 集中度 | `labs/10`（1,599 行）+ `labs/11`（801 行）= 52% |
| 标签制式 | 三种并存：YOLO txt 框 / 文件夹名图像级 / `*_GT.png` mask |
| 评估实现 | 三套独立：`labs/10/eval.py`、`labs/11/lab11_unet.py`、`labs/13/lab13_eval.py` |
| 硬编码耦合点 | `CLASS_NAMES`（4 类固定）、`SIZE = 480`、`num_classes=4`、`Difetto*` 意大利语目录名 |
| 产物格式 | `metrics.json` / `report.md` / `multiseed.json` / `seg-multiseed.json` 四种并存 |

**结论**：书的抽象层已经通用，代码层完全没有。缺口不在算法，在契约。

### 2.1 两条实测结论，直接变成框架需求

这两条不是理论，是本项目自己跑出来的：

1. **跨域静默失效**：轮胎模型搬到焊缝，AUC 0.870 看着能用，但用轮胎标定的阈值 0.508 去判，**缺陷与合格一张都不报**（分数从 0.5 量级塌到 0.01 量级）。
   → 需求：工作点必须与域绑定，换域未标定 **拒绝启动**，而不是继承旧阈值。
2. **阈值规则本身在丢分**：分割三种子，按 val 预算选阈值平均 Dice 0.5854，固定 0.50 反而 0.6345（+0.049），因为 val 里 349 张只有 49 张缺陷图，argmax 在噪声上挑尾部。
   → 需求：工作点不是一个数，是 `{阈值, 预算, 在哪个 split 上选, 选中的指标, 该域的指标}` 五元组，可审计、可复算、可对比多个候选规则。

---

## 3. 目标架构

```
qif/                        # 框架：生产用，不参与书的 code-sync
  __init__.py
  schema.py                 # 样本与标签的唯一表示
  taxonomy.py               # 检查项/缺陷类定义（YAML → 对象）
  adapters/
    __init__.py
    base.py                 # Adapter 协议 + 契约测试辅助
    tire_yolo.py            # 轮胎：YOLO txt 框
    weld_folders.py         # 焊缝：目录名图像级
    ksdd2_mask.py           # KSDD2：mask PNG
  evaluate/
    __init__.py
    base.py                 # EvalResult 数据类
    detection.py            # 从 labs/10/eval.py 平移（不改算法）
    segmentation.py         # 从 labs/11 评估段平移
    image_level.py          # 新增：AUC + 阈值表（焊缝与跨域用）
  operating.py              # 工作点：选择、绑定域、校验、拒绝
  evidence.py               # run.json 读写与校验
  runner.py                 # config 驱动：train / eval-only
  models/
    centernet_lite.py       # 从 labs/10/model.py 原样搬
    unet.py                 # 从 labs/11 原样搬
configs/
  tire.yaml
  weld.yaml
  ksdd2.yaml
taxonomy/
  tire.yaml                 # A/B/C → box/measure/structure，含 4 个缺陷类
  weld.yaml                 # LP/PO/CR，全部 image_level
  ksdd2.yaml                # 单类 surface_defect
qif/tests/                  # pytest：契约测试 + 回归测试
PLAN-QIF.md                 # 本文件
```

依赖方向严格单向：`runner → evaluate/operating/evidence → schema/adapters`，**任何模块不得 import `labs`**。`labs` 只作为回归测试的对照物被 pytest 读取产物。

---

## 4. 契约三件套（本方案的核心，先写这三个）

### 4.1 样本与标签：`qif/schema.py`

三种制式统一成一个 `Sample`，坐标一律**归一化 `xyxy` + 图像原始尺寸**（adapter 负责换算，框架内不再出现像素坐标）。

```python
KIND = Literal["boxes", "mask", "image_level"]

@dataclass(frozen=True)
class ImageRef:
    path: Path
    width: int
    height: int
    sha256: str          # 内容哈希，样本级可追溯

@dataclass(frozen=True)
class Box:
    x1: float; y1: float; x2: float; y2: float   # 归一化 [0,1]
    cls: str                                      # taxonom 里的类名，不是整数 id

@dataclass(frozen=True)
class Sample:
    key: str                     # 全数据集唯一，如 "train/87575-403"
    image: ImageRef
    kind: KIND
    boxes: tuple[Box, ...] = ()
    mask_path: Path | None = None # kind == "mask" 时
    label: str | None = None      # kind == "image_level" 时，None 表示合格
    meta: dict = field(default_factory=dict)
```

规则：
- `kind` 由 adapter 决定，**同一 adapter 内必须一致**，混制式在 `Sample` 构造时抛 `MixedLabelKind`。
- 类名用字符串，整数 id 只在评估器内部临时映射（`taxonomy` 决定顺序）——现在 `CLASS_NAMES = {0: "2#-open", ...}` 写死在训练脚本里，是这套代码最难移植的一处。
- `sha256` 必填：证据包的数据清单靠它，不靠「我记得下过这个文件」。

### 4.2 评估结果：`qif/evaluate/base.py`

```python
@dataclass
class EvalResult:
    task: Literal["detection", "segmentation", "image_level"]
    domain: str                  # 域标识，如 "tire/test"
    n: dict[str, int]            # {"images": 381, "defects": 381, "normals": 0}
    metrics: dict[str, float]    # 主指标，带单位后缀约定：dice/iou/map50/recall/auc
    per_class: dict[str, dict]   # 逐类，没有就是空
    at_operating_point: dict     # 在工作点上的指标
    extras: dict                 # 宽度误差、阈值扫描、混淆矩阵等任务特有内容
    data_sha: str                # 数据集清单哈希，与 evidence 对账
```

硬约定：`metrics` 只放**标量**；分布（宽度误差、PR 曲线）一律进 `extras`；`at_operating_point` 必填，哪怕任务没有阈值（图像级可放 AUC 对应的等价工作点）。

### 4.3 证据包：`qif/evidence.py`

```json
{
 "schema": "qif/run@1",
 "run_id": "2026-12-07T02:10:00+0800-tire-evalonly",
 "git": {"sha": "a670e5f", "dirty": false},
 "env": {"python": "3.12.3", "torch": "2.15.0+cu132", "device": "NVIDIA GB10"},
 "config": {"path": "configs/tire.yaml", "sha256": "..."},
 "data": {"tire": {"manifest_sha": "...", "n_files": 1905, "bytes": 57280630},
          "weld": {"manifest_sha": "...", "n_files": 24407}},
 "seeds": [0, 1, 2],
 "results": [ /* EvalResult 的 JSON 形态 */ ],
 "acceptance": {"criteria": {...}, "measured": {...}, "verdict": "fail", "gap": -0.1509},
 "artifacts": [{"role": "checkpoint", "path": "artifacts/seed0/best.pt", "sha256": "..."}]
}
```

校验器 `evidence.verify(path)` 检查四件事：schema 版本、每份 `EvalResult.data_sha` 与 `data.manifest_sha` 对得上、`artifacts` 文件哈希存在且一致、`acceptance.verdict` 与 `measured/criteria` 算术一致（**防止人手工改 verdict**）。

### 4.4 检查项目录：`taxonomy/*.yaml`

```yaml
# taxonomy/tire.yaml
domain: tire
items:
  foreign_material:            # A 类：找东西
    type: box
    classes: [open, cords_defects, impurity, belt_cuobian]
    metrics: [map50, recall@0.5fppi]
  cord_geometry:               # B 类：量尺寸
    type: measure
    classes: [cord_angle, cord_pitch]
    metrics: [abs_error_px, p95_error_px]
  layer_structure:             # C 类：判结构
    type: structure
    classes: [missing_layer, wrong_order]
    metrics: [img_recall, overkill]
```

`type` 只有三种：`box` / `measure` / `structure`。**这三种类型就是书里 A/B/C 的通用化**，轮胎只是实例 1，焊缝的 LP/PO 也是 `box`（只是标签粒度到图像级）、余高熔宽是 `measure`、未熔合是 `structure`。

```yaml
# taxonomy/weld.yaml
domain: weld
items:
  weld_discontinuity:
    type: box                 # 语义上属于"找东西"，但只有图像级标签
    classes: [LP, PO, CR]
    label_granularity: image  # ← 关键：类型与标签粒度是两件事
    metrics: [auc, recall@5pct_overkill]
```

---

## 5. 三个 adapter 规格

`Adapter` 协议（`qif/adapters/base.py`）：

```python
class Adapter(Protocol):
    name: str
    kind: KIND
    def splits(self) -> dict[str, list[str]]: ...        # {"train": [keys], "valid": [...], "test": [...]}
    def sample(self, key: str) -> Sample: ...
    def manifest(self) -> dict: ...                      # {"sha": ..., "n_files": ..., "bytes": ...}
```

字段映射表：

| 数据集 | 制式 | 键 | 类名来源 | 坐标来源 | 已知脏点（必须处理） |
|---|---|---|---|---|---|
| 轮胎 Zenodo | `boxes` | `split/<image_id>` | `taxonomy/tire.yaml` 固定 4 类 | YOLO txt，中心点+宽高 → `xyxy/尺寸` | 3 张图无 label；valid/test 各有 2 个孤立 label；混 256/480 两种边长 |
| 焊缝 RIAWELC | `image_level` | `split/DifettoN/<file>` | 目录名 `Difetto1/2/4` vs `NoDifetto` | 无 | 目录名是意大利语；p7zip 解包会产 0 字节文件（校验「大于 1KB 的文件数」） |
| KSDD2 | `mask` | `test/<id>` | `taxonomy/ksdd2.yaml` 单类 | `*_GT.png` 二值 mask | 无 GT 的图视为合格；图像尺寸 597–665 × 184–241 不一致 |

**契约测试**（`qif/tests/test_adapters_contract.py`）对三个 adapter 跑同一组断言：

1. `splits()` 里每个 key 都能 `sample()` 且不抛异常；
2. 同一 adapter 内 `kind` 恒定；
3. 所有 `Box` 坐标在 `[0,1]`，且 `x2 > x1`、`y2 > y1`；
4. `cls` 全部能在对应 taxonomy 里找到；
5. `manifest()["n_files"]` 与实际枚举数一致；
6. `ImageRef.width/height` 与 PIL 读出来的真实尺寸一致（**这条能抓住 256/480 混排和「以 labels 为准」的错位**）。

---

## 6. 工作点契约：`qif/operating.py`

```python
@dataclass
class OperatingPoint:
    domain: str            # 必须与 EvalResult.domain 一致
    data_sha: str          # 必须与 EvalResult.data_sha 一致
    threshold: float
    budget: float          # 误报/过杀预算，如 0.05
    chosen_on: str         # "valid" / "test" / "fixed"
    rule: str              # "max_recall_within_budget" / "fixed_0.5" / "auc_equivalent"
    metrics_at_op: dict
    notes: str = ""

def save(op, path); def load(path) -> OperatingPoint

class UncalibratedDomain(RuntimeError): ...

def require(op, domain, data_sha) -> OperatingPoint:
    """域或数据哈希不匹配就抛，绝不允许"沿用上一个域的阈值"。"""
```

这条规则来自 §2.1 的实测：不强制，系统会安静地把所有东西判合格。`runner` 在 `--eval-only` 时**先查 op 再跑评估**，缺 op 直接非零退出并打印如何标定：

```
$ python -m qif.runner --config configs/weld.yaml --eval-only
UncalibratedDomain: domain 'weld/test' has no operating point matching data_sha 8f3c…
  calibrate with: python -m qif.runner --config configs/weld.yaml --calibrate
  (reason: scores collapse ~30x across objects; an inherited threshold flags nothing)
```

`--calibrate` 产出 `ops/weld.json`，并把候选规则（预算内最大化 / 固定 0.5 / 百分点）**全部记进 `notes`**，供 §2.1 第 2 条那种对比复盘。

---

## 7. P1 任务分解

> 每个任务独立可提交、可回滚。序号即执行顺序。合计 **5–7 人日**。

### T1 · 骨架与 schema（0.5 天）

**Files**: `qif/__init__.py`、`qif/schema.py`、`qif/tests/test_schema.py`
**Do**: 按 §4.1 实现四个数据类；混制式抛 `MixedLabelKind`；坐标越界抛 `BadBox`。
**Test**（先写）: 三例——正常构造、混制式、`x2<x1`。
**Accept**: `pytest qif/tests/test_schema.py -q` → 3 passed。
**Commit**: `feat(qif): sample schema with three label regimes`

### T2 · taxonomy 加载（0.5 天）

**Files**: `qif/taxonomy.py`、`taxonomy/tire.yaml`、`taxonomy/weld.yaml`、`taxonomy/ksdd2.yaml`、`qif/tests/test_taxonomy.py`
**Do**: YAML → `Taxonomy`；未知 `type` 抛错；类名重复抛错；`label_granularity` 与 `kind` 冲突抛错。
**Accept**: 三个 YAML 都能加载；故意写错的夹具报错。

### T3 · Adapter 协议 + 轮胎 adapter（1 天）

**Files**: `qif/adapters/base.py`、`qif/adapters/tire_yolo.py`、`qif/tests/test_adapters_contract.py`
**Do**: 实现 §5 的 6 条契约断言；轮胎 adapter 处理三处脏点（无 label 的图、孤立 label、两种边长），**不静默跳过**——跳过的数量写进 `meta["skipped"]`。
**Accept**: 1905 张全部枚举；`skipped_images == 3`（train 里 3 张无 label）、`skipped_labels == 7`（train 3 + valid 2 + test 2 个孤立 label）——与 `labs/DATA.md` 记录一致，且跳过的明细要写进 `meta["skipped"]` 而不是丢掉。

### T4 · 焊缝 + KSDD2 adapter（1 天）

**Files**: `qif/adapters/weld_folders.py`、`qif/adapters/ksdd2_mask.py`
**Do**: 焊缝按第 3 层目录名判类（`Difetto*` → 缺陷，`NoDifetto` → 合格）；KSDD2 用 `_GT.png` 是否为全零判合格。
**Accept**: 焊缝 24,407 张（18,407 缺陷 / 6,000 合格）；KSDD2 test 1004 张（110 / 894）——**与现有跨域实验的 `n` 逐位相同**。

### T5 · 评估结果 schema + 检测评估器平移（1 天）

**Files**: `qif/evaluate/base.py`、`qif/evaluate/detection.py`
**Do**: 从 `labs/10/eval.py` **平移**（不重写）`ap_per_class` / `operating_point` / `top1_point` / `sweep`；外面包一层返回 `EvalResult`。
**Accept**: 同一份 `preds/gts` 下，新旧实现输出逐字段相等（写一个 `test_detection_parity.py` 直接对比）。

### T6 · 分割 + 图像级评估器（1 天）

**Files**: `qif/evaluate/segmentation.py`、`qif/evaluate/image_level.py`
**Do**: 分割平移 `labs/11` 的 `eval_states` / `width_stats`；图像级新增 AUC + 阈值表（复用 `cross_domain/score_cross.py` 的 `auc` 实现，那里已经有 tie 处理）。
**Accept**: 分割 parity 测试；图像级在焊缝上 AUC 0.8704、KSDD2 上 0.7921（±0.0000）。

### T7 · 工作点与域校验（0.5 天）

**Files**: `qif/operating.py`、`qif/tests/test_operating.py`
**Do**: §6 全部；`require()` 的失败信息必须含「如何标定」。
**Accept**: 域不匹配、哈希不匹配、缺文件三种情况各抛 `UncalibratedDomain`；匹配时返回对象。

### T8 · 证据包（1 天）

**Files**: `qif/evidence.py`、`qif/tests/test_evidence.py`
**Do**: §4.3；`verify()` 四查；`verdict` 算术一致性必须机器判。
**Accept**: 手工把 `verdict` 从 fail 改成 pass → `verify()` 报错（破坏性测试，做完复原）。

### T9 · runner 与三份 config（1 天）

**Files**: `qif/runner.py`、`configs/tire.yaml`、`configs/weld.yaml`、`configs/ksdd2.yaml`
**Do**: `--eval-only` / `--calibrate` / `--train`（train 直接调用搬过来的 `labs` 训练逻辑，先不做通用化）；产出 `runs/<run_id>/run.json`。
**Accept**: 三条命令各自跑通并写出证据包。

### T10 · 回归门禁（0.5 天）★ 最重要

**Files**: `qif/tests/test_regression_numbers.py`、`scripts/qif_regression.sh`
**Do**: 从 `labs/10-detection-train/artifacts/seed{0,1,2}/best.pt` 与 `labs/11-segmentation-train/artifacts/{best.pt, seed1/best.pt, seed2/best.pt}`（分割的 seed 0 在根目录，没单独建 seed0/，这份不对称本身就是易错点）做 eval-only，断言：
- 轮胎：mAP `0.3004 / 0.2952 / 0.3146`，每图 1 框 `0.3123 / 0.3228 / 0.3412`
- 分割：Dice `0.6504 / 0.5852 / 0.5207`，过杀 `0.046 / 0.039 / 0.022`
- 跨域：焊缝 AUC `0.8704`、KSDD2 `0.7921`
**Accept**: 全等于；任一处偏差 = 重构引入了行为变化，**停止并回滚**，不许「重新记录新基线」。

### T11 · 文档与接线（0.5 天）

**Files**: `README.md`（加「框架部分」一节）、`DELIVERY.md`（加 P1 状态）、`qif/README.md`（一页：怎么加一个新数据集）
**Do**: 「加一个新数据集」写成 5 步清单：写 taxonomy YAML → 写 adapter（约 60 行）→ 加 config → `--calibrate` → `--eval-only`。
**Accept**: 照清单能复述一遍，不出现「见代码」。

### T12 · 收尾（0.5 天）

**Files**: `.gitignore`（`runs/`、`ops/`、`*.pt` 已有规则核对）、`scripts/verify.sh` 加一步可选 `--with-qif`
**Accept**: `verify.sh` 仍绿；`verify.sh --with-qif` 跑通回归门禁。

---

## 8. 回归门禁的判定逻辑（为什么用「逐位不变」）

- **评估是确定性的，训练不是。** 同一权重、同一输入、`model.eval()` 下，前向结果逐位可复现（本次已三次复跑验证）；训练受 cuDNN benchmark 影响，同配置重跑 mAP 能从 0.3081 漂到 0.3004。
- 所以回归门禁只钉 **eval-only** 的数字。训练侧只钉「能跑完、产出证据包」，不钉数值。
- 失败处理：**先怀疑重构，不怀疑数据**。上一次同类问题（Lab 11 过杀 76%）根因是评估代码漏 `model.eval()`，不是模型。若门禁红了，第一件事是比对 `at_operating_point` 的中间量（阈值、TP/FP 计数），不是改期望值。

---

## 9. 关键决策（含一条对先前建议的更正）

**D1 · `labs/` 冻结，`qif/` 并列。**
我先前说过「Lab 10/11 改成 30–60 行调用」，**这个建议是错的**，在此更正。理由：
- `labs/` 是教学物，价值在于把 480 量化、切片、评估数学摊开给人看；抽象掉就没了。
- 书里 16 个 Lab 的正文代码块与 `labs/` 文件受 `code-sync` 门禁约束（当前 16/16 通过）。重构 labs 意味着同步改 16 章正文，风险与收益不成比例。
- 结论：`qif/` 用**同一份契约**另起一套，靠 T10 的回归门禁保证两者数字一致。两条腿走路，不合并。

**D2 · 先契约后模型。** 模型一律「原样搬」，P1 不碰 `models/` 里的任何超参。

**D3 · 三种标签制式一等公民。** 大多数开源框架只吃一种；手上三种是优势。

**D4 · 类名用字符串，整数 id 只活在评估器内部。** 现在 `CLASS_NAMES = {0: ...}` 写死在训练脚本，是最难移植的一处。

**D5 · 工作点绑域 + 数据哈希，未标定拒绝启动。** 依据 §2.1 第 1 条实测。

**D6 · 证据包是唯一出口。** 四种产物格式收编成一种；`report.md` 降级为证据包的渲染层。

**D7 · 不做服务化。** P3 之前不碰。

---

## 10. P2 / P3 边界（只划范围，不展开）

| 阶段 | 内容 | 前置条件 | 工期 |
|---|---|---|---|
| P2 | 工作点规则库（预算内最大化 / 固定阈值 / 百分点）并**强制多规则对比入证据包**；多 seed 编排进 runner；验收判据集中到 `acceptance.py` | P1 回归门禁绿 | **已完成**（原估 5 人日） |
| P3 | 模型族（检测/分割/异常）通用化；服务化适配；复核 UI | 出现第二个真实客户，或第三类工件 | 3 周+ |

**P2 的第一件事应当是「把阈值规则做成可比较的候选集」**，因为 §2.1 第 2 条已经证明：单规则选点会静默丢 0.049 Dice。这条不做，框架等于把已知缺陷固化。

---

### P3 探针：第三个工件选谁（2026-12-07 实测）

触发的理由：`measure` 这个类型到现在一次都没被真数据检验过——`taxonomy/tire.yaml` 里
`cord_geometry` 的备注至今写着「尚未在公开数据上验证」。选第三个工件不是为了多一个域，
是为了逼框架承认自己还不会什么。

**候选与实测可下载性**（链接逐个 curl 过，不是照抄论文）：

| 候选 | 测什么 | 实况 | 许可 | 结论 |
|---|---|---|---|---|
| 18650 电芯卷绕 CT（figshare `10.6084/m9.figshare.35049457`） | measure + 计数 + 极坐标 | 375 切片 / 68 电芯，1024²，image+label+draft PNG，标称 8.89 µm/列，140.8 MB，sha256 全对 | 包内 README 写 CC BY 4.0（figshare 字段为空，两处不一致，引用时写明） | **选它** |
| 复合材料 CT/DR/UT（Zenodo 22268109） | structure | 3.3 GB，9 包 | CC BY 4.0 | 备选（先确认有无缺陷标注） |
| SegWeldCT（Zenodo 23591479） | 3D 体积分割 | 46.6 GB | CC BY 4.0 | 不做：不引入新工件 |
| SegPCBX（UFL） | 多类掩膜 | 需注册才能下载 | 未声明 | 不做：读者拉不到 |
| 铝件气孔（Zenodo 12568603） | 分类 | 302 张内窥镜 RGB | CC BY 4.0 | 不做：不是 X 光透射 |
| 榛子 X 光分级（Zenodo 24112026） | 二分类 | 6.8 MB | CC BY 4.0 | 不做：与焊缝同为图像级 |

**探针实测**（`tmp/` 之外的一次性脚本，8–160 张 test 切片，不训练）：

- 标签自洽：每片连通域 21–27 个（四种电芯容量不同，圈数不同），一条电极线一个连通域，
  面积约 5.3k px，线宽中位 **5 px = 44.5 µm**。
- 间距：中位 **34.0 px = 302.3 µm**，四分位 284.5–346.7 µm；按亮度峰测出来中位 346.7 µm
  （单一切片族），与标签差 **−1.3%**。
- **半间距陷阱**：prominence 0.08 的常规峰检测，抓到的强脊相对标签线偏移 **−0.42 个间距**
  （82% 落在 0.4–0.6 之间），F1 只有 **0.07**。原因是每个绕组在图上有一对边，标签只标其中一条；
  强脊是它的伙伴。把 prominence 降到 0.01–0.02 并接受「弱极值族」后，**召回 0.94、
  精度 0.40、F1 0.55–0.58**（±2 px）。漏进精度的是涂层纹理的弱极值，可再用相位/间距一致性过滤。
- 95% 的标签点落在 ±2 px 内存在弱极值的位置——标签确实落在可测的灰度结构上，不是随手画的。

**结论（已更正）**：上面那版结论写「电极线有一对边，公开材料没说标的是哪一条」——**这句是错的**。
`README.md` 第 49 行明写：*every winding appears as a thin bright line, the copper current collector
of the anode*，标签就是画在这条铜箔上的带。当时只读了 README 前 2.5 KB 就下判断，属于没读全就下结论。
真值因此是定义的，不需要向作者求证。

补测（同一批数据）：每个周期里有两条亮脊，标签那条更暗（0.233 对 0.306，13,170 条线里 98 %），
所以「选亮点」的检测器会锁到半间距外的那条伙伴脊上，F1 0.07；改成「成对里选较暗」之后 0.95。

**落地（P3-lite，已完成）**：`qif/adapters/battery_unroll.py`、`qif/evaluate/measure.py`、
`taxonomy/battery.yaml`、`configs/battery.yaml`；框架新增第四个任务 `measure`，并给
`acceptance.Criterion` 加了 `direction: min`（误差类指标是上限，按「越高越好」打分会把失败写成通过）。

实测（160 张 test 切片，操作点在 12 张 valid 上标定，四档 prominence 里选中 0.002）：

| 指标 | 门槛 | 实测 | 判定 |
|---|---|---|---|
| 圈数绝对误差 | ≤1.0（上限） | **1.2875** | **fail** |
| 间距相对误差 | ≤5 %（上限） | 0.74 % | pass |
| 电极长度相对误差 | ≤5 %（上限） | 3.45 % | pass |

两条值得记住的：

- 间距误差 0.74 % 已经小于 8.89 µm/列这个标度本身的 1 % 不确定度——测量精度被标定精度卡住，
  不是被算法卡住。
- LFP 两种电芯上线级 F1 ≈ 0.01，而圈数差 0、间距差 1–2 %、长度差 1.5–2.3 %：检测器锁在成对脊的
  另一条上，**位置全错、量全对**。只看汇总指标会把这件事藏起来，`per_class` 就是为这件事留的。

规模实际：adapter 130 行、measure 评估器 380 行、taxonomy 一条、config 一份、测试 12 条。

## 11. 书侧改动（不在 P1 执行，但先定策略）

| 章节 | 改动 | 时机 |
|---|---|---|
| 第 26 章（九段架构与配置驱动） | 加一节「契约三件套」，把 schema/evidence/operating 讲成架构的一部分 | P2 |
| 第 27–30 章（A/B/C 实战） | 把 A/B/C 明确为 **box/measure/structure 三种检查项模式**，轮胎作实例 1、焊缝作实例 2（各加 1 段侧栏） | P2 |
| 新增一节（原计划是第 6 部分末新增一章） | 实际落成 **附录 I**「把 Lab 变成生产线骨架」，理由见本节末 | 已做 |
| 附录 | 新增「框架目录与数据集接入 5 步」 | P2 |

**P1 期间不碰 `src/` 任何一个字**，因此 `chars.py` / `gate.py` / `code-sync` 全不受影响——这是本方案能低风险落地的前提。

### 执行时的偏离及理由

原计划写「第 6 部分末新增一章」。实际做成**附录 I**，三个原因：

1. 插入一章要把第 32–36 章全部重编号，而这些章号在全书被交叉引用几十处（`crosscheck.py` 会查）。收益为零，风险不小。
2. 第 26–30 章已贴着 4300 字上限（3944–4198），塞不进「契约三件套」这种需要 500 字起步的内容；硬塞就得删已复核的正文。
3. 这一页的读者是「准备把方法落成代码的人」，与附录 H（质量门禁）是同一类入口，放附录更好找。

代价是教学主线里少了一次正面收束。补偿是正文五处各加一句指针（第 26 章架构末、第 27–30 章的「与前后章的关系」），每处点名附录 I 与对应的检查项类型。

---

## 12. 风险与回滚

| 风险 | 触发信号 | 应对 |
|---|---|---|
| 回归门禁红 | T10 数字不逐位相等 | 停止，比对中间量；**不许改期望值** |
| 抽象过度 | 某个 adapter 需要改框架才能接 | 反例记入 `PLAN-QIF.md` 附录，**下次再说是否值得抽象**；YAGNI |
| 时间超支 | T3/T4 超过 2 人日 | 先只接轮胎 + KSDD2，焊缝延后（焊缝已有独立脚本产出数字，不阻塞） |
| 双轨漂移 | `labs` 和 `qif` 数字不一致 | 回归门禁即防线；另在 `scripts/verify.sh --with-qif` 里跑一次 |
| 门禁被绕过 | 有人手工改 `run.json` 的 verdict | `evidence.verify()` 的算术一致性检查 |

回滚：P1 全程只新增文件（`qif/`、`configs/`、`taxonomy/`、`qif/tests/`），除 `README.md`/`DELIVERY.md` 两处指针外不改既有文件，`git revert` 单提交即可回到现状。

---

## 13. 完成定义（DoD）

P1 通过的条件，全部满足才算：

1. `pytest qif/tests -q` 全绿，且包含 6 条 adapter 契约断言。
2. `scripts/qif_regression.sh` 输出的数字与 `report/seed*.json` **逐位相同**（轮胎 3 个、分割 3 个、跨域 2 个）。
3. 三条 `--eval-only` 命令各产出一份合法 `run.json`，`evidence.verify()` 通过。
4. 缺工作点的域启动时报 `UncalibratedDomain` 并给出标定命令（**动手验证一次，不只看代码**）。
5. `scripts/verify.sh` 仍绿（书不受影响）。
6. `qif/README.md` 的「接入新数据集 5 步」被第二个人照做一遍不卡住（本阶段用我自己按文档复述验证）。

---

## 附录 A · `configs/tire.yaml`

```yaml
domain: tire
adapter: tire_yolo
root: ../data/interim
taxonomy: taxonomy/tire.yaml
task: detection
model: models/centernet_lite.py:CenterNetLite
input: {size: 480, stride: 4}
splits: {train: train, valid: valid, test: test}
acceptance:
  one_box_per_image_recall: 0.50
operating_point:
  budget: 0.5          # 每图允许假框数
  rule: max_recall_within_budget
  chosen_on: valid
```

## 附录 B · `run.json` 最小示例

```json
{"schema":"qif/run@1","run_id":"2026-12-07T02:10:00+0800-tire-evalonly",
 "git":{"sha":"a670e5f","dirty":false},
 "env":{"python":"3.12.3","torch":"2.15.0+cu132","device":"NVIDIA GB10"},
 "data":{"tire":{"manifest_sha":"c7c4cadc…","n_files":1905}},
 "seeds":[0],
 "results":[{"task":"detection","domain":"tire/test","n":{"images":381,"defects":381},
   "metrics":{"map50":0.3004,"recall@0.5fppi":0.0709,"top1":0.3123},
   "per_class":{},"at_operating_point":{"threshold":0.49291,"fppi":0.2126},
   "extras":{"by_size":{}},"data_sha":"c7c4cadc…"}],
 "acceptance":{"criteria":{"one_box_per_image_recall":0.5},
   "measured":{"one_box_per_image_recall":0.3123},"verdict":"fail","gap":-0.1877},
 "artifacts":[{"role":"checkpoint","path":"labs/10-detection-train/artifacts/seed0/best.pt","sha256":"…"}]}
```

## 附录 C · 加一个新数据集的 5 步（`qif/README.md` 的正文）

1. 写 `taxonomy/<domain>.yaml`：定 `type`（box/measure/structure）、类名、指标名。
2. 写 `qif/adapters/<domain>.py`：实现 `splits/sample/manifest` 三个方法，约 60 行；坐标在这里换算成归一化 `xyxy`。
3. 加 `configs/<domain>.yaml`：指 adapter、root、taxonomy、task。
4. `python -m qif.runner --config configs/<domain>.yaml --calibrate`：在 valid 上定工作点，写 `ops/<domain>.json`。
5. `python -m qif.runner --config configs/<domain>.yaml --eval-only`：跑评估，写证据包，`evidence.verify()` 自动校验。

**没写第 4 步的域跑不起来**——这是设计，不是遗漏。


---

## 14. 执行进度（2026-12-07）

| 任务 | 状态 | 证据 |
|---|---|---|
| T1 schema | 完成 | `qif/schema.py`，17 测试 |
| T2 taxonomy | 完成 | 三份 YAML；发现「同域两种粒度」是真需求，`check_kind` 因此改为逐类校验 |
| T3 轮胎 adapter | 完成 | 1901 张可用；缺 label 的图实测是 **4 张**（不是书里写的 3 张），118 个框越界需裁剪 |
| T4 焊缝 / KSDD2 adapter | 完成 | 24407（18407/6000）、1004（110/894），与旧实验逐位一致 |
| T5 检测评估器 | 完成 | 与 `labs/10/eval.py` 的 parity 测试四项全等 |
| T6 分割评估器 | 完成 | 与 `labs/11` 的 parity 五项全等；三个种子 Dice 0.6504 / 0.5853 / 0.5207 复现 |
| T7 工作点 | 完成 | 缺标定即 `UncalibratedDomain`，已实测 |
| T8 证据包 | 完成 | verdict 被手改会被 `verify()` 抓出 |
| T9 runner | 完成 | 三条 `--eval-only` 均产出可校验的证据包 |
| T10 回归门禁 | 完成（检测 + 跨域） | 三个种子 mAP/top1/召回逐位复现；跨域 0.824 / 0.573 复现 |
| T11 文档 | 完成 | `qif/README.md` 五步接入 + 三条「不做」 |
| T12 收尾 | 完成 | `verify.sh --with-qif` 会跑 120 个测试（书本体仍只需 15 秒）；CI 的 framework job 跑其中不需要 torch 与数据的 70 个（30 个跳过） |
| P2-a 规则库 | 完成 | 三种任务各三到四条规则，含朴素 `fixed_0.5`；`operating.doc()` 存全表与相对基准的差，`require_doc()` / `verify()` 两头都拒绝单规则标定 |
| P2-b 多 seed | 完成 | `seeds:` 或 `--seeds`；逐 seed 结果 + `aggregate`（mean/sd/min/max），判据作用于均值；声称多 seed 却没有 spread 块会被 `verify()` 拦下 |
| P2-c 验收判据 | 完成 | `qif/acceptance.py`：判据带 `source`，verdict/gap 只在 `evaluate()` 一处算，`require_sources()` 把「这个 0.5 哪来的」变成启动错误 |

### P1 收尾时的状态

- 81 个测试：schema 17、taxonomy 10、adapter 契约 22、检测 parity 6、分割 parity 5、
  工作点与证据 12、回归门禁 9（含检测标定选点）。
- 回归门禁覆盖：检测三种子（mAP/top1/召回）、分割三种子（Dice/过杀）、跨域两个 AUC、
  以及检测标定的选点（0.49291）。
- 三种任务现在都能 `--calibrate`：检测走误报预算扫描（每图假框数），图像级走合格图分位数，
  分割走过杀预算内最大 Dice。检测的选点复现 labs 的 0.49291（测试 `test_detection_calibration_matches_lab`）。

### 执行中发现的三个事实（已回写书里）

1. **缺 label 的图是 4 张，不是 3 张。** `labs/10` 按「每 split 的图数 vs label 数」计数，看不出哪张图缺 label；adapter 逐图比对后是 train 3 + valid 1。那 4 张当时是以「零个框」进训练的，等于在全是缺陷品的集合里教模型认健康轮胎。`drop_unlabelled=False` 保留旧行为只服务回归门禁。
2. **118 个框（约 6%）越出图像边界**，须裁剪；不裁剪整份数据加载会抛错，静默裁剪则没人知道边界上有多少框被改过。
3. **跨域那组数是错的**：初版 `score_cross.py` 漏了训练用的 `(x-0.5)/0.25`。同一权重、同一批图，焊缝 AUC 从 0.870 修到 0.824，KSDD2 从 0.792 修到 **0.573**。第 23 章已改，并在正文里写明这次翻车——它本身就是「预处理不一致会被当成域差」的实例。

---

## P3 探针二：把异常分数交给框架（2026-12-08）

第 21 章讲 PatchCore，而框架此前只能评别人算好的分数（`image_level` 评估器），自己
不会算。P3 的「模型族通用化」要不要开，先看把它做成一个模型要花多大代价。

**做了什么**

- `qif/models/patchcore.py`：Lab 12 的 76 行脚本变成带参数的模型。记忆库（bank）
  可存盘、可换 coreset 方法（默认 k-center，随机抽样留作对照）、`provenance` 记下
  用了哪 40 张正常图、图像尺寸、特征参数，以及**建库时的数据哈希**。
- 阈值仍然不在这里：`qif.operating` 从候选规则里选，并把落选的写进证据包。
- `qif/infer.py`：`load_gray`（保 16 位）、`fit_patchcore`（只用正常样本，正样本丢弃）、
  `infer_patchcore_scores`。
- `qif/runner.py`：`score.source: patchcore` 时 `--calibrate` 建库并绑定数据哈希，
  `--eval-only` 加载并**拒绝**哈希不符的旧库；证据包里多一件 `patchcore_bank` 产物。
- `configs/weld_patchcore.yaml`：同一份焊缝数据、同一任务、同一条 0.70 验收线，
  与 `configs/weld.yaml` 的唯一差别是分数从哪来。

### 与 Lab 12 逐位对账（`qif/tests/test_patchcore.py`）

| 量 | 书 / Lab 12 | 框架 |
|---|---|---|
| 相位每偏 1 px | 0.486 | 0.486 |
| 一整周期（6 px） | 1.986 | 1.986 |
| 35% 断线的最大位移 | 0.151 | 0.151 |
| 正常图 p50 | 0.093 | 0.093 |
| 异物 AUROC | 1.000 | 1.000 |
| 断线 AUROC | 0.575 | **0.573** |
| 库只有 3 张时正常 p50 | 0.174 | 0.174 |

断线那一格差 0.002：25×30 次比较里有一两对近并列换了序（本实现用 float64 算
`sqrt(2−2a·b)`，Lab 用 float32 展开范数）。测试写成 ±0.01 并写明原因，不假装到第三位。

**顺带修了一个真实缺陷**：局部均值相减后，平坦区域的 patch 范数为 0，归一化得到零向量，
而零向量与自身的距离是 √2——也就是说「一片什么都没有的正常区域」会被判成最异常。
现在把零范数 patch 映射到全 1 方向（高频块的元素和约为 0，与其正交）：平对平 = 0，
平对纹理仍 = 1.41。焊缝图里有大片低对比区域，这个修复不是理论洁癖。

### 真实焊缝上的结果：AUC 0.3549（低于瞎猜）

`--eval-only` 在 test split 上（600 正常 / 1,843 缺陷）：**AUC 0.3549，验收 FAIL，
gap −0.3451**；5% 误报预算下召回 0.0417。

按文件夹看分数中位数：

| 文件夹 | n | 均值 | p50 | p99 |
|---|---|---|---|---|
| NoDifetto | 600 | 0.4493 | 0.4492 | 0.4721 |
| Difetto1 | 765 | 0.4487 | **0.4424** | 0.7419 |
| Difetto2 | 632 | 0.4835 | **0.4451** | 1.4142 |
| Difetto4 | 446 | 0.4496 | **0.4447** | 0.4673 |

三个缺陷文件夹的**中位数都比正常图低**，只有 Difetto2 的极端尾巴冲得很高。机制是：
本数据集里的缺陷多为「本该有纹理的地方没有了」（未熔透、气孔），这类改动让 patch 更接近
平坦方向，于是分数**下降**；而评估器只假设「越高越异常」，把降低当成正常。

这不是实现错——同一份实现在合成帘线上复现了 1.000 与 0.575。它说明的是：
**异常分数是有方向的，方向由缺陷的形态决定，而不是由算法决定。**

**对 P3 的影响**：要通用化异常检测，先得把评分定义成双向的（偏离正常有多远，而不是
「比正常更异常多少」），并给出对应的验收线。这条不做，框架会把一整类「缺失型」缺陷
系统性地排在最后——这比不做更糟，因为它会给出一个绿色验收。
