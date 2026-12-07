# 第 26 章 · 九段架构与配置驱动

> - **状态**: 已复核 — 冷读挑过 14 处，其中 14 处改动正文
> - **读者起点**: 想直接写一个 train.py
> - **读完能做什么**: 能画出九段管线的输入输出契约，并把规格、检查项、阈值全部外置成配置
> - **计划篇幅**: 约 3600 字（计划值，非实测）
> - **本章 Lab**: 无（本部分的其他章节有 Lab）

## 这一章讲什么

你从第 24、25 章出来时，手上是一堆能跑的脚本：一个切片器、一个检测器、一个测量函数、一张写在 Excel 里的阈值表。它们在 notebook 里都能跑通，但离「明早开机就能用」差一件事——没有任何一段知道下一段要什么。切片器吐出一个目录，检测器指望一个数组；检测器吐出一串框，判定函数指望一个数。于是每接一段，就有一次手写胶水代码，而胶水是不进测试、不进版本、也不进任何文档的。

这一章给三样东西：九段管线的输入输出契约（谁给谁什么、坏了谁重试）、三层配置的字段清单（设备、规格、检查项），以及一次判定要留下哪些记录才能回放。这三样都不产生任何一行算法代码，但它们决定了你从第 27 章开始能不能一天加一个检查项，还是每加一个就动一次主流程。

判断这一章有没有做对，只有一条标准：**加一个新规格只改配置，加一个新检查项只加一个文件，且都不需要碰其他段的代码**。做不到，就说明某处把「这一段该知道的事」泄漏到了别的段里。

## 要点

- [ ] 九段：采集 → 预处理 → ROI 划分 → 切片 → 三路算法 → 证据融合 → 轮胎级判定 → 复核 → 集成
- [ ] 每段的契约：输入类型、输出类型、失败模式、谁负责重试
- [ ] 为什么要“检查项”这一层：它是业务语言与算法之间唯一稳定的接口
- [ ] 配置三层：设备层（像素当量、增益）、规格层（模板、ROI、公差）、检查项层（算法、阈值、等级）
- [ ] 一次判定的完整记录：输入、中间产物、命中的规则、最终结论，可回放
- [ ] 服务拆分：单进程够用还是必须拆；拆的判据是故障域而不是时髦
- [ ] 目录与命名：一屏能看懂的树，比漂亮的架构图有用
- [ ] 扩展点只留两个：新检查项、新规格。其他都不许提前抽象

### 要点 1 · 九段：采集 → 预处理 → ROI 划分 → 切片 → 三路算法 → 证据融合 → 轮胎级判定 → 复核 → 集成

这九个名字是后面所有讨论的坐标系。前四段把一张原始图变成一批「可以问问题」的小块：采集（acquisition）从探测器拿帧并配上元数据，预处理（preprocessing）做平场校正、去噪、灰度归一，ROI 划分按规格模板切出胎冠、胎侧、胎圈各区，切片（tiling）把长条图切成模型能吃的块。中间一段是三路性质完全不同的算法：A 类纹理异常、B 类几何测量、C 类层序规则，它们共用输入，不共用输出格式。后四段把一个数变成一个动作：融合把各检查项的证据合成结论，轮胎级判定决定合格、不合格还是待复核，复核让人改判并留下理由，集成把结论变成 PLC 信号和 MES 记录。图 26-1 把这九段排成三组，并在每段下面写了它的典型失败。

<figure>
<svg viewBox="0 0 820 430" width="100%" role="img" aria-label=" 九段管线 ">
<text x="44" y="40" font-size="13" fill="currentColor">组 1 · 把原图变成可问问题的区域</text>
<rect x="44" y="50" width="196" height="68" fill="currentColor" fill-opacity="0.10" stroke="currentColor" stroke-width="1.4"/><rect x="56" y="63" width="9" height="9" fill="none" stroke="currentColor" stroke-width="1.2"/><text x="74" y="73" font-size="13" fill="currentColor">1 采集</text><text x="56" y="100" font-size="12" fill="currentColor" opacity="0.85">失败：触发丢失、双帧</text>
<rect x="296" y="50" width="196" height="68" fill="currentColor" fill-opacity="0.10" stroke="currentColor" stroke-width="1.4"/><rect x="308" y="63" width="9" height="9" fill="currentColor"/><text x="326" y="73" font-size="13" fill="currentColor">2 预处理</text><text x="308" y="100" font-size="12" fill="currentColor" opacity="0.85">失败：平场过期、局部过曝</text>
<rect x="548" y="50" width="196" height="68" fill="currentColor" fill-opacity="0.10" stroke="currentColor" stroke-width="1.4"/><rect x="560" y="63" width="9" height="9" fill="none" stroke="currentColor" stroke-width="1.2"/><text x="578" y="73" font-size="13" fill="currentColor">3 ROI 划分</text><text x="560" y="100" font-size="12" fill="currentColor" opacity="0.85">失败：规格未知、配准失败</text>
<path d="M 744 84 H 772 V 130 H 26 V 194 H 40" fill="none" stroke="currentColor" stroke-width="1.2" marker-end="url(#a261)"/>
<text x="44" y="152" font-size="13" fill="currentColor">组 2 · 从块到证据</text>
<rect x="44" y="162" width="196" height="68" fill="currentColor" fill-opacity="0.10" stroke="currentColor" stroke-width="1.4"/><rect x="56" y="175" width="9" height="9" fill="currentColor"/><text x="74" y="185" font-size="13" fill="currentColor">4 切片</text><text x="56" y="212" font-size="12" fill="currentColor" opacity="0.85">失败：坐标算错（静默）</text>
<rect x="296" y="162" width="196" height="68" fill="currentColor" fill-opacity="0.10" stroke="currentColor" stroke-width="1.4"/><rect x="308" y="175" width="9" height="9" fill="none" stroke="currentColor" stroke-width="1.2"/><text x="326" y="185" font-size="13" fill="currentColor">5 三路算法</text><text x="308" y="212" font-size="12" fill="currentColor" opacity="0.85">失败：权重未加载、显存不足</text>
<rect x="548" y="162" width="196" height="68" fill="currentColor" fill-opacity="0.10" stroke="currentColor" stroke-width="1.4"/><rect x="560" y="175" width="9" height="9" fill="currentColor"/><text x="578" y="185" font-size="13" fill="currentColor">6 证据融合</text><text x="560" y="212" font-size="12" fill="currentColor" opacity="0.85">失败：缺一路证据、规则冲突</text>
<path d="M 744 196 H 772 V 242 H 26 V 306 H 40" fill="none" stroke="currentColor" stroke-width="1.2" marker-end="url(#a261)"/>
<text x="44" y="264" font-size="13" fill="currentColor">组 3 · 从证据到动作</text>
<rect x="44" y="274" width="196" height="68" fill="currentColor" fill-opacity="0.10" stroke="currentColor" stroke-width="1.4"/><rect x="56" y="287" width="9" height="9" fill="currentColor"/><text x="74" y="297" font-size="13" fill="currentColor">7 轮胎级判定</text><text x="56" y="324" font-size="12" fill="currentColor" opacity="0.85">失败：配置版本不一致</text>
<rect x="296" y="274" width="196" height="68" fill="currentColor" fill-opacity="0.10" stroke="currentColor" stroke-width="1.4"/><rect x="308" y="287" width="9" height="9" fill="none" stroke="currentColor" stroke-width="1.2"/><text x="326" y="297" font-size="13" fill="currentColor">8 复核</text><text x="308" y="324" font-size="12" fill="currentColor" opacity="0.85">失败：复核超时、复核员不在</text>
<rect x="548" y="274" width="196" height="68" fill="currentColor" fill-opacity="0.10" stroke="currentColor" stroke-width="1.4"/><rect x="560" y="287" width="9" height="9" fill="none" stroke="currentColor" stroke-width="1.2"/><text x="578" y="297" font-size="13" fill="currentColor">9 集成</text><text x="560" y="324" font-size="12" fill="currentColor" opacity="0.85">失败：网络断、PLC 忙</text>
<text x="44" y="378" font-size="12" fill="currentColor">实心方块：确定性段，出错是 bug，不重试　　空心方块：外部依赖段，要超时、重试、降级</text>
<text x="44" y="404" font-size="12" fill="currentColor" opacity="0.8">每段下面是它的典型失败，逐条取自本章第 2 条的契约表</text>
<defs>
<marker id="a261" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
<path d="M0,0 L10,5 L0,10 Z" fill="currentColor"/>
</marker>
</defs>
</svg>
</figure>

图 26-1 · 九段按三段一组读，组与组之间只过一种东西（块、证据、结论）；每段下面那句是它的典型失败。



九段里只有四段的输出是确定性的——预处理、切片、融合、判定；另外五段各有外部依赖：ROI 靠规格配置，采集靠探测器，算法靠权重与显存，复核靠人，集成靠 PLC 与网络。

这个区分不是分类癖，它决定重试策略：**确定性段出错是 bug，重试只会把 bug 藏起来**；外部依赖段出错是常态，必须有重试、超时和降级。所以确定性函数不接 retry 装饰器，外部调用一律带超时。

节拍上你只有 20–30 秒{R8}，而其中真正属于算法的只有几秒。一张整幅展开图（第 5 章）走完前三段约 2 秒，切出两三百个 tile，三路算法在当时的主流单卡上 3–8 秒，融合与判定不到 10 毫秒（判断：这四个数是我按一张整幅图加单卡推理的配置估的，图更大或 tile 更密就要重算），剩下的时间是传图、写盘和等人。比例关系很少变：**时间几乎全花在切片与推理，判定本身便宜到可以反复重算**——这一点是第 31 章敢做「改判后立即重算全部检查项」的前提。

### 要点 2 · 每段的契约：输入类型、输出类型、失败模式、谁负责重试

契约不是文档，是函数签名加一条约定：**失败必须显式，不许用空结果表示失败**。

这张表就是接口文档：字段名即代码里的键名，`{}` 里是必带字段，改字段要改这张表。

| 段 | 输入（字段：类型） | 输出（字段：类型） | 典型失败 | 谁重试 |
|---|---|---|---|---|
| 采集 | 触发 `{tire_id: str, ts: ISO8601, station: str, spec_id: str}`；原始帧 `uint16[H, W]` | 图像 `{tire_id, path: str, ts, exposure_ms: int, flatfield_version: str}` | 触发丢失、双帧、图未落盘 | 采集服务自己重试一次，仍失败写「本胎无图」 |
| 预处理 | 原始图；设备层 `{pixel_scale_x, pixel_scale_y, gain, flatfield_version}` | `float32[H, W]`；质量标记 `{saturated: float, contrast: float, ff_version: str}` | 平场模板过期、局部过曝 | 不重试，标质量标记交给判定 |
| ROI 划分 | 预处理图；规格层 `{roi, template_version}` | 区域表 `[{name: str, rect: [x0, y0, x1, y1], mask_ref: str}]` | 规格未知、配准失败 | 规格服务补齐配置后重跑本段 |
| 切片 | ROI 图；切片参数 `{tile_px: int, stride_px: int, overlap: float}` | `tiles[{path: str, x, y, w, h, region: str, touches_edge: bool}]` + 坐标索引 | 坐标算错（静默错误） | 不重试，靠单元测试钉住坐标 |
| 三路算法 | tile 索引；检查项层 `{algo: {module, version, params}}` | 证据 `[{item_id: str, field: str, value: float, unit: str, loc: {box: [x, y, w, h]}, conf: float}]` | 权重加载失败、显存不足、超时 | 队列重试一次（显存不足降到半批），仍失败降级为部分检查 |
| 证据融合 | 各检查项的证据 | 检查项结论 `{item_id, field, value, nominal, tol, over: bool, grade: str, rule_hit: [str]}` | 缺一路证据、规则冲突 | 不重试，可重放 |
| 轮胎级判定 | 检查项结论；等级表；配置哈希 | `{verdict: OK/NG/REVIEW, basis: [item_id], config_hash: str}` | 配置版本不一致 | 不出结论，按记录里的快照重算 |
| 复核 | 待复核记录 | `{final: OK/NG, reason: str, operator: str, ts: ISO8601}` | 复核超时、复核员不在 | 按策略放行或拦停，并留记录 |
| 集成 | 最终结论 | `{plc_signal: str, mes_record_id: str}` | 网络断、PLC 忙 | 幂等重发，本地队列不丢 |

三条原则，每一条都对应一种我见过的真实事故；再加一条测试把它们钉住。

**一、跨段只传可序列化的东西。** 同进程内传 ndarray 可以，但一旦这段要挪到另一台机器，你就是重写。所以边界一律 JSON 或文件路径加索引：tile 存盘，传的是路径和坐标；证据传的是数值加位置，不是掩膜。

**二、空结果与失败必须不同类型。** 这是最容易违反的一条。一个返回 `[]` 的算法模块，上层无法区分「没检出缺陷」和「模型没加载」。产线上这个区别就是放行与拦停的区别。做法很土但有效：返回值一律是 `{ok, items, error}` 三元结构，`ok=False` 时判定段必须把该检查项标成「未检查」，而不是「通过」。**「未检查」的检查项一律进待复核队列，由人决定放行还是拦停**——这一句是第 33 章 fail-safe 的根，写在检查项层，不是写在判定代码的 if 里。

**这条约定要用一条端到端测试钉住。** 做法是造一张合成图，让九段完整跑一遍，然后逐段注入失败：把权重文件改名（三路算法失败）、把规格 id 写成一个不存在的值（ROI 划分失败）、把 PLC 的地址指向一个拒绝连接的口。每一次都断言两件事——记录里该检查项的状态是「未检查」，最终结论不是「合格」。这条测试比任何架构文档都管用，因为它在每次提交时都会提醒你：失败路径还通不通。

**三、重试只发生在幂等段。** 采集重试一次会拿到第二张图，两张不一样，所以重试要带「丢弃前一张」的语义；集成重试必须幂等，同一个 `tire_id` 重发两次，MES 那边只能记一条。判定段永不重试——它没有外部依赖，出错就是代码错。

### 要点 3 · 为什么要“检查项”这一层：它是业务语言与算法之间唯一稳定的接口

质检员那句话长这样：「带束层接头的开口，两端距离超过 0.5 mm 判不合格；不到 0.5 但大于 0.3 的记下来给我们看。」这句话里有四件东西：一个部位、一个被测量的量、一个阈值、一个等级。算法那边只有一个输出：一个数。

检查项（inspection item）就是这两边中间的那一行记录。它同时被三种人读：质检员读它的名字和公差，算法读它的模块名和参数，复核界面读它的等级与依据文字。写成 YAML 大概是这样：

```yaml
item_id: splice_opening
name: 带束层接头开口
class: B
algo: {module: geometry.splice, version: "1.4.0", params: {edge_contrast: 12}}
rules:
  - {field: opening_mm, nominal: 0.0, tol: 0.5, unit: mm, grade: block}
  - {field: opening_mm, nominal: 0.0, tol: 0.3, unit: mm, grade: review}
```

省掉这一层会怎样，三个后果都能在验收会上被客户指出来。

**验收无法逐项进行。** 客户问「开口这个检查项召回多少」，你只能答「整体 mAP 0.87」。而 B 类检查项的验收本来就该是「超差判定一致率」，不是 mAP（第 24 章）。

**误报无法归因。** 误报预算要按来源分配（第 27 章给七类来源），没有检查项这一级，你不知道该砍哪一类，只能全局抬阈值，然后漏检。

**复核界面无法组织。** 界面按检查项分行，一行一个部位、一个数值、一个阈值。只有一堆框和置信度，复核员就得自己在图上找，第 31 章说的「一键改判」也无处落脚。

**两个反例。** 用缺陷类别名当接口（`blister`）——同一类气泡在胎冠和胎侧的检查项不同、公差不同，第二个规格上线就崩；用算法名当接口（「YOLO 那一路」）——换模型时验收文档要重写，因为接口名字里带着实现。

### 要点 4 · 配置三层：设备层（像素当量、增益）、规格层（模板、ROI、公差）、检查项层（算法、阈值、等级）

三层的划分标准不是「谁的数据」，是**变更频率与维护人**：设备层随探测器与标定变，规格层随新规格上线变，检查项层随算法与质量标准变，三个岗位各管一个文件。

| 层 | 文件 | 谁维护 | 变更频率 |
|---|---|---|---|
| 设备层 | configs/devices/X1.yaml | 设备工程师 | 换探测器、重新标定时 |
| 规格层 | configs/specs/205-55R16.yaml | 工艺员 | 新规格上线、工艺调整 |
| 检查项层 | configs/items/cord_geometry.yaml | 算法与质量 | 换算法、调阈值 |

每层字段如下，「约束」列就是加载时要校验的东西。

**设备层**

| 字段 | 类型 | 约束 | 谁改 |
|---|---|---|---|
| device_id | str | 与文件名一致 | 设备工程师 |
| station | str | 工位号，采集服务按它绑设备 | 设备工程师 |
| pixel_scale_x | float，mm/px | 0.02–0.5，超出即退出（判断：按整幅展开图的常见当量定的护栏） | 设备工程师 |
| pixel_scale_y | float，mm/px | 0.02–0.5，与 x 分开存，不许合成一个标量 | 设备工程师 |
| gain | float | 大于零 | 设备工程师 |
| exposure_ms | int | 与节拍同量级 | 设备工程师 |
| flatfield_version | str | 指向平场模板的文件哈希 | 设备工程师 |
| marker_mask | 多边形列表 | 顶点在图内，每个多边形至少三点 | 设备工程师 |
| angle_bias_deg | float | 角度标定得到的常数偏移（第 28 章末尾） | 设备工程师 |

**规格层**

| 字段 | 类型 | 约束 | 谁改 |
|---|---|---|---|
| spec_id | str | 与文件名一致，如 205-55R16 | 工艺员 |
| roi | [x0, y0, x1, y1] | 落在图内，面积大于零 | 工艺员 |
| regions | [{name, rect}] | 胎冠、胎侧、胎圈各一块，互不重叠 | 工艺员 |
| template_version | str | 指向配准模板（第 13 章） | 工艺员 |
| items | [item_id] | 本规格启用的检查项，禁用即从这里删 | 工艺员 |
| tolerances | {field: {nominal, tol_plus, tol_minus}} | 按规格覆盖检查项层的公差 | 工艺员 |
| splice_zones | 矩形列表 | 接头位置与 ±20 mm 静默区（第 28 章要点 6） | 工艺员 |
| layer_zones | 矩形列表 | 叠层区，方向直方图双峰的排除区（第 28 章要点 6） | 工艺员 |
| edge_px | int | 距 ROI 边界多少像素内不参与几何统计（第 28 章要点 6） | 工艺员 |
| valid_until | date | 到期在复核界面告警，不自动删除 | 工艺员 |

**检查项层**

| 字段 | 类型 | 约束 | 谁改 |
|---|---|---|---|
| item_id | str | 与文件名一致 | 算法 |
| name | str | 业务语言，复核界面原样显示 | 质量 |
| class | A、B、C | 决定验收指标（第 24 章） | 质量 |
| algo | {module, version, params} | version 必须与权重文件一致 | 算法 |
| rules | [{field, nominal, tol, unit, grade}] | grade 取 block、review、watch | 质量 |
| budget_per_thousand | int | 每千条误报配额（第 27 章要点 5） | 质量 |
| calibrated_on | date | 阈值扫描的日期与样本批次 | 算法 |
| evidence_only | bool | 佐证算法置 true，不产生独立报警（第 27 章要点 7） | 算法 |

三个字段值得单独说，因为它们最容易被塞进错误的层。

**像素当量必须分两个方向。** 展开扫描的周向与径向当量很少相等。若周向 0.10 mm/px、径向 0.12 mm/px，图上看起来 22° 的帘线在物理上是 25.9°，偏差 3.9°（算术，tan22° × 1.2 再取反正切）。而帘线角度公差常见是 ±1°–2°，一个 3.9° 的系统误差会把一半合格品判成超差。所以 `pixel_scale` 不是标量，这个错误的代价在第 28 章会具体出现。

**掩膜属于设备层。** 探测器坏点、标尺、铅字标记、条码位置——它们随设备走，不随规格走。放到规格层，你会在每个规格里复制一份，然后有一份忘了改。

**公差属于规格层。** 同一个检查项在两个规格上公差不同是常态，不是例外。

**配置要在加载时校验，不是在使用时。** 每个字段有类型、单位、合理区间，校验失败就在启动时退出并打印哪个文件哪一行，而不是降级运行。少了这层校验，一个手误就变成产线上的静默错误——把 `0.10` 打成 `0.010`，所有长度量都小十倍，所有尺寸类判定全部通过，直到客户拿卡尺量出问题。

合并顺序固定为 device → spec → item，后一层只写差异。判定记录里每层各存一个哈希，再加一个联合哈希（第 5 条），这样「昨天和今天判定不同」能立刻定位到是哪层配置变了。

这三层读成一个字典是二十来行的函数：加载、校验、合并、算哈希，任何一层缺字段就在启动时退出。

```python
import json
import hashlib
import pathlib
import tempfile

REQUIRED = {"device": ["device_id", "pixel_scale_x", "pixel_scale_y"],
            "spec": ["spec_id", "roi"],
            "item": ["item_id", "rules"]}


def config_hash(*layers):
    """三层按 device -> spec -> item 进哈希；第 28 章的 Lab 用的是同一个函数。"""
    return hashlib.sha256(json.dumps(layers, sort_keys=True, ensure_ascii=False)
                          .encode("utf-8")).hexdigest()[:12]


def load_config(device_path, spec_path, item_path):
    """三层合并：后一层只覆盖它写了差异的键。"""
    layers = []
    for name, path in (("device", device_path), ("spec", spec_path), ("item", item_path)):
        cfg = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
        missing = [k for k in REQUIRED[name] if k not in cfg]
        if missing:                                  # 缺字段在启动时炸，不在产线上炸
            raise SystemExit("%s: 缺字段 %s" % (path, missing))
        layers.append(cfg)
    sx, sy = layers[0]["pixel_scale_x"], layers[0]["pixel_scale_y"]   # 手误最贵的两个字段
    if not 0.02 <= sx <= 0.5 or not 0.02 <= sy <= 0.5:
        raise SystemExit("%s: 像素当量越界 x=%r y=%r" % (device_path, sx, sy))
    merged = {}
    for cfg in layers:                               # device -> spec -> item，后写覆盖先写
        merged.update(cfg)
    merged["config_hash"] = config_hash(*layers)
    merged["layer_hashes"] = {n: config_hash(c) for n, c in
                              zip(("device", "spec", "item"), layers)}
    return merged


if __name__ == "__main__":
    # YAML 与 JSON 同构，这里用 JSON 读只为省一个 PyYAML 依赖；生产里换成 yaml.safe_load 只改一行
    DEVICE = {"device_id": "X1", "pixel_scale_x": 0.10, "pixel_scale_y": 0.10, "marker_mask": []}
    SPEC = {"spec_id": "205-55R16", "roi": [0, 0, 320, 320], "template_version": "t-3"}
    ITEM = {"item_id": "cord_geometry", "name": "帘线角度与间距", "class": "B",
            "algo": {"module": "cord_geometry",
                     "params": {"win_px": 31, "min_coherence": 0.35, "bend_tol_deg": 3.0,
                                "min_area_px": 400, "merge_gap_px": 24}},
            "rules": [{"field": "angle_deg", "nominal": 22.0, "tol": 1.5, "unit": "deg", "grade": "block"},
                      {"field": "pitch_mm", "nominal": 1.40, "tol": 0.15, "unit": "mm", "grade": "block"},
                      {"field": "bend_max_deg", "nominal": 0.0, "tol": 3.0, "unit": "deg", "grade": "review"}]}
    d = pathlib.Path(tempfile.mkdtemp())
    paths = []
    for name, cfg in (("device", DEVICE), ("spec", SPEC), ("item", ITEM)):
        p = d / (name + ".json")
        p.write_text(json.dumps(cfg), encoding="utf-8")
        paths.append(p)
    merged = load_config(*paths)
    print("config_hash=%s  pixel_scale_x=%s  spec=%s  item=%s"
          % (merged["config_hash"], merged["pixel_scale_x"], merged["spec_id"], merged["item_id"]))
    paths[0].write_text(json.dumps(dict(DEVICE, pixel_scale_x=0.010)), encoding="utf-8")
    try:
        load_config(*paths)                          # 手误漏一个小数点，启动就退出
    except SystemExit as e:
        print("拒绝启动:", e)
```

跑一次，两行输出（实测，python3 3.12）：

```text
config_hash=5d369ae39747  pixel_scale_x=0.1  spec=205-55R16  item=cord_geometry
拒绝启动: <临时目录>/device.json: 像素当量越界 x=0.01 y=0.1
```

那个哈希不是随手填的：三个字典就是第 28 章 Lab 里的 `DEVICE`、`SPEC`、`ITEM`，所以第 28 章那条判定记录里的 `config_hash` 也是 `5d369ae39747`——你可以拿两章的值对一下，对不上，说明其中一处的配置被改过。**你宁可启动失败，也不要带着一个差十倍的当量跑三个月。**

### 要点 5 · 一次判定的完整记录：输入、中间产物、命中的规则、最终结论，可回放

记录的目的只有一个：**三个月后有人问「这条为什么判不合格」，你能在不猜的情况下答出来。**

要存的东西不多，但缺一项就废：

| 字段 | 内容 | 为什么不能省 |
|---|---|---|
| tire_id 与时间 | 全局唯一 | 追溯的入口 |
| 原图指纹 | 路径 + sha256 | 图被覆盖或挪走时还能证明用的是哪张 |
| 配置哈希 | 三层各自的 12 位哈希 + 一个联合哈希 | 判定差异能归因到配置变更 |
| 各段产物 | tile 索引、每路证据的落盘路径 | 复核界面要放大看，就要原图和中间产物 |
| 检查项结论 | 字段、数值、阈值、单位、是否超差、等级 | 「依据」就是这一行，不是一句自然语言 |
| 命中规则 | 哪条后处理规则删了什么、白名单命中了哪条 | 误报分析全靠它 |
| 结论与改判 | 系统结论、人的结论、理由、时间 | 改判数据是唯一的高质量困难样本来源（第 31 章） |

判定结果写成 JSON，一次一条，落到按日期分目录的文件里。

**回放（replay）** 的定义要写死：给定原图与配置快照，重跑九段，确定性段的输出必须逐字节一致（用一个断言检查），模型段在同权重、同推理库版本下允许末位浮点差。做不到逐字节一致，说明你在某处用了随机数、时间戳或全局状态——这三样都是缓存污染的老来源。

**结论永久留，中间产物按策略留。** 一条判定记录的 JSON 只有几 KB，可以全部留着；中间产物（tile、热图、掩膜）是几百 MB，留三十天足够覆盖绝大多数追溯。两者的保留期分开配——用结论的保留期管中间产物，磁盘会在第三个月满。

反例很贵：只存了「不合格」和一张缩略图。半年后客户抽检，问这批为什么判不合格，你打开记录，只有一个红框和 0.83 的置信度，说不出量到了多少、阈值是多少、用的哪版模板。于是整批货回去复检——复检的是货，丢的是系统的可信度。

### 要点 6 · 服务拆分：单进程够用还是必须拆；拆的判据是故障域而不是时髦

先给结论：**一个工位、一个规格的项目，单进程加一个推理子进程就够。** 理由是算术：节拍 20–30 秒{R8}，一张图从进到出几秒，余量大到可以容忍偶尔的垃圾回收停顿。这时候上六个微服务，换来的是服务发现、消息重复、跨服务追踪，三样都要人维护。

拆的判据是**故障域（failure domain）**，只有三条：

**一、故障恢复方式不同。** 采集挂了要重启采集进程、重连 SDK；推理挂了要重载权重；判定函数挂了只能改代码。恢复动作不同的东西不该在同一个进程里，否则一个段的内存泄漏会带走全部。

**二、伸缩维度不同。** 推理要 GPU、要按队列深度扩；采集是一比一绑设备。绑在一起，你没法给推理加卡而不动采集。

**三、发布节奏不同。** 模型一周一版，采集驱动一年不动。同进程发布，每次换模型都要停采集。

按这三条筛，一个真实项目最后是五个可执行体：采集、推理服务、判定与融合、复核界面、集成 agent。这五个之间的边界，正好对应九段里那几处外部依赖。

反例：两个人、一个工位，先搭了六个微服务加一个消息队列，三个月里大半时间在做服务注册、重试去重和日志串联，检查项只做了一个。**拆分是为了让故障不扩散，不是为了让人看见你在做架构。**

### 要点 7 · 目录与命名：一屏能看懂的树，比漂亮的架构图有用

目录结构就是架构图的可执行版本，新人应该能在三分钟内找到「哪个文件决定这个阈值」：

```text
tire-xray/
  configs/
    devices/X1.yaml
    specs/205-55R16.yaml
    items/cord_geometry.yaml
  src/
    capture/ preprocess/ roi/ tiling/ algos/ fuse/ decide/ review/ integrate/
  tests/
  runs/2026-12-06/T000123/
```

四条命名规则，每条都能省掉一次翻代码。

**目录名等于段名。** 九段的名字就是九个目录，不许出现 `utils`、`common`、`core` 这种谁都能往里放的抽屉。

**一个文件一个职责。** 文件名说清它做什么，`flatfield.py` 只做平场，`tiling.py` 只做切片。需要第三个概念时新建文件，而不是往旧文件加函数。

**run 目录按 tire_id 组织。** 一次判定的所有产物落在 `runs/<日期>/<tire_id>/` 下，回放时不用查数据库。这个目录会长得很快（一张整幅图加工中间产物几百 MB），所以要有一条保留策略，且策略是配置，不是硬编码。

**新人测试。** 找一个没参与的人，把「帘线角度公差」从 1.5° 改成 2.0°：三分钟改对，目录合格；他要问三个问题才找到，说明目录按你的记忆组织。

**配置按三层分目录，文件名就是 id。** `specs/205-55R16.yaml` 与 `spec_id` 一致，`items/cord_geometry.yaml` 与 `item_id` 一致。人能凭记忆找文件，代码能凭 id 找文件，两者不冲突。

### 要点 8 · 扩展点只留两个：新检查项、新规格。其他都不许提前抽象

这句话是纪律，不是建议：**只有两个扩展点，各有固定的接入形状。**

新检查项：写一个模块，实现 `measure(ctx) -> evidence`（输入是图像与配置，输出是可序列化的证据），在 `configs/items/` 加一个 YAML。除此之外不改任何代码——不改融合、不改判定、不改界面。做到这一点，前提是第 3 条那层接口真的存在。

新规格：在 `configs/specs/` 加一个 YAML，填 ROI、模板版本、各检查项的名义值与公差。不改代码、不重训模型（换规格通常也不需要重训，这是第 22 章讲的迁移问题）。

其他一切都不许提前抽象：不要插件系统，不要检查项 DSL，不要事件总线，不要「通用算法注册表」。判据只有一条——**同一个需求出现第二次，才抽象**。第一次出现时的抽象，通常抽错了方向：你按第一个检查项的形状设计 DSL，第三个检查项就需要 DSL 里没有的东西，于是改语法，旧配置全部作废。

反例我见过一次：项目一开始设计了一套「检查项描述语言」，支持阈值、面积、形状三类谓词。第四个检查项需要「与模板残差的相关性」，DSL 表达不了，于是加了一个 `python_expr` 字段——到这步为止，DSL 已经退化成一个带额外语法的 if 语句，而维护它多花了三周。

## 读完后你应该能回答

1. 如果只允许改配置上线一个新规格，你需要哪些字段？
2. 哪一段失败时应该转人工而不是直接放行？
3. 判定记录里哪一项缺了，就再也无法解释「为什么这条判不合格」？

## 与前后章的关系

这一章只搭骨架，不填肉。第 27 章开始逐个检查项往里填：A 类纹理异常、B 类几何度量、C 类层序结构，每章交付一个能挂进 `configs/items/` 的模块加一张误报来源清单。第 31 章用这套骨架把结论合成一个判定并给出复核界面。这套九段架构要落到能接第二个工件的代码上，还需要一份契约：见附录 I。
