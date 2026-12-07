# Summary

[序言 · 这本书要造什么，怎么读](index.md)

- [第 0 部分 · 出发前](start/index.md)
  - [第 1 章 · 你要造的不是一个模型](01-what-you-are-building/index.md)
  - [第 2 章 · 跑通环境，看懂第一张 X 光片](02-environment-and-first-image/index.md)

- [第 1 部分 · 认识对象：轮胎、缺陷与 X 光](part1-tire-and-xray/index.md)
  - [第 3 章 · 轮胎是怎么造出来的](03-how-a-tire-is-made/index.md)
  - [第 4 章 · 缺陷从哪道工序来](04-where-defects-come-from/index.md)
  - [第 5 章 · X 光检测机与图像是怎么生成的](05-the-xray-machine/index.md)
  - [第 6 章 · 灰度到底代表什么](06-what-gray-means/index.md)
  - [第 7 章 · 缺陷分类学：A、B、C 三类](07-defect-taxonomy/index.md)
  - [第 8 章 · 质检员、判定标准与漏检的现实](08-inspectors-and-standards/index.md)

- [第 2 部分 · 图像与测量基础](part2-image-and-measurement/index.md)
  - [第 9 章 · 数字图像、位深与灰度变换](09-digital-image-and-levels/index.md)
  - [第 10 章 · 滤波、增强与噪声](10-filtering-and-flat-field/index.md)
  - [第 11 章 · 频域与方向：帘线是周期信号](11-frequency-and-orientation/index.md)
  - [第 12 章 · 形态学、骨架化与亚像素测量](12-morphology-and-measurement/index.md)
  - [第 13 章 · 配准与模板：一切比对的前提](13-registration-and-templates/index.md)

- [第 3 部分 · 数据工程（决定成败）](part3-data/index.md)
  - [第 14 章 · 采集与元数据：现在省的事以后要还](14-collection-and-metadata/index.md)
  - [第 15 章 · 标注规范与标注质量](15-annotation-spec-and-quality/index.md)
  - [第 16 章 · 切片、回映射与样本配比](16-tiling-and-remapping/index.md)
  - [第 17 章 · 数据版本、隐私与许可](17-versioning-privacy-license/index.md)

- [第 4 部分 · 检测与测量算法](part4-algorithms/index.md)
  - [第 18 章 · 神经网络的最小必要知识](18-neural-net-minimum/index.md)
  - [第 19 章 · 目标检测与小目标](19-object-detection/index.md)
  - [第 20 章 · 分割与像素级输出](20-segmentation-and-measurement/index.md)
  - [第 21 章 · 异常检测与周期纹理的陷阱](21-anomaly-detection/index.md)
  - [第 22 章 · 少样本、合成缺陷与迁移](22-few-shot-synthesis-transfer/index.md)

- [第 5 部分 · 评测：怎么证明它有效](part5-evaluation/index.md)
  - [第 23 章 · 数据集划分：随机划分是个陷阱](23-splitting/index.md)
  - [第 24 章 · 指标：从像素一路算到轮胎](24-metrics/index.md)
  - [第 25 章 · 实验设计、消融与置信区间](25-experiment-design/index.md)

- [第 6 部分 · 把系统造出来](part6-system/index.md)
  - [第 26 章 · 九段架构与配置驱动](26-architecture/index.md)
  - [第 27 章 · A 类检查项实战：异物、杂质、气泡、断线](27-class-a-inspection/index.md)
  - [第 28 章 · B 类实战一：帘线角度、间距与弯曲](28-class-b-cord-geometry/index.md)
  - [第 29 章 · B 类实战二：接头、搭接与带束层偏移](29-class-b-splice-and-belt/index.md)
  - [第 30 章 · C 类实战：层分离与结构判定](30-class-c-layer-structure/index.md)
  - [第 31 章 · 融合、分级、阈值标定与复核界面](31-fusion-and-review-ui/index.md)

- [第 7 部分 · 上线、运维与商业](part7-production/index.md)
  - [第 32 章 · 部署与节拍：把延迟算清楚](32-deployment-and-latency/index.md)
  - [第 33 章 · 集成、故障安全与旁路](33-integration-fail-safe/index.md)
  - [第 34 章 · 上线策略：阴影、分级、放量](34-rollout-strategy/index.md)
  - [第 35 章 · 漂移、巡检与长期维护](35-drift-and-maintenance/index.md)
  - [第 36 章 · 项目、合同与竞争定位](36-project-contract-competition/index.md)

---

# 附录

- [写作与格式约定](appendix/conventions.md)
- [附录 A · 术语表（中英对照）](appendix/glossary.md)
- [附录 B · 检查项—算法—指标对照表](appendix/inspection-map.md)
- [附录 C · 公开数据集清单与许可](appendix/datasets.md)
- [附录 D · 阅读清单：论文、标准与专利](appendix/reading.md)
- [附录 E · 16 周学习计划](appendix/plan.md)
- [附录 F · 失败模式案例集](appendix/failures.md)
- [附录 G · 书写进度](appendix/progress.md)
- [附录 H · 质量门禁](appendix/gate.md)
- [附录 I · 把 Lab 变成生产线骨架：契约、证据包与回归门禁](appendix/framework.md)
