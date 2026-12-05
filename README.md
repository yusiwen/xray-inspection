# 轮胎 X 光缺陷检测：从零到上线

一本中文教学书：从认识轮胎与缺陷开始，一步步造出能进轮胎厂产线的 X 光缺陷检测系统。

面向的读者是会一点 Python、没做过工业视觉、也没在轮胎厂待过的人。全书按真实项目的顺序组织——先认识对象，再学测量，再处理数据，然后才是算法，最后是评测、系统、上线与合同。

## 现状

结构（36 章 / 8 部分 / 16 个 Lab / 7 个附录）与每章的要点清单已定，正文待写。当前进度与"计划 / 实测"的区分见 [`src/index.md`](src/index.md)。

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
python3 scripts/probe.py              # 计数 + 结构检查
python3 scripts/probe.py --progress   # 顺手重写附录 G 的进度表
```

从目录树数出章节数、Lab 数、计划与实测字数，检查 `SUMMARY.md` 的链接是否都能打开、每张表的竖线数是否与表头一致。退出码非零即有缺陷。

**进度不手写。** 每章页首的 `**状态**` 是唯一的人工输入，[附录 G · 书写进度](src/appendix/progress.md) 里的表由 `--progress` 生成，页面上标了生成区间，手改会被下次生成覆盖。

## 约定

正文中文，代码与路径英文。每条事实标注来源类型（实测 / 算术 / 引用 / 常识 / 判断），每个数字都能指回它的出处。细则见[写作与格式约定](src/appendix/conventions.md)。
