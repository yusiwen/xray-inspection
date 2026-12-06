#!/usr/bin/env bash
# 多 seed 重跑 Lab 10：seed 1、2 先跑，seed 0 最后跑。
# 顺序有讲究：lab10_train.py 每次都覆写 report/metrics.json 与 report.md，
# 让 seed 0 收尾 = 主报告仍是书里引用的那一次，同时它也是「改动前后同数」的核对。
set -euo pipefail
# 脚本在 scripts/ 下，仓库根是它的上一级（写 ../.. 会跳到仓库外面去，
# 那样 cd 失败但被 grep 吞掉，看起来像「跑完了」）。
cd "$(dirname "$0")/.."
ROOT=$PWD
LAB="$ROOT/labs/10-detection-train"
PY="$ROOT/.venv/bin/python"
[ -d "$LAB" ] || { echo "找不到 $LAB"; exit 1; }
[ -x "$PY" ] || { echo "找不到 $PY"; exit 1; }

for S in 1 2 0; do
  echo "=== seed $S start $(date +%H:%M:%S) ==="
  cd "$LAB"
  env -u PYTHONPATH "$PY" lab10_train.py \
      --data ../../data/interim --epochs 60 --batch 12 --lr 0.0005 --width 64 \
      --seed "$S" --out "artifacts/seed${S}"
  # metrics.json 落在 --out 目录（artifacts/seedN/），不在 report/ 下；
  # 第一次拷错的正是这里，导致三个 seed 的汇总全是同一份旧文件。
  cp "artifacts/seed${S}/metrics.json" "report/seed${S}.json"
  echo "=== seed $S done $(date +%H:%M:%S) ==="
done
echo ALL_SEEDS_DONE
