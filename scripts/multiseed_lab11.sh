#!/usr/bin/env bash
# Lab 11（分割）多种子重跑：seed 1、2。seed 0 的那次已在 report/ 里，先归档成 seed0。
# 与 Lab 10 那次教训对应：路径全部绝对、set -euo pipefail、输出各自落盘，
# 不进 report/ 根目录（那里放的是书里引用的那一次）。
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=$PWD
LAB="$ROOT/labs/11-segmentation-train"
PY="$ROOT/.venv/bin/python"
[ -d "$LAB" ] || { echo "找不到 $LAB"; exit 1; }

# 归档 seed 0（只做一次）
if [ ! -f "$LAB/report/seed0/metrics.json" ]; then
  mkdir -p "$LAB/report/seed0"
  cp "$LAB/report/metrics.json" "$LAB/report/seed0/metrics.json"
  echo "已归档 seed0"
fi

for S in 1 2; do
  echo "=== lab11 seed $S start $(date +%H:%M:%S) ==="
  cd "$LAB"
  env -u PYTHONPATH "$PY" lab11_unet.py --data ../../data/interim/ksdd2 \
      --seed "$S" --out "artifacts/seed${S}" --report-dir "report/seed${S}"
  echo "=== lab11 seed $S done $(date +%H:%M:%S) ==="
done
echo LAB11_SEEDS_DONE
