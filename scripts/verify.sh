#!/usr/bin/env bash
# The book's only entry point for verification. Non-zero on any failure.
#   bash scripts/verify.sh              书本身的六步（秒级）
#   bash scripts/verify.sh --with-qif   另加 qif 框架的回归门禁（约 4 分钟，需 GPU + 数据）
# CI runs this unchanged (.github/workflows/pages.yml); it writes nothing outside book/.

set -uo pipefail
cd "$(dirname "$0")/.." || exit 1

FAIL=0
FAILED_STEPS=""

run() {
  local name="$1"; shift
  echo
  echo "== ${name} =="
  if "$@"; then
    return 0
  fi
  echo "[FAIL] ${name}"
  FAIL=1
  FAILED_STEPS="${FAILED_STEPS}${name}; "
}

# The selftest runs first: a checker that has quietly stopped being able to fail
# reports success for every step after it.
run "gate selftest"        python3 scripts/gate.py --selftest
run "quality gate"         python3 scripts/gate.py --quiet
run "cross-chapter checks" python3 scripts/crosscheck.py --quiet
run "counts and structure" python3 scripts/probe.py --quiet
run "labs: every lab runs" python3 scripts/labs_smoke.py --quiet

# qif 的回归门禁单独跑：它会从 checkpoint 复算书里已发布的数字，需要 GPU 和
# 约 1.4 GB 数据，所以默认不跑；`--with-qif` 时才跑，CI 里可以按需打开。
if [ "${1:-}" = "--with-qif" ]; then
  if [ -x .venv/bin/python ]; then
    run "qif: framework regression" env -u PYTHONPATH .venv/bin/python -m pytest qif/tests -q
  else
    echo
    echo "== qif: framework regression =="
    echo "[SKIP] .venv 不存在 —— qif 的回归门禁没有被验证"
  fi
fi

MDBOOK="$(command -v mdbook || true)"
if [ -z "${MDBOOK}" ]; then
  MDBOOK="$(ls /nix/store/*-mdbook-0.5*/bin/mdbook 2>/dev/null | head -1)"
fi
if [ -n "${MDBOOK}" ] && [ -x "${MDBOOK}" ]; then
  run "mdbook build" "${MDBOOK}" build
else
  echo
  echo "== mdbook build =="
  echo "[SKIP] mdbook not found — the site build was NOT verified by this run"
fi

echo
if [ "${FAIL}" -ne 0 ]; then
  echo "gate FAILED: ${FAILED_STEPS}"
  exit 1
fi
echo "all checks passed"
