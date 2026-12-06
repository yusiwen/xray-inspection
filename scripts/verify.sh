#!/usr/bin/env bash
# The book's only entry point for verification. No arguments. Non-zero on any failure.
# CI would run this unchanged; today it runs from a laptop, which is why it writes nothing
# outside book/.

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
run "counts and structure" python3 scripts/probe.py --quiet
run "labs: every lab runs" python3 scripts/labs_smoke.py --quiet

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
