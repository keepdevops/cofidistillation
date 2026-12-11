#!/usr/bin/env bash
# Whole-app baseline: Lean 4 proofs + repo cleanliness rules + full test suite. Run from the repo root.
#   .claude/skills/lean-check/check.sh [--no-tests]
# Exit 1 if anything fails OR cannot run. Nothing is skipped quietly: a missing tool, a missing directory,
# or a Lean module that lake never builds is a failure, not a pass.
set -u
set -o pipefail
export PATH="$HOME/.elan/bin:$PATH"   # elan is installed but not on PATH
PY=.pixi/envs/default/bin/python
rc=0
fail() { echo "FAIL: $*"; rc=1; }

echo "== 0. Preconditions"
[ -x "$PY" ] || fail "python not found at $PY"
command -v lake >/dev/null || fail "lake not found (expected in ~/.elan/bin)"
[ -f lean/lakefile.toml ] || fail "lean/lakefile.toml missing: no Lean baseline to check"
[ -f tests/test_no_silent_failures.py ] || fail "tests/test_no_silent_failures.py missing"
[ $rc -eq 0 ] || { echo "RESULT: FAILED (cannot run)"; exit 1; }
echo "   ok"

echo "== 1. Lean 4 baseline (lean/ -> lake build)"
if out=$(cd lean && lake build 2>&1); then
  echo "   $(echo "$out" | tail -1)"
  echo "LEAN OK: all theorems check"
else
  echo "$out" | grep -v '^trace' | tail -30
  fail "lake build failed"
fi
# every module must be imported by Distill.lean, or lake silently never checks it
for f in lean/Distill/*.lean; do
  m=$(basename "$f" .lean)
  grep -q "^import Distill.$m\$" lean/Distill.lean || fail "$f is not imported by lean/Distill.lean, so it is never built"
done
if grep -rnE '\bsorry\b|\baxiom\b' lean/Distill lean/Distill.lean; then fail "sorry/axiom in lean/ (a proof is skipped)"; else echo "   sorry/axiom escape hatches: 0"; fi

echo "== 2. Files over 300 LOC (CLAUDE.md 250-300 rule; reported, not enforced)"
if sizes=$(find data/src compute/src ui/src -name '*.py' -print0 | xargs -0 wc -l); then
  echo "$sizes" | grep -v ' total$' | awk '$1>300 {print "   "$1"  "$2}' | sort -rn | head -15
else
  fail "could not measure file sizes"
fi

echo "== 3. Silent-failure rule (tests/test_no_silent_failures.py)"
KMP_DUPLICATE_LIB_OK=TRUE $PY -m pytest tests/test_no_silent_failures.py -q --no-header -p no:cacheprovider 2>&1 | tail -15
[ ${PIPESTATUS[0]} -eq 0 ] || fail "silent-failure tests"

if [ "${1:-}" != "--no-tests" ]; then
  echo "== 4. Full test suite"
  KMP_DUPLICATE_LIB_OK=TRUE $PY -m pytest tests -q --no-header -p no:cacheprovider 2>&1 | tail -15
  [ ${PIPESTATUS[0]} -eq 0 ] || fail "test suite"
fi
[ $rc -eq 0 ] && echo "RESULT: clean" || echo "RESULT: FAILED"
exit $rc
