#!/usr/bin/env bash
# Whole-app baseline: Lean 4 proofs + repo cleanliness rules + full test suite. Run from the repo root.
#   .claude/skills/lean-check/check.sh [--no-tests]
# Exit 1 if the Lean build, the silent-failure test, or the suite fails. File-size is reported, not enforced.
set -u
export PATH="$HOME/.elan/bin:$PATH"   # elan is installed but not on PATH
PY=.pixi/envs/default/bin/python
rc=0

echo "== 1. Lean 4 baseline (lean/ -> lake build)"
if ( cd lean && lake build 2>&1 | tail -3 ); then :; fi
( cd lean && lake build >/dev/null 2>&1 ) && echo "LEAN OK: all theorems check" || { echo "LEAN FAIL"; rc=1; }
echo "   sorry/axiom escape hatches: $(grep -rnE '\bsorry\b|\baxiom\b' lean/Distill lean/Distill.lean 2>/dev/null | wc -l | tr -d ' ') (must be 0)"
grep -rqE '\bsorry\b|\baxiom\b' lean/Distill lean/Distill.lean 2>/dev/null && rc=1

echo "== 2. Files over 300 LOC (CLAUDE.md 250-300 rule; reported, not enforced)"
find data/src compute/src ui/src -name '*.py' -not -path '*/.pixi/*' -print0 | xargs -0 wc -l | grep -v ' total$' | awk '$1>300 {print "   "$1"  "$2}' | sort -rn | head -15

echo "== 3. Silent-failure rule (tests/test_no_silent_failures.py)"
KMP_DUPLICATE_LIB_OK=TRUE $PY -m pytest tests/test_no_silent_failures.py -q --no-header -p no:cacheprovider 2>&1 | tail -3
[ ${PIPESTATUS[0]} -eq 0 ] || rc=1

if [ "${1:-}" != "--no-tests" ]; then
  echo "== 4. Full test suite"
  KMP_DUPLICATE_LIB_OK=TRUE $PY -m pytest tests -q --no-header -p no:cacheprovider 2>&1 | tail -3
  [ ${PIPESTATUS[0]} -eq 0 ] || rc=1
fi
[ $rc -eq 0 ] && echo "RESULT: clean" || echo "RESULT: FAILED"
exit $rc
