#!/usr/bin/env bash
# Whole-app baseline: Lean 4 proofs + repo cleanliness rules + full test suite. Run from the repo root.
#   .claude/skills/lean-check/check.sh [--no-tests]
# Exit 1 if anything fails OR cannot run. Nothing is skipped quietly: a missing tool, a missing directory,
# or a Lean module that lake never builds is a failure, not a pass.
set -u
set -o pipefail
cd "$(git rev-parse --show-toplevel)" || { echo "RESULT: FAILED (not inside the git repo)"; exit 1; }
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
strip() { perl -0pe 's{/-.*?-/}{}gs; s{--[^\n]*}{}g' "$1"; }   # drop Lean comments: only real code counts
# every module (nested ones too) must be imported by Distill.lean (as real code, not in a comment), or lake never builds it
imports=$(strip lean/Distill.lean)
while IFS= read -r f; do
  m=$(echo "${f#lean/}" | sed 's/\.lean$//; s#/#.#g')
  echo "$imports" | grep -q "^import $m\$" || fail "$f is not imported by lean/Distill.lean (as $m), so it is never built"
done < <(find lean/Distill -name '*.lean')
# proof escape hatches in real code: sorry, admit (a synonym), axiom, and #exit (silently ignores the rest of the file)
skipped=0
while IFS= read -r f; do
  if strip "$f" | grep -nE '#exit|\b(sorry|admit|axiom)\b'; then fail "sorry/admit/axiom/#exit in $f (a proof is skipped or hidden)"; skipped=1; fi
done < <(find lean/Distill lean/Distill.lean -name '*.lean')
[ $skipped -eq 0 ] && echo "   sorry/admit/axiom/#exit: 0"
# ask Lean itself, over EVERY constant defined in a Distill.* module (theorems, defs, instances, private/protected/indented
# ones too, not just `theorem` lines): none may depend on anything but the three standard axioms. Catches sorryAx however
# it was spelled, and native_decide.
audit=$(mktemp -d)/Audit.lean
cat > "$audit" <<'LEANEOF'
import Lean
import Distill
open Lean Elab Command

#eval show CommandElabM Unit from do
  let env ← getEnv
  let ok : List Name := [`propext, `Classical.choice, `Quot.sound]
  let mut checked : Nat := 0
  let mut bad : Array String := #[]
  for (n, _) in env.constants.map₁.toList do
    match env.getModuleIdxFor? n with
    | none => pure ()
    | some i =>
      if (env.header.moduleNames[i.toNat]!).getRoot == `Distill then
        checked := checked + 1
        let axs ← liftCoreM (collectAxioms n)
        let extra := axs.filter (fun a => !ok.contains a)
        if !extra.isEmpty then bad := bad.push s!"{n} depends on {extra}"
  logInfo s!"AUDIT checked={checked} bad={bad.size}"
  for b in bad do logInfo s!"AUDIT BAD {b}"
LEANEOF
if out=$(cd lean && lake env lean "$audit" 2>&1); then
  line=$(echo "$out" | grep -o 'AUDIT checked=[0-9]* bad=[0-9]*' | head -1)
  checked=$(echo "$line" | sed 's/.*checked=\([0-9]*\).*/\1/'); nbad=$(echo "$line" | sed 's/.*bad=\([0-9]*\).*/\1/')
  if [ -z "$line" ]; then echo "$out" | tail -5; fail "axiom audit printed no result"
  elif [ "$nbad" != "0" ]; then echo "$out" | grep 'AUDIT BAD'; fail "a constant depends on a non-standard axiom (sorryAx = a skipped proof)"
  elif [ "$checked" = "0" ]; then fail "axiom audit checked no constants"
  else echo "   axiom audit: $checked constants, only standard axioms"; fi
else
  echo "$out" | tail -10; fail "axiom audit could not run"
fi

echo "== 2. Files over 300 LOC (CLAUDE.md 250-300 rule; reported, not enforced)"
if sizes=$(find data/src compute/src ui/src -name '*.py' -print0 | xargs -0 wc -l); then
  echo "$sizes" | grep -v ' total$' | awk '$1>300 {print "   "$1"  "$2}' | sort -rn | sed -n '1,15p'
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
