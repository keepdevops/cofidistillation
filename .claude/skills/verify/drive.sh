#!/usr/bin/env bash
# Launch distill UIs on SPARE ports (never :7860), wait for /config, print a summary, clean up.
#   .claude/skills/verify/drive.sh                 # entry + dashboard + launcher, then stop them
#   .claude/skills/verify/drive.sh entry --keep    # leave entry UI running on :17862 for a browser
# Run from the repo root.
set -u
PY=.pixi/envs/default/bin/python
port() { case $1 in entry) echo 17862;; dashboard) echo 17863;; launch) echo 17861;; web) echo 17870;; esac; }  # macOS bash 3.2: no assoc arrays
which=(); keep=0
for a in "$@"; do case $a in --keep) keep=1;; entry|dashboard|launch|web) which+=("$a");; *) echo "usage: $0 [entry|dashboard|launch|web]... [--keep]" >&2; exit 2;; esac; done
[ ${#which[@]} -eq 0 ] && which=(entry dashboard launch web)
LOG=${TMPDIR:-/tmp}/distill-drive; mkdir -p "$LOG"
rc=0
cleanup() { [ $keep -eq 1 ] || { pkill -f "distill.(ui.(dashboard|entry|launch)|web) --port 1786"; pkill -f "distill.web --port 17870"; rm -f pipeline_summary.png; }; }
trap cleanup EXIT
for u in "${which[@]}"; do
  mod=distill.ui.$u; [ $u = web ] && mod=distill.web
  KMP_DUPLICATE_LIB_OK=TRUE nohup $PY -m $mod --port $(port $u) >"$LOG/$u.log" 2>&1 &
done
for u in "${which[@]}"; do
  p=$(port $u); ok=0
  path=/config; [ $u = web ] && path=/
  for _ in $(seq 1 60); do curl -sf "localhost:$p$path" -o "$LOG/$u.json" && { ok=1; break; }; sleep 2; done
  if [ $ok -eq 1 ] && [ $u = web ]; then
    grep -q 'hx-post="/run"' "$LOG/$u.json" && curl -sf "localhost:$p/job" | grep -q "No run yet" \
      && echo "OK   web        :$p  page, /job and run form served" || { echo "FAIL web :$p page lacks the run form or /job"; rc=1; }
  elif [ $ok -eq 1 ]; then
    $PY - "$LOG/$u.json" "$u" "$p" <<'PYEOF'
import json, sys
c = json.load(open(sys.argv[1]))
tabs = [x for x in c["components"] if x.get("type") == "tabitem"]
print(f"OK   {sys.argv[2]:<10} :{sys.argv[3]}  title={c.get('title')!r}  tabitems={len(tabs)}")
PYEOF
  else
    echo "FAIL $u :$p did not serve /config in 120s; tail of $LOG/$u.log:"; tail -5 "$LOG/$u.log"; rc=1
  fi
done
[ $keep -eq 1 ] && echo "left running; stop with: pkill -f 'distill.(ui.(dashboard|entry|launch)|web) --port 1786'"
exit $rc
