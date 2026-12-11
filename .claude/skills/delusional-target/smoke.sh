#!/usr/bin/env bash
# Smoke distillation: 1.5B teacher -> 0.5B student, 32 samples, 1 epoch, offline, no export. Run from the repo root.
# Two passes on a fresh logit-cache dir: COLD (computes the teacher logits and writes the cache) and WARM (reads it).
# Exit 0 only if both passes write student weights and the warm pass really hit the cache. ~35 s on the M3 Max.
set -u
out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT
run() {  # $1 = label
  local start=$(date +%s)
  if ! KMP_DUPLICATE_LIB_OK=TRUE .pixi/envs/default/bin/python -m distill.distill_mlx --open --offline --max_samples 32 \
        --epochs 1 --batch_size 2 --no_export --logit_cache_dir "$out/cache" --output_dir "$out/$1" > "$out/$1.log" 2>&1; then
    tail -15 "$out/$1.log"; echo "SMOKE FAIL ($1): distillation exited non-zero"; exit 1
  fi
  [ -s "$out/$1/mlx_student_weights.npz" ] || { tail -10 "$out/$1.log"; echo "SMOKE FAIL ($1): no student weights written"; exit 1; }
  echo "$1: $(( $(date +%s) - start ))s, weights $(du -h "$out/$1/mlx_student_weights.npz" | cut -f1)"
}
run cold
grep -q "teacher logits cached on disk" "$out/cold.log" || { echo "SMOKE FAIL: cold pass did not write the logit cache"; exit 1; }
run warm
grep -q "precompute skipped" "$out/warm.log" || { echo "SMOKE FAIL: warm pass did not hit the logit cache"; exit 1; }
echo "SMOKE OK"
