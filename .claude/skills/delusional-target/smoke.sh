#!/usr/bin/env bash
# Smoke distillation: 1.5B teacher -> 0.5B student, 32 samples, 1 epoch, offline, no export. ~25 s on the M3 Max.
# Proves the pipeline still works end to end after a cut. Run from the repo root. Exit 0 only if weights were written.
set -u
out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT
start=$(date +%s)
if ! KMP_DUPLICATE_LIB_OK=TRUE .pixi/envs/default/bin/python -m distill.distill_mlx --open --offline --max_samples 32 \
      --epochs 1 --batch_size 2 --no_export --output_dir "$out/out" > "$out/run.log" 2>&1; then
  tail -15 "$out/run.log"; echo "SMOKE FAIL: distillation exited non-zero"; exit 1
fi
secs=$(( $(date +%s) - start ))
[ -s "$out/out/mlx_student_weights.npz" ] || { tail -10 "$out/run.log"; echo "SMOKE FAIL: no student weights written"; exit 1; }
grep -E "Teacher logits:|Starting MLX KD|Checkpoint saved" "$out/run.log" | cut -c1-140
echo "SMOKE OK: ${secs}s, weights $(du -h "$out/out/mlx_student_weights.npz" | cut -f1)"
