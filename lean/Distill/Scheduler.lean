/-! Baseline model of the cosine-decay step count in `training/backends/mlx.py`:
`_cosine_steps = max(1, total_steps - warmup_steps)`. It is a divisor, so it must never be 0
(the ZeroDivisionError seen when `total_steps = 1`). `Nat` subtraction truncates at 0; Python's can go
negative, and `max 1` makes both agree. -/
namespace Distill

def cosineSteps (total warmup : Nat) : Nat := max 1 (total - warmup)

theorem cosine_steps_pos (total warmup : Nat) : 0 < cosineSteps total warmup := by
  unfold cosineSteps; omega

/-- With `total_steps = 1` (the original crash) and any warmup, the divisor is 1. -/
theorem single_step_is_one (warmup : Nat) : cosineSteps 1 warmup = 1 := by
  unfold cosineSteps; omega

/-- Normal runs (warmup shorter than the run) keep the plain difference. -/
theorem normal_run (total warmup : Nat) (h : warmup < total) : cosineSteps total warmup = total - warmup := by
  unfold cosineSteps; omega

end Distill
