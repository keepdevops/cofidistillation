/-! Baseline model of the stop decision in `early_stopping_callback.on_log`: stop only once past `check_step`,
only with a baseline, and only if `loss > baseline * threshold`. Losses are `Nat` (scaled) and the threshold is a
ratio `num/den`, so `loss > baseline * num/den` becomes `loss * den > baseline * num`. -/
namespace Distill

def shouldStop (step checkStep : Nat) (baseline : Option Nat) (loss num den : Nat) : Bool :=
  match baseline with
  | none => false
  | some b => decide (step ≥ checkStep) && decide (loss * den > b * num)

/-- Never stops before `check_step` (no stopping during the noisy start). -/
theorem no_stop_before_check (step checkStep : Nat) (b : Option Nat) (loss num den : Nat) (h : step < checkStep) :
    shouldStop step checkStep b loss num den = false := by
  cases b <;> simp [shouldStop] <;> omega

/-- Never stops without a baseline. -/
theorem no_stop_without_baseline (step checkStep loss num den : Nat) :
    shouldStop step checkStep none loss num den = false := rfl

/-- Stopping really means: past check_step, a baseline exists, and the loss exceeded `baseline * threshold`. -/
theorem stop_means_diverged (step checkStep : Nat) (b : Option Nat) (loss num den : Nat)
    (h : shouldStop step checkStep b loss num den = true) :
    ∃ x, b = some x ∧ step ≥ checkStep ∧ loss * den > x * num := by
  cases b with
  | none => simp [shouldStop] at h
  | some x => simp [shouldStop] at h; exact ⟨x, rfl, h.1, h.2⟩

/-- A loss at or below the threshold never stops the run. -/
theorem healthy_loss_never_stops (step checkStep b loss num den : Nat) (h : loss * den ≤ b * num) :
    shouldStop step checkStep (some b) loss num den = false := by
  simp [shouldStop]; intro _; omega

/-- Once stopped, later logs are ignored (`on_log` returns early when `stopped_early`), so the stop is final. -/
def onLog (stopped : Bool) (decide' : Bool) : Bool := stopped || decide'

theorem stop_is_final (d : Bool) : onLog true d = true := by simp [onLog]

end Distill
