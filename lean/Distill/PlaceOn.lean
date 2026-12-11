/-! Baseline model of `train_utils.place_on`: skip `.to(device)` only for a model that accelerate
split across devices with some module offloaded (cpu/disk). `off` marks the offload devices. -/
namespace Distill

def skipMove {α : Type} [DecidableEq α] (off : α → Bool) : List α → Bool
  | [] => false
  | d :: t => (d :: t).any off && t.any (fun x => x ≠ d)

/-- No device map (a plain model): always moved. -/
theorem plain_is_moved {α : Type} [DecidableEq α] (off : α → Bool) : skipMove off [] = false := rfl

/-- A single-device dispatch is always moved, even if that device is cpu. -/
theorem single_is_moved {α : Type} [DecidableEq α] (off : α → Bool) (d : α) : skipMove off [d] = false := by
  simp [skipMove]

/-- Skipping needs at least two devices. -/
theorem skip_needs_two {α : Type} [DecidableEq α] (off : α → Bool) (d : α) (t : List α)
    (h : skipMove off (d :: t) = true) : t ≠ [] := by
  intro e; subst e; simp [skipMove] at h

/-- A map that puts everything on one device is moved. -/
theorem uniform_is_moved {α : Type} [DecidableEq α] (off : α → Bool) (d : α) (t : List α)
    (h : ∀ x ∈ t, x = d) : skipMove off (d :: t) = false := by
  have : t.any (fun x => x ≠ d) = false := by
    simp only [List.any_eq_false, decide_eq_true_eq]
    intro x hx; simp [h x hx]
  simp only [skipMove, this, Bool.and_false]

end Distill
