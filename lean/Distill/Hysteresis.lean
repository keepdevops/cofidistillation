/-! Baseline model of the pause/resume decision in `proc_watchdog.ProcWatchdog.tick` plus its read-failure fail-safe.

Temperatures are `Nat` (tenths of a degree); the Python uses floats, the logic is identical. -/
namespace Distill

inductive St | running | paused
deriving DecidableEq

/-- One temperature reading: pause at/above `pause`, resume only below `resume`, otherwise hold. -/
def step (pause resume : Nat) (s : St) (t : Nat) : St :=
  if t ≥ pause then St.paused
  else if s = St.paused ∧ t < resume then St.running
  else s

/-- Hot enough always pauses, whatever the current state. -/
theorem hot_pauses (pause resume : Nat) (s : St) (t : Nat) (h : t ≥ pause) :
    step pause resume s t = St.paused := by
  simp [step, h]

/-- Cool enough resumes a paused run. `resume < pause` is what `ProcWatchdog.__init__` enforces (it raises
`ValueError` when `resume_at >= pause_at`). `paused` stands for "`self.stopped` is non-empty". -/
theorem cool_resumes (pause resume : Nat) (t : Nat) (hr : resume < pause) (h : t < resume) :
    step pause resume St.paused t = St.running := by
  have : ¬ t ≥ pause := by omega
  simp [step, this, h]

/-- Inside the hysteresis band the state never flips (no thrashing). -/
theorem band_holds (pause resume : Nat) (s : St) (t : Nat) (h1 : resume ≤ t) (h2 : t < pause) :
    step pause resume s t = s := by
  have h2' : ¬ t ≥ pause := by omega
  have h1' : ¬ t < resume := by omega
  simp [step, h2', h1']

/-- Read failures: once `max` reads in a row failed while jobs are stopped, resume them (fail-safe). -/
def failSafeResume (stopped failures max : Nat) : Bool := decide (stopped > 0 ∧ failures ≥ max)

theorem failsafe_fires (stopped failures max : Nat) (hs : stopped > 0) (hf : failures ≥ max) :
    failSafeResume stopped failures max = true := by
  simp [failSafeResume, hs, hf]

theorem failsafe_never_without_stopped (failures max : Nat) :
    failSafeResume 0 failures max = false := by
  simp [failSafeResume]

end Distill
