/-! Baseline model of the verify gates: `gates_paired.verdict` (interval vs threshold) and
`result.Report.verdict` / `exit_code`. Numbers are `Nat` (scaled); the logic is the same as the floats. -/
namespace Distill

inductive Status | pass | fail | notChecked
deriving DecidableEq

/-- PASS if the whole interval clears the threshold, FAIL if wholly below, else NOT_CHECKED. -/
def intervalVerdict (lo hi threshold : Nat) : Status :=
  if lo ≥ threshold then Status.pass
  else if hi < threshold then Status.fail
  else Status.notChecked

theorem pass_means_interval_clears (lo hi t : Nat) (h : intervalVerdict lo hi t = Status.pass) : lo ≥ t := by
  by_cases h1 : lo ≥ t
  · exact h1
  · by_cases h2 : hi < t <;> simp [intervalVerdict, h1, h2] at h

theorem fail_means_interval_below (lo hi t : Nat) (h : intervalVerdict lo hi t = Status.fail) : hi < t := by
  by_cases h1 : lo ≥ t
  · simp [intervalVerdict, h1] at h
  · by_cases h2 : hi < t
    · exact h2
    · simp [intervalVerdict, h1, h2] at h

/-- NOT_CHECKED means the interval straddles the threshold: lo < t ≤ hi. -/
theorem notchecked_means_straddle (lo hi t : Nat) (h : intervalVerdict lo hi t = Status.notChecked) :
    lo < t ∧ t ≤ hi := by
  by_cases h1 : lo ≥ t
  · simp [intervalVerdict, h1] at h
  · by_cases h2 : hi < t
    · simp [intervalVerdict, h1, h2] at h
    · omega

/-- A real interval (lo ≤ hi) is never both clearing and wholly below: PASS and FAIL cannot both hold. -/
theorem pass_excludes_fail (lo hi t : Nat) (hle : lo ≤ hi) (h : lo ≥ t) : ¬ (hi < t) := by omega

/-- Report verdict: an empty report or any FAIL fails; else any NOT_CHECKED; else PASS. -/
def reportVerdict (gates : List Status) : Status :=
  if gates.isEmpty || gates.contains Status.fail then Status.fail
  else if gates.contains Status.notChecked then Status.notChecked
  else Status.pass

/-- Exit code: 0 for PASS (and NOT_CHECKED when allowed), 2 for NOT_CHECKED, 1 for FAIL. -/
def exitCode (allowUnchecked : Bool) : Status → Nat
  | Status.pass => 0
  | Status.notChecked => if allowUnchecked then 0 else 2
  | Status.fail => 1

/-- A report with no gates never passes (nothing was checked). -/
theorem empty_report_fails : reportVerdict [] = Status.fail := by
  simp [reportVerdict]

/-- One FAIL gate fails the report, wherever it is. -/
theorem any_fail_fails (gs : List Status) (h : Status.fail ∈ gs) : reportVerdict gs = Status.fail := by
  simp [reportVerdict, h]

/-- A failing report exits 1 whatever `allow_unchecked` says (that flag cannot hide a FAIL). -/
theorem fail_exit_is_one (a : Bool) : exitCode a Status.fail = 1 := rfl

theorem allow_unchecked_cannot_hide_fail (gs : List Status) (a : Bool) (h : Status.fail ∈ gs) :
    exitCode a (reportVerdict gs) = 1 := by
  rw [any_fail_fails gs h]; rfl

/-- Exit code 0 means PASS, or NOT_CHECKED with `allow_unchecked`; never a FAIL. -/
theorem exit_zero_is_not_fail (gs : List Status) (a : Bool) (h : exitCode a (reportVerdict gs) = 0) :
    reportVerdict gs ≠ Status.fail := by
  intro e; rw [e] at h; simp [exitCode] at h

/-- Without `allow_unchecked`, exit 0 means every gate passed. -/
theorem strict_exit_zero_means_pass (gs : List Status) (h : exitCode false (reportVerdict gs) = 0) :
    reportVerdict gs = Status.pass := by
  cases e : reportVerdict gs <;> simp [exitCode, e] at h ⊢

end Distill
