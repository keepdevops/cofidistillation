import Distill.Verify

/-! Baseline model of `verify/gates_judge`: `parse_score` and `decide` (reliability gate + quality gate).
The point of the design is that an untrustworthy judge can never yield a passing quality number. -/
namespace Distill

/-- `parse_score`: a score is only accepted in 1-10; anything else is `None`, never a guess. -/
def parseScore (n : Nat) : Option Nat := if 1 ≤ n ∧ n ≤ 10 then some n else none

theorem parsed_in_range (n s : Nat) (h : parseScore n = some s) : 1 ≤ s ∧ s ≤ 10 := by
  unfold parseScore at h
  by_cases c : 1 ≤ n ∧ n ≤ 10
  · simp [c] at h; omega
  · simp [c] at h

theorem out_of_range_is_none (n : Nat) (h : n = 0 ∨ 10 < n) : parseScore n = none := by
  unfold parseScore
  have : ¬ (1 ≤ n ∧ n ≤ 10) := by omega
  simp [this]

/-- `decide` at status level: (reliability, quality).
`untrusted` = too many unparsable replies or a control missing; `controlsFail` = reference answers scored too low
or mismatched ones too high; `noPairs` = no student/teacher pair got a score; `qv` = the interval verdict. -/
def judgeDecide (untrusted controlsFail noPairs : Bool) (qv : Status) : Status × Status :=
  if untrusted then (Status.fail, Status.notChecked)
  else if controlsFail then (Status.fail, Status.notChecked)
  else if noPairs then (Status.pass, Status.fail)
  else (Status.pass, qv)

/-- A judge that fails its reliability gate never produces a quality verdict: quality is NOT_CHECKED. -/
theorem distrusted_judge_is_notchecked (u c n : Bool) (qv : Status) (h : (judgeDecide u c n qv).1 = Status.fail) :
    (judgeDecide u c n qv).2 = Status.notChecked := by
  cases u <;> cases c <;> cases n <;> simp_all [judgeDecide]

/-- Quality can only PASS when the judge itself passed. -/
theorem quality_pass_needs_reliable_judge (u c n : Bool) (qv : Status) (h : (judgeDecide u c n qv).2 = Status.pass) :
    (judgeDecide u c n qv).1 = Status.pass := by
  cases u <;> cases c <;> cases n <;> simp_all [judgeDecide]

/-- ... and only when the interval verdict was PASS. -/
theorem quality_pass_needs_interval_pass (u c n : Bool) (qv : Status) (h : (judgeDecide u c n qv).2 = Status.pass) :
    qv = Status.pass := by
  cases u <;> cases c <;> cases n <;> simp_all [judgeDecide]

/-- No scored pair at all is a FAIL (a broken judge), never silently passed. -/
theorem no_pairs_fails (qv : Status) : (judgeDecide false false true qv).2 = Status.fail := by
  simp [judgeDecide]

end Distill
