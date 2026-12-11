/-! Baseline model of `log_once.warn_once`: the first occurrence of a key logs at warning, later ones at debug.
This is what lets polling-loop handlers satisfy the "log at warning or above" rule without flooding the log. -/
namespace Distill

inductive Level | debug | warning
deriving DecidableEq

/-- One call: the level used and the new set of seen keys. -/
def warnOnce (seen : List String) (key : String) : Level × List String :=
  (if seen.contains key then Level.debug else Level.warning, if seen.contains key then seen else key :: seen)

theorem first_is_warning (seen : List String) (k : String) (h : k ∉ seen) : (warnOnce seen k).1 = Level.warning := by
  simp [warnOnce, h]

theorem repeat_is_debug (seen : List String) (k : String) (h : k ∈ seen) : (warnOnce seen k).1 = Level.debug := by
  simp [warnOnce, h]

/-- After a call the key is seen, so a second call with the same key is always debug. -/
theorem second_call_is_debug (seen : List String) (k : String) :
    (warnOnce (warnOnce seen k).2 k).1 = Level.debug := by
  by_cases h : k ∈ seen <;> simp [warnOnce, h]

/-- A different key is unaffected: it still warns the first time. -/
theorem other_key_still_warns (seen : List String) (k j : String) (hj : j ∉ seen) (hne : j ≠ k) :
    (warnOnce (warnOnce seen k).2 j).1 = Level.warning := by
  by_cases h : k ∈ seen <;> simp [warnOnce, h, hj, hne]

end Distill
