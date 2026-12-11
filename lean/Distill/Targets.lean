/-! Baseline model of `proc_watchdog.find_targets`: processes that match a pattern, minus the excluded pids
(the watchdog itself and its parent, plus those already stopped). -/
namespace Distill

def findTargets (isMatch : String → Bool) (procs : List (Nat × String)) (exclude : List Nat) : List (Nat × String) :=
  procs.filter (fun p => !(exclude.contains p.1) && isMatch p.2)

theorem target_matches (m : String → Bool) (ps : List (Nat × String)) (ex : List Nat) :
    ∀ p ∈ findTargets m ps ex, m p.2 = true ∧ p ∈ ps := by
  intro p h
  have h' := List.mem_filter.1 h
  simp at h'
  exact ⟨h'.2.2, h'.1⟩

/-- An excluded pid (e.g. the watchdog's own) is never a target. -/
theorem excluded_never_target (m : String → Bool) (ps : List (Nat × String)) (ex : List Nat) (p : Nat × String)
    (hp : p.1 ∈ ex) : p ∉ findTargets m ps ex := by
  intro h
  have h' := List.mem_filter.1 h
  simp [hp] at h'

/-- Nothing matches, nothing is stopped. -/
theorem no_match_no_target (ps : List (Nat × String)) (ex : List Nat) :
    findTargets (fun _ => false) ps ex = [] := by
  simp [findTargets]

end Distill
