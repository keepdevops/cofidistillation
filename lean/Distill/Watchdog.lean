/-! Baseline model of `proc_watchdog.ProcWatchdog.resume`.

A pid stays tracked until SIGCONT succeeded or the process is gone; only a failed signal keeps it. -/
namespace Distill

inductive Sig | ok | gone | failed
deriving DecidableEq

/-- Pids still tracked after one resume pass, given each pid's SIGCONT outcome. -/
def resume (stopped : List Nat) (outcome : Nat → Sig) : List Nat :=
  stopped.filter (fun p => outcome p = Sig.failed)

/-- Only pids whose SIGCONT failed are kept (nothing is dropped without being continued or gone). -/
theorem kept_iff_failed (s : List Nat) (o : Nat → Sig) (p : Nat) :
    p ∈ resume s o ↔ p ∈ s ∧ o p = Sig.failed := by
  simp [resume, List.mem_filter]

/-- If every SIGCONT succeeds, nothing stays frozen/tracked. -/
theorem all_ok_clears (s : List Nat) (o : Nat → Sig) (h : ∀ p, o p = Sig.ok) :
    resume s o = [] := by
  simp [resume, h]

/-- Resume never invents pids. -/
theorem resume_subset (s : List Nat) (o : Nat → Sig) : ∀ p ∈ resume s o, p ∈ s :=
  fun p hp => ((kept_iff_failed s o p).1 hp).1

end Distill
