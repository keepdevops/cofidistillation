import Distill.Verify

/-! Baseline model of the `retention_ci` guard: a teacher that scored 0 means the eval or scorer is broken,
so the gate FAILs instead of dividing by zero or reporting a meaningless ratio. -/
namespace Distill

def retentionGate (teacherHits : Nat) (intervalStatus : Status) : Status :=
  if teacherHits = 0 then Status.fail else intervalStatus

theorem zero_teacher_fails (s : Status) : retentionGate 0 s = Status.fail := by
  simp [retentionGate]

theorem nonzero_teacher_uses_interval (h : Nat) (s : Status) (hh : h ≠ 0) : retentionGate h s = s := by
  simp [retentionGate, hh]

/-- The guard can only turn a would-be PASS into a FAIL, never create a PASS. -/
theorem guard_never_creates_pass (h : Nat) (s : Status) (hp : retentionGate h s = Status.pass) : s = Status.pass := by
  by_cases e : h = 0
  · simp [retentionGate, e] at hp
  · simpa [retentionGate, e] using hp

end Distill
