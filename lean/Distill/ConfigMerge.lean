/-! Baseline model of `DistillConfig` precedence: `configs/overrides.json` over the tracked section defaults,
and `_filter_fields` keeping only declared fields. A section is a partial map `α → Option β`. -/
namespace Distill

/-- `merged = dict(base); merged.update(overrides)`: an override wins, else the base value. -/
def merge {α β : Type} (base over : α → Option β) (k : α) : Option β :=
  match over k with
  | some v => some v
  | none => base k

theorem override_wins {α β : Type} (b o : α → Option β) (k : α) (v : β) (h : o k = some v) :
    merge b o k = some v := by
  simp [merge, h]

theorem falls_back_to_base {α β : Type} (b o : α → Option β) (k : α) (h : o k = none) :
    merge b o k = b k := by
  simp [merge, h]

theorem empty_overrides_is_base {α β : Type} (b : α → Option β) (k : α) :
    merge b (fun _ => none) k = b k := rfl

/-- Merging never invents a key: a value exists only if the base or the overrides had it. -/
theorem merge_some_source {α β : Type} (b o : α → Option β) (k : α) (v : β) (h : merge b o k = some v) :
    o k = some v ∨ (o k = none ∧ b k = some v) := by
  unfold merge at h
  cases ho : o k <;> simp_all

/-- `_filter_fields`: keep only keys that are declared fields. The result is a subset of the input and all declared. -/
def filterFields {α β : Type} (declared : α → Bool) (raw : List (α × β)) : List (α × β) :=
  raw.filter (fun kv => declared kv.1)

theorem filter_keeps_only_declared {α β : Type} (d : α → Bool) (raw : List (α × β)) :
    ∀ kv ∈ filterFields d raw, d kv.1 = true ∧ kv ∈ raw := by
  intro kv h
  unfold filterFields at h
  have h' := List.mem_filter.1 h
  exact ⟨h'.2, h'.1⟩

end Distill
