/-! Baseline model of `thermal_risk.risk_for_peak`: high at/above the threshold, medium from 85% of it, else low.
Temperatures are `Nat` (tenths of a degree); `peak >= threshold * 0.85` becomes `100 * peak ≥ 85 * threshold`. -/
namespace Distill

inductive Risk | low | medium | high
deriving DecidableEq

def Risk.rank : Risk → Nat
  | .low => 0
  | .medium => 1
  | .high => 2

def riskFor (threshold peak : Nat) : Risk :=
  if peak ≥ threshold then Risk.high
  else if 100 * peak ≥ 85 * threshold then Risk.medium
  else Risk.low

/-- Exactly at the threshold is already high (never an off-by-one into medium). -/
theorem at_threshold_is_high (t : Nat) : riskFor t t = Risk.high := by
  simp [riskFor]

theorem high_iff (t p : Nat) : riskFor t p = Risk.high ↔ p ≥ t := by
  unfold riskFor
  by_cases h1 : p ≥ t <;> by_cases h2 : 100 * p ≥ 85 * t <;> simp [h1, h2]

/-- A hotter peak is never classified as lower risk (no inversion, so no way to cool into "high"). -/
theorem risk_monotone (t p q : Nat) (h : p ≤ q) : (riskFor t p).rank ≤ (riskFor t q).rank := by
  unfold riskFor
  by_cases h1 : p ≥ t <;> by_cases h2 : 100 * p ≥ 85 * t <;> by_cases h3 : q ≥ t <;> by_cases h4 : 100 * q ≥ 85 * t <;>
    simp [h1, h2, h3, h4, Risk.rank] <;> omega

/-- Below 85% of the threshold is low. -/
theorem cool_is_low (t p : Nat) (h : 100 * p < 85 * t) : riskFor t p = Risk.low := by
  have h1 : ¬ p ≥ t := by omega
  have h2 : ¬ 100 * p ≥ 85 * t := by omega
  simp [riskFor, h1, h2]

end Distill
