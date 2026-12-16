import Foundation.Rung0_Substrate.GeometryOfNumber.ProductFlow

/-!
# Initial phase response on a product fan

Use the current strengths of the living rows. This calculation at one instant
does not assert how a history writes those strengths or what a later read sees.
-/

open Foundation.GeometryOfNumber Matrix

namespace Platonic.FanPulse
noncomputable section

variable {n m : ℕ} {T : Rows n m} {h i j : Fin n} {a b : Fin m}

/-- Reset silences all phase velocities, even when strengths differ. -/
theorem reset (T : Rows n m) (k : Fin m → ℝ) : -productGrad T 0 k = 0 := by
  ext i
  simp [productGrad, mulVec, dotProduct]

/-- Give the common operand a phase displacement and leave every other site at zero. -/
def pulse (T : Rows n m) (h : Fin n) (k : Fin m → ℝ) (ε : ℝ) :=
  -productGrad T (fun s => if s = h then ε else 0) k

variable (hub : ∀ e, incidence T e h = 1)
  (outA : ∀ e, incidence T e i = if e = a then -1 else 0)
  (outB : ∀ e, incidence T e j = if e = b then -1 else 0)

include hub outA in
theorem output (k : Fin m → ℝ) (ε : ℝ) :
    pulse T h k ε i = k a * Real.sin ε := by
  simp [pulse, productGrad, mulVec, dotProduct, mul_ite, hub, outA, ite_mul]

include hub outA outB in
theorem difference (k : Fin m → ℝ) (ε : ℝ) :
    pulse T h k ε j - pulse T h k ε i = (k b - k a) * Real.sin ε := by
  rw [output hub outB, output hub outA, sub_mul]

include hub outA outB in
/-- Differentiate with respect to the kick size, at the instant of the kick. -/
theorem sensitivity (k : Fin m → ℝ) :
    HasDerivAt (fun ε => pulse T h k ε j - pulse T h k ε i) (k b - k a) 0 := by
  simp_rw [difference hub outA outB]
  simpa using (Real.hasDerivAt_sin 0).const_mul (k b - k a)

include hub outA outB in
/-- Exchanging the two strengths suffices, regardless of all remaining rows. -/
theorem exchange (k l : Fin m → ℝ) (ha : l a = k b) (hb : l b = k a) (ε : ℝ) :
    pulse T h l ε j - pulse T h l ε i = -(pulse T h k ε j - pulse T h k ε i) := by
  rw [difference hub outA outB, difference hub outA outB, ha, hb, ← neg_mul, neg_sub]

#print axioms reset
#print axioms output
#print axioms difference
#print axioms sensitivity
#print axioms exchange

end
end Platonic.FanPulse
