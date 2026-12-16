import Mathlib.Data.Real.Basic
import Mathlib.LinearAlgebra.Matrix.DotProduct
import Mathlib.Tactic.LinearCombination

/-! Endpoint tests for a response to site impulses in real, unwrapped coordinates.
The assumptions concern an observed response matrix. No solver is assumed to converge. -/
namespace GeometryOfNumber

open Matrix
variable {Site Edge : Type*} [Fintype Site] [Fintype Edge]
  (B : Matrix Edge Site ℝ)

/-- Each displacement made of signed edge corrections preserves every additive
coordinate. Edge coefficients may differ between updates and between trials. -/
theorem impulse_invariant (x v : Site → ℝ) (y : Edge → ℝ) (hv : B *ᵥ v = 0) :
    v ⬝ᵥ (x - Bᵀ *ᵥ y) = v ⬝ᵥ x := by
  rw [dotProduct_sub, dotProduct_mulVec, vecMul_transpose, hv, zero_dotProduct, sub_zero]

/-- An additive input cannot change if the endpoint is additive and reached
by signed edge corrections. The difference would be orthogonal to itself. -/
theorem additive_impulse_fixed (x z : Site → ℝ) (hx : B *ᵥ x = 0) (hz : B *ᵥ z = 0)
    (hmove : ∃ y, z = x - Bᵀ *ᵥ y) : z = x := by
  obtain ⟨y, hy⟩ := hmove
  have hd : B *ᵥ (z - x) = 0 := by rw [mulVec_sub, hz, hx, sub_zero]
  have h := impulse_invariant B x (z - x) y hd
  rw [← hy] at h
  apply sub_eq_zero.mp
  rw [← dotProduct_self_eq_zero, dotProduct_sub, h, sub_self]

/-- Each column of P records the response to one site. Under the two endpoint
conditions, a candidate product row r vanishes across these readings exactly
when it vanishes on all real additive assignments for the visible rows B. -/
theorem impulse_rows_iff (P : Matrix Site Site ℝ)
    (hfit : ∀ x, B *ᵥ (P *ᵥ x) = 0)
    (hmove : ∀ x, ∃ y, P *ᵥ x = x - Bᵀ *ᵥ y) (r : Site → ℝ) :
    r ᵥ* P = 0 ↔ ∀ v, B *ᵥ v = 0 → r ⬝ᵥ v = 0 := by
  constructor
  · intro h v hv
    have hfix := additive_impulse_fixed B v (P *ᵥ v) hv (hfit v) (hmove v)
    calc
      r ⬝ᵥ v = r ⬝ᵥ (P *ᵥ v) := by rw [hfix]
      _ = 0 := by rw [dotProduct_mulVec, h, zero_dotProduct]
  · intro h
    apply dotProduct_eq_zero
    intro x
    rw [← dotProduct_mulVec]
    exact h _ (hfit x)

/-- A unit kick to the first input of a single distinct-site product.
The integrated correction is shared with opposite sign at the output. -/
theorem single_product_impulse (a b c y : ℝ)
    (ha : a = 1 - y) (hb : b = -y) (hc : c = y) (hfit : a + b = c) :
    a = 2 / 3 ∧ b = -1 / 3 ∧ c = 1 / 3 := by
  constructor
  · linear_combination (2 * ha - hb + hc + hfit) / 3
  constructor
  · linear_combination (-ha + 2 * hb + hc + hfit) / 3
  · linear_combination (ha + hb + 2 * hc - hfit) / 3

/-- Two anonymous rows A*A=B, A*B=C. A unit kick only at A, and any total
edge impulses y and z. The ratio 1:2:3 is a consequence of the supplied rows. -/
theorem power_chain_impulse (a b c y z : ℝ)
    (ha : a = 1 - 2 * y - z) (hb : b = y - z) (hc : c = z)
    (hsq : a + a = b) (hmul : a + b = c) :
    a = 1 / 14 ∧ b = 2 / 14 ∧ c = 3 / 14 := by
  have h : a = 1 / 14 := by
    linear_combination (ha + 2 * hb + 3 * hc + 5 * hsq + 3 * hmul) / 14
  have h' : b = 2 / 14 := by linear_combination 2 * h - hsq
  exact ⟨h, h', by linear_combination h + h' - hmul⟩

end GeometryOfNumber
