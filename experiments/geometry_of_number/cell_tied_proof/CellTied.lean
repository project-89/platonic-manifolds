import Foundation.Rung2_Matter_3D.UnifiedAlignmentCliffordCLRLivingSlabAndKirchhoffThresholds

/-! Conditional continuous-time ascent for one common positive gain. -/
namespace GeometryOfNumber.CellTied
open Foundation.Rung0.CliffordMotherPrimitive (R_SU2 R_SU2_pos)
open Foundation.Rung2.UnifiedAlignmentCliffordCLRLivingSlabAndKirchhoffThresholds
  (alignedCliffordCLR_SU2)
open scoped RealInnerProductSpace

/-- c is the mean signed alignment, m is the number of unordered bonds,
and U charges maintenance once per bond. No assumption on the sign of c. -/
theorem capital_rate {m η r t v : ℝ} {k c U : ℝ → ℝ}
    (_hη : 0 < η) (hr : 0 < r) (hp : 0 < k t)
    (hk : HasDerivAt k (alignedCliffordCLR_SU2 η r (c t) (k t)) t)
    (hc : HasDerivAt c v t)
    (hU : HasDerivAt U (2 * k t / (r * R_SU2 (k t))) (k t)) :
    HasDerivAt (fun s => m * (k s * c s - U (k s)))
      (m * k t * v + m * (deriv k t) ^ 2 / (η * R_SU2 (k t))) t := by
  have hR := R_SU2_pos hp
  refine (((hk.mul hc).sub (hU.comp t hk)).const_mul m).congr_deriv ?_
  rw [hk.deriv]
  unfold alignedCliffordCLR_SU2
  field_simp
  ring

/-- Spin alignment is allowed to be negative. Its rate must be nonnegative. -/
theorem ascent {m η r t v : ℝ} {k c U : ℝ → ℝ}
    (hm : 0 ≤ m) (hη : 0 < η) (hr : 0 < r) (hp : 0 < k t)
    (hk : HasDerivAt k (alignedCliffordCLR_SU2 η r (c t) (k t)) t)
    (hc : HasDerivAt c v t) (hv : 0 ≤ v)
    (hU : HasDerivAt U (2 * k t / (r * R_SU2 (k t))) (k t)) :
    0 ≤ deriv (fun s => m * (k s * c s - U (k s))) t := by
  rw [(capital_rate (m := m) hη hr hp hk hc hU).deriv]
  exact add_nonneg (mul_nonneg (mul_nonneg hm hp.le) hv)
    (div_nonneg (mul_nonneg hm (sq_nonneg _)) (mul_pos hη (R_SU2_pos hp)).le)

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Pulling the common strength out of the projected field at one site. -/
theorem scaled_field (q h : E) (k : ℝ) :
    k • h - ⟪q, k • h⟫ • q = k • (h - ⟪q, h⟫ • q) := by
  rw [real_inner_smul_right, smul_sub, smul_smul]

/-- h is the signed field before dividing by degree. -/
theorem tangent_work {q h w : E} {k r : ℝ} (ht : ⟪q, w⟫ = 0)
    (hw : k • h - ⟪q, k • h⟫ • q = r • w) :
    k * ⟪h, w⟫ = r * ‖w‖ ^ 2 := by
  have e := congrArg (fun a : E => ⟪a, w⟫) hw
  simpa only [inner_sub_left, real_inner_smul_left, ht, mul_zero,
    sub_zero, real_inner_self_eq_norm_sq] using e

/-- Reparametrizing a unit-strength solution gives the shared-strength
spin velocity when the clock derivative is the shared strength. -/
theorem spin_clock {V : E → E} {q : ℝ → E} {τ : ℝ → ℝ} {k t : ℝ}
    (hq : HasDerivAt q (V (q (τ t))) (τ t)) (hτ : HasDerivAt τ k t) :
    HasDerivAt (q ∘ τ) (k • V ((q ∘ τ) t)) t :=
  hq.scomp t hτ

#print axioms capital_rate
#print axioms ascent
#print axioms scaled_field
#print axioms tangent_work
#print axioms spin_clock
end GeometryOfNumber.CellTied
