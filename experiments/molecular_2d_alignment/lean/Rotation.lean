import Mathlib.Analysis.InnerProductSpace.LinearMap
import Mathlib.Tactic.Linarith

/- All vectors are coordinates after the respective projections.
   A maps structure to text and B maps that same text chart to a model layer. -/
namespace Molecular2D
open scoped RealInnerProductSpace

variable {E F G : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
  [NormedAddCommGroup F] [InnerProductSpace ℝ F]
  [NormedAddCommGroup G] [InnerProductSpace ℝ G]
  (A : E ≃ₗᵢ[ℝ] F) (B : F ≃ₗᵢ[ℝ] G)

/-- Reorienting the intermediate basis consistently cancels at composition. -/
theorem text_frame_cancels (Q : F ≃ₗᵢ[ℝ] F) (x : E) :
    (Q.symm.trans B) ((A.trans Q) x) = B (A x) := by
  simp

/-- A per-query or per-difference counterpart of Foundation's Frobenius bound. -/
theorem rotation_transfer (x : E) (z : F) (y : G) :
    ‖B (A x) - y‖ ≤ ‖A x - z‖ + ‖B z - y‖ := by
  calc
    _ ≤ ‖B (A x) - B z‖ + ‖B z - y‖ := by
      simpa only [dist_eq_norm] using dist_triangle (B (A x)) (B z) y
    _ = _ := by rw [← B.map_sub, B.norm_map]

/-- The composed prediction beats a rival by distance whenever the rival
    is farther from the true target than twice the two-leg error budget. -/
theorem rotation_retrieval (x : E) (z : F) (y rival : G)
    (h : 2 * (‖A x - z‖ + ‖B z - y‖) < ‖y - rival‖) :
    ‖B (A x) - y‖ < ‖B (A x) - rival‖ := by
  have ht := dist_triangle y (B (A x)) rival
  rw [dist_comm y (B (A x))] at ht
  simp only [dist_eq_norm] at ht
  linarith [rotation_transfer A B x z y]

/-- A sharper paired certificate works on differences. Any common translation
    error on the two observations cancels from each leg's budget. -/
theorem rotation_match (x₁ x₂ : E) (z₁ z₂ : F) (y₁ y₂ : G)
    (h : ‖A (x₁ - x₂) - (z₁ - z₂)‖ + ‖B (z₁ - z₂) - (y₁ - y₂)‖ < ‖y₁ - y₂‖) :
    ⟪B (A x₁), y₂⟫ + ⟪B (A x₂), y₁⟫ < ⟪B (A x₁), y₁⟫ + ⟪B (A x₂), y₂⟫ := by
  have ht := (rotation_transfer A B (x₁ - x₂) (z₁ - z₂) (y₁ - y₂)).trans_lt h
  rw [A.map_sub, B.map_sub, norm_sub_rev] at ht
  have pos := (norm_nonneg _).trans_lt ht
  have hc := (real_inner_le_norm _ _).trans_lt (mul_lt_mul_of_pos_right ht pos)
  rw [inner_sub_left, real_inner_self_eq_norm_mul_norm, inner_sub_left,
    inner_sub_right, inner_sub_right] at hc
  linarith

end Molecular2D
