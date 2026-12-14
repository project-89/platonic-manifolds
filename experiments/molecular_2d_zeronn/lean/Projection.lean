import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Tactic.Ring

/- Interpret matrices as vectors with the real Frobenius inner product.
The class-block means are assumed to be an orthogonal projection. -/
namespace Molecular2D
open scoped RealInnerProductSpace

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- For any unit token-overlap direction in the class residual space,
shared overlap and residual similarity sum to the original inner product
after removing class-pair means. Scores stay on the original scale. -/
theorem similarity_partition (x y cx cy l : E)
    (hx : ⟪x - cx, cy⟫ = 0) (hy : ⟪cx, y - cy⟫ = 0)
    (hl : ⟪l, l⟫ = 1) :
    ⟪x, y⟫ = ⟪cx, cy⟫ + ⟪x - cx, l⟫ * ⟪l, y - cy⟫ +
    ⟪(x - cx) - ⟪x - cx, l⟫ • l, (y - cy) - ⟪l, y - cy⟫ • l⟫ := by
  rw [inner_sub_left] at hx
  rw [inner_sub_right] at hy
  simp only [inner_sub_left, inner_sub_right, real_inner_smul_left, real_inner_smul_right,
    hl, sub_eq_zero.mp hx, sub_eq_zero.mp hy]
  ring

/-- A text view entirely explained by a class component and a multiple
of this token-overlap direction leaves no residual for any query. -/
theorem overlap_residual_zero (q l : E) (a : ℝ) (hl : ⟪l, l⟫ = 1) :
    ⟪q, a • l - ⟪l, a • l⟫ • l⟫ = 0 := by
  simp only [real_inner_smul_right, hl, mul_one, sub_self, inner_zero_right]

end Molecular2D
