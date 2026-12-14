import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Tactic.Linarith

namespace Molecular2D
open scoped RealInnerProductSpace

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- A single unit profile can agree strongly with two descriptions only
when the two unit description profiles agree with each other. -/
theorem agreement_sum_sq (x y z : E)
    (hx : ‖x‖ = 1) (hy : ‖y‖ = 1) (hz : ‖z‖ = 1) :
    (⟪x, y⟫ + ⟪x, z⟫) ^ 2 ≤ 2 * (1 + ⟪y, z⟫) := by
  have h := pow_le_pow_left₀ (abs_nonneg _) (abs_real_inner_le_norm x (y + z)) 2
  rw [sq_abs, inner_add_right, hx, one_mul, norm_add_sq_real, hy, hz] at h
  linarith

/-- Absolute mean agreement is at most the length of the mean description. -/
theorem agreement_mean_ceiling (x y z : E)
    (hx : ‖x‖ = 1) (hy : ‖y‖ = 1) (hz : ‖z‖ = 1) :
    |(⟪x, y⟫ + ⟪x, z⟫) / 2| ≤ Real.sqrt ((1 + ⟪y, z⟫) / 2) := by
  apply Real.le_sqrt_of_sq_le
  rw [sq_abs]
  linarith [agreement_sum_sq x y z hx hy hz]

/-- The difference between the two agreement scores is bounded in
absolute value by the distance between the description profiles. -/
theorem agreement_difference_sq (x y z : E)
    (hx : ‖x‖ = 1) (hy : ‖y‖ = 1) (hz : ‖z‖ = 1) :
    (⟪x, y⟫ - ⟪x, z⟫) ^ 2 ≤ 2 * (1 - ⟪y, z⟫) := by
  have h := pow_le_pow_left₀ (abs_nonneg _) (abs_real_inner_le_norm x (y - z)) 2
  rw [sq_abs, inner_sub_right, hx, one_mul, norm_sub_sq_real, hy, hz] at h
  linarith

/-- Necessary mutual agreement for both scores to reach a fixed nonnegative target. -/
theorem agreement_joint_target (x y z : E)
    (hx : ‖x‖ = 1) (hy : ‖y‖ = 1) (hz : ‖z‖ = 1)
    (t : ℝ) (ht : 0 ≤ t) (hxy : t ≤ ⟪x, y⟫) (hxz : t ≤ ⟪x, z⟫) :
    2 * t ^ 2 - 1 ≤ ⟪y, z⟫ := by
  have h := pow_le_pow_left₀ (add_nonneg ht ht) (add_le_add hxy hxz) 2
  linarith [agreement_sum_sq x y z hx hy hz]

/-- Cauchy–Schwarz on the two residuals orthogonal to x yields a three-way
consistency check, including when a residual vanishes. -/
theorem agreement_residual_sq (x y z : E)
    (hx : ‖x‖ = 1) (hy : ‖y‖ = 1) (hz : ‖z‖ = 1) :
    (⟪y, z⟫ - ⟪x, y⟫ * ⟪x, z⟫) ^ 2 ≤
      (1 - ⟪x, y⟫ ^ 2) * (1 - ⟪x, z⟫ ^ 2) := by
  have residual (w : E) (hw : ‖w‖ = 1) :
      ‖w - ⟪x, w⟫ • x‖ ^ 2 = 1 - ⟪x, w⟫ ^ 2 := by
    rw [norm_sub_sq_real, hw, norm_smul, hx, mul_one, Real.norm_eq_abs, sq_abs,
      real_inner_smul_right, real_inner_comm x w]
    ring
  have h := pow_le_pow_left₀ (abs_nonneg _)
    (abs_real_inner_le_norm (y - ⟪x, y⟫ • x) (z - ⟪x, z⟫ • x)) 2
  rw [sq_abs, mul_pow, residual y hy, residual z hz] at h
  have he : ⟪y - ⟪x, y⟫ • x, z - ⟪x, z⟫ • x⟫ = ⟪y, z⟫ - ⟪x, y⟫ * ⟪x, z⟫ := by
    rw [inner_sub_left, real_inner_smul_left, inner_sub_right, inner_sub_right,
      real_inner_smul_right, real_inner_smul_right, real_inner_self_eq_norm_sq, hx,
      real_inner_comm x y]
    ring
  rwa [he] at h

end Molecular2D
