import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum

/- Signed margins for the two assignments of a molecular pair in
a common target chart. No assumption about the map fitting procedure. -/
namespace Molecular2D

open scoped InnerProductSpace

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Scores of the two correct assignments minus their respective alternatives. -/
theorem pair_margin_difference (p q a b : E) :
    ⟪p, a - b⟫_ℝ + ⟪q, b - a⟫_ℝ = ⟪p - q, a - b⟫_ℝ := by
  rw [inner_sub_left, ← neg_sub a b, inner_neg_right, ← sub_eq_add_neg]

/-- The two predictions can have different radii. The linear identity
holds for all scalars and in particular for positive radii. -/
theorem pair_margin_scaled (p q a b : E) (r s : ℝ) :
    r * ⟪p, a - b⟫_ℝ + s * ⟪q, b - a⟫_ℝ = ⟪r • p - s • q, a - b⟫_ℝ := by
  rw [← pair_margin_difference, real_inner_smul_left, real_inner_smul_left]

/-- Restoring each nonzero raw prediction's own length exactly recovers
its contribution to the raw margin. -/
theorem pair_margin_restore (x y a b : E) (hx : x ≠ 0) (hy : y ≠ 0) :
    ‖x‖ * ⟪‖x‖⁻¹ • x, a - b⟫_ℝ + ‖y‖ * ⟪‖y‖⁻¹ • y, b - a⟫_ℝ =
      ⟪x - y, a - b⟫_ℝ := by
  rw [pair_margin_scaled, smul_smul, smul_smul, mul_inv_cancel₀ (norm_ne_zero_iff.mpr hx),
    mul_inv_cancel₀ (norm_ne_zero_iff.mpr hy), one_smul, one_smul]

/-- The imbalance in radii couples to the sum of the two directions. -/
theorem pair_margin_imbalance (p q a b : E) (r s : ℝ) :
    ⟪r • p - s • q, a - b⟫_ℝ =
      (r + s) / 2 * ⟪p - q, a - b⟫_ℝ +
      (r - s) / 2 * ⟪p + q, a - b⟫_ℝ := by
  rw [inner_sub_left, real_inner_smul_left, real_inner_smul_left, inner_sub_left,
    inner_add_left]
  ring

/-- Keep targets (u,v) fixed. All four predictions have unit norm.
The difference grows in squared length from 2 to 4 while both choices flip. -/
theorem pair_longer_reversal (u v : E) (hu : ‖u‖ = 1) (hv : ‖v‖ = 1)
    (huv : ⟪u, v⟫_ℝ = 0) :
    ‖-v‖ = 1 ∧ ‖u - v‖ ^ 2 = 2 ∧ ‖v - -v‖ ^ 2 = 4 ∧
    ⟪u, u - v⟫_ℝ = 1 ∧ ⟪v, v - u⟫_ℝ = 1 ∧
    ⟪v, u - v⟫_ℝ = -1 ∧ ⟪-v, v - u⟫_ℝ = -1 ∧
    ⟪u - v, u - v⟫_ℝ = 2 ∧ ⟪v - -v, u - v⟫_ℝ = -2 := by
  have hvu : ⟪v, u⟫_ℝ = 0 := by rw [real_inner_comm, huv]
  norm_num [norm_add_sq_real, inner_add_left, norm_sub_sq_real, inner_sub_left, inner_sub_right, inner_neg_left,
    inner_neg_right, real_inner_self_eq_norm_sq, hu, hv, huv, hvu]

end Molecular2D
