import Mathlib.Analysis.InnerProductSpace.Basic

namespace Molecular2D

/- E is the ambient feature space of one centered molecular row.
P projects onto the *fixed* descriptor coefficient span. -/
variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
variable (P : E →ₗ[ℝ] E) (idem : ∀ x, P (P x) = P x)
  (symm : ∀ x y, inner ℝ (P x) y = inner ℝ x (P y))

include idem

/-- Adding an arbitrary vector from the image of P leaves the residual unchanged. -/
theorem feature_residual_shift (x u : E) :
    x + P u - P (x + P u) = x - P x := by
  rw [map_add, idem, add_sub_add_right_eq_sub]

include symm

/-- Pythagorean accounting for the removed and retained feature components. -/
theorem feature_residual_partition (x : E) :
    ‖x‖ ^ 2 = ‖P x‖ ^ 2 + ‖x - P x‖ ^ 2 := by
  have orth : inner ℝ (P x) (x - P x) = 0 := by
    rw [symm, map_sub, idem, sub_self, inner_zero_right]
  have split := norm_add_sq_eq_norm_sq_add_norm_sq_real orth
  rw [add_comm (P x) (x - P x), sub_add_cancel] at split
  simpa only [pow_two] using split

theorem feature_residual_norm_sq_le (x : E) :
    ‖x - P x‖ ^ 2 ≤ ‖x‖ ^ 2 := by
  calc
    _ ≤ ‖P x‖ ^ 2 + ‖x - P x‖ ^ 2 := le_add_of_nonneg_left (sq_nonneg _)
    _ = _ := (feature_residual_partition P idem symm x).symm

theorem feature_residual_dist_sq_le (x y : E) :
    dist (x - P x) (y - P y) ^ 2 ≤ dist x y ^ 2 := by
  rw [dist_eq_norm, dist_eq_norm, sub_sub_sub_comm, ← map_sub]
  exact feature_residual_norm_sq_le P idem symm (x - y)

end Molecular2D
