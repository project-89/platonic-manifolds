import Mathlib.Analysis.InnerProductSpace.Basic

namespace Molecular2D

/- A single molecular coordinate is a vector x on the reference molecules
and z on held-out molecules. X and T evaluate the same descriptor coefficients
on the respective sets, with a constant column for the intercept.
L fits coefficients from reference values only. -/

variable {D R H : Type*} [AddCommGroup D] [Module ℝ D]
  [NormedAddCommGroup R] [InnerProductSpace ℝ R] [AddCommGroup H] [Module ℝ H]

theorem projection_kills_residual (P : R →ₗ[ℝ] R) (hP : ∀ x, P (P x) = P x) (x : R) :
    P (x - P x) = 0 := by
  rw [map_sub, hP, sub_self]

variable (X : D →ₗ[ℝ] R) (L : R →ₗ[ℝ] D) (T : D →ₗ[ℝ] H)

/-- Fitting exactly on the descriptor span suffices, even with dependent columns. -/
theorem reference_residual_projected_zero (fit : ∀ b, X (L (X b)) = X b) (x : R) :
    X (L (x - X (L x))) = 0 := by
  exact projection_kills_residual (X.comp L) (fun y => fit (L y)) x

/-- Orthogonality additionally needs symmetry of the reference projection. -/
theorem reference_residual_orthogonal (fit : ∀ b, X (L (X b)) = X b)
    (symm : ∀ u v, inner ℝ (X (L u)) v = inner ℝ u (X (L v))) (x : R) (b : D) :
    inner ℝ (X b) (x - X (L x)) = 0 := by
  calc
    _ = inner ℝ (X (L (X b))) (x - X (L x)) := by rw [fit]
    _ = 0 := by rw [symm, reference_residual_projected_zero X L fit, inner_zero_right]

theorem reference_residual_invariant (fit : ∀ b, X (L (X b)) = X b) (x : R) (b : D) :
    (x + X b) - X (L (x + X b)) = x - X (L x) := by
  rw [map_add, map_add, fit, add_sub_add_right_eq_sub]

/-- A shared shift cancels everywhere precisely when every invisible reference
direction is also invisible on the held-out design. -/
theorem held_residual_invariant_iff (fit : ∀ b, X (L (X b)) = X b) (x : R) (z : H) :
    (∀ b, (z + T b) - T (L (x + X b)) = z - T (L x)) ↔
      ∀ b, X b = 0 → T b = 0 := by
  constructor
  · intro inv b hb
    have e := inv b
    rw [hb, add_zero] at e
    have a := congrArg (fun w => w + T (L x)) e
    simp only [sub_add_cancel] at a
    exact add_left_cancel (a.trans (add_zero z).symm)
  · intro ker b
    have e := ker (b - L (X b)) (by rw [map_sub, fit, sub_self])
    rw [map_sub, sub_eq_zero] at e
    rw [map_add, map_add, ← e, add_sub_add_right_eq_sub]

/-- Even when shifts cancel, different descriptor laws on the two samples
can leave a perfectly descriptor-linear residual on held-out molecules. -/
theorem held_residual_coefficient_drift (fit : ∀ b, X (L (X b)) = X b)
    (ker : ∀ b, X b = 0 → T b = 0) (b c : D) :
    X b - X (L (X b)) = 0 ∧ T c - T (L (X b)) = T (c - b) := by
  have e := ker (b - L (X b)) (by rw [map_sub, fit, sub_self])
  rw [map_sub, sub_eq_zero] at e
  exact ⟨by rw [fit, sub_self], by rw [map_sub, ← e]⟩

end Molecular2D
