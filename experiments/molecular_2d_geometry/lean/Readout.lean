import Mathlib.Analysis.InnerProductSpace.LinearMap
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/- Exact readout identities for two structures and two targets in one real chart.
   The estimates concern the supplied vectors after any projection or alignment. -/
namespace Molecular2D
open scoped RealInnerProductSpace
noncomputable section

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- A positive score favors the matched assignment over the swap. -/
def assignmentMargin (x₁ x₂ y₁ y₂ : E) : ℝ :=
  (⟪x₁, y₁⟫ + ⟪x₂, y₂⟫) - (⟪x₁, y₂⟫ + ⟪x₂, y₁⟫)

theorem assignmentMargin_eq_inner (x₁ x₂ y₁ y₂ : E) :
    assignmentMargin x₁ x₂ y₁ y₂ = ⟪x₁ - x₂, y₁ - y₂⟫ := by
  simp only [assignmentMargin, inner_sub_left, inner_sub_right]
  ring

/-- Each side can have its own common offset, including a class centroid. -/
theorem assignmentMargin_shift (x₁ x₂ y₁ y₂ u v : E) :
    assignmentMargin (x₁ + u) (x₂ + u) (y₁ + v) (y₂ + v) =
      assignmentMargin x₁ x₂ y₁ y₂ := by
  simp only [assignmentMargin_eq_inner, add_sub_add_right_eq_sub]

/-- A shared change of orthogonal frame includes reflections. -/
theorem assignmentMargin_orthogonal (R : E ≃ₗᵢ[ℝ] E) (x₁ x₂ y₁ y₂ : E) :
    assignmentMargin (R x₁) (R x₂) (R y₁) (R y₂) = assignmentMargin x₁ x₂ y₁ y₂ := by
  simp only [assignmentMargin, R.inner_map_map]

/-- The two error differences matter. Common errors cancel exactly. -/
def assignmentErrorBudget (x₁ x₂ y₁ y₂ e₁ e₂ f₁ f₂ : E) : ℝ :=
  ‖e₁ - e₂‖ * ‖y₁ - y₂‖ + (‖x₁ - x₂‖ + ‖e₁ - e₂‖) * ‖f₁ - f₂‖

theorem assignmentMargin_error (x₁ x₂ y₁ y₂ e₁ e₂ f₁ f₂ : E) :
    |assignmentMargin (x₁ + e₁) (x₂ + e₂) (y₁ + f₁) (y₂ + f₂) -
      assignmentMargin x₁ x₂ y₁ y₂| ≤ assignmentErrorBudget x₁ x₂ y₁ y₂ e₁ e₂ f₁ f₂ := by
  rw [assignmentMargin_eq_inner, assignmentMargin_eq_inner, add_sub_add_comm,
    add_sub_add_comm y₁ f₁ y₂ f₂, assignmentErrorBudget]
  let x := x₁ - x₂
  let y := y₁ - y₂
  let e := e₁ - e₂
  let f := f₁ - f₂
  calc
    _ = |⟪e, y⟫ + ⟪x + e, f⟫| := by
      apply congrArg abs
      rw [inner_add_right, inner_add_left]
      unfold x y e f
      ring
    _ ≤ |⟪e, y⟫| + |⟪x + e, f⟫| := abs_add_le _ _
    _ ≤ _ := add_le_add (abs_real_inner_le_norm e y)
      ((abs_real_inner_le_norm (x + e) f).trans
        (mul_le_mul_of_nonneg_right (norm_add_le x e) (norm_nonneg f)))

/-- Both strict decisions survive errors whose budget is smaller than the margin. -/
theorem assignmentMargin_sign_stable (x₁ x₂ y₁ y₂ e₁ e₂ f₁ f₂ : E)
    (gap : assignmentErrorBudget x₁ x₂ y₁ y₂ e₁ e₂ f₁ f₂ < |assignmentMargin x₁ x₂ y₁ y₂|) :
    0 < assignmentMargin x₁ x₂ y₁ y₂ *
      assignmentMargin (x₁ + e₁) (x₂ + e₂) (y₁ + f₁) (y₂ + f₂) := by
  have h := (assignmentMargin_error x₁ x₂ y₁ y₂ e₁ e₂ f₁ f₂).trans_lt gap
  rcases lt_abs.mp h with h | h
  · exact mul_pos ((abs_nonneg _).trans_lt h) (by linarith [(abs_lt.mp h).1])
  · exact mul_pos_of_neg_of_neg (by linarith [(abs_nonneg _).trans_lt h])
      (by linarith [(abs_lt.mp h).2])

/-- Strict separation across the top-k boundary survives perturbation of both
    the query and the references. No ordering within the set is required. -/
theorem top_set_stable {ι : Type*} (S : Set ι) (q e : E) (z f : ι → E)
    (gap : ∀ i ∈ S, ∀ j ∉ S,
      ‖e‖ * ‖z i - z j‖ + (‖q‖ + ‖e‖) * ‖f i - f j‖ < ⟪q, z i⟫ - ⟪q, z j⟫) :
    ∀ i ∈ S, ∀ j ∉ S, ⟪q + e, z j + f j⟫ < ⟪q + e, z i + f i⟫ := by
  intro i hi j hj
  have h := assignmentMargin_error q 0 (z i) (z j) e 0 (f i) (f j)
  simp only [assignmentMargin_eq_inner, assignmentErrorBudget, add_zero, sub_zero,
    inner_sub_right] at h
  linarith [(abs_sub_le_iff.mp h).2, gap i hi j hj]

/-- The normalized direction, with zero mapped to zero. -/
def readoutDirection (x : E) : E := ‖x‖⁻¹ • x

theorem readoutDirection_pos_smul (x : E) {r : ℝ} (hr : 0 < r) :
    readoutDirection (r • x) = readoutDirection x := by
  rw [readoutDirection, readoutDirection, norm_smul, Real.norm_of_nonneg hr.le,
    mul_inv_rev, smul_smul, mul_assoc, inv_mul_cancel₀ hr.ne', mul_one]

/-- Two distinct radii give a strict self-match. Every shared function of
    direction alone ties on this pair, even with the full targets available. -/
theorem direction_only_loses_strict_match (x : E) (hx : x ≠ 0)
    {r s : ℝ} (hr : 0 < r) (hs : 0 < s) (hne : r ≠ s) :
    0 < assignmentMargin (r • x) (s • x) (r • x) (s • x) ∧
    ∀ g : E → E, assignmentMargin (g (readoutDirection (r • x)))
      (g (readoutDirection (s • x))) (r • x) (s • x) = 0 := by
  constructor
  · have h : r • x ≠ s • x := fun h => hne (smul_left_injective ℝ hx h)
    rw [assignmentMargin_eq_inner, real_inner_self_eq_norm_sq]
    exact sq_pos_of_pos (norm_pos_iff.mpr (sub_ne_zero.mpr h))
  · intro g
    rw [readoutDirection_pos_smul x hr, readoutDirection_pos_smul x hs,
      assignmentMargin_eq_inner, sub_self, inner_zero_left]

end
end Molecular2D
