import Mathlib.Analysis.InnerProductSpace.Projection.FiniteDimensional
import Mathlib.Tactic.Ring

/- Retrieval after a change of molecular anchors. The two name vectors may
   have unequal norms after projection from the native language chart. -/
namespace Molecular2D

open Submodule
open scoped InnerProductSpace

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

noncomputable def nameMargin (p a b : E) : ℝ := ⟪p, a⟫_ℝ - ⟪p, b⟫_ℝ

/-- Only the component of the prediction change along the name contrast counts. -/
theorem name_margin_change (p q a b : E) :
    nameMargin q a b - nameMargin p a b = ⟪q - p, a - b⟫_ℝ := by
  rw [inner_sub_left, inner_sub_right, inner_sub_right]
  rfl

/-- Any component common to the two final targets cancels. -/
theorem name_margin_common (p a b c : E) :
    nameMargin p (a + c) (b + c) = nameMargin p a b := by
  unfold nameMargin
  rw [inner_add_right, inner_add_right]
  ring

theorem name_margin_bound (p q a b : E) :
    |nameMargin q a b - nameMargin p a b| ≤ ‖q - p‖ * ‖a - b‖ := by
  rw [name_margin_change]
  exact abs_real_inner_le_norm _ _

/-- Apply to each distractor separately for a strict winner in a multiple choice task. -/
theorem name_margin_stable (p q a b : E) (tol : ℝ)
    (h : tol + ‖q - p‖ * ‖a - b‖ < nameMargin p a b) :
    tol < nameMargin q a b := by
  linarith [(abs_le.mp (name_margin_bound p q a b)).1]

/-- In a fixed chart, the score lost by truncating the query is exactly
the omitted query's alignment with the omitted name contrast. -/
theorem name_margin_omitted (S : Submodule ℝ E) [S.HasOrthogonalProjection] (x a b : E) :
    nameMargin x a b - nameMargin (S.starProjection x) a b =
    ⟪x - S.starProjection x, (a - b) - S.starProjection (a - b)⟫_ℝ := by
  rw [name_margin_change, inner_sub_right _ (a - b) (S.starProjection (a - b)),
    starProjection_inner_eq_zero x _ (starProjection_apply_mem S (a - b)), sub_zero]

/-- The deficit bound has both a source term and a candidate-pair term. -/
theorem name_margin_omitted_bound (S : Submodule ℝ E) [S.HasOrthogonalProjection] (x a b : E) :
    |nameMargin x a b - nameMargin (S.starProjection x) a b| ≤
      ‖x - S.starProjection x‖ * ‖(a - b) - S.starProjection (a - b)‖ := by
  rw [name_margin_omitted]
  exact abs_real_inner_le_norm _ _

noncomputable def nameDirection (x : E) : E := ‖x‖⁻¹ • x

/-- With a nonzero projected query, a strictly positive raw margin above the
readout tolerance times projected length stays above tolerance after normalization. -/
theorem name_margin_normalized (x a b : E) (hx : x ≠ 0) (tol : ℝ) :
    tol < nameMargin (nameDirection x) a b ↔ tol * ‖x‖ < nameMargin x a b := by
  unfold nameDirection nameMargin
  rw [real_inner_smul_left, real_inner_smul_left, ← mul_sub, ← div_eq_inv_mul]
  exact lt_div_iff₀ (norm_pos_iff.mpr hx)

/-- Sufficient condition for the normalized projected query to preserve
a strict win for the first candidate, allowing an arbitrary tie tolerance. -/
theorem name_margin_survives (S : Submodule ℝ E) [S.HasOrthogonalProjection]
    (x a b : E) (hp : S.starProjection x ≠ 0) (tol : ℝ)
    (h : tol * ‖S.starProjection x‖ +
      ‖x - S.starProjection x‖ * ‖(a - b) - S.starProjection (a - b)‖ < nameMargin x a b) :
    tol < nameMargin (nameDirection (S.starProjection x)) a b := by
  rw [name_margin_normalized _ _ _ hp]
  linarith [(abs_le.mp (name_margin_omitted_bound S x a b)).2]

/-- Take two orthogonal unit axes, an identity alignment and two name
candidates u (correct) and v (distractor). Replacing the first axis with the
second or keeping both captures more of the same query but reverses the choice. -/
theorem name_coverage_reversal (u v : E) (hu : ‖u‖ = 1) (hv : ‖v‖ = 1)
    (huv : ⟪u, v⟫_ℝ = 0) :
    let x := (3/5 : ℝ) • u + (4/5 : ℝ) • v
    let y := (ℝ ∙ u).starProjection x
    let z := (ℝ ∙ v).starProjection x
    ‖x‖ ^ 2 = 1 ∧ ‖y‖ ^ 2 = 9/25 ∧ ‖z‖ ^ 2 = 16/25 ∧
    nameMargin (nameDirection y) u v = 1 ∧
    nameMargin (nameDirection z) u v = -1 ∧
    nameMargin (nameDirection x) u v = -(1/5) := by
  intro x y z
  have hvu : ⟪v, u⟫_ℝ = 0 := by rw [real_inner_comm, huv]
  have hx : ‖x‖ ^ 2 = 1 := by
    unfold x
    rw [norm_add_sq_real, real_inner_smul_left, real_inner_smul_right, huv, norm_smul,
      norm_smul, hu, hv, Real.norm_eq_abs, Real.norm_eq_abs]
    norm_num
  have hnx : ‖x‖ = 1 := by nlinarith [norm_nonneg x]
  have hy : y = (3/5 : ℝ) • u := by
    unfold y x
    rw [starProjection_unit_singleton ℝ hu, inner_add_right, real_inner_smul_right,
      real_inner_smul_right, real_inner_self_eq_norm_sq, hu, huv]
    norm_num
  have hz : z = (4/5 : ℝ) • v := by
    unfold z x
    rw [starProjection_unit_singleton ℝ hv, inner_add_right, real_inner_smul_right,
      real_inner_smul_right, real_inner_self_eq_norm_sq, hv, hvu]
    norm_num
  refine ⟨hx, ?_, ?_, ?_, ?_, ?_⟩
  · rw [hy, norm_smul, hu, Real.norm_eq_abs]
    norm_num
  · rw [hz, norm_smul, hv, Real.norm_eq_abs]
    norm_num
  · rw [hy, nameDirection, norm_smul, hu, Real.norm_eq_abs, smul_smul]
    norm_num [nameMargin, real_inner_self_eq_norm_sq, hu, huv]
  · rw [hz, nameDirection, norm_smul, hv, Real.norm_eq_abs, smul_smul]
    norm_num [nameMargin, real_inner_self_eq_norm_sq, hv, hvu]
  · rw [nameDirection, hnx, inv_one, one_smul]
    unfold nameMargin x
    norm_num [inner_add_left, real_inner_smul_left, real_inner_self_eq_norm_sq, hu, hv, huv, hvu]

end Molecular2D

namespace Molecular2D

open Submodule
open scoped InnerProductSpace

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Even with a perfect match between the full query and its correct name,
swapping to a better-covered line can make its normalized retrieval fail. -/
theorem name_exact_swap_reversal (u v : E) (hu : ‖u‖ = 1) (hv : ‖v‖ = 1)
    (huv : ⟪u, v⟫_ℝ = 0) :
    let x := (3/5 : ℝ) • u + (4/5 : ℝ) • v
    let y := (ℝ ∙ u).starProjection x
    let z := (ℝ ∙ v).starProjection x
    ‖x‖ ^ 2 = 1 ∧ ‖y‖ ^ 2 = 9/25 ∧ ‖z‖ ^ 2 = 16/25 ∧
    nameMargin (nameDirection y) x v = 3/5 ∧
    nameMargin (nameDirection z) x v = -(1/5) ∧
    nameMargin (nameDirection x) x v = 1/5 := by
  intro x y z
  obtain ⟨hx, hy, hz, _⟩ := name_coverage_reversal u v hu hv huv
  change ‖x‖ ^ 2 = 1 at hx
  have hnx : ‖x‖ = 1 := by nlinarith [norm_nonneg x]
  have hvu : ⟪v, u⟫_ℝ = 0 := by rw [real_inner_comm, huv]
  have hux : ⟪u, x⟫_ℝ = 3/5 := by
    unfold x
    norm_num [inner_add_right, real_inner_smul_right, real_inner_self_eq_norm_sq, hu, huv]
  have hvx : ⟪v, x⟫_ℝ = 4/5 := by
    unfold x
    norm_num [inner_add_right, real_inner_smul_right, real_inner_self_eq_norm_sq, hv, hvu]
  refine ⟨hx, hy, hz, ?_, ?_, ?_⟩
  · unfold y
    rw [starProjection_unit_singleton ℝ hu, hux, nameDirection, norm_smul, hu,
      Real.norm_eq_abs, smul_smul]
    norm_num [nameMargin, hux, huv]
  · unfold z
    rw [starProjection_unit_singleton ℝ hv, hvx, nameDirection, norm_smul, hv,
      Real.norm_eq_abs, smul_smul]
    norm_num [nameMargin, hvx, real_inner_self_eq_norm_sq, hv]
  · rw [nameDirection, hnx, inv_one, one_smul, nameMargin, real_inner_self_eq_norm_sq,
      hx, real_inner_comm v x, hvx]
    norm_num

end Molecular2D
