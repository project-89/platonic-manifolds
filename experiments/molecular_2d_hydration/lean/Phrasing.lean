import Mathlib.Analysis.InnerProductSpace.Orthonormal
import Mathlib.Tactic.Ring

/- The vectors here are the final vectors used to score the comparison.
The prediction may itself be a difference of two mapped molecules. -/
namespace Molecular2D

open scoped InnerProductSpace

variable {E F : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    [NormedAddCommGroup F] [InnerProductSpace ℝ F]

/-- Correct-minus-rival score in a common real inner product space. -/
noncomputable def phrasingMargin (p a b : E) : ℝ := ⟪p, a - b⟫_ℝ

/-- A joint change of orthonormal coordinates preserves every decision. -/
theorem phrasing_isometry (f : E →ₗᵢ[ℝ] F) (p a b : E) :
    phrasingMargin (f p) (f a) (f b) = phrasingMargin p a b := by
  rw [phrasingMargin, ← map_sub, f.inner_map_map, phrasingMargin]

/-- Relabelling an orthonormal codebook preserves all its contrast inner products. -/
theorem phrasing_code_permutation {ι : Type*} {v : ι → E} (h : Orthonormal ℝ v)
    (σ : Equiv.Perm ι) (i j k l : ι) :
    phrasingMargin (v (σ i) - v (σ j)) (v (σ k)) (v (σ l)) =
      phrasingMargin (v i - v j) (v k) (v l) := by
  classical
  simp [phrasingMargin, inner_sub_left, inner_sub_right, orthonormal_iff_ite.mp h]

/-- Holding the prediction fixed isolates the change in target contrast. -/
theorem phrasing_shift (p a b c d : E) :
    phrasingMargin p c d = phrasingMargin p a b + phrasingMargin p (c - a) (d - b) := by
  simp only [phrasingMargin, inner_sub_right]
  ring

/-- All predictions in the reference span tie on a new pair exactly when
each reference contrast is orthogonal to the new contrast. -/
theorem phrasing_span_iff (A : Set E) (c d : E) :
    (∀ p ∈ Submodule.span ℝ A, phrasingMargin p c d = 0) ↔
    (∀ u ∈ A, ⟪u, c - d⟫_ℝ = 0) := by
  constructor
  · exact fun h u hu => h u (Submodule.subset_span hu)
  · intro h p hp
    unfold phrasingMargin
    induction hp using Submodule.span_induction with
    | mem u hu => exact h u hu
    | zero => simp
    | add u v _ _ hu hv => rw [inner_add_left, hu, hv, add_zero]
    | smul t u _ hu => rw [real_inner_smul_left, hu, mul_zero]

/-- One nonzero cross-phrase margin certifies some nonorthogonal reference
contrast, conditional on the prediction lying in their span. -/
theorem phrasing_witness {A : Set E} {p c d : E} (hp : p ∈ Submodule.span ℝ A)
    (hm : phrasingMargin p c d ≠ 0) : ∃ u ∈ A, ⟪u, c - d⟫_ℝ ≠ 0 := by
  by_contra! h
  exact hm ((phrasing_span_iff A c d).mpr h p hp)

end Molecular2D
