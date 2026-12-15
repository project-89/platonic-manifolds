import Mathlib.Analysis.InnerProductSpace.Projection.FiniteDimensional
import Mathlib.LinearAlgebra.Dimension.OrzechProperty

/- A fixed orthogonal fit Q specifies its images of the observed source rows.
   Characterize the freedom that remains at a new source row. -/
namespace Molecular2D

open Module Submodule

variable {ι E F : Type*}
  [NormedAddCommGroup E] [InnerProductSpace ℝ E]
  [NormedAddCommGroup F] [InnerProductSpace ℝ F]

/-- A nontrivial weighted zero sum costs at least one dimension.
For centered rows normalized to unit length the weights are their old lengths. -/
theorem anchor_rank_of_centering [Fintype ι] (a : ι → E) (w : ι → ℝ)
    (hc : ∑ i, w i • a i = 0) (hw : ∃ i, w i ≠ 0) :
    finrank ℝ (span ℝ (Set.range a)) < Fintype.card ι := by
  have h : ¬ LinearIndependent ℝ a :=
    Fintype.not_linearIndependent_iff.mpr ⟨w, hc, hw⟩
  exact lt_of_not_ge (fun hle => h (linearIndependent_iff_card_le_finrank_span.mpr hle))

/-- A subset taken after centering on a larger population can lose the
zero-sum constraint. This weaker dimension bound needs no centering. -/
theorem anchor_unseen_dimension [Fintype ι] [FiniteDimensional ℝ E] (a : ι → E) :
    finrank ℝ E ≤ Fintype.card ι + finrank ℝ (span ℝ (Set.range a))ᗮ := by
  calc
    _ = finrank ℝ (span ℝ (Set.range a)) + finrank ℝ (span ℝ (Set.range a))ᗮ :=
      (finrank_add_finrank_orthogonal _).symm
    _ ≤ _ := Nat.add_le_add_right (finrank_range_le_card a) _

variable [FiniteDimensional ℝ E]

/-- Two orthogonal maps that coincide at each source anchor agree on
the projection of the query, bounding their separation on the full query. -/
theorem anchor_query_bound (a : ι → E) (Q R : E ≃ₗᵢ[ℝ] F) (x : E)
    (h : ∀ i, R (a i) = Q (a i)) :
    dist (Q x) (R x) ≤ 2 * ‖x - (span ℝ (Set.range a)).starProjection x‖ := by
  let S := span ℝ (Set.range a)
  have he : Set.EqOn R.toLinearEquiv.toLinearMap Q.toLinearEquiv.toLinearMap (Set.range a) :=
    Set.forall_mem_range.mpr h
  have hp : R (S.starProjection x) = Q (S.starProjection x) := by
    apply LinearMap.eqOn_span he
    exact (S.orthogonalProjection x).property
  calc
    _ ≤ dist (Q x) (Q (S.starProjection x)) + dist (Q (S.starProjection x)) (R x) :=
      dist_triangle _ _ _
    _ = dist x (S.starProjection x) + dist (S.starProjection x) x := by
      rw [Q.dist_map, ← hp, R.dist_map]
    _ = _ := by rw [dist_comm _ x, dist_eq_norm, two_mul]

/-- The upper bound is sharp simultaneously for every query. Precompose
with reflection through the anchor span, fixing all training predictions. -/
theorem anchor_query_bound_attained (a : ι → E) (Q : E ≃ₗᵢ[ℝ] F) :
    ∃ R : E ≃ₗᵢ[ℝ] F, (∀ i, R (a i) = Q (a i)) ∧
      ∀ x, dist (Q x) (R x) = 2 * ‖x - (span ℝ (Set.range a)).starProjection x‖ := by
  let S := span ℝ (Set.range a)
  refine ⟨S.reflection.trans Q, ?_, ?_⟩
  · intro i
    change Q (S.reflection (a i)) = Q (a i)
    exact congrArg Q (reflection_mem_subspace_eq_self (subset_span (Set.mem_range_self i)))
  · intro x
    change dist (Q x) (Q (S.reflection x)) = 2 * ‖x - S.starProjection x‖
    have h : x - S.reflection x = (2 : ℝ) • (x - S.starProjection x) := by
      rw [reflection_apply, two_smul ℕ, two_smul ℝ]
      abel
    rw [Q.dist_map, dist_eq_norm, h, norm_smul, Real.norm_two]

/-- A query has the same prediction under all orthogonal completions
of the specified anchor images exactly when it lies in the source span. -/
theorem anchor_query_unique_iff (a : ι → E) (Q : E ≃ₗᵢ[ℝ] F) (x : E) :
    (∀ R : E ≃ₗᵢ[ℝ] F, (∀ i, R (a i) = Q (a i)) → R x = Q x) ↔
      x ∈ span ℝ (Set.range a) := by
  constructor
  · intro h
    let S := span ℝ (Set.range a)
    have he := h (S.reflection.trans Q) (fun i =>
      congrArg Q (reflection_mem_subspace_eq_self (subset_span (Set.mem_range_self i))))
    exact (reflection_eq_self_iff x).mp (Q.injective he)
  · intro hx R h
    exact LinearMap.eqOn_span (f := R.toLinearEquiv.toLinearMap)
      (g := Q.toLinearEquiv.toLinearMap) (Set.forall_mem_range.mpr h) hx

end Molecular2D
