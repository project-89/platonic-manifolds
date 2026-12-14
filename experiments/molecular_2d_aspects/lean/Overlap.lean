import Mathlib.Analysis.InnerProductSpace.PiL2

namespace Molecular2D
open scoped RealInnerProductSpace
open Submodule

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
variable {U V : Submodule ℝ E}
variable {ι κ ι' κ' : Type*} [Fintype ι] [Fintype κ] [Fintype ι'] [Fintype κ']

/-- Squared Frobenius norm of the matrix of cross-frame inner products. -/
noncomputable def aspectOverlap (u : OrthonormalBasis ι ℝ U) (v : OrthonormalBasis κ ℝ V) : ℝ :=
  ∑ i, ∑ j, ⟪(u i : E), (v j : E)⟫ ^ 2

/-- The aspect comparison is symmetric even for unequal frame sizes. -/
theorem aspectOverlap_symm (u : OrthonormalBasis ι ℝ U) (v : OrthonormalBasis κ ℝ V) :
    aspectOverlap u v = aspectOverlap v u := by
  unfold aspectOverlap
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun i _ =>
    congrArg (· ^ 2) (real_inner_comm _ _)

/-- Overlap equals the total squared length retained by projecting one
orthonormal basis into the other subspace. -/
theorem aspectOverlap_projection [V.HasOrthogonalProjection]
    (u : OrthonormalBasis ι ℝ U) (v : OrthonormalBasis κ ℝ V) :
    aspectOverlap u v = ∑ i, ‖V.orthogonalProjection (u i : E)‖ ^ 2 := by
  unfold aspectOverlap
  refine Finset.sum_congr rfl fun i _ => ?_
  simpa only [inner_orthogonalProjection_eq_of_mem_right] using
    v.sum_sq_inner_left (V.orthogonalProjection (u i : E))

/-- Changing orthonormal bases independently, including their index types,
does not affect the score for the same two subspaces. -/
theorem aspectOverlap_basis_independent [U.HasOrthogonalProjection] [V.HasOrthogonalProjection]
    (u : OrthonormalBasis ι ℝ U) (v : OrthonormalBasis κ ℝ V)
    (u' : OrthonormalBasis ι' ℝ U) (v' : OrthonormalBasis κ' ℝ V) :
    aspectOverlap u v = aspectOverlap u' v' := by
  calc
    aspectOverlap u v = aspectOverlap u v' := by
      rw [aspectOverlap_projection, aspectOverlap_projection]
    _ = aspectOverlap u' v' := by
      rw [aspectOverlap_symm u v', aspectOverlap_symm u' v',
        aspectOverlap_projection, aspectOverlap_projection]

/-- The directions outside the second aspect account for the entire
difference between the first dimension and the overlap. -/
theorem aspectOverlap_complement [V.HasOrthogonalProjection]
    (u : OrthonormalBasis ι ℝ U) (v : OrthonormalBasis κ ℝ V) :
    aspectOverlap u v + (∑ i, ‖Vᗮ.orthogonalProjection (u i : E)‖ ^ 2) =
      (Fintype.card ι : ℝ) := by
  rw [aspectOverlap_projection, ← Finset.sum_add_distrib]
  simp only [← Submodule.norm_sq_eq_add_norm_sq_projection]
  have hu (i : ι) : ‖(u i : E)‖ = 1 := u.orthonormal.norm_eq_one i
  simp [hu]

/-- The smaller dimension bounds the shared projection energy. -/
theorem aspectOverlap_bounds [U.HasOrthogonalProjection] [V.HasOrthogonalProjection]
    (u : OrthonormalBasis ι ℝ U) (v : OrthonormalBasis κ ℝ V) :
    0 ≤ aspectOverlap u v ∧
      aspectOverlap u v ≤ min (Fintype.card ι : ℝ) (Fintype.card κ : ℝ) := by
  refine ⟨Finset.sum_nonneg fun i _ => Finset.sum_nonneg fun j _ => sq_nonneg _, le_min ?_ ?_⟩
  · rw [← aspectOverlap_complement u v]
    exact le_add_of_nonneg_right (Finset.sum_nonneg fun _ _ => sq_nonneg _)
  · rw [aspectOverlap_symm, ← aspectOverlap_complement v u]
    exact le_add_of_nonneg_right (Finset.sum_nonneg fun _ _ => sq_nonneg _)

/-- For two frames of the same positive size, dividing by that size gives
a fraction of projection energy between zero and one. -/
theorem aspectOverlap_fraction [U.HasOrthogonalProjection] [V.HasOrthogonalProjection]
    (u : OrthonormalBasis ι ℝ U) (v : OrthonormalBasis ι ℝ V)
    (hk : 0 < (Fintype.card ι : ℝ)) :
    0 ≤ aspectOverlap u v / (Fintype.card ι : ℝ) ∧
      aspectOverlap u v / (Fintype.card ι : ℝ) ≤ 1 := by
  obtain ⟨lo, hi⟩ := aspectOverlap_bounds u v
  exact ⟨div_nonneg lo hk.le, (div_le_one hk).mpr (le_trans hi (min_le_left _ _))⟩

end Molecular2D
