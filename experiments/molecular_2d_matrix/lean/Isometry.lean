import Mathlib.Analysis.InnerProductSpace.LinearMap
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum

/- Compare paired rows in the spaces where the isometry is asserted.
   A projected source and a full target need not have the same dimension. -/
namespace Molecular2D
open scoped RealInnerProductSpace

variable {E F : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
  [NormedAddCommGroup F] [InnerProductSpace ℝ F]

/-- A single linear isometry with small row errors must preserve pairwise
similarity up to the sum of those errors. Only the two cross norms enter. -/
theorem pair_similarity_bound (Q : E →ₗᵢ[ℝ] F) (x z : E) (y w : F)
    (hz : ‖z‖ = 1) (hy : ‖y‖ = 1) :
    |⟪x, z⟫ - ⟪y, w⟫| ≤ ‖Q x - y‖ + ‖Q z - w‖ := by
  have h : ⟪x, z⟫ - ⟪y, w⟫ = ⟪Q x - y, Q z⟫ + ⟪y, Q z - w⟫ := by
    rw [inner_sub_left, inner_sub_right, Q.inner_map_map]
    ring
  rw [h]
  refine (abs_add_le _ _).trans ?_
  simpa only [Q.norm_map, hz, hy, mul_one, one_mul] using
    add_le_add (abs_real_inner_le_norm (Q x - y) (Q z))
      (abs_real_inner_le_norm y (Q z - w))

/-- One discrepant pair obstructs every isometry at the stated uniform
error tolerance. No fitted map is needed to evaluate the premise. -/
theorem pair_similarity_obstruction (x z : E) (y w : F) (ε : ℝ)
    (hz : ‖z‖ = 1) (hy : ‖y‖ = 1)
    (gap : 2 * ε < |⟪x, z⟫ - ⟪y, w⟫|) :
    ¬ ∃ Q : E →ₗᵢ[ℝ] F, ‖Q x - y‖ ≤ ε ∧ ‖Q z - w‖ ≤ ε := by
  rintro ⟨Q, h₁, h₂⟩
  linarith [pair_similarity_bound Q x z y w hz hy]

/-- Two unit queries u and v retrieve their respective unit targets u and w
under the identity map. No linear isometry realizes both matched pairs. -/
theorem perfect_retrieval_without_isometry (u v : E)
    (hu : ⟪u, u⟫ = 1) (hv : ⟪v, v⟫ = 1) (huv : ⟪u, v⟫ = 0) :
    ∃ w : E, ⟪w, w⟫ = 1 ∧ ⟪u, w⟫ = 3/5 ∧
      ⟪u, w⟫ < ⟪u, u⟫ ∧ ⟪v, u⟫ < ⟪v, w⟫ ∧
      ¬ ∃ Q : E →ₗᵢ[ℝ] E, Q u = u ∧ Q v = w := by
  let w := (3/5 : ℝ) • u + (4/5 : ℝ) • v
  have hvu : ⟪v, u⟫ = 0 := by rw [real_inner_comm, huv]
  have huw : ⟪u, w⟫ = 3/5 := by
    norm_num only [w, inner_add_right, real_inner_smul_right, hu, huv]
  refine ⟨w, ?_, huw, by linarith, ?_, ?_⟩
  · norm_num only [w, inner_add_left, inner_add_right, real_inner_smul_left,
      real_inner_smul_right, hu, hv, huv, hvu]
  · norm_num only [w, inner_add_right, real_inner_smul_right, hv, hvu]
  · rintro ⟨Q, h₁, h₂⟩
    have he := Q.inner_map_map u v
    rw [h₁, h₂, huv, huw] at he
    norm_num at he

end Molecular2D
