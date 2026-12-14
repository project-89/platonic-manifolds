import Mathlib.Analysis.InnerProductSpace.PiL2
import Mathlib.Tactic.Linarith

namespace Molecular2D
open scoped RealInnerProductSpace
open Submodule

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
variable (V : Fin 4 → Submodule ℝ E) [∀ i, (V i).HasOrthogonalProjection]

/-- Mean squared projection of a single direction onto four subspaces. -/
noncomputable def meanRetention (x : E) : ℝ :=
  (∑ i, ‖(V i).orthogonalProjection x‖ ^ 2) / 4

/-- A concatenation of four orthonormal frames computes the same mean.
Orthonormality is needed only within frames. -/
theorem meanRetention_frames {κ : Type*} [Fintype κ]
    (v : ∀ i, OrthonormalBasis κ ℝ (V i)) (x : E) :
    meanRetention V x = (∑ i, ∑ j, ⟪x, (v i j : E)⟫ ^ 2) / 4 := by
  unfold meanRetention
  congr 1
  refine Finset.sum_congr rfl fun i _ => ?_
  simpa only [inner_orthogonalProjection_eq_of_mem_right] using
    ((v i).sum_sq_inner_left ((V i).orthogonalProjection x)).symm

/-- The total squared length outside the four subspaces is determined by
the mean retained fraction of a common unit vector. -/
theorem meanRetention_deficit (x : E) (hx : ‖x‖ = 1) :
    (∑ i, ‖(V i)ᗮ.orthogonalProjection x‖ ^ 2) = 4 * (1 - meanRetention V x) := by
  have h : (∑ i, ‖(V i).orthogonalProjection x‖ ^ 2) +
      (∑ i, ‖(V i)ᗮ.orthogonalProjection x‖ ^ 2) = 4 := by
    rw [← Finset.sum_add_distrib]
    simp only [← Submodule.norm_sq_eq_add_norm_sq_projection]
    simp [hx]
  unfold meanRetention
  linarith only [h]

/-- A high mean guarantees retention in each of the four subspaces. -/
theorem meanRetention_each (x : E) (hx : ‖x‖ = 1) (i : Fin 4) :
    4 * meanRetention V x - 3 ≤ ‖(V i).orthogonalProjection x‖ ^ 2 := by
  have hi : ‖(V i)ᗮ.orthogonalProjection x‖ ^ 2 ≤
      ∑ j, ‖(V j)ᗮ.orthogonalProjection x‖ ^ 2 :=
    Finset.single_le_sum (f := fun j => ‖(V j)ᗮ.orthogonalProjection x‖ ^ 2)
      (fun _ _ => sq_nonneg _) (Finset.mem_univ i)
  rw [meanRetention_deficit V x hx] at hi
  have h := Submodule.norm_sq_eq_add_norm_sq_projection x (V i)
  rw [hx] at h
  linarith only [hi, h]

end Molecular2D
