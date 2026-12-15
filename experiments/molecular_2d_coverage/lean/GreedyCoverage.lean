import Mathlib.Analysis.InnerProductSpace.Projection.FiniteDimensional
import Mathlib.Tactic.Ring

/- One-step source coverage in a fixed chart. The factor two is the sharp
   orthogonal-completion diameter from AnchorSpan.lean. -/
namespace Molecular2D

open Submodule
open scoped InnerProductSpace

variable {ι E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
  [FiniteDimensional ℝ E]

/-- Adding the unit direction of a candidate's residual removes exactly one
component from every query residual. -/
theorem anchor_residual_step (S : Submodule ℝ E) (x v : E) (hv : v ∈ Sᗮ) (hu : ‖v‖ = 1) :
    x - (S ⊔ ℝ ∙ v).starProjection x =
      x - S.starProjection x - ⟪x - S.starProjection x, v⟫_ℝ • v := by
  let r := x - S.starProjection x
  let z := ⟪r, v⟫_ℝ • v
  have hS : r - z ∈ Sᗮ :=
    Sᗮ.sub_mem (sub_starProjection_mem_orthogonal x) (Sᗮ.smul_mem _ hv)
  have hV : r - z ∈ (ℝ ∙ v)ᗮ := by
    rw [mem_orthogonal_singleton_iff_inner_left, inner_sub_left]
    simp [z, real_inner_smul_left, hu]
  have hp : (S ⊔ ℝ ∙ v).starProjection x = S.starProjection x + z := by
    apply eq_starProjection_of_mem_of_inner_eq_zero
    · exact mem_sup.mpr ⟨_, (S.orthogonalProjection x).property, z,
        (ℝ ∙ v).smul_mem _ (mem_span_singleton_self v), rfl⟩
    · intro w hw
      obtain ⟨a, ha, b, hb, rfl⟩ := mem_sup.mp hw
      rw [← sub_sub, inner_add_right, (S.mem_orthogonal' _).mp hS a ha,
        ((ℝ ∙ v).mem_orthogonal' _).mp hV b hb, add_zero]
  rw [hp, ← sub_sub]

variable [Fintype ι]

/-- Sum of the squared diameters over a fixed pool of queries. -/
noncomputable def anchorAmbiguity (S : Submodule ℝ E) (x : ι → E) : ℝ :=
  ∑ i, (2 * ‖x i - S.starProjection (x i)‖) ^ 2

/-- Score each new unit direction against the same residual pool. -/
noncomputable def anchorGain (S : Submodule ℝ E) (x : ι → E) (v : E) : ℝ :=
  ∑ i, ⟪x i - S.starProjection (x i), v⟫_ℝ ^ 2

theorem anchor_ambiguity_drop (S : Submodule ℝ E) (x : ι → E) (v : E)
    (hv : v ∈ Sᗮ) (hu : ‖v‖ = 1) :
    anchorAmbiguity S x - anchorAmbiguity (S ⊔ ℝ ∙ v) x = 4 * anchorGain S x v := by
  unfold anchorAmbiguity anchorGain
  rw [← Finset.sum_sub_distrib, Finset.mul_sum]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [anchor_residual_step S _ v hv hu, mul_pow, mul_pow,
    norm_sub_sq_real (x i - S.starProjection (x i)) _, real_inner_smul_right,
    norm_smul, Real.norm_eq_abs, hu, mul_one, sq_abs]
  ring

/-- Pairwise comparison proves one-step optimality among eligible directions. -/
theorem anchor_greedy_step (S : Submodule ℝ E) (x : ι → E) (v w : E)
    (hv : v ∈ Sᗮ) (hu : ‖v‖ = 1) (hw : w ∈ Sᗮ) (ht : ‖w‖ = 1)
    (h : anchorGain S x w ≤ anchorGain S x v) :
    anchorAmbiguity (S ⊔ ℝ ∙ v) x ≤ anchorAmbiguity (S ⊔ ℝ ∙ w) x := by
  linarith [anchor_ambiguity_drop S x v hv hu, anchor_ambiguity_drop S x w hw ht]

end Molecular2D
