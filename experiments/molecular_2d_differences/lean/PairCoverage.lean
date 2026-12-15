import Mathlib.Analysis.InnerProductSpace.Projection.FiniteDimensional
import Mathlib.Tactic.Ring

/- Coverage in a fixed real chart. Sums over all pairs count both orders.
   The local objective below takes its own list of normalized directions. -/
namespace Molecular2D

open Submodule
open scoped InnerProductSpace

variable {ι E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- For a centered cloud, the sum of ordered squared differences is 2n
times the sum of squared lengths. -/
theorem pair_centered_scatter [Fintype ι] (y : ι → E) (hy : ∑ i, y i = 0) :
    ∑ i, ∑ j, ‖y i - y j‖ ^ 2 = 2 * (Fintype.card ι : ℝ) * ∑ i, ‖y i‖ ^ 2 := by
  simp only [norm_sub_sq_real, Finset.sum_add_distrib, Finset.sum_sub_distrib,
    ← Finset.mul_sum, ← inner_sum, hy, inner_zero_right, mul_zero, sub_zero,
    Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
  ring

variable [FiniteDimensional ℝ E]

/-- The mean condition is stated without division. Projecting all raw
differences is equivalent to projecting the centered rows. -/
theorem pair_projected_scatter [Fintype ι] (S : Submodule ℝ E) (x : ι → E)
    (μ : E) (hμ : ∑ i, x i = Fintype.card ι • μ) :
    ∑ i, ∑ j, ‖S.starProjection (x i - x j)‖ ^ 2 =
      2 * (Fintype.card ι : ℝ) * ∑ i, ‖S.starProjection (x i - μ)‖ ^ 2 := by
  have h : ∑ i, S.starProjection (x i - μ) = 0 := by
    rw [← map_sum, Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ,
      hμ, sub_self, map_zero]
  rw [← pair_centered_scatter (fun i => S.starProjection (x i - μ)) h]
  simp only [← map_sub, sub_sub_sub_cancel_right]

/-- Adding an orthogonal unit axis retains exactly its squared component. -/
theorem pair_axis_gain (S : Submodule ℝ E) (d u : E) (ho : u ∈ Sᗮ) (hu : ‖u‖ = 1) :
    ‖(S ⊔ ℝ ∙ u).starProjection d‖ ^ 2 - ‖S.starProjection d‖ ^ 2 =
      ⟪d, u⟫_ℝ ^ 2 := by
  have hp : ⟪S.starProjection d, u⟫_ℝ = 0 :=
    (S.mem_orthogonal _).mp ho _ (S.orthogonalProjection d).property
  let z := ⟪d, u⟫_ℝ • u
  have hS : d - S.starProjection d - z ∈ Sᗮ :=
    Sᗮ.sub_mem (sub_starProjection_mem_orthogonal d) (Sᗮ.smul_mem _ ho)
  have hU : d - S.starProjection d - z ∈ (ℝ ∙ u)ᗮ := by
    rw [mem_orthogonal_singleton_iff_inner_left]
    simp [z, inner_sub_left, hp, real_inner_smul_left, hu]
  have h : (S ⊔ ℝ ∙ u).starProjection d = S.starProjection d + z := by
    apply eq_starProjection_of_mem_of_inner_eq_zero
    · exact mem_sup.mpr ⟨_, (S.orthogonalProjection d).property, z,
        (ℝ ∙ u).smul_mem _ (mem_span_singleton_self u), rfl⟩
    · intro w hw
      obtain ⟨a, ha, b, hb, rfl⟩ := mem_sup.mp hw
      rw [← sub_sub, inner_add_right, (S.mem_orthogonal' _).mp hS a ha,
        ((ℝ ∙ u).mem_orthogonal' _).mp hU b hb, add_zero]
  rw [h, norm_add_sq_real]
  simp [z, real_inner_smul_right, hp, norm_smul, hu, sq_abs]

/-- The unit direction of a difference, with coincident endpoints mapped to zero. -/
noncomputable def pairDirection (a b : E) : E := ‖a - b‖⁻¹ • (a - b)

/-- For a nonzero edge its coverage is the fraction of squared length retained.
The formula also gives zero on a zero edge, following Lean's division convention. -/
theorem pair_normalized_coverage (S : Submodule ℝ E) (a b : E) :
    ‖S.starProjection (pairDirection a b)‖ ^ 2 =
      ‖S.starProjection (a - b)‖ ^ 2 / ‖a - b‖ ^ 2 := by
  rw [pairDirection, map_smul, norm_smul, Real.norm_eq_abs, mul_pow, sq_abs,
    inv_pow, div_eq_mul_inv, mul_comm]

/-- The increase in total retained squared length along normalized edges. -/
theorem neighbor_direction_gain [Fintype ι] (S : Submodule ℝ E) (a b : ι → E) (u : E)
    (ho : u ∈ Sᗮ) (hu : ‖u‖ = 1) :
    (∑ e, ‖(S ⊔ ℝ ∙ u).starProjection (pairDirection (a e) (b e))‖ ^ 2) -
        (∑ e, ‖S.starProjection (pairDirection (a e) (b e))‖ ^ 2) =
      ∑ e, ⟪pairDirection (a e) (b e), u⟫_ℝ ^ 2 := by
  rw [← Finset.sum_sub_distrib]
  exact Finset.sum_congr rfl fun e _ => pair_axis_gain S _ u ho hu

/-- With the edge list unchanged, maximizing the gain selects an optimal
next direction among those compared. -/
theorem neighbor_greedy_step [Fintype ι] (S : Submodule ℝ E) (a b : ι → E) (u v : E)
    (hou : u ∈ Sᗮ) (hu : ‖u‖ = 1) (hov : v ∈ Sᗮ) (hv : ‖v‖ = 1)
    (h : (∑ e, ⟪pairDirection (a e) (b e), v⟫_ℝ ^ 2) ≤
         ∑ e, ⟪pairDirection (a e) (b e), u⟫_ℝ ^ 2) :
    (∑ e, ‖(S ⊔ ℝ ∙ v).starProjection (pairDirection (a e) (b e))‖ ^ 2) ≤
      ∑ e, ‖(S ⊔ ℝ ∙ u).starProjection (pairDirection (a e) (b e))‖ ^ 2 := by
  rw [← neighbor_direction_gain S a b u hou hu, ← neighbor_direction_gain S a b v hov hv] at h
  exact (sub_le_sub_iff_right _).mp h

end Molecular2D
