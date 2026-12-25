import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Data.Fin.Basic
import Mathlib.Data.Real.Basic
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/- Formal algebraic guarantees for multi-axis compositional steering (M2D-L20)
   and paired baseline cancellation (M2D-L13--L20).
   Each theorem certifies an exact mathematical identity under its stated
   premises; empirical measurements remain separate. -/
namespace Molecular2D
open scoped RealInnerProductSpace

section OrthogonalDials

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Under orthogonal linear readouts, stacking three axis displacements adds
zero cross-talk onto axis C. -/
theorem orthogonal_superposition_readout (dC dP dL rC : E)
    (hPC : ⟪dP, rC⟫ = 0) (hLC : ⟪dL, rC⟫ = 0) :
    ⟪dC + dP + dL, rC⟫ = ⟪dC, rC⟫ := by
  rw [inner_add_left, inner_add_left, hPC, hLC]
  ring

/-- Reversing dial C alone flips axis C's linear readout by exact -2 ⟨dC, rC⟩
while leaving orthogonal readouts rP and rL identically unchanged. -/
theorem single_dial_swap_exact_independence (dC dP dL rC rP rL : E)
    (hPC : ⟪dP, rC⟫ = 0) (hLC : ⟪dL, rC⟫ = 0)
    (hCP : ⟪dC, rP⟫ = 0) (hCL : ⟪dC, rL⟫ = 0) :
    (⟪dC + dP + dL, rC⟫ - ⟪-dC + dP + dL, rC⟫ = 2 * ⟪dC, rC⟫) ∧
    (⟪dC + dP + dL, rP⟫ - ⟪-dC + dP + dL, rP⟫ = 0) ∧
    (⟪dC + dP + dL, rL⟫ - ⟪-dC + dP + dL, rL⟫ = 0) := by
  refine ⟨?_, ?_, ?_⟩
  · rw [inner_add_left, inner_add_left, inner_add_left, inner_add_left,
        inner_neg_left, hPC, hLC]
    ring
  · rw [inner_add_left, inner_add_left, inner_add_left, inner_add_left,
        inner_neg_left, hCP]
    ring
  · rw [inner_add_left, inner_add_left, inner_add_left, inner_add_left,
        inner_neg_left, hCL]
    ring

/-- When two axes are only nearly orthogonal with |⟨dA, rB⟩| ≤ c, reversing
dial A shifts linear readout rB by at most 2 * c. -/
theorem near_orthogonal_crosstalk_bound (dA dRest rB : E) (c : ℝ)
    (hc : |⟪dA, rB⟫| ≤ c) :
    |⟪dA + dRest, rB⟫ - ⟪-dA + dRest, rB⟫| ≤ 2 * c := by
  have hdiff : ⟪dA + dRest, rB⟫ - ⟪-dA + dRest, rB⟫ = 2 * ⟪dA, rB⟫ := by
    rw [inner_add_left, inner_add_left, inner_neg_left]
    ring
  rw [hdiff, abs_mul, abs_of_nonneg (by norm_num : (0 : ℝ) ≤ 2)]
  linarith

end OrthogonalDials

section PairedBaseline

/-- Any molecule-independent additive baseline offset on candidate scores
cancels identically in the paired assignment sum across an isomer pair. -/
theorem paired_baseline_cancellation (sAa sAb sBa sBb bA bB : ℝ) :
    ((sAa + bA) - (sAb + bB)) + ((sBb + bB) - (sBa + bA)) =
      (sAa - sAb) + (sBb - sBa) := by
  ring

end PairedBaseline

section EightWayChance

/-- Any constant molecule-independent 8-way credit distribution summing to 1
yields exact 1/8 average joint accuracy across the 8 compositional cells. -/
theorem eight_way_constant_chance (p : Fin 8 → ℝ)
    (hsum : ∑ j : Fin 8, p j = 1) :
    (∑ i : Fin 8, p i) / 8 = 1 / 8 := by
  rw [hsum]

/-- Summing a constant binary-factor credit distribution over its two states
yields exact 1/2 average marginal accuracy regardless of prior bias. -/
theorem binary_marginal_constant_chance (p0 p1 : ℝ) (hsum : p0 + p1 = 1) :
    (p0 + p1) / 2 = 1 / 2 := by
  rw [hsum]

end EightWayChance

end Molecular2D
