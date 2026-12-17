import Foundation.Rung2_Matter_3D.UnifiedAlignmentCliffordCLRLivingSlabAndKirchhoffThresholds

/-! A conditional decay obstruction for opposing unit spins on the 600-cell.
The unweighted mean bound is supplied by the graph's minimum eigenvalue.
No per-edge alignment bound is assumed in the final theorem. -/

namespace GeometryOfNumber.CellBound

open Foundation.Rung0.CliffordMotherPrimitive (R_SU2 R_SU2_pos R_SU2_lt_half)
open Foundation.Rung2.UnifiedAlignmentCliffordCLRLivingSlabAndKirchhoffThresholds
  (alignedCliffordCLR_SU2)

/-- The maintenance term at coordination 12 strictly exceeds the response ceiling. -/
theorem margin_pos : (0 : ℝ) < 1 / 6 - (Real.sqrt 5 - 1) / 8 := by
  have h := Real.sq_sqrt (show (0 : ℝ) ≤ 5 by norm_num)
  nlinarith [Real.sqrt_nonneg 5]

/-- If the unweighted opposed mean is used for the common gain, its drift is
strictly below this negative multiple of that gain, even for negative means. -/
theorem drift_bound {η K c : ℝ} (hη : 0 < η) (hK : 0 < K)
    (hc : c ≤ (Real.sqrt 5 - 1) / 4) :
    alignedCliffordCLR_SU2 η 12 c K < -η * (1 / 6 - (Real.sqrt 5 - 1) / 8) * K := by
  have h := Real.sq_sqrt (show (0 : ℝ) ≤ 5 by norm_num)
  have hp : 0 < (Real.sqrt 5 - 1) / 4 := by
    nlinarith [Real.sqrt_nonneg 5]
  have hg := (mul_le_mul_of_nonneg_right hc (R_SU2_pos hK).le).trans_lt
    (mul_lt_mul_of_pos_left (R_SU2_lt_half hK) hp)
  unfold alignedCliffordCLR_SU2
  calc
    _ < η * ((Real.sqrt 5 - 1) / 4 * (K / 2) - 2 * K / 12) :=
      mul_lt_mul_of_pos_left (sub_lt_sub_right hg _) hη
    _ = _ := by ring

/-- Pointwise strict decay excludes a strictly positive stationary shared gain. -/
theorem drift_neg {η K c : ℝ} (hη : 0 < η) (hK : 0 < K)
    (hc : c ≤ (Real.sqrt 5 - 1) / 4) : alignedCliffordCLR_SU2 η 12 c K < 0 := by
  exact (drift_bound hη hK hc).trans (mul_neg_of_neg_of_pos
    (mul_neg_of_neg_of_pos (neg_neg_of_pos hη) margin_pos) hK)

/-- With independently evolving strictly positive gains, at least one edge
must weaken. Which edge can depend on the instantaneous configuration. -/
theorem local_edge_weakens {ι : Type*} (E : Finset ι) (hne : E.Nonempty)
    (c K : ι → ℝ) {η : ℝ} (hη : 0 < η) (hK : ∀ e ∈ E, 0 < K e)
    (hmean : ∑ e ∈ E, c e ≤ (E.card : ℝ) * ((Real.sqrt 5 - 1) / 4)) :
    ∃ e ∈ E, alignedCliffordCLR_SU2 η 12 (c e) (K e) < 0 := by
  by_contra! h
  have higher : ∀ e ∈ E, (Real.sqrt 5 - 1) / 4 < c e := by
    intro e he
    exact lt_of_not_ge fun hle => (drift_neg hη (hK e he) hle).not_ge (h e he)
  have hsum := Finset.sum_lt_sum_of_nonempty hne higher
  rw [Finset.sum_const, nsmul_eq_mul] at hsum
  exact hsum.not_ge hmean

#print axioms margin_pos
#print axioms drift_bound
#print axioms drift_neg
#print axioms local_edge_weakens
end GeometryOfNumber.CellBound
