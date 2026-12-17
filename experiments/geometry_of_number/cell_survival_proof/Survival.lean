import Penalty
import Foundation.Rung2_Matter_3D.UnifiedAlignmentCliffordCLRLivingSlabAndKirchhoffThresholds

/-! Two different signed populations under the same scalar law. -/
namespace GeometryOfNumber.CellSurvival
open scoped Quaternion
open Foundation.Rung0.CliffordMotherPrimitive
open GeometryOfNumber.CellPenalty
open Foundation.Rung0.CliffordMotherPrimitive (R_SU2 R_SU2_pos R_SU2_lt_half)
open Foundation.Rung2.UnifiedAlignmentCliffordCLRLivingSlabAndKirchhoffThresholds
  (alignedCliffordCLR_SU2 alignedCliffordCLR_SU2_existsUnique_iff)

/-- The mean may be negative. Only the upper bound needs to be positive. -/
theorem dilution {η r c k : ℝ} (hη : 0 < η) (hr : 0 < r) (hk : 0 < k)
    (hc : c ≤ 1 / r) :
    alignedCliffordCLR_SU2 η r c k < -(3 * η / (2 * r)) * k := by
  have a := (mul_le_mul_of_nonneg_right hc (R_SU2_pos hk).le).trans_lt
    (mul_lt_mul_of_pos_left (R_SU2_lt_half hk) (one_div_pos.mpr hr))
  unfold alignedCliffordCLR_SU2
  calc
    _ < η * ((1 / r) * (k / 2) - 2 * k / r) :=
      mul_lt_mul_of_pos_left (sub_lt_sub_right a _) hη
    _ = _ := by ring

/-- Complete-graph anti-transport at coordination n−1. The input alignment is
the average negative Clifford energy over ordered distinct pairs. -/
theorem complete_decay {n : ℕ} (hn : 1 < n) (q : Fin n → ℍ) (hq : ∀ i, ‖q i‖ = 1)
    {η k : ℝ} (hη : 0 < η) (hk : 0 < k) :
    alignedCliffordCLR_SU2 η ((n : ℝ) - 1)
      (reward (off 1) (-1) q / ((n : ℝ) * ((n : ℝ) - 1))) k
      < -(3 * η / (2 * ((n : ℝ) - 1))) * k := by
  have hr : 0 < (n : ℝ) - 1 := sub_pos.mpr (by exact_mod_cast hn)
  exact dilution hη hr hk (opposed_mean_le hn q hq)

/-- Conditional on the signed alignment at the smooth frame. This statement
is about the scalar strength at that frame, not dynamical convergence. -/
theorem smooth_survives {η : ℝ} (hη : 0 < η) :
    ∃! k, 0 < k ∧ alignedCliffordCLR_SU2 η 24 ((1 + Real.sqrt 5) / 4) k = 0 := by
  have hc : 0 < (1 + Real.sqrt 5) / 4 := by positivity
  apply (alignedCliffordCLR_SU2_existsUnique_iff hη (by norm_num : (0 : ℝ) < 24) hc).mpr
  linarith [Real.sqrt_nonneg 5]

/-- Opposing precisely the missing links gives ordinary local attraction
plus the complete opponent, for a common gain. Both sums count ordered links. -/
theorem complement_reward {n : ℕ} (k : ℝ) (A : Fin n → Fin n → ℝ)
    (q : Fin n → ℍ) (hq : ∀ i, ‖q i‖ = 1) :
    reward (fun i j => off k i j - A i j) (-1) q =
      (-k * ‖∑ i, q i‖ ^ 2 + n * k) + reward A 1 q := by
  rw [← distinct_pairs k q hq]
  simp only [reward, cliffordMotherEnergy, neg_neg, opposing_bond, ordinary_bond,
    ← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro i _
  apply Finset.sum_congr rfl
  intro j _
  ring

theorem complement_nonneg {n : ℕ} {k : ℝ} {A : Fin n → Fin n → ℝ}
    (h : ∀ i j, A i j ≤ off k i j) (i j : Fin n) : 0 ≤ off k i j - A i j :=
  sub_nonneg.mpr (h i j)

/-- At the zero-mean smooth frame, the opposed mean on the complement
is (1+3+3√5)/107. Keep the derivation of that mean separate. -/
theorem complement_survives {η : ℝ} (hη : 0 < η) :
    ∃! k, 0 < k ∧ alignedCliffordCLR_SU2 η 107 ((4 + 3 * Real.sqrt 5) / 107) k = 0 := by
  have hc : 0 < (4 + 3 * Real.sqrt 5) / 107 := by positivity
  apply (alignedCliffordCLR_SU2_existsUnique_iff hη (by norm_num : (0 : ℝ) < 107) hc).mpr
  linarith [Real.sqrt_pos.mpr (show (0 : ℝ) < 5 by norm_num)]

#print axioms complement_reward
#print axioms complement_nonneg
#print axioms complement_survives
#print axioms dilution
#print axioms complete_decay
#print axioms smooth_survives
end GeometryOfNumber.CellSurvival
