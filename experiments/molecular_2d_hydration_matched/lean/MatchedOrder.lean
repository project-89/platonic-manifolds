import Mathlib.Data.Real.Basic
import Mathlib.Algebra.BigOperators.Field
import Mathlib.Tactic.Ring

namespace Molecular2D

/- In each pair the molecule with the lower measured target is first.
A scalar ranker assigns the lower predicted value to that first molecule
exactly when its two predictions are correctly ordered. -/

/-- Credit for one pair, including half credit for a tied prediction. -/
noncomputable def scalarCredit (x y : ℝ) : ℝ :=
  if x < y then 1 else if y < x then 0 else 1 / 2

theorem scalarCredit_increasing {f : ℝ → ℝ} (hf : StrictMono f) (x y : ℝ) :
    scalarCredit (f x) (f y) = scalarCredit x y := by
  simp only [scalarCredit, hf.lt_iff_lt]

theorem scalarCredit_decreasing {f : ℝ → ℝ} (hf : StrictAnti f) (x y : ℝ) :
    scalarCredit (f x) (f y) = scalarCredit y x := by
  simp only [scalarCredit, hf.lt_iff_gt]

/-- Twice the excess over half credit equals the signed stratum weight. -/
theorem scalarCredit_weight (w x y : ℝ) :
    w * scalarCredit x y =
      (w + (if x < y then w else 0) - (if y < x then w else 0)) / 2 := by
  rcases lt_trichotomy x y with h | h | h
  · simp only [scalarCredit, if_pos h, if_neg (not_lt_of_ge h.le)]
    ring
  · subst y
    simp [scalarCredit, div_eq_mul_inv]
  · simp [scalarCredit, h, not_lt_of_ge h.le]

/-- Equal total weights of agreeing and reversing pairs force half accuracy
for either direction of a strictly monotone scalar ranker. Ties are allowed. -/
theorem scalarCredit_balanced {ι : Type*} (s : Finset ι) (w x y : ι → ℝ)
    (total : ∑ i ∈ s, w i = 1)
    (balance : (∑ i ∈ s, if x i < y i then w i else 0) =
               (∑ i ∈ s, if y i < x i then w i else 0))
    {f : ℝ → ℝ} (hf : StrictMono f ∨ StrictAnti f) :
    ∑ i ∈ s, w i * scalarCredit (f (x i)) (f (y i)) = 1 / 2 := by
  rcases hf with h | h
  · simp_rw [scalarCredit_increasing h, scalarCredit_weight]
    rw [← Finset.sum_div, Finset.sum_sub_distrib, Finset.sum_add_distrib, total, balance,
      add_sub_cancel_right]
  · simp_rw [scalarCredit_decreasing h, scalarCredit_weight]
    rw [← Finset.sum_div, Finset.sum_sub_distrib, Finset.sum_add_distrib, total, balance,
      add_sub_cancel_right]

/-- For any positive tolerance and any list of first values there are
strictly separated partners within tolerance that give perfect accuracy. -/
theorem scalarCredit_arbitrarily_close {ι : Type*} (x : ι → ℝ) {ε : ℝ} (hε : 0 < ε) :
    ∃ y : ι → ℝ, ∀ i, 0 < |y i - x i| ∧ |y i - x i| < ε ∧ scalarCredit (x i) (y i) = 1 := by
  refine ⟨fun i => x i + ε / 2, fun i => ?_⟩
  have hp := half_pos hε
  rw [add_sub_cancel_left, abs_of_pos hp]
  exact ⟨hp, half_lt_self hε, if_pos (lt_add_of_pos_right _ hp)⟩

end Molecular2D
