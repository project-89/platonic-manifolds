import Mathlib.Order.Interval.Finset.Fin
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Real.Basic

/-! R-X6 post-run corollary. Candidates are indexed in reference order.
The permutation sends a candidate to its zero-based position in the new plan. -/

namespace Platonic.ExceptionGap

noncomputable section

variable {n : ℕ} (w : Fin n → ℝ) (pos : Equiv.Perm (Fin n))

/-- A successful search charges for the final question as well as its predecessors. -/
def cost := ∑ i, ((pos i).val + 1 : ℝ) * w i

/-- Each predecessor adds the candidate's weight once. -/
theorem predecessors (i : Fin n) :
    (∑ j, if pos j < pos i then w i else 0) = ((pos i).val : ℝ) * w i := by
  have h : Finset.univ.filter (fun j => j < pos i) = Finset.Iio (pos i) := by
    ext j
    simp
  rw [Equiv.sum_comp pos (fun j => if j < pos i then w i else 0),
      ← Finset.sum_filter, h, Finset.sum_const, Fin.card_Iio, nsmul_eq_mul]

/-- A candidate gains a predecessor exactly when a later candidate passes it.
It loses one exactly when it passes an earlier candidate. -/
theorem change (i j : Fin n) :
    (if pos j < pos i then w i else 0) - (if j < i then w i else 0) =
    (if i < j ∧ pos j < pos i then w i else 0) -
    (if j < i ∧ pos i < pos j then w i else 0) := by
  rcases lt_trichotomy i j with h | h | h
  · simp [h, h.not_gt]
  · subst j
    simp
  · rcases lt_or_gt_of_ne (pos.injective.ne h.ne) with p | p <;>
      simp [h, h.not_gt, p, p.not_gt]

/-- The exact cost difference holds even when the reference weights are unsorted. -/
theorem inversion_identity :
    cost w pos - cost w (Equiv.refl _) =
    ∑ i, ∑ j, if i < j ∧ pos j < pos i then w i - w j else 0 := by
  let a (i j : Fin n) (x : ℝ) := if i < j ∧ pos j < pos i then x else 0
  calc
    _ = ∑ i, ∑ j, (a i j (w i) - a j i (w i)) := by
      unfold cost
      rw [← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl fun i _ => ?_
      simp only [a, ← change, Finset.sum_sub_distrib, add_mul, one_mul,
        add_sub_add_right_eq_sub]
      rw [predecessors w pos i, ← predecessors w (Equiv.refl _) i]
      rfl
    _ = (∑ i, ∑ j, a i j (w i)) - ∑ i, ∑ j, a i j (w j) := by
      simp only [Finset.sum_sub_distrib]
      rw [Finset.sum_comm (f := fun i j => a j i (w i))]
    _ = _ := by
      simp only [← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
      by_cases h : i < j ∧ pos j < pos i <;> simp [a, h]

/-- With descending weights every reversed pair contributes a nonnegative loss. -/
theorem sorted_minimum (hw : Antitone w) : cost w (Equiv.refl _) ≤ cost w pos := by
  rw [← sub_nonneg, inversion_identity]
  refine Finset.sum_nonneg fun i _ => Finset.sum_nonneg fun j _ => ?_
  split
  · next h => exact sub_nonneg.mpr (hw h.1.le)
  · exact le_rfl

end

end Platonic.ExceptionGap

#print axioms Platonic.ExceptionGap.predecessors
#print axioms Platonic.ExceptionGap.change
#print axioms Platonic.ExceptionGap.inversion_identity
#print axioms Platonic.ExceptionGap.sorted_minimum
