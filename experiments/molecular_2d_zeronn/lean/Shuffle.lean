import Mathlib.Data.Real.Basic
import Mathlib.Algebra.BigOperators.Group.Finset.Sigma
import Mathlib.Data.Fintype.Perm
import Mathlib.Tactic.Linarith

/- A fixed score row and a uniformly permuted identity of the correct target.
   Equality at the boundary is exact. The fitted query may not depend on
   the permutation in this result. -/
namespace Molecular2D
open Finset

variable {n : ℕ}

noncomputable def above (s : Fin n → ℝ) (t : ℝ) :=
  (univ.filter fun j => t < s j).card

noncomputable def tied (s : Fin n → ℝ) (t : ℝ) :=
  (univ.filter fun j => s j = t).card

/-- Each strictly better candidate gets one unit. The cutoff block shares
the remaining slots equally. -/
noncomputable def topCredit (s : Fin n → ℝ) (t : ℝ) (k : ℕ) (j : Fin n) : ℝ :=
  (if t < s j then 1 else 0) +
  (if s j = t then ((k : ℝ) - above s t) / tied s t else 0)

/-- At a valid kth score, fractional credits sum to exactly k. -/
theorem topCredit_sum (s : Fin n → ℝ) (t : ℝ) (k : ℕ)
    (lo : above s t < k) (hi : k ≤ above s t + tied s t) :
    ∑ j, topCredit s t k j = (k : ℝ) := by
  have hp : tied s t ≠ 0 := by omega
  unfold topCredit
  rw [sum_add_distrib, ← sum_filter, ← sum_filter, sum_const, sum_const,
      nsmul_eq_mul, nsmul_eq_mul, mul_one]
  change (above s t : ℝ) + tied s t * (((k : ℝ) - above s t) / tied s t) = k
  rw [mul_div_cancel₀ _ (Nat.cast_ne_zero.mpr hp), add_sub_cancel]

/-- Independence between rows is unnecessary for this single-row expectation.
The sum runs over *all* permutations, not independent random token vectors. -/
theorem uniformShuffle_topCredit (s : Fin n → ℝ) (t : ℝ) (k : ℕ)
    (lo : above s t < k) (hi : k ≤ above s t + tied s t) (i : Fin n) :
    (∑ p : Equiv.Perm (Fin n), topCredit s t k (p i)) /
      (Fintype.card (Equiv.Perm (Fin n)) : ℝ) = (k : ℝ) / n := by
  let f := topCredit s t k
  have eq (j : Fin n) : (∑ p : Equiv.Perm (Fin n), f (p j)) =
      ∑ p : Equiv.Perm (Fin n), f (p i) := by
    simpa using Equiv.sum_comp (Equiv.mulRight (Equiv.swap i j))
      (fun p : Equiv.Perm (Fin n) => f (p i))
  have h := sum_comm (s := univ) (t := univ)
    (f := fun (p : Equiv.Perm (Fin n)) (j : Fin n) => f (p j))
  simp_rw [fun p : Equiv.Perm (Fin n) => Equiv.sum_comp p f, show ∑ j, f j = (k : ℝ) from topCredit_sum s t k lo hi,
    eq] at h
  simp only [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul] at h
  rw [div_eq_div_iff (Nat.cast_ne_zero.mpr Fintype.card_pos.ne')
      (Nat.cast_ne_zero.mpr (Nat.zero_lt_of_lt i.isLt).ne'), mul_comm, mul_comm (k : ℝ)]
  exact h.symm

/-- Half credit is preserved even for a symmetric tolerance band around zero. -/
noncomputable def pairCredit (eps gap : ℝ) : ℝ :=
  if eps < gap then 1 else if gap < -eps then 0 else 1/2

theorem uniformSwap_pairCredit (eps gap : ℝ) (h : 0 ≤ eps) :
    (pairCredit eps gap + pairCredit eps (-gap)) / 2 = 1/2 := by
  unfold pairCredit
  split_ifs <;> linarith

end Molecular2D
