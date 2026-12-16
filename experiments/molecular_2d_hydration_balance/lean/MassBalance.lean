import Mathlib.Algebra.BigOperators.Field
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith

namespace Molecular2D

/-- Masses refer to the lower and higher measured target values, in that order. -/
noncomputable def massWin (f : ℝ → ℝ) (low high : ℝ) : ℝ :=
  if f low < f high then 1 else if f high < f low then 0 else 1/2

variable {I J : Type*} [Fintype I] [Fintype J]

/-- Index the pairs where mass agrees with the target by I, and reversals by J.
The weights here include the outer weights of the two groups. -/
noncomputable def stratumCredit (p : I → ℝ) (q : J → ℝ)
    (agree : I → ℝ) (reverse : J → ℝ) : ℝ :=
  (∑ i, p i * agree i) + ∑ j, q j * reverse j

/-- Balance cancels any strictly monotone transformation of mass in either direction.
The two groups can have different cardinalities. -/
theorem balanced_mass_order (p : I → ℝ) (q : J → ℝ)
    (hp : ∑ i, p i = 1/2) (hq : ∑ j, q j = 1/2)
    (a b : I → ℝ) (c d : J → ℝ)
    (hab : ∀ i, a i < b i) (hdc : ∀ j, d j < c j)
    (f : ℝ → ℝ) (hf : StrictMono f ∨ StrictAnti f) :
    stratumCredit p q (fun i => massWin f (a i) (b i))
      (fun j => massWin f (c j) (d j)) = 1/2 := by
  rcases hf with up | down
  · have ha (i) := up (hab i)
    have hr (j) := up (hdc j)
    simp [stratumCredit, massWin, ha, hr, fun j => (hr j).not_gt, hp]
  · have ha (i) := down (hab i)
    have hr (j) := down (hdc j)
    simp [stratumCredit, massWin, ha, hr, fun i => (ha i).not_gt, hq]

/-- A fixed orientation may be chosen separately in each balanced stratum. -/
theorem pool_balanced_strata {S : Type*} [Fintype S] (w acc : S → ℝ)
    (hw : ∑ s, w s = 1) (ha : ∀ s, acc s = 1/2) :
    ∑ s, w s * acc s = 1/2 := by
  simp_rw [ha]
  rw [← Finset.sum_mul, hw, one_mul]

/-- Exact excess over the increasing mass baseline, with arbitrary partial credit.
All improvement must come from recovered reversals net of lost agreements. -/
theorem mass_excess (p : I → ℝ) (q : J → ℝ) (hp : ∑ i, p i = 1/2)
    (agree : I → ℝ) (reverse : J → ℝ) :
    stratumCredit p q agree reverse - 1/2 =
      (∑ j, q j * reverse j) - ∑ i, p i * (1 - agree i) := by
  simp only [stratumCredit, mul_sub, mul_one, Finset.sum_sub_distrib, hp]
  linarith

/-- One agreement and one reversal. A nonmonotone mass score can win on both. -/
theorem mass_curve_can_win :
    ∃ f : ℝ → ℝ, massWin f 100 120 = 1 ∧ massWin f 96 66 = 1 := by
  refine ⟨fun x => (x - 100)^2, ?_⟩
  norm_num [massWin]

end Molecular2D
