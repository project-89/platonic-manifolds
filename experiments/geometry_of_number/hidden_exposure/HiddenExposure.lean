import Mathlib.Algebra.BigOperators.Field
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring

/-! R-X7. Fix the observed prefix. R includes the hidden deletion, B is a
bin of R, and p assigns weights to the possible deletions after this prefix. -/

namespace Platonic.HiddenExposure

noncomputable section

variable {α : Type} [DecidableEq α] {R B : Finset α} {p : α → ℝ}

/-- Given deletion d, the conditional draw is uniform over R.erase d. -/
def nextBin (R B : Finset α) (p : α → ℝ) : ℝ :=
  ∑ d ∈ R, p d * ((B.erase d).card / ((R.erase d).card : ℝ))

theorem remaining {S : Finset α} {d : α} (hd : d ∈ S) :
    ((S.erase d).card : ℝ) = S.card - 1 := by
  rw [eq_sub_iff_add_eq]
  exact_mod_cast Finset.card_erase_add_one hd

/-- Only the posterior mass inside B matters. Normalization suffices for
the identity. Nonnegativity gives the probability interpretation. -/
theorem posterior (hB : B ⊆ R) (hp : ∑ d ∈ R, p d = 1) :
    nextBin R B p = (B.card - ∑ d ∈ B, p d) / ((R.card : ℝ) - 1) := by
  calc
    _ = ∑ d ∈ R, (p d * B.card - (if d ∈ B then p d else 0)) / ((R.card : ℝ) - 1) := by
      refine Finset.sum_congr rfl fun d hd => ?_
      rw [remaining hd, ← mul_div_assoc]
      by_cases hb : d ∈ B
      · rw [remaining hb, if_pos hb, mul_sub, mul_one]
      · rw [Finset.erase_eq_of_notMem hb, if_neg hb, sub_zero]
    _ = _ := by
      rw [← Finset.sum_div, Finset.sum_sub_distrib, ← Finset.sum_mul, hp, one_mul,
        ← Finset.sum_filter, Finset.filter_mem_eq_of_subset hB]

/-- The deviation from the unadjusted opportunity fraction can arise solely
from the posterior distribution over unavailable rows. -/
theorem correction (hR : 1 < (R.card : ℝ)) (hB : B ⊆ R) (hp : ∑ d ∈ R, p d = 1) :
    nextBin R B p - B.card / (R.card : ℝ) =
    (B.card / (R.card : ℝ) - ∑ d ∈ B, p d) / ((R.card : ℝ) - 1) := by
  rw [posterior hB hp]
  have pos := zero_lt_one.trans hR
  have denom := sub_pos.mpr hR
  field_simp
  ring

/-- For this bin alone, its total posterior mass is the sharp condition.
Weights may vary among rows within the bin and within its complement. -/
theorem unchanged_iff (hR : 1 < (R.card : ℝ)) (hB : B ⊆ R) (hp : ∑ d ∈ R, p d = 1) :
    nextBin R B p = B.card / (R.card : ℝ) ↔
    (∑ d ∈ B, p d) = B.card / (R.card : ℝ) := by
  rw [← sub_eq_zero, correction hR hB hp, div_eq_zero_iff,
      or_iff_left (sub_pos.mpr hR).ne', sub_eq_zero, eq_comm]

/-- With a uniform posterior, the hidden deletion leaves the bin fraction unchanged. -/
theorem uniform (hR : 1 < (R.card : ℝ)) (hB : B ⊆ R) :
    nextBin R B (fun _ => 1 / (R.card : ℝ)) = B.card / (R.card : ℝ) := by
  have hp : ∑ _d ∈ R, 1 / (R.card : ℝ) = 1 := by
    rw [Finset.sum_const, nsmul_eq_mul, ← mul_div_assoc, mul_one,
        div_self (zero_lt_one.trans hR).ne']
  rw [unchanged_iff hR hB hp, Finset.sum_const, nsmul_eq_mul, ← mul_div_assoc, mul_one]

end

end Platonic.HiddenExposure

#print axioms Platonic.HiddenExposure.remaining
#print axioms Platonic.HiddenExposure.posterior
#print axioms Platonic.HiddenExposure.correction
#print axioms Platonic.HiddenExposure.unchanged_iff
#print axioms Platonic.HiddenExposure.uniform
