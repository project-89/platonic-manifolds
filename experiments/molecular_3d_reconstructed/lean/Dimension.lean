import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring

/-!
# M3D-07 · A large mode can hide many occupied directions

PROVEN (Lean 4) for a supplied finite spectrum. Participation ratio
measures concentration of spectral mass. A single mode of fixed positive
share bounds this ratio even as the number of other modes grows.
Deleting that mode need not agree with subtracting a sample mean.
No spectrum, centering effect or predictive gain is assumed for LP096.
-/

namespace Molecular3D.Dimension

noncomputable section

def pr {ι : Type*} [Fintype ι] (w : ι → ℝ) : ℝ :=
  (∑ i, w i) ^ 2 / ∑ i, (w i) ^ 2

/-- Any positive share in a normalized spectrum gives a ceiling on PR. -/
theorem pr_le_of_share {ι : Type*} [Fintype ι] (w : ι → ℝ)
    (mass : ∑ i, w i = 1) (j : ι) (hj : 0 < w j) :
    pr w ≤ 1 / (w j) ^ 2 := by
  rw [pr, mass, one_pow]
  apply one_div_le_one_div_of_le (pow_pos hj 2)
  exact Finset.single_le_sum (f := fun i => (w i) ^ 2) (fun i _ => sq_nonneg (w i))
    (Finset.mem_univ j)

/-- One mode with share a, plus n modes equally splitting the remaining mass. -/
def spectrum (n : ℕ) (a : ℝ) : Option (Fin n) → ℝ
  | none => a
  | some _ => (1 - a) / n

variable (n : ℕ) (a : ℝ)

theorem pr_spectrum (hn : 0 < (n : ℝ)) :
    pr (spectrum n a) = 1 / (a ^ 2 + (1 - a) ^ 2 / n) := by
  simp only [pr, Fintype.sum_option, spectrum, Finset.sum_const, Finset.card_univ,
    Fintype.card_fin, nsmul_eq_mul]
  have mass : a + n * ((1 - a) / n) = 1 := by field_simp; ring
  have squares : (n : ℝ) * ((1 - a) / n) ^ 2 = (1 - a) ^ 2 / n := by field_simp
  rw [mass, one_pow, squares]

theorem pr_spectrum_lt (hn : 0 < (n : ℝ)) (ha : 0 < a) (hb : a < 1) :
    pr (spectrum n a) < 1 / a ^ 2 := by
  rw [pr_spectrum n a hn]
  exact one_div_lt_one_div_of_lt (pow_pos ha 2)
    (lt_add_of_pos_right _ (div_pos (pow_pos (sub_pos.mpr hb) 2) hn))

/-- Removing the distinguished mode leaves n equally occupied directions. -/
theorem pr_remainder (hn : 0 < (n : ℝ)) (hb : a < 1) :
    pr (fun i : Fin n => spectrum n a (some i)) = n := by
  simp only [pr, spectrum, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  have h : 0 < 1 - a := sub_pos.mpr hb
  field_simp

end

#print axioms pr_le_of_share
#print axioms pr_spectrum
#print axioms pr_spectrum_lt
#print axioms pr_remainder

end Molecular3D.Dimension
