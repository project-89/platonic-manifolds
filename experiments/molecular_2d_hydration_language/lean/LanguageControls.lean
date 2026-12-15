import Mathlib.Algebra.BigOperators.Group.Finset.Sigma
import Mathlib.Data.Fintype.Perm
import Mathlib.Data.Real.Sign
import Mathlib.Algebra.BigOperators.Field
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum

namespace Molecular2D

abbrev EvalBand := Fin 4
abbrev BandShuffle := Equiv.Perm EvalBand

theorem band_shuffle_count : Fintype.card BandShuffle = 24 := by
  rw [Fintype.card_perm, Fintype.card_fin]
  rfl

/-- Swap the two *inputs* of each permutation. This is a bijection on
all relabelings and interchanges the two assigned test labels. -/
theorem shuffle_margin_zero (m : EvalBand → EvalBand → ℝ)
    (h : ∀ i j, m i j = -m j i) (a b : EvalBand) :
    (∑ π : BandShuffle, m (π a) (π b)) / 24 = 0 := by
  let e : BandShuffle ≃ BandShuffle :=
    (Equiv.swap a b).equivCongr (Equiv.refl EvalBand)
  have rev : ∀ π : BandShuffle, m (e π a) (e π b) = -m (π a) (π b) := by
    intro π
    simp [e, h (π b) (π a)]
  have eq := e.sum_comp (fun π => m (π a) (π b))
  simp only [rev, Finset.sum_neg_distrib] at eq
  linarith

noncomputable def bandCredit (ε x : ℝ) : ℝ :=
  if ε < x then 1 else if x < -ε then 0 else 1/2

theorem band_credit_complement {ε : ℝ} (hε : 0 ≤ ε) (x : ℝ) :
    bandCredit ε x + bandCredit ε (-x) = 1 := by
  unfold bandCredit
  split_ifs <;> linarith

theorem shuffle_credit_half (m : EvalBand → EvalBand → ℝ)
    (h : ∀ i j, m i j = -m j i) {ε : ℝ} (hε : 0 ≤ ε) (a b : EvalBand) :
    (∑ π : BandShuffle, bandCredit ε (m (π a) (π b))) / 24 = 1/2 := by
  have skew : ∀ i j, bandCredit ε (m i j) - 1/2 = -(bandCredit ε (m j i) - 1/2) := by
    intro i j
    rw [h i j]
    linarith [band_credit_complement hε (m j i)]
  have eq := shuffle_margin_zero (fun i j => bandCredit ε (m i j) - 1/2) skew a b
  rw [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, band_shuffle_count,
      nsmul_eq_mul] at eq
  norm_num at eq
  linarith

/-- The same permutation can be shared by all pairs. Independence is unnecessary. -/
theorem shuffle_fixed_weight_mean {I : Type*} [Fintype I] (s : I → BandShuffle → ℝ)
    (w : I → ℝ) (hw : ∑ i, w i = 1) (c : ℝ)
    (hs : ∀ i, (∑ π, s i π) / 24 = c) :
    (∑ π, ∑ i, w i * s i π) / 24 = c := by
  rw [Finset.sum_comm, Finset.sum_div]
  simp_rw [← Finset.mul_sum, mul_div_assoc, hs]
  rw [← Finset.sum_mul, hw, one_mul]

theorem normalized_scalar_sign (x : ℝ) : x / |x| = Real.sign x := by
  obtain h | rfl | h := lt_trichotomy x 0
  · rw [Real.sign_of_neg h, abs_of_neg h, div_neg, div_self h.ne]
  · simp
  · rw [Real.sign_of_pos h, abs_of_pos h, div_self h.ne']

/-- Applies both to the five reference levels and the four favorable test levels. -/
theorem ordinal_spacing_invariant {n : ℕ} (u v : Fin n → ℝ)
    (hu : StrictMono u) (hv : StrictMono v) (a b : Fin n) :
    (u a - u b) / |u a - u b| = (v a - v b) / |v a - v b| := by
  rw [normalized_scalar_sign, normalized_scalar_sign]
  obtain h | rfl | h := lt_trichotomy a b
  · rw [Real.sign_of_neg (sub_neg.mpr (hu h)), Real.sign_of_neg (sub_neg.mpr (hv h))]
  · simp
  · rw [Real.sign_of_pos (sub_pos.mpr (hu h)), Real.sign_of_pos (sub_pos.mpr (hv h))]

end Molecular2D
