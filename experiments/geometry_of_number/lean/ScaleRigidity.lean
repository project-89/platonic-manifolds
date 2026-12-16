import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Data.Nat.Log
import Mathlib.Tactic.Linarith

namespace GeometryOfNumber

/-- One pair of comparisons already bounds the error of a proposed scale.
Only the displayed powers and scores are needed. No global law is assumed. -/
theorem power_sandwich_bound {a b k m : ℕ} {x y : ℝ} (ha : 0 < a) (hb : 1 < b)
    (hy : 0 ≤ y) (lower : b ^ m ≤ a ^ k) (upper : a ^ k ≤ b ^ (m + 1))
    (fitLower : (m : ℝ) * y ≤ k * x) (fitUpper : (k : ℝ) * x ≤ ((m : ℝ) + 1) * y) :
    (k : ℝ) * |x - (y / Real.log b) * Real.log a| ≤ y := by
  have hb0 : 0 < b := Nat.zero_lt_one.trans hb
  have hlb : 0 < Real.log (b : ℝ) := Real.log_pos (by exact_mod_cast hb)
  have hc : 0 ≤ y / Real.log b := div_nonneg hy hlb.le
  have hcal := div_mul_cancel₀ y hlb.ne'
  have hlow := Real.log_le_log (Nat.cast_pos.mpr (pow_pos hb0 m))
    (Nat.cast_le.mpr lower : (↑(b ^ m) : ℝ) ≤ ↑(a ^ k))
  have hhigh := Real.log_le_log (Nat.cast_pos.mpr (pow_pos ha k))
    (Nat.cast_le.mpr upper : (↑(a ^ k) : ℝ) ≤ ↑(b ^ (m + 1)))
  rw [Nat.cast_pow, Nat.cast_pow, Real.log_pow, Real.log_pow] at hlow
  rw [Nat.cast_pow, Nat.cast_pow, Real.log_pow, Real.log_pow, Nat.cast_add_one] at hhigh
  rw [← abs_of_nonneg (Nat.cast_nonneg (α := ℝ) k), ← abs_mul]
  apply abs_le.mpr
  constructor
  · linarith only [fitLower, mul_le_mul_of_nonneg_left hhigh hc,
      congrArg (fun z => ((m : ℝ) + 1) * z) hcal]
  · linarith only [fitUpper, mul_le_mul_of_nonneg_left hlow hc,
      congrArg (fun z => (m : ℝ) * z) hcal]

/-- Exact order and product additivity on the positive integers force a
nonnegative multiple of the ordinary logarithm. Values at zero are unrestricted. -/
theorem ordered_product_scale (f : ℕ → ℝ)
    (prod : ∀ a b : ℕ, 0 < a → 0 < b → f (a * b) = f a + f b)
    (mono : ∀ a b : ℕ, 0 < a → a ≤ b → f a ≤ f b) :
    ∃ c : ℝ, 0 ≤ c ∧ ∀ a : ℕ, 0 < a → f a = c * Real.log a := by
  have h1 : f 1 = 0 := by
    have h := prod 1 1 Nat.zero_lt_one Nat.zero_lt_one
    rw [mul_one] at h
    linarith
  have powers (a : ℕ) (ha : 0 < a) (k : ℕ) : f (a ^ k) = (k : ℝ) * f a := by
    induction k with
    | zero => simp [h1]
    | succ k ih =>
      rw [pow_succ, prod _ _ (pow_pos ha k) ha, ih, Nat.cast_succ, add_mul, one_mul]
  have h2 : 0 ≤ f 2 := h1 ▸ mono 1 2 Nat.zero_lt_one (by decide)
  refine ⟨f 2 / Real.log (2 : ℕ), div_nonneg h2 (Real.log_nonneg (by norm_num)), ?_⟩
  intro a ha
  by_contra hne
  have hgap := abs_pos.mpr (sub_ne_zero.mpr hne)
  obtain ⟨k,hk⟩ := exists_nat_gt (f 2 / |f a - f 2 / Real.log (2 : ℕ) * Real.log a|)
  let m := Nat.log 2 (a ^ k)
  have low : 2 ^ m ≤ a ^ k := Nat.pow_log_le_self 2 (pow_pos ha k).ne'
  have high : a ^ k ≤ 2 ^ (m+1) := (Nat.lt_pow_succ_log_self (by decide : 1 < 2) _).le
  have lo := mono _ _ (pow_pos (by decide : 0 < 2) m) low
  have hi := mono _ _ (pow_pos ha k) high
  rw [powers _ (by decide : 0 < 2), powers _ ha] at lo
  rw [powers _ ha, powers _ (by decide : 0 < 2), Nat.cast_add_one] at hi
  exact (not_le.mpr ((div_lt_iff₀ hgap).mp hk))
    (power_sandwich_bound ha (by decide) h2 low high lo hi)

end GeometryOfNumber
