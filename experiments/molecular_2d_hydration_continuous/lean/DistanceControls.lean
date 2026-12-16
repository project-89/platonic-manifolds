import Mathlib.Analysis.Normed.Module.Basic

namespace Molecular2D

/-- A shared positive affine unit change rescales every scalar distance by a. -/
theorem unit_gap {a : ℝ} (ha : 0 < a) (b x y : ℝ) :
    |(a * x + b) - (a * y + b)| = a * |x - y| := by
  rw [add_sub_add_right_eq_sub, ← mul_sub, abs_mul, abs_of_pos ha]

/-- The relative ordering of any two scalar distances survives the same unit change. -/
theorem unit_gap_order {a : ℝ} (ha : 0 < a) (b x y u v : ℝ) :
    |(a * x + b) - (a * y + b)| < |(a * u + b) - (a * v + b)| ↔
      |x - y| < |u - v| := by
  rw [unit_gap ha, unit_gap ha, mul_lt_mul_iff_right₀ ha]

/-- Normalizing a signed scalar gap before comparison discards all but its order. -/
theorem scalar_gap_direction (x y : ℝ) :
    (x - y) / |x - y| = if y < x then 1 else if x < y then -1 else 0 := by
  rcases lt_trichotomy x y with h | h | h
  · have hn := sub_neg.mpr h
    rw [if_neg (not_lt_of_ge h.le), if_pos h, abs_of_neg hn, div_neg, div_self hn.ne]
  · simp [h]
  · have hp := sub_pos.mpr h
    rw [if_pos h, abs_of_pos hp, div_self hp.ne']

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]

/-- Affine interpolation or extrapolation between arbitrary fixed endpoints. -/
noncomputable def chordPoint (p q : E) (t : ℝ) : E := p + t • (q - p)

/-- This relation is imposed even when the endpoint vectors carry no semantics. -/
theorem chord_squared_gap (p q : E) (x y : ℝ) :
    ‖chordPoint p q x - chordPoint p q y‖ ^ 2 = ‖q - p‖ ^ 2 * (x - y) ^ 2 := by
  unfold chordPoint
  rw [add_sub_add_left_eq_sub, ← sub_smul, norm_smul, Real.norm_eq_abs,
      mul_pow, sq_abs, mul_comm]

/-- On any finite list of pairs with nonzero total squared gap, normalizing by
that total erases the endpoint choice entirely when the endpoints are distinct. -/
theorem chord_normalized_gap {ι : Type*} [Fintype ι] {p q : E} (hpq : q ≠ p)
    (x y : ι → ℝ) (ht : 0 < ∑ i, (x i - y i) ^ 2) (j : ι) :
    ‖chordPoint p q (x j) - chordPoint p q (y j)‖ ^ 2 /
        (∑ i, ‖chordPoint p q (x i) - chordPoint p q (y i)‖ ^ 2) =
      (x j - y j) ^ 2 / (∑ i, (x i - y i) ^ 2) := by
  simp_rw [chord_squared_gap]
  rw [← Finset.mul_sum]
  have hq : 0 < ‖q - p‖ ^ 2 := pow_pos (norm_pos_iff.mpr (sub_ne_zero.mpr hpq)) _
  apply (div_eq_div_iff (mul_pos hq ht).ne' ht.ne').mpr
  rw [mul_assoc, mul_left_comm _ (‖q - p‖ ^ 2)]

end Molecular2D
