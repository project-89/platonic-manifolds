import Foundation.Rung0_Substrate.CliffordMotherPrimitive
import Mathlib.Analysis.Calculus.Deriv.MeanValue

/-! A strict free-capital comparison when bond strengths can differ. -/
namespace GeometryOfNumber.CellTradeoff
open Foundation.Rung0.CliffordMotherPrimitive (R_SU2 R_SU2_pos R_SU2_lt_half)

/-- At coordination 24 the marginal cost exceeds 1/6 for every positive gain. -/
theorem slope_floor {x : ℝ} (hx : 0 < x) :
    (1 : ℝ) / 6 < 2 * x / (24 * R_SU2 x) := by
  apply (lt_div_iff₀ (mul_pos (by norm_num) (R_SU2_pos hx))).mpr
  linarith only [R_SU2_lt_half hx]

/-- Decreasing a positive strength to one sixteenth saves at least this much.
The value of U at zero is irrelevant. -/
theorem saving {U : ℝ → ℝ} {k : ℝ} (hk : 0 < k)
    (hU : ∀ x, 0 < x → HasDerivAt U (2 * x / (24 * R_SU2 x)) x) :
    15 * k / 96 < U k - U (k / 16) := by
  have ha : 0 < k / 16 := by positivity
  have hab : k / 16 < k := by linarith
  have hcont : ContinuousOn U (Set.Icc (k / 16) k) :=
    fun x hx => (hU x (ha.trans_le hx.1)).continuousAt.continuousWithinAt
  obtain ⟨x, hx, hx'⟩ := exists_hasDerivAt_eq_slope U
    (fun y => 2 * y / (24 * R_SU2 y)) hab hcont
    (fun y hy => hU y (ha.trans hy.1))
  have hl := slope_floor (ha.trans hx.1)
  rw [hx'] at hl
  linarith only [(lt_div_iff₀ (sub_pos.mpr hab)).mp hl]

/-- Four perfect bonds and one opposed weak bond versus five smooth bonds.
This is a payoff comparison conditional on the stated alignment pattern. -/
theorem five_margin {U : ℝ → ℝ} {k : ℝ} (hk : 0 < k)
    (hU : ∀ x, 0 < x → HasDerivAt U (2 * x / (24 * R_SU2 x)) x) :
    5 * (k * ((1 + Real.sqrt 5) / 4) - U k) + k / 32 <
      4 * (k - U k) + (-k / 16 - U (k / 16)) := by
  have hs : Real.sqrt 5 < 9 / 4 := by
    nlinarith only [Real.sq_sqrt (show (0 : ℝ) ≤ 5 by norm_num)]
  linarith only [saving hk hU, mul_lt_mul_of_pos_left hs hk]

theorem five_strict {U : ℝ → ℝ} {k : ℝ} (hk : 0 < k)
    (hU : ∀ x, 0 < x → HasDerivAt U (2 * x / (24 * R_SU2 x)) x) :
    5 * (k * ((1 + Real.sqrt 5) / 4) - U k) <
      4 * (k - U k) + (-k / 16 - U (k / 16)) := by
  linarith only [hk, five_margin hk hU]

#print axioms slope_floor
#print axioms saving
#print axioms five_margin
#print axioms five_strict
end GeometryOfNumber.CellTradeoff
