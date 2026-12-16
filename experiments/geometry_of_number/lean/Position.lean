import Mathlib.Algebra.BigOperators.Group.List.Basic
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith

namespace GeometryOfNumber

variable {Token E Output : Type*} [AddCommMonoid E]

/-- Token weights can be folded into each contribution. Normalization or any
later deterministic map of the sum alone cannot recover discarded order. -/
theorem pooled_permutation (contribution : Token → E) (readout : E → Output)
    {u v : List Token} (h : u.Perm v) :
    readout (u.map contribution).sum = readout (v.map contribution).sum :=
  congrArg readout (h.map contribution).sum_eq

/-- Two different target values assigned to permuted token lists impose
a worst-case lower bound for every real-valued decoder of the same sum. -/
theorem pooled_error_bound (contribution : Token → E) (readout : E → ℝ)
    {u v : List Token} (h : u.Perm v) (a b : ℝ) :
    |a - b| / 2 ≤ max |readout (u.map contribution).sum - a|
                        |readout (v.map contribution).sum - b| := by
  rw [pooled_permutation contribution readout h, div_le_iff₀ (by norm_num : (0 : ℝ) < 2)]
  let x := readout (v.map contribution).sum
  have ha := le_max_left |x - a| |x - b|
  have hb := le_max_right |x - a| |x - b|
  apply abs_le.mpr
  constructor <;> linarith [le_abs_self (x - a), neg_le_abs (x - a),
                            le_abs_self (x - b), neg_le_abs (x - b)]

/-- The English example assumes precisely the displayed token boundaries.
Testing a concrete tokenizer against that assumption is a separate step. -/
theorem hundreds_units_error (contribution : String → E) (readout : E → ℝ) :
    99 ≤ max |readout ([" one", " hundred", " twenty", " three"].map contribution).sum - 123|
             |readout ([" three", " hundred", " twenty", " one"].map contribution).sum - 321| := by
  have h : [" one", " hundred", " twenty", " three"].Perm
           [" three", " hundred", " twenty", " one"] := by decide
  have bound := pooled_error_bound contribution readout h 123 321
  rw [show |(123 : ℝ) - 321| / 2 = 99 by norm_num] at bound
  exact bound

end GeometryOfNumber
