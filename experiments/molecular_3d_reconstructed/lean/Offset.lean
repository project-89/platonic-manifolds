import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Ring

/-!
# M3D-15 · Calibrating a bend forecast at the starting geometry

A starting measurement shifts both forecasts for a molecule by the same
amount. It can correct their average while leaving the predicted response
to reversing the squeeze unchanged.

PROVEN (Lean 4) for supplied real values. At the displaced geometry, t is
the known tension, b the fixed-length resistance and p its map prediction.
The starting geometry supplies measured b₀ and predicted p₀. Errors are
forecast minus measurement. Physical accuracy and the value of the shared
correction on fresh geometries remain experimental questions.
-/

namespace Molecular3D.Offset

noncomputable section

def forecast (t b₀ p p₀ : ℝ) : ℝ := t + b₀ + p - p₀

/-- Calibration leaves only the error in the predicted change of resistance. -/
theorem change_error (t b b₀ p p₀ : ℝ) :
    forecast t b₀ p p₀ - (t + b) = (p - p₀) - (b - b₀) := by
  unfold forecast
  ring

/-- The gain in squared accuracy depends on how much starting error persists. -/
theorem squared_error_improvement (t b b₀ p p₀ : ℝ) :
    ((t + p) - (t + b)) ^ 2 - (forecast t b₀ p p₀ - (t + b)) ^ 2 =
      2 * ((t + p) - (t + b)) * (p₀ - b₀) - (p₀ - b₀) ^ 2 := by
  rw [change_error]
  ring

/-- Remove each shape's own tension before taking the signed half-difference. -/
theorem reversal_unchanged (tPlus tMinus b₀ pPlus pMinus p₀ : ℝ) :
    ((forecast tPlus b₀ pPlus p₀ - tPlus) - (forecast tMinus b₀ pMinus p₀ - tMinus)) / 2 =
      (pPlus - pMinus) / 2 := by
  unfold forecast
  ring

/-- Only the pair mean shifts, by the negative of the starting error. -/
theorem pair_mean_shift (tPlus tMinus b₀ pPlus pMinus p₀ : ℝ) :
    ((forecast tPlus b₀ pPlus p₀ - tPlus) + (forecast tMinus b₀ pMinus p₀ - tMinus)) / 2 =
      (pPlus + pMinus) / 2 - (p₀ - b₀) := by
  unfold forecast
  ring

end

#print axioms change_error
#print axioms squared_error_improvement
#print axioms reversal_unchanged
#print axioms pair_mean_shift

end Molecular3D.Offset
