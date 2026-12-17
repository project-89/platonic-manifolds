import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Ring

/-!
# M3D-14 · Reversing opposite bond displacements

When one bond shortens and the other lengthens, the bend response may
change depending on which bond gets shorter. A map can match the average
resistance perfectly and still miss the entire effect of that reversal.

PROVEN (Lean 4) for supplied real values. Each geometry retains its own
tension t. We take the fixed-length resistance to be k − t, where k is the
total bend response, and transfer a resistance p. The physical interpretation
and the accuracy of the transferred values remain experimental questions.
-/

namespace Molecular3D.Opposed

noncomputable section

def mean (a b : ℝ) : ℝ := (a + b) / 2

/-- The order of the two displacements fixes the sign. -/
def halfDiff (a b : ℝ) : ℝ := (a - b) / 2

/-- Plus and minus denote opposite displacements of the same molecule. -/
def pairMSE (kPlus kMinus tPlus tMinus pPlus pMinus : ℝ) : ℝ :=
  mean ((tPlus + pPlus - kPlus) ^ 2) ((tMinus + pMinus - kMinus) ^ 2)

/-- Separate the average resistance error from the error on reversal. -/
theorem pair_decomposition (kPlus kMinus tPlus tMinus pPlus pMinus : ℝ) :
    pairMSE kPlus kMinus tPlus tMinus pPlus pMinus =
      (mean pPlus pMinus - mean (kPlus - tPlus) (kMinus - tMinus)) ^ 2 +
      (halfDiff pPlus pMinus - halfDiff (kPlus - tPlus) (kMinus - tMinus)) ^ 2 := by
  unfold pairMSE mean halfDiff
  ring

/-- Even with distinct tensions, a common resistance misses the full odd component. -/
theorem shared_resistance_floor (kPlus kMinus tPlus tMinus p : ℝ) :
    halfDiff (kPlus - tPlus) (kMinus - tMinus) ^ 2 ≤
      pairMSE kPlus kMinus tPlus tMinus p p := by
  rw [pair_decomposition]
  simp only [halfDiff, sub_self, zero_div, zero_sub, neg_sq]
  exact le_add_of_nonneg_left (sq_nonneg _)

/-- The true pair mean attains that floor if the answers are known. -/
theorem shared_floor_attained (kPlus kMinus tPlus tMinus : ℝ) :
    let p := mean (kPlus - tPlus) (kMinus - tMinus)
    pairMSE kPlus kMinus tPlus tMinus p p =
      halfDiff (kPlus - tPlus) (kMinus - tMinus) ^ 2 := by
  dsimp only [pairMSE, mean, halfDiff]
  ring

/-- Swapping only the transferred resistances tests the direction of the forecast. -/
theorem swap_error_gain (kPlus kMinus tPlus tMinus pPlus pMinus : ℝ) :
    pairMSE kPlus kMinus tPlus tMinus pMinus pPlus -
      pairMSE kPlus kMinus tPlus tMinus pPlus pMinus =
      4 * halfDiff pPlus pMinus * halfDiff (kPlus - tPlus) (kMinus - tMinus) := by
  unfold pairMSE mean halfDiff
  ring

end

#print axioms pair_decomposition
#print axioms shared_resistance_floor
#print axioms shared_floor_attained
#print axioms swap_error_gain

end Molecular3D.Opposed
