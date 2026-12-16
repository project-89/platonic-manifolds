import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Ring

/-!
# M3D-13 · Widening the range of molecular reference geometries

Keep the test molecule's tension fixed. First replace each reference's
bending resistance while retaining its old vote. Then let the votes move
among the new references. The sum of these changes tells us how far the
prediction moved. A move toward the measured response can still overshoot.

PROVEN (Lean 4) for aligned reference slots and supplied real values.
The two contributions depend on this order of replacement. The identities
leave the physical measurements and the quality of the votes to the test.
-/

namespace Molecular3D.Spread

noncomputable section

variable {ι : Type*} [Fintype ι]

/-- The test molecule contributes tension and the references supply resistance. -/
def vote (w b : ι → ℝ) (tq : ℝ) : ℝ :=
  tq + ∑ i, w i * b i

def replacement (oldW oldB wideB : ι → ℝ) : ℝ :=
  ∑ i, oldW i * (wideB i - oldB i)

def redistribution (oldW wideW wideB : ι → ℝ) : ℝ :=
  ∑ i, (wideW i - oldW i) * wideB i

theorem vote_change (oldW wideW oldB wideB : ι → ℝ) (tq : ℝ) :
    vote wideW wideB tq - vote oldW oldB tq =
      replacement oldW oldB wideB + redistribution oldW wideW wideB := by
  simp only [vote, replacement, redistribution, mul_sub, sub_mul, Finset.sum_sub_distrib]
  ring

/-- Positive improvement means the widened forecast has smaller squared error. -/
theorem squared_error_improvement (oldW wideW oldB wideB : ι → ℝ) (tq truth : ℝ) :
    let change := replacement oldW oldB wideB + redistribution oldW wideW wideB
    (truth - vote oldW oldB tq) ^ 2 - (truth - vote wideW wideB tq) ^ 2 =
      change * (2 * (truth - vote oldW oldB tq) - change) := by
  dsimp only
  rw [← vote_change oldW wideW oldB wideB tq]
  ring

end

#print axioms vote_change
#print axioms squared_error_improvement

end Molecular3D.Spread
