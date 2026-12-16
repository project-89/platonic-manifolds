import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Ring

/-!
# M3D-12 · Retaining local tension in a molecular bend forecast

PROVEN (Lean 4) for supplied real stiffnesses k and tensions t on a finite
reference set, with the same weights w in both forecasts. The query has
local tension tq and a fixed-length bend contribution bq. These statements
assume the decomposition and leave its physical accuracy and the choice
of neighbors to the experiment.
-/

namespace Molecular3D.Tension

noncomputable section

variable {ι : Type*} [Fintype ι]

def splitVote (w k t : ι → ℝ) (tq : ℝ) : ℝ :=
  tq + ∑ i, w i * (k i - t i)

/-- The shift replaces the neighbors' weighted tension by the query's own. -/
theorem split_shift (w k t : ι → ℝ) (tq : ℝ) :
    splitVote w k t tq - ∑ i, w i * k i = tq - ∑ i, w i * t i := by
  simp only [splitVote, mul_sub, Finset.sum_sub_distrib]
  ring

/-- The remaining error is exactly the error of transferring the bend contribution. -/
theorem split_error (w k t : ι → ℝ) (tq bq : ℝ) :
    splitVote w k t tq - (tq + bq) = (∑ i, w i * (k i - t i)) - bq := by
  unfold splitVote
  ring

/-- Every convex vote lies in the reference bend interval shifted by local tension. -/
theorem split_bounds (w k t : ι → ℝ) (tq lo hi : ℝ)
    (nonneg : ∀ i, 0 ≤ w i) (mass : ∑ i, w i = 1)
    (bounds : ∀ i, lo ≤ k i - t i ∧ k i - t i ≤ hi) :
    tq + lo ≤ splitVote w k t tq ∧ splitVote w k t tq ≤ tq + hi := by
  have lower : ∑ i, w i * lo ≤ ∑ i, w i * (k i - t i) :=
    Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (bounds i).1 (nonneg i)
  have upper : ∑ i, w i * (k i - t i) ≤ ∑ i, w i * hi :=
    Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (bounds i).2 (nonneg i)
  rw [← Finset.sum_mul, mass, one_mul] at lower upper
  exact ⟨add_le_add_right lower tq, add_le_add_right upper tq⟩

/-- A strictly positive shifted floor rules out predicting a negative stiffness. -/
theorem split_positive (w k t : ι → ℝ) (tq lo hi : ℝ)
    (nonneg : ∀ i, 0 ≤ w i) (mass : ∑ i, w i = 1)
    (bounds : ∀ i, lo ≤ k i - t i ∧ k i - t i ≤ hi) (floor : 0 < tq + lo) :
    0 < splitVote w k t tq :=
  lt_of_lt_of_le floor (split_bounds w k t tq lo hi nonneg mass bounds).1

end

#print axioms split_shift
#print axioms split_error
#print axioms split_bounds
#print axioms split_positive

end Molecular3D.Tension
