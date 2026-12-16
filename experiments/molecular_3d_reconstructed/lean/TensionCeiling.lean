import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
# M3D-12 · Compressed nitronium and the ceiling on transferred resistance

PROVEN (Lean 4) under the supplied numerical bounds. The local compression
outweighs even the largest bend contribution compatible with these bounds.
The reference moments, weight concentration and query tension require
separate checks against the recorded row.
-/

namespace Molecular3D.Tension

/-- A negative upper bound for the split forecast under the stated premises. -/
theorem nitronium_vote_ceiling (w b : Fin 25 → ℝ) (μ tq : ℝ)
    (mass : ∑ i, w i = 1)
    (conc : ∑ i, w i ^ 2 ≤ 0.100001)
    (avg : ∑ i, b i = 25 * μ)
    (upper : μ ≤ 0.10268)
    (spread : ∑ i, (b i - μ) ^ 2 ≤ 0.1176)
    (tension : tq ≤ -0.21530) :
    tq + ∑ i, w i * b i ≤ -0.0285 := by
  have hs : 0 ≤ ∑ i, (b i - μ - 1.4 * (w i - 1 / 25)) ^ 2 :=
    Finset.sum_nonneg fun i _ => sq_nonneg _
  have expand (i : Fin 25) :
      (b i - μ - 1.4 * (w i - 1 / 25)) ^ 2 =
        (b i - μ) ^ 2 - 2.8 * (w i * b i) + 1.96 * w i ^ 2 +
        (2.8 * μ - 0.1568) * w i + 0.112 * b i + (0.003136 - 0.112 * μ) := by
    ring
  simp only [expand, Finset.sum_add_distrib, Finset.sum_sub_distrib,
    ← Finset.mul_sum, mass, avg, Finset.sum_const, Finset.card_univ,
    Fintype.card_fin, nsmul_eq_mul] at hs
  linarith

#print axioms nitronium_vote_ceiling

end Molecular3D.Tension
