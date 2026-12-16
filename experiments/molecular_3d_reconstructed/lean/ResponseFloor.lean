import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
# M3D-11 · A lower limit on the HCN fold vote

PROVEN (Lean 4) for real votes subject to the stated bounds. The spread
of the reference responses and the limit on weight concentration constrain
how far a forecast can fall below the reference mean. The assumptions on
this fold require separate numerical checks on the saved rows.
-/

namespace Molecular3D.Response

/-- Completing a square with coefficient 1.8 gives a conservative floor. -/
theorem hcn_vote_floor (w y : Fin 15 → ℝ) (μ : ℝ)
    (mass : ∑ i, w i = 1)
    (conc : ∑ i, w i ^ 2 ≤ 0.100001)
    (avg : ∑ i, y i = 15 * μ)
    (lower : 0.08 ≤ μ)
    (spread : ∑ i, (y i - μ) ^ 2 ≤ 0.106) :
    0.0205 ≤ ∑ i, w i * y i := by
  have hs : 0 ≤ ∑ i, (y i - μ + 1.8 * (w i - 1 / 15)) ^ 2 :=
    Finset.sum_nonneg fun i _ => sq_nonneg _
  have expand (i : Fin 15) :
      (y i - μ + 1.8 * (w i - 1 / 15)) ^ 2 =
        (y i - μ) ^ 2 + 3.6 * (w i * y i) + 3.24 * w i ^ 2 -
        (3.6 * μ + 0.432) * w i - 0.24 * y i + (0.24 * μ + 0.0144) := by
    ring
  simp only [expand, Finset.sum_add_distrib, Finset.sum_sub_distrib,
    ← Finset.mul_sum, mass, avg, Finset.sum_const, Finset.card_univ,
    Fintype.card_fin, nsmul_eq_mul] at hs
  linarith

#print axioms hcn_vote_floor

end Molecular3D.Response
