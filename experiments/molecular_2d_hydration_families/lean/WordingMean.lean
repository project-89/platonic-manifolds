import Mathlib.Data.Real.Basic
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Algebra.BigOperators.Field
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace Molecular2D

/- The first index selects a reference wording, the second a test wording.
Hold the signed margin table fixed when omitting one wording. -/
variable (m : Fin 4 → Fin 4 → ℝ)

noncomputable def crossedEntry (i j : Fin 4) : ℝ := if i = j then 0 else m i j

/-- Average over the twelve ordered routes between distinct wordings. -/
noncomputable def wordingMean : ℝ := (∑ i, ∑ j, crossedEntry m i j) / 12

/-- Mean of the six routes using k as either the reference or the test wording. -/
noncomputable def incidentMean (k : Fin 4) : ℝ :=
  ((∑ j, crossedEntry m k j) + (∑ i, crossedEntry m i k)) / 6

/-- Delete row and column k. Only six off-diagonal entries survive. -/
noncomputable def omitMean (k : Fin 4) : ℝ :=
  (∑ i, ∑ j, if i = k ∨ j = k then 0 else crossedEntry m i j) / 6

theorem wording_partition (k : Fin 4) :
    omitMean m k + incidentMean m k = 2 * wordingMean m := by
  have split (i j : Fin 4) :
      (if i = k ∨ j = k then 0 else crossedEntry m i j) =
      crossedEntry m i j - (if i = k then crossedEntry m i j else 0)
        - (if j = k then crossedEntry m i j else 0) := by
    by_cases hi : i = k <;> by_cases hj : j = k <;> simp [hi, hj, crossedEntry]
  unfold omitMean incidentMean wordingMean
  simp_rw [split, Finset.sum_sub_distrib]
  rw [Finset.sum_comm (f := fun i j => if i = k then crossedEntry m i j else 0)]
  simp
  ring

/-- Each off-diagonal route occurs in exactly two leave-one-out panels. -/
theorem wording_mean_omissions : (∑ k, omitMean m k) / 4 = wordingMean m := by
  have eqn (k : Fin 4) : omitMean m k = 2 * wordingMean m - incidentMean m k :=
    eq_sub_of_add_eq (wording_partition m k)
  simp_rw [eqn, incidentMean, Finset.sum_sub_distrib]
  rw [← Finset.sum_div, Finset.sum_add_distrib]
  rw [Finset.sum_comm (f := fun k i => crossedEntry m i k)]
  simp [wordingMean]
  ring

/-- Every deletion is strictly positive iff no one wording accounts for
the entire signed total through its incoming and outgoing routes. -/
theorem wording_all_omissions_pos :
    (∀ k, 0 < omitMean m k) ↔ (∀ k, incidentMean m k < 2 * wordingMean m) := by
  apply forall_congr'
  intro k
  constructor <;> intro h <;> linarith [wording_partition m k]

/-- One strongly positive reference row can outweigh three negative rows,
even though only three of the twelve crossed margins are positive. -/
theorem wording_positive_minority :
    ∃ a : Fin 4 → Fin 4 → ℝ,
      0 < wordingMean a ∧
      wordingMean (fun i j => if 0 < a i j then 1 else 0) = 1 / 4 ∧
      omitMean a 0 < 0 := by
  refine ⟨fun i _ => if i = 0 then 1 else -(1 / 4), ?_⟩
  simp +decide [wordingMean, omitMean, crossedEntry, Fin.sum_univ_succ]
  norm_num

end Molecular2D
