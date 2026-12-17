import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith

/- M2D-L8. Rows x and y are the two positional isomers.
Answer a is correct for x and b for y. Each entry is the score of a
supplied-role description. No metric assumption is made on the scores. -/
namespace Molecular2D

/-- Correct assignment minus the exchanged assignment, as two true-minus-rival margins. -/
noncomputable def sitePairMargin (xa xb ya yb : ℝ) : ℝ :=
  (xa - xb) + (yb - ya)

/-- Strict independent wins at a common threshold. -/
def siteBothWin (ε xa xb ya yb : ℝ) : Prop :=
  ε < xa - xb ∧ ε < yb - ya

/-- Even an arbitrary downstream scorer must tie the two assignments if the
molecular input consists only of the common formula and mass. -/
theorem position_formula_mass_tie {Formula Text : Type*}
    (score : Formula → ℝ → Text → ℝ) (fx fy : Formula) (mx my : ℝ)
    (a b : Text) (hf : fx = fy) (hm : mx = my) :
    sitePairMargin (score fx mx a) (score fx mx b)
                   (score fy my a) (score fy my b) = 0 := by
  rw [hf, hm, sitePairMargin, sub_add_sub_cancel, sub_self]

/-- An additive preference for each answer shared by both isomers
disappears when the two assignments are compared. -/
theorem position_shared_preference (xa xb ya yb biasA biasB : ℝ) :
    sitePairMargin (xa + biasA) (xb + biasB) (ya + biasA) (yb + biasB) =
    sitePairMargin xa xb ya yb := by
  unfold sitePairMargin
  linarith

/-- Recovering each site independently suffices for matching the pair. -/
theorem position_both_imply_pair (ε xa xb ya yb : ℝ)
    (hε : 0 ≤ ε) (h : siteBothWin ε xa xb ya yb) :
    ε < sitePairMargin xa xb ya yb := by
  unfold sitePairMargin
  exact lt_add_of_lt_of_nonneg h.1 (le_trans hε h.2.le)

/-- Both isomers strictly favor a. The paired assignment wins because
the first preference is stronger. Even antisymmetric role scores allow this. -/
theorem position_pair_without_both (ε : ℝ) (hε : 0 ≤ ε) (hsmall : ε < 1) :
    ε < sitePairMargin 1 (-1) (1/2) (-(1/2)) ∧
    ε < (1 : ℝ) - (-1) ∧ ε < (1/2 : ℝ) - (-(1/2)) ∧
    ¬ siteBothWin ε 1 (-1) (1/2) (-(1/2)) := by
  unfold sitePairMargin siteBothWin
  refine ⟨by linarith, by linarith, by linarith, ?_⟩
  intro h
  linarith [h.2]

end Molecular2D
