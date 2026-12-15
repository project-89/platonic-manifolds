import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith

namespace Molecular2D

variable (C : Fin 3 → Fin 3 → ℝ)

/-- C i j is answer j's credit under donor i. Each donor takes one turn. -/
noncomputable def tripleAccuracy : ℝ := (C 0 0 + C 1 1 + C 2 2) / 3

/-- Swap the donors in each cyclic direction, retaining the same credit rows. -/
noncomputable def tripleWrong : ℝ :=
  ((C 1 0 + C 2 1 + C 0 2) / 3 + (C 2 0 + C 0 1 + C 1 2) / 3) / 2

variable (hrows : ∀ i, C i 0 + C i 1 + C i 2 = 1)
include hrows

/-- Both cycles together use every off-diagonal entry once, including split ties. -/
theorem tripleWrong_eq : tripleWrong C = (1 - tripleAccuracy C) / 2 := by
  unfold tripleWrong tripleAccuracy
  linarith only [hrows 0, hrows 1, hrows 2]

theorem tripleAdvantage_eq :
    tripleAccuracy C - tripleWrong C = (3 * tripleAccuracy C - 1) / 2 := by
  rw [tripleWrong_eq C hrows]
  linarith

theorem tripleAdvantage_pos_iff :
    0 < tripleAccuracy C - tripleWrong C ↔ 1 / 3 < tripleAccuracy C := by
  rw [tripleAdvantage_eq C hrows]
  constructor <;> intro h <;> linarith

/-- The same answer distribution for every donor may itself be highly biased. -/
theorem tripleAccuracy_constant (hc : ∀ i, C i = C 0) :
    tripleAccuracy C = 1 / 3 := by
  unfold tripleAccuracy
  rw [hc 1, hc 2, hrows 0]

theorem tripleAdvantage_constant (hc : ∀ i, C i = C 0) :
    tripleAccuracy C - tripleWrong C = 0 := by
  rw [tripleAdvantage_eq C hrows, tripleAccuracy_constant C hrows hc]
  linarith

end Molecular2D
