import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/- M2D-L9. Each test pair shares the same two candidate descriptions.
The correct answers differ. Each margin is the score of the correct
description minus its rival for one molecule. -/
namespace Molecular2D

noncomputable def wordingCredit (ε margin : ℝ) : ℝ :=
  if ε < margin then 1 else if margin < -ε then 0 else 1/2

noncomputable def wordingSingle (ε dx dy : ℝ) : ℝ :=
  (wordingCredit ε dx + wordingCredit ε dy) / 2

/-- The excess of individual accuracy over half is half the surplus of
joint wins over joint losses. Products give fractional credit at ties. -/
theorem wording_balance (ε dx dy : ℝ) :
    wordingSingle ε dx dy - 1/2 =
      (wordingCredit ε dx * wordingCredit ε dy -
       (1 - wordingCredit ε dx) * (1 - wordingCredit ε dy)) / 2 := by
  unfold wordingSingle
  ring

/-- A shared strict preference gives exactly one correct individual choice. -/
theorem wording_same_choice (ε dx dy : ℝ) (hε : 0 ≤ ε)
    (h : (ε < dx ∧ dy < -ε) ∨ (dx < -ε ∧ ε < dy)) :
    wordingSingle ε dx dy = 1/2 := by
  unfold wordingSingle wordingCredit
  rcases h with ⟨hx, hy⟩ | ⟨hx, hy⟩
  · rw [if_pos hx, if_neg (by linarith : ¬ ε < dy), if_pos hy, add_zero]
  · rw [if_neg (by linarith : ¬ ε < dx), if_pos hx, if_pos hy, zero_add]

/-- A stronger preference on the correct side can win the forced pairing
even when both molecules choose the same description. -/
theorem wording_pair_win_half (ε : ℝ) (hε : 0 ≤ ε) :
    ∃ dx dy : ℝ, ε < dx ∧ dy < -ε ∧ ε < dx + dy ∧ wordingSingle ε dx dy = 1/2 := by
  refine ⟨2 * (ε+1), -(ε+1), by linarith, by linarith, by linarith, ?_⟩
  exact wording_same_choice _ _ _ hε (Or.inl ⟨by linarith, by linarith⟩)

/-- Coincident normalized candidate coordinates give two tied individual
answers for any reader using only those coordinates and the query. -/
theorem wording_projection_tie {Query : Type*} {d : ℕ}
    (score : Query → (Fin d → ℝ) → ℝ) (x y : Query)
    (a b : Fin d → ℝ) (hab : ∀ i, a i = b i) (ε : ℝ) (hε : 0 ≤ ε) :
    wordingSingle ε (score x a - score x b) (score y b - score y a) = 1/2 := by
  rw [funext hab, sub_self, sub_self]
  unfold wordingSingle wordingCredit
  rw [if_neg (not_lt.mpr hε), if_neg (by linarith : ¬ (0 : ℝ) < -ε)]
  ring

end Molecular2D
