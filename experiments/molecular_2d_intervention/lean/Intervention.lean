import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith

namespace Molecular2D

variable {D A : Type*}

/-- At a fixed prompt, compare the same two answers under two donor patches.
The score function includes any sequence normalization. -/
noncomputable def donorContrast (S : D → A → ℝ) (i j : D) (a b : A) : ℝ :=
  (S i a - S i b) - (S j a - S j b)

theorem donorContrast_assignment (S : D → A → ℝ) (i j : D) (a b : A) :
    donorContrast S i j a b = (S i a + S j b) - (S j a + S i b) := by
  unfold donorContrast
  linarith

/-- Swap the patches alone, keeping the two named answers in place. -/
theorem donorContrast_swap (S : D → A → ℝ) (i j : D) (a b : A) :
    donorContrast S j i a b = -donorContrast S i j a b := by
  exact (neg_sub _ _).symm

/-- Any row and column offsets added at the level of final scores cancel. -/
theorem donorContrast_offsets (S : D → A → ℝ) (r : D → ℝ) (c : A → ℝ)
    (i j : D) (a b : A) :
    donorContrast (fun d x => S d x + r d + c x) i j a b =
      donorContrast S i j a b := by
  unfold donorContrast
  linarith

/-- A deterministic scorer receiving identical patches cannot distinguish
the two donor assignments, even if the answer priors are asymmetric. -/
theorem donorContrast_shared {P : Type*} (patch : D → P) (score : P → A → ℝ)
    {i j : D} (h : patch i = patch j) (a b : A) :
    donorContrast (fun d => score (patch d)) i j a b = 0 := by
  simp [donorContrast, h]

/-- All contrasts with a reference row and column vanish exactly when
the whole table is a sum of donor-only and answer-only terms. -/
theorem donorContrast_separable (S : D → A → ℝ) (i : D) (a : A) :
    (∀ j b, donorContrast S j i b a = 0) ↔
      ∃ (r : D → ℝ) (c : A → ℝ), ∀ j b, S j b = r j + c b := by
  constructor
  · intro h
    refine ⟨fun j => S j a, fun b => S i b - S i a, fun j b => ?_⟩
    have hz := h j b
    unfold donorContrast at hz
    linarith
  · rintro ⟨r, c, h⟩ j b
    simp only [donorContrast, h]
    linarith

/-- A common bound on the four score errors gives a contrast error bound. -/
theorem donorContrast_error (S T : D → A → ℝ) (i j : D) (a b : A)
    {ε : ℝ} (h : ∀ d x, |T d x - S d x| ≤ ε) :
    |donorContrast T i j a b - donorContrast S i j a b| ≤ 4 * ε := by
  have h₁ := abs_le.mp (h i a)
  have h₂ := abs_le.mp (h i b)
  have h₃ := abs_le.mp (h j a)
  have h₄ := abs_le.mp (h j b)
  unfold donorContrast
  apply abs_le.mpr
  constructor <;> linarith

/-- Assign half credit to the closed tolerance band around zero. -/
noncomputable def donorCredit (ε gap : ℝ) : ℝ :=
  if ε < gap then 1 else if gap < -ε then 0 else 1 / 2

theorem donorCredit_tie {ε : ℝ} (h : 0 ≤ ε) : donorCredit ε 0 = 1 / 2 := by
  simp [donorCredit, not_lt.mpr h]

/-- For the same four scores, the two donor orderings share exactly one
unit of credit, including ties. No exchangeability assumption is needed. -/
theorem donorCredit_swap (S : D → A → ℝ) (i j : D) (a b : A)
    {ε : ℝ} (h : 0 ≤ ε) :
    donorCredit ε (donorContrast S i j a b) +
      donorCredit ε (donorContrast S j i a b) = 1 := by
  rw [donorContrast_swap S j i]
  unfold donorCredit
  split_ifs <;> linarith

end Molecular2D
