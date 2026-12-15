import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith

namespace Molecular2D

variable {D A C : Type*}

/-- Matched minus swapped assignment, with the same two answers for both donors. -/
noncomputable def nameGap (S : D → A → ℝ) (i j : D) (a b : A) : ℝ :=
  (S i a - S i b) - (S j a - S j b)

/-- An additive term may depend jointly on a donor code and the candidate answer.
Only the change of this interaction across donors can affect the contrast. -/
theorem nameGap_interaction (S : D → A → ℝ) (code : D → C)
    (N : C → A → ℝ) (r : D → ℝ) (i j : D) (a b : A) :
    nameGap (fun d x => S d x + r d + N (code d) x) i j a b - nameGap S i j a b =
      (N (code i) a - N (code j) a) - (N (code i) b - N (code j) b) := by
  unfold nameGap
  linarith

/-- Equal codes remove the interaction for any table N, without smoothness. -/
theorem nameGap_exact (S : D → A → ℝ) (code : D → C)
    (N : C → A → ℝ) (r : D → ℝ) {i j : D} (h : code i = code j) (a b : A) :
    nameGap (fun d x => S d x + r d + N (code d) x) i j a b = nameGap S i j a b := by
  apply sub_eq_zero.mp
  rw [nameGap_interaction, h]
  simp

/-- For distinct answers, all code-only scorers tie exactly when the codes
agree. Unequal codes allow a separating lookup, without claiming one occurs. -/
theorem nameGap_all_tie_iff (code : D → C) (i j : D) {a b : A} (hab : a ≠ b) :
    (∀ N : C → A → ℝ, nameGap (fun d x => N (code d) x) i j a b = 0) ↔
      code i = code j := by
  classical
  constructor
  · intro tie
    by_contra different
    have t := tie (fun c x => if c = code j ∧ x = a then 1 else 0)
    simp [nameGap, different, Ne.symm hab] at t
  · intro h N
    simp [nameGap, h]

/-- With approximate matches, assume a bound for each answer's nuisance
score difference on this pair. Code distance alone supplies no such bound. -/
theorem nameGap_budget (S : D → A → ℝ) (code : D → C)
    (N : C → A → ℝ) (r : D → ℝ) {i j : D} {a b : A} {u v : ℝ}
    (ha : |N (code i) a - N (code j) a| ≤ u)
    (hb : |N (code i) b - N (code j) b| ≤ v) :
    |nameGap (fun d x => S d x + r d + N (code d) x) i j a b - nameGap S i j a b|
      ≤ u + v := by
  rw [nameGap_interaction]
  obtain ⟨ha₁, ha₂⟩ := abs_le.mp ha
  obtain ⟨hb₁, hb₂⟩ := abs_le.mp hb
  apply abs_le.mpr
  constructor <;> linarith

/-- A contrast observed above the nuisance budget plus the tie tolerance
remains above that tolerance after removing the nuisance term. -/
theorem nameGap_survives (S : D → A → ℝ) (code : D → C)
    (N : C → A → ℝ) (r : D → ℝ) {i j : D} {a b : A} {u v t : ℝ}
    (ha : |N (code i) a - N (code j) a| ≤ u)
    (hb : |N (code i) b - N (code j) b| ≤ v)
    (h : t + (u + v) < nameGap (fun d x => S d x + r d + N (code d) x) i j a b) :
    t < nameGap S i j a b := by
  have e := (abs_le.mp (nameGap_budget S code N r ha hb)).2
  linarith

end Molecular2D
