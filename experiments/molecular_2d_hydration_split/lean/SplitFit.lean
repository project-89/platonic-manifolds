import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum

namespace Molecular2D

variable {Q : Type*}

/-- Q is the common feasible set. Each score can already include fixed weights. -/
def Maximizes (f : Q → ℝ) (a : Q) : Prop := ∀ q, f q ≤ f a

/-- The two separate maps are a and b. The shared map is s. -/
noncomputable def splitGain (f g : Q → ℝ) (a b s : Q) : ℝ :=
  f a + g b - (f s + g s)

variable {f g : Q → ℝ} {a b s : Q}

/-- Even an arbitrary shared candidate has two nonnegative regrets. -/
theorem split_regrets (ha : Maximizes f a) (hb : Maximizes g b) (s : Q) :
    0 ≤ f a - f s ∧ 0 ≤ g b - g s ∧
    splitGain f g a b s = (f a - f s) + (g b - g s) :=
  ⟨sub_nonneg.mpr (ha s), sub_nonneg.mpr (hb s), by unfold splitGain; linarith⟩

/-- The split fit dominates, with equality precisely for a shared maximizer of both. -/
theorem split_dominates (ha : Maximizes f a) (hb : Maximizes g b) (s : Q) :
    0 ≤ splitGain f g a b s ∧
    (splitGain f g a b s = 0 ↔ Maximizes f s ∧ Maximizes g s) := by
  obtain ⟨hf, hg, he⟩ := split_regrets ha hb s
  refine ⟨he.symm ▸ add_nonneg hf hg, ?_⟩
  constructor
  · intro hz
    exact ⟨fun q => (ha q).trans (by linarith), fun q => (hb q).trans (by linarith)⟩
  · rintro ⟨h₁, h₂⟩
    linarith [h₁ a, h₂ b]

/-- With the shared sum also optimized, a gap of zero is equivalent to existence
of some common optimizer. No uniqueness assumption is needed. -/
theorem split_zero_iff_common (ha : Maximizes f a) (hb : Maximizes g b)
    (hs : Maximizes (fun q => f q + g q) s) :
    splitGain f g a b s = 0 ↔ ∃ q, Maximizes f q ∧ Maximizes g q := by
  obtain ⟨hn, hz⟩ := split_dominates ha hb s
  constructor
  · exact fun h => ⟨s, hz.mp h⟩
  · rintro ⟨q, h₁, h₂⟩
    exact le_antisymm (sub_nonpos.mpr ((add_le_add (h₁ a) (h₂ b)).trans (hs q))) hn

/-- The two orthogonal maps on the real line, encoded by their signs. -/
noncomputable def axisSign (q : Bool) : ℝ := if q then 1 else -1

/-- Fraction correct on one held-out pair per task with unit signed contrasts. -/
noncomputable def testAccuracy (a b y z : Bool) : ℝ :=
  ((if 0 < axisSign a * axisSign y then 1 else 0) +
   (if 0 < axisSign b * axisSign z then 1 else 0)) / 2

/-- Two positive fit pairs on the first task and one negative on the second.
The same strict fitting gain permits opposite outcomes on held-out pairs. -/
theorem split_fit_test_reversal :
    let u := fun q => 2 * axisSign q
    let v := fun q => -axisSign q
    Maximizes u true ∧ Maximizes v false ∧
    Maximizes (fun q => u q + v q) true ∧
    splitGain u v true false true = 2 ∧
    testAccuracy true false true true < testAccuracy true true true true ∧
    testAccuracy true true true false < testAccuracy true false true false := by
  dsimp only
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro q
    cases q <;> norm_num [axisSign]
  · intro q
    cases q <;> norm_num [axisSign]
  · intro q
    cases q <;> norm_num [axisSign]
  · norm_num [splitGain, testAccuracy, axisSign]

end Molecular2D
