import Mathlib.Data.Real.Basic
import Mathlib.Logic.Function.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
# Molecular continuations from a shared snapshot

PROVEN (Lean 4) under the stated premises. Each history includes whatever
past state or external drive determines its target. A snapshot is the complete
input available to a deterministic control. Its two histories must agree
exactly on that input. The loss is per scalar coordinate with equal weights.
Whether a molecular trajectory exhibits such a collision, and whether a live
coupling carries a useful contrast, remain empirical questions.
-/

namespace Molecular3D.NativeAtlas

noncomputable section

def pairMean (a b : ℝ) : ℝ := (a + b) / 2

def halfContrast (a b : ℝ) : ℝ := (a - b) / 2

def pairMSE (p q a b : ℝ) : ℝ := ((p - a) ^ 2 + (q - b) ^ 2) / 2

/-- Predictions `p, q` and targets `a, b` use the same history order. -/
theorem pair_mse_split (p q a b : ℝ) :
    pairMSE p q a b =
      (pairMean p q - pairMean a b) ^ 2 + (halfContrast p q - halfContrast a b) ^ 2 := by
  unfold pairMSE pairMean halfContrast
  ring

/-- A control that returns one value pays the full squared half-contrast. -/
theorem collapsed_mse (p a b : ℝ) :
    pairMSE p p a b = (p - pairMean a b) ^ 2 + halfContrast a b ^ 2 := by
  rw [pair_mse_split]
  unfold pairMean halfContrast
  ring

/-- The squared half-contrast bounds the loss of every shared prediction. -/
theorem collapsed_lower_bound (p a b : ℝ) :
    halfContrast a b ^ 2 ≤ pairMSE p p a b := by
  rw [collapsed_mse]
  exact le_add_of_nonneg_left (sq_nonneg _)

/-- The pair-specific optimum uses the true mean, an oracle benchmark. -/
theorem collapsed_optimum (a b : ℝ) :
    pairMSE (pairMean a b) (pairMean a b) a b = halfContrast a b ^ 2 := by
  simp [collapsed_mse]

/-- Correctly signed contrast must cover both mean error and its own squared size. -/
theorem improves_iff (p q a b : ℝ) :
    pairMSE p q a b < pairMSE (pairMean a b) (pairMean a b) a b ↔
      (pairMean p q - pairMean a b) ^ 2 + halfContrast p q ^ 2 <
        2 * halfContrast p q * halfContrast a b := by
  rw [collapsed_optimum, pair_mse_split]
  constructor <;> intro h <;> linarith

/-- Swapping the predictions holds the mean fixed and reverses their contrast. -/
theorem swap_penalty (p q a b : ℝ) :
    pairMSE q p a b - pairMSE p q a b = 4 * halfContrast p q * halfContrast a b := by
  unfold pairMSE halfContrast
  ring

variable {History View Feature Outcome : Type*}

/-- The downstream map can be any composition of deterministic layers. -/
theorem same_after_processing {snapshot : History → View} {x y : History}
    (same : snapshot x = snapshot y) (process : View → Feature) :
    process (snapshot x) = process (snapshot y) :=
  congrArg process same

/-- Every readout from the shared snapshot has this lower bound. -/
theorem snapshot_mse_bound {snapshot : History → View} {x y : History}
    (same : snapshot x = snapshot y) (predict : View → ℝ) (target : History → ℝ) :
    halfContrast (target x) (target y) ^ 2 ≤
      pairMSE (predict (snapshot x)) (predict (snapshot y)) (target x) (target y) := by
  rw [same_after_processing same predict]
  exact collapsed_lower_bound _ _ _

/-- Two different outcomes for one observed input rule out exact recovery. -/
theorem no_exact_readout {snapshot : History → View} {target : History → Outcome}
    {x y : History} (same : snapshot x = snapshot y) (diff : target x ≠ target y) :
    ¬ ∃ predict : View → Outcome, ∀ h, predict (snapshot h) = target h := by
  rintro ⟨predict, correct⟩
  apply diff
  rw [← correct x, ← correct y, same]

/-- A second view can supply the missing information. Exact recovery is possible
iff histories agreeing on both views always agree on the outcome. This is an
existence result with no restriction on the class of readouts. -/
theorem two_view_readout_iff [Nonempty Outcome]
    (snapshot : History → View) (trace : History → Feature) (target : History → Outcome) :
    (∃ predict : View × Feature → Outcome, ∀ h, predict (snapshot h, trace h) = target h) ↔
      ∀ x y, snapshot x = snapshot y → trace x = trace y → target x = target y := by
  constructor
  · rintro ⟨predict, correct⟩ x y sameView sameTrace
    rw [← correct x, ← correct y, sameView, sameTrace]
  · intro consistent
    have hf : target.FactorsThrough (fun h => (snapshot h, trace h)) := by
      intro x y same
      exact consistent x y (congrArg Prod.fst same) (congrArg Prod.snd same)
    obtain ⟨predict, correct⟩ := (Function.factorsThrough_iff _).mp hf
    exact ⟨predict, fun h => (congrFun correct h).symm⟩

end

#print axioms pair_mse_split
#print axioms collapsed_mse
#print axioms collapsed_lower_bound
#print axioms collapsed_optimum
#print axioms improves_iff
#print axioms swap_penalty
#print axioms same_after_processing
#print axioms snapshot_mse_bound
#print axioms no_exact_readout
#print axioms two_view_readout_iff

end Molecular3D.NativeAtlas
