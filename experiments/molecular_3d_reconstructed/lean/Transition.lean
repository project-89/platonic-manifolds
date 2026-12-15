import Mathlib.Data.Real.Basic

/-!
# M3D-05 · Carrying a coupling across a matched approach

PROVEN (Lean 4) for one scalar channel, exact real inputs and a fixed
deterministic interval update. The update may include a seed floor. Its
only state passed from one interval to the next is the incoming K.
The bound assumes a Lipschitz estimate and supplies none for LP096.
Neither numerical integration nor downstream prediction is certified.
-/

namespace Molecular3D.Transition

noncomputable section

structure Interval where
  previous : ℝ
  current : ℝ
  spacing : ℝ

/-- Duration and linear drive at fractional progress u along the incoming interval. -/
def drive (τ : ℝ) (d : Interval) : ℝ × (ℝ → ℝ) :=
  (τ * d.spacing, fun u => d.previous + u * (d.current - d.previous))

/-- Matching the two alignments and incoming distance fixes the complete drive. -/
theorem same_drive (τ : ℝ) (a b : Interval) (hp : a.previous = b.previous)
    (hc : a.current = b.current) (hs : a.spacing = b.spacing) :
    drive τ a = drive τ b := by
  simp only [drive, hp, hc, hs]

variable (step : (ℝ × (ℝ → ℝ)) → ℝ → ℝ) (τ : ℝ)

/-- Intervals are ordered from the starting endpoint towards the current image. -/
def replay (ds : List Interval) (k : ℝ) : ℝ :=
  ds.foldl (fun state d => step (drive τ d) state) k

/-- A reset at the previous image changes only the incoming state on the last step. -/
theorem live_sub_reset (history : List Interval) (d : Interval) (initial star : ℝ) :
    replay step τ (history ++ [d]) initial - replay step τ [d] star =
      step (drive τ d) (replay step τ history initial) - step (drive τ d) star := by
  simp only [replay, List.foldl_append, List.foldl_cons, List.foldl_nil]

/-- This includes the first interval when the endpoint is initialized at equilibrium. -/
theorem reset_eq_live_of_equal_input (history : List Interval) (d : Interval)
    (initial star : ℝ) (same : replay step τ history initial = star) :
    replay step τ [d] star = replay step τ (history ++ [d]) initial := by
  symm
  apply sub_eq_zero.mp
  rw [live_sub_reset, same, sub_self]

/-- Exact finite difference gain for a shared last step. No derivative is required. -/
theorem live_gap_factorization (history : List Interval) (d : Interval) (initial star : ℝ) :
    let incoming := replay step τ history initial
    let f := step (drive τ d)
    replay step τ (history ++ [d]) initial - replay step τ [d] star =
      ((f incoming - f star) / (incoming - star)) * (incoming - star) := by
  dsimp only
  rw [live_sub_reset]
  by_cases h : replay step τ history initial = star
  · rw [h, sub_self, sub_self, mul_zero]
  · exact (div_mul_cancel₀ _ (sub_ne_zero.mpr h)).symm

/-- Under a uniform per-interval bound q, a shared suffix attenuates an incoming
gap geometrically if q < 1. The inequality also permits q ≥ 1. -/
theorem shared_suffix_bound (ds : List Interval) (q : ℝ) (hq : 0 ≤ q)
    (bound : ∀ d ∈ ds, ∀ x y : ℝ,
      |step (drive τ d) x - step (drive τ d) y| ≤ q * |x - y|) (x y : ℝ) :
    |replay step τ ds x - replay step τ ds y| ≤ q ^ ds.length * |x - y| := by
  induction ds generalizing x y with
  | nil => simp [replay]
  | cons d tail ih =>
    have head := bound d List.mem_cons_self x y
    have rest := ih (fun e he => bound e (List.mem_cons_of_mem _ he))
      (step (drive τ d) x) (step (drive τ d) y)
    rw [List.length_cons, pow_succ, mul_assoc]
    exact rest.trans (mul_le_mul_of_nonneg_left head (pow_nonneg hq _))

end

#print axioms same_drive
#print axioms live_sub_reset
#print axioms reset_eq_live_of_equal_input
#print axioms live_gap_factorization
#print axioms shared_suffix_bound

end Molecular3D.Transition
