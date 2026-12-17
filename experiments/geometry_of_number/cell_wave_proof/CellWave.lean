import Mathlib.Algebra.Module.LinearMap.Prod
import Mathlib.Data.Nat.Init
import Mathlib.Tactic.Abel

/-!
# What does a returning wave certify?

Fix the initial two frames to w and T w. The state is the ordered pair of
consecutive frames. All assertions concern one fixed linear map. No basis
or arithmetic interpretation is required.
-/

namespace Platonic.CellWave

variable {R V : Type*} [Semiring R] [AddCommGroup V] [Module R V]
variable (T : V →ₗ[R] V) (w : V)

/-- Discrete wave with zero frame immediately before the start. -/
def wave : ℕ → V
  | 0 => w
  | 1 => T w
  | n + 2 => T (wave (n+1)) - wave n

/-- State of a second-order wave. -/
def state (n : ℕ) : V × V := (wave T w n, wave T w (n+1))

def Golden : Prop := T (T w) = T w + w

theorem frame_zero : wave T w 0 = w := rfl
theorem frame_one : wave T w 1 = T w := rfl
theorem advance (n : ℕ) : wave T w (n+2) = T (wave T w (n+1)) - wave T w n := rfl

/-- Either root gives target waves. No sign or order is assumed. -/
theorem root_mode {c : R} (hw : T w = c • w) (hc : c * c = c + 1) :
    Golden T w := by
  unfold Golden
  rw [hw, map_smul, hw, smul_smul, hc, add_smul, one_smul]

/-- Any linear mixture of the two families still passes the quadratic test. -/
theorem target_mix (u : V) (a b : R) (hw : Golden T w) (hu : Golden T u) :
    Golden T (a • w + b • u) := by
  unfold Golden at *
  rw [map_add, map_smul, map_smul, map_add, map_smul, map_smul, hw, hu, smul_add, smul_add]
  abel

/-- Distinguishes the quadratic target at the first update. -/
theorem early_iff : wave T w 2 = wave T w 1 ↔ Golden T w := by
  change T (T w) - w = T w ↔ T (T w) = T w + w
  exact sub_eq_iff_eq_add

/-- Every update can be undone when both frames are available. -/
theorem backward (n : ℕ) :
    wave T w n = T (wave T w (n+1)) - wave T w (n+2) := by
  rw [advance T w n, sub_sub_cancel]

/-- Half-turn reversal of the entire state is an exact target test. -/
theorem reverse_iff : state T w 5 = -state T w 0 ↔ Golden T w := by
  change (wave T w 5, wave T w 6) = (-w, -(T w)) ↔ _
  rw [Prod.mk.injEq]
  constructor
  · rintro ⟨h5, h6⟩
    have h4 : wave T w 4 = 0 := by
      rw [backward T w 4, h5, h6, map_neg, sub_self]
    have h3 : wave T w 3 = w := by
      rw [backward T w 3, h4, h5, map_zero, zero_sub, neg_neg]
    apply (early_iff T w).mp
    rw [backward T w 2, h3, h4, sub_zero, frame_one T w]
  · intro h
    have h2 := (early_iff T w).mpr h
    have h3 : wave T w 3 = w := by
      rw [advance T w 1, h2, frame_one T w, show T (T w) = T w + w from h, add_sub_cancel_left]
    have h4 : wave T w 4 = 0 := by
      rw [advance T w 2, h3, h2, frame_one T w, sub_self]
    have h5 : wave T w 5 = -w := by
      rw [advance T w 3, h4, h3, map_zero, zero_sub]
    exact ⟨h5, by rw [advance T w 4, h5, h4, map_neg, sub_zero]⟩

/-- Reversal propagates at every time. -/
theorem reverse_wave (h : Golden T w) (n : ℕ) :
    wave T w (n+5) = -wave T w n := by
  have e := (reverse_iff T w).mpr h
  induction n using Nat.twoStepInduction with
  | zero => exact congrArg Prod.fst e
  | one => exact congrArg Prod.snd e
  | more n h0 h1 =>
    change wave T w (n+5+2) = -wave T w (n+2)
    rw [advance T w (n+5), advance T w n, h1, h0, map_neg]
    abel

/-- The two consecutive frames return, with no claim of a minimum period. -/
theorem return_state (h : Golden T w) (n : ℕ) :
    state T w (n+10) = state T w n := by
  have go (k : ℕ) : wave T w (k+10) = wave T w k := by
    rw [reverse_wave T w h (k+5), reverse_wave T w h k, neg_neg]
  exact Prod.ext (go n) (go (n+1))

/-- The fourth frame factors through two different quadratic conditions. -/
theorem fourth_frame :
    let r := T (T w) - (T w + w)
    wave T w 4 = T (T r) + T r - r := by
  dsimp only
  simp only [wave, map_add, map_sub]
  abel

/-- A ten-step return forces a zero at the intermediate frame over any
amplitude space in which zero is the only element equal to its own negative. -/
theorem return_zero (noTwo : ∀ v : V, v = -v → v = 0)
    (h : state T w 10 = state T w 0) : wave T w 4 = 0 := by
  change (wave T w 10, wave T w 11) = (w, T w) at h
  obtain ⟨h10, h11⟩ := Prod.mk.inj h
  have h9 : wave T w 9 = 0 := by rw [backward T w 9, h10, h11, sub_self]
  have h8 : wave T w 8 = -w := by rw [backward T w 8, h9, h10, map_zero, zero_sub]
  have h7 : wave T w 7 = -(T w) := by rw [backward T w 7, h8, h9, map_neg, sub_zero]
  have h6 : wave T w 6 = -wave T w 2 := by
    rw [backward T w 6, h7, h8, map_neg, advance T w 0, frame_one T w, frame_zero T w]
    abel
  have h5 : wave T w 5 = -wave T w 3 := by
    rw [backward T w 5, h6, h7, map_neg, advance T w 1, frame_one T w]
    abel
  apply noTwo
  calc
    wave T w 4 = T (wave T w 5) - wave T w 6 := backward T w 4
    _ = -(T (wave T w 3) - wave T w 2) := by rw [h5, h6, map_neg]; abel
    _ = -wave T w 4 := by rw [advance T w 2]

/-- A separate spectral exclusion makes ten-step return a target test. -/
theorem return_iff (noTwo : ∀ v : V, v = -v → v = 0)
    (exclude : ∀ v : V, T (T v) + T v - v = 0 → v = 0) :
    state T w 10 = state T w 0 ↔ Golden T w := by
  constructor
  · intro h
    apply sub_eq_zero.mp
    apply exclude
    exact (fourth_frame T w).symm.trans (return_zero T w noTwo h)
  · intro h
    exact return_state T w h 0

/-- Two symmetric blocks, one with each sign of the linear coefficient. -/
def mixed : ((ℤ × ℤ) × (ℤ × ℤ)) →ₗ[ℤ] ((ℤ × ℤ) × (ℤ × ℤ)) where
  toFun x := ((x.1.2, x.1.1 + x.1.2), (x.2.2, x.2.1 - x.2.2))
  map_add' x y := by
    ext <;> simp only [Prod.fst_add, Prod.snd_add] <;> abel
  map_smul' a x := by
    ext <;> simp [mul_add, mul_sub]

/-- The first return can take ten steps even outside the target. -/
theorem mixed_counterexample :
    let u := ((1,0),(1,0))
    state mixed u 10 = state mixed u 0 ∧
    (∀ n : Fin 9, state mixed u (n.val+1) ≠ state mixed u 0) ∧
    ¬Golden mixed u := by
  unfold Golden
  decide

#print axioms frame_zero
#print axioms frame_one
#print axioms advance
#print axioms root_mode
#print axioms target_mix
#print axioms early_iff
#print axioms backward
#print axioms reverse_iff
#print axioms reverse_wave
#print axioms return_state
#print axioms fourth_frame
#print axioms return_zero
#print axioms return_iff
#print axioms mixed_counterexample

end Platonic.CellWave
