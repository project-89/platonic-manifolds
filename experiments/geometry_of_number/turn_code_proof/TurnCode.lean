import Directional

/-!
# Reading two turns from one scalar

The site is supplied. Development writes set the four template amplitudes.
A tie is a miss. Fresh amplitudes can differ from the templates, and
the observation error can be any real number in a closed interval.
-/

namespace Platonic.TurnCode
open Platonic.Directional
noncomputable section

variable {A B a b e : ℝ}

/-- The first sign refers to the earlier turn. -/
def center (A B : ℝ) (s t : Bool) : ℝ := A * sign s + B * sign t

/-- Strictly closer to this template than to any different pair's template. -/
def nearest (A B : ℝ) (s t : Bool) (y : ℝ) : Prop :=
  ∀ u v, (u ≠ s ∨ v ≠ t) → |y - center A B s t| < |y - center A B u v|

/-- Signed distance to the closest decision boundary for the proposed answer.
A nonpositive result means a tie or a wrong answer, even before adding error. -/
def margin (A : ℝ) (s t : Bool) (y : ℝ) : ℝ :=
  if s then (if t then y - A else min y (A - y))
  else (if t then min (y + A) (-y) else -A - y)

theorem closer_high {x y z : ℝ} (h : z < y) :
    |x - y| < |x - z| ↔ y + z < 2 * x := by
  rw [abs_lt]
  rcases le_total z x with hz | hz
  · rw [abs_of_nonneg (sub_nonneg.mpr hz)]
    constructor
    · rintro ⟨h₁, _⟩
      linarith
    · intro h₁
      constructor <;> linarith
  · rw [abs_of_nonpos (sub_nonpos.mpr hz)]
    constructor
    · rintro ⟨h₁, _⟩
      linarith
    · intro h₁
      linarith

theorem closer_low {x y z : ℝ} (h : y < z) :
    |x - y| < |x - z| ↔ 2 * x < y + z := by
  have h' := closer_high (x := -x) (neg_lt_neg h)
  rw [neg_sub_neg, neg_sub_neg, abs_sub_comm y x, abs_sub_comm z x] at h'
  rw [h']
  constructor <;> intro h₁ <;> linarith

#print axioms closer_high
#print axioms closer_low

/-- With the earlier development amplitude larger, only that amplitude
sets the nonzero decision boundaries. -/
theorem nearest_iff (hA : B < A) (hB : 0 < B) (s t : Bool) (y : ℝ) :
    nearest A B s t y ↔ 0 < margin A s t y := by
  have h₁ : -A + -B < -A + B := by linarith
  have h₂ : -A + B < A + -B := by linarith
  have h₃ : A + -B < A + B := by linarith
  have h₄ := h₁.trans h₂
  have h₅ := h₂.trans h₃
  have h₆ := h₁.trans h₅
  cases s <;> cases t <;>
    simp [nearest, Bool.forall_bool, center, sign, margin,
      closer_high h₁, closer_high h₂, closer_high h₃,
      closer_high h₄, closer_high h₅, closer_high h₆,
      closer_low h₁, closer_low h₂, closer_low h₃,
      closer_low h₄, closer_low h₅, closer_low h₆] <;>
    constructor <;> intro h <;> repeat' first | constructor | linarith

theorem robust_iff (hA : B < A) (hB : 0 < B) (he : 0 ≤ e)
    (s t : Bool) (y : ℝ) :
    (∀ u : ℝ, |u| ≤ e → nearest A B s t (y + u)) ↔ e < margin A s t y := by
  simp_rw [nearest_iff hA hB]
  constructor
  · intro h
    have lo := h (-e) (by rw [abs_neg, abs_of_nonneg he])
    have hi := h e (abs_of_nonneg he).le
    cases s <;> cases t <;> simp [margin] at lo hi ⊢ <;>
      repeat' first | constructor | linarith
  · intro h u hu
    obtain ⟨lo, hi⟩ := abs_le.mp hu
    cases s <;> cases t <;> simp [margin] at h ⊢ <;>
      repeat' first | constructor | linarith

#print axioms nearest_iff
#print axioms robust_iff

/-- Distinct labels with overlapping observation intervals have a common
witness, even if a reader is allowed an arbitrary deterministic rule. -/
theorem midpoint_obstruction {ι : Type*} {i j : ι} (labels : i ≠ j)
    {x y : ℝ} (close : |x-y| ≤ 2*e) (read : ℝ → ι) :
    ¬ ((∀ z, |z-x| ≤ e → read z = i) ∧ (∀ z, |z-y| ≤ e → read z = j)) := by
  rintro ⟨hx, hy⟩
  obtain ⟨lo, hi⟩ := abs_le.mp close
  have l := hx ((x+y)/2) (by rw [abs_le]; constructor <;> linarith)
  have r := hy ((x+y)/2) (by rw [abs_le]; constructor <;> linarith)
  exact labels (l.symm.trans r)

/-- Equal-amplitude opposite turns collide even in a noiseless sum. -/
theorem equal_collision (A : ℝ) (read : ℝ → Bool × Bool) :
    ¬ (∀ s t, read (center A A s t) = (s,t)) := by
  intro h
  have collision : center A A true false = center A A false true := by
    simp [center, sign]
  have h₁ := h true false
  rw [collision, h false true] at h₁
  contradiction

#print axioms midpoint_obstruction
#print axioms equal_collision

/-- The fixed development reader must separate the two opposed histories at
zero and the two aligned histories from their neighbors at ±A. -/
theorem transfer_iff (hA : B < A) (hB : 0 < B) (he : 0 ≤ e) (a b : ℝ) :
    (∀ (s t : Bool) (u : ℝ), |u| ≤ e → nearest A B s t (center a b s t + u)) ↔
      e < min (a - b) (b - |a - A|) := by
  have overlap : e < b - |a - A| ↔ e < a + b - A ∧ e < A - (a - b) := by
    rw [lt_sub_comm, abs_lt]
    constructor <;> intro h <;> constructor <;> linarith
  simp_rw [robust_iff hA hB he]
  rw [lt_min_iff, overlap]
  simp [Bool.forall_bool, center, sign, margin]
  constructor <;> intro h <;> repeat' first | constructor | linarith

/-- In the exact calibrated sum the strict radius is the smaller of
the late amplitude and the gap in amplitudes. -/
theorem matched_iff (hA : B < A) (hB : 0 < B) (he : 0 ≤ e) :
    (∀ (s t : Bool) (u : ℝ), |u| ≤ e → nearest A B s t (center A B s t + u)) ↔
      e < min (A - B) B := by
  simpa using transfer_iff hA hB he A B

/-- An odd snapshot response always admits an exact two-coefficient
description. The coefficients need not be separate solitary responses. -/
theorem mirror_transfer (hA : B < A) (hB : 0 < B) (he : 0 ≤ e)
    (y : Bool → Bool → ℝ) (odd : ∀ s t, y (!s) (!t) = - y s t) :
    (∀ (s t : Bool) (u : ℝ), |u| ≤ e → nearest A B s t (y s t + u)) ↔
      let a := (y true true + y true false)/2
      let b := (y true true - y true false)/2
      e < min (a - b) (b - |a - A|) := by
  let a := (y true true + y true false)/2
  let b := (y true true - y true false)/2
  have h : ∀ s t, y s t = center a b s t := mirror_expansion y odd
  exact (show (∀ (s t : Bool) (u : ℝ), |u| ≤ e → nearest A B s t (y s t + u)) ↔
      e < min (a - b) (b - |a - A|) from by
    simp_rw [h]
    exact transfer_iff hA hB he a b)

#print axioms transfer_iff
#print axioms matched_iff
#print axioms mirror_transfer

end
end Platonic.TurnCode
