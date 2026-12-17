import Mathlib.Data.Real.Basic
import Mathlib.Tactic.LinearCombination
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! One real coordinate on a pentagon. Only the closing link reverses sign. -/
namespace Platonic.CellCycle

noncomputable def power (a b c d e : ℝ) := a^2 + b^2 + c^2 + d^2 + e^2
noncomputable def alignment (a b c d e : ℝ) := a*b + b*c + c*d + d*e - e*a
noncomputable def alt (a b c d e : ℝ) := a-b+c-d+e
noncomputable def residual (h a b c d e : ℝ) :=
  power (b-e-h*a) (a+c-h*b) (b+d-h*c) (c+e-h*d) (d-a-h*e)

variable (a b c d e : ℝ)

theorem alternating_bound :
    (alt a b c d e)^2 ≤ 5 * power a b c d e := by
  let t := alt a b c d e
  have h : 0 ≤ power (5*a-t) (-5*b-t) (5*c-t) (-5*d-t) (5*e-t) := by
    unfold power
    exact add_nonneg (add_nonneg (add_nonneg (add_nonneg (sq_nonneg _) (sq_nonneg _))
      (sq_nonneg _)) (sq_nonneg _)) (sq_nonneg _)
  dsimp [t, alt, power] at h ⊢
  linarith only [h]

theorem alternating_residual (h : ℝ) :
    alt (b-e-h*a) (a+c-h*b) (b+d-h*c) (c+e-h*d) (d-a-h*e) =
    -(h+2) * alt a b c d e := by
  unfold alt
  ring

variable {h : ℝ}

theorem deficit_identity (hh : h^2 = h+1) :
    residual h a b c d e - (alt a b c d e)^2 =
    (2*h-1) * (h * power a b c d e - 2 * alignment a b c d e) := by
  unfold residual power alt alignment
  linear_combination -(a^2+b^2+c^2+d^2+e^2) * hh

theorem residual_bound (hh : h^2 = h+1) :
    (h+1) * (alt a b c d e)^2 ≤ residual h a b c d e := by
  have p := alternating_bound (b-e-h*a) (a+c-h*b) (b+d-h*c) (c+e-h*d) (d-a-h*e)
  rw [alternating_residual, mul_pow, neg_sq, show (h+2)^2 = 5 * (h+1) by
    linear_combination hh] at p
  unfold residual
  linarith only [p]

theorem signed_bound (hh : h^2 = h+1) (hp : 1 < h) :
    2 * alignment a b c d e ≤ h * power a b c d e := by
  have p := residual_bound a b c d e hh
  have z := mul_nonneg (show 0 ≤ h by linarith) (sq_nonneg (alt a b c d e))
  have s : 0 ≤ residual h a b c d e - (alt a b c d e)^2 := by linarith only [p,z]
  rw [deficit_identity a b c d e hh] at s
  exact sub_nonneg.mp (nonneg_of_mul_nonneg_right s (show 0 < 2*h-1 by linarith))

theorem equality_iff (hh : h^2 = h+1) (hp : 1 < h) :
    2 * alignment a b c d e = h * power a b c d e ↔ residual h a b c d e = 0 := by
  have p := residual_bound a b c d e hh
  have s := deficit_identity a b c d e hh
  constructor
  · intro he
    rw [he, sub_self, mul_zero] at s
    have z : (alt a b c d e)^2 = 0 := by
      by_contra hz
      have aux := mul_pos (show 0 < h by linarith)
        (lt_of_le_of_ne (sq_nonneg (alt a b c d e)) (Ne.symm hz))
      linarith only [aux,p,s]
    linarith only [s,z]
  · intro he
    have z := mul_nonneg (show 0 ≤ h by linarith) (sq_nonneg (alt a b c d e))
    have ht : (alt a b c d e)^2 = 0 := by
      linarith only [z,p,he,sq_nonneg (alt a b c d e)]
    rw [he,ht,sub_zero] at s
    exact (sub_eq_zero.mp ((mul_eq_zero.mp s.symm).resolve_left (by linarith))).symm

#print axioms alternating_bound
#print axioms alternating_residual
#print axioms deficit_identity
#print axioms residual_bound
#print axioms signed_bound
#print axioms equality_iff
end Platonic.CellCycle
