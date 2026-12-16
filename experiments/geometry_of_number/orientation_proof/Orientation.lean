import Foundation.Rung0_Substrate.GeometryOfNumber.ProductFlow
import Mathlib.Algebra.Quaternion

/-!
# Which part of the reset response can see orientation?

These statements concern a snapshot of ordered strengths. They make no
assumption about the history that produced it.
-/

open Foundation.GeometryOfNumber
namespace Platonic.Orientation
noncomputable section

variable {n m : ℕ}

/-- The weighted incidence measurement for one tangent coordinate. -/
def linear (T : Rows n m) (K : Fin m → ℝ) (i j : Fin n) :=
  -∑ e, incidence T e i * (K e * incidence T e j)

/-- A permutation of rows reversing the two operands fixes every entry. -/
theorem linear_reversal (T : Rows n m) (r : Equiv.Perm (Fin m))
    (hr : ∀ e, T (r e) = ((T e).1, (T e).2.2, (T e).2.1))
    (K : Fin m → ℝ) (i j : Fin n) : linear T (K ∘ r) i j = linear T K i j := by
  unfold linear
  congr 1
  refine Eq.trans ?_ (Equiv.sum_comp r (fun e => incidence T e i * (K e * incidence T e j)))
  refine Finset.sum_congr rfl fun e _ => ?_
  simp [incidence, hr, add_comm]

abbrev Weights (n : ℕ) := Fin n → Fin n → ℝ

def turn (a b : Fin n) (h : ℝ) (x : Fin n) : Quaternion ℝ :=
  ⟨if x = a ∨ x = b then Real.cos h else 1,
   if x = a then Real.sin h else 0,
   if x = b then Real.sin h else 0, 0⟩

/-- At an unpulsed site c the tangent projection keeps the k component.
Accumulate the result role and both operand roles over the entire table. -/
def velocity (op : Fin n → Fin n → Fin n) (K : Weights n)
    (q : Fin n → Quaternion ℝ) (c : Fin n) : ℝ :=
  (∑ x, ∑ y, (if op x y = c then K x y else 0) * (q x * q y).imK) +
  (∑ y, K c y * (q (op c y) * star (q y)).imK) +
  (∑ x, K x c * (star (q x) * q (op x c)).imK)

def circulation (K : Weights n) (a b c : Fin n) : ℝ :=
  (K a b - K b a) + (K b c - K c b) + (K c a - K a c)

variable (op : Fin n → Fin n → Fin n) (K : Weights n) (a b c : Fin n) (h : ℝ)

theorem output (W : Weights n) :
    (∑ x, ∑ y, W x y * (turn a b h x * turn a b h y).imK) =
    (W a b - W b a) * Real.sin h ^ 2 := by
  simp [Quaternion.imK_mul, turn, mul_sub, ite_mul, mul_ite, Finset.sum_sub_distrib]
  ring

theorem left (hca : op c a = b) (hcb : op c b = a) (hab : a ≠ b) :
    (∑ y, K c y * (turn a b h (op c y) * star (turn a b h y)).imK) =
    (K c a - K c b) * Real.sin h ^ 2 := by
  have row (y : Fin n) : K c y * (turn a b h (op c y) * star (turn a b h y)).imK =
      (if y = a then K c a * Real.sin h ^ 2 else 0) -
      (if y = b then K c b * Real.sin h ^ 2 else 0) := by
    by_cases ha : y = a
    · subst y
      simp [Quaternion.imK_mul, turn, hca, hab, hab.symm, sq]
    by_cases hb : y = b
    · subst y
      simp [Quaternion.imK_mul, turn, hcb, hab, hab.symm, sq]
    simp [Quaternion.imK_mul, turn, ha, hb]
  simp only [row, Finset.sum_sub_distrib]
  simp [sub_mul]

theorem right (hac : op a c = b) (hbc : op b c = a) (hab : a ≠ b) :
    (∑ x, K x c * (star (turn a b h x) * turn a b h (op x c)).imK) =
    (K b c - K a c) * Real.sin h ^ 2 := by
  have row (y : Fin n) : K y c * (star (turn a b h y) * turn a b h (op y c)).imK =
      (if y = b then K b c * Real.sin h ^ 2 else 0) -
      (if y = a then K a c * Real.sin h ^ 2 else 0) := by
    by_cases ha : y = a
    · subst y
      simp [Quaternion.imK_mul, turn, hac, hab, hab.symm, sq]
    by_cases hb : y = b
    · subst y
      simp [Quaternion.imK_mul, turn, hbc, hab, hab.symm, sq]
    simp [Quaternion.imK_mul, turn, ha, hb]
  simp only [row, Finset.sum_sub_distrib]
  simp [sub_mul]

#print axioms linear_reversal
#print axioms output
#print axioms left
#print axioms right

/-- A closed triangle in a commutative table determines the transverse read. -/
theorem triangle (hc : ∀ i j, op i j = op j i) (hab : a ≠ b)
    (ab : op a b = c) (bc : op b c = a) (ca : op c a = b) :
    velocity op K (turn a b h) c = circulation K a b c * Real.sin h ^ 2 := by
  have ba : op b a = c := (hc b a).trans ab
  unfold velocity
  rw [output a b h (fun x y => if op x y = c then K x y else 0),
    left op K a b c h ca ((hc c b).trans bc) hab,
    right op K a b c h ((hc a c).trans ca) bc hab]
  simp only [ab, ba, if_true, circulation]
  ring

def reverse (K : Weights n) : Weights n := fun i j => K j i

def average (K : Weights n) : Weights n := fun i j => (K i j + K j i) / 2

theorem opposite : circulation (reverse K) a b c = -circulation K a b c := by
  unfold circulation reverse
  ring

theorem averaged : circulation (average K) a b c = 0 := by
  unfold circulation average
  ring

#print axioms triangle
#print axioms opposite
#print axioms averaged

end
end Platonic.Orientation
