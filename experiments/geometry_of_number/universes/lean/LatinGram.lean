import Foundation.Rung0_Substrate.GeometryOfNumber.ProductFlow

/-!
# The signed incidence Gram matrix of a full Latin table

Rows have the upstream order (result, first operand, second operand).
The three roles may name the same symbol within a row.
-/

open Foundation.GeometryOfNumber Matrix

namespace Platonic.LatinGram
noncomputable section

variable {n m : ℕ} {a b : Fin m → Fin n} {T : Rows n m}

/-- Each ordered pair of symbols occurs exactly once in the two roles. -/
def Paired (a b : Fin m → Fin n) : Prop :=
  Function.Bijective fun e => (a e, b e)

/-- All operand pairs occur, and fixing either operand permutes the results. -/
structure FullLatin (T : Rows n m) : Prop where
  ab : Paired (fun e => (T e).2.1) (fun e => (T e).2.2)
  ac : Paired (fun e => (T e).2.1) (fun e => (T e).1)
  bc : Paired (fun e => (T e).2.2) (fun e => (T e).1)

def hit (i j : Fin n) : ℝ := if i = j then 1 else 0

theorem swap (h : Paired a b) : Paired b a :=
  ((Equiv.ofBijective _ h).trans (Equiv.prodComm _ _)).bijective

/-- Distinct roles contribute one to every matrix entry, including the diagonal. -/
theorem cross (h : Paired a b) (i j : Fin n) :
    ∑ e, hit i (a e) * hit j (b e) = 1 := by
  let p := Equiv.ofBijective (fun e => (a e, b e)) h
  refine (p.sum_comp (fun u => hit i u.1 * hit j u.2)).trans ?_
  simp [Fintype.sum_prod_type, hit]

/-- Each symbol occurs n times in a given role. -/
theorem same (h : Paired a b) (i j : Fin n) :
    ∑ e, hit i (a e) * hit j (a e) = (n : ℝ) * hit i j := by
  let p := Equiv.ofBijective (fun e => (a e, b e)) h
  refine (p.sum_comp (fun u => hit i u.1 * hit j u.1)).trans ?_
  simp [Fintype.sum_prod_type, hit, mul_ite]
  split <;> simp_all

/-- BᵀB = 3nI − 2J for the unweighted signed incidence of any full Latin table. -/
theorem gram (h : FullLatin T) :
    (incidence T)ᵀ * incidence T =
      (3 * (n : ℝ)) • (1 : Matrix (Fin n) (Fin n) ℝ) -
      (2 : ℝ) • Matrix.of (fun _ _ => (1 : ℝ)) := by
  ext i j
  rw [Matrix.mul_apply]
  change (∑ e, (hit i (T e).2.1 + hit i (T e).2.2 - hit i (T e).1) *
    (hit j (T e).2.1 + hit j (T e).2.2 - hit j (T e).1)) = _
  simp only [sub_mul, add_mul, mul_sub, mul_add, Finset.sum_sub_distrib,
    Finset.sum_add_distrib]
  rw [same h.ab, same h.bc, same (swap h.ac),
    cross h.ab, cross h.ac, cross h.bc, cross (swap h.ab), cross (swap h.ac),
    cross (swap h.bc)]
  simp only [Matrix.sub_apply, Matrix.smul_apply, Matrix.one_apply, Matrix.of_apply,
    smul_eq_mul, hit]
  ring

/-- The action depends on the input vector and the alphabet size alone. -/
theorem action (h : FullLatin T) (x : Fin n → ℝ) (i : Fin n) :
    ((incidence T)ᵀ *ᵥ (incidence T *ᵥ x)) i =
      3 * (n : ℝ) * x i - 2 * ∑ j, x j := by
  rw [mulVec_mulVec, gram h, sub_mulVec, smul_mulVec, smul_mulVec, one_mulVec]
  simp [mulVec, dotProduct]

/-- Any observable of this Gram matrix agrees across full Latin tables of equal order. -/
theorem indistinguishable {k : ℕ} {U : Rows n k} {α : Type*}
    (h : FullLatin T) (g : FullLatin U) (read : Matrix (Fin n) (Fin n) ℝ → α) :
    read ((incidence T)ᵀ * incidence T) = read ((incidence U)ᵀ * incidence U) := by
  rw [gram h, gram g]

#print axioms swap
#print axioms cross
#print axioms same
#print axioms gram
#print axioms action
#print axioms indistinguishable

end
end Platonic.LatinGram
