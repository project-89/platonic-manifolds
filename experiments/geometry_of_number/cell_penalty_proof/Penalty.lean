import Foundation.Rung0_Substrate.CliffordMotherPrimitive
import Mathlib.Analysis.Quaternion

/-!
# All-pair opposition and ordinary attraction in the Clifford Mother Primitive

Strengths in the primitive count ordered pairs. Its *negative* energy is
the alignment reward. The choice of transport is explicit.
-/

namespace GeometryOfNumber.CellPenalty

open scoped Quaternion RealInnerProductSpace
open Foundation.Rung0.CliffordMotherPrimitive

/-- The central negative transport is a reciprocal spin rotor. -/
theorem minus_rotor :
    IsSpinRotor (quatToCl03 (-1)) ∧
    CliffordAlgebra.reverse (quatToCl03 (-1)) = quatToCl03 (-1) := by
  constructor
  · exact quatToCl03_isSpinRotor (by simp)
  · rw [reverse_quatToCl03, star_neg, star_one]

theorem ordinary_bond (u v : ℍ) :
    cliffordBond traceCl03 (quatToCl03 1) (quatToCl03 u) (quatToCl03 v) =
      ⟪u, v⟫ := by
  rw [cliffordBond_cl03_eq_quatRe, mul_one, Quaternion.inner_def]
  simp only [Quaternion.re_mul, Quaternion.re_star, Quaternion.imI_star,
    Quaternion.imJ_star, Quaternion.imK_star]
  ring

theorem opposing_bond (u v : ℍ) :
    cliffordBond traceCl03 (quatToCl03 (-1)) (quatToCl03 u) (quatToCl03 v) =
      -⟪u, v⟫ := by
  rw [← ordinary_bond, cliffordBond_cl03_eq_quatRe, cliffordBond_cl03_eq_quatRe,
    mul_neg, neg_mul, Quaternion.re_neg]

variable {n : ℕ}

/-- Alignment only. A maintenance charge depending solely on K cancels in
comparisons at the same K. -/
noncomputable def reward (K : Fin n → Fin n → ℝ) (r : ℍ) (q : Fin n → ℍ) : ℝ :=
  -cliffordMotherEnergy traceCl03 K (fun _ _ => quatToCl03 r)
    (fun i => quatToCl03 (q i))

/-- Opposition on every ordered pair including self links. -/
theorem all_pairs (a : ℝ) (q : Fin n → ℍ) :
    reward (fun _ _ => a) (-1) q = -a * ‖∑ i, q i‖ ^ 2 := by
  simp only [reward, cliffordMotherEnergy, neg_neg, opposing_bond,
    ← real_inner_self_eq_norm_sq, sum_inner, inner_sum, Finset.mul_sum, mul_neg, neg_mul]
  rw [Finset.sum_comm]

/-- No self link. The coefficient applies to each orientation separately. -/
noncomputable def off (a : ℝ) (i j : Fin n) : ℝ := if j = i then 0 else a

theorem off_nonneg (a : ℝ) (ha : 0 ≤ a) (i j : Fin n) :
    0 ≤ off a i j := by
  unfold off
  split <;> simp_all

theorem distinct_pairs (a : ℝ) (q : Fin n → ℍ) (hq : ∀ i, ‖q i‖ = 1) :
    reward (off a) (-1) q = -a * ‖∑ i, q i‖ ^ 2 + n * a := by
  have split : ∀ i j : Fin n, off a i j * -⟪q i, q j⟫ =
      a * -⟪q i, q j⟫ + (if j = i then a else 0) := by
    intro i j
    by_cases h : j = i
    · simp [h, off, hq]
    · simp [off, h]
  rw [← all_pairs]
  simp only [reward, cliffordMotherEnergy, neg_neg, opposing_bond, split, Finset.sum_add_distrib]
  simp

/-- With the lab's scaling the off-diagonal alignment reward minus a
configuration-independent constant is exactly the negative mean square term. -/
theorem penalty (hn : 0 < n) (β D : ℝ) (q : Fin n → ℍ) (hq : ∀ i, ‖q i‖ = 1) :
    reward (off (β * D / (2 * n))) (-1) q - β * D / 2 =
      -(β * n * D / 2) * ‖(n : ℝ)⁻¹ • ∑ i, q i‖ ^ 2 := by
  have h : (0 : ℝ) < (n : ℝ) := by exact_mod_cast hn
  rw [distinct_pairs _ q hq, norm_smul, Real.norm_eq_abs, abs_of_pos (inv_pos.mpr h)]
  field_simp
  ring

/-- Average opposition across distinct pairs is small even under perfect balance. -/
theorem opposed_mean_le (hn : 1 < n) (q : Fin n → ℍ) (hq : ∀ i, ‖q i‖ = 1) :
    reward (off 1) (-1) q / ((n : ℝ) * ((n : ℝ) - 1)) ≤ 1 / ((n : ℝ) - 1) := by
  have h : (1 : ℝ) < (n : ℝ) := by exact_mod_cast hn
  have hm : (0 : ℝ) < (n : ℝ) - 1 := sub_pos.mpr h
  have hp : (0 : ℝ) < (n : ℝ) := zero_lt_one.trans h
  rw [distinct_pairs _ q hq, div_le_div_iff₀ (mul_pos hp hm) hm, one_mul]
  exact mul_le_mul_of_nonneg_right (by linarith [sq_nonneg ‖∑ i, q i‖]) hm.le

#print axioms opposed_mean_le
#print axioms minus_rotor
#print axioms ordinary_bond
#print axioms opposing_bond
#print axioms all_pairs
#print axioms off_nonneg
#print axioms distinct_pairs
#print axioms penalty

end GeometryOfNumber.CellPenalty
