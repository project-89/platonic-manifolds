import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring

/-!
# Mirror transport on a graph with an involution

This file uses ordered sums. The common magnitude of the two transported
channels is factored out. No graph spectrum or convergence is assumed in
the lift; a separate spectral inequality enters the final bound.
-/

open scoped InnerProductSpace

namespace Platonic.CellMirror

variable {ι E : Type*} [Fintype ι] [NormedAddCommGroup E] [InnerProductSpace ℝ E]

noncomputable def align (A : ι → ι → ℝ) (q : ι → E) : ℝ :=
  ∑ i, ∑ j, A i j * ⟪q i, q j⟫_ℝ

noncomputable def power (q : ι → E) : ℝ := ∑ i, ‖q i‖ ^ 2

noncomputable def diffPart (P : Equiv.Perm ι) (q : ι → E) (i : ι) : E :=
  (1/2 : ℝ) • (q i - q (P i))

noncomputable def samePart (P : Equiv.Perm ι) (q : ι → E) (i : ι) : E :=
  (1/2 : ℝ) • (q i + q (P i))

noncomputable def signed (A : ι → ι → ℝ) (P : Equiv.Perm ι) (i j : ι) : ℝ :=
  A i j - A i (P j)

variable (A : ι → ι → ℝ) (P : Equiv.Perm ι) (q : ι → E)

theorem sum_diff : (∑ i, diffPart P q i) = 0 := by
  simp only [diffPart, ← Finset.smul_sum, Finset.sum_sub_distrib, Equiv.sum_comp P q,
    sub_self, smul_zero]

theorem sum_same : (∑ i, samePart P q i) = ∑ i, q i := by
  simp only [samePart, ← Finset.smul_sum, Finset.sum_add_distrib, Equiv.sum_comp P q]
  rw [← two_smul ℝ, smul_smul]
  norm_num

theorem power_split : power (samePart P q) + power (diffPart P q) = power q := by
  have h (i : ι) : ‖samePart P q i‖ ^ 2 + ‖diffPart P q i‖ ^ 2 =
      (‖q i‖ ^ 2 + ‖q (P i)‖ ^ 2) / 2 := by
    simp only [samePart, diffPart, norm_smul, Real.norm_eq_abs, abs_of_pos (by norm_num :
      (0 : ℝ) < 1/2), mul_pow]
    linarith [parallelogram_law_with_norm ℝ (q i) (q (P i))]
  unfold power
  rw [← Finset.sum_add_distrib]
  simp_rw [h, ← Finset.sum_div, Finset.sum_add_distrib]
  rw [Equiv.sum_comp P (fun i => ‖q i‖ ^ 2)]
  ring

/-- Positive transport at j with an equally strong negative transport at P j. -/
theorem signed_as_bonds (hp : Function.Involutive P) :
    align (signed A P) q = ∑ i, ∑ j, A i j * ⟪q i, q j - q (P j)⟫_ℝ := by
  unfold align
  refine Fintype.sum_congr _ _ fun i => ?_
  simp only [signed, sub_mul, inner_sub_right, mul_sub, Finset.sum_sub_distrib]
  have h := Equiv.sum_comp P (fun j => A i j * ⟪q i, q (P j)⟫_ℝ)
  have pinv (j : ι) : P (P j) = j := hp j
  simp only [pinv] at h
  rw [h]

/-- The transported score sees exactly twice the original score on the odd component. -/
theorem signed_lift (hp : Function.Involutive P) (ha : ∀ i j, A (P i) (P j) = A i j) :
    align (signed A P) q = 2 * align A (diffPart P q) := by
  let f (i j : ι) : ℝ := A i j * ⟪q i, q j - q (P j)⟫_ℝ
  have reindex : (∑ i, ∑ j, f (P i) (P j)) = ∑ i, ∑ j, f i j := by
    simp_rw [Equiv.sum_comp P (f (P _))]
    exact Equiv.sum_comp P (fun i => ∑ j, f i j)
  have pair (i j : ι) : f i j + f (P i) (P j) =
      4 * (A i j * ⟪diffPart P q i, diffPart P q j⟫_ℝ) := by
    simp only [f, ha, hp j, diffPart, real_inner_smul_left, real_inner_smul_right,
      inner_sub_left, inner_sub_right]
    ring
  have h : (∑ i, ∑ j, f i j) + (∑ i, ∑ j, f (P i) (P j)) =
      4 * align A (diffPart P q) := by
    simp only [align, ← Finset.sum_add_distrib, Finset.mul_sum, pair]
  rw [reindex] at h
  rw [signed_as_bonds A P q hp]
  change (∑ i, ∑ j, f i j) = _
  linarith

theorem align_split (ha : ∀ i j, A (P i) (P j) = A i j) :
    align A q = align A (samePart P q) + align A (diffPart P q) := by
  let f (i j : ι) : ℝ := A i j * ⟪q i, q j⟫_ℝ
  have reindex : (∑ i, ∑ j, f (P i) (P j)) = ∑ i, ∑ j, f i j := by
    simp_rw [Equiv.sum_comp P (f (P _))]
    exact Equiv.sum_comp P (fun i => ∑ j, f i j)
  have pair (i j : ι) : f i j + f (P i) (P j) =
      2 * (A i j * ⟪samePart P q i, samePart P q j⟫_ℝ +
           A i j * ⟪diffPart P q i, diffPart P q j⟫_ℝ) := by
    simp only [f, ha, diffPart, samePart, real_inner_smul_left, real_inner_smul_right,
      inner_add_left, inner_add_right, inner_sub_left, inner_sub_right]
    ring
  have h : (∑ i, ∑ j, f i j) + (∑ i, ∑ j, f (P i) (P j)) =
      2 * (align A (samePart P q) + align A (diffPart P q)) := by
    simp only [align, ← Finset.sum_add_distrib, Finset.mul_sum, pair]
  rw [reindex] at h
  change (∑ i, ∑ j, f i j) = _
  linarith

variable [Nonempty ι]

/-- Mean-square decomposition for any finite field. -/
theorem mean_split :
    power q = power (fun i => q i - (Fintype.card ι : ℝ)⁻¹ • ∑ j, q j)
      + ‖∑ i, q i‖ ^ 2 / Fintype.card ι := by
  have hn : (Fintype.card ι : ℝ) ≠ 0 := by exact_mod_cast Fintype.card_ne_zero
  simp only [power, norm_sub_sq_real, Finset.sum_add_distrib, Finset.sum_sub_distrib,
    ← Finset.mul_sum, ← sum_inner, Finset.sum_const, nsmul_eq_mul, Finset.card_univ,
    real_inner_smul_right, real_inner_self_eq_norm_sq, norm_smul, Real.norm_eq_abs,
    mul_pow, sq_abs]
  field_simp
  ring

noncomputable def fluctuation (P : Equiv.Perm ι) (q : ι → E) (i : ι) : E :=
  samePart P q i - (Fintype.card ι : ℝ)⁻¹ • ∑ j, q j

/-- At every field the difference from the ceiling splits into an odd-sector
deficit, the mean penalty, and residual nonuniform even power. -/
theorem deficit_split (hp : Function.Involutive P) (ha : ∀ i j, A (P i) (P j) = A i j)
    (r : ℝ) :
    r * power q - align (signed A P) q / 2 =
      (r * power (diffPart P q) - align A (diffPart P q)) +
        r * (‖∑ i, q i‖ ^ 2 / Fintype.card ι) +
        r * power (fluctuation P q) := by
  have h := mean_split (samePart P q)
  rw [sum_same P q] at h
  rw [signed_lift A P q hp ha, ← power_split P q, h]
  unfold fluctuation
  ring

/-- A spectral bound on zero-mean fields now forces at least the mean charge. -/
theorem mean_bound (hp : Function.Involutive P) (ha : ∀ i j, A (P i) (P j) = A i j)
    (r : ℝ) (hr : 0 ≤ r)
    (bound : ∀ z : ι → E, (∑ i, z i) = 0 → align A z ≤ r * power z) :
    r * (‖∑ i, q i‖ ^ 2 / Fintype.card ι) ≤ r * power q - align (signed A P) q / 2 := by
  have h : 0 ≤ power (fluctuation P q) := Finset.sum_nonneg fun _ _ => sq_nonneg _
  rw [deficit_split A P q hp ha r]
  linarith [bound (diffPart P q) (sum_diff P q), mul_nonneg hr h]

/-- Removing the average on a graph with equal row and column sums. -/
theorem regular_center (d : ℝ) (row : ∀ i, ∑ j, A i j = d) (col : ∀ j, ∑ i, A i j = d) :
    align A q =
      d * (‖∑ i, q i‖ ^ 2 / Fintype.card ι) +
      align A (fun i => q i - (Fintype.card ι : ℝ)⁻¹ • ∑ j, q j) := by
  let m := (Fintype.card ι : ℝ)⁻¹ • ∑ j, q j
  have hn : (Fintype.card ι : ℝ) ≠ 0 := by exact_mod_cast Fintype.card_ne_zero
  have left (f : ι → ℝ) : (∑ i, ∑ j, A i j * f i) = d * ∑ i, f i := by
    simp_rw [← Finset.sum_mul, row]
    rw [Finset.mul_sum]
  have right (f : ι → ℝ) : (∑ i, ∑ j, A i j * f j) = d * ∑ j, f j := by
    rw [Finset.sum_comm]
    simp_rw [← Finset.sum_mul, col]
    rw [Finset.mul_sum]
  simp only [align, inner_sub_left, inner_sub_right, mul_sub, Finset.sum_sub_distrib]
  rw [left (fun i => ⟪q i, m⟫_ℝ), right (fun j => ⟪m, q j⟫_ℝ),
    left (fun _ => ⟪m, m⟫_ℝ)]
  rw [← sum_inner, ← inner_sum, Finset.sum_const, nsmul_eq_mul, Finset.card_univ]
  simp only [m, real_inner_smul_right, real_inner_smul_left, real_inner_self_eq_norm_sq,
    norm_smul, Real.norm_eq_abs, mul_pow, sq_abs]
  field_simp
  ring

/-- Exact difference from ordinary attraction, with a possibly signed remainder. -/
theorem difference (hp : Function.Involutive P) (ha : ∀ i j, A (P i) (P j) = A i j)
    (d : ℝ) (row : ∀ i, ∑ j, A i j = d) (col : ∀ j, ∑ i, A i j = d) :
    align A q - align (signed A P) q / 2 =
      d * (‖∑ i, q i‖ ^ 2 / Fintype.card ι) + align A (fluctuation P q) := by
  have h := regular_center A (samePart P q) d row col
  rw [sum_same P q] at h
  rw [signed_lift A P q hp ha, align_split A P q ha, h]
  unfold fluctuation
  ring

#print axioms align_split
#print axioms regular_center
#print axioms difference
#print axioms sum_diff
#print axioms sum_same
#print axioms power_split
#print axioms signed_as_bonds
#print axioms signed_lift
#print axioms mean_split
#print axioms deficit_split
#print axioms mean_bound

end Platonic.CellMirror
