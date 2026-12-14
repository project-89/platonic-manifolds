import Mathlib.Analysis.InnerProductSpace.LinearMap
import Mathlib.Tactic.Linarith

namespace Molecular2D
open scoped RealInnerProductSpace
open Finset

variable {E F : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
  [NormedAddCommGroup F] [InnerProductSpace ℝ F] {ι : Type*}

/-- Rotating a held-out panel cannot change its Gram matrix. -/
theorem panel_gram_invariant (Q : E →ₗᵢ[ℝ] F) (x : ι → E) :
    (fun i j => ⟪Q (x i), Q (x j)⟫) = (fun i j => ⟪x i, x j⟫) := by
  funext i j
  exact Q.inner_map_map _ _

/-- Matched squared error measures exactly twice the cosine deficit. -/
theorem paired_cosine_deficit (Q : E →ₗᵢ[ℝ] F) (x : E) (y : F)
    (hx : ‖x‖ = 1) (hy : ‖y‖ = 1) :
    ‖Q x - y‖ ^ 2 = 2 * (1 - ⟪Q x, y⟫) := by
  rw [norm_sub_sq_real, Q.norm_map, hx, hy]
  ring

/-- Squared version of the two-row bound, with separable row costs. -/
theorem pair_squared_gap (Q : E →ₗᵢ[ℝ] F) (x z : E) (y w : F)
    (hz : ‖z‖ = 1) (hy : ‖y‖ = 1) :
    (⟪x, z⟫ - ⟪y, w⟫) ^ 2 ≤ 2 * (‖Q x - y‖ ^ 2 + ‖Q z - w‖ ^ 2) := by
  have h : |⟪x, z⟫ - ⟪y, w⟫| ≤ ‖Q x - y‖ + ‖Q z - w‖ := by
    rw [show ⟪x, z⟫ - ⟪y, w⟫ = ⟪Q x - y, Q z⟫ + ⟪y, Q z - w⟫ by
      rw [inner_sub_left, inner_sub_right, Q.inner_map_map]
      ring]
    refine (abs_add_le _ _).trans ?_
    simpa only [Q.norm_map, hz, hy, mul_one, one_mul] using
      add_le_add (abs_real_inner_le_norm (Q x - y) (Q z))
        (abs_real_inner_le_norm y (Q z - w))
  have hsq := pow_le_pow_left₀ (abs_nonneg _) h 2
  rw [sq_abs] at hsq
  exact hsq.trans (by nlinarith [sq_nonneg (‖Q x - y‖ - ‖Q z - w‖)])

variable [Fintype ι]

/-- A symmetric weighting of ordered pairs induces a degree weighting of
row errors. Zero weights may exclude pairs, including whole families. -/
theorem weighted_panel_gap (Q : E →ₗᵢ[ℝ] F) (x : ι → E) (y : ι → F)
    (hx : ∀ i, ‖x i‖ = 1) (hy : ∀ i, ‖y i‖ = 1)
    (w : ι → ι → ℝ) (hw : ∀ i j, 0 ≤ w i j) (hs : ∀ i j, w i j = w j i) :
    (∑ i, ∑ j, w i j * (⟪x i, x j⟫ - ⟪y i, y j⟫) ^ 2) ≤
      4 * ∑ i, (∑ j, w i j) * ‖Q (x i) - y i‖ ^ 2 := by
  let e := fun i => ‖Q (x i) - y i‖ ^ 2
  have flip : (∑ i, ∑ j, w i j * e j) = ∑ i, ∑ j, w i j * e i := by
    rw [sum_comm]
    exact sum_congr rfl fun i _ => sum_congr rfl fun j _ => by rw [hs j i]
  calc
    _ ≤ ∑ i, ∑ j, (2 * (w i j * e i) + 2 * (w i j * e j)) := by
      refine sum_le_sum fun i _ => sum_le_sum fun j _ => ?_
      refine (mul_le_mul_of_nonneg_left
        (pair_squared_gap Q (x i) (x j) (y i) (y j) (hx j) (hy i)) (hw i j)).trans_eq ?_
      dsimp [e]
      ring
    _ = _ := by
      simp only [sum_add_distrib, ← mul_sum]
      rw [flip]
      simp only [← sum_mul, e]
      ring

/-- Mean squared off-diagonal cosine distortion is at most four times the
mean squared error of any common linear isometry on a panel of unit rows. -/
theorem off_diagonal_panel_gap [DecidableEq ι] (Q : E →ₗᵢ[ℝ] F)
    (x : ι → E) (y : ι → F) (hx : ∀ i, ‖x i‖ = 1) (hy : ∀ i, ‖y i‖ = 1)
    (hn : 1 < Fintype.card ι) :
    (∑ i, ∑ j ∈ univ.erase i, (⟪x i, x j⟫ - ⟪y i, y j⟫) ^ 2) /
      ((Fintype.card ι : ℝ) * ↑(Fintype.card ι - 1)) ≤
    4 * (∑ i, ‖Q (x i) - y i‖ ^ 2) / (Fintype.card ι : ℝ) := by
  have h := weighted_panel_gap Q x y hx hy (fun i j => if i ≠ j then 1 else 0)
    (by intros; split <;> simp) (fun i j => by simp only [ne_comm (a := i)])
  simp only [ite_mul, one_mul, zero_mul, ← sum_filter, filter_ne, sum_const,
    card_erase_of_mem (mem_univ _), card_univ, nsmul_eq_mul, mul_one, ← mul_sum] at h
  have hn' : (0 : ℝ) < Fintype.card ι := Nat.cast_pos.mpr (by omega)
  have hm : (0 : ℝ) < ↑(Fintype.card ι - 1) := Nat.cast_pos.mpr (by omega)
  rw [div_le_div_iff₀ (mul_pos hn' hm) hn']
  exact (mul_le_mul_of_nonneg_right h hn'.le).trans_eq (by ring)

end Molecular2D
