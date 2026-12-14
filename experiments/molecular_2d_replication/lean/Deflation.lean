import Mathlib.Analysis.InnerProductSpace.Basic

namespace Molecular2D
open scoped RealInnerProductSpace

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Remove the component of a centered row along a fixed unit vector. -/
noncomputable def deflateRow (u x : E) : E := x - ⟪x, u⟫ • u

/-- A basis sign change in a fitted component makes no difference. -/
theorem deflateRow_neg (u x : E) : deflateRow (-u) x = deflateRow u x := by
  simp [deflateRow]

/-- The fitted component vanishes on every row, including future rows. -/
theorem deflateRow_orthogonal {u : E} (hu : ‖u‖ = 1) (x : E) :
    ⟪deflateRow u x, u⟫ = 0 := by
  simp [deflateRow, inner_sub_left, real_inner_smul_left, hu]

/-- Coordinates in directions orthogonal to the removed component survive. -/
theorem deflateRow_coordinate {u v : E} (hv : ⟪v, u⟫ = 0) (x : E) :
    ⟪deflateRow u x, v⟫ = ⟪x, v⟫ := by
  rw [deflateRow, inner_sub_left, real_inner_smul_left, real_inner_comm v u, hv]
  simp

/-- The full Gram matrix loses the outer product of the removed coordinates. -/
theorem deflateRow_gram {u : E} (hu : ‖u‖ = 1) (x y : E) :
    ⟪deflateRow u x, deflateRow u y⟫ = ⟪x, y⟫ - ⟪x, u⟫ * ⟪y, u⟫ := by
  rw [deflateRow_coordinate (deflateRow_orthogonal hu y), deflateRow,
      inner_sub_right, real_inner_smul_right, mul_comm]

/-- Differencing two centered and deflated rows cancels their common fit mean. -/
theorem deflateRow_pair (u m x y : E) :
    deflateRow u (x - m) - deflateRow u (y - m) = deflateRow u (x - y) := by
  unfold deflateRow
  rw [sub_sub_sub_comm, sub_sub_sub_cancel_right, ← sub_smul,
      ← inner_sub_left, sub_sub_sub_cancel_right]

/-- Matched-pair Grams lose the outer product of within-pair score differences. -/
theorem deflateRow_pair_gram {u : E} (hu : ‖u‖ = 1) (m x y z w : E) :
    ⟪deflateRow u (x - m) - deflateRow u (y - m),
      deflateRow u (z - m) - deflateRow u (w - m)⟫ =
      ⟪x - y, z - w⟫ - (⟪x, u⟫ - ⟪y, u⟫) * (⟪z, u⟫ - ⟪w, u⟫) := by
  rw [deflateRow_pair, deflateRow_pair, deflateRow_gram hu, inner_sub_left (𝕜 := ℝ) x y u,
      inner_sub_left (𝕜 := ℝ) z w u]

/-- A nonzero-eigenvalue direction whose image is a weighted sum of deflated
fit rows lies in the orthogonal complement of the removed component. -/
theorem deflateRow_fit_axis {ι : Type*} [Fintype ι] {u : E} (hu : ‖u‖ = 1)
    (fit : ι → E) (a : ι → ℝ) {v : E} {t : ℝ} (ht : t ≠ 0)
    (hv : t • v = ∑ i, a i • deflateRow u (fit i)) : ⟪v, u⟫ = 0 := by
  have h := congrArg (fun z : E => ⟪z, u⟫) hv
  simpa only [sum_inner, real_inner_smul_left, deflateRow_orthogonal hu,
    mul_zero, Finset.sum_const_zero, mul_eq_zero, ht, false_or] using h

/-- Once both fitted axes are orthogonal to u, deflating new centered rows
cannot change their two-coordinate Gram. This compares the same axes. -/
theorem deflateRow_two_axis_gram {u : E} (v : Fin 2 → E) (hv : ∀ i, ⟪v i, u⟫ = 0)
    (x y : E) :
    (∑ i, ⟪deflateRow u x, v i⟫ * ⟪deflateRow u y, v i⟫) =
      ∑ i, ⟪x, v i⟫ * ⟪y, v i⟫ := by
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [deflateRow_coordinate (hv i), deflateRow_coordinate (hv i)]

end Molecular2D
