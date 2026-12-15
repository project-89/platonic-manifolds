import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
# M3D-04 · Sensitivity of a scalar readout

PROVEN (Lean 4) for exact real weights on the same finite set of reference
rows with the same labels. Give unused rows weight zero. Normalization
suffices for centering. For nonnegative normalized weights the half ℓ¹
distance is total variation. These results leave weight construction,
floating-point error and the effect on held-out predictions open.
-/

namespace Molecular3D.Readout

noncomputable section

variable {ι : Type*} [Fintype ι]

def prediction (w label : ι → ℝ) : ℝ := ∑ i, w i * label i

def totalVariation (u v : ι → ℝ) : ℝ := (∑ i, |u i - v i|) / 2

/-- With unit mass on both sides, any common label offset cancels. -/
theorem prediction_sub_centered (u v label : ι → ℝ) (center : ℝ)
    (hu : ∑ i, u i = 1) (hv : ∑ i, v i = 1) :
    prediction u label - prediction v label =
      ∑ i, (u i - v i) * (label i - center) := by
  simp only [prediction, mul_sub, sub_mul, Finset.sum_sub_distrib, ← Finset.sum_mul, hu, hv]
  ring

/-- Any upstream difference is invisible when all reference weights agree. -/
theorem prediction_eq_of_weights_eq (u v label : ι → ℝ) (same : ∀ i, u i = v i) :
    prediction u label = prediction v label := by
  rw [funext same]

/-- Center at the midpoint to bound movement by label range times total variation. -/
theorem prediction_gap_le_range_mul_tv (u v label : ι → ℝ) (lo hi : ℝ)
    (hu : ∑ i, u i = 1) (hv : ∑ i, v i = 1)
    (bounds : ∀ i, lo ≤ label i ∧ label i ≤ hi) :
    |prediction u label - prediction v label| ≤ (hi - lo) * totalVariation u v := by
  rw [prediction_sub_centered u v label ((lo + hi) / 2) hu hv]
  calc
    _ ≤ ∑ i, |(u i - v i) * (label i - (lo + hi) / 2)| :=
      Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ i, |u i - v i| * ((hi - lo) / 2) := by
      refine Finset.sum_le_sum fun i _ => ?_
      rw [abs_mul]
      apply mul_le_mul_of_nonneg_left _ (abs_nonneg _)
      exact abs_le.mpr ⟨by linarith [(bounds i).1], by linarith [(bounds i).2]⟩
    _ = (hi - lo) * totalVariation u v := by
      rw [← Finset.sum_mul, totalVariation]
      ring

/-- Smooth minus hard squared error when the hard vote is p and the smooth vote is p + d. -/
theorem squared_error_change (p d y : ℝ) :
    (p + d - y) ^ 2 - (p - y) ^ 2 = d ^ 2 - 2 * d * (y - p) := by
  ring

/-- Movement improves squared error exactly when alignment with the residual pays for it. -/
theorem squared_error_improves_iff (p d y : ℝ) :
    (p + d - y) ^ 2 < (p - y) ^ 2 ↔ d ^ 2 < 2 * d * (y - p) := by
  rw [← sub_neg, squared_error_change, sub_neg]

end

#print axioms prediction_sub_centered
#print axioms prediction_eq_of_weights_eq
#print axioms prediction_gap_le_range_mul_tv
#print axioms squared_error_change
#print axioms squared_error_improves_iff

end Molecular3D.Readout
