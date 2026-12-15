import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
# M3D-06 · From neighborhood drift to loss drift

PROVEN (Lean 4) for exact normalized votes on the same reference rows.
The labels are fixed and bounded. The held-out target may lie outside
their range. For nonnegative weights half the ℓ¹ difference is total
variation. These bounds do not assert convergence or improvement.
-/

namespace Molecular3D.Settling

noncomputable section

variable {ι : Type*} [Fintype ι]

def vote (w label : ι → ℝ) : ℝ := ∑ i, w i * label i

def tv (u v : ι → ℝ) : ℝ := (∑ i, |u i - v i|) / 2

/-- Exact residual factor for two predictions of the same target. -/
theorem loss_gap (p q y : ℝ) :
    |(p - y) ^ 2 - (q - y) ^ 2| = |p - q| * |p + q - 2 * y| := by
  rw [← abs_mul]
  congr 1
  ring

/-- Apply the centered vote argument from Readout.lean to checkpoint weights. -/
theorem loss_gap_le (u v label : ι → ℝ) (lo hi y : ℝ)
    (hu : ∑ i, u i = 1) (hv : ∑ i, v i = 1)
    (bounds : ∀ i, lo ≤ label i ∧ label i ≤ hi) :
    |(vote u label - y) ^ 2 - (vote v label - y) ^ 2| ≤
      (hi - lo) * tv u v * |vote u label + vote v label - 2 * y| := by
  rw [loss_gap]
  apply mul_le_mul_of_nonneg_right _ (abs_nonneg _)
  let m := (lo + hi) / 2
  have centered : vote u label - vote v label = ∑ i, (u i - v i) * (label i - m) := by
    simp only [vote, mul_sub, sub_mul, Finset.sum_sub_distrib, ← Finset.sum_mul, hu, hv]
    ring
  rw [centered]
  calc
    _ ≤ ∑ i, |(u i - v i) * (label i - m)| := Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ i, |u i - v i| * ((hi - lo) / 2) := by
      refine Finset.sum_le_sum fun i _ => ?_
      rw [abs_mul]
      apply mul_le_mul_of_nonneg_left _ (abs_nonneg _)
      unfold m
      exact abs_le.mpr ⟨by linarith [(bounds i).1], by linarith [(bounds i).2]⟩
    _ = (hi - lo) * tv u v := by rw [← Finset.sum_mul, tv]; ring

/-- Accumulate adjacent bounds through any finite sequence of checkpoints. -/
theorem cumulative_loss_gap (w : ℕ → ι → ℝ) (label : ι → ℝ) (lo hi y : ℝ)
    (mass : ∀ j, ∑ i, w j i = 1) (bounds : ∀ i, lo ≤ label i ∧ label i ≤ hi)
    (n : ℕ) :
    |(vote (w n) label - y) ^ 2 - (vote (w 0) label - y) ^ 2| ≤
      ∑ j ∈ Finset.range n, (hi - lo) * tv (w (j+1)) (w j) *
        |vote (w (j+1)) label + vote (w j) label - 2 * y| := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [Finset.sum_range_succ, add_comm (∑ _ ∈ _, _)]
    have step := loss_gap_le (w (n+1)) (w n) label lo hi y (mass _) (mass _) bounds
    exact (abs_sub_le _ _ _).trans (add_le_add step ih)

end

#print axioms loss_gap
#print axioms loss_gap_le
#print axioms cumulative_loss_gap

end Molecular3D.Settling
