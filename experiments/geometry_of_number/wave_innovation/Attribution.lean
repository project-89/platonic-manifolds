/-
A descriptive split of the change in material contrast error. No sign
assumption, empirical claim or independence between forecasts is needed.
-/
import Foundation.Rung0_Substrate.CLR

namespace Attribution
noncomputable section

variable {ι : Type} [Fintype ι]

def err (x y : ι → ℝ) : ℝ := ∑ i, (x i - y i)^2

/-- For T the target, P the original prediction, U and V the two changes,
split the cross term equally. V includes the minus sign for the twin. -/
def credit (t p u v : ι → ℝ) : ℝ :=
  ∑ i, u i * (2 * (t i - p i) - u i - v i)

theorem two_changes (t p u v : ι → ℝ) :
    err t p - err t (p+u+v) = credit t p u v + credit t p v u := by
  unfold err credit
  rw [← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro i _
  simp only [Pi.add_apply]
  ring

/-- Each term equals the average improvement from making just that
change first or last, evaluated over the same finite samples. -/
theorem average_orders (t p u v : ι → ℝ) :
    2 * credit t p u v =
      (err t p - err t (p+u)) + (err t (p+v) - err t (p+v+u)) := by
  unfold credit err
  rw [Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_sub_distrib,
      ← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro i _
  simp only [Pi.add_apply]
  ring

/-- Component of the prediction along the true signal versus waveform error. -/
theorem projection (t p : ι → ℝ) (a : ℝ)
    (ha : ∑ i, t i * (p i - a * t i) = 0) :
    err t p = (1-a)^2 * (∑ i, (t i)^2) + err p (fun i => a * t i) := by
  have ex : err t p = (1-a)^2 * (∑ i, (t i)^2) +
      err p (fun i => a * t i) -
      2 * (1-a) * (∑ i, t i * (p i - a * t i)) := by
    unfold err
    rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib, ← Finset.sum_sub_distrib]
    apply Finset.sum_congr rfl
    intro i _
    ring
  simpa only [ha, mul_zero, sub_zero] using ex

end
end Attribution

#print axioms Attribution.two_changes
#print axioms Attribution.average_orders
#print axioms Attribution.projection
