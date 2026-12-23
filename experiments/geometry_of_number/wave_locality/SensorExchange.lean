/-
Post-run descriptive exchange on paired observations.
The statements are finite squared-distance identities. Identification of
a swapped forecast with the twin's stored forecast is a separate design fact.
-/
import Foundation.Rung0_Substrate.CLR

namespace SensorExchange
noncomputable section

variable {ι : Type} [Fintype ι]

def err (x y : ι → ℝ) : ℝ := ∑ i, (x i - y i)^2

/-- Two targets a,b and predictions p,q in matching order. Positive means
the original assignment is better than exchanging the two predictions. -/
def exchange (a b p q : ι → ℝ) : ℝ :=
  err a q + err b p - (err a p + err b q)

theorem exchange_eq (a b p q : ι → ℝ) :
    exchange a b p q = 2 * ∑ i, (a i - b i) * (p i - q i) := by
  unfold exchange err
  rw [← Finset.sum_add_distrib, ← Finset.sum_add_distrib, ← Finset.sum_sub_distrib,
      Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro i _
  ring

/-- The reduction in material-difference loss from predicting no difference
is the exchange term minus the energy of the predicted difference. -/
theorem difference_gain (a b p q : ι → ℝ) :
    err a b - err (a-b) (p-q) = exchange a b p q - err p q := by
  rw [exchange_eq]
  unfold err
  rw [← Finset.sum_sub_distrib, Finset.mul_sum, ← Finset.sum_sub_distrib]
  apply Finset.sum_congr rfl
  intro i _
  simp only [Pi.sub_apply]
  ring

/-- Under identical forcing a deterministic force-only prediction is common. -/
theorem common_prediction (a b p : ι → ℝ) :
    exchange a b p p = 0 ∧ err (a-b) (p-p) = err a b := by
  constructor
  · simp [exchange]
  · simp [err, Pi.sub_apply]

end
end SensorExchange

#print axioms SensorExchange.exchange_eq
#print axioms SensorExchange.difference_gain
#print axioms SensorExchange.common_prediction
