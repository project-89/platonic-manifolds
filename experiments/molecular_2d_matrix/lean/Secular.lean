import Mathlib.Data.Real.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Tactic.Ring

/- Work in an orthonormal eigenbasis with fixed diagonal e and field b. -/
namespace Molecular2D

variable {n : ℕ}

noncomputable def sphereEnergy (e b z : Fin n → ℝ) : ℝ :=
  ∑ i, (-(b i * z i) + e i * z i ^ 2 / 2)

/-- A multiplier satisfying the exact stationarity equations gives the
energy gap on the sphere, including at singular shifted eigenvalues. -/
theorem secular_energy_gap (e b q x : Fin n → ℝ) (μ : ℝ)
    (stationary : ∀ i, (e i + μ) * q i = b i)
    (hq : ∑ i, q i ^ 2 = 1) (hx : ∑ i, x i ^ 2 = 1) :
    sphereEnergy e b x - sphereEnergy e b q =
      ∑ i, (e i + μ) * (x i - q i) ^ 2 / 2 := by
  unfold sphereEnergy
  rw [← Finset.sum_sub_distrib]
  calc
    _ = ∑ i, ((e i + μ) * (x i - q i) ^ 2 / 2 +
          μ / 2 * (q i ^ 2 - x i ^ 2)) := by
      refine Finset.sum_congr rfl ?_
      intro i _
      rw [← stationary i]
      ring
    _ = _ := by
      rw [Finset.sum_add_distrib, ← Finset.mul_sum, Finset.sum_sub_distrib, hq, hx]
      ring

/-- A nonnegative shifted spectrum therefore certifies a global minimum
of the fixed single-row objective over the unit sphere. -/
theorem secular_energy_minimum (e b q x : Fin n → ℝ) (μ : ℝ)
    (stationary : ∀ i, (e i + μ) * q i = b i)
    (hq : ∑ i, q i ^ 2 = 1) (hx : ∑ i, x i ^ 2 = 1)
    (shift : ∀ i, 0 ≤ e i + μ) :
    sphereEnergy e b q ≤ sphereEnergy e b x := by
  rw [← sub_nonneg, secular_energy_gap e b q x μ stationary hq hx]
  exact Finset.sum_nonneg fun i _ =>
    div_nonneg (mul_nonneg (shift i) (sq_nonneg _)) (by norm_num)

end Molecular2D
