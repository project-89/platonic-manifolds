import Mathlib.GroupTheory.OrderOfElement
import Mathlib.Data.Complex.Basic
import Mathlib.Algebra.Ring.GeomSum

namespace GeometryOfNumber

/-- Repeating one step a prime number of times closes the loop. If the step
is nontrivial, every position before the return is distinct. No commutativity
of the ambient multiplication is needed. -/
theorem prime_cycle_separation {G : Type*} [Monoid G] {p : ℕ} (hp : p.Prime)
    {g : G} (hclose : g ^ p = 1) (hstep : g ≠ 1) :
    orderOf g = p ∧ Function.Injective (fun i : Fin p => g ^ i.val) := by
  letI : Fact p.Prime := ⟨hp⟩
  have ho := orderOf_eq_prime hclose hstep
  refine ⟨ho, ?_⟩
  intro i j hij
  have mem (a : Fin p) : a.val ∈ Set.Iio (orderOf g) := by
    rw [ho]
    exact a.isLt
  exact Fin.ext (pow_injOn_Iio_orderOf (mem i) (mem j) hij)

/-- The complex positions of a nontrivial closed cycle sum to zero.
This cancellation does not require a prime period or distinct positions. -/
theorem closed_phase_sum_zero {n : ℕ} {z : ℂ} (hclose : z ^ n = 1) (hstep : z ≠ 1) :
    ∑ i ∈ Finset.range n, z ^ i = 0 := by
  have h := geom_sum_mul z n
  rw [hclose, sub_self] at h
  exact (mul_eq_zero.mp h).resolve_right (sub_ne_zero.mpr hstep)

end GeometryOfNumber
