import Mathlib.Analysis.Normed.Module.FiniteDimension
import Mathlib.Data.Nat.PrimeFin
import Mathlib.Topology.MetricSpace.Cauchy
import Mathlib.Topology.Sequences

namespace GeometryOfNumber

/-- On an infinite label set in a proper metric space, a uniform bound on the
spread of all off-diagonal distances bounds each distance itself. -/
theorem distance_le_spread {ι X : Type*} [Infinite ι] [MetricSpace X] [ProperSpace X]
    (x : ι → X) {ε : ℝ} (hε : 0 ≤ ε)
    (h : ∀ i j k l : ι, i ≠ j → k ≠ l → dist (x i) (x j) ≤ dist (x k) (x l) + ε)
    (a b : ι) : dist (x a) (x b) ≤ ε := by
  by_cases hab : a = b
  · simpa [hab] using hε
  by_contra! hlarge
  let e := Infinite.natEmbedding ι
  have hb : ∀ n, (x ∘ e) n ∈ Metric.closedBall (x a) (dist (x a) (x b) + ε) := by
    intro n
    rw [Metric.mem_closedBall, Function.comp_apply]
    by_cases he : e n = a
    · rw [he, dist_self]
      exact add_nonneg dist_nonneg hε
    exact h _ _ _ _ he hab
  obtain ⟨_, _, φ, hφ, hlim⟩ := (isCompact_closedBall _ _).tendsto_subseq hb
  obtain ⟨N, hN⟩ := Metric.cauchySeq_iff'.mp hlim.cauchySeq
    (dist (x a) (x b) - ε) (sub_pos.mpr hlarge)
  have hclose := hN (N+1) (Nat.le_succ N)
  have hne : e (φ (N+1)) ≠ e (φ N) := e.injective.ne (hφ (Nat.lt_succ_self N)).ne'
  exact (not_lt_of_ge (h a b _ _ hab hne)) (lt_sub_iff_add_lt.mp hclose)

/-- Equal off-diagonal distances across the primes force a constant map
in every finite-dimensional real normed space, including Euclidean space. -/
theorem equal_prime_distances_collapse {E : Type*} [NormedAddCommGroup E]
    [NormedSpace ℝ E] [FiniteDimensional ℝ E] (x : Nat.Primes → E)
    (h : ∀ p q r s : Nat.Primes, p ≠ q → r ≠ s → dist (x p) (x q) = dist (x r) (x s))
    (p q : Nat.Primes) : x p = x q := by
  apply dist_eq_zero.mp
  apply le_antisymm _ dist_nonneg
  exact distance_le_spread x le_rfl
    (fun i j k l hij hkl => by rw [h i j k l hij hkl, add_zero]) p q

end GeometryOfNumber
