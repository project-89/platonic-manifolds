import Mathlib.Analysis.Calculus.MeanValue
import Mathlib.Analysis.Calculus.Deriv.Comp
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Tactic.Linarith

/-!
# A conserved difference during a quiet interval

The clock coordinate A has derivative reciprocal to the nonvanishing
scalar rate f at all visited strengths. No existence, regularity or
numerical accuracy theorem for a particular rate is assumed elsewhere.
-/

namespace Platonic.QuietFlow
open Filter
open scoped Topology
noncomputable section

/-- All premises are local to the path. Time derivatives are within I,
so both end times are allowed. -/
def Quiet (I : Set ℝ) (f A K : ℝ → ℝ) : Prop :=
  ∀ t ∈ I, HasDerivWithinAt K (f (K t)) I t ∧ f (K t) ≠ 0 ∧
    HasDerivAt A (1 / f (K t)) (K t)

variable {I : Set ℝ} {f A K J : ℝ → ℝ} {s t : ℝ}

/-- The clock advances at unit speed, including for a negative nonzero rate. -/
theorem unit_speed (h : Quiet I f A K) (ht : t ∈ I) :
    HasDerivWithinAt (A ∘ K) 1 I t := by
  obtain ⟨hK, ne, hA⟩ := h t ht
  simpa only [one_div, inv_mul_cancel₀ ne] using hA.comp_hasDerivWithinAt t hK

theorem clock_offset (interval : Convex ℝ I) (h : Quiet I f A K)
    (hs : s ∈ I) (ht : t ∈ I) : A (K t) - t = A (K s) - s := by
  have dh : ∀ u ∈ I, HasDerivWithinAt (fun v => A (K v) - v) 0 I u := by
    intro u hu
    simpa only [sub_self] using!
      (unit_speed h hu).sub (hasDerivWithinAt_id u I)
  have b := Convex.norm_image_sub_le_of_norm_hasDerivWithin_le
    (f' := fun _ => (0 : ℝ)) dh (C := 0) (fun _ _ => norm_zero.le) interval hs ht
  simpa only [zero_mul, norm_le_zero_iff, sub_eq_zero] using b

theorem translation (interval : Convex ℝ I) (h : Quiet I f A K)
    (hs : s ∈ I) (ht : t ∈ I) : A (K t) = A (K s) + (t-s) := by
  linarith [clock_offset interval h hs ht]

theorem pair_offset (interval : Convex ℝ I) (hK : Quiet I f A K) (hJ : Quiet I f A J)
    (hs : s ∈ I) (ht : t ∈ I) : A (K t) - A (J t) = A (K s) - A (J s) := by
  rw [translation interval hK hs ht, translation interval hJ hs ht, add_sub_add_right_eq_sub]

/-- The same finite index type pairs forward and reverse entries.
For a triangle use three entries in each orientation. -/
theorem balanced (interval : Convex ℝ I) {ι : Type*} [Fintype ι]
    (forward backward : ι → ℝ → ℝ)
    (hp : ∀ i, Quiet I f A (forward i)) (hm : ∀ i, Quiet I f A (backward i))
    (hs : s ∈ I) (ht : t ∈ I) :
    (∑ i, A (forward i t)) - (∑ i, A (backward i t)) =
    (∑ i, A (forward i s)) - (∑ i, A (backward i s)) := by
  rw [← Finset.sum_sub_distrib, ← Finset.sum_sub_distrib]
  exact Finset.sum_congr rfl fun i _ => pair_offset interval (hp i) (hm i) hs ht

#print axioms unit_speed
#print axioms clock_offset
#print axioms translation
#print axioms pair_offset
#print axioms balanced

/-- A differentiable finite-time map has a rate-ratio derivative if
the translation identity holds for every nearby initial value. -/
theorem sensitivity {P : ℝ → ℝ} {x τ : ℝ}
    (dP : DifferentiableAt ℝ P x)
    (start : HasDerivAt A (1 / f x) x)
    (finish : HasDerivAt A (1 / f (P x)) (P x)) (ne : f (P x) ≠ 0)
    (law : ∀ᶠ v in 𝓝 x, A (P v) = A v + τ) :
    HasDerivAt P (f (P x) / f x) x := by
  have lhs := finish.comp x dP.hasDerivAt
  have rhs : HasDerivAt (A ∘ P) (1 / f x) x :=
    (start.add_const τ).congr_of_eventuallyEq law
  have h := lhs.unique rhs
  have eq : deriv P x = f (P x) / f x := by
    calc
      deriv P x = f (P x) * (1 / f (P x) * deriv P x) := by
        rw [← mul_assoc, one_div, mul_inv_cancel₀ ne, one_mul]
      _ = f (P x) / f x := by rw [h, mul_one_div]
  exact eq ▸ dP.hasDerivAt

/-- Deduce the translation identity from the time law on a neighborhood
of starts. Differentiability in initial strength is a separate premise. -/
theorem flow_sensitivity (interval : Convex ℝ I) (hs : s ∈ I) (ht : t ∈ I)
    (F : ℝ → ℝ → ℝ) {x : ℝ}
    (paths : ∀ᶠ v in 𝓝 x, F v s = v ∧ Quiet I f A (F v))
    (diff : DifferentiableAt ℝ (fun v => F v t) x) :
    HasDerivAt (fun v => F v t) (f (F x t) / f x) x := by
  obtain ⟨init, hx⟩ := paths.self_of_nhds
  have start := (hx s hs).2.2
  rw [init] at start
  exact sensitivity (τ := t-s) diff start (hx t ht).2.2 (hx t ht).2.1
    (paths.mono fun v hv => by
      rw [translation interval hv.2 hs ht, hv.1])

#print axioms sensitivity
#print axioms flow_sensitivity

end
end Platonic.QuietFlow
