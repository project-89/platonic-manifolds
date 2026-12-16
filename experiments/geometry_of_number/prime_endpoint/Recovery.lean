import Foundation.Rung0_Substrate.GeometryOfNumber.Impulse
import AdditiveView
import PrimitiveRays

/-!
# Recovering the unnamed generators at an exact additive endpoint

The observer sees rows of P alone. X and g appear only in the premises
and the answer key. In particular the natural-number premise says how to
distinguish a single copy from higher multiples on the very same ray.
-/

namespace Platonic.Recovery
open Matrix Foundation.GeometryOfNumber Platonic.AdditiveView Platonic.PrimitiveRays

variable {S R M : Type*} [Fintype S] [Fintype R] [Fintype M] {d : ℕ}
    (B : Matrix R S ℝ) (X : Matrix S (Fin d) ℝ) (g : Fin d → S)

/-- The endpoint conditions in Foundation identify the complete additive space. -/
theorem endpoint_span (P : Matrix S S ℝ)
    (hfit : ∀ x, B *ᵥ (P *ᵥ x) = 0)
    (hmove : ∀ x, ∃ y, P *ᵥ x = x - Bᵀ *ᵥ y) (v : S → ℝ) :
    B *ᵥ v = 0 ↔ ∃ u, P *ᵥ u = v := by
  constructor
  · intro hv
    exact ⟨v, additive_impulse_fixed B v (P *ᵥ v) hv (hfit v) (hmove v)⟩
  · rintro ⟨u,rfl⟩
    exact hfit u

omit [Fintype R] in
/-- The same result applies to any basis of that space. -/
theorem recover (P : Matrix S M ℝ)
    (axes : ∀ i, X (g i) = axis i)
    (whole : ∀ s j, ∃ k : ℕ, X s j = (k : ℝ))
    (counts : ∀ v : S → ℝ, B *ᵥ v = 0 ↔ ∃ t, X *ᵥ t = v)
    (view : ∀ v : S → ℝ, B *ᵥ v = 0 ↔ ∃ u, P *ᵥ u = v) (s : S) :
    firstPoint (fun t => P t) (P s) ↔ ∃ i, X s = axis i := by
  obtain ⟨hinj,hrep⟩ := representation B X P g (fun i j => congrFun (axes i) j) counts view
  have rows : (fun t => P t) = mix P g ∘ X := funext (fun t => (hrep t).symm)
  rw [rows, first_iff (mix P g) hinj X whole (fun i => ⟨g i,axes i⟩), ← hrep s]
  simp only [hinj.eq_iff]

/-- Combine the geometric test with Foundation's signed-correction law. -/
theorem endpoint_recovery (P : Matrix S S ℝ)
    (axes : ∀ i, X (g i) = axis i)
    (whole : ∀ s j, ∃ k : ℕ, X s j = (k : ℝ))
    (counts : ∀ v : S → ℝ, B *ᵥ v = 0 ↔ ∃ t, X *ᵥ t = v)
    (hfit : ∀ x, B *ᵥ (P *ᵥ x) = 0)
    (hmove : ∀ x, ∃ y, P *ᵥ x = x - Bᵀ *ᵥ y) (s : S) :
    firstPoint (fun t => P t) (P s) ↔ ∃ i, X s = axis i :=
  recover B X g P axes whole counts (endpoint_span B P hfit hmove) s

#print axioms endpoint_span
#print axioms recover
#print axioms endpoint_recovery
end Platonic.Recovery
