import Mathlib.Data.Real.Basic
import Mathlib.LinearAlgebra.Matrix.DotProduct
import Mathlib.LinearAlgebra.Matrix.ToLin

/-!
# Reading an anonymous factor table through any complete additive basis

Columns of a readout need only span the additive assignments. Its rows
then give the factor counts up to an injective linear transformation.
No statement here assumes the reader is told the dimension or the anchors.
-/

namespace Platonic.AdditiveView
open Matrix
noncomputable section

variable {S R M : Type*} [Fintype S] [Fintype R] [Fintype M] {d : ℕ}

/-- The Gram matrix and the supplied constraints have precisely the same kernel. -/
theorem gram_kernel (B : Matrix R S ℝ) (v : S → ℝ) :
    (Bᵀ * B) *ᵥ v = 0 ↔ B *ᵥ v = 0 := by
  rw [← mulVec_mulVec]
  constructor
  · intro h
    have h' : v ⬝ᵥ (Bᵀ *ᵥ (B *ᵥ v)) = 0 := by rw [h, dotProduct_zero]
    rw [dotProduct_mulVec, vecMul_transpose, dotProduct_self_eq_zero] at h'
    exact h'
  · intro h
    rw [h, mulVec_zero]

/-- Express a count vector as a combination of the observed primitive rows.
The map is a proof witness, not an input to the observer. -/
def mix (P : Matrix S M ℝ) (g : Fin d → S) : (Fin d → ℝ) →ₗ[ℝ] (M → ℝ) where
  toFun x j := ∑ i, x i * P (g i) j
  map_add' x y := by
    funext j
    simp [add_mul, Finset.sum_add_distrib]
  map_smul' a x := by
    funext j
    simp [Finset.mul_sum, mul_assoc]

omit [Fintype S] in
theorem pairing (P : Matrix S M ℝ) (g : Fin d → S) (x : Fin d → ℝ) (u : M → ℝ) :
    mix P g x ⬝ᵥ u = ∑ i, x i * (P *ᵥ u) (g i) := by
  change (∑ j, (∑ i, x i * P (g i) j) * u j) = _
  simp only [Finset.sum_mul, mulVec, dotProduct, Finset.mul_sum, mul_assoc]
  rw [Finset.sum_comm]

omit [Fintype R] in
/-- Equal spans suffice, including a rectangular or redundant readout. -/
theorem representation (B : Matrix R S ℝ) (X : Matrix S (Fin d) ℝ)
    (P : Matrix S M ℝ) (g : Fin d → S)
    (axes : ∀ i j, X (g i) j = if j = i then 1 else 0)
    (counts : ∀ v : S → ℝ, B *ᵥ v = 0 ↔ ∃ t, X *ᵥ t = v)
    (view : ∀ v : S → ℝ, B *ᵥ v = 0 ↔ ∃ u, P *ᵥ u = v) :
    Function.Injective (mix P g) ∧ ∀ s, mix P g (X s) = P s := by
  classical
  have at_axis (i : Fin d) (t : Fin d → ℝ) : (X *ᵥ t) (g i) = t i := by
    simp [mulVec, dotProduct, axes]
  constructor
  · intro x y h
    funext j
    let t : Fin d → ℝ := fun i => if i = j then 1 else 0
    obtain ⟨u, hu⟩ := (view (X *ᵥ t)).mp ((counts _).mpr ⟨t, rfl⟩)
    have h' := congrArg (fun z => z ⬝ᵥ u) h
    simp only [pairing, hu, at_axis] at h'
    simpa [t] using h'
  · intro s
    apply dotProduct_eq
    intro u
    obtain ⟨t, ht⟩ := (counts (P *ᵥ u)).mp ((view _).mpr ⟨u, rfl⟩)
    change mix P g (X s) ⬝ᵥ u = (P *ᵥ u) s
    rw [pairing, ← ht]
    simp only [at_axis]
    rfl

#print axioms gram_kernel
#print axioms pairing
#print axioms representation

end
end Platonic.AdditiveView
