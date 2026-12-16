import Mathlib.Data.Matrix.Mul
import Mathlib.Data.Real.Basic

open Matrix

namespace Molecular2D

variable {I M T : Type*} [Fintype I] [Fintype M] [Fintype T]

/-- A route combines a fitted row-vector map with a fixed text direction.
The weights can encode the arithmetic mean over any nonempty family. -/
noncomputable def contrastDirection (w : I → ℝ) (A : I → Matrix M T ℝ) (c : I → T → ℝ) :
    M → ℝ := ∑ i, w i • (A i *ᵥ c i)

noncomputable def contrastReadout (w : I → ℝ) (A : I → Matrix M T ℝ) (c : I → T → ℝ)
    (x : M → ℝ) : ℝ := ∑ i, w i * ((x ᵥ* A i) ⬝ᵥ c i)

/-- All fixed routes together read one direction in the molecular chart. -/
theorem contrast_pullback (w : I → ℝ) (A : I → Matrix M T ℝ) (c : I → T → ℝ)
    (x : M → ℝ) : contrastReadout w A c x = x ⬝ᵥ contrastDirection w A c := by
  simp only [contrastReadout, contrastDirection, dotProduct_sum, dotProduct_smul,
    dotProduct_mulVec, smul_eq_mul]

/-- A positive rescaling of another direction, plus any residual orthogonal
to the tested difference, gives exactly the rescaled pair margin. -/
theorem contrast_margin (w : I → ℝ) (A : I → Matrix M T ℝ) (c : I → T → ℝ)
    (x y d r : M → ℝ) (a : ℝ)
    (hdir : contrastDirection w A c = a • d + r) (hperp : (x - y) ⬝ᵥ r = 0) :
    contrastReadout w A c x - contrastReadout w A c y = a * (x ⬝ᵥ d - y ⬝ᵥ d) := by
  rw [contrast_pullback, contrast_pullback, ← sub_dotProduct, hdir, dotProduct_add,
    hperp, add_zero, dotProduct_smul, smul_eq_mul, sub_dotProduct]

/-- A positive scale preserves strict comparisons. Reversing the pair covers
the opposite ordering, while zero margins follow from the preceding identity. -/
theorem contrast_order (w : I → ℝ) (A : I → Matrix M T ℝ) (c : I → T → ℝ)
    (x y d r : M → ℝ) {a : ℝ} (ha : 0 < a)
    (hdir : contrastDirection w A c = a • d + r) (hperp : (x - y) ⬝ᵥ r = 0) :
    contrastReadout w A c y < contrastReadout w A c x ↔ y ⬝ᵥ d < x ⬝ᵥ d := by
  rw [← sub_pos, contrast_margin w A c x y d r a hdir hperp,
    mul_pos_iff_of_pos_left ha, sub_pos]

end Molecular2D
