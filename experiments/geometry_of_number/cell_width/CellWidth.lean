import Mathlib.Data.Real.Basic
import Mathlib.Data.Matrix.ColumnRowPartitioned
import Mathlib.LinearAlgebra.Matrix.DotProduct
import Mathlib.LinearAlgebra.Matrix.Rank

/-!
# Output width under exact branch Gram constraints

The scalar diagonal blocks and vanishing cross block are hypotheses.
Their derivation from a particular graph is a separate finite calculation.
-/

namespace Platonic.CellWidth
open Matrix

variable {d : ℕ} {B C : Matrix (Fin 4) (Fin d) ℝ} {m n : ℝ}

/-- Stack the two blocks of rows. Orthogonality gives a block diagonal Gram. -/
theorem joint_gram (hb : B * Bᵀ = m • (1 : Matrix (Fin 4) (Fin 4) ℝ))
    (hc : C * Cᵀ = n • (1 : Matrix (Fin 4) (Fin 4) ℝ)) (hbc : B * Cᵀ = 0) :
    fromRows B C * (fromRows B C)ᵀ = fromBlocks (m • 1) 0 0 (n • 1) := by
  have hcb : C * Bᵀ = 0 := by simpa using congrArg Matrix.transpose hbc
  rw [transpose_fromRows, fromRows_mul_fromCols, hb, hc, hbc, hcb]

/-- With both branches present the Gram has an explicit inverse. -/
theorem joint_rank (hb : B * Bᵀ = m • (1 : Matrix (Fin 4) (Fin 4) ℝ))
    (hc : C * Cᵀ = n • (1 : Matrix (Fin 4) (Fin 4) ℝ)) (hbc : B * Cᵀ = 0)
    (hm : m ≠ 0) (hn : n ≠ 0) :
    (fromRows B C * (fromRows B C)ᵀ).rank = 8 := by
  let D : Matrix (Fin 4 ⊕ Fin 4) (Fin 4 ⊕ Fin 4) ℝ := fromBlocks (m⁻¹ • 1) 0 0 (n⁻¹ • 1)
  have hinv : (fromRows B C * (fromRows B C)ᵀ) * D = 1 := by
    rw [joint_gram hb hc hbc]
    simp [D, fromBlocks_multiply, smul_smul, hm, hn]
  apply le_antisymm
  · simpa using (fromRows B C * (fromRows B C)ᵀ).rank_le_card_width
  · have h := rank_mul_le_left (fromRows B C * (fromRows B C)ᵀ) D
    rw [hinv] at h
    simpa using h

/-- The joint Gram factors through the output coordinates. -/
theorem width_bound (hb : B * Bᵀ = m • (1 : Matrix (Fin 4) (Fin 4) ℝ))
    (hc : C * Cᵀ = n • (1 : Matrix (Fin 4) (Fin 4) ℝ)) (hbc : B * Cᵀ = 0)
    (hm : m ≠ 0) (hn : n ≠ 0) : 8 ≤ d := by
  have h := (rank_mul_le_left (fromRows B C) (fromRows B C)ᵀ).trans
    (fromRows B C).rank_le_card_width
  rwa [joint_rank hb hc hbc hm hn, Fintype.card_fin] at h

/-- This covers four columns and every other width below eight. -/
theorem narrow (hb : B * Bᵀ = m • (1 : Matrix (Fin 4) (Fin 4) ℝ))
    (hc : C * Cᵀ = n • (1 : Matrix (Fin 4) (Fin 4) ℝ)) (hbc : B * Cᵀ = 0)
    (hd : d < 8) : m = 0 ∨ n = 0 := by
  by_cases hm : m = 0
  · exact Or.inl hm
  · exact Or.inr (by_contra fun hn => (Nat.not_le.mpr hd) (width_bound hb hc hbc hm hn))

/-- Over the reals, a vanishing row Gram forces every entry to vanish. -/
theorem zero_branch (hb : B * Bᵀ = 0) : B = 0 := by
  ext i j
  have h : B i ⬝ᵥ B i = 0 := by
    simpa [Matrix.mul_apply, dotProduct] using congrArg (fun A => A i i) hb
  exact congrFun (dotProduct_self_eq_zero.mp h) j

theorem narrow_branch (hb : B * Bᵀ = m • (1 : Matrix (Fin 4) (Fin 4) ℝ))
    (hc : C * Cᵀ = n • (1 : Matrix (Fin 4) (Fin 4) ℝ)) (hbc : B * Cᵀ = 0)
    (hd : d < 8) : B = 0 ∨ C = 0 := by
  rcases narrow hb hc hbc hd with hm | hn
  · exact Or.inl (zero_branch (by simpa [hm] using hb))
  · exact Or.inr (zero_branch (by simpa [hn] using hc))

#print axioms joint_gram
#print axioms joint_rank
#print axioms width_bound
#print axioms narrow
#print axioms zero_branch
#print axioms narrow_branch

end Platonic.CellWidth
