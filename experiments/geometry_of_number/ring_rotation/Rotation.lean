import Mathlib.Analysis.InnerProductSpace.Orthonormal

open scoped InnerProductSpace

namespace GeometryOfNumber

variable {E F : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    [NormedAddCommGroup F] [InnerProductSpace ℝ F]

/-- Unscaled signed contrast of the alternate matchings. -/
noncomputable def ringInner (a b c d e f : E) : ℝ :=
  ⟪a, b⟫_ℝ + ⟪c, d⟫_ℝ + ⟪e, f⟫_ℝ - (⟪b, c⟫_ℝ + ⟪d, e⟫_ℝ + ⟪f, a⟫_ℝ)

/-- A common change of orthonormal coordinates cannot create a ring signal. -/
theorem ring_isometry (R : E →ₗᵢ[ℝ] F) (a b c d e f : E) :
    ringInner (R a) (R b) (R c) (R d) (R e) (R f) = ringInner a b c d e f := by
  simp only [ringInner, R.inner_map_map]

/-- The signed near-minus-far cosine margin for normalized phrase vectors. -/
theorem nearer_isometry (R : E →ₗᵢ[ℝ] F) (q a b : E) :
    ⟪R q, R a⟫_ℝ - ⟪R q, R b⟫_ℝ = ⟪q, a⟫_ℝ - ⟪q, b⟫_ℝ := by
  rw [R.inner_map_map, R.inner_map_map]

#print axioms ring_isometry
#print axioms nearer_isometry
end GeometryOfNumber
