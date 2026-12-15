import Mathlib.Analysis.InnerProductSpace.Projection.FiniteDimensional
import Mathlib.Analysis.Normed.Module.Normalize

/- Orientation of a fixed molecular projection. The polar fit itself and its
numerical rank are outside these conditional statements. -/
namespace Molecular2D

open NormedSpace
open scoped InnerProductSpace

variable {E F : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
  [NormedAddCommGroup F] [InnerProductSpace ℝ F]

/-- With X the map from anchor coefficients to source features and Y the
map from target features to coefficients, any invertible reindexing between
them preserves the source range when Y is onto. -/
theorem orientation_range {A : Type*} [AddCommGroup A] [Module ℝ A]
    (X : A →ₗ[ℝ] E) (Y : F →ₗ[ℝ] A) (P : A ≃ₗ[ℝ] A) (hY : Function.Surjective Y) :
    LinearMap.range (X.comp (P.toLinearMap.comp Y)) = LinearMap.range X := by
  apply LinearMap.range_comp_of_range_eq_top
  exact LinearMap.range_eq_top_of_surjective _ (P.surjective.comp hY)

variable {S : Submodule ℝ E} {T : Submodule ℝ F}

/-- Raw lengths and pair distances depend on the source projection alone. -/
theorem orientation_retained [FiniteDimensional ℝ E]
    (U : S ≃ₗᵢ[ℝ] T) (x y : E) :
    ‖U (S.orthogonalProjection x)‖ = ‖S.orthogonalProjection x‖ ∧
    ‖U (S.orthogonalProjection x) - U (S.orthogonalProjection y)‖ =
      ‖S.orthogonalProjection (x - y)‖ := by
  exact ⟨U.norm_map _, by rw [← map_sub, U.norm_map, map_sub]⟩

/-- The unit prediction can be computed before or after reorientation.
The normalization convention sends zero to zero. -/
theorem orientation_normalize (U : S ≃ₗᵢ[ℝ] T) (z : S) :
    normalize (U z) = U (normalize z) := by
  rw [NormedSpace.normalize, U.norm_map, NormedSpace.normalize, map_smul]

/-- Neither distances nor inner products among normalized predictions
change when the same source projection is reoriented. -/
theorem orientation_unit_geometry [FiniteDimensional ℝ E]
    (U : S ≃ₗᵢ[ℝ] T) (x y : E) :
    let p := S.orthogonalProjection x
    let q := S.orthogonalProjection y
    ‖normalize (U p) - normalize (U q)‖ = ‖normalize p - normalize q‖ ∧
      ⟪normalize (U p), normalize (U q)⟫_ℝ = ⟪normalize p, normalize q⟫_ℝ := by
  dsimp only
  rw [orientation_normalize, orientation_normalize, ← map_sub, U.norm_map, U.inner_map_map]
  exact ⟨rfl, rfl⟩

/-- For fixed candidate targets only their projected difference contributes
to the sum of the two correct-minus-alternative margins. The source pair may
already be normalized. -/
theorem orientation_pair_margin [FiniteDimensional ℝ F]
    (U : S ≃ₗᵢ[ℝ] T) (p q : S) (a b : F) :
    ⟪(U p : F), a - b⟫_ℝ + ⟪(U q : F), b - a⟫_ℝ =
      ⟪U (p - q), T.orthogonalProjection (a - b)⟫_ℝ := by
  rw [map_sub, inner_sub_left, Submodule.inner_orthogonalProjection_eq_of_mem_left,
    Submodule.inner_orthogonalProjection_eq_of_mem_left, ← neg_sub a b, inner_neg_right,
    ← sub_eq_add_neg]

/-- Factoring out the two orientation-independent lengths isolates the
signed alignment. For zero vectors the product still gives the correct score. -/
theorem orientation_alignment (U : S ≃ₗᵢ[ℝ] T) (d : S) (e : T) :
    ⟪U d, e⟫_ℝ = ‖d‖ * ‖e‖ * ⟪normalize (U d), normalize e⟫_ℝ := by
  rw [mul_assoc, ← real_inner_smul_right, norm_smul_normalize, ← U.norm_map d,
    ← real_inner_smul_left, norm_smul_normalize]

/-- Negating an isometry gives another isometry between the same spans,
reversing the signed contrast. This need not be an anchor permutation. -/
theorem orientation_negation (U : S ≃ₗᵢ[ℝ] T) :
    ∃ V : S ≃ₗᵢ[ℝ] T, ∀ (d : S) (e : T), ⟪V d, e⟫_ℝ = -⟪U d, e⟫_ℝ := by
  refine ⟨U.trans (LinearIsometryEquiv.neg ℝ), ?_⟩
  intro d e
  exact inner_neg_left _ _

end Molecular2D
