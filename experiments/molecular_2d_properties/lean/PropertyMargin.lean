import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith

/- Comparisons of final predicted and candidate vectors in one fixed chart.
No assumption about how the classes or vectors were obtained. -/
namespace Molecular2D

open scoped InnerProductSpace

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Sum of correct-minus-alternative scores for both assignments of one pair. -/
noncomputable def propertyMargin (p q a b : E) : ℝ := ⟪p - q, a - b⟫_ℝ

theorem property_two_roles (p q a b : E) :
    ⟪p, a - b⟫_ℝ + ⟪q, b - a⟫_ℝ = propertyMargin p q a b := by
  simp only [propertyMargin, inner_sub_left, inner_sub_right]
  ring

/-- Subtracting any two prototype vectors isolates their contribution. -/
theorem property_decompose (p q a b u v : E) :
    propertyMargin p q a b = propertyMargin p q u v +
      propertyMargin p q (a - u) (b - v) := by
  simp only [propertyMargin, inner_sub_right]
  ring

/-- A prototype shared by both candidates cancels before any further normalization. -/
theorem property_shared (p q a b u : E) :
    propertyMargin p q (a - u) (b - u) = propertyMargin p q a b := by
  simp only [propertyMargin, sub_sub_sub_cancel_right]

/-- Replacing both candidates with a single prototype ties each donor individually. -/
theorem property_tie (p q u : E) :
    ⟪p, u - u⟫_ℝ = 0 ∧ ⟪q, u - u⟫_ℝ = 0 ∧ propertyMargin p q u u = 0 := by
  simp [propertyMargin]

/-- The residual difference controls the error from using only the prototypes. -/
theorem property_error (p q a b u v : E) :
    |propertyMargin p q a b - propertyMargin p q u v| ≤
      ‖p - q‖ * ‖(a - u) - (b - v)‖ := by
  rw [property_decompose p q a b u v, add_sub_cancel_left]
  exact abs_real_inner_le_norm _ _

/-- A sufficiently strong prototype margin forces a positive total. -/
theorem property_positive (p q a b u v : E)
    (h : ‖p - q‖ * ‖(a - u) - (b - v)‖ < propertyMargin p q u v) :
    0 < propertyMargin p q a b := by
  linarith [(abs_le.mp (property_error p q a b u v)).1]

/-- For two groups of two, the mean over the four cross-group comparisons
contains the group-mean term and a quarter of each within-group pair margin. -/
theorem property_four_queries (p₁ p₂ q₁ q₂ a₁ a₂ b₁ b₂ : E) :
    (propertyMargin p₁ q₁ a₁ b₁ + propertyMargin p₁ q₂ a₁ b₂ +
     propertyMargin p₂ q₁ a₂ b₁ + propertyMargin p₂ q₂ a₂ b₂) / 4 =
      propertyMargin ((1/2 : ℝ) • (p₁ + p₂)) ((1/2 : ℝ) • (q₁ + q₂))
        ((1/2 : ℝ) • (a₁ + a₂)) ((1/2 : ℝ) • (b₁ + b₂)) +
      (propertyMargin p₁ p₂ a₁ a₂ + propertyMargin q₁ q₂ b₁ b₂) / 4 := by
  simp only [propertyMargin, inner_sub_left, inner_sub_right, real_inner_smul_left,
    real_inner_smul_right, inner_add_left, inner_add_right]
  ring

end Molecular2D
