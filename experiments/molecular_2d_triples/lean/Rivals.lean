import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace Molecular2D

variable {A : Type*}

/-- The margin against the more distant name minus the margin against
the closer name. Both comparisons use the same focal donor. -/
noncomputable def rivalDelta (M : A → ℝ) (c f : A) : ℝ := M f - M c

/-- A fixed patch determines one score row S. The score for its own
answer d cancels, as does any constant offset in that row. -/
theorem rivalDelta_fixed (S : A → ℝ) (d c f : A) (k : ℝ) :
    rivalDelta (fun x => (S d + k) - (S x + k)) c f = S c - S f := by
  unfold rivalDelta
  linarith

/-- Subtract the same host row H from both margins. Only the relative
changes in the two rival scores survive. -/
theorem rivalDelta_host (S H : A → ℝ) (d c f : A) :
    rivalDelta (fun x => (S d - S x) - (H d - H x)) c f =
      (S c - H c) - (S f - H f) := by
  unfold rivalDelta
  linarith

/-- In a symmetric assignment, the reference patch R x changes with x.
Its two self-versus-donor margins can add to or oppose the fixed row. -/
theorem rivalDelta_pair (S : A → ℝ) (R : A → A → ℝ) (d c f : A) :
    rivalDelta (fun x => (S d - S x) - (R x d - R x x)) c f =
      (S c - S f) + ((R f f - R f d) - (R c c - R c d)) := by
  unfold rivalDelta
  linarith

/-- Pair-dependent scaling adds a further term, even for a fixed donor.
For instance, a cosine uses an inverse product of two difference norms. -/
theorem rivalDelta_scaled (M w : A → ℝ) (c f : A) :
    rivalDelta (fun x => w x * M x) c f =
      w f * rivalDelta M c f + (w f - w c) * M c := by
  unfold rivalDelta
  ring

/-- The additive nuisance N can depend arbitrarily on a scalar chemical
distance z to the fixed donor. A donor-specific intercept b cancels. -/
theorem rivalDelta_distance (M z : A → ℝ) (N : ℝ → ℝ) (b : ℝ) (c f : A) :
    rivalDelta (fun x => M x + b + N (z x)) c f - rivalDelta M c f =
      N (z f) - N (z c) := by
  unfold rivalDelta
  linarith

theorem rivalDelta_exact (M z : A → ℝ) (N : ℝ → ℝ) (b : ℝ) {c f : A}
    (h : z f = z c) :
    rivalDelta (fun x => M x + b + N (z x)) c f = rivalDelta M c f := by
  apply sub_eq_zero.mp
  rw [rivalDelta_distance, h, sub_self]

/-- An approximate match only bounds this nuisance under an explicit
sensitivity assumption. The bound is for the margin before thresholding. -/
theorem rivalDelta_caliper (M z : A → ℝ) (N : ℝ → ℝ) (b : ℝ) {c f : A}
    {L ε : ℝ} (hL : 0 ≤ L) (hgap : |z f - z c| ≤ ε)
    (hlip : ∀ u v, |N u - N v| ≤ L * |u - v|) :
    |rivalDelta (fun x => M x + b + N (z x)) c f - rivalDelta M c f| ≤ L * ε := by
  rw [rivalDelta_distance]
  exact (hlip _ _).trans (mul_le_mul_of_nonneg_left hgap hL)

end Molecular2D
