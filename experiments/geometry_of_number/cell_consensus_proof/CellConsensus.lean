import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic.Ring

/-!
# Why untwisted positive attraction cannot rule out consensus

All feasible gain vectors are compared. Gains can be linked by arbitrary budgets and
their joint cost need not separate over bonds. No equation of motion is assumed.
-/

open scoped InnerProductSpace
namespace Platonic.CellConsensus

variable {ι E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Each listed pair counts once. Cost can depend on the entire gain vector. -/
noncomputable def capital (edges : Finset (ι × ι)) (cost : ((ι × ι) → ℝ) → ℝ)
    (k : (ι × ι) → ℝ) (q : ι → E) : ℝ :=
  (∑ e ∈ edges, k e * ⟪q e.1, q e.2⟫_ℝ) - cost k

variable (edges : Finset (ι × ι)) (cost : ((ι × ι) → ℝ) → ℝ)
    {k : (ι × ι) → ℝ} {q : ι → E} {u : E}

/-- The common cost cancels. This identity does not need nonnegative gains. -/
theorem gap (hu : ‖u‖ = 1) (hq : ∀ i, ‖q i‖ = 1) :
    capital edges cost k (fun _ => u) - capital edges cost k q =
      ∑ e ∈ edges, k e * ‖q e.1 - q e.2‖ ^ 2 / 2 := by
  rw [capital, capital, sub_sub_sub_cancel_right, ← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl ?_
  intro e _
  rw [real_inner_self_eq_norm_sq, hu, norm_sub_sq_real, hq, hq]
  ring

/-- For every instantaneous admissible choice of bonds, consensus is optimal. -/
theorem dominance (hu : ‖u‖ = 1) (hq : ∀ i, ‖q i‖ = 1)
    (hk : ∀ e ∈ edges, 0 ≤ k e) :
    capital edges cost k q ≤ capital edges cost k (fun _ => u) := by
  rw [← sub_nonneg, gap edges cost hu hq]
  exact Finset.sum_nonneg fun e he =>
    div_nonneg (mul_nonneg (hk e he) (sq_nonneg _)) (by norm_num)

/-- Only endpoints of positive-strength bonds must agree. -/
theorem tie_iff (hu : ‖u‖ = 1) (hq : ∀ i, ‖q i‖ = 1)
    (hk : ∀ e ∈ edges, 0 ≤ k e) :
    capital edges cost k (fun _ => u) = capital edges cost k q ↔
      ∀ e ∈ edges, 0 < k e → q e.1 = q e.2 := by
  rw [← sub_eq_zero, gap edges cost hu hq,
    Finset.sum_eq_zero_iff_of_nonneg (fun e he =>
      div_nonneg (mul_nonneg (hk e he) (sq_nonneg _)) (by norm_num))]
  constructor
  · intro h e he hpos
    simpa [hpos.ne', sub_eq_zero] using h e he
  · intro h e he
    rcases (hk e he).eq_or_lt with h0 | hpos
    · simp [← h0]
    · simp [h e he hpos]

/-- Every upper bound over consensus fields is an upper bound over all unit fields.
This compares even noncompact gain domains without presupposing a maximum. -/
theorem upper_bounds_iff (hu : ‖u‖ = 1) (allowed : Set ((ι × ι) → ℝ))
    (nonneg : ∀ a ∈ allowed, ∀ e ∈ edges, 0 ≤ a e) (b : ℝ) :
    (∀ a ∈ allowed, capital edges cost a (fun _ => u) ≤ b) ↔
      ∀ a ∈ allowed, ∀ p : ι → E, (∀ i, ‖p i‖ = 1) → capital edges cost a p ≤ b := by
  constructor
  · intro h a ha p hp
    exact (dominance edges cost hu hp (nonneg a ha)).trans (h a ha)
  · intro h a ha
    exact h a ha (fun _ => u) (fun _ => hu)

/-- Characterize all joint maximizers. The unrestricted gain search is reduced to
one gain-only problem and agreement along the surviving positive bonds. -/
theorem joint_max_iff (hu : ‖u‖ = 1) (hq : ∀ i, ‖q i‖ = 1)
    (allowed : Set ((ι × ι) → ℝ)) (hk : k ∈ allowed)
    (nonneg : ∀ a ∈ allowed, ∀ e ∈ edges, 0 ≤ a e) :
    (∀ a ∈ allowed, ∀ p : ι → E, (∀ i, ‖p i‖ = 1) →
      capital edges cost a p ≤ capital edges cost k q) ↔
    (∀ a ∈ allowed, capital edges cost a (fun _ => u) ≤
      capital edges cost k (fun _ => u)) ∧
    (∀ e ∈ edges, 0 < k e → q e.1 = q e.2) := by
  rw [← upper_bounds_iff edges cost hu allowed nonneg,
    ← tie_iff edges cost hu hq (nonneg k hk)]
  constructor
  · intro h
    have hle := dominance edges cost hu hq (nonneg k hk)
    exact ⟨fun a ha => (h a ha).trans hle, le_antisymm (h k hk) hle⟩
  · rintro ⟨h, ht⟩ a ha
    exact (h a ha).trans_eq ht

#print axioms gap
#print axioms dominance
#print axioms tie_iff
#print axioms upper_bounds_iff
#print axioms joint_max_iff

end Platonic.CellConsensus
