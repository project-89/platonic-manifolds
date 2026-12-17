import Mathlib.Algebra.BigOperators.Field
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.Order.Rearrangement
import Mathlib.Data.Fin.Tuple.Sort
import Mathlib.Data.Real.Basic

/-! R-X7. Fix an observed path and condition on one deletion. A plan maps each
zero-based test position to the candidate queried there. The matrix a contains
joint masses, with priors and path likelihoods included before normalization. -/

namespace Platonic.HiddenMixture

noncomputable section

variable {n : ℕ} (w : Fin n → ℝ) (p : Equiv.Perm (Fin n))

def asks (i : Fin n) : ℝ := (i.val : ℝ) + 1

def cost := ∑ i, asks i * w (p i)

def best := Tuple.sort (fun d => OrderDual.toDual (w d))

theorem descending : Antitone (w ∘ best w) :=
  Tuple.monotone_sort (fun d => OrderDual.toDual (w d))

theorem increasing : StrictMono (asks (n := n)) :=
  fun _ _ h => add_lt_add_left (Nat.cast_lt.mpr h) _

/-- Decreasing weight minimizes cost, including arbitrary tie breaks. -/
theorem minimum : cost w (best w) ≤ cost w p := by
  have h := (increasing.monotone.antivary (descending w)).sum_mul_le_sum_mul_comp_perm
    (σ := p.trans (best w).symm)
  simpa [cost, Function.comp_def] using h

/-- Equal performance means that the plan never asks a lighter candidate first. -/
theorem equality : cost w p = cost w (best w) ↔ Antitone (w ∘ p) := by
  have h := (increasing.monotone.antivary (descending w)).sum_mul_eq_sum_mul_comp_perm_iff
    (σ := p.trans (best w).symm)
  have h' : cost w p = cost w (best w) ↔ Antivary asks (w ∘ p) := by
    simpa [cost, Function.comp_def] using h
  rw [h']
  refine ⟨?_, increasing.monotone.antivary⟩
  intro ha i j hij
  rcases hij.eq_or_lt with he | hl
  · rw [he]
  · exact le_of_not_gt fun hlt => (increasing hl).not_ge (ha hlt)

variable {S : Type} [Fintype S] (a : S → Fin n → ℝ)

def marginal (d : Fin n) := ∑ s, a s d

def mass (s : S) := ∑ d, a s d

def evidence := ∑ s, mass a s

def informed := ∑ s, cost (a s) (best (a s))

def Conflict : Prop := ∃ s t i j, a s i < a s j ∧ a t j < a t i

theorem marginal_total : ∑ d, marginal a d = evidence a := Finset.sum_comm

theorem marginal_cost : cost (marginal a) p = ∑ s, cost (a s) p := by
  simp only [cost, marginal, Finset.mul_sum]
  exact Finset.sum_comm

/-- Normalize only after summing joint weights. This gives the posterior mixture
for any quantity b summed within each source, including a single candidate's mass. -/
theorem posterior_average [Nonempty (Fin n)] (ha : ∀ s d, 0 < a s d) (b : S → ℝ) :
    (∑ s, b s) / evidence a =
      ∑ s, (mass a s / evidence a) * (b s / mass a s) := by
  rw [Finset.sum_div]
  refine Finset.sum_congr rfl fun s _ => ?_
  have hs : 0 < mass a s := Finset.sum_pos (fun d _ => ha s d) Finset.univ_nonempty
  rw [mul_comm, div_mul_div_cancel₀ hs.ne']

theorem candidate [Nonempty (Fin n)] (ha : ∀ s d, 0 < a s d) (d : Fin n) :
    marginal a d / evidence a =
      ∑ s, (mass a s / evidence a) * (a s d / mass a s) :=
  posterior_average a ha (fun s => a s d)

/-- The common plan has the posterior-weighted mean of its source costs. -/
theorem average [Nonempty (Fin n)] (ha : ∀ s d, 0 < a s d) :
    cost (marginal a) p / evidence a =
      ∑ s, (mass a s / evidence a) * (cost (a s) p / mass a s) := by
  rw [marginal_cost]
  exact posterior_average a ha (fun s => cost (a s) p)

/-- A reader who knows the source can use its own optimal plan. -/
theorem informed_average [Nonempty (Fin n)] (ha : ∀ s d, 0 < a s d) :
    informed a / evidence a =
      ∑ s, (mass a s / evidence a) * (cost (a s) (best (a s)) / mass a s) :=
  posterior_average a ha (fun s => cost (a s) (best (a s)))

theorem lower_bound : informed a ≤ cost (marginal a) p := by
  rw [marginal_cost]
  exact Finset.sum_le_sum fun s _ => minimum (a s) p

theorem matches_iff : cost (marginal a) p = informed a ↔ ∀ s, Antitone (a s ∘ p) := by
  rw [eq_comm, marginal_cost, informed, Finset.sum_eq_sum_iff_of_le (fun s _ => minimum (a s) p)]
  simp only [Finset.mem_univ, forall_true_left, eq_comm (a := cost _ (best _)), equality]

/-- A source conflict prevents every common plan from matching the informed cost. -/
theorem strict_loss (h : Conflict a) : informed a < cost (marginal a) p := by
  refine lt_of_le_of_ne (lower_bound p a) fun he => ?_
  have hp := (matches_iff p a).mp he.symm
  obtain ⟨s, t, i, j, hs, ht⟩ := h
  rcases le_total (p.symm i) (p.symm j) with hij | hji
  · exact hs.not_ge (by simpa using hp s hij)
  · exact ht.not_ge (by simpa using hp t hji)

/-- Without conflict, each strict preference survives summing over the sources. -/
theorem common_order (h : ¬ Conflict a) :
    cost (marginal a) (best (marginal a)) = informed a := by
  apply (matches_iff _ a).mpr
  intro s i j hij
  let q := best (marginal a)
  by_contra! hi
  have hs : a s (q i) < a s (q j) := hi
  have hle : ∀ t : S, a t (q i) ≤ a t (q j) :=
    fun t => le_of_not_gt fun ht => h ⟨s, t, q i, q j, hs, ht⟩
  exact (not_lt_of_ge (descending (marginal a) hij))
    (Finset.sum_lt_sum (fun t _ => hle t) ⟨s, Finset.mem_univ s, hs⟩)

/-- Normalized price of hiding the source for nonempty positive joint weights. -/
theorem price_iff [Nonempty S] [Nonempty (Fin n)] (ha : ∀ s d, 0 < a s d) :
    informed a / evidence a < cost (marginal a) (best (marginal a)) / evidence a ↔
    Conflict a := by
  have hz : 0 < evidence a := Finset.sum_pos
    (fun s _ => Finset.sum_pos (fun d _ => ha s d) Finset.univ_nonempty) Finset.univ_nonempty
  rw [div_lt_div_iff_of_pos_right hz]
  exact ⟨fun h => by_contradiction fun hc => h.ne (common_order a hc).symm,
    strict_loss _ a⟩

end

end Platonic.HiddenMixture

#print axioms Platonic.HiddenMixture.descending
#print axioms Platonic.HiddenMixture.increasing
#print axioms Platonic.HiddenMixture.minimum
#print axioms Platonic.HiddenMixture.equality
#print axioms Platonic.HiddenMixture.marginal_total
#print axioms Platonic.HiddenMixture.marginal_cost
#print axioms Platonic.HiddenMixture.posterior_average
#print axioms Platonic.HiddenMixture.candidate
#print axioms Platonic.HiddenMixture.average
#print axioms Platonic.HiddenMixture.informed_average
#print axioms Platonic.HiddenMixture.lower_bound
#print axioms Platonic.HiddenMixture.matches_iff
#print axioms Platonic.HiddenMixture.strict_loss
#print axioms Platonic.HiddenMixture.common_order
#print axioms Platonic.HiddenMixture.price_iff
