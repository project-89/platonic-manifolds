import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.Order.BigOperators.GroupWithZero.Finset
import Mathlib.Algebra.Order.Rearrangement
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith

/-!
R-X6. Condition on a specified path, legal with and without d.
The first draw is uniform. For each subsequent step t, S t contains
the remaining full-support candidates and w t gives their weights
after the common prefix. No refit of w is allowed when d is removed.
-/

namespace Platonic.ExceptionLikelihood

noncomputable section

variable {α : Type} [DecidableEq α] {k : ℕ}
variable {S : ℕ → Finset α} {w : ℕ → α → ℝ} {x : ℕ → α} {d : α}

/-- Only the local support conditions on the supplied prefix sets are needed. -/
structure Shared (k : ℕ) (S : ℕ → Finset α) (w : ℕ → α → ℝ) (x : ℕ → α) (d : α) : Prop where
  present : ∀ t < k, d ∈ S t
  drawn : ∀ t < k, x t ∈ (S t).erase d
  positive : ∀ t < k, ∀ y ∈ S t, 0 < w t y

def total (S : ℕ → Finset α) (w : ℕ → α → ℝ) (t : ℕ) := ∑ y ∈ S t, w t y

def dropRow (S : ℕ → Finset α) (d : α) (t : ℕ) := (S t).erase d

/-- Ordered path likelihood including the first uniform draw among n rows. -/
def path (n : ℝ) (k : ℕ) (S : ℕ → Finset α) (w : ℕ → α → ℝ) (x : ℕ → α) :=
  (1 / n) * ∏ t ∈ Finset.range k, w t (x t) / total S w t

theorem normalizer (h : Shared k S w x d) {t : ℕ} (ht : t < k) :
    total (dropRow S d) w t = total S w t - w t d := by
  exact Finset.sum_erase_eq_sub (f := w t) (h.present t ht)

theorem paths_positive {n : ℝ} (hn : 1 < n) (h : Shared k S w x d) :
    0 < path n k S w x ∧ 0 < path (n - 1) k (dropRow S d) w x := by
  have pos (m : ℝ) (hm : 0 < m) (A : ℕ → Finset α)
      (hx : ∀ t < k, x t ∈ A t) (ha : ∀ t < k, A t ⊆ S t) :
      0 < path m k A w x := by
    refine mul_pos (one_div_pos.mpr hm) (Finset.prod_pos ?_)
    intro t ht
    have lt := Finset.mem_range.mp ht
    exact div_pos (h.positive t lt _ (ha t lt (hx t lt)))
      (Finset.sum_pos (fun y hy => h.positive t lt y (ha t lt hy)) ⟨x t, hx t lt⟩)
  exact ⟨pos n (zero_lt_one.trans hn) S (fun t ht => Finset.mem_of_mem_erase (h.drawn t ht))
    (fun _ _ => Finset.Subset.refl _),
    pos _ (sub_pos.mpr hn) _ h.drawn (fun _ _ => Finset.erase_subset _ _)⟩

theorem ratio {n : ℝ} (hn : 1 < n) (h : Shared k S w x d) :
    0 < path n k S w x ∧ 0 < path (n - 1) k (dropRow S d) w x ∧
    path (n - 1) k (dropRow S d) w x / path n k S w x =
      n / (n - 1) * ∏ t ∈ Finset.range k, total S w t / (total S w t - w t d) := by
  obtain ⟨full, hole⟩ := paths_positive hn h
  refine ⟨full, hole, ?_⟩
  rw [path, path, mul_div_mul_comm, div_div_div_cancel_left' _ _ one_ne_zero,
    ← Finset.prod_div_distrib]
  refine congrArg (fun a : ℝ => n / (n - 1) * a) (Finset.prod_congr rfl ?_)
  intro t ht
  have lt := Finset.mem_range.mp ht
  have pos := h.positive t lt _ (Finset.mem_of_mem_erase (h.drawn t lt))
  rw [div_div_div_cancel_left' _ _ pos.ne', normalizer h lt]

/-- Uniform draws telescope. The first draw is already included in the prefactor. -/
theorem telescope (n : ℝ) (k : ℕ) (hk : (k : ℝ) < n - 1) :
    n / (n - 1) * (∏ t ∈ Finset.range k, (n - 1 - t) / (n - 1 - t - 1)) =
      n / (n - 1 - k) := by
  induction k with
  | zero => simp
  | succ k ih =>
    rw [Nat.cast_succ] at hk ⊢
    have h : (k : ℝ) < n - 1 := by linarith
    rw [Finset.prod_range_succ, ← mul_assoc, ih h, ← sub_sub, div_mul_div_cancel₀ (sub_pos.mpr h).ne']

theorem uniform_ratio {n : ℝ} (h : Shared k S (fun _ _ => 1) x d)
    (hk : (k : ℝ) < n - 1) (sizes : ∀ t < k, ((S t).card : ℝ) = n - 1 - t) :
    path (n - 1) k (dropRow S d) (fun _ _ => 1) x / path n k S (fun _ _ => 1) x =
      n / (n - 1 - k) := by
  have hn : 1 < n := by linarith [Nat.cast_nonneg (α := ℝ) k]
  rw [(ratio hn h).2.2, ← telescope n k hk]
  refine congrArg (fun a : ℝ => n / (n - 1) * a) (Finset.prod_congr rfl ?_)
  intro t ht
  simp [total, sizes t (Finset.mem_range.mp ht)]

/-- Uniform prior over all n deletion sites, drawn before any observation.
The compatible set U contributes the whole sum because deleting an observed
site makes this path impossible. The prior denominator stays n. -/
theorem uniform_mixture {n : ℝ} (U : Finset α)
    (shared : ∀ y ∈ U, Shared k S (fun _ _ => 1) x y)
    (hk : (k : ℝ) < n - 1) (sizes : ∀ t < k, ((S t).card : ℝ) = n - 1 - t)
    (unseen : (U.card : ℝ) = n - 1 - k) :
    (∑ y ∈ U, path (n - 1) k (dropRow S y) (fun _ _ => 1) x /
      path n k S (fun _ _ => 1) x) / n = 1 := by
  have hn : 0 < n := by linarith [Nat.cast_nonneg (α := ℝ) k]
  rw [Finset.sum_congr rfl (fun y hy => uniform_ratio (shared y hy) hk sizes),
    Finset.sum_const, nsmul_eq_mul, unseen, mul_div_cancel₀ n (sub_pos.mpr hk).ne',
    div_self hn.ne']

/-- Costs are indexed by test position. The sorted weights may be likelihoods
under equal deletion priors, or prior times likelihood in general.
The contribution of a full-support world is constant across exhaustive orders. -/
theorem optimal_order {m : ℕ} (cost mass : Fin m → ℝ) (hc : Monotone cost)
    (hm : Antitone mass) (σ : Equiv.Perm (Fin m)) (fixed : ℝ)
    {evidence : ℝ} (he : 0 < evidence) :
    (fixed + ∑ i, cost i * mass i) / evidence ≤
    (fixed + ∑ i, cost i * mass (σ i)) / evidence := by
  exact div_le_div_of_nonneg_right
    (add_le_add_right ((hc.antivary hm).sum_mul_le_sum_mul_comp_perm (σ := σ)) _) he.le

/-- A strict inversion of weights across distinct costs makes the search costlier. -/
theorem strict_loss {m : ℕ} (cost mass : Fin m → ℝ) (hc : Monotone cost)
    (hm : Antitone mass) (σ : Equiv.Perm (Fin m)) (fixed : ℝ)
    {evidence : ℝ} (he : 0 < evidence)
    {i j : Fin m} (cheaper : cost i < cost j) (inverted : mass (σ i) < mass (σ j)) :
    (fixed + ∑ a, cost a * mass a) / evidence <
    (fixed + ∑ a, cost a * mass (σ a)) / evidence := by
  apply (div_lt_div_iff_of_pos_right he).mpr
  apply add_lt_add_right
  apply ((hc.antivary hm).sum_mul_lt_sum_mul_comp_perm_iff (σ := σ)).mpr
  intro h
  exact cheaper.not_ge (h (i := i) (j := j) inverted)

end

#print axioms normalizer
#print axioms paths_positive
#print axioms ratio
#print axioms telescope
#print axioms uniform_ratio
#print axioms uniform_mixture
#print axioms optimal_order
#print axioms strict_loss

end Platonic.ExceptionLikelihood
