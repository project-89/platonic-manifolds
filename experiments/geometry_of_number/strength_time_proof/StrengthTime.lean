import Orientation
import SecondProbe

/-!
# How much does the second measurement depend on the site?

At a reset snapshot the directional reading is a circulation. Each
restoring reading is a weighted mean. The two measurements respond
differently to a common shift of all ordered strengths. The last
statements concern the bounded-error reader of SecondProbe.
-/

namespace Platonic.StrengthTime

open Platonic.Orientation Platonic.SecondProbe

noncomputable section

variable {n : ℕ}

/-- Every ordered pair contributes, including repeated-site pairs. -/
def mass (W : Weights n) : ℝ := ∑ i, ∑ j, W i j

/-- Raw restoring sensitivities. Normalization is explicit in the reading. -/
structure Probe (n : ℕ) where
  weight : Weights n
  nonneg : ∀ i j, 0 ≤ weight i j
  gain : 0 < mass weight

def restore (p : Probe n) (K : Weights n) : ℝ :=
  (∑ i, ∑ j, p.weight i j * K i j) / mass p.weight

def uniform (hn : 0 < n) : Probe n where
  weight := fun _ _ => 1
  nonneg := fun _ _ => zero_le_one
  gain := by
    have pos : (0 : ℝ) < n := by exact_mod_cast hn
    simp [mass, pos]

def mean (hn : 0 < n) (K : Weights n) := restore (uniform hn) K

def shift (K : Weights n) (δ : ℝ) : Weights n := fun i j => K i j + δ

def matched (hn : 0 < n) (K : Weights n) (target : ℝ) :=
  shift K (target - mean hn K)

theorem mean_eq (hn : 0 < n) (K : Weights n) :
    mean hn K = mass K / ((n : ℝ) * n) := by
  simp [mean, restore, uniform, mass]

theorem circulation_shift (K : Weights n) (a b c : Fin n) (δ : ℝ) :
    circulation (shift K δ) a b c = circulation K a b c := by
  simp only [circulation, shift, add_sub_add_right_eq_sub]

/-- No normalization or division by a possibly zero sine is needed. -/
theorem velocity_shift (op : Fin n → Fin n → Fin n) (K : Weights n)
    (a b c : Fin n) (h δ : ℝ) (hc : ∀ i j, op i j = op j i) (hab : a ≠ b)
    (ab : op a b = c) (bc : op b c = a) (ca : op c a = b) :
    velocity op (shift K δ) (turn a b h) c = velocity op K (turn a b h) c := by
  rw [triangle op (shift K δ) a b c h hc hab ab bc ca, circulation_shift,
      triangle op K a b c h hc hab ab bc ca]

theorem restore_shift (p : Probe n) (K : Weights n) (δ : ℝ) :
    restore p (shift K δ) = restore p K + δ := by
  unfold restore
  simp only [shift, mul_add, Finset.sum_add_distrib, ← Finset.sum_mul]
  rw [add_div]
  exact congrArg (_ + ·) (mul_div_cancel_left₀ δ p.gain.ne')

theorem mean_matched (hn : 0 < n) (K : Weights n) (t : ℝ) :
    mean hn (matched hn K t) = t := by
  unfold matched mean
  rw [restore_shift]
  ring

theorem residual_matched (hn : 0 < n) (p : Probe n) (K : Weights n) (t : ℝ) :
    restore p (matched hn K t) - t = restore p K - mean hn K := by
  unfold matched
  rw [restore_shift]
  ring

theorem difference_shift (p q : Probe n) (K : Weights n) (δ : ℝ) :
    restore p (shift K δ) - restore q (shift K δ) = restore p K - restore q K := by
  rw [restore_shift, restore_shift, add_sub_add_right_eq_sub]

/-- At a common target, the difference between two histories' local readings
is exactly the difference between their original local residuals. -/
theorem matched_gap (hn : 0 < n) (p : Probe n) (K J : Weights n) (t : ℝ) :
    restore p (matched hn K t) - restore p (matched hn J t) =
      (restore p K - mean hn K) - (restore p J - mean hn J) := by
  rw [← residual_matched hn p K t, ← residual_matched hn p J t]
  ring

#print axioms mean_eq
#print axioms circulation_shift
#print axioms velocity_shift
#print axioms restore_shift
#print axioms mean_matched
#print axioms residual_matched
#print axioms difference_shift
#print axioms matched_gap

theorem restore_mono (p : Probe n) {K J : Weights n} (h : ∀ i j, K i j ≤ J i j) :
    restore p K ≤ restore p J := by
  apply div_le_div_of_nonneg_right _ p.gain.le
  exact Finset.sum_le_sum fun i _ => Finset.sum_le_sum fun j _ =>
    mul_le_mul_of_nonneg_left (h i j) (p.nonneg i j)

theorem restore_bound (p : Probe n) {K J : Weights n} {r : ℝ}
    (h : ∀ i j, |K i j - J i j| ≤ r) : |restore p K - restore p J| ≤ r := by
  have upper : restore p K ≤ restore p (shift J r) := by
    apply restore_mono
    intro i j
    unfold shift
    linarith [(abs_le.mp (h i j)).2]
  have lower : restore p J ≤ restore p (shift K r) := by
    apply restore_mono
    intro i j
    unfold shift
    linarith [(abs_le.mp (h i j)).1]
  rw [restore_shift] at upper lower
  rw [abs_le]
  constructor <;> linarith

#print axioms restore_mono
#print axioms restore_bound

/-- At a fixed mean the shared-reading test loses all dependence on the target.
It compares the original circulations and the residual restoring readings. -/
theorem matched_overlap_iff (hn : 0 < n) (p : Probe n) (K J : Weights n)
    (a b c : Fin n) (t e f : ℝ) :
    (∃ u, admits e f (circulation (matched hn K t) a b c, restore p (matched hn K t)) u ∧
          admits e f (circulation (matched hn J t) a b c, restore p (matched hn J t)) u) ↔
    |circulation K a b c - circulation J a b c| ≤ 2*e ∧
    |(restore p K - mean hn K) - (restore p J - mean hn J)| ≤ 2*f := by
  rw [overlap_iff]
  dsimp only
  rw [matched_gap]
  unfold matched
  rw [circulation_shift, circulation_shift]

#print axioms matched_overlap_iff

/-- If every local residual lies inside a single error radius, equalizing
the means makes the second observation redundant for worst-case separation. -/
theorem small_residual_iff (hn : 0 < n) (p : Probe n) (K J : Weights n)
    (a b c : Fin n) (t e f center : ℝ)
    (hK : |center - (restore p K - mean hn K)| ≤ f) (hJ : |center - (restore p J - mean hn J)| ≤ f) :
    (∃ u, admits e f (circulation (matched hn K t) a b c, restore p (matched hn K t)) u ∧
          admits e f (circulation (matched hn J t) a b c, restore p (matched hn J t)) u) ↔
    |circulation K a b c - circulation J a b c| ≤ 2*e := by
  rw [matched_overlap_iff]
  exact and_iff_left (common_implies_close hK hJ)

#print axioms small_residual_iff

/-- All independently allowed errors in both normalized readings. -/
def safe (T : ℝ → ℝ) (positive same : Bool) (y z e f : ℝ) : Prop :=
  ∀ u, admits e f (y,z) u → correct T positive same u.1 u.2

variable {T : ℝ → ℝ} {y z w e f L : ℝ} {positive same : Bool}

/-- For each second observation, the first observation need only be checked
at the two endpoints of its error interval. No regularity of T is needed. -/
theorem safe_iff (he : 0 ≤ e) :
    safe T positive same y z e f ↔
      ∀ u : ℝ, |u-z| ≤ f →
        e < orient positive y ∧
        (if same then T u < orient positive y - e else orient positive y + e < T u) := by
  have one (u : ℝ) :
      (∀ x, |x-y| ≤ e → correct T positive same x u) ↔
        e < orient positive y ∧
        (if same then T u < orient positive y - e else orient positive y + e < T u) := by
    have atPoint : affineOn T u u := by
      refine ⟨0, T u, ?_⟩
      intro v huv hvu
      rw [le_antisymm hvu huv, zero_mul, zero_add]
    have point := cell_iff positive same (y := y) he (le_refl u) atPoint
    simp only [passes, max_self, min_self] at point
    rw [← point]
    constructor
    · intro h x v hx huv hvu
      rw [le_antisymm hvu huv]
      exact h x hx
    · intro h x hx
      exact h x u hx le_rfl le_rfl
  constructor
  · intro h u hu
    exact (one u).mp fun x hx => h (x,u) ⟨hx, hu⟩
  · intro h u hu
    exact (one u.2).mpr (h u.2 hu.2) u.1 hu.1

/-- To move a bounded-error guarantee from z to w it suffices to reserve
an extra L times their distance in the budget for the first coordinate.
The second error budget is unchanged. -/
theorem transfer (he : 0 ≤ e) (hL : 0 ≤ L)
    (lip : ∀ a b : ℝ, |T a - T b| ≤ L * |a-b|)
    (h : safe T positive same y z (e + L * |w-z|) f) :
    safe T positive same y w e f := by
  have hδ := mul_nonneg hL (abs_nonneg (w-z))
  apply (safe_iff he).mpr
  intro u hu
  let v := u - (w-z)
  have hv : |v-z| ≤ f := by
    rwa [show v-z = u-w by unfold v; ring]
  have gap := lip u v
  rw [show u-v = w-z by unfold v; ring] at gap
  obtain ⟨lo, hi⟩ := abs_le.mp gap
  obtain ⟨dir, cut⟩ := (safe_iff (add_nonneg he hδ)).mp h v hv
  refine ⟨by linarith, ?_⟩
  cases same <;> simp only [Bool.false_eq_true, if_false, if_true] at cut ⊢ <;> linarith

/-- Cross-site transfer still has the same budget cost after mean matching,
provided the premise is checked for the shifted reading. -/
theorem matched_transfer (hn : 0 < n) (K : Weights n) (p q : Probe n) (t : ℝ)
    (he : 0 ≤ e) (hL : 0 ≤ L)
    (lip : ∀ a b : ℝ, |T a - T b| ≤ L * |a-b|)
    (h : safe T positive same y (restore p (matched hn K t))
      (e + L * |restore q K - restore p K|) f) :
    safe T positive same y (restore q (matched hn K t)) e f := by
  apply transfer (z := restore p (matched hn K t)) he hL lip
  unfold matched
  rw [difference_shift]
  exact h

#print axioms safe_iff
#print axioms transfer
#print axioms matched_transfer

end
end Platonic.StrengthTime
