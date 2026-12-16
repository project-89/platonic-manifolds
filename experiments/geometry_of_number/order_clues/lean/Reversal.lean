import Mathlib.Data.Real.Basic
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace GeometryOfNumber

/-- A prediction is a strict preference, or none for a tie. -/
noncomputable def orderCredit (truth : Bool) (p : Option Bool) : ℝ :=
  match p with
  | none => 1 / 2
  | some b => if truth = b then 1 else 0

/-- On a reversed pair, a common answer receives one point in total. -/
theorem reversed_credit (y : Bool) (p : Option Bool) :
    orderCredit y p + orderCredit (!y) p = 1 := by
  cases p with
  | none => unfold orderCredit; norm_num
  | some b => cases y <;> cases b <;> simp [orderCredit]

variable {ι : Type*}

/-- Index only comparisons whose labels disagree between the two worlds.
There are two decisions per index, one in each world. -/
theorem fixed_reversal_mean (s : Finset ι) (hs : s.Nonempty)
    (truth : ι → Bool) (p : ι → Option Bool) :
    (∑ i ∈ s, (orderCredit (truth i) (p i) + orderCredit (!(truth i)) (p i))) /
      (2 * s.card) = (1 : ℝ) / 2 := by
  have h : (s.card : ℝ) ≠ 0 := by exact_mod_cast hs.card_pos.ne'
  simp only [reversed_credit, Finset.sum_const, nsmul_eq_mul, mul_one]
  rw [div_eq_div_iff (mul_ne_zero (by norm_num) h) (by norm_num : (2 : ℝ) ≠ 0)]
  ring

/-- The paired total above its baseline is exactly the shift in credit
towards the new label. Answer changes can help or hurt. -/
theorem reversal_gain (s : Finset ι) (truth : ι → Bool) (p q : ι → Option Bool) :
    (∑ i ∈ s, (orderCredit (truth i) (p i) + orderCredit (!(truth i)) (q i))) -
      (s.card : ℝ) =
    ∑ i ∈ s, (orderCredit (!(truth i)) (q i) - orderCredit (!(truth i)) (p i)) := by
  rw [show (s.card : ℝ) = ∑ _i ∈ s, (1 : ℝ) by simp, ← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  linarith only [reversed_credit (truth i) (p i)]

/-- Even if every changed answer helps, the absolute excess of the paired
total cannot exceed the count of changed predictions (including ties). -/
theorem reversal_change_bound (s : Finset ι) (truth : ι → Bool) (p q : ι → Option Bool) :
    |(∑ i ∈ s, (orderCredit (truth i) (p i) + orderCredit (!(truth i)) (q i))) -
      (s.card : ℝ)| ≤ ((s.filter fun i => p i ≠ q i).card : ℝ) := by
  rw [reversal_gain]
  calc
    _ ≤ ∑ i ∈ s, |orderCredit (!(truth i)) (q i) - orderCredit (!(truth i)) (p i)| :=
      Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ i ∈ s, (if p i ≠ q i then (1 : ℝ) else 0) := by
      refine Finset.sum_le_sum fun i _ => ?_
      by_cases h : p i = q i
      · simp [h]
      rw [if_pos h]
      have hb (b : Option Bool) :
          0 ≤ orderCredit (!(truth i)) b ∧ orderCredit (!(truth i)) b ≤ 1 := by
        cases b with
        | none => norm_num [orderCredit]
        | some b => simp only [orderCredit]; split <;> norm_num
      exact abs_sub_le_iff.mpr ⟨by linarith [hb (p i), hb (q i)],
        by linarith [hb (p i), hb (q i)]⟩
    _ = _ := by rw [← Finset.sum_filter]; simp

/-- Finitely many strictly positive margins stay positive under a sufficiently
small positive step in an arbitrary direction. -/
theorem finite_positive_step (s : Finset ι) (a b : ι → ℝ) (ha : ∀ i ∈ s, 0 < a i) :
    ∃ δ : ℝ, 0 < δ ∧ ∀ t : ℝ, 0 < t → t < δ → ∀ i ∈ s, 0 < a i + t * b i := by
  classical
  induction s using Finset.induction_on with
  | empty => exact ⟨1, one_pos, by simp⟩
  | @insert i s _ ih =>
    have h := ha i (Finset.mem_insert_self i s)
    have hh : ∀ j ∈ s, 0 < a j := fun j hj => ha j (Finset.mem_insert_of_mem hj)
    obtain ⟨δ,hδ,hstep⟩ := ih hh
    by_cases hb : 0 ≤ b i
    · refine ⟨δ, hδ, fun t ht htδ j hj => ?_⟩
      rcases Finset.mem_insert.mp hj with rfl|hj
      · exact add_pos_of_pos_of_nonneg h (mul_nonneg ht.le hb)
      · exact hstep t ht htδ j hj
    have hneg := neg_pos.mpr (lt_of_not_ge hb)
    refine ⟨min δ (a i / -b i), lt_min hδ (div_pos h hneg), fun t ht hmin => ?_⟩
    obtain ⟨htδ,htb⟩ := lt_min_iff.mp hmin
    intro j hj
    rcases Finset.mem_insert.mp hj with rfl|hj
    · linarith only [(lt_div_iff₀ hneg).mp htb]
    · exact hstep t ht htδ j hj

/-- Each triple records the two operands and their product. -/
def productScore (T : Set (ι × ι × ι)) (f : ι → ℝ) : Prop :=
  ∀ a b c, (a,b,c) ∈ T → f a + f b = f c

/-- If a second independent additive score is available, finitely many
strict order comparisons cannot isolate the first score up to rescaling. -/
theorem finite_order_nonunique (T : Set (ι × ι × ι)) (pairs : Finset (ι × ι))
    (f g : ι → ℝ) (hf : productScore T f) (hg : productScore T g)
    (ho : ∀ i ∈ pairs, f i.1 < f i.2) (hind : ¬ ∃ c : ℝ, ∀ a, g a = c * f a) :
    ∃ δ : ℝ, 0 < δ ∧ ∀ t : ℝ, 0 < t → t < δ →
      productScore T (fun a => f a + t * g a) ∧
      (∀ i ∈ pairs, f i.1 + t * g i.1 < f i.2 + t * g i.2) ∧
      ¬ ∃ c : ℝ, ∀ a, f a + t * g a = c * f a := by
  obtain ⟨δ,hδ,hstep⟩ := finite_positive_step pairs
    (fun i => f i.2 - f i.1) (fun i => g i.2 - g i.1)
    (fun i hi => sub_pos.mpr (ho i hi))
  refine ⟨δ,hδ, fun t ht htδ => ⟨?_,?_,?_⟩⟩
  · intro a b c h
    dsimp only
    rw [← hf a b c h, ← hg a b c h]
    ring
  · intro i hi
    linarith only [hstep t ht htδ i hi]
  · rintro ⟨c,hc⟩
    apply hind
    refine ⟨(c-1) / t, fun a => ?_⟩
    rw [div_mul_eq_mul_div, eq_div_iff ht.ne']
    linarith only [hc a]

end GeometryOfNumber
