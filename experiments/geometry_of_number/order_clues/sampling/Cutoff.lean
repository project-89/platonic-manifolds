import Mathlib.Data.Finset.Card
import Mathlib.Data.Nat.Basic
import Mathlib.Tactic.Ring

namespace GeometryOfNumber

/-- Swapping the two exponents makes the product no larger when the larger
base had the larger exponent. The other prime powers contribute factor w. -/
theorem swap_product_le (p q i j w : ℕ) (hp : p ≤ q) (hi : i ≤ j) :
    w * p^j * q^i ≤ w * p^i * q^j := by
  obtain ⟨k,rfl⟩ := Nat.exists_eq_add_of_le hi
  calc
    _ = w * p^i * q^i * p^k := by rw [pow_add]; ring
    _ ≤ w * p^i * q^i * q^k := Nat.mul_le_mul_left _ (Nat.pow_le_pow_left hp k)
    _ = _ := by rw [pow_add]; ring

variable {ι : Type*} [DecidableEq ι]

/-- Products are indexed by the remaining factors and a pair of exponents.
The domain S has already been restricted to multiples of the common
remaining factor r. Exclude the product with partner one. -/
def eligible (S : Finset (ι × ℕ × ℕ)) (w : ι → ℕ) (r : ι)
    (p q cap a b : ℕ) : Finset (ι × ℕ × ℕ) :=
  S.filter fun x => a ≤ x.2.1 ∧ b ≤ x.2.2 ∧ x ≠ (r,a,b) ∧
    w x.1 * p^x.2.1 * q^x.2.2 ≤ cap

/-- Swap exponents only for products exclusive to the larger factor. -/
def reassign (a : ℕ) (x : ι × ℕ × ℕ) : ι × ℕ × ℕ :=
  if x.2.1 < a then (x.1,x.2.2,x.2.1) else x

/-- A magnitude cutoff weakly favors the smaller of two factors obtained
by exchanging two exponents. Each distinct product contributes once. -/
theorem cutoff_card_le (S : Finset (ι × ℕ × ℕ)) (w : ι → ℕ) (r : ι)
    (p q cap a b : ℕ) (hp : p ≤ q) (ha : b < a)
    (sym : ∀ x ∈ S, (x.1,x.2.2,x.2.1) ∈ S) :
    (eligible S w r p q cap b a).card ≤ (eligible S w r p q cap a b).card := by
  apply Finset.card_le_card_of_injOn (reassign a)
  · intro x hx
    rcases x with ⟨t,i,j⟩
    simp only [Finset.mem_coe, eligible, Finset.mem_filter] at hx ⊢
    obtain ⟨hs,hi,hj,hn,hm⟩ := hx
    unfold reassign
    by_cases h : i < a
    · rw [if_pos h]
      refine ⟨sym _ hs,hj,hi,?_,(swap_product_le p q i j (w t) hp (by omega)).trans hm⟩
      intro bad
      exact hn (congrArg (fun x : ι × ℕ × ℕ => (x.1,x.2.2,x.2.1)) bad)
    · rw [if_neg h]
      refine ⟨hs,le_of_not_gt h,ha.le.trans hj,?_,hm⟩
      intro bad
      have e : j = b := congrArg (fun x : ι × ℕ × ℕ => x.2.2) bad
      omega
  · intro x hx y hy eq
    have back (z : ι × ℕ × ℕ) (hz : z ∈ eligible S w r p q cap b a) :
        (if (reassign a z).2.2 < a then
          ((reassign a z).1,(reassign a z).2.2,(reassign a z).2.1)
          else reassign a z) = z := by
      have hj : a ≤ z.2.2 := (Finset.mem_filter.mp hz).2.2.1
      by_cases h : z.2.1 < a
      · simp [reassign,h]
      · simp [reassign,h,not_lt.mpr hj]
    have h := back x hx
    rw [eq] at h
    exact h.symm.trans (back y hy)

end GeometryOfNumber

namespace GeometryOfNumber

variable {ι : Type*} [DecidableEq ι]

/-- An unordered product appears once for a fixed operand. Its square
has that operand in both slots. The index u encodes the squared remainder. -/
def operandSlots (S : Finset (ι × ℕ × ℕ)) (w : ι → ℕ) (r u : ι)
    (p q cap a b : ℕ) : ℕ :=
  (eligible S w r p q cap a b).card +
    if (u,2*a,2*b) ∈ S ∧ w u * p^(2*a) * q^(2*b) ≤ cap then 1 else 0

/-- Even when squares count twice, the comparison survives. -/
theorem cutoff_slots_le (S : Finset (ι × ℕ × ℕ)) (w : ι → ℕ) (r u : ι)
    (p q cap a b : ℕ) (hp : p ≤ q) (ha : b < a)
    (sym : ∀ x ∈ S, (x.1,x.2.2,x.2.1) ∈ S) :
    operandSlots S w r u p q cap b a ≤ operandSlots S w r u p q cap a b := by
  unfold operandSlots
  refine Nat.add_le_add (cutoff_card_le S w r p q cap a b hp ha sym) ?_
  split
  · next h =>
      have h' := (swap_product_le p q (2*b) (2*a) (w u) hp (by omega)).trans h.2
      rw [if_pos ⟨sym _ h.1,h'⟩]
  · exact Nat.zero_le _

/-- A sufficient condition for a strict advantage. The smaller square
is present below the cutoff and the larger square lies above it. -/
theorem cutoff_slots_lt (S : Finset (ι × ℕ × ℕ)) (w : ι → ℕ) (r u : ι)
    (p q cap a b : ℕ) (hp : p ≤ q) (ha : b < a)
    (sym : ∀ x ∈ S, (x.1,x.2.2,x.2.1) ∈ S)
    (sq : (u,2*a,2*b) ∈ S) (small : w u * p^(2*a) * q^(2*b) ≤ cap)
    (large : cap < w u * p^(2*b) * q^(2*a)) :
    operandSlots S w r u p q cap b a < operandSlots S w r u p q cap a b := by
  unfold operandSlots
  rw [if_neg (fun h => large.not_ge h.2),if_pos ⟨sq,small⟩,Nat.add_zero]
  exact Nat.lt_succ_of_le (cutoff_card_le S w r p q cap a b hp ha sym)

end GeometryOfNumber
