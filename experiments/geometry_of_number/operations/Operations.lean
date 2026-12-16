import Mathlib.Data.Nat.SuccPred
import Mathlib.Data.Real.Basic
import Mathlib.LinearAlgebra.Span.Basic

/-! Size from a supplied unit step, and the limit on path dependence for
shared exact linear multipliers. No geometry or dynamics are assumed. -/
namespace GeometryOfNumber

def dilate (p n : ℕ) : ℕ := p * n

/-- Counting successor steps after dilation recovers the multiplier even at one input. -/
theorem step_count_iff (p n k : ℕ) :
    dilate p (Nat.succ n) = Nat.succ^[k] (dilate p n) ↔ k = p := by
  rw [Nat.succ_iterate]
  simp only [dilate, Nat.mul_succ, Nat.add_left_cancel_iff, eq_comm]

theorem dilate_successor (p : ℕ) :
    dilate p ∘ Nat.succ = Nat.succ^[p] ∘ dilate p := by
  funext n
  exact (step_count_iff p n p).mpr rfl

theorem unique_step_count (p : ℕ) :
    ∃! k : ℕ, dilate p ∘ Nat.succ = Nat.succ^[k] ∘ dilate p :=
  ⟨p, dilate_successor p, fun k hk => (step_count_iff p 1 k).mp (congrFun hk 1)⟩

theorem dilate_successor_ne {p : ℕ} (hp : 1 < p) :
    dilate p ∘ Nat.succ ≠ Nat.succ ∘ dilate p := by
  intro h
  exact hp.ne ((step_count_iff p 1 1).mp (congrFun h 1))

/-- A common positive-integer code using the same group operation for both
addition and multiplication necessarily collapses. The value at zero is free. -/
theorem shared_group_code_trivial {G : Type*} [Group G] (f : ℕ → G)
    (hadd : ∀ a b : ℕ, 0 < a → 0 < b → f (a + b) = f a * f b)
    (hmul : ∀ a b : ℕ, 0 < a → 0 < b → f (a * b) = f a * f b)
    (n : ℕ) (hn : 0 < n) : f n = 1 := by
  have h1 : f 1 = 1 := by
    apply (mul_eq_left (a := f 1)).mp
    exact (hmul 1 1 (by decide) (by decide)).symm.trans (by rw [Nat.one_mul])
  induction n with
  | zero => exact (Nat.lt_irrefl 0 hn).elim
  | succ n ih =>
    by_cases h : n = 0
    · subst n
      exact h1
    · have hn' := Nat.pos_of_ne_zero h
      rw [hadd n 1 hn' (by decide), ih hn', h1, one_mul]

/-- Both routes to p*q*n agree wherever the four specified actions are exact.
There is no need for linearity at a single starting point. -/
theorem shared_multiplier_square {V : Type*} (x : ℕ → V) (p q n : ℕ) (A B : V → V)
    (ha : A (x n) = x (p*n)) (hb : B (x n) = x (q*n))
    (hab : A (x (q*n)) = x (p*(q*n))) (hba : B (x (p*n)) = x (q*(p*n))) :
    A (B (x n)) = B (A (x n)) := by
  rw [hb, ha, hab, hba, Nat.mul_left_comm p q n]

/-- Use only the starts of complete squares. This permits a partial table if
those starts span the whole space. The maps may be arbitrary linear maps. -/
theorem shared_multipliers_commute {V : Type*} [AddCommGroup V] [Module ℝ V]
    (x : ℕ → V) (p q : ℕ) (A B : V →ₗ[ℝ] V) (starts : Set ℕ)
    (hspan : Submodule.span ℝ (x '' starts) = ⊤)
    (hexact : ∀ n ∈ starts, A (x n) = x (p*n) ∧ B (x n) = x (q*n) ∧
      A (x (q*n)) = x (p*(q*n)) ∧ B (x (p*n)) = x (q*(p*n))) :
    A.comp B = B.comp A := by
  apply LinearMap.ext_on hspan
  rintro _ ⟨n, hn, rfl⟩
  obtain ⟨ha, hb, hab, hba⟩ := hexact n hn
  exact shared_multiplier_square x p q n A B ha hb hab hba

end GeometryOfNumber
