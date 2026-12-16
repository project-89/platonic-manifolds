import Mathlib.Data.Nat.Factorization.Basic
import Mathlib.Data.Finsupp.Basic
import Mathlib.Order.WellFounded
import Mathlib.Algebra.Prime.Lemmas

/-!
# What anonymous multiplication determines

The full natural-number multiplication table recognizes prime elements up to
an arbitrary permutation. Naming the ordinary order removes that freedom.
Nothing here assumes a finite truncation is invariant under all such swaps.
-/

namespace GeometryOfNumber

/-- Renaming the prime factors of every positive integer, fixing zero. -/
def renameFactors (σ : Equiv.Perm Nat.Primes) : ℕ →*₀ ℕ where
  toFun n :=
    if n = 0 then 0
    else (n.primeFactorsList.map (σ.extendDomain (Equiv.refl {p : ℕ // p.Prime}))).prod
  map_zero' := by simp
  map_one' := by simp
  map_mul' := by
    intro a b
    by_cases ha : a = 0
    · simp [ha]
    by_cases hb : b = 0
    · simp [hb]
    simp only [if_neg (mul_ne_zero ha hb), if_neg ha, if_neg hb]
    rw [((Nat.perm_primeFactorsList_mul ha hb).map _).prod_eq, List.map_append, List.prod_append]

theorem renameFactors_prime (σ : Equiv.Perm Nat.Primes) (p : Nat.Primes) :
    renameFactors σ p = ↑(σ p) := by
  let e := Equiv.refl {n : ℕ // n.Prime}
  change (if p.val = 0 then 0 else (p.val.primeFactorsList.map (σ.extendDomain e)).prod) = _
  rw [if_neg p.property.ne_zero, Nat.primeFactorsList_prime p.property]
  simp only [List.map_cons, List.map_nil, List.prod_cons, List.prod_nil, mul_one]
  exact σ.extendDomain_apply_image e p

/-- A multiplicative map preserving zero and one is determined on all numbers
by its values on the primes. -/
theorem determined_by_primes {f g : ℕ →*₀ ℕ} (h : ∀ p : Nat.Primes, f p = g p) :
    f = g := by
  apply MonoidWithZeroHom.ext
  intro n
  by_cases hn : n = 0
  · simp [hn]
  have hs : n.primeFactorsList.map f = n.primeFactorsList.map g :=
    List.map_congr_left fun p hp => h ⟨p, Nat.prime_of_mem_primeFactorsList hp⟩
  calc
    f n = f n.primeFactorsList.prod := by rw [Nat.prod_primeFactorsList hn]
    _ = g n.primeFactorsList.prod := by rw [map_list_prod, hs, map_list_prod]
    _ = g n := by rw [Nat.prod_primeFactorsList hn]

theorem renameFactors_inverse (σ : Equiv.Perm Nat.Primes) (n : ℕ) :
    renameFactors σ.symm (renameFactors σ n) = n := by
  have hid : (renameFactors σ.symm).comp (renameFactors σ) = MonoidWithZeroHom.id ℕ := by
    apply determined_by_primes
    intro p
    change renameFactors σ.symm (renameFactors σ p) = ↑p
    rw [renameFactors_prime, renameFactors_prime, σ.symm_apply_apply]
  exact DFunLike.congr_fun hid n

/-- Transport a permutation of prime labels through the entire multiplication table. -/
def liftPrimes (σ : Equiv.Perm Nat.Primes) : ℕ ≃* ℕ where
  toFun := renameFactors σ
  invFun := renameFactors σ.symm
  left_inv := renameFactors_inverse σ
  right_inv := renameFactors_inverse σ.symm
  map_mul' := map_mul (renameFactors σ)

theorem liftPrimes_prime (σ : Equiv.Perm Nat.Primes) (p : Nat.Primes) :
    liftPrimes σ p = ↑(σ p) :=
  renameFactors_prime σ p

theorem preserves_primality (f : ℕ ≃* ℕ) (p : ℕ) : Nat.Prime p ↔ Nat.Prime (f p) :=
  Nat.prime_iff.trans ((MulEquiv.prime_iff f).symm.trans Nat.prime_iff.symm)

def onPrimes (f : ℕ ≃* ℕ) : Equiv.Perm Nat.Primes :=
  f.toEquiv.subtypeEquiv (p := Nat.Prime) (q := Nat.Prime) (preserves_primality f)

/-- Exact classification. Every permutation of primes extends uniquely, and
every multiplicative bijection of the naturals arises this way. -/
theorem multiplication_symmetries : Function.Bijective onPrimes := by
  constructor
  · intro f g he
    have h : f.toMonoidWithZeroHom = g.toMonoidWithZeroHom := by
      apply determined_by_primes
      intro p
      exact congrArg Subtype.val (DFunLike.congr_fun he p)
    exact MulEquiv.ext fun n => DFunLike.congr_fun h n
  · intro σ
    refine ⟨liftPrimes σ, Equiv.ext fun p => Subtype.ext ?_⟩
    exact liftPrimes_prime σ p

/-- Both the multiplication table and divisibility survive prime swaps. -/
theorem swap_preserves_relations (p q : Nat.Primes) (a b : ℕ) :
    let f := liftPrimes (Equiv.swap p q)
    f (a * b) = f a * f b ∧ (f a ∣ f b ↔ a ∣ b) :=
  ⟨map_mul _ a b, map_dvd_iff _⟩

theorem swap_involutive (p q : Nat.Primes) :
    Function.Involutive (liftPrimes (Equiv.swap p q)) := by
  intro n
  have h := renameFactors_inverse (Equiv.swap p q) n
  rw [Equiv.symm_swap] at h
  exact h

theorem swap_breaks_order (p q : Nat.Primes) (hpq : p.val < q.val) :
    ¬ StrictMono (liftPrimes (Equiv.swap p q)) := by
  intro h
  have hlt := h hpq
  rw [liftPrimes_prime, liftPrimes_prime, Equiv.swap_apply_left, Equiv.swap_apply_right] at hlt
  exact (not_lt_of_ge hpq.le) hlt

/-- Cutting the table off by magnitude can reveal labels. A prime power inside
the cutoff can have an image outside it. -/
theorem cutoff_breaks_swap (p q : Nat.Primes) {k N : ℕ}
    (hin : p.val ^ k ≤ N) (hout : N < q.val ^ k) :
    ∃ n ≤ N, N < liftPrimes (Equiv.swap p q) n := by
  refine ⟨p.val ^ k, hin, ?_⟩
  rw [map_pow, liftPrimes_prime, Equiv.swap_apply_left]
  exact hout

/-- Even an unrestricted output space cannot distinguish individual primes
by a scalar or vector observable invariant under all multiplication symmetries. -/
theorem invariant_constant_on_primes {α : Type*} (F : ℕ → α)
    (h : ∀ (f : ℕ ≃* ℕ) (n : ℕ), F (f n) = F n) (p q : Nat.Primes) :
    F p = F q := by
  have hf := h (liftPrimes (Equiv.swap p q)) p
  rw [liftPrimes_prime, Equiv.swap_apply_left] at hf
  exact hf.symm

/-- A relabeling-invariant distance, similarity, or coupling has a single
off-diagonal value on all prime pairs. Symmetry of the kernel is unnecessary. -/
theorem invariant_prime_pairs {α : Type*} (K : ℕ → ℕ → α)
    (h : ∀ (f : ℕ ≃* ℕ) (m n : ℕ), K (f m) (f n) = K m n)
    (p q r s : Nat.Primes) (hpq : p ≠ q) (hrs : r ≠ s) :
    K p q = K r s := by
  let τ := Equiv.swap p r
  let σ := τ.trans (Equiv.swap (τ q) s)
  have hpr : τ p = r := Equiv.swap_apply_left _ _
  have hne : τ p ≠ τ q := τ.injective.ne hpq
  rw [hpr] at hne
  have h₁ : σ p = r := by
    change Equiv.swap (τ q) s (τ p) = r
    rw [hpr, Equiv.swap_apply_of_ne_of_ne hne hrs]
  have h₂ : σ q = s := Equiv.swap_apply_left _ _
  have hf := h (liftPrimes σ) p q
  rw [liftPrimes_prime, liftPrimes_prime, h₁, h₂] at hf
  exact hf.symm

/-- Order alone fixes all labels among bijections of the naturals. -/
theorem order_rigid (f : ℕ ≃ ℕ) (h : StrictMono f) (n : ℕ) : f n = n := by
  have hi : StrictMono f.symm := by
    intro a b hab
    exact h.lt_iff_lt.mp (by simpa using hab)
  exact le_antisymm (by simpa using (hi.le_apply (x := f n))) h.le_apply

/-- Adding the successor relation to multiplication fixes every label. -/
theorem successor_rigid (f : ℕ ≃* ℕ) (h : ∀ n, f (n + 1) = f n + 1) (n : ℕ) :
    f n = n := by
  induction n with
  | zero => exact map_zero f
  | succ n ih => rw [h, ih]

end GeometryOfNumber
