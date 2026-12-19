import Mathlib
import Foundation.Rung0_Substrate.Bessel
import Foundation.Rung0_Substrate.CLR
import Foundation.Rung0_Substrate.JointCoherenceAscent
import Foundation.Rung0_Substrate.JointCoherenceAscentExtensions
import Foundation.Rung0_Substrate.SettledLattice
import Foundation.Rung0_Substrate.ZeroNNFrontierTheorems
import Foundation.Rung0_Substrate.SpectralLoheNystromDuality
import Foundation.Rung0_Substrate.FaithfulGaugeCoherenceCapital

/-!
# R-X15 Formal Proof Packet — The Ramanujan–Cyclotomic Horizon Law & Galois Orbit Closure

Directly imports `Foundation.Rung0_Substrate.FaithfulGaugeCoherenceCapital` (`18f6765b3`) and
proves the exact mathematical foundations of Experiment R-X15:

1. **Multiplicative Ramanujan–Cyclotomic Tensor-Product Sphere (`S^{φ(N)-1}`):**
   - `ramanujan_cyclotomic_tensor_realization_and_exact_gram`: For ANY finite family of `k ≥ 1`
     pairwise distinct primes `p : Fin k → ℕ` (squarefree modulus `N = ∏ j, p j`), the tensor
     product of centered prime simplices in dimension `φ(N) = ∏ j, (p j - 1)` achieves unit norms
     and exact multiplicative Möbius–Euler / Ramanujan-sum Gram inner product
     `⟨Q(x), Q(y)⟩ = ∏_{p_j ∤ (y - x)} (-1 / (p_j - 1)) = μ(q) / φ(q)` (`q = N / gcd(y - x, N)`).
   - `ramanujan_universal_crowding_ceiling_and_attainment`: For ANY `k ≥ 2` strictly increasing
     primes `p_0 < p_1 < … < p_{k-1}`, EVERY distinct pair `x ≠ y ∈ Fin N` satisfies the
     **prime-count-independent** crowding ceiling `⟨Q(x), Q(y)⟩ ≤ 1 / ((p_0 - 1)(p_1 - 1)) ≤ 1/2`
     (attained identically at `d₀ = ∏_{j ≥ 2} p_j`).
   - `ramanujan_exact_values_z70_z105_z210`: Verified exact ceilings `1/4` (`Z_70`), `1/8`
     (`Z_105`), and `1/2` (`Z_210`, vs direct-sum `383/593 ≈ 0.6459`).

2. **Automatic Orientation-Free `SO(φ(N))` Theorem (Zero Parity Axis Needed):**
   - `kronecker_even_orthogonal_automatic_so`: For ANY orthogonal matrices `A ∈ O(2r)`,
     `B ∈ O(2s)`, and `C ∈ O(m)`, the Kronecker products `A ⊗_K B` and `C ⊗_K (A ⊗_K B)` are
     automatically orthogonal with `det = +1` (unconditionally, even if `det A = -1`, `det B = -1`,
     or `det C = -1`), and preserve exact tensor vector transport. Thus every multiplier
     `m ∈ ℤ_N^×` automatically acts inside `SO(φ(N))` whenever `N` has `≥ 2` distinct odd prime
     factors.

3. **Composite Cyclotomic Witness `ℤ_30 ⊕ ℤ_70` (`32D`) & Shattering the `β = 12` Horizon on `ℤ_210`:**
   - `composite_cyclotomic_z30_oplus_z70_witness_for_z210`: The `32D` weighted composite cyclotomic
     sum `(8/21) G_{30} + (13/21) G_{70}` achieves unit norm and exact off-diagonal ceiling `3/7`
     (`≈ 0.4286 < 1/2 < 383/593`) across all `¬ (210 ∣ d)`.
   - `ramanujan_shatters_beta12_horizon_on_z210`: Whereas direct-sum `ℤ_210` (`c* = 383/593`) lies
     strictly outside the `β = 12` horizon (`deltaLog < 0`), BOTH pure Ramanujan `ℤ_210` (`1/2`)
     AND composite cyclotomic `ℤ_30 ⊕ ℤ_70` (`3/7`) — as well as Ramanujan `ℤ_70` (`1/4`) and
     `ℤ_105` (`1/8`) — lie strictly INSIDE the `β = 12` horizon (`deltaLog > 0`).

4. **Galois Orbit-Dimension Obstruction Theorem & `ℤ_70` Exact Dichotomy:**
   - `galois_orbit_closure_lower_bound`: Any finite subset `S ⊆ ZMod N` closed under `x ↦ -x` and
     a multiplier subgroup `H` that contains a character `k₀` must contain the entire `±H`-orbit of
     `k₀`, forcing `|orb_{±H}(k₀)| ≤ |S|`.
   - `z70_galois_orbit_dichotomy`: Decidable exact proof on `ZMod 70` that under `×11` alone the
     `±`-orbit of `1` has size `6 ≤ 12`; under `⟨×29, ×11⟩` EVERY nonzero `±`-orbit has size
     `≤ 12` (fitting cleanly inside `SO(12)`); whereas under `⟨×3, ×11⟩ = ⟨×3⟩` the `±`-orbit of
     `1` has size `24 > 12` (cannot fit inside any `12D` invariant frequency set) and `48` of the
     `68` nonzero non-involution elements of `ZMod 70` belong to `24D` orbits.

5. **Zero-Work Isometric Dimension Lift (`SO(D₁) ↪ SO(D₂)`) & Conditional Global Dominance:**
   - `zero_work_isometric_dimension_lift`: Lifting `Q ↦ Q ⊕ 0` and `R_a ↦ diag(R_a, R'_a)`
     preserves unit norms, `SO(D₁ + D₂)`, inner products, edge alignments, and
     `Foundation.Rung0.FaithfulGaugeCoherenceCapital.faithfulGaugeCapital` identically (`ΔF = 0`).
   - `cyclotomic_global_quotient_dominance_and_ascent`: Conditional ideal-witness global quotient
     dominance + autonomous zero-work `[0, T]` `MonotoneOn` ascent (`K_e(t) > 0`, `Ẇ ≡ 0`) on
     `Foundation.Rung0.FaithfulGaugeCoherenceCapital.faithfulGaugeCapital` for any separation
     ceiling `c < 1` beyond the exact horizon (instantiated for `Z_70`, `Z_105`, and `Z_210` at
     `β = 12`).
-/

namespace Platonic.PrimeCyclotomicHorizon

open scoped Matrix BigOperators Kronecker
open Matrix Foundation.Rung0
open Foundation.Rung0.JointCoherenceAscent
open Foundation.Rung0.SettledLattice
open Foundation.Rung0.ZeroNNFrontier
open Foundation.Rung0.SpectralLoheNystrom
open Foundation.Rung0.FaithfulGaugeCoherenceCapital

noncomputable section

/-! ## Section 1: Prime Simplex Kernel & Multiplicative Ramanujan–Cyclotomic Tensor Realization -/

/-- Normalized simplex character kernel for a prime `p`:
`χ_p(d) = (1 / (p - 1)) * ∑_{m=1}^{p-1} cos(2π m d / p)`. -/
def primeChar (p d : ℕ) : ℝ :=
  (1 / ((p - 1 : ℕ) : ℝ)) * ∑ m ∈ Finset.Ico 1 p, Real.cos (2 * Real.pi * (m : ℝ) * (d : ℝ) / (p : ℝ))

/-- Constructive `(p - 1)`-dimensional real Fourier-simplex embedding of `ℤ_p`. -/
def primeSimplexVec (p x : ℕ) (i : Fin (p - 1)) : ℝ :=
  if p = 2 then
    (-1 : ℝ) ^ x
  else
    let h := i.1 / 2 + 1
    let θ := 2 * Real.pi * (h : ℝ) * (x : ℝ) / (p : ℝ)
    Real.sqrt (2 / ((p - 1 : ℕ) : ℝ)) * (if i.1 % 2 = 0 then Real.cos θ else Real.sin θ)

/-- Squarefree composite modulus `N(p) = ∏_{j : Fin k} p_j`. -/
def compositeMod {k : ℕ} (p : Fin k → ℕ) : ℕ :=
  ∏ j : Fin k, p j

/-- Multiplicative Ramanujan–Cyclotomic tensor-product spherical vector in dimension
`φ(N) = ∏_{j : Fin k} (p_j - 1)`. -/
def ramanujanTensorVec {k : ℕ} (p : Fin k → ℕ) (x : ℕ) : (∀ j : Fin k, Fin (p j - 1)) → ℝ :=
  fun idx => ∏ j : Fin k, primeSimplexVec (p j) x (idx j)

/-- Exact multiplicative Möbius–Euler / Ramanujan-sum kernel `∏_j χ_{p_j}(d)`. -/
def ramanujanKernel {k : ℕ} (p : Fin k → ℕ) (d : ℕ) : ℝ :=
  ∏ j : Fin k, (if p j ∣ d then (1 : ℝ) else -(1 : ℝ) / ((p j - 1 : ℕ) : ℝ))

private lemma general_prime_cosine_sum {p d : ℕ} (hp : Nat.Prime p) (hd : ¬ (p ∣ d)) :
    ∑ m ∈ Finset.Ico 1 p, Real.cos (2 * Real.pi * (m : ℝ) * (d : ℝ) / (p : ℝ)) = -1 := by
  have hp_pos : (0 : ℝ) < (p : ℝ) := Nat.cast_pos.mpr hp.pos
  set θ : ℝ := 2 * Real.pi * (d : ℝ) / (p : ℝ)
  set ζ : ℂ := Complex.exp ((θ : ℂ) * Complex.I)
  have hζ_ne_one : ζ ≠ 1 := by
    intro h1
    rw [Complex.exp_eq_one_iff] at h1
    obtain ⟨n, hn⟩ := h1
    have hθ_eq : θ = (n : ℝ) * (2 * Real.pi) := by
      have hI : Complex.I ≠ 0 := Complex.I_ne_zero
      have h2 : (θ : ℂ) = ((n : ℂ) * (2 * (Real.pi : ℂ))) := by
        apply mul_right_cancel₀ hI
        calc
          (θ : ℂ) * Complex.I = (n : ℂ) * (2 * (Real.pi : ℂ) * Complex.I) := hn
          _ = ((n : ℂ) * (2 * (Real.pi : ℂ))) * Complex.I := by ring
      have hre := congrArg Complex.re h2
      simpa using hre
    have hdiv : (d : ℝ) = (n : ℝ) * (p : ℝ) := by
      have hpi : (2 * Real.pi : ℝ) ≠ 0 := by positivity
      have h1' : (2 * Real.pi) * ((d : ℝ) / (p : ℝ)) = (2 * Real.pi) * (n : ℝ) := by
        have : θ = (2 * Real.pi) * ((d : ℝ) / (p : ℝ)) := by simp only [θ]; ring
        linarith
      have h2' : (d : ℝ) / (p : ℝ) = (n : ℝ) := mul_left_cancel₀ hpi h1'
      exact (div_eq_iff hp_pos.ne').mp h2'
    have hdivZ : (d : ℤ) = n * (p : ℤ) := by exact_mod_cast hdiv
    have hdvdZ : (p : ℤ) ∣ (d : ℤ) := ⟨n, by linarith⟩
    exact hd (Int.ofNat_dvd.mp hdvdZ)
  have hζ_pow : ζ ^ p = 1 := by
    rw [← Complex.exp_nat_mul]
    have hmul : (p : ℂ) * ((θ : ℂ) * Complex.I) = ((d : ℤ) : ℂ) * (2 * Real.pi * Complex.I) := by
      have hp_ne : (p : ℂ) ≠ 0 := by exact_mod_cast hp.pos.ne'
      simp only [θ, Int.cast_natCast]
      push_cast
      field_simp [hp_ne]
    rw [hmul, Complex.exp_eq_one_iff]
    exact ⟨(d : ℤ), rfl⟩
  have hgeom : ∑ m ∈ Finset.range p, ζ ^ m = 0 := by
    have h := geom_sum_mul ζ p
    rw [hζ_pow, sub_self] at h
    exact (mul_eq_zero.mp h).resolve_right (sub_ne_zero.mpr hζ_ne_one)
  have hsplit : ∑ m ∈ Finset.range p, ζ ^ m = 1 + ∑ m ∈ Finset.Ico 1 p, ζ ^ m := by
    have h0 : (0 : ℕ) ∈ Finset.range p := Finset.mem_range.mpr hp.pos
    rw [← Finset.add_sum_erase _ _ h0, pow_zero]
    congr 1
    apply Finset.sum_congr _ (fun _ _ => rfl)
    ext x
    simp only [Finset.mem_erase, Finset.mem_range, Finset.mem_Ico]
    omega
  have hsum_ico : ∑ m ∈ Finset.Ico 1 p, ζ ^ m = -1 := by
    linear_combination hgeom - hsplit
  have hre := congrArg Complex.re hsum_ico
  rw [Complex.re_sum] at hre
  have hterm : ∀ m ∈ Finset.Ico 1 p, (ζ ^ m).re = Real.cos (2 * Real.pi * (m : ℝ) * (d : ℝ) / (p : ℝ)) := by
    intro m _
    rw [← Complex.exp_nat_mul]
    have harg : (m : ℂ) * ((θ : ℂ) * Complex.I) = (((2 * Real.pi * (m : ℝ) * (d : ℝ) / (p : ℝ)) : ℝ) : ℂ) * Complex.I := by
      simp only [θ]; push_cast; ring
    rw [harg, Complex.exp_ofReal_mul_I_re]
  rw [Finset.sum_congr rfl hterm] at hre
  simpa using hre

lemma primeChar_dvd {p d : ℕ} (hp : Nat.Prime p) (hd : p ∣ d) : primeChar p d = 1 := by
  obtain ⟨q, rfl⟩ := hd
  have hp_pos : (0 : ℝ) < (p : ℝ) := Nat.cast_pos.mpr hp.pos
  have hp1_pos : (0 : ℝ) < ((p - 1 : ℕ) : ℝ) := by
    have := hp.one_lt; exact_mod_cast (show 0 < p - 1 by omega)
  unfold primeChar
  have hcos : ∀ m ∈ Finset.Ico 1 p, Real.cos (2 * Real.pi * (m : ℝ) * ((p * q : ℕ) : ℝ) / (p : ℝ)) = 1 := by
    intro m _
    have harg : 2 * Real.pi * (m : ℝ) * ((p * q : ℕ) : ℝ) / (p : ℝ) = ((m * q : ℕ) : ℝ) * (2 * Real.pi) := by
      push_cast; field_simp [hp_pos.ne']
    rw [harg, Real.cos_nat_mul_two_pi]
  rw [Finset.sum_congr rfl hcos, Finset.sum_const, Nat.card_Ico, nsmul_eq_mul, mul_one]
  field_simp [hp1_pos.ne']

lemma primeChar_not_dvd {p d : ℕ} (hp : Nat.Prime p) (hd : ¬ (p ∣ d)) :
    primeChar p d = -(1 : ℝ) / ((p - 1 : ℕ) : ℝ) := by
  unfold primeChar
  rw [general_prime_cosine_sum hp hd]
  ring

private lemma odd_prime_cosine_half_sum {p d : ℕ} (hp : Nat.Prime p) (hp2 : p ≠ 2) :
    2 * ∑ q ∈ Finset.range ((p - 1) / 2),
      Real.cos (2 * Real.pi * ((q + 1 : ℕ) : ℝ) * (d : ℝ) / (p : ℝ)) =
    ∑ m ∈ Finset.Ico 1 p, Real.cos (2 * Real.pi * (m : ℝ) * (d : ℝ) / (p : ℝ)) := by
  have hp_odd : p % 2 = 1 := by
    rcases hp.eq_two_or_odd with rfl | hodd
    · exact (hp2 rfl).elim
    · exact hodd
  set H : ℕ := (p - 1) / 2
  have h2H : 2 * H + 1 = p := by omega
  rw [← Finset.sum_Ico_consecutive (f := fun m => Real.cos (2 * Real.pi * (m : ℝ) * (d : ℝ) / (p : ℝ)))
    (by omega : 1 ≤ H + 1) (by omega : H + 1 ≤ p)]
  have hleft :
      ∑ m ∈ Finset.Ico 1 (H + 1), Real.cos (2 * Real.pi * (m : ℝ) * (d : ℝ) / (p : ℝ)) =
      ∑ q ∈ Finset.range H, Real.cos (2 * Real.pi * ((q + 1 : ℕ) : ℝ) * (d : ℝ) / (p : ℝ)) := by
    refine Finset.sum_bij (fun m _ => m - 1) ?_ ?_ ?_ ?_
    · intro m hm; rw [Finset.mem_Ico] at hm; rw [Finset.mem_range]; omega
    · intro m₁ hm₁ m₂ hm₂ heq; rw [Finset.mem_Ico] at hm₁ hm₂; omega
    · intro q hq; rw [Finset.mem_range] at hq
      exact ⟨q + 1, Finset.mem_Ico.mpr ⟨by omega, by omega⟩, by omega⟩
    · intro m hm; rw [Finset.mem_Ico] at hm
      have : m - 1 + 1 = m := by omega
      rw [this]
  have hright :
      ∑ m ∈ Finset.Ico (H + 1) p, Real.cos (2 * Real.pi * (m : ℝ) * (d : ℝ) / (p : ℝ)) =
      ∑ q ∈ Finset.range H, Real.cos (2 * Real.pi * ((q + 1 : ℕ) : ℝ) * (d : ℝ) / (p : ℝ)) := by
    refine Finset.sum_bij (fun m _ => p - m - 1) ?_ ?_ ?_ ?_
    · intro m hm; rw [Finset.mem_Ico] at hm; rw [Finset.mem_range]; omega
    · intro m₁ hm₁ m₂ hm₂ heq; rw [Finset.mem_Ico] at hm₁ hm₂; omega
    · intro q hq; rw [Finset.mem_range] at hq
      exact ⟨p - (q + 1), Finset.mem_Ico.mpr ⟨by omega, by omega⟩, by omega⟩
    · intro m hm; rw [Finset.mem_Ico] at hm
      have hsub : p - m - 1 + 1 = p - m := by omega
      rw [hsub]
      have hp_pos : (0 : ℝ) < (p : ℝ) := Nat.cast_pos.mpr hp.pos
      have hcast : ((p - m : ℕ) : ℝ) = (p : ℝ) - (m : ℝ) := Nat.cast_sub (by omega)
      have harg : 2 * Real.pi * ((p - m : ℕ) : ℝ) * (d : ℝ) / (p : ℝ) =
          -(2 * Real.pi * (m : ℝ) * (d : ℝ) / (p : ℝ)) + (d : ℝ) * (2 * Real.pi) := by
        rw [hcast]; field_simp [hp_pos.ne']; ring
      rw [harg, Real.cos_add_nat_mul_two_pi, Real.cos_neg]
  rw [hleft, hright]; ring

private lemma sum_range_two_mul {α : Type*} [AddCommMonoid α] (f : ℕ → α) :
    ∀ H : ℕ, ∑ n ∈ Finset.range (2 * H), f n = ∑ q ∈ Finset.range H, (f (2 * q) + f (2 * q + 1))
  | 0 => by simp
  | H + 1 => by
    have h1 : 2 * (H + 1) = 2 * H + 1 + 1 := by omega
    rw [h1, Finset.sum_range_succ, Finset.sum_range_succ, sum_range_two_mul f H, Finset.sum_range_succ, add_assoc]

/-- **THEOREM 1 — PRIME SIMPLEX INNER PRODUCT IDENTITY.** -/
theorem prime_simplex_gram_eq_primeChar {p : ℕ} (hp : Nat.Prime p) (x y : ℕ) (hxy : x ≤ y) :
    dot (primeSimplexVec p x) (primeSimplexVec p y) =
      (if p ∣ (y - x) then (1 : ℝ) else -(1 : ℝ) / ((p - 1 : ℕ) : ℝ)) := by
  have hchar : dot (primeSimplexVec p x) (primeSimplexVec p y) = primeChar p (y - x) := by
    set d : ℕ := y - x
    have hy : y = x + d := (Nat.add_sub_of_le hxy).symm
    have hyr : (y : ℝ) = (x : ℝ) + (d : ℝ) := by exact_mod_cast hy
    by_cases hp2 : p = 2
    · subst hp2
      unfold dot primeSimplexVec primeChar
      simp only [Fin.sum_univ_one, ↓reduceIte, Nat.reduceSub, Nat.cast_one, div_one, one_mul]
      have hico : (Finset.Ico 1 2 : Finset ℕ) = {1} := by decide
      rw [hico, Finset.sum_singleton]
      have hpow : ((-1 : ℝ) ^ x) * ((-1 : ℝ) ^ y) = (-1 : ℝ) ^ d := by
        rw [hy, pow_add, ← mul_assoc, ← mul_pow]; norm_num
      have hcos : Real.cos (2 * Real.pi * (1 : ℕ) * (d : ℝ) / (2 : ℕ)) = (-1 : ℝ) ^ d := by
        have : 2 * Real.pi * ((1 : ℕ) : ℝ) * (d : ℝ) / ((2 : ℕ) : ℝ) = (d : ℝ) * Real.pi := by
          push_cast; ring
        rw [this, Real.cos_nat_mul_pi]
      rw [hpow, hcos]
    · have hp_odd : p % 2 = 1 := by
        rcases hp.eq_two_or_odd with rfl | hodd
        · exact (hp2 rfl).elim
        · exact hodd
      set H : ℕ := (p - 1) / 2
      have hp1_eq : p - 1 = 2 * H := by omega
      have hp1_pos : (0 : ℝ) < ((p - 1 : ℕ) : ℝ) := by
        have := hp.one_lt; exact_mod_cast (show 0 < p - 1 by omega)
      have hsq : Real.sqrt (2 / ((p - 1 : ℕ) : ℝ)) ^ 2 = 2 / ((p - 1 : ℕ) : ℝ) :=
        Real.sq_sqrt (by positivity)
      unfold dot
      have hsum_fin :
          ∑ i : Fin (p - 1), primeSimplexVec p x i * primeSimplexVec p y i =
          ∑ q ∈ Finset.range H,
            (2 / ((p - 1 : ℕ) : ℝ)) * Real.cos (2 * Real.pi * ((q + 1 : ℕ) : ℝ) * (d : ℝ) / (p : ℝ)) := by
        have hrange :
            ∑ i : Fin (p - 1), primeSimplexVec p x i * primeSimplexVec p y i =
            ∑ n ∈ Finset.range (2 * H),
              (if hn : n < p - 1 then primeSimplexVec p x ⟨n, hn⟩ * primeSimplexVec p y ⟨n, hn⟩ else 0) := by
          rw [← hp1_eq]
          calc
            ∑ i : Fin (p - 1), primeSimplexVec p x i * primeSimplexVec p y i
                = ∑ i : Fin (p - 1),
                    (if hn : i.1 < p - 1 then primeSimplexVec p x ⟨i.1, hn⟩ * primeSimplexVec p y ⟨i.1, hn⟩ else 0) := by
                  refine Finset.sum_congr rfl fun i _ => by simp [i.2]
            _ = ∑ n ∈ Finset.range (p - 1),
                  (if hn : n < p - 1 then primeSimplexVec p x ⟨n, hn⟩ * primeSimplexVec p y ⟨n, hn⟩ else 0) :=
                  Fin.sum_univ_eq_sum_range (fun n =>
                    if hn : n < p - 1 then primeSimplexVec p x ⟨n, hn⟩ * primeSimplexVec p y ⟨n, hn⟩ else 0) (p - 1)
        rw [hrange, sum_range_two_mul]
        refine Finset.sum_congr rfl fun q hq => ?_
        rw [Finset.mem_range] at hq
        have h0 : 2 * q < p - 1 := by omega
        have h1 : 2 * q + 1 < p - 1 := by omega
        simp only [h0, h1, ↓reduceDIte, primeSimplexVec, hp2, ↓reduceIte]
        have hd0 : (2 * q) / 2 = q := by omega
        have hd1 : (2 * q + 1) / 2 = q := by omega
        have hm0 : (2 * q) % 2 = 0 := by omega
        have hm1 : (2 * q + 1) % 2 = 1 := by omega
        simp only [hd0, hd1, hm0, hm1, ↓reduceIte, one_ne_zero]
        set θx : ℝ := 2 * Real.pi * ((q + 1 : ℕ) : ℝ) * (x : ℝ) / (p : ℝ)
        set θy : ℝ := 2 * Real.pi * ((q + 1 : ℕ) : ℝ) * (y : ℝ) / (p : ℝ)
        have hsub : θy - θx = 2 * Real.pi * ((q + 1 : ℕ) : ℝ) * (d : ℝ) / (p : ℝ) := by
          simp only [θx, θy, hyr]; ring
        have htrig : Real.cos θx * Real.cos θy + Real.sin θx * Real.sin θy = Real.cos (θy - θx) := by
          rw [Real.cos_sub]; ring
        calc
          Real.sqrt (2 / ((p - 1 : ℕ) : ℝ)) * Real.cos θx * (Real.sqrt (2 / ((p - 1 : ℕ) : ℝ)) * Real.cos θy) +
          Real.sqrt (2 / ((p - 1 : ℕ) : ℝ)) * Real.sin θx * (Real.sqrt (2 / ((p - 1 : ℕ) : ℝ)) * Real.sin θy)
              = Real.sqrt (2 / ((p - 1 : ℕ) : ℝ)) ^ 2 * (Real.cos θx * Real.cos θy + Real.sin θx * Real.sin θy) := by ring
          _ = (2 / ((p - 1 : ℕ) : ℝ)) * Real.cos (2 * Real.pi * ((q + 1 : ℕ) : ℝ) * (d : ℝ) / (p : ℝ)) := by
              rw [hsq, htrig, hsub]
      rw [hsum_fin, ← Finset.mul_sum]
      have hhalf := odd_prime_cosine_half_sum (d := d) hp hp2
      unfold primeChar
      calc
        (2 / ((p - 1 : ℕ) : ℝ)) * ∑ q ∈ Finset.range H,
            Real.cos (2 * Real.pi * ((q + 1 : ℕ) : ℝ) * (d : ℝ) / (p : ℝ))
            = (1 / ((p - 1 : ℕ) : ℝ)) * (2 * ∑ q ∈ Finset.range H,
                Real.cos (2 * Real.pi * ((q + 1 : ℕ) : ℝ) * (d : ℝ) / (p : ℝ))) := by ring
        _ = (1 / ((p - 1 : ℕ) : ℝ)) * ∑ m ∈ Finset.Ico 1 p,
                Real.cos (2 * Real.pi * (m : ℝ) * (d : ℝ) / (p : ℝ)) := by rw [hhalf]
  rw [hchar]
  split_ifs with h
  · exact primeChar_dvd hp h
  · exact primeChar_not_dvd hp h

/-- **THEOREM 2 — MULTIPLICATIVE RAMANUJAN–CYCLOTOMIC SPHERE REALIZATION & EXACT GRAM IDENTITY.**
For ANY finite family of `k ≥ 1` primes `p : Fin k → ℕ`:
1. The tensor ambient dimension equals Euler's totient product `∏ j, (p j - 1)`.
2. Every site vector `ramanujanTensorVec p x` has exact unit norm (`normSq = 1`).
3. For all `x ≤ y`, the exact inner product equals the multiplicative Möbius–Euler / Ramanujan-sum
   kernel `ramanujanKernel p (y - x) = ∏_{p_j ∤ (y - x)} (-1 / (p_j - 1)) = (-1)^{|S|} / ∏_{j ∈ S} (p_j - 1)`. -/
theorem ramanujan_cyclotomic_tensor_realization_and_exact_gram {k : ℕ}
    (p : Fin k → ℕ) (hprime : ∀ j, Nat.Prime (p j)) :
    (Fintype.card (∀ j : Fin k, Fin (p j - 1)) = ∏ j : Fin k, (p j - 1)) ∧
    (∀ x y : ℕ, x ≤ y →
      ∑ idx : (∀ j : Fin k, Fin (p j - 1)),
        ramanujanTensorVec p x idx * ramanujanTensorVec p y idx =
      ramanujanKernel p (y - x)) ∧
    (∀ x : ℕ,
      ∑ idx : (∀ j : Fin k, Fin (p j - 1)), (ramanujanTensorVec p x idx) ^ 2 = 1) ∧
    (∀ d : ℕ,
      let S := Finset.univ.filter (fun j : Fin k => ¬ (p j ∣ d))
      ramanujanKernel p d = ((-1 : ℝ) ^ S.card) / ∏ j ∈ S, ((p j - 1 : ℕ) : ℝ)) := by
  have hinner : ∀ x y : ℕ, x ≤ y →
      ∑ idx : (∀ j : Fin k, Fin (p j - 1)),
        ramanujanTensorVec p x idx * ramanujanTensorVec p y idx =
      ramanujanKernel p (y - x) := by
    intro x y hxy
    have hmul : ∀ idx : (∀ j : Fin k, Fin (p j - 1)),
        ramanujanTensorVec p x idx * ramanujanTensorVec p y idx =
        ∏ j : Fin k, (primeSimplexVec (p j) x (idx j) * primeSimplexVec (p j) y (idx j)) := by
      intro idx
      unfold ramanujanTensorVec
      rw [← Finset.prod_mul_distrib]
    simp_rw [hmul]
    rw [← Fintype.prod_sum (fun (j : Fin k) (i : Fin (p j - 1)) =>
      primeSimplexVec (p j) x i * primeSimplexVec (p j) y i)]
    unfold ramanujanKernel
    refine Finset.prod_congr rfl fun j _ => ?_
    exact prime_simplex_gram_eq_primeChar (hprime j) x y hxy
  refine ⟨?_, hinner, ?_, ?_⟩
  · simp [Fintype.card_pi, Fintype.card_fin]
  · intro x
    have h := hinner x x le_rfl
    simp only [Nat.sub_self, sq] at h ⊢
    rw [h]
    unfold ramanujanKernel
    refine Finset.prod_eq_one fun j _ => by simp
  · intro d
    dsimp only
    set S : Finset (Fin k) := Finset.univ.filter (fun j : Fin k => ¬ (p j ∣ d))
    unfold ramanujanKernel
    have hsplit := Finset.prod_filter_mul_prod_filter_not (Finset.univ : Finset (Fin k))
      (fun j => ¬ (p j ∣ d))
      (fun j => if p j ∣ d then (1 : ℝ) else -(1 : ℝ) / ((p j - 1 : ℕ) : ℝ))
    have hrest :
        ∏ j ∈ Finset.univ.filter (fun j : Fin k => ¬ ¬ (p j ∣ d)),
          (if p j ∣ d then (1 : ℝ) else -(1 : ℝ) / ((p j - 1 : ℕ) : ℝ)) = 1 := by
      refine Finset.prod_eq_one fun j hj => ?_
      rw [Finset.mem_filter] at hj
      have hdvd : p j ∣ d := not_not.mp hj.2
      simp [hdvd]
    have hS :
        ∏ j ∈ S, (if p j ∣ d then (1 : ℝ) else -(1 : ℝ) / ((p j - 1 : ℕ) : ℝ)) =
        ∏ j ∈ S, (-(1 : ℝ) / ((p j - 1 : ℕ) : ℝ)) := by
      refine Finset.prod_congr rfl fun j hj => ?_
      rw [Finset.mem_filter] at hj
      simp [hj.2]
    rw [← hsplit, hrest, mul_one, hS, Finset.prod_div_distrib, Finset.prod_const]

private lemma composite_dvd_iff_forall_prime {k : ℕ} (p : Fin k → ℕ)
    (hprime : ∀ j, Nat.Prime (p j)) (hinj : Function.Injective p) (d : ℕ) :
    compositeMod p ∣ d ↔ ∀ j : Fin k, p j ∣ d := by
  unfold compositeMod
  constructor
  · intro h j
    exact dvd_trans (Finset.dvd_prod_of_mem p (Finset.mem_univ j)) h
  · intro h
    suffices ∀ S : Finset (Fin k), (∏ j ∈ S, p j) ∣ d from this Finset.univ
    intro S
    induction S using Finset.induction_on with
    | empty => simp
    | @insert a s ha ih =>
      rw [Finset.prod_insert ha]
      have hcop : Nat.Coprime (p a) (∏ j ∈ s, p j) :=
        Nat.Coprime.prod_right fun j hj =>
          (Nat.coprime_primes (hprime a) (hprime j)).mpr fun heq => ha (hinj heq ▸ hj)
      exact hcop.mul_dvd_of_dvd_of_dvd (h a) ih

/-- **THEOREM 3 — UNIVERSAL PRIME-COUNT-INDEPENDENT RAMANUJAN CROWDING CEILING & ATTAINMENT.**
For ANY `k ≥ 2` strictly increasing primes `p_0 < p_1 < … < p_{k-1}` (squarefree `N = ∏ p_j`):
1. For EVERY `d : ℕ` not divisible by `N`,
   `ramanujanKernel p d ≤ 1 / ((p_0 - 1) * (p_1 - 1)) ≤ 1 / 2` — independent of the prime count `k`!
2. For EVERY distinct `x ≠ y ∈ Fin N`, the tensor-sphere inner product is bounded by
   `1 / ((p_0 - 1) * (p_1 - 1)) ≤ 1 / 2`.
3. **Exact Attainment:** At the explicit CRT step `d₀ = ∏_{j ≥ 2} p_j` (`0 < d₀ < N`),
   `ramanujanKernel p d₀ = 1 / ((p_0 - 1) * (p_1 - 1))`. -/
theorem ramanujan_universal_crowding_ceiling_and_attainment {k : ℕ} (hk : 2 ≤ k)
    (p : Fin k → ℕ) (hprime : ∀ j, Nat.Prime (p j)) (hmono : StrictMono p) :
    let j0 : Fin k := ⟨0, by omega⟩
    let j1 : Fin k := ⟨1, by omega⟩
    let c_ram : ℝ := 1 / (((p j0 - 1 : ℕ) : ℝ) * ((p j1 - 1 : ℕ) : ℝ))
    (c_ram ≤ 1 / 2) ∧
    (∀ d : ℕ, ¬ (compositeMod p ∣ d) → ramanujanKernel p d ≤ c_ram) ∧
    (∀ x y : Fin (compositeMod p), x ≠ y →
      ∑ idx : (∀ j : Fin k, Fin (p j - 1)),
        ramanujanTensorVec p x.1 idx * ramanujanTensorVec p y.1 idx ≤ c_ram) ∧
    (let d0 : ℕ := ∏ j ∈ (Finset.univ.erase j0).erase j1, p j
     0 < d0 ∧ d0 < compositeMod p ∧ ramanujanKernel p d0 = c_ram) := by
  set j0 : Fin k := ⟨0, by omega⟩
  set j1 : Fin k := ⟨1, by omega⟩
  have hj01 : j0 ≠ j1 := by simp [j0, j1]
  have hp0 : 2 ≤ p j0 := (hprime j0).two_le
  have hp01 : p j0 < p j1 := hmono (show j0 < j1 by simp [j0, j1, Fin.lt_def])
  have hp1_ge3 : 3 ≤ p j1 := by omega
  have hp0m1_pos : (0 : ℝ) < ((p j0 - 1 : ℕ) : ℝ) := by exact_mod_cast (show 0 < p j0 - 1 by omega)
  have hp1m1_pos : (0 : ℝ) < ((p j1 - 1 : ℕ) : ℝ) := by exact_mod_cast (show 0 < p j1 - 1 by omega)
  have hc_le_half : 1 / (((p j0 - 1 : ℕ) : ℝ) * ((p j1 - 1 : ℕ) : ℝ)) ≤ 1 / 2 := by
    have hge2 : (2 : ℝ) ≤ ((p j0 - 1 : ℕ) : ℝ) * ((p j1 - 1 : ℕ) : ℝ) := by
      have h1 : (1 : ℝ) ≤ ((p j0 - 1 : ℕ) : ℝ) := by exact_mod_cast (show 1 ≤ p j0 - 1 by omega)
      have h2 : (2 : ℝ) ≤ ((p j1 - 1 : ℕ) : ℝ) := by exact_mod_cast (show 2 ≤ p j1 - 1 by omega)
      nlinarith
    exact one_div_le_one_div_of_le (by norm_num) hge2
  have hbound : ∀ d : ℕ, ¬ (compositeMod p ∣ d) →
      ramanujanKernel p d ≤ 1 / (((p j0 - 1 : ℕ) : ℝ) * ((p j1 - 1 : ℕ) : ℝ)) := by
    intro d hndvd
    have hfac := (ramanujan_cyclotomic_tensor_realization_and_exact_gram p hprime).2.2.2 d
    dsimp only at hfac
    set S : Finset (Fin k) := Finset.univ.filter (fun j : Fin k => ¬ (p j ∣ d))
    have hS_ne : S.Nonempty := by
      by_contra hempty
      rw [Finset.not_nonempty_iff_eq_empty] at hempty
      have hall : ∀ j : Fin k, p j ∣ d := by
        intro j
        by_contra hnj
        have : j ∈ S := Finset.mem_filter.mpr ⟨Finset.mem_univ j, hnj⟩
        rw [hempty] at this
        exact Finset.notMem_empty j this
      exact hndvd ((composite_dvd_iff_forall_prime p hprime hmono.injective d).mpr hall)
    have hprod_pos : 0 < ∏ j ∈ S, ((p j - 1 : ℕ) : ℝ) := by
      refine Finset.prod_pos fun j _ => ?_
      have := (hprime j).one_lt
      exact_mod_cast (show 0 < p j - 1 by omega)
    rw [hfac]
    by_cases h1 : S.card = 1
    · rw [h1, pow_one]
      have hneg : (-1 : ℝ) / ∏ j ∈ S, ((p j - 1 : ℕ) : ℝ) < 0 :=
        div_neg_of_neg_of_pos (by norm_num) hprod_pos
      have hc_pos : 0 < 1 / (((p j0 - 1 : ℕ) : ℝ) * ((p j1 - 1 : ℕ) : ℝ)) := by positivity
      linarith
    · have hcard2 : 2 ≤ S.card := by
        have := Finset.one_le_card.mpr hS_ne
        omega
      obtain ⟨a, ha, b, hb, hab⟩ := Finset.one_lt_card.mp (by omega : 1 < S.card)
      -- Order a, b so a < b; then j0 ≤ a and j1 ≤ b!
      have hpair : ∃ u v : Fin k, u ∈ S ∧ v ∈ S ∧ u < v := by
        rcases lt_or_gt_of_ne hab with hlt | hgt
        · exact ⟨a, b, ha, hb, hlt⟩
        · exact ⟨b, a, hb, ha, hgt⟩
      obtain ⟨u, v, hu, hv, huv⟩ := hpair
      have hj0_le_u : j0 ≤ u := by simp [j0, Fin.le_def]
      have hj1_le_v : j1 ≤ v := by
        have hu0 : 0 ≤ u.1 := Nat.zero_le _
        have huv1 : u.1 < v.1 := huv
        simp only [j1, Fin.le_def]; omega
      have hpu : ((p j0 - 1 : ℕ) : ℝ) ≤ ((p u - 1 : ℕ) : ℝ) := by
        have := hmono.monotone hj0_le_u
        exact_mod_cast (show p j0 - 1 ≤ p u - 1 by omega)
      have hpv : ((p j1 - 1 : ℕ) : ℝ) ≤ ((p v - 1 : ℕ) : ℝ) := by
        have := hmono.monotone hj1_le_v
        exact_mod_cast (show p j1 - 1 ≤ p v - 1 by omega)
      have hsub : ({u, v} : Finset (Fin k)) ⊆ S := by
        intro z hz; simp only [Finset.mem_insert, Finset.mem_singleton] at hz
        rcases hz with rfl | rfl <;> assumption
      have hge_uv : ((p u - 1 : ℕ) : ℝ) * ((p v - 1 : ℕ) : ℝ) ≤ ∏ j ∈ S, ((p j - 1 : ℕ) : ℝ) := by
        have h1_le : ∀ j ∈ S, (1 : ℝ) ≤ ((p j - 1 : ℕ) : ℝ) := fun j _ => by
          have := (hprime j).two_le; exact_mod_cast (show 1 ≤ p j - 1 by omega)
        have hsplit := Finset.prod_sdiff hsub (f := fun j : Fin k => ((p j - 1 : ℕ) : ℝ))
        have hsdiff_ge1 : (1 : ℝ) ≤ ∏ j ∈ S \ {u, v}, ((p j - 1 : ℕ) : ℝ) :=
          Finset.one_le_prod fun j hj => h1_le j (Finset.mem_sdiff.mp hj).1
        have huv_prod : ∏ j ∈ ({u, v} : Finset (Fin k)), ((p j - 1 : ℕ) : ℝ) =
            ((p u - 1 : ℕ) : ℝ) * ((p v - 1 : ℕ) : ℝ) := by
          rw [Finset.prod_pair (ne_of_lt huv)]
        have huv_pos : 0 < ((p u - 1 : ℕ) : ℝ) * ((p v - 1 : ℕ) : ℝ) := by
          have := (hprime u).one_lt; have := (hprime v).one_lt
          have : (0 : ℝ) < ((p u - 1 : ℕ) : ℝ) := by exact_mod_cast (show 0 < p u - 1 by omega)
          have : (0 : ℝ) < ((p v - 1 : ℕ) : ℝ) := by exact_mod_cast (show 0 < p v - 1 by omega)
          positivity
        nlinarith [hsplit, hsdiff_ge1, huv_prod]
      have hdenom_ge : ((p j0 - 1 : ℕ) : ℝ) * ((p j1 - 1 : ℕ) : ℝ) ≤ ∏ j ∈ S, ((p j - 1 : ℕ) : ℝ) := by
        have h1 : ((p j0 - 1 : ℕ) : ℝ) * ((p j1 - 1 : ℕ) : ℝ) ≤ ((p u - 1 : ℕ) : ℝ) * ((p v - 1 : ℕ) : ℝ) :=
          mul_le_mul hpu hpv hp1m1_pos.le (le_trans hp0m1_pos.le hpu)
        linarith
      have hnum_le : (-1 : ℝ) ^ S.card ≤ 1 := by
        rcases Nat.even_or_odd S.card with ⟨r, hr⟩ | ⟨r, hr⟩
        · rw [hr, show r + r = 2 * r by omega, pow_mul]; norm_num
        · rw [hr, pow_succ, pow_mul]; norm_num
      calc
        ((-1 : ℝ) ^ S.card) / ∏ j ∈ S, ((p j - 1 : ℕ) : ℝ)
            ≤ 1 / ∏ j ∈ S, ((p j - 1 : ℕ) : ℝ) := div_le_div_of_nonneg_right hnum_le hprod_pos.le
        _ ≤ 1 / (((p j0 - 1 : ℕ) : ℝ) * ((p j1 - 1 : ℕ) : ℝ)) :=
            one_div_le_one_div_of_le (by positivity) hdenom_ge
  refine ⟨hc_le_half, hbound, ?_, ?_⟩
  · intro x y hxy
    have hinner := (ramanujan_cyclotomic_tensor_realization_and_exact_gram p hprime).2.1
    rcases lt_or_gt_of_ne (Fin.val_ne_of_ne hxy) with hlt | hgt
    · rw [hinner x.1 y.1 hlt.le]
      exact hbound (y.1 - x.1) (Nat.not_dvd_of_pos_of_lt (Nat.sub_pos_of_lt hlt)
        (lt_of_le_of_lt (Nat.sub_le _ _) y.2))
    · have hsym :
          ∑ idx : (∀ j : Fin k, Fin (p j - 1)), ramanujanTensorVec p x.1 idx * ramanujanTensorVec p y.1 idx =
          ∑ idx : (∀ j : Fin k, Fin (p j - 1)), ramanujanTensorVec p y.1 idx * ramanujanTensorVec p x.1 idx :=
        Finset.sum_congr rfl fun _ _ => mul_comm _ _
      rw [hsym, hinner y.1 x.1 hgt.le]
      exact hbound (x.1 - y.1) (Nat.not_dvd_of_pos_of_lt (Nat.sub_pos_of_lt hgt)
        (lt_of_le_of_lt (Nat.sub_le _ _) x.2))
  · dsimp only
    set T : Finset (Fin k) := (Finset.univ.erase j0).erase j1
    set d0 : ℕ := ∏ j ∈ T, p j
    have hd0_pos : 0 < d0 := Finset.prod_pos fun j _ => (hprime j).pos
    have hmod_eq : compositeMod p = p j0 * (p j1 * d0) := by
      unfold compositeMod
      have h1 : j0 ∈ (Finset.univ : Finset (Fin k)) := Finset.mem_univ j0
      have h2 : j1 ∈ (Finset.univ : Finset (Fin k)).erase j0 :=
        Finset.mem_erase.mpr ⟨hj01.symm, Finset.mem_univ j1⟩
      rw [← Finset.mul_prod_erase _ p h1, ← Finset.mul_prod_erase _ p h2]
    have hd0_lt : d0 < compositeMod p := by
      rw [hmod_eq]
      have hmul : 2 ≤ p j0 * p j1 := by nlinarith
      nlinarith
    have hnot_dvd : ∀ j : Fin k, (j = j0 ∨ j = j1) → ¬ (p j ∣ d0) := by
      intro j hj hdvd
      have hmem : ∃ i ∈ T, p j ∣ p i := (Prime.dvd_finsetProd_iff (hprime j).prime _).mp hdvd
      obtain ⟨i, hiT, hpi⟩ := hmem
      have heq : p j = p i := ((Nat.prime_dvd_prime_iff_eq (hprime j) (hprime i)).mp hpi)
      have hji : j = i := hmono.injective heq
      subst hji
      rcases hj with rfl | rfl
      · exact (Finset.mem_erase.mp (Finset.mem_erase.mp hiT).2).1 rfl
      · exact (Finset.mem_erase.mp hiT).1 rfl
    have hker : ramanujanKernel p d0 = 1 / (((p j0 - 1 : ℕ) : ℝ) * ((p j1 - 1 : ℕ) : ℝ)) := by
      unfold ramanujanKernel
      have h1 : j0 ∈ (Finset.univ : Finset (Fin k)) := Finset.mem_univ j0
      have h2 : j1 ∈ (Finset.univ : Finset (Fin k)).erase j0 :=
        Finset.mem_erase.mpr ⟨hj01.symm, Finset.mem_univ j1⟩
      rw [← Finset.mul_prod_erase _ _ h1, ← Finset.mul_prod_erase _ _ h2]
      have hrest : ∏ j ∈ T, (if p j ∣ d0 then (1 : ℝ) else -(1 : ℝ) / ((p j - 1 : ℕ) : ℝ)) = 1 := by
        refine Finset.prod_eq_one fun j hj => ?_
        have hdvd : p j ∣ d0 := Finset.dvd_prod_of_mem p hj
        simp [hdvd]
      rw [hrest, mul_one, if_neg (hnot_dvd j0 (Or.inl rfl)), if_neg (hnot_dvd j1 (Or.inr rfl))]
      ring
    exact ⟨hd0_pos, hd0_lt, hker⟩

/-- **THEOREM 4 — EXACT RAMANUJAN CROWDING CEILINGS ON `Z_70`, `Z_105`, `Z_210`.** -/
theorem ramanujan_exact_values_z70_z105_z210 :
    (1 / (((2 - 1 : ℕ) : ℝ) * ((5 - 1 : ℕ) : ℝ)) = (1 : ℝ) / 4) ∧
    (1 / (((3 - 1 : ℕ) : ℝ) * ((5 - 1 : ℕ) : ℝ)) = (1 : ℝ) / 8) ∧
    (1 / (((2 - 1 : ℕ) : ℝ) * ((3 - 1 : ℕ) : ℝ)) = (1 : ℝ) / 2) ∧
    ((2 - 1) * (5 - 1) * (7 - 1) = 24) ∧
    ((3 - 1) * (5 - 1) * (7 - 1) = 48) ∧
    ((2 - 1) * (3 - 1) * (5 - 1) * (7 - 1) = 48) := by
  norm_num

/-! ## Section 2: Automatic Orientation-Free `SO(φ(N))` Theorem (Zero Parity Axis) -/

/-- **THEOREM 5 — AUTOMATIC `SO(φ(N))` KRONECKER THEOREM (ZERO PARITY AXIS NEEDED).**
For ANY orthogonal matrices `A ∈ O(2r)`, `B ∈ O(2s)` (both even-dimensional!), and ANY third
orthogonal factor `C ∈ O(m)`:
1. `A ⊗_K B` is orthogonal AND automatically has `det (A ⊗_K B) = +1`, unconditionally even when
   `det A = -1` or `det B = -1`.
2. `C ⊗_K (A ⊗_K B)` is ALSO orthogonal AND automatically has `det = +1` (covering every even or
   odd squarefree modulus `N` with at least two distinct odd prime factors, e.g. `Z_30, Z_42, Z_66,
   Z_70, Z_105, Z_210`).
3. Exact tensor transport: `(A ⊗_K B) *ᵥ (u ⊗ v) = (A *ᵥ u) ⊗ (B *ᵥ v)`. -/
theorem kronecker_even_orthogonal_automatic_so {r s m : ℕ}
    (A : Matrix (Fin (2 * r)) (Fin (2 * r)) ℝ)
    (B : Matrix (Fin (2 * s)) (Fin (2 * s)) ℝ)
    (C : Matrix (Fin m) (Fin m) ℝ)
    (hA : Aᵀ * A = 1) (hB : Bᵀ * B = 1) (hC : Cᵀ * C = 1)
    (u : Fin (2 * r) → ℝ) (v : Fin (2 * s) → ℝ) :
    ((A ⊗ₖ B)ᵀ * (A ⊗ₖ B) = 1) ∧
    ((A ⊗ₖ B).det = 1) ∧
    ((C ⊗ₖ (A ⊗ₖ B))ᵀ * (C ⊗ₖ (A ⊗ₖ B)) = 1) ∧
    ((C ⊗ₖ (A ⊗ₖ B)).det = 1) ∧
    (∀ i j, ((A ⊗ₖ B) *ᵥ fun p => u p.1 * v p.2) (i, j) = (A *ᵥ u) i * (B *ᵥ v) j) := by
  have hdetA : A.det ^ 2 = 1 := by
    have h := congrArg Matrix.det hA
    rw [Matrix.det_mul, Matrix.det_transpose, Matrix.det_one] at h
    nlinarith
  have hdetB : B.det ^ 2 = 1 := by
    have h := congrArg Matrix.det hB
    rw [Matrix.det_mul, Matrix.det_transpose, Matrix.det_one] at h
    nlinarith
  have hdetC : C.det ^ 2 = 1 := by
    have h := congrArg Matrix.det hC
    rw [Matrix.det_mul, Matrix.det_transpose, Matrix.det_one] at h
    nlinarith
  have horth_AB : (A ⊗ₖ B)ᵀ * (A ⊗ₖ B) = 1 := by
    rw [← Matrix.kroneckerMap_transpose, ← Matrix.mul_kronecker_mul, hA, hB, Matrix.one_kronecker_one]
  have hdet_AB : (A ⊗ₖ B).det = 1 := by
    rw [Matrix.det_kronecker]
    simp only [Fintype.card_fin]
    rw [pow_mul, pow_mul, hdetA, hdetB, one_pow, one_pow, mul_one]
  have horth_CAB : (C ⊗ₖ (A ⊗ₖ B))ᵀ * (C ⊗ₖ (A ⊗ₖ B)) = 1 := by
    rw [← Matrix.kroneckerMap_transpose, ← Matrix.mul_kronecker_mul, hC, horth_AB, Matrix.one_kronecker_one]
  have hdet_CAB : (C ⊗ₖ (A ⊗ₖ B)).det = 1 := by
    rw [Matrix.det_kronecker, hdet_AB, one_pow, mul_one]
    simp only [Fintype.card_prod, Fintype.card_fin]
    have hcard : 2 * r * (2 * s) = 2 * (r * (2 * s)) := by ring
    rw [hcard, pow_mul, hdetC, one_pow]
  refine ⟨horth_AB, hdet_AB, horth_CAB, hdet_CAB, ?_⟩
  intro i j
  simp only [Matrix.mulVec, dotProduct, Matrix.kroneckerMap_apply, Fintype.sum_prod_type]
  calc
    ∑ a : Fin (2 * r), ∑ b : Fin (2 * s), A i a * B j b * (u a * v b)
        = ∑ a : Fin (2 * r), (A i a * u a) * ∑ b : Fin (2 * s), B j b * v b := by
          refine Finset.sum_congr rfl fun a _ => ?_
          rw [Finset.mul_sum]
          refine Finset.sum_congr rfl fun b _ => by ring
    _ = (∑ a : Fin (2 * r), A i a * u a) * ∑ b : Fin (2 * s), B j b * v b := by
          rw [← Finset.sum_mul]

/-! ## Section 3: Composite Cyclotomic `ℤ_30 ⊕ ℤ_70` (`32D`) Witness & Shattering the `β = 12` Horizon on `ℤ_210` -/

/-- Exact composite cyclotomic kernel `(8/21) * G_{30}(d) + (13/21) * G_{70}(d)` on `ℤ_210`
(dimension `φ(30) + φ(70) = 8 + 24 = 32`, strictly inside `SO(48)`). -/
def z30OplusZ70Kernel (d : ℕ) : ℝ :=
  (8 / 21 : ℝ) * ramanujanKernel ![2, 3, 5] d + (13 / 21 : ℝ) * ramanujanKernel ![2, 5, 7] d

/-- **THEOREM 6 — COMPOSITE CYCLOTOMIC WITNESS `ℤ_30 ⊕ ℤ_70` FOR `ℤ_210` (`max_cos = 3/7 < 1/2`).**
Weighting the `8D` Ramanujan crystal `ℤ_30` (`w = 8/21`) and the `24D` Ramanujan crystal `ℤ_70`
(`1 - w = 13/21`) achieves unit self-inner-product `1`, exact off-diagonal ceiling `3/7 ≈ 0.4286`
for ALL `¬ (210 ∣ d)` (strictly below BOTH pure primitive `1/2` and direct-sum `383/593`), and
exact attainment `3/7` at `d = 70`. -/
theorem composite_cyclotomic_z30_oplus_z70_witness_for_z210 :
    z30OplusZ70Kernel 0 = 1 ∧
    z30OplusZ70Kernel 70 = (3 : ℝ) / 7 ∧
    (∀ d : ℕ, ¬ (210 ∣ d) → z30OplusZ70Kernel d ≤ (3 : ℝ) / 7) := by
  have hk30 : ∀ d : ℕ, ramanujanKernel ![2, 3, 5] d =
      (if 2 ∣ d then (1 : ℝ) else -1) *
      (if 3 ∣ d then (1 : ℝ) else -(1 : ℝ) / 2) *
      (if 5 ∣ d then (1 : ℝ) else -(1 : ℝ) / 4) := by
    intro d
    unfold ramanujanKernel
    simp only [Fin.prod_univ_three, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val_two]
    norm_num
  have hk70 : ∀ d : ℕ, ramanujanKernel ![2, 5, 7] d =
      (if 2 ∣ d then (1 : ℝ) else -1) *
      (if 5 ∣ d then (1 : ℝ) else -(1 : ℝ) / 4) *
      (if 7 ∣ d then (1 : ℝ) else -(1 : ℝ) / 6) := by
    intro d
    unfold ramanujanKernel
    simp only [Fin.prod_univ_three, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val_two]
    norm_num
  refine ⟨?_, ?_, ?_⟩
  · unfold z30OplusZ70Kernel
    rw [hk30, hk70]
    norm_num
  · unfold z30OplusZ70Kernel
    rw [hk30, hk70]
    have h2 : (2 : ℕ) ∣ 70 := by decide
    have h3 : ¬ ((3 : ℕ) ∣ 70) := by decide
    have h5 : (5 : ℕ) ∣ 70 := by decide
    have h7 : (7 : ℕ) ∣ 70 := by decide
    simp only [h2, h3, h5, h7, ↓reduceIte]
    norm_num
  · intro d hd
    unfold z30OplusZ70Kernel
    rw [hk30, hk70]
    by_cases h2 : 2 ∣ d <;> by_cases h3 : 3 ∣ d <;> by_cases h5 : 5 ∣ d <;> by_cases h7 : 7 ∣ d
    · -- All four prime divisors divide d => 210 ∣ d, contradiction!
      exfalso
      apply hd
      have h6 : 6 ∣ d := by
        have := Nat.Coprime.mul_dvd_of_dvd_of_dvd (by decide : Nat.Coprime 2 3) h2 h3
        simpa using this
      have h30 : 30 ∣ d := by
        have := Nat.Coprime.mul_dvd_of_dvd_of_dvd (by decide : Nat.Coprime 6 5) h6 h5
        simpa using this
      have h210 : 210 ∣ d := by
        have := Nat.Coprime.mul_dvd_of_dvd_of_dvd (by decide : Nat.Coprime 30 7) h30 h7
        simpa using this
      exact h210
    all_goals simp only [h2, h3, h5, h7, ↓reduceIte]; norm_num

/-- Exact InfoNCE logarithmic separation gap `Δ_log(N, c, β, m)`. -/
def deltaLog (N : ℕ) (c β : ℝ) (m : ℕ) : ℝ :=
  Real.log (m : ℝ) - Real.log (1 + ((N - 1 : ℕ) : ℝ) * Real.exp (β * (c - 1)))

/-- Lean worst-case sufficient dimensionless repulsion threshold `α_crit`. -/
def alphaCrit (N : ℕ) (c β : ℝ) (m : ℕ) (ρ r ε k_star : ℝ) : ℝ :=
  (β * ρ * ((1 - 4 / r) * k_star + ε * (4 / r + 1))) / (2 * k_star * deltaLog N c β m)

/-- Exact inverse-temperature horizon iff `Δ_log(N, c, β, m) > 0 ↔ β > log((N-1)/(m-1)) / (1 - c)`. -/
lemma inverse_temperature_horizon_iff {N m : ℕ} (hm : 2 ≤ m) (hNm : m < N)
    {c β : ℝ} (hc : c < 1) :
    0 < deltaLog N c β m ↔
      Real.log (((N - 1 : ℕ) : ℝ) / ((m - 1 : ℕ) : ℝ)) / (1 - c) < β := by
  have h1c : 0 < 1 - c := sub_pos.mpr hc
  have hm_pos : (0 : ℝ) < (m : ℝ) := by exact_mod_cast (show 0 < m by omega)
  have hm1_pos : (0 : ℝ) < ((m - 1 : ℕ) : ℝ) := by exact_mod_cast (show 0 < m - 1 by omega)
  have hN1_pos : (0 : ℝ) < ((N - 1 : ℕ) : ℝ) := by exact_mod_cast (show 0 < N - 1 by omega)
  have hden_pos : 0 < 1 + ((N - 1 : ℕ) : ℝ) * Real.exp (β * (c - 1)) := by positivity
  have hm_cast : ((m - 1 : ℕ) : ℝ) + 1 = (m : ℝ) := by
    exact_mod_cast (Nat.sub_add_cancel (show 1 ≤ m by omega))
  unfold deltaLog
  constructor
  · intro hpos
    have hlt : 1 + ((N - 1 : ℕ) : ℝ) * Real.exp (β * (c - 1)) < (m : ℝ) :=
      (Real.log_lt_log_iff hden_pos hm_pos).mp (by linarith)
    have hlt2 : ((N - 1 : ℕ) : ℝ) * Real.exp (β * (c - 1)) < ((m - 1 : ℕ) : ℝ) := by linarith
    have hexp_pos : 0 < Real.exp (β * (1 - c)) := Real.exp_pos _
    have hcancel : Real.exp (β * (c - 1)) * Real.exp (β * (1 - c)) = 1 := by
      rw [← Real.exp_add]; convert Real.exp_zero using 2; ring
    have hmul : ((N - 1 : ℕ) : ℝ) < ((m - 1 : ℕ) : ℝ) * Real.exp (β * (1 - c)) := by
      have h1 := mul_lt_mul_of_pos_right hlt2 hexp_pos
      have hlhs : ((N - 1 : ℕ) : ℝ) * Real.exp (β * (c - 1)) * Real.exp (β * (1 - c)) = ((N - 1 : ℕ) : ℝ) := by
        rw [mul_assoc, hcancel, mul_one]
      linarith
    have hratio : ((N - 1 : ℕ) : ℝ) / ((m - 1 : ℕ) : ℝ) < Real.exp (β * (1 - c)) :=
      (div_lt_iff₀ hm1_pos).mpr (by linarith)
    have hlog2 : Real.log (((N - 1 : ℕ) : ℝ) / ((m - 1 : ℕ) : ℝ)) < β * (1 - c) := by
      have h := (Real.log_lt_log_iff (div_pos hN1_pos hm1_pos) hexp_pos).mpr hratio
      rwa [Real.log_exp] at h
    exact (div_lt_iff₀ h1c).mpr hlog2
  · intro hβ
    have hlog2 : Real.log (((N - 1 : ℕ) : ℝ) / ((m - 1 : ℕ) : ℝ)) < β * (1 - c) :=
      (div_lt_iff₀ h1c).mp hβ
    have hratio : ((N - 1 : ℕ) : ℝ) / ((m - 1 : ℕ) : ℝ) < Real.exp (β * (1 - c)) := by
      have h := Real.exp_lt_exp.mpr hlog2
      rwa [Real.exp_log (div_pos hN1_pos hm1_pos)] at h
    have hmul : ((N - 1 : ℕ) : ℝ) < ((m - 1 : ℕ) : ℝ) * Real.exp (β * (1 - c)) := by
      have h := (div_lt_iff₀ hm1_pos).mp hratio
      linarith
    have hexp_neg_pos : 0 < Real.exp (β * (c - 1)) := Real.exp_pos _
    have hcancel : Real.exp (β * (1 - c)) * Real.exp (β * (c - 1)) = 1 := by
      rw [← Real.exp_add]; convert Real.exp_zero using 2; ring
    have hlt2 : ((N - 1 : ℕ) : ℝ) * Real.exp (β * (c - 1)) < ((m - 1 : ℕ) : ℝ) := by
      have h1 := mul_lt_mul_of_pos_right hmul hexp_neg_pos
      have hrhs : ((m - 1 : ℕ) : ℝ) * Real.exp (β * (1 - c)) * Real.exp (β * (c - 1)) = ((m - 1 : ℕ) : ℝ) := by
        rw [mul_assoc, hcancel, mul_one]
      linarith
    have hlt : 1 + ((N - 1 : ℕ) : ℝ) * Real.exp (β * (c - 1)) < (m : ℝ) := by linarith
    linarith [Real.log_lt_log hden_pos hlt]

private lemma exp_ge_cubic (x : ℝ) (hx : 0 ≤ x) : 1 + x + x ^ 2 / 2 + x ^ 3 / 6 ≤ Real.exp x := by
  have h := Real.sum_le_exp_of_nonneg hx 4
  simp [Finset.sum_range_succ, Nat.factorial] at h
  linarith

private lemma exp_one_lt_272 : Real.exp 1 < (272 / 100 : ℝ) := by
  have h := Real.exp_one_lt_d9
  linarith

private lemma exp_one_gt_271 : (271 / 100 : ℝ) < Real.exp 1 := by
  have h := Real.exp_one_gt_d9
  linarith

/-- **THEOREM 7 — RAMANUJAN–CYCLOTOMIC SHATTERING OF THE `β = 12` HORIZON ON 4-PRIME `ℤ_210`.**
At `β = 12, m = 2`:
1. Direct-sum `ℤ_210` (`c* = 383/593`) lies strictly **beyond** the `β = 12` horizon (`deltaLog < 0`).
2. Pure Ramanujan `ℤ_210` (`c = 1/2`), composite cyclotomic `ℤ_30 ⊕ ℤ_70` (`c = 3/7`),
   Ramanujan `ℤ_70` (`c = 1/4`), and Ramanujan `ℤ_105` (`c = 1/8`) ALL lie strictly **inside**
   the `β = 12` horizon (`deltaLog > 0`). -/
theorem ramanujan_shatters_beta12_horizon_on_z210 :
    deltaLog 210 (383 / 593) 12 2 < 0 ∧
    0 < deltaLog 210 (1 / 2) 12 2 ∧
    0 < deltaLog 210 (3 / 7) 12 2 ∧
    0 < deltaLog 70 (1 / 4) 12 2 ∧
    0 < deltaLog 105 (1 / 8) 12 2 := by
  -- Helper: N - 1 < exp(β * (1 - c)) => 0 < deltaLog N c β 2
  have hpos_of_exp : ∀ (N : ℕ) (c : ℝ), 2 < N → c < 1 →
      ((N - 1 : ℕ) : ℝ) < Real.exp (12 * (1 - c)) → 0 < deltaLog N c 12 2 := by
    intro N c hN hc hexp
    rw [inverse_temperature_horizon_iff le_rfl hN hc]
    have h1c : 0 < 1 - c := sub_pos.mpr hc
    have hN1_pos : (0 : ℝ) < ((N - 1 : ℕ) : ℝ) := by exact_mod_cast (show 0 < N - 1 by omega)
    have hdiv1 : ((N - 1 : ℕ) : ℝ) / ((2 - 1 : ℕ) : ℝ) = ((N - 1 : ℕ) : ℝ) := by norm_num
    rw [hdiv1, div_lt_iff₀ h1c]
    have hlog := (Real.log_lt_log_iff hN1_pos (Real.exp_pos _)).mpr hexp
    rw [Real.log_exp] at hlog
    linarith
  have he6 : (209 : ℝ) < Real.exp 6 := by
    have h1 : (271 / 100 : ℝ) ^ 6 < (Real.exp 1) ^ 6 := by
      gcongr; exact exp_one_gt_271
    rw [← Real.exp_nat_mul] at h1
    norm_num at h1 ⊢
    linarith
  have h210_direct : deltaLog 210 (383 / 593) 12 2 < 0 := by
    -- 12 * (1 - 383/593) = 2520/593 < 4.25; exp(4.25) < exp(5) < (2.72)^5 = 148.88 < 209!
    have hexp5 : Real.exp (12 * (1 - 383 / 593 : ℝ)) < (209 : ℝ) := by
      have hle : Real.exp (12 * (1 - 383 / 593 : ℝ)) < Real.exp 5 :=
        Real.exp_lt_exp.mpr (by norm_num)
      have h5 : Real.exp 5 < (272 / 100 : ℝ) ^ 5 := by
        have h1 : (Real.exp 1) ^ 5 < (272 / 100 : ℝ) ^ 5 := by
          gcongr; exact exp_one_lt_272
        rw [← Real.exp_nat_mul] at h1
        norm_num at h1 ⊢; exact h1
      linarith [show (272 / 100 : ℝ) ^ 5 < 209 by norm_num]
    have hden_gt2 : (2 : ℝ) < 1 + ((210 - 1 : ℕ) : ℝ) * Real.exp (12 * (383 / 593 - 1)) := by
      have hexp_pos : 0 < Real.exp (12 * (383 / 593 - 1)) := Real.exp_pos _
      have hcancel : Real.exp (12 * (1 - 383 / 593)) * Real.exp (12 * (383 / 593 - 1)) = 1 := by
        rw [← Real.exp_add]; convert Real.exp_zero using 2; ring
      have hmul := mul_lt_mul_of_pos_right hexp5 hexp_pos
      rw [hcancel] at hmul
      norm_num at hmul ⊢
      linarith
    unfold deltaLog
    have hlog := Real.log_lt_log (by norm_num : (0 : ℝ) < 2) hden_gt2
    linarith
  refine ⟨h210_direct, ?_, ?_, ?_, ?_⟩
  · apply hpos_of_exp 210 (1 / 2) (by omega) (by norm_num)
    norm_num; exact he6
  · apply hpos_of_exp 210 (3 / 7) (by omega) (by norm_num)
    have : Real.exp 6 < Real.exp (12 * (1 - 3 / 7 : ℝ)) := Real.exp_lt_exp.mpr (by norm_num)
    norm_num at he6 ⊢; linarith
  · apply hpos_of_exp 70 (1 / 4) (by omega) (by norm_num)
    have : Real.exp 6 < Real.exp (12 * (1 - 1 / 4 : ℝ)) := Real.exp_lt_exp.mpr (by norm_num)
    norm_num at he6 ⊢; linarith
  · apply hpos_of_exp 105 (1 / 8) (by omega) (by norm_num)
    have : Real.exp 6 < Real.exp (12 * (1 - 1 / 8 : ℝ)) := Real.exp_lt_exp.mpr (by norm_num)
    norm_num at he6 ⊢; linarith

/-! ## Section 4: Galois Orbit-Dimension Obstruction & `ℤ_70` Exact Dichotomy -/

/-- The finite `±`-multiplier orbit generated by `m₁, m₂` acting on `k₀ ∈ ZMod N` over exponent
bounds `B₁, B₂` (equals the full `±⟨m₁, m₂⟩`-orbit whenever `m₁ ^ B₁ = 1` and `m₂ ^ B₂ = 1`). -/
def galoisPmOrbit (N B₁ B₂ : ℕ) (m₁ m₂ k₀ : ZMod N) : Finset (ZMod N) :=
  ((Finset.range B₁).product (Finset.range B₂)).biUnion fun ab =>
    {(m₁ ^ ab.1 * m₂ ^ ab.2) * k₀, -((m₁ ^ ab.1 * m₂ ^ ab.2) * k₀)}

/-- **THEOREM 8 — GALOIS ORBIT-CLOSURE DIMENSION LOWER BOUND.**
If a finite character spectrum `S ⊆ ZMod N` is closed under negation (`x ∈ S → -x ∈ S`) and under
both multiplier actions (`x ∈ S → m₁ * x ∈ S` and `x ∈ S → m₂ * x ∈ S`), and contains a frequency
`k₀ ∈ S`, then `S` MUST contain the entire `±`-Galois orbit `galoisPmOrbit N B₁ B₂ m₁ m₂ k₀`
(for all `B₁, B₂`), forcing `(galoisPmOrbit N B₁ B₂ m₁ m₂ k₀).card ≤ S.card`. Moreover, whenever
`0 < B₁`, `0 < B₂`, `m₁ ^ B₁ = 1`, and `m₂ ^ B₂ = 1`, `galoisPmOrbit N B₁ B₂ m₁ m₂ k₀` contains
EVERY `± m₁^a m₂^b k₀` for ALL `a, b : ℕ` (so it is the exact full `±⟨m₁, m₂⟩`-orbit). -/
theorem galois_orbit_closure_lower_bound {N B₁ B₂ : ℕ} (m₁ m₂ k₀ : ZMod N) (S : Finset (ZMod N))
    (hk₀ : k₀ ∈ S)
    (hneg : ∀ x ∈ S, -x ∈ S)
    (hm₁ : ∀ x ∈ S, m₁ * x ∈ S)
    (hm₂ : ∀ x ∈ S, m₂ * x ∈ S) :
    galoisPmOrbit N B₁ B₂ m₁ m₂ k₀ ⊆ S ∧
    (galoisPmOrbit N B₁ B₂ m₁ m₂ k₀).card ≤ S.card ∧
    (0 < B₁ → 0 < B₂ → m₁ ^ B₁ = 1 → m₂ ^ B₂ = 1 →
      ∀ a b : ℕ, (m₁ ^ a * m₂ ^ b) * k₀ ∈ galoisPmOrbit N B₁ B₂ m₁ m₂ k₀ ∧
        -((m₁ ^ a * m₂ ^ b) * k₀) ∈ galoisPmOrbit N B₁ B₂ m₁ m₂ k₀) := by
  have hpow₁ : ∀ a x, x ∈ S → m₁ ^ a * x ∈ S := by
    intro a
    induction a with
    | zero => intro x hx; simpa using hx
    | succ a ih =>
      intro x hx
      rw [pow_succ', mul_assoc]
      exact hm₁ _ (ih x hx)
  have hpow₂ : ∀ b x, x ∈ S → m₂ ^ b * x ∈ S := by
    intro b
    induction b with
    | zero => intro x hx; simpa using hx
    | succ b ih =>
      intro x hx
      rw [pow_succ', mul_assoc]
      exact hm₂ _ (ih x hx)
  have hsub : galoisPmOrbit N B₁ B₂ m₁ m₂ k₀ ⊆ S := by
    intro z hz
    unfold galoisPmOrbit at hz
    rw [Finset.mem_biUnion] at hz
    obtain ⟨⟨a, b⟩, _, hz'⟩ := hz
    simp only [Finset.mem_insert, Finset.mem_singleton] at hz'
    have hbase : (m₁ ^ a * m₂ ^ b) * k₀ ∈ S := by
      rw [mul_assoc]
      exact hpow₁ a _ (hpow₂ b k₀ hk₀)
    rcases hz' with rfl | rfl
    · exact hbase
    · exact hneg _ hbase
  refine ⟨hsub, Finset.card_le_card hsub, ?_⟩
  intro hB₁ hB₂ hord₁ hord₂ a b
  have hred : ∀ (m : ZMod N) (B n : ℕ), m ^ B = 1 → m ^ n = m ^ (n % B) := by
    intro m B n hB
    conv_lhs => rw [← Nat.div_add_mod n B]
    rw [pow_add, pow_mul, hB, one_pow, one_mul]
  have ha : m₁ ^ a = m₁ ^ (a % B₁) := hred m₁ B₁ a hord₁
  have hb : m₂ ^ b = m₂ ^ (b % B₂) := hred m₂ B₂ b hord₂
  have hmem : (a % B₁, b % B₂) ∈ (Finset.range B₁).product (Finset.range B₂) :=
    Finset.mem_product.mpr ⟨Finset.mem_range.mpr (Nat.mod_lt a hB₁), Finset.mem_range.mpr (Nat.mod_lt b hB₂)⟩
  rw [ha, hb]
  constructor
  · unfold galoisPmOrbit
    exact Finset.mem_biUnion.mpr ⟨(a % B₁, b % B₂), hmem, by simp⟩
  · unfold galoisPmOrbit
    exact Finset.mem_biUnion.mpr ⟨(a % B₁, b % B₂), hmem, by simp⟩

/-- **THEOREM 9 — EXACT `ℤ_70` GALOIS ORBIT DICHOTOMY (FORMAL EXPLANATION OF R-X14 `Z_70` `SO(12)`).**
On `ZMod 70` (with exact period and subgroup witnesses `11^3 = 1`, `29^2 = 1`, `3^12 = 1`, and
`3^4 = 11`, so `⟨×3, ×11⟩ = ⟨×3⟩` and each orbit below is the exact full `±H`-orbit by Theorem 8):
1. Under `×11` alone (`B₁ = 3, B₂ = 1`), the full `±`-orbit of `1` has cardinality **`6 ≤ 12`**
   (`3` conjugate planes — closes inside `SO(12)`!).
2. Under the small-orbit subgroup `⟨×29, ×11⟩` (`B₁ = 2, B₂ = 3`), **EVERY** element `k ∈ ZMod 70`
   has full `±`-orbit cardinality **`≤ 12`** (and `1` attains `12`, fitting cleanly inside `SO(12)`
   with zero Galois orbit obstruction!).
3. Under the full-orbit subgroup `⟨×3, ×11⟩ = ⟨×3⟩` (`B₁ = 12, B₂ = 1`), the full `±`-orbit of `1`
   has cardinality **`24 > 12`** (`12` conjugate planes — **IMPOSSIBLE** to close inside any `12D`
   invariant character set `S`!), and **`48` out of `68`** non-zero, non-involution (`k ≠ 0, 35`)
   characters in `ZMod 70` have `⟨×3, ×11⟩`-orbit size `24 > 12`! -/
theorem z70_galois_orbit_dichotomy :
    ((11 : ZMod 70) ^ 3 = 1 ∧ (29 : ZMod 70) ^ 2 = 1 ∧ (3 : ZMod 70) ^ 12 = 1 ∧ (3 : ZMod 70) ^ 4 = 11) ∧
    (galoisPmOrbit 70 3 1 11 1 1).card = 6 ∧
    (∀ k : ZMod 70, (galoisPmOrbit 70 2 3 29 11 k).card ≤ 12) ∧
    (galoisPmOrbit 70 12 1 3 1 1).card = 24 ∧
    ((Finset.univ.filter fun k : ZMod 70 =>
      k ≠ 0 ∧ k ≠ 35 ∧ (galoisPmOrbit 70 12 1 3 1 k).card = 24).card = 48) := by
  refine ⟨by decide, by decide, by decide, by decide, by decide⟩

/-! ## Section 5: Zero-Work Isometric Dimension Lift (`SO(D₁) ↪ SO(D₂)`) -/

/-- Zero-padded isometric site lift `q ∈ ℝ^{D₁} ↦ q ⊕ 0 ∈ ℝ^{D₁ + D₂}`. -/
def liftVec {D₁ D₂ : ℕ} (q : Fin D₁ → ℝ) : (Fin D₁ ⊕ Fin D₂) → ℝ :=
  Sum.elim q (fun _ => 0)

/-- Block-diagonal gauge lift `U ↦ diag(U, V) ∈ SO(D₁ + D₂)`. -/
def liftMat {D₁ D₂ : ℕ} (U : Matrix (Fin D₁) (Fin D₁) ℝ) (V : Matrix (Fin D₂) (Fin D₂) ℝ) :
    Matrix (Fin D₁ ⊕ Fin D₂) (Fin D₁ ⊕ Fin D₂) ℝ :=
  Matrix.fromBlocks U 0 0 V

/-- **THEOREM 10 — ZERO-WORK ISOMETRIC DIMENSION LIFT (`SO(D₁) ↪ SO(D₁ + D₂)`).**
Lifting any living crystal `(Q, R, K)` from `S^{D₁-1} × SO(D₁)` into `S^{D₁+D₂-1} × SO(D₁ + D₂)`
via `Q_i ↦ Q_i ⊕ 0` and `R_a ↦ diag(R_a, R'_a)` (with `R'_a ∈ SO(D₂)`):
1. Preserves unit norms, `SO(D₁ + D₂)` orthogonality, and `det = +1`.
2. Preserves every pairwise inner product `⟨Q_i, Q_j⟩` and every edge alignment `⟨Q_dst, R_op Q_src⟩`.
3. Preserves `Foundation.Rung0.FaithfulGaugeCoherenceCapital.faithfulGaugeCapital` **IDENTICALLY**
   (`ΔF = 0`, zero external work at the spawn instant!). -/
theorem zero_work_isometric_dimension_lift {N M_op E D₁ D₂ : ℕ}
    (edges : Fin E → RelEdge N M_op)
    (Q : Fin N → Fin D₁ → ℝ)
    (R : Fin M_op → Matrix (Fin D₁) (Fin D₁) ℝ)
    (R' : Fin M_op → Matrix (Fin D₂) (Fin D₂) ℝ)
    (K : Fin E → ℝ) (r γ₁ γ₂ γ_d β : ℝ)
    (hQ : ∀ i, normSq (Q i) = 1)
    (hR : ∀ a, (R a)ᵀ * R a = 1 ∧ (R a).det = 1)
    (hR' : ∀ a, (R' a)ᵀ * R' a = 1 ∧ (R' a).det = 1) :
    let e : (Fin D₁ ⊕ Fin D₂) ≃ Fin (D₁ + D₂) := finSumFinEquiv
    let Q_l : Fin N → Fin (D₁ + D₂) → ℝ := fun i d => liftVec (D₂ := D₂) (Q i) (e.symm d)
    let R_l : Fin M_op → Matrix (Fin (D₁ + D₂)) (Fin (D₁ + D₂)) ℝ :=
      fun a => (liftMat (R a) (R' a)).reindex e e
    (∀ i, normSq (Q_l i) = 1) ∧
    (∀ a, (R_l a)ᵀ * R_l a = 1 ∧ (R_l a).det = 1) ∧
    (∀ i j, dot (Q_l i) (Q_l j) = dot (Q i) (Q j)) ∧
    (∀ ed, edgeAlign edges Q_l R_l ed = edgeAlign edges Q R ed) ∧
    (faithfulGaugeCapital edges r γ₁ γ₂ γ_d β Q_l R_l K =
      faithfulGaugeCapital edges r γ₁ γ₂ γ_d β Q R K) := by
  dsimp only
  set e : (Fin D₁ ⊕ Fin D₂) ≃ Fin (D₁ + D₂) := finSumFinEquiv
  set Q_l : Fin N → Fin (D₁ + D₂) → ℝ := fun i d => liftVec (D₂ := D₂) (Q i) (e.symm d)
  set R_l : Fin M_op → Matrix (Fin (D₁ + D₂)) (Fin (D₁ + D₂)) ℝ :=
    fun a => (liftMat (R a) (R' a)).reindex e e
  have hdot : ∀ i j, dot (Q_l i) (Q_l j) = dot (Q i) (Q j) := by
    intro i j
    unfold dot
    calc
      ∑ d : Fin (D₁ + D₂), Q_l i d * Q_l j d
          = ∑ s : Fin D₁ ⊕ Fin D₂, liftVec (D₂ := D₂) (Q i) s * liftVec (D₂ := D₂) (Q j) s :=
            Fintype.sum_equiv e.symm _ _ (fun _ => rfl)
      _ = ∑ d : Fin D₁, Q i d * Q j d := by
            rw [Fintype.sum_sum_type]; simp [liftVec]
  have hnorm : ∀ i, normSq (Q_l i) = 1 := fun i => by
    unfold normSq; rw [hdot i i]; exact hQ i
  have hSO : ∀ a, (R_l a)ᵀ * R_l a = 1 ∧ (R_l a).det = 1 := by
    intro a
    have hblk_orth : (liftMat (R a) (R' a))ᵀ * liftMat (R a) (R' a) = 1 := by
      unfold liftMat
      rw [Matrix.fromBlocks_transpose, Matrix.transpose_zero, Matrix.fromBlocks_multiply,
        (hR a).1, (hR' a).1]
      simp [Matrix.fromBlocks_one]
    have hblk_det : (liftMat (R a) (R' a)).det = 1 := by
      unfold liftMat
      rw [Matrix.det_fromBlocks_zero₁₂, (hR a).2, (hR' a).2, mul_one]
    constructor
    · change ((liftMat (R a) (R' a)).submatrix e.symm e.symm)ᵀ *
          (liftMat (R a) (R' a)).submatrix e.symm e.symm = 1
      ext i j
      simp only [Matrix.mul_apply, Matrix.transpose_apply, Matrix.submatrix_apply, Matrix.one_apply]
      have hsum :
          ∑ x : Fin (D₁ + D₂),
            liftMat (R a) (R' a) (e.symm x) (e.symm i) * liftMat (R a) (R' a) (e.symm x) (e.symm j) =
          ∑ s : Fin D₁ ⊕ Fin D₂,
            liftMat (R a) (R' a) s (e.symm i) * liftMat (R a) (R' a) s (e.symm j) :=
        Fintype.sum_equiv e.symm _ _ (fun _ => rfl)
      rw [hsum]
      have hentry := congrArg (fun M => M (e.symm i) (e.symm j)) hblk_orth
      simp only [Matrix.mul_apply, Matrix.transpose_apply, Matrix.one_apply] at hentry
      rw [hentry]
      simp [e.symm.injective.eq_iff]
    · change ((liftMat (R a) (R' a)).reindex e e).det = 1
      rw [Matrix.det_reindex_self, hblk_det]
  have halign : ∀ ed, edgeAlign edges Q_l R_l ed = edgeAlign edges Q R ed := by
    intro ed
    unfold edgeAlign dot
    have hmv : ∀ s : Fin D₁ ⊕ Fin D₂,
        (R_l (edges ed).op *ᵥ Q_l (edges ed).src) (e s) =
        liftVec (D₂ := D₂) (R (edges ed).op *ᵥ Q (edges ed).src) s := by
      intro s
      simp only [Matrix.mulVec, dotProduct, R_l, Q_l, Matrix.reindex_apply, Matrix.submatrix_apply,
        Equiv.symm_apply_apply]
      calc
        ∑ j : Fin (D₁ + D₂),
            liftMat (R (edges ed).op) (R' (edges ed).op) s (e.symm j) * liftVec (D₂ := D₂) (Q (edges ed).src) (e.symm j)
            = ∑ t : Fin D₁ ⊕ Fin D₂,
                liftMat (R (edges ed).op) (R' (edges ed).op) s t * liftVec (D₂ := D₂) (Q (edges ed).src) t :=
              Fintype.sum_equiv e.symm _ _ (fun _ => rfl)
        _ = liftVec (D₂ := D₂) (R (edges ed).op *ᵥ Q (edges ed).src) s := by
              rw [Fintype.sum_sum_type]
              cases s with
              | inl i =>
                simp [liftMat, liftVec, Matrix.mulVec, dotProduct]
              | inr j =>
                simp [liftMat, liftVec]
    calc
      ∑ d : Fin (D₁ + D₂), Q_l (edges ed).dst d * (R_l (edges ed).op *ᵥ Q_l (edges ed).src) d
          = ∑ s : Fin D₁ ⊕ Fin D₂,
              Q_l (edges ed).dst (e s) * (R_l (edges ed).op *ᵥ Q_l (edges ed).src) (e s) :=
            (Fintype.sum_equiv e _ _ (fun _ => rfl)).symm
      _ = ∑ s : Fin D₁ ⊕ Fin D₂,
            liftVec (D₂ := D₂) (Q (edges ed).dst) s *
            liftVec (D₂ := D₂) (R (edges ed).op *ᵥ Q (edges ed).src) s := by
            refine Finset.sum_congr rfl fun s _ => ?_
            rw [hmv s]; simp [Q_l]
      _ = ∑ d : Fin D₁, Q (edges ed).dst d * (R (edges ed).op *ᵥ Q (edges ed).src) d := by
            rw [Fintype.sum_sum_type]; simp [liftVec]
  have hmean :
      ∑ d : Fin (D₁ + D₂), (∑ i : Fin N, Q_l i d) ^ 2 =
      ∑ d : Fin D₁, (∑ i : Fin N, Q i d) ^ 2 := by
    calc
      ∑ d : Fin (D₁ + D₂), (∑ i : Fin N, Q_l i d) ^ 2
          = ∑ s : Fin D₁ ⊕ Fin D₂, (∑ i : Fin N, liftVec (D₂ := D₂) (Q i) s) ^ 2 :=
            Fintype.sum_equiv e.symm _ _ (fun _ => rfl)
      _ = ∑ d : Fin D₁, (∑ i : Fin N, Q i d) ^ 2 := by
            rw [Fintype.sum_sum_type]; simp [liftVec]
  refine ⟨hnorm, hSO, hdot, halign, ?_⟩
  unfold faithfulGaugeCapital infoncePotential infoncePartition infonceSum
  simp only [halign, hdot, hmean]

/-! ## Section 6: Conditional Global Quotient Dominance & Autonomous Zero-Work Ascent -/

private lemma abs_edgeAlign_le_one {N M_op E D : ℕ}
    (edges : Fin E → RelEdge N M_op)
    (Q : Fin N → Fin D → ℝ) (R : Fin M_op → Matrix (Fin D) (Fin D) ℝ)
    (hunit : ∀ i, normSq (Q i) = 1) (hR : ∀ a, (R a)ᵀ * R a = 1) (e : Fin E) :
    |edgeAlign edges Q R e| ≤ 1 := by
  have hRq_unit : normSq (R (edges e).op *ᵥ Q (edges e).src) = 1 := by
    have h1 : dot (R (edges e).op *ᵥ Q (edges e).src) (R (edges e).op *ᵥ Q (edges e).src) =
        dot (Q (edges e).src) (((R (edges e).op)ᵀ * R (edges e).op) *ᵥ Q (edges e).src) := by
      unfold dot
      simp only [Matrix.mulVec, dotProduct, Matrix.mul_apply, Matrix.transpose_apply]
      calc
        ∑ d : Fin D, (∑ l : Fin D, R (edges e).op d l * Q (edges e).src l) *
            (∑ m : Fin D, R (edges e).op d m * Q (edges e).src m)
            = ∑ d : Fin D, ∑ l : Fin D, ∑ m : Fin D,
                Q (edges e).src l * (R (edges e).op d l * R (edges e).op d m * Q (edges e).src m) := by
              refine Finset.sum_congr rfl fun d _ => ?_
              rw [Finset.sum_mul]
              refine Finset.sum_congr rfl fun l _ => ?_
              rw [Finset.mul_sum]
              refine Finset.sum_congr rfl fun m _ => by ring
        _ = ∑ l : Fin D, ∑ d : Fin D, ∑ m : Fin D,
              Q (edges e).src l * (R (edges e).op d l * R (edges e).op d m * Q (edges e).src m) :=
            Finset.sum_comm
        _ = ∑ l : Fin D, Q (edges e).src l *
              (∑ m : Fin D, (∑ d : Fin D, R (edges e).op d l * R (edges e).op d m) * Q (edges e).src m) := by
            refine Finset.sum_congr rfl fun l _ => ?_
            rw [Finset.mul_sum, Finset.sum_comm]
            refine Finset.sum_congr rfl fun m _ => ?_
            rw [Finset.sum_mul, Finset.mul_sum]
    unfold normSq
    rw [h1, hR (edges e).op, Matrix.one_mulVec]
    exact hunit (edges e).src
  have hcs := dot_sq_le_normSq_mul_normSq (Q (edges e).dst) (R (edges e).op *ᵥ Q (edges e).src)
  rw [hunit, hRq_unit, mul_one] at hcs
  unfold edgeAlign
  nlinarith [sq_abs (dot (Q (edges e).dst) (R (edges e).op *ᵥ Q (edges e).src)),
             abs_nonneg (dot (Q (edges e).dst) (R (edges e).op *ᵥ Q (edges e).src))]

private lemma clr_surplus_bound_helper {r k_star ε k c c_lie : ℝ}
    (hr : 0 < r) (hk_star : 0 < k_star) (hrest : clrCostSlope r k_star = 1)
    (hε_pos : 0 < ε) (hε_le : ε ≤ k_star) (hk : 0 < k) (hc : c ≤ 1) (hcl : |c_lie| ≤ 1) :
    (k * c - clrCost r k) - (ε * c_lie - clrCost r ε) ≤
      (1 - 4 / r) * k_star + ε * (4 / r + 1) := by
  have hmax : k * c - clrCost r k ≤ k_star - clrCost r k_star := by
    have h1 : k * c - clrCost r k ≤ k - clrCost r k := by
      have : k * c ≤ k * 1 := mul_le_mul_of_nonneg_left hc hk.le
      linarith
    have h2 : k - clrCost r k ≤ k_star - clrCost r k_star := by
      rcases lt_trichotomy k k_star with hlt | heq | hgt
      · have hcont : ContinuousOn (fun s => s - clrCost r s) (Set.Icc k k_star) := fun s hs =>
          ((hasDerivAt_id s).sub (clrCost_hasDerivAt r s (lt_of_lt_of_le hk hs.1))).continuousAt.continuousWithinAt
        have hdiff : ∀ s ∈ Set.Ioo k k_star,
            HasDerivAt (fun x => x - clrCost r x) (1 - clrCostSlope r s) s := fun s hs =>
          (hasDerivAt_id s).sub (clrCost_hasDerivAt r s (lt_trans hk hs.1))
        obtain ⟨ξ, hξ, hslope⟩ := exists_hasDerivAt_eq_slope (fun s => s - clrCost r s)
          (fun s => 1 - clrCostSlope r s) hlt hcont hdiff
        have hmono := clrCostSlope_strictMonoOn hr (lt_trans hk hξ.1) hk_star hξ.2
        have hdiv_pos : 0 < ((k_star - clrCost r k_star) - (k - clrCost r k)) / (k_star - k) := by
          rw [← hslope]; linarith
        linarith [(div_pos_iff_of_pos_right (sub_pos.mpr hlt)).mp hdiv_pos]
      · rw [heq]
      · have hcont : ContinuousOn (fun s => s - clrCost r s) (Set.Icc k_star k) := fun s hs =>
          ((hasDerivAt_id s).sub (clrCost_hasDerivAt r s (lt_of_lt_of_le hk_star hs.1))).continuousAt.continuousWithinAt
        have hdiff : ∀ s ∈ Set.Ioo k_star k,
            HasDerivAt (fun x => x - clrCost r x) (1 - clrCostSlope r s) s := fun s hs =>
          (hasDerivAt_id s).sub (clrCost_hasDerivAt r s (lt_trans hk_star hs.1))
        obtain ⟨ξ, hξ, hslope⟩ := exists_hasDerivAt_eq_slope (fun s => s - clrCost r s)
          (fun s => 1 - clrCostSlope r s) hgt hcont hdiff
        have hmono := clrCostSlope_strictMonoOn hr hk_star (lt_trans hk_star hξ.1) hξ.1
        have hdiv_neg : ((k - clrCost r k) - (k_star - clrCost r k_star)) / (k - k_star) < 0 := by
          rw [← hslope]; linarith
        linarith [((div_neg_iff.mp hdiv_neg).resolve_left (fun h => by linarith [h.2])).1]
    linarith
  have hcost_diff : (4 / r) * (k_star - ε) ≤ clrCost r k_star - clrCost r ε := by
    rcases eq_or_lt_of_le hε_le with rfl | hlt
    · simp
    · have hcont : ContinuousOn (clrCost r) (Set.Icc ε k_star) := fun s hs =>
        (clrCost_hasDerivAt r s (lt_of_lt_of_le hε_pos hs.1)).continuousAt.continuousWithinAt
      have hdiff : ∀ s ∈ Set.Ioo ε k_star, HasDerivAt (clrCost r) (clrCostSlope r s) s := fun s hs =>
        clrCost_hasDerivAt r s (lt_trans hε_pos hs.1)
      obtain ⟨ξ, hξ, hslope⟩ := exists_hasDerivAt_eq_slope (clrCost r) (clrCostSlope r) hlt hcont hdiff
      have hgt := four_div_lt_clrCostSlope hr (lt_trans hε_pos hξ.1)
      have hdiv : 4 / r < (clrCost r k_star - clrCost r ε) / (k_star - ε) := by rw [← hslope]; exact hgt
      linarith [(lt_div_iff₀ (sub_pos.mpr hlt)).mp hdiv]
  have hcl_lo : -1 ≤ c_lie := (abs_le.mp hcl).1
  have hεc : -ε ≤ ε * c_lie := by nlinarith
  linarith

/-- **THEOREM 11 — CONDITIONAL CYCLOTOMIC GLOBAL QUOTIENT-DOMINANCE & AUTONOMOUS ZERO-WORK ASCENT.**
For ANY `N` with `2 ≤ m < N`, ANY separation ceiling `c_sep < 1` (instantiated by Ramanujan
`1/4` for `Z_70`, `1/8` for `Z_105`, `1/2` or composite `3/7` for `Z_210` at `β = 12`), ANY graph
with `E > 0` edges, ANY `β` strictly inside the exact horizon `β > log((N-1)/(m-1))/(1 - c_sep)`,
and ANY `α > alphaCrit N c_sep β m ρ_lie r ε k_star`:
1. Under the stated conditional ideal-witness hypotheses (exact true-edge alignment at resting
   bond `k*`, starved lie bonds `ε`, pairwise overlap `≤ c_sep`, favorable combined bulk-penalty
   ordering, and at least `m` coincident sites at every shadow site), the faithful cyclotomic
   crystal strictly beats the shadow in `Foundation.Rung0.FaithfulGaugeCoherenceCapital.faithfulGaugeCapital`.
2. Every continuous-time autonomous trajectory at constant `γ_d_eq` maintains strictly positive
   living bonds `K_e(t) > 0` and `MonotoneOn` `faithfulGaugeCapital` on `[0, T]` with `Ẇ ≡ 0`. -/
theorem cyclotomic_global_quotient_dominance_and_ascent
    {N D M_op E : ℕ} (hE_pos : 0 < E) (m : ℕ) (hm : 2 ≤ m) (hNm : m < N)
    (edges : Fin E → RelEdge N M_op) (E_lie : Finset (Fin E))
    (c_sep r γ₁ γ₂ α β k_star ε : ℝ)
    (hc : c_sep < 1) (hr4 : 4 < r) (hα : 0 < α) (hβ : 0 < β)
    (hk_star : 0 < k_star) (hrest : clrCostSlope r k_star = 1)
    (hε_pos : 0 < ε) (hε_le : ε ≤ k_star)
    (hβ_hor : Real.log (((N - 1 : ℕ) : ℝ) / ((m - 1 : ℕ) : ℝ)) / (1 - c_sep) < β)
    (hα_thr : alphaCrit N c_sep β m ((E_lie.card : ℝ) / (E : ℝ)) r ε k_star < α) :
    let γ_d_eq := α * (2 * (E : ℝ) / (N : ℝ)) * k_star
    0 < deltaLog N c_sep β m ∧
    0 < γ_d_eq ∧
    (∀ (Q_sep Q_sh : Fin N → Fin D → ℝ)
       (R_sep R_sh : Fin M_op → Matrix (Fin D) (Fin D) ℝ)
       (K_sep K_sh : Fin E → ℝ),
       (∀ i, normSq (Q_sep i) = 1) →
       (∀ i, normSq (Q_sh i) = 1) →
       (∀ a, (R_sep a)ᵀ * R_sep a = 1) →
       (∀ a, (R_sh a)ᵀ * R_sh a = 1) →
       (∀ e, 0 < K_sh e) →
       (∀ i j : Fin N, j ≠ i → dot (Q_sep i) (Q_sep j) ≤ c_sep) →
       (∀ i : Fin N, ∃ S : Finset (Fin N), m ≤ S.card ∧ ∀ j ∈ S, dot (Q_sh i) (Q_sh j) = 1) →
       (∀ e : Fin E, e ∉ E_lie → edgeAlign edges Q_sep R_sep e = 1 ∧ K_sep e = k_star) →
       (∀ e : Fin E, e ∈ E_lie → K_sep e = ε) →
       ((γ₁ / 2) * (∑ d : Fin D, (∑ i : Fin N, Q_sep i d) ^ 2) +
        (γ₂ / 4) * (∑ i : Fin N, ∑ j : Fin N, dot (Q_sep i) (Q_sep j) ^ 2) ≤
        (γ₁ / 2) * (∑ d : Fin D, (∑ i : Fin N, Q_sh i d) ^ 2) +
        (γ₂ / 4) * (∑ i : Fin N, ∑ j : Fin N, dot (Q_sh i) (Q_sh j) ^ 2)) →
       faithfulGaugeCapital edges r γ₁ γ₂ γ_d_eq β Q_sh R_sh K_sh <
         faithfulGaugeCapital edges r γ₁ γ₂ γ_d_eq β Q_sep R_sep K_sep) ∧
    (∀ (η_R η_K T : ℝ), 0 ≤ η_R → 0 ≤ η_K →
       ∀ (Q : ℝ → Fin N → Fin D → ℝ)
         (R : ℝ → Fin M_op → Matrix (Fin D) (Fin D) ℝ)
         (K : ℝ → Fin E → ℝ),
         (∀ e, 0 < K 0 e) →
         (∀ t ∈ Set.Icc 0 T, ∀ i, normSq (Q t i) = 1) →
         (∀ t ∈ Set.Icc 0 T, ∀ a, (R t a)ᵀ * R t a = 1) →
         (∀ t ∈ Set.Icc 0 T, ∀ i d, HasDerivAt (fun s => Q s i d)
           (FaithfulGaugeCoherenceCapital.tangProj (Q t i)
             (siteGradFaithful edges γ₁ γ₂ γ_d_eq β (Q t) (R t) (K t) i) d) t) →
         (∀ t ∈ Set.Icc 0 T, ∀ a i j, HasDerivAt (fun s => R s a i j)
           (((η_R • gaugeSkew (opCrossCov edges (Q t) (K t) a) (R t a)) * R t a) i j) t) →
         (∀ t ∈ Set.Icc 0 T, ∀ e, HasDerivAt (fun s => K s e)
           (clrDrift η_K r (edgeAlign edges (Q t) (R t) e) (K t e)) t) →
         (∀ t ∈ Set.Icc 0 T, ∀ e, 0 < K t e) ∧
         MonotoneOn (fun t => faithfulGaugeCapital edges r γ₁ γ₂ γ_d_eq β (Q t) (R t) (K t)) (Set.Icc 0 T)) := by
  have hr : 0 < r := by linarith
  have hΔ_pos : 0 < deltaLog N c_sep β m := (inverse_temperature_horizon_iff hm hNm hc).mpr hβ_hor
  have hN_gt0 : 0 < N := lt_trans (by omega) hNm
  haveI : NeZero N := ⟨hN_gt0.ne'⟩
  have hN_pos : (0 : ℝ) < (N : ℝ) := Nat.cast_pos.mpr hN_gt0
  have hE_rpos : (0 : ℝ) < (E : ℝ) := Nat.cast_pos.mpr hE_pos
  let d_bar : ℝ := 2 * (E : ℝ) / (N : ℝ)
  let ρ_lie : ℝ := (E_lie.card : ℝ) / (E : ℝ)
  let γ_d_eq : ℝ := α * d_bar * k_star
  have hγ_pos : 0 < γ_d_eq := by
    have : 0 < d_bar := by positivity
    positivity
  refine ⟨hΔ_pos, hγ_pos, ?_, ?_⟩
  · intro Q_sep Q_sh R_sep R_sh K_sep K_sh hQsep hQsh hRsep hRsh hKsh hsep hsh htrue hlie hbulk
    have hm_pos : 0 < m := by omega
    have hinf_eq :
        (N : ℝ) * (γ_d_eq / β) * deltaLog N c_sep β m ≤
          infoncePotential γ_d_eq β Q_sh - infoncePotential γ_d_eq β Q_sep :=
      (infonce_shadow_gap_and_log_factor_erasure_law hγ_pos hβ m hm_pos Q_sep Q_sh hQsep hsep hsh).2.2.2.1
    have hstrict :
        (E_lie.card : ℝ) * ((1 - 4 / r) * k_star + ε * (4 / r + 1)) <
          (N : ℝ) * (γ_d_eq / β) * deltaLog N c_sep β m := by
      have hden_pos : 0 < 2 * k_star * deltaLog N c_sep β m := by positivity
      have hα_mul : β * ρ_lie * ((1 - 4 / r) * k_star + ε * (4 / r + 1)) <
          α * (2 * k_star * deltaLog N c_sep β m) := by
        unfold alphaCrit at hα_thr
        exact (div_lt_iff₀ hden_pos).mp hα_thr
      have h1 : (E_lie.card : ℝ) * ((1 - 4 / r) * k_star + ε * (4 / r + 1)) =
          (E : ℝ) * ρ_lie * ((1 - 4 / r) * k_star + ε * (4 / r + 1)) := by
        simp only [ρ_lie]; field_simp [hE_rpos.ne']
      have h2 : (N : ℝ) * (γ_d_eq / β) * deltaLog N c_sep β m =
          ((E : ℝ) / β) * (α * (2 * k_star * deltaLog N c_sep β m)) := by
        simp only [γ_d_eq, d_bar]; field_simp [hN_pos.ne', hβ.ne']
      rw [h1, h2]
      have hmul := mul_lt_mul_of_pos_left hα_mul (div_pos hE_rpos hβ)
      have hlhs : ((E : ℝ) / β) * (β * ρ_lie * ((1 - 4 / r) * k_star + ε * (4 / r + 1))) =
          (E : ℝ) * ρ_lie * ((1 - 4 / r) * k_star + ε * (4 / r + 1)) := by
        field_simp [hβ.ne']
      linarith
    have hEdge_bound :
        ∑ e : Fin E, ((K_sh e * edgeAlign edges Q_sh R_sh e - clrCost r (K_sh e)) -
          (K_sep e * edgeAlign edges Q_sep R_sep e - clrCost r (K_sep e))) ≤
        (E_lie.card : ℝ) * ((1 - 4 / r) * k_star + ε * (4 / r + 1)) := by
      have hterm : ∀ e : Fin E,
          (K_sh e * edgeAlign edges Q_sh R_sh e - clrCost r (K_sh e)) -
            (K_sep e * edgeAlign edges Q_sep R_sep e - clrCost r (K_sep e)) ≤
          if e ∈ E_lie then (1 - 4 / r) * k_star + ε * (4 / r + 1) else 0 := by
        intro e
        have hc_sh : edgeAlign edges Q_sh R_sh e ≤ 1 :=
          (abs_le.mp (abs_edgeAlign_le_one edges Q_sh R_sh hQsh hRsh e)).2
        by_cases he : e ∈ E_lie
        · rw [if_pos he, hlie e he]
          exact clr_surplus_bound_helper hr hk_star hrest hε_pos hε_le (hKsh e) hc_sh
            (abs_edgeAlign_le_one edges Q_sep R_sep hQsep hRsep e)
        · rw [if_neg he]
          obtain ⟨hcs, hks⟩ := htrue e he
          rw [hcs, hks, mul_one]
          have hsub := clr_surplus_bound_helper hr hk_star hrest hk_star le_rfl (hKsh e) hc_sh
            (show |(1 : ℝ)| ≤ 1 by norm_num)
          have h1 : K_sh e * edgeAlign edges Q_sh R_sh e - clrCost r (K_sh e) ≤
              K_sh e - clrCost r (K_sh e) := by
            have := mul_le_mul_of_nonneg_left hc_sh (hKsh e).le; linarith
          have h2 : K_sh e - clrCost r (K_sh e) ≤ k_star - clrCost r k_star := by
            rcases lt_trichotomy (K_sh e) k_star with hlt | heq | hgt
            · have hcont : ContinuousOn (fun s => s - clrCost r s) (Set.Icc (K_sh e) k_star) := fun s hs =>
                ((hasDerivAt_id s).sub (clrCost_hasDerivAt r s (lt_of_lt_of_le (hKsh e) hs.1))).continuousAt.continuousWithinAt
              have hdiff : ∀ s ∈ Set.Ioo (K_sh e) k_star,
                  HasDerivAt (fun x => x - clrCost r x) (1 - clrCostSlope r s) s := fun s hs =>
                (hasDerivAt_id s).sub (clrCost_hasDerivAt r s (lt_trans (hKsh e) hs.1))
              obtain ⟨ξ, hξ, hslope⟩ := exists_hasDerivAt_eq_slope (fun s => s - clrCost r s)
                (fun s => 1 - clrCostSlope r s) hlt hcont hdiff
              have hmono := clrCostSlope_strictMonoOn hr (lt_trans (hKsh e) hξ.1) hk_star hξ.2
              have hdiv_pos : 0 < ((k_star - clrCost r k_star) - (K_sh e - clrCost r (K_sh e))) / (k_star - K_sh e) := by
                rw [← hslope]; linarith
              linarith [(div_pos_iff_of_pos_right (sub_pos.mpr hlt)).mp hdiv_pos]
            · rw [heq]
            · have hcont : ContinuousOn (fun s => s - clrCost r s) (Set.Icc k_star (K_sh e)) := fun s hs =>
                ((hasDerivAt_id s).sub (clrCost_hasDerivAt r s (lt_of_lt_of_le hk_star hs.1))).continuousAt.continuousWithinAt
              have hdiff : ∀ s ∈ Set.Ioo k_star (K_sh e),
                  HasDerivAt (fun x => x - clrCost r x) (1 - clrCostSlope r s) s := fun s hs =>
                (hasDerivAt_id s).sub (clrCost_hasDerivAt r s (lt_trans hk_star hs.1))
              obtain ⟨ξ, hξ, hslope⟩ := exists_hasDerivAt_eq_slope (fun s => s - clrCost r s)
                (fun s => 1 - clrCostSlope r s) hgt hcont hdiff
              have hmono := clrCostSlope_strictMonoOn hr hk_star (lt_trans hk_star hξ.1) hξ.1
              have hdiv_neg : ((K_sh e - clrCost r (K_sh e)) - (k_star - clrCost r k_star)) / (K_sh e - k_star) < 0 := by
                rw [← hslope]; linarith
              linarith [((div_neg_iff.mp hdiv_neg).resolve_left (fun h => by linarith [h.2])).1]
          linarith
      calc
        ∑ e : Fin E, ((K_sh e * edgeAlign edges Q_sh R_sh e - clrCost r (K_sh e)) -
            (K_sep e * edgeAlign edges Q_sep R_sep e - clrCost r (K_sep e)))
            ≤ ∑ e : Fin E, (if e ∈ E_lie then (1 - 4 / r) * k_star + ε * (4 / r + 1) else 0) :=
          Finset.sum_le_sum fun e _ => hterm e
        _ = (E_lie.card : ℝ) * ((1 - 4 / r) * k_star + ε * (4 / r + 1)) := by
          rw [Finset.sum_ite_mem, Finset.univ_inter, Finset.sum_const, nsmul_eq_mul]
    have hEdge_split :
        (∑ e : Fin E, (K_sh e * edgeAlign edges Q_sh R_sh e - clrCost r (K_sh e))) -
        (∑ e : Fin E, (K_sep e * edgeAlign edges Q_sep R_sep e - clrCost r (K_sep e))) ≤
        (E_lie.card : ℝ) * ((1 - 4 / r) * k_star + ε * (4 / r + 1)) := by
      rw [← Finset.sum_sub_distrib]; exact hEdge_bound
    unfold faithfulGaugeCapital
    linarith
  · intro η_R η_K T hηR hηK Q R K hK0 hQ hR hdQ hdR hdK
    have hbase := faithful_gauge_clr_ascent_on_interval edges r η_R η_K γ₁ γ₂ γ_d_eq β T
      hr hηR hηK hβ.ne' Q R K hK0 hQ hR hdQ hdR hdK
    exact ⟨fun t ht e => (hbase.1 t ht e).1, hbase.2⟩

end
end Platonic.PrimeCyclotomicHorizon
