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
# R-X14 Formal Proof Packet — Squarefree Composite-Ladder Minimax Geometry, Horizon Law & Parity Lift

Directly imports `Foundation.Rung0_Substrate.FaithfulGaugeCoherenceCapital` (`18f6765b3`) and
proves universal laws for arbitrary squarefree composites (`N = ∏ p_j` with pairwise distinct
primes) and arbitrary ambient dimensions `d : ℕ` governing Experiment R-X14:

1. **Universal Prime Character Sum & Exact Direct-Sum Minimax Theorem (Upper + Matching Lower Bound):**
   - `general_prime_cosine_sum`: For ANY prime `p` and `d : ℕ` with `¬ (p ∣ d)`,
     `∑ m ∈ Finset.Ico 1 p, Real.cos (2 * π * m * d / p) = -1`.
   - `direct_sum_character_minimax_upper_and_attainment`: For ANY finite family of `k ≥ 1` pairwise
     distinct primes `p : Fin k → ℕ` (squarefree modulus `N = ∏ j, p j` and `S = ∑ j, (1 - 1 / p j)`),
     the balanced direct-sum prime-factor character kernel achieves `K_bal(0) = 1`,
     `K_bal(d) ≤ 1 - 1/S` for every `¬ (N ∣ d)`, and EXACT attainment `K_bal(d_j) = 1 - 1/S` at
     every single-factor CRT step `d_j = ∏_{i ≠ j} p_i`.
   - `direct_sum_character_minimax_lower_bound`: Exact optimality converse — for ANY probability
     weights `w : Fin k → ℝ` (`∑ w_j = 1`) on the direct-sum prime-factor character family,
     `∃ j₀, 1 - 1/S ≤ K_w(d_{j₀})`. Thus `c*(N) = 1 - 1/S(N)` is the sharp minimax off-diagonal
     cosine over all character weightings within this direct-sum family (this is a weight-optimality
     theorem, not a dimension-minimality lower bound over arbitrary embeddings).
   - `universal_prime_cauterization_and_ladder_values`: `c*(p) < 1 - 1/k` for EVERY `k` primes
     (in particular `c* < 2/3 < 4/5` for all 3-prime and `c* < 3/4 < 4/5` for all 4-prime
     squarefree composites, automatically inside the `r = 5` CLR lie-cauterization zone), plus
     exact ordered ladder values `29/59 < 43/85 < 71/137 < 81/151 < 383/593 < 4/5` for
     `N ∈ {30, 42, 66, 70, 210}`.

2. **Constructive Direct-Sum Spherical Realization (`d = ∑_j (p_j - 1)`) & Universal `O(d) ↪ SO(d+1)` Parity Lift:**
   - `prime_simplex_realization_minimal_dim`: Constructive real `(p - 1)`-dimensional spherical
     embedding for EVERY prime `p` (`1D` parity for `p = 2`, `(p-1)/2` orthogonal Fourier planes
     for odd prime `p`) whose exact inner product equals the normalized character `χ_p(|y - x|)`.
   - `direct_sum_minimal_sphere_realization`: Constructive balanced direct sum in `d = ∑_j (p_j - 1)`
     real dimensions for any pairwise-distinct prime family has unit norms and exact inner product
     `K_bal(|y - x|) ≤ 1 - 1/S(p)` for all distinct `x ≠ y ∈ Fin N`.
   - `general_parity_lift_embeds_od_in_sod_plus_one`: Universal block parity-lift `U ↦ U ⊕ det(U)`
     maps EVERY `U ∈ O(d)` into `SO(d + 1)` as an exact group homomorphism preserving orthogonality,
     `det = +1`, and unit-sphere transport on `q ⊕ 0` (covering `Z_30 ⊂ SO(8)`, `Z_42 ⊂ SO(10)`,
     `Z_70 ⊂ SO(12)`, `Z_66 ⊂ SO(14)`, `Z_210 ⊂ SO(14)`, and arbitrary squarefree `N = ∏ p_j` in
     `SO(1 + ∑(p_j - 1))`).

3. **Inverse-Temperature Horizon Law & Monotone Collapse Susceptibility:**
   - `inverse_temperature_horizon_law`: Exact iff
     `Δ_log(N, c, β, m) > 0 ↔ β > log((N - 1)/(m - 1)) / (1 - c)`, specializing at `m = 2`,
     `c = 1 - 1/S` to the exact horizon `β_min(N) = S(N) * log(N - 1)`.
   - `beta12_horizon_separation_rx14_ladder_vs_210`: Verified separation showing all four R-X14
     ladder moduli `N ∈ {30, 42, 66, 70}` lie strictly inside the `β = 12` horizon (`Δ_log > 0`),
     whereas the 4-prime primorial `N = 210` lies strictly beyond it (`Δ_log < 0`).
   - `monotone_collapse_susceptibility_in_N_and_cmax`: `Δ_log` is strictly decreasing in `N` and
     `c`, so the conditional sufficient threshold `α_crit` is strictly increasing in both `N` and
     `c` (in particular strictly climbing along `Z_30 → Z_42 → Z_66 → Z_70`).

4. **Conditional Squarefree-Ladder Global Quotient-Dominance & Zero-Work Autonomous Ascent:**
   - `composite_ladder_global_quotient_dominance_and_ascent`: Conditional ideal-witness comparison
     on `Foundation.Rung0.FaithfulGaugeCoherenceCapital.faithfulGaugeCapital` (assuming exact
     true-edge alignment, resting/starved bonds `k*` and `ε`, pairwise overlap `≤ c*(p)`,
     favorable combined bulk-penalty ordering `hbulk`, and an exact `m`-to-1 multiplicity
     condition at every shadow site), paired with autonomous zero-work `[0, T]` `MonotoneOn`
     ascent and `K_e(t) > 0`.
-/

namespace Platonic.PrimeLadderPhase

open scoped Matrix BigOperators
open Matrix Foundation.Rung0
open Foundation.Rung0.JointCoherenceAscent
open Foundation.Rung0.SettledLattice
open Foundation.Rung0.ZeroNNFrontier
open Foundation.Rung0.SpectralLoheNystrom
open Foundation.Rung0.FaithfulGaugeCoherenceCapital

noncomputable section

/-! ## Section 1: Universal Prime Cosine Sum & Direct-Sum Character Minimax Law -/

/-- Normalized simplex character kernel for a prime `p`:
`χ_p(d) = (1 / (p - 1)) * ∑_{m=1}^{p-1} cos(2π m d / p)`. -/
def primeChar (p d : ℕ) : ℝ :=
  (1 / ((p - 1 : ℕ) : ℝ)) * ∑ m ∈ Finset.Ico 1 p, Real.cos (2 * Real.pi * (m : ℝ) * (d : ℝ) / (p : ℝ))

/-- Harmonic factor sum `S(p) = ∑_{j : Fin k} (1 - 1 / p_j)` for a finite prime family `p`. -/
def primeFactorSum {k : ℕ} (p : Fin k → ℕ) : ℝ :=
  ∑ j : Fin k, (1 - 1 / (p j : ℝ))

/-- Balanced minimax probability weights `w*_j = (1 - 1 / p_j) / S(p)`. -/
def minimaxWeight {k : ℕ} (p : Fin k → ℕ) (j : Fin k) : ℝ :=
  (1 - 1 / (p j : ℝ)) / primeFactorSum p

/-- Weighted direct-sum prime-factor character kernel `K(p, w, d) = ∑_j w_j χ_{p_j}(d)`. -/
def directSumKernel {k : ℕ} (p : Fin k → ℕ) (w : Fin k → ℝ) (d : ℕ) : ℝ :=
  ∑ j : Fin k, w j * primeChar (p j) d

/-- Squarefree composite modulus `N(p) = ∏_{j : Fin k} p_j`. -/
def compositeMod {k : ℕ} (p : Fin k → ℕ) : ℕ :=
  ∏ j : Fin k, p j

/-- Single-factor CRT coset step `d_{j₀} = ∏_{j ≠ j₀} p_j`. -/
def crtStep {k : ℕ} (p : Fin k → ℕ) (j₀ : Fin k) : ℕ :=
  ∏ j ∈ Finset.univ.erase j₀, p j

/-- **THEOREM 1 — UNIVERSAL PRIME COSINE SUM.**
For ANY prime `p` and ANY `d : ℕ` not divisible by `p`,
`∑_{m=1}^{p-1} cos(2π m d / p) = -1`. -/
theorem general_prime_cosine_sum {p d : ℕ} (hp : Nat.Prime p) (hd : ¬ (p ∣ d)) :
    ∑ m ∈ Finset.Ico 1 p, Real.cos (2 * Real.pi * (m : ℝ) * (d : ℝ) / (p : ℝ)) = -1 := by
  have hp_pos : (0 : ℝ) < (p : ℝ) := Nat.cast_pos.mpr hp.pos
  set θ : ℝ := 2 * Real.pi * (d : ℝ) / (p : ℝ)
  set ζ : ℂ := Complex.exp ((θ : ℂ) * Complex.I)
  have hζ_ne_one : ζ ≠ 1 := by
    intro h1
    rw [Complex.exp_eq_one_iff] at h1
    obtain ⟨n, hn⟩ := h1
    have hI : (Complex.I : ℂ) ≠ 0 := Complex.I_ne_zero
    have hmul : (θ : ℂ) * Complex.I = ((n : ℝ) * (2 * Real.pi) : ℂ) * Complex.I := by
      convert hn using 1
      push_cast; ring
    have hθ_eq : θ = (n : ℝ) * (2 * Real.pi) := by
      have hc := mul_right_cancel₀ hI hmul
      exact_mod_cast hc
    have hdp : (d : ℝ) = (n : ℝ) * (p : ℝ) := by
      have h2pi : (2 * Real.pi : ℝ) ≠ 0 := mul_ne_zero two_ne_zero Real.pi_ne_zero
      have h1' : (2 * Real.pi) * (d : ℝ) = (2 * Real.pi) * ((n : ℝ) * (p : ℝ)) := by
        have hθp : θ * (p : ℝ) = 2 * Real.pi * (d : ℝ) := by
          simp only [θ]; field_simp [hp_pos.ne']
        nlinarith [hθ_eq, hθp]
      exact mul_left_cancel₀ h2pi h1'
    have hdp_int : (d : ℤ) = n * (p : ℤ) := by exact_mod_cast hdp
    have hdvd_int : (p : ℤ) ∣ (d : ℤ) := ⟨n, by linarith⟩
    exact hd (Int.ofNat_dvd.mp hdvd_int)
  have hζ_pow : ζ ^ p = 1 := by
    rw [← Complex.exp_nat_mul]
    have harg : (p : ℂ) * ((θ : ℂ) * Complex.I) = (d : ℂ) * (2 * Real.pi * Complex.I) := by
      have hpr : (p : ℝ) * θ = (d : ℝ) * (2 * Real.pi) := by
        simp only [θ]; field_simp [hp_pos.ne']
      calc
        (p : ℂ) * ((θ : ℂ) * Complex.I) = (((p : ℝ) * θ : ℝ) : ℂ) * Complex.I := by
          push_cast; ring
        _ = (((d : ℝ) * (2 * Real.pi) : ℝ) : ℂ) * Complex.I := by rw [hpr]
        _ = (d : ℂ) * (2 * Real.pi * Complex.I) := by push_cast; ring
    rw [harg]
    exact Complex.exp_nat_mul_two_pi_mul_I d
  have hsum_zero : ∑ m ∈ Finset.range p, ζ ^ m = 0 := by
    have hgeom := geom_sum_mul ζ p
    rw [hζ_pow, sub_self] at hgeom
    exact (mul_eq_zero.mp hgeom).resolve_right (sub_ne_zero.mpr hζ_ne_one)
  have hsplit : ∑ m ∈ Finset.range p, ζ ^ m = 1 + ∑ m ∈ Finset.Ico 1 p, ζ ^ m := by
    have hp1 : 1 ≤ p := hp.one_le
    rw [Finset.range_eq_Ico]
    rw [← Finset.sum_Ico_consecutive (f := fun m => ζ ^ m) (Nat.zero_le 1) hp1]
    simp
  have hico : ∑ m ∈ Finset.Ico 1 p, ζ ^ m = -1 := by
    linear_combination hsum_zero - hsplit
  have hre := congrArg Complex.re hico
  rw [Complex.re_sum] at hre
  have hterm : ∀ m ∈ Finset.Ico 1 p,
      (ζ ^ m).re = Real.cos (2 * Real.pi * (m : ℝ) * (d : ℝ) / (p : ℝ)) := by
    intro m _
    rw [← Complex.exp_nat_mul]
    have hm : (m : ℂ) * ((θ : ℂ) * Complex.I) =
        (((2 * Real.pi * (m : ℝ) * (d : ℝ) / (p : ℝ) : ℝ) : ℂ) * Complex.I) := by
      simp only [θ]
      push_cast
      ring
    rw [hm, Complex.exp_ofReal_mul_I_re]
  rw [Finset.sum_congr rfl hterm] at hre
  simpa using hre

lemma primeChar_of_dvd {p d : ℕ} (hp : Nat.Prime p) (hd : p ∣ d) : primeChar p d = 1 := by
  obtain ⟨q, rfl⟩ := hd
  have hp_pos : (0 : ℝ) < (p : ℝ) := Nat.cast_pos.mpr hp.pos
  have hp1_pos : (0 : ℝ) < ((p - 1 : ℕ) : ℝ) := by
    have : 1 < p := hp.one_lt
    exact_mod_cast (show 0 < p - 1 by omega)
  unfold primeChar
  have hterm : ∀ m ∈ Finset.Ico 1 p,
      Real.cos (2 * Real.pi * (m : ℝ) * ((p * q : ℕ) : ℝ) / (p : ℝ)) = 1 := by
    intro m _
    have harg : 2 * Real.pi * (m : ℝ) * ((p * q : ℕ) : ℝ) / (p : ℝ) =
        ((m * q : ℕ) : ℝ) * (2 * Real.pi) := by
      push_cast; field_simp [hp_pos.ne']
    rw [harg, Real.cos_nat_mul_two_pi]
  rw [Finset.sum_congr rfl hterm, Finset.sum_const, Nat.card_Ico, nsmul_eq_mul, mul_one]
  field_simp [hp1_pos.ne']

lemma primeChar_of_not_dvd {p d : ℕ} (hp : Nat.Prime p) (hd : ¬ (p ∣ d)) :
    primeChar p d = -(1 / ((p - 1 : ℕ) : ℝ)) := by
  unfold primeChar
  rw [general_prime_cosine_sum hp hd]
  ring

lemma primeChar_le_one {p d : ℕ} (hp : Nat.Prime p) : primeChar p d ≤ 1 := by
  by_cases hd : p ∣ d
  · rw [primeChar_of_dvd hp hd]
  · rw [primeChar_of_not_dvd hp hd]
    have hp1_pos : (0 : ℝ) < ((p - 1 : ℕ) : ℝ) := by
      have := hp.one_lt; exact_mod_cast (show 0 < p - 1 by omega)
    have : 0 < 1 / ((p - 1 : ℕ) : ℝ) := div_pos one_pos hp1_pos
    linarith

lemma one_sub_primeChar_of_not_dvd {p d : ℕ} (hp : Nat.Prime p) (hd : ¬ (p ∣ d)) :
    1 - primeChar p d = (p : ℝ) / ((p - 1 : ℕ) : ℝ) := by
  rw [primeChar_of_not_dvd hp hd]
  have hp1_pos : (0 : ℝ) < ((p - 1 : ℕ) : ℝ) := by
    have := hp.one_lt; exact_mod_cast (show 0 < p - 1 by omega)
  have hp_cast : ((p - 1 : ℕ) : ℝ) + 1 = (p : ℝ) := by
    have := hp.one_le; exact_mod_cast (Nat.sub_add_cancel this)
  field_simp [hp1_pos.ne']
  linarith

lemma one_sub_inv_prime_pos {p : ℕ} (hp : Nat.Prime p) : 0 < 1 - 1 / (p : ℝ) := by
  have h2 : (2 : ℝ) ≤ (p : ℝ) := by exact_mod_cast hp.two_le
  have hp_pos : (0 : ℝ) < (p : ℝ) := by linarith
  have : 1 / (p : ℝ) < 1 := (div_lt_one hp_pos).mpr (by linarith)
  linarith

lemma primeFactorSum_pos {k : ℕ} (hk : 0 < k) {p : Fin k → ℕ} (hprime : ∀ j, Nat.Prime (p j)) :
    0 < primeFactorSum p := by
  unfold primeFactorSum
  haveI : Nonempty (Fin k) := ⟨⟨0, hk⟩⟩
  exact Finset.sum_pos (fun j _ => one_sub_inv_prime_pos (hprime j)) Finset.univ_nonempty

lemma factor_identity {p : ℕ} (hp : Nat.Prime p) :
    (1 - 1 / (p : ℝ)) * ((p : ℝ) / ((p - 1 : ℕ) : ℝ)) = 1 := by
  have hp_pos : (0 : ℝ) < (p : ℝ) := Nat.cast_pos.mpr hp.pos
  have hp1_pos : (0 : ℝ) < ((p - 1 : ℕ) : ℝ) := by
    have := hp.one_lt; exact_mod_cast (show 0 < p - 1 by omega)
  have hp_cast : ((p - 1 : ℕ) : ℝ) = (p : ℝ) - 1 := by
    have h : ((p - 1 : ℕ) : ℝ) + 1 = (p : ℝ) := by exact_mod_cast Nat.sub_add_cancel hp.one_le
    linarith
  rw [hp_cast]
  have hsub : (p : ℝ) - 1 ≠ 0 := by linarith [hp_cast]
  field_simp [hp_pos.ne', hsub]

lemma crtStep_not_dvd_self {k : ℕ} {p : Fin k → ℕ}
    (hprime : ∀ j, Nat.Prime (p j)) (hinj : Function.Injective p) (j₀ : Fin k) :
    ¬ (p j₀ ∣ crtStep p j₀) := by
  intro hdvd
  unfold crtStep at hdvd
  rw [(hprime j₀).prime.dvd_finsetProd_iff] at hdvd
  obtain ⟨j, hj_mem, hj_dvd⟩ := hdvd
  have hne : j ≠ j₀ := (Finset.mem_erase.mp hj_mem).1
  have heq : p j₀ = p j := ((Nat.prime_dvd_prime_iff_eq (hprime j₀) (hprime j)).mp hj_dvd)
  exact hne (hinj heq.symm)

lemma crtStep_dvd_other {k : ℕ} {p : Fin k → ℕ} {j j₀ : Fin k} (hne : j ≠ j₀) :
    p j ∣ crtStep p j₀ := by
  unfold crtStep
  exact Finset.dvd_prod_of_mem p (Finset.mem_erase.mpr ⟨hne, Finset.mem_univ j⟩)

lemma crtStep_not_dvd_mod {k : ℕ} {p : Fin k → ℕ}
    (hprime : ∀ j, Nat.Prime (p j)) (hinj : Function.Injective p) (j₀ : Fin k) :
    ¬ (compositeMod p ∣ crtStep p j₀) := by
  intro hdvd
  have hj₀ : p j₀ ∣ compositeMod p := Finset.dvd_prod_of_mem p (Finset.mem_univ j₀)
  exact crtStep_not_dvd_self hprime hinj j₀ (dvd_trans hj₀ hdvd)

/-- **THEOREM 2 — EXACT UNIVERSAL DIRECT-SUM CHARACTER MINIMAX UPPER BOUND & ATTAINMENT.**
For ANY finite family of `k ≥ 1` distinct primes `p : Fin k → ℕ`, the balanced direct-sum
prime-factor character kernel `K(p, w*, d)` has unit self-overlap (`K(0) = 1`), satisfies
`K(p, w*, d) ≤ 1 - 1 / S(p)` for EVERY `d` not divisible by `N(p) = ∏ p_j`, and attains
`K(p, w*, d_{j₀}) = 1 - 1 / S(p)` EXACTLY at every single-factor CRT step `d_{j₀} = ∏_{j ≠ j₀} p_j`. -/
theorem direct_sum_character_minimax_upper_and_attainment {k : ℕ} (hk : 0 < k)
    (p : Fin k → ℕ) (hprime : ∀ j, Nat.Prime (p j)) (hinj : Function.Injective p) :
    (0 < primeFactorSum p) ∧
    (∀ j, 0 < minimaxWeight p j) ∧
    (∑ j : Fin k, minimaxWeight p j = 1) ∧
    (directSumKernel p (minimaxWeight p) 0 = 1) ∧
    (∀ d : ℕ, ¬ (compositeMod p ∣ d) → directSumKernel p (minimaxWeight p) d ≤ 1 - 1 / primeFactorSum p) ∧
    (∀ j₀ : Fin k, ¬ (compositeMod p ∣ crtStep p j₀) ∧
      directSumKernel p (minimaxWeight p) (crtStep p j₀) = 1 - 1 / primeFactorSum p) := by
  have hS : 0 < primeFactorSum p := primeFactorSum_pos hk hprime
  have hw_pos : ∀ j, 0 < minimaxWeight p j := fun j =>
    div_pos (one_sub_inv_prime_pos (hprime j)) hS
  have hw_sum : ∑ j : Fin k, minimaxWeight p j = 1 := by
    unfold minimaxWeight
    rw [← Finset.sum_div]
    change primeFactorSum p / primeFactorSum p = 1
    exact div_self hS.ne'
  have hK0 : directSumKernel p (minimaxWeight p) 0 = 1 := by
    unfold directSumKernel
    have h0 : ∀ j : Fin k, primeChar (p j) 0 = 1 := fun j => primeChar_of_dvd (hprime j) (dvd_zero _)
    simp only [h0, mul_one]
    exact hw_sum
  have hupper : ∀ d : ℕ, ¬ (compositeMod p ∣ d) →
      directSumKernel p (minimaxWeight p) d ≤ 1 - 1 / primeFactorSum p := by
    intro d hndvd
    have hex : ∃ j₀ : Fin k, ¬ (p j₀ ∣ d) := by
      by_contra hall
      push Not at hall
      have hdvd_all : compositeMod p ∣ d := by
        unfold compositeMod
        have hsub : ∀ s : Finset (Fin k), (∀ j ∈ s, p j ∣ d) → (∏ j ∈ s, p j) ∣ d := by
          intro s
          induction s using Finset.cons_induction with
          | empty => intro _; exact one_dvd d
          | cons a s ha ih =>
            intro hall'
            rw [Finset.prod_cons]
            have ha_dvd : p a ∣ d := hall' a (Finset.mem_cons_self a s)
            have hs_dvd : (∏ j ∈ s, p j) ∣ d := ih (fun j hj => hall' j (Finset.mem_cons_of_mem hj))
            have hcop_a : Nat.Coprime (p a) (∏ j ∈ s, p j) :=
              Nat.Coprime.prod_right fun j hj =>
                (Nat.coprime_primes (hprime a) (hprime j)).mpr (fun heq => ha (hinj heq ▸ hj))
            exact hcop_a.mul_dvd_of_dvd_of_dvd ha_dvd hs_dvd
        exact hsub Finset.univ (fun j _ => hall j)
      exact hndvd hdvd_all
    obtain ⟨j₀, hj₀⟩ := hex
    have hdiff : 1 - directSumKernel p (minimaxWeight p) d =
        ∑ j : Fin k, minimaxWeight p j * (1 - primeChar (p j) d) := by
      unfold directSumKernel
      calc
        1 - ∑ j : Fin k, minimaxWeight p j * primeChar (p j) d
            = (∑ j : Fin k, minimaxWeight p j) - ∑ j : Fin k, minimaxWeight p j * primeChar (p j) d := by
              rw [hw_sum]
        _ = ∑ j : Fin k, (minimaxWeight p j - minimaxWeight p j * primeChar (p j) d) := by
              rw [Finset.sum_sub_distrib]
        _ = ∑ j : Fin k, minimaxWeight p j * (1 - primeChar (p j) d) := by
              refine Finset.sum_congr rfl fun j _ => by ring
    have hnonneg : ∀ j : Fin k, 0 ≤ minimaxWeight p j * (1 - primeChar (p j) d) := fun j =>
      mul_nonneg (hw_pos j).le (sub_nonneg.mpr (primeChar_le_one (hprime j)))
    have hsingle : minimaxWeight p j₀ * (1 - primeChar (p j₀) d) ≤
        ∑ j : Fin k, minimaxWeight p j * (1 - primeChar (p j) d) :=
      Finset.single_le_sum (fun j _ => hnonneg j) (Finset.mem_univ j₀)
    have hval : minimaxWeight p j₀ * (1 - primeChar (p j₀) d) = 1 / primeFactorSum p := by
      rw [one_sub_primeChar_of_not_dvd (hprime j₀) hj₀]
      unfold minimaxWeight
      rw [div_mul_eq_mul_div, factor_identity (hprime j₀)]
    linarith
  have hattain : ∀ j₀ : Fin k, ¬ (compositeMod p ∣ crtStep p j₀) ∧
      directSumKernel p (minimaxWeight p) (crtStep p j₀) = 1 - 1 / primeFactorSum p := by
    intro j₀
    refine ⟨crtStep_not_dvd_mod hprime hinj j₀, ?_⟩
    have hdiff : 1 - directSumKernel p (minimaxWeight p) (crtStep p j₀) =
        ∑ j : Fin k, minimaxWeight p j * (1 - primeChar (p j) (crtStep p j₀)) := by
      unfold directSumKernel
      calc
        1 - ∑ j : Fin k, minimaxWeight p j * primeChar (p j) (crtStep p j₀)
            = (∑ j : Fin k, minimaxWeight p j) -
              ∑ j : Fin k, minimaxWeight p j * primeChar (p j) (crtStep p j₀) := by rw [hw_sum]
        _ = ∑ j : Fin k, (minimaxWeight p j - minimaxWeight p j * primeChar (p j) (crtStep p j₀)) := by
              rw [Finset.sum_sub_distrib]
        _ = ∑ j : Fin k, minimaxWeight p j * (1 - primeChar (p j) (crtStep p j₀)) := by
              refine Finset.sum_congr rfl fun j _ => by ring
    have hzero : ∀ j : Fin k, j ≠ j₀ →
        minimaxWeight p j * (1 - primeChar (p j) (crtStep p j₀)) = 0 := by
      intro j hne
      rw [primeChar_of_dvd (hprime j) (crtStep_dvd_other hne), sub_self, mul_zero]
    rw [Finset.sum_eq_single j₀ (fun j _ hne => hzero j hne) (fun h => (h (Finset.mem_univ j₀)).elim)] at hdiff
    rw [one_sub_primeChar_of_not_dvd (hprime j₀) (crtStep_not_dvd_self hprime hinj j₀)] at hdiff
    have hval : minimaxWeight p j₀ * ((p j₀ : ℝ) / ((p j₀ - 1 : ℕ) : ℝ)) = 1 / primeFactorSum p := by
      unfold minimaxWeight
      rw [div_mul_eq_mul_div, factor_identity (hprime j₀)]
    linarith
  exact ⟨hS, hw_pos, hw_sum, hK0, hupper, hattain⟩

/-- **THEOREM 3 — EXACT MINIMAX OPTIMALITY CONVERSE (SHARP LOWER BOUND).**
For ANY finite family of `k ≥ 1` distinct primes `p : Fin k → ℕ` and ANY probability weighting
`w : Fin k → ℝ` (`∑_j w_j = 1`), at least one single-factor CRT step `d_{j₀} = ∏_{j ≠ j₀} p_j`
has overlap at least `1 - 1 / S(p)`. No direct-sum prime-factor weighting can beat `c*(p) = 1 - 1/S(p)`. -/
theorem direct_sum_character_minimax_lower_bound {k : ℕ} (hk : 0 < k)
    (p : Fin k → ℕ) (hprime : ∀ j, Nat.Prime (p j)) (hinj : Function.Injective p)
    (w : Fin k → ℝ) (hw_sum : ∑ j : Fin k, w j = 1) :
    ∃ j₀ : Fin k, 1 - 1 / primeFactorSum p ≤ directSumKernel p w (crtStep p j₀) := by
  have hS : 0 < primeFactorSum p := primeFactorSum_pos hk hprime
  by_contra hlt
  push Not at hlt
  have hgt_w : ∀ j₀ : Fin k, (1 - 1 / (p j₀ : ℝ)) / primeFactorSum p < w j₀ := by
    intro j₀
    have hdiff : 1 - directSumKernel p w (crtStep p j₀) =
        w j₀ * ((p j₀ : ℝ) / ((p j₀ - 1 : ℕ) : ℝ)) := by
      unfold directSumKernel
      have hsub : 1 - ∑ j : Fin k, w j * primeChar (p j) (crtStep p j₀) =
          ∑ j : Fin k, w j * (1 - primeChar (p j) (crtStep p j₀)) := by
        calc
          1 - ∑ j : Fin k, w j * primeChar (p j) (crtStep p j₀)
              = (∑ j : Fin k, w j) - ∑ j : Fin k, w j * primeChar (p j) (crtStep p j₀) := by rw [hw_sum]
          _ = ∑ j : Fin k, (w j - w j * primeChar (p j) (crtStep p j₀)) := by rw [Finset.sum_sub_distrib]
          _ = ∑ j : Fin k, w j * (1 - primeChar (p j) (crtStep p j₀)) := by
                refine Finset.sum_congr rfl fun j _ => by ring
      rw [hsub]
      rw [Finset.sum_eq_single j₀
        (fun j _ hne => by rw [primeChar_of_dvd (hprime j) (crtStep_dvd_other hne), sub_self, mul_zero])
        (fun h => (h (Finset.mem_univ j₀)).elim)]
      rw [one_sub_primeChar_of_not_dvd (hprime j₀) (crtStep_not_dvd_self hprime hinj j₀)]
    have h1 : 1 / primeFactorSum p < w j₀ * ((p j₀ : ℝ) / ((p j₀ - 1 : ℕ) : ℝ)) := by
      linarith [hlt j₀]
    have hfac_pos : 0 < 1 - 1 / (p j₀ : ℝ) := one_sub_inv_prime_pos (hprime j₀)
    have hmul := mul_lt_mul_of_pos_left h1 hfac_pos
    have hrhs : (1 - 1 / (p j₀ : ℝ)) * (w j₀ * ((p j₀ : ℝ) / ((p j₀ - 1 : ℕ) : ℝ))) = w j₀ := by
      calc
        (1 - 1 / (p j₀ : ℝ)) * (w j₀ * ((p j₀ : ℝ) / ((p j₀ - 1 : ℕ) : ℝ)))
            = w j₀ * ((1 - 1 / (p j₀ : ℝ)) * ((p j₀ : ℝ) / ((p j₀ - 1 : ℕ) : ℝ))) := by ring
        _ = w j₀ * 1 := by rw [factor_identity (hprime j₀)]
        _ = w j₀ := mul_one _
    rw [hrhs] at hmul
    have hlhs : (1 - 1 / (p j₀ : ℝ)) * (1 / primeFactorSum p) = (1 - 1 / (p j₀ : ℝ)) / primeFactorSum p := by ring
    linarith
  haveI : Nonempty (Fin k) := ⟨⟨0, hk⟩⟩
  have hsum_lt : ∑ j : Fin k, (1 - 1 / (p j : ℝ)) / primeFactorSum p < ∑ j : Fin k, w j :=
    Finset.sum_lt_sum_of_nonempty Finset.univ_nonempty (fun j _ => hgt_w j)
  have hlhs_one : ∑ j : Fin k, (1 - 1 / (p j : ℝ)) / primeFactorSum p = 1 := by
    rw [← Finset.sum_div]
    exact div_self hS.ne'
  linarith

/-- **THEOREM 4 — UNIVERSAL `k`-PRIME CAUTERIZATION BOUND & EXACT R-X14 LADDER SPECTRUM.**
For EVERY `k ≥ 1` distinct primes, `c*(p) = 1 - 1/S(p) < 1 - 1/k`. Consequently:
- Every 3-prime squarefree composite satisfies `c* < 2/3 < 4/5`,
- Every 4-prime squarefree composite satisfies `c* < 3/4 < 4/5`
(both automatically inside the `r = 5` CLR lie-cauterization zone `4/r = 4/5`), and the exact
R-X14 composite ladder satisfies `c*(30) < c*(42) < c*(66) < c*(70) < c*(210) < 4/5`. -/
theorem universal_prime_cauterization_and_ladder_values :
    (∀ {k : ℕ}, 0 < k → ∀ (p : Fin k → ℕ), (∀ j, Nat.Prime (p j)) →
      1 - 1 / primeFactorSum p < 1 - 1 / (k : ℝ)) ∧
    (∀ (p : Fin 3 → ℕ), (∀ j, Nat.Prime (p j)) → 1 - 1 / primeFactorSum p < 2 / 3) ∧
    (∀ (p : Fin 4 → ℕ), (∀ j, Nat.Prime (p j)) → 1 - 1 / primeFactorSum p < 3 / 4) ∧
    (primeFactorSum ![2, 3, 5] = 59 / 30 ∧ 1 - 1 / primeFactorSum ![2, 3, 5] = 29 / 59) ∧
    (primeFactorSum ![2, 3, 7] = 85 / 42 ∧ 1 - 1 / primeFactorSum ![2, 3, 7] = 43 / 85) ∧
    (primeFactorSum ![2, 3, 11] = 137 / 66 ∧ 1 - 1 / primeFactorSum ![2, 3, 11] = 71 / 137) ∧
    (primeFactorSum ![2, 5, 7] = 151 / 70 ∧ 1 - 1 / primeFactorSum ![2, 5, 7] = 81 / 151) ∧
    (primeFactorSum ![2, 3, 5, 7] = 593 / 210 ∧ 1 - 1 / primeFactorSum ![2, 3, 5, 7] = 383 / 593) ∧
    ((29 : ℝ) / 59 < 43 / 85 ∧ (43 : ℝ) / 85 < 71 / 137 ∧
     (71 : ℝ) / 137 < 81 / 151 ∧ (81 : ℝ) / 151 < 383 / 593 ∧ (383 : ℝ) / 593 < 4 / 5) := by
  have hgen : ∀ {k : ℕ} (hk : 0 < k) (p : Fin k → ℕ), (∀ j, Nat.Prime (p j)) →
      1 - 1 / primeFactorSum p < 1 - 1 / (k : ℝ) := by
    intro k hk p hprime
    have hS_pos : 0 < primeFactorSum p := primeFactorSum_pos hk hprime
    have hk_pos : (0 : ℝ) < (k : ℝ) := Nat.cast_pos.mpr hk
    have hS_lt_k : primeFactorSum p < (k : ℝ) := by
      unfold primeFactorSum
      have hterm : ∀ j : Fin k, 1 - 1 / (p j : ℝ) < 1 := fun j => by
        have hp_pos : (0 : ℝ) < (p j : ℝ) := Nat.cast_pos.mpr (hprime j).pos
        have : 0 < 1 / (p j : ℝ) := div_pos one_pos hp_pos
        linarith
      haveI : Nonempty (Fin k) := ⟨⟨0, hk⟩⟩
      have hlt := Finset.sum_lt_sum_of_nonempty Finset.univ_nonempty (fun j _ => hterm j)
      simpa using hlt
    have hinv : 1 / (k : ℝ) < 1 / primeFactorSum p := one_div_lt_one_div_of_lt hS_pos hS_lt_k
    linarith
  refine ⟨hgen, ?_, ?_, ?_, ?_, ?_, ?_, ?_, by norm_num⟩
  · intro p hp
    have h := hgen (by omega : 0 < 3) p hp
    linarith [show (1 : ℝ) - 1 / (3 : ℕ) = 2 / 3 by norm_num]
  · intro p hp
    have h := hgen (by omega : 0 < 4) p hp
    linarith [show (1 : ℝ) - 1 / (4 : ℕ) = 3 / 4 by norm_num]
  · have hS : primeFactorSum ![2, 3, 5] = 59 / 30 := by
      simp [primeFactorSum, Fin.sum_univ_three]; norm_num
    exact ⟨hS, by rw [hS]; norm_num⟩
  · have hS : primeFactorSum ![2, 3, 7] = 85 / 42 := by
      simp [primeFactorSum, Fin.sum_univ_three]; norm_num
    exact ⟨hS, by rw [hS]; norm_num⟩
  · have hS : primeFactorSum ![2, 3, 11] = 137 / 66 := by
      simp [primeFactorSum, Fin.sum_univ_three]; norm_num
    exact ⟨hS, by rw [hS]; norm_num⟩
  · have hS : primeFactorSum ![2, 5, 7] = 151 / 70 := by
      simp [primeFactorSum, Fin.sum_univ_three]; norm_num
    exact ⟨hS, by rw [hS]; norm_num⟩
  · have hS : primeFactorSum ![2, 3, 5, 7] = 593 / 210 := by
      simp [primeFactorSum, Fin.sum_univ_four]; norm_num
    exact ⟨hS, by rw [hS]; norm_num⟩

/-! ## Section 2: Constructive `d = ∑_j (p_j - 1)` Spherical Realization & Universal `O(d) ↪ SO(d+1)` Parity Lift -/

/-- Constructive `(p - 1)`-dimensional real Fourier-simplex embedding of `ℤ_p`:
- For `p = 2`: `1D` sign vector `(-1)^x`.
- For odd prime `p`: `(p - 1)/2` orthogonal 2D harmonic planes scaled by `√(2 / (p - 1))`. -/
def primeSimplexVec (p x : ℕ) (i : Fin (p - 1)) : ℝ :=
  if p = 2 then
    (-1 : ℝ) ^ x
  else
    let h := i.1 / 2 + 1
    let θ := 2 * Real.pi * (h : ℝ) * (x : ℝ) / (p : ℝ)
    Real.sqrt (2 / ((p - 1 : ℕ) : ℝ)) * (if i.1 % 2 = 0 then Real.cos θ else Real.sin θ)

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
  have hH_ge : 1 ≤ H + 1 := by omega
  have hH_le : H + 1 ≤ p := by omega
  rw [← Finset.sum_Ico_consecutive (f := fun m => Real.cos (2 * Real.pi * (m : ℝ) * (d : ℝ) / (p : ℝ)))
    hH_ge hH_le]
  have hleft :
      ∑ m ∈ Finset.Ico 1 (H + 1), Real.cos (2 * Real.pi * (m : ℝ) * (d : ℝ) / (p : ℝ)) =
      ∑ q ∈ Finset.range H, Real.cos (2 * Real.pi * ((q + 1 : ℕ) : ℝ) * (d : ℝ) / (p : ℝ)) := by
    refine Finset.sum_bij (fun m _ => m - 1) ?_ ?_ ?_ ?_
    · intro m hm; rw [Finset.mem_Ico] at hm; rw [Finset.mem_range]; omega
    · intro m₁ hm₁ m₂ hm₂ heq
      rw [Finset.mem_Ico] at hm₁ hm₂; omega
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
    · intro m₁ hm₁ m₂ hm₂ heq
      rw [Finset.mem_Ico] at hm₁ hm₂; omega
    · intro q hq; rw [Finset.mem_range] at hq
      exact ⟨p - (q + 1), Finset.mem_Ico.mpr ⟨by omega, by omega⟩, by omega⟩
    · intro m hm; rw [Finset.mem_Ico] at hm
      have hsub : p - m - 1 + 1 = p - m := by omega
      rw [hsub]
      have hp_pos : (0 : ℝ) < (p : ℝ) := Nat.cast_pos.mpr hp.pos
      have hm_le : m ≤ p := by omega
      have hcast : ((p - m : ℕ) : ℝ) = (p : ℝ) - (m : ℝ) := Nat.cast_sub hm_le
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

/-- **THEOREM 5 — CONSTRUCTIVE `(p - 1)`-DIMENSIONAL SPHERICAL REALIZATION FOR EVERY PRIME `p`.**
For ANY prime `p` and ANY `x ≤ y`, the `(p - 1)`-dimensional vector `primeSimplexVec p` has exact
inner product `dot (primeSimplexVec p x) (primeSimplexVec p y) = primeChar p (y - x)` (and in
particular unit norm `normSq (primeSimplexVec p x) = 1`). -/
theorem prime_simplex_realization_minimal_dim {p : ℕ} (hp : Nat.Prime p) (x y : ℕ) (hxy : x ≤ y) :
    dot (primeSimplexVec p x) (primeSimplexVec p y) = primeChar p (y - x) := by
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
                refine Finset.sum_congr rfl fun i _ => ?_
                simp [i.2]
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

/-- Balanced direct-sum spherical embedding of `ℤ_N` (`N = ∏ p_j`, squarefree) on the constructive
direct-sum sigma index `(j : Fin k) × Fin (p j - 1)` (`card = ∑_j (p_j - 1)`). -/
def directSumSphereVec {k : ℕ} (p : Fin k → ℕ) (x : ℕ) : (j : Fin k) × Fin (p j - 1) → ℝ :=
  fun ⟨j, i⟩ => Real.sqrt (minimaxWeight p j) * primeSimplexVec (p j) x i

/-- **THEOREM 6 — CONSTRUCTIVE DIRECT-SUM SPHERE EMBEDDING FOR ARBITRARY SQUAREFREE COMPOSITES (`d = ∑_j (p_j - 1)`).**
For ANY finite family of `k ≥ 1` pairwise distinct primes `p : Fin k → ℕ`, the direct-sum embedding
`directSumSphereVec p` in `d = ∑_j (p_j - 1)` real dimensions achieves exact unit norms and exact
inner product `≤ 1 - 1 / S(p)` for EVERY distinct pair `x ≠ y ∈ Fin (∏ p_j)`. (Constructive
realization; does not assert a dimension-minimality lower bound over arbitrary embeddings.) -/
theorem direct_sum_minimal_sphere_realization {k : ℕ} (hk : 0 < k)
    (p : Fin k → ℕ) (hprime : ∀ j, Nat.Prime (p j)) (hinj : Function.Injective p) :
    (∀ x : Fin (compositeMod p),
      ∑ idx : (j : Fin k) × Fin (p j - 1), (directSumSphereVec p x.1 idx) ^ 2 = 1) ∧
    (∀ x y : Fin (compositeMod p), x ≠ y →
      ∑ idx : (j : Fin k) × Fin (p j - 1), directSumSphereVec p x.1 idx * directSumSphereVec p y.1 idx
        ≤ 1 - 1 / primeFactorSum p) := by
  have hmin := direct_sum_character_minimax_upper_and_attainment hk p hprime hinj
  have hinner : ∀ a b : ℕ, a ≤ b →
      ∑ idx : (j : Fin k) × Fin (p j - 1), directSumSphereVec p a idx * directSumSphereVec p b idx =
      directSumKernel p (minimaxWeight p) (b - a) := by
    intro a b hab
    rw [Fintype.sum_sigma]
    unfold directSumKernel
    refine Finset.sum_congr rfl fun j _ => ?_
    have hw_nn : 0 ≤ minimaxWeight p j := (hmin.2.1 j).le
    have hsq : Real.sqrt (minimaxWeight p j) * Real.sqrt (minimaxWeight p j) = minimaxWeight p j :=
      Real.mul_self_sqrt hw_nn
    calc
      ∑ i : Fin (p j - 1), directSumSphereVec p a ⟨j, i⟩ * directSumSphereVec p b ⟨j, i⟩
          = ∑ i : Fin (p j - 1),
              minimaxWeight p j * (primeSimplexVec (p j) a i * primeSimplexVec (p j) b i) := by
            refine Finset.sum_congr rfl fun i _ => ?_
            unfold directSumSphereVec
            calc
              Real.sqrt (minimaxWeight p j) * primeSimplexVec (p j) a i *
                  (Real.sqrt (minimaxWeight p j) * primeSimplexVec (p j) b i)
                  = (Real.sqrt (minimaxWeight p j) * Real.sqrt (minimaxWeight p j)) *
                    (primeSimplexVec (p j) a i * primeSimplexVec (p j) b i) := by ring
              _ = minimaxWeight p j * (primeSimplexVec (p j) a i * primeSimplexVec (p j) b i) := by rw [hsq]
      _ = minimaxWeight p j * dot (primeSimplexVec (p j) a) (primeSimplexVec (p j) b) := by
            rw [← Finset.mul_sum]; rfl
      _ = minimaxWeight p j * primeChar (p j) (b - a) := by
            rw [prime_simplex_realization_minimal_dim (hprime j) a b hab]
  refine ⟨?_, ?_⟩
  · intro x
    have h1 := hinner x.1 x.1 le_rfl
    simp only [Nat.sub_self, sq] at h1 ⊢
    rw [h1]
    exact hmin.2.2.2.1
  · intro x y hxy
    suffices hlt : ∀ a b : Fin (compositeMod p), a.1 < b.1 →
        ∑ idx : (j : Fin k) × Fin (p j - 1), directSumSphereVec p a.1 idx * directSumSphereVec p b.1 idx
          ≤ 1 - 1 / primeFactorSum p by
      rcases lt_or_gt_of_ne (Fin.val_ne_of_ne hxy) with h | h
      · exact hlt x y h
      · have hsym :
            ∑ idx : (j : Fin k) × Fin (p j - 1), directSumSphereVec p x.1 idx * directSumSphereVec p y.1 idx =
            ∑ idx : (j : Fin k) × Fin (p j - 1), directSumSphereVec p y.1 idx * directSumSphereVec p x.1 idx :=
          Finset.sum_congr rfl fun _ _ => mul_comm _ _
        rw [hsym]
        exact hlt y x h
    intro a b hab
    rw [hinner a.1 b.1 hab.le]
    have hpos : 0 < b.1 - a.1 := Nat.sub_pos_of_lt hab
    have hltN : b.1 - a.1 < compositeMod p := lt_of_le_of_lt (Nat.sub_le _ _) b.2
    have hndvd : ¬ (compositeMod p ∣ b.1 - a.1) := Nat.not_dvd_of_pos_of_lt hpos hltN
    exact hmin.2.2.2.2.1 (b.1 - a.1) hndvd

/-- Universal block parity-lift `O(d) ↪ SO(d + 1)`: `U ↦ diag(U, det U)`. -/
def parityLiftMatrix {d : ℕ} (U : Matrix (Fin d) (Fin d) ℝ) :
    Matrix (Fin d ⊕ Fin 1) (Fin d ⊕ Fin 1) ℝ :=
  Matrix.fromBlocks U 0 0 (Matrix.of fun _ _ => U.det)

/-- Universal zero-padded parity-lift vector `q ↦ q ⊕ 0`. -/
def parityLiftVec {d : ℕ} (q : Fin d → ℝ) : (Fin d ⊕ Fin 1) → ℝ :=
  Sum.elim q (fun _ => 0)

/-- **THEOREM 7 — UNIVERSAL PARITY-LIFT EMBEDDING `O(d) ↪ SO(d + 1)` FOR ALL `d : ℕ`.**
For ANY dimension `d : ℕ`, ANY orthogonal matrices `U, V ∈ O(d)`, and ANY vectors `q₁, q₂ ∈ ℝ^d`,
`parityLiftMatrix` is an exact group homomorphism into `SO(d + 1)` preserving orthogonality,
unit determinant (`det = +1`), inner products, and exact vector transport `U *ᵥ q`. -/
theorem general_parity_lift_embeds_od_in_sod_plus_one {d : ℕ}
    (U V : Matrix (Fin d) (Fin d) ℝ)
    (hU : Uᵀ * U = 1) (q₁ q₂ : Fin d → ℝ) :
    ((parityLiftMatrix U)ᵀ * parityLiftMatrix U = 1) ∧
    ((parityLiftMatrix U).det = 1) ∧
    (parityLiftMatrix (U * V) = parityLiftMatrix U * parityLiftMatrix V) ∧
    (∑ i : Fin d ⊕ Fin 1, parityLiftVec q₁ i * parityLiftVec q₂ i = dot q₁ q₂) ∧
    (parityLiftMatrix U *ᵥ parityLiftVec q₁ = parityLiftVec (U *ᵥ q₁)) := by
  have hdet_sq : U.det * U.det = 1 := by
    have h := congrArg Matrix.det hU
    rw [Matrix.det_mul, Matrix.det_transpose, Matrix.det_one] at h
    exact h
  have h1x1_mul : ∀ a b : ℝ,
      (Matrix.of fun (_ _ : Fin 1) => a) * (Matrix.of fun (_ _ : Fin 1) => b) =
      Matrix.of fun (_ _ : Fin 1) => a * b := by
    intro a b; ext i j
    simp [Matrix.mul_apply]
  have h1x1_one : (Matrix.of fun (_ _ : Fin 1) => (1 : ℝ)) = (1 : Matrix (Fin 1) (Fin 1) ℝ) := by
    ext i j; fin_cases i; fin_cases j; simp
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · -- Orthogonality: (U ⊕ det U)ᵀ (U ⊕ det U) = 1
    unfold parityLiftMatrix
    rw [Matrix.fromBlocks_transpose, Matrix.transpose_zero, Matrix.fromBlocks_multiply]
    have ht1 : (Matrix.of fun (_ _ : Fin 1) => U.det)ᵀ = Matrix.of fun (_ _ : Fin 1) => U.det := by
      ext i j; rfl
    rw [ht1, hU, h1x1_mul, hdet_sq, h1x1_one]
    simp [Matrix.fromBlocks_one]
  · -- Determinant = +1
    unfold parityLiftMatrix
    rw [Matrix.det_fromBlocks_zero₁₂, Matrix.det_fin_one]
    simpa using hdet_sq
  · -- Group homomorphism
    unfold parityLiftMatrix
    rw [Matrix.fromBlocks_multiply, Matrix.det_mul, h1x1_mul]
    simp
  · -- Inner product preservation
    rw [Fintype.sum_sum_type]
    simp [parityLiftVec, dot]
  · -- Exact transport preservation
    ext x
    cases x with
    | inl i =>
      simp only [parityLiftMatrix, parityLiftVec, Matrix.mulVec, dotProduct, Fintype.sum_sum_type,
        Sum.elim_inl, Sum.elim_inr, Matrix.fromBlocks_apply₁₁, Matrix.fromBlocks_apply₁₂,
        Matrix.zero_apply, mul_zero, Finset.sum_const_zero, add_zero]
    | inr j =>
      simp only [parityLiftMatrix, parityLiftVec, Matrix.mulVec, dotProduct, Fintype.sum_sum_type,
        Sum.elim_inl, Sum.elim_inr, Matrix.fromBlocks_apply₂₁, Matrix.fromBlocks_apply₂₂,
        Matrix.zero_apply, zero_mul, mul_zero, Finset.sum_const_zero, add_zero]

/-! ## Section 3: Exact Inverse-Temperature Horizon Law & Monotone Collapse Susceptibility -/

/-- Exact InfoNCE logarithmic separation gap `Δ_log(N, c, β, m)` comparing an `m`-to-1 collapsed
shadow against a faithful crystal with off-diagonal cosine bound `c`. -/
def deltaLog (N : ℕ) (c β : ℝ) (m : ℕ) : ℝ :=
  Real.log (m : ℝ) - Real.log (1 + ((N - 1 : ℕ) : ℝ) * Real.exp (β * (c - 1)))

/-- Lean worst-case sufficient dimensionless repulsion threshold `α_crit`. -/
def alphaCrit (N : ℕ) (c β : ℝ) (m : ℕ) (ρ r ε k_star : ℝ) : ℝ :=
  (β * ρ * ((1 - 4 / r) * k_star + ε * (4 / r + 1))) / (2 * k_star * deltaLog N c β m)

/-- **THEOREM 8 — EXACT INVERSE-TEMPERATURE HORIZON LAW (`β_min(N) = S(N) log(N - 1)`).**
For ANY `2 ≤ m < N`, ANY `c < 1`, and ANY `β : ℝ`:
- `deltaLog N c β m > 0 ↔ β > log((N - 1)/(m - 1)) / (1 - c)`.
- Specializing to `m = 2` and `c = 1 - 1 / S` (`S > 0`):
  `deltaLog N (1 - 1 / S) β 2 > 0 ↔ β > S * log(N - 1)`. -/
theorem inverse_temperature_horizon_law {N m : ℕ} (hm : 2 ≤ m) (hNm : m < N)
    {c β : ℝ} (hc : c < 1) :
    (0 < deltaLog N c β m ↔
      Real.log (((N - 1 : ℕ) : ℝ) / ((m - 1 : ℕ) : ℝ)) / (1 - c) < β) ∧
    (∀ S : ℝ, 0 < S →
      (0 < deltaLog N (1 - 1 / S) β 2 ↔ S * Real.log ((N - 1 : ℕ) : ℝ) < β)) := by
  have h1c : 0 < 1 - c := sub_pos.mpr hc
  have hm_pos : (0 : ℝ) < (m : ℝ) := by exact_mod_cast (show 0 < m by omega)
  have hm1_pos : (0 : ℝ) < ((m - 1 : ℕ) : ℝ) := by exact_mod_cast (show 0 < m - 1 by omega)
  have hN1_pos : (0 : ℝ) < ((N - 1 : ℕ) : ℝ) := by exact_mod_cast (show 0 < N - 1 by omega)
  have hden_pos : 0 < 1 + ((N - 1 : ℕ) : ℝ) * Real.exp (β * (c - 1)) := by positivity
  have hm_cast : ((m - 1 : ℕ) : ℝ) + 1 = (m : ℝ) := by
    exact_mod_cast (Nat.sub_add_cancel (show 1 ≤ m by omega))
  have hiff : ∀ {c' : ℝ}, c' < 1 →
      (0 < deltaLog N c' β m ↔
        Real.log (((N - 1 : ℕ) : ℝ) / ((m - 1 : ℕ) : ℝ)) / (1 - c') < β) := by
    intro c' hc'
    have h1c' : 0 < 1 - c' := sub_pos.mpr hc'
    have hden' : 0 < 1 + ((N - 1 : ℕ) : ℝ) * Real.exp (β * (c' - 1)) := by positivity
    unfold deltaLog
    constructor
    · intro hpos
      have hlog : Real.log (1 + ((N - 1 : ℕ) : ℝ) * Real.exp (β * (c' - 1))) < Real.log (m : ℝ) := by
        linarith
      have hlt : 1 + ((N - 1 : ℕ) : ℝ) * Real.exp (β * (c' - 1)) < (m : ℝ) :=
        (Real.log_lt_log_iff hden' hm_pos).mp hlog
      have hlt2 : ((N - 1 : ℕ) : ℝ) * Real.exp (β * (c' - 1)) < ((m - 1 : ℕ) : ℝ) := by linarith
      have hexp_pos : 0 < Real.exp (β * (1 - c')) := Real.exp_pos _
      have hmul : ((N - 1 : ℕ) : ℝ) < ((m - 1 : ℕ) : ℝ) * Real.exp (β * (1 - c')) := by
        have h1 : ((N - 1 : ℕ) : ℝ) * Real.exp (β * (c' - 1)) * Real.exp (β * (1 - c')) <
            ((m - 1 : ℕ) : ℝ) * Real.exp (β * (1 - c')) :=
          mul_lt_mul_of_pos_right hlt2 hexp_pos
        have hcancel : Real.exp (β * (c' - 1)) * Real.exp (β * (1 - c')) = 1 := by
          rw [← Real.exp_add]; convert Real.exp_zero using 2; ring
        have hlhs : ((N - 1 : ℕ) : ℝ) * Real.exp (β * (c' - 1)) * Real.exp (β * (1 - c')) =
            ((N - 1 : ℕ) : ℝ) := by
          rw [mul_assoc, hcancel, mul_one]
        linarith
      have hratio : ((N - 1 : ℕ) : ℝ) / ((m - 1 : ℕ) : ℝ) < Real.exp (β * (1 - c')) :=
        (div_lt_iff₀ hm1_pos).mpr (by linarith)
      have hlog2 : Real.log (((N - 1 : ℕ) : ℝ) / ((m - 1 : ℕ) : ℝ)) < β * (1 - c') := by
        have h := (Real.log_lt_log_iff (div_pos hN1_pos hm1_pos) hexp_pos).mpr hratio
        rwa [Real.log_exp] at h
      exact (div_lt_iff₀ h1c').mpr hlog2
    · intro hβ
      have hlog2 : Real.log (((N - 1 : ℕ) : ℝ) / ((m - 1 : ℕ) : ℝ)) < β * (1 - c') :=
        (div_lt_iff₀ h1c').mp hβ
      have hratio : ((N - 1 : ℕ) : ℝ) / ((m - 1 : ℕ) : ℝ) < Real.exp (β * (1 - c')) := by
        have h := Real.exp_lt_exp.mpr hlog2
        rwa [Real.exp_log (div_pos hN1_pos hm1_pos)] at h
      have hmul : ((N - 1 : ℕ) : ℝ) < ((m - 1 : ℕ) : ℝ) * Real.exp (β * (1 - c')) := by
        have h := (div_lt_iff₀ hm1_pos).mp hratio
        linarith
      have hexp_neg_pos : 0 < Real.exp (β * (c' - 1)) := Real.exp_pos _
      have hlt2 : ((N - 1 : ℕ) : ℝ) * Real.exp (β * (c' - 1)) < ((m - 1 : ℕ) : ℝ) := by
        have h1 := mul_lt_mul_of_pos_right hmul hexp_neg_pos
        have hcancel : Real.exp (β * (1 - c')) * Real.exp (β * (c' - 1)) = 1 := by
          rw [← Real.exp_add]; convert Real.exp_zero using 2; ring
        have hrhs : ((m - 1 : ℕ) : ℝ) * Real.exp (β * (1 - c')) * Real.exp (β * (c' - 1)) =
            ((m - 1 : ℕ) : ℝ) := by
          rw [mul_assoc, hcancel, mul_one]
        linarith
      have hlt : 1 + ((N - 1 : ℕ) : ℝ) * Real.exp (β * (c' - 1)) < (m : ℝ) := by linarith
      have hlog := Real.log_lt_log hden' hlt
      linarith
  refine ⟨hiff hc, ?_⟩
  intro S hS
  have hcS : 1 - 1 / S < 1 := by
    have : 0 < 1 / S := div_pos one_pos hS
    linarith
  have hm2 : 2 ≤ 2 := le_rfl
  have hN2 : 2 < N := lt_of_le_of_lt hm hNm
  have h1 := (by
    -- Re-run the same equivalence specialized to m = 2
    have h2_pos : (0 : ℝ) < (2 : ℝ) := by norm_num
    have hden2 : 0 < 1 + ((N - 1 : ℕ) : ℝ) * Real.exp (β * ((1 - 1 / S) - 1)) := by positivity
    unfold deltaLog
    constructor
    · intro hpos
      have hlt : 1 + ((N - 1 : ℕ) : ℝ) * Real.exp (β * ((1 - 1 / S) - 1)) < (2 : ℝ) :=
        (Real.log_lt_log_iff hden2 h2_pos).mp (by linarith)
      have hlt2 : ((N - 1 : ℕ) : ℝ) * Real.exp (-(β / S)) < 1 := by
        have harg : β * ((1 - 1 / S) - 1) = -(β / S) := by ring
        rw [harg] at hlt; linarith
      have hmul : ((N - 1 : ℕ) : ℝ) < Real.exp (β / S) := by
        have h := mul_lt_mul_of_pos_right hlt2 (Real.exp_pos (β / S))
        rw [mul_assoc, ← Real.exp_add, neg_add_cancel, Real.exp_zero, mul_one, one_mul] at h
        exact h
      have hlog : Real.log ((N - 1 : ℕ) : ℝ) < β / S := by
        have h := Real.log_lt_log hN1_pos hmul
        rwa [Real.log_exp] at h
      have hS_mul := (lt_div_iff₀ hS).mp hlog
      linarith
    · intro hβ
      have hlog : Real.log ((N - 1 : ℕ) : ℝ) < β / S := (lt_div_iff₀ hS).mpr (by linarith)
      have hmul : ((N - 1 : ℕ) : ℝ) < Real.exp (β / S) := by
        have h := Real.exp_lt_exp.mpr hlog
        rwa [Real.exp_log hN1_pos] at h
      have hlt2 : ((N - 1 : ℕ) : ℝ) * Real.exp (-(β / S)) < 1 := by
        have h := mul_lt_mul_of_pos_right hmul (Real.exp_pos (-(β / S)))
        rw [← Real.exp_add, add_neg_cancel, Real.exp_zero] at h
        exact h
      have hlt : 1 + ((N - 1 : ℕ) : ℝ) * Real.exp (β * ((1 - 1 / S) - 1)) < (2 : ℝ) := by
        have harg : β * ((1 - 1 / S) - 1) = -(β / S) := by ring
        rw [harg]; linarith
      have hlog2 := Real.log_lt_log hden2 hlt
      norm_num at hlog2 ⊢
      linarith : 0 < deltaLog N (1 - 1 / S) β 2 ↔ S * Real.log ((N - 1 : ℕ) : ℝ) < β)
  exact h1

/-- **THEOREM 9 — VERIFIED `β = 12` HORIZON SEPARATION: R-X14 LADDER (`30, 42, 66, 70`) VS `N = 210`.**
At the R-X13/R-X14 inverse temperature `β = 12`, all four R-X14 3-prime composite ladder moduli
(`30, 42, 66, 70`) lie strictly INSIDE the positive-gap horizon (`deltaLog > 0`), whereas the
4-prime primorial `N = 210` lies strictly BEYOND the `β = 12` horizon (`deltaLog < 0`), proving
that fixed-`β` equilibrium laws hit a finite composite horizon `N_max(β)` and require logarithmic
`β(N) > S(N) log(N - 1)` scaling as `N → ∞`. -/
theorem beta12_horizon_separation_rx14_ladder_vs_210 :
    0 < deltaLog 30 (29 / 59) 12 2 ∧
    0 < deltaLog 42 (43 / 85) 12 2 ∧
    0 < deltaLog 66 (71 / 137) 12 2 ∧
    0 < deltaLog 70 (81 / 151) 12 2 ∧
    deltaLog 210 (383 / 593) 12 2 < 0 := by
  have he_lo : (2.5 : ℝ) < Real.exp 1 := by
    have h := Real.exp_one_gt_d9
    linarith
  have he_hi : Real.exp 1 < (2.72 : ℝ) := by
    have h := Real.exp_one_lt_d9
    linarith
  have he5_lo : (97 : ℝ) < Real.exp 5 := by
    have hpow : (2.5 : ℝ) ^ 5 < (Real.exp 1) ^ 5 := pow_lt_pow_left₀ he_lo (by norm_num) (by norm_num)
    have hexp5 : (Real.exp 1) ^ 5 = Real.exp 5 := by
      rw [← Real.exp_nat_mul]; norm_num
    rw [hexp5] at hpow
    norm_num at hpow
    linarith
  have he5_hi : Real.exp 5 < (149 : ℝ) := by
    have hpow : (Real.exp 1) ^ 5 < (2.72 : ℝ) ^ 5 :=
      pow_lt_pow_left₀ he_hi (Real.exp_pos 1).le (by norm_num)
    have hexp5 : (Real.exp 1) ^ 5 = Real.exp 5 := by
      rw [← Real.exp_nat_mul]; norm_num
    rw [hexp5] at hpow
    norm_num at hpow
    linarith
  have hpos_helper : ∀ (N : ℕ) (c : ℝ), ((N - 1 : ℕ) : ℝ) ≤ 97 → 5 ≤ 12 * (1 - c) →
      0 < deltaLog N c 12 2 := by
    intro N c hN h12
    have hden_pos : 0 < 1 + ((N - 1 : ℕ) : ℝ) * Real.exp (12 * (c - 1)) := by positivity
    have hexp_ge : Real.exp 5 ≤ Real.exp (12 * (1 - c)) := Real.exp_le_exp.mpr h12
    have hN_lt : ((N - 1 : ℕ) : ℝ) < Real.exp (12 * (1 - c)) := lt_of_le_of_lt hN (lt_of_lt_of_le he5_lo hexp_ge)
    have hmul : ((N - 1 : ℕ) : ℝ) * Real.exp (12 * (c - 1)) < 1 := by
      have h := mul_lt_mul_of_pos_right hN_lt (Real.exp_pos (12 * (c - 1)))
      rw [← Real.exp_add] at h
      have hz : 12 * (1 - c) + 12 * (c - 1) = 0 := by ring
      rw [hz, Real.exp_zero] at h
      exact h
    have hlt2 : 1 + ((N - 1 : ℕ) : ℝ) * Real.exp (12 * (c - 1)) < (2 : ℝ) := by linarith
    unfold deltaLog
    have hlog := Real.log_lt_log hden_pos hlt2
    norm_num at hlog ⊢
    linarith
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · exact hpos_helper 30 (29 / 59) (by norm_num) (by norm_num)
  · exact hpos_helper 42 (43 / 85) (by norm_num) (by norm_num)
  · exact hpos_helper 66 (71 / 137) (by norm_num) (by norm_num)
  · exact hpos_helper 70 (81 / 151) (by norm_num) (by norm_num)
  · -- N = 210: 12 * (1 - 383/593) = 2520/593 < 5, so exp(2520/593) < exp(5) < 149 < 209!
    have hexp_lt : Real.exp (12 * (1 - (383 : ℝ) / 593)) < (209 : ℝ) := by
      have h1 : Real.exp (12 * (1 - (383 : ℝ) / 593)) < Real.exp 5 :=
        Real.exp_lt_exp.mpr (by norm_num)
      linarith
    have hgt1 : (1 : ℝ) < (209 : ℝ) * Real.exp (12 * ((383 : ℝ) / 593 - 1)) := by
      have h := mul_lt_mul_of_pos_right hexp_lt (Real.exp_pos (12 * ((383 : ℝ) / 593 - 1)))
      rw [← Real.exp_add] at h
      have hz : 12 * (1 - (383 : ℝ) / 593) + 12 * ((383 : ℝ) / 593 - 1) = 0 := by ring
      rw [hz, Real.exp_zero] at h
      exact h
    have hgt2 : (2 : ℝ) < 1 + ((210 - 1 : ℕ) : ℝ) * Real.exp (12 * ((383 : ℝ) / 593 - 1)) := by
      norm_num at hgt1 ⊢; linarith
    unfold deltaLog
    have hlog := Real.log_lt_log (by norm_num : (0 : ℝ) < 2) hgt2
    norm_num at hlog ⊢
    linarith

/-- **THEOREM 10 — MONOTONE COLLAPSE SUSCEPTIBILITY IN BOTH `N` AND `c_max`.**
Increasing either the modulus `N` or the off-diagonal cosine `c` strictly decreases `deltaLog`
and strictly increases the worst-case sufficient repulsion threshold `alphaCrit`. In particular,
at fixed `(β = 12, m = 2, ρ > 0, r > 4, ε ≥ 0, k* > 0)`, `alphaCrit` climbs strictly along the
4-rung R-X14 composite ladder `Z_30 → Z_42 → Z_66 → Z_70`. -/
theorem monotone_collapse_susceptibility_in_N_and_cmax :
    (∀ {N₁ N₂ m : ℕ} {c₁ c₂ β : ℝ},
      1 < N₁ → N₁ ≤ N₂ → c₁ ≤ c₂ → (N₁ < N₂ ∨ c₁ < c₂) → 0 < β →
      deltaLog N₂ c₂ β m < deltaLog N₁ c₁ β m) ∧
    (∀ {N₁ N₂ m : ℕ} {c₁ c₂ β ρ r ε k_star : ℝ},
      1 < N₁ → N₁ ≤ N₂ → c₁ ≤ c₂ → (N₁ < N₂ ∨ c₁ < c₂) →
      0 < β → 0 < ρ → 4 < r → 0 ≤ ε → 0 < k_star →
      0 < deltaLog N₂ c₂ β m →
      alphaCrit N₁ c₁ β m ρ r ε k_star < alphaCrit N₂ c₂ β m ρ r ε k_star) ∧
    (∀ {ρ r ε k_star : ℝ}, 0 < ρ → 4 < r → 0 ≤ ε → 0 < k_star →
      alphaCrit 30 (29 / 59) 12 2 ρ r ε k_star < alphaCrit 42 (43 / 85) 12 2 ρ r ε k_star ∧
      alphaCrit 42 (43 / 85) 12 2 ρ r ε k_star < alphaCrit 66 (71 / 137) 12 2 ρ r ε k_star ∧
      alphaCrit 66 (71 / 137) 12 2 ρ r ε k_star < alphaCrit 70 (81 / 151) 12 2 ρ r ε k_star) := by
  have hdec : ∀ {N₁ N₂ m : ℕ} {c₁ c₂ β : ℝ},
      1 < N₁ → N₁ ≤ N₂ → c₁ ≤ c₂ → (N₁ < N₂ ∨ c₁ < c₂) → 0 < β →
      deltaLog N₂ c₂ β m < deltaLog N₁ c₁ β m := by
    intro N₁ N₂ m c₁ c₂ β hN1 hNle hcle hstrict hβ
    have hN1_pos : (0 : ℝ) < ((N₁ - 1 : ℕ) : ℝ) := by exact_mod_cast (show 0 < N₁ - 1 by omega)
    have hNle_r : ((N₁ - 1 : ℕ) : ℝ) ≤ ((N₂ - 1 : ℕ) : ℝ) := by
      exact_mod_cast (show N₁ - 1 ≤ N₂ - 1 by omega)
    have he_le : Real.exp (β * (c₁ - 1)) ≤ Real.exp (β * (c₂ - 1)) :=
      Real.exp_le_exp.mpr (by nlinarith)
    have hprod_lt :
        ((N₁ - 1 : ℕ) : ℝ) * Real.exp (β * (c₁ - 1)) <
        ((N₂ - 1 : ℕ) : ℝ) * Real.exp (β * (c₂ - 1)) := by
      rcases hstrict with hNlt | hclt
      · have hNlt_r : ((N₁ - 1 : ℕ) : ℝ) < ((N₂ - 1 : ℕ) : ℝ) := by
          exact_mod_cast (show N₁ - 1 < N₂ - 1 by omega)
        calc
          ((N₁ - 1 : ℕ) : ℝ) * Real.exp (β * (c₁ - 1))
              < ((N₂ - 1 : ℕ) : ℝ) * Real.exp (β * (c₁ - 1)) :=
            mul_lt_mul_of_pos_right hNlt_r (Real.exp_pos _)
          _ ≤ ((N₂ - 1 : ℕ) : ℝ) * Real.exp (β * (c₂ - 1)) :=
            mul_le_mul_of_nonneg_left he_le (le_trans hN1_pos.le hNle_r)
      · have he_lt : Real.exp (β * (c₁ - 1)) < Real.exp (β * (c₂ - 1)) :=
          Real.exp_lt_exp.mpr (by nlinarith)
        calc
          ((N₁ - 1 : ℕ) : ℝ) * Real.exp (β * (c₁ - 1))
              < ((N₁ - 1 : ℕ) : ℝ) * Real.exp (β * (c₂ - 1)) :=
            mul_lt_mul_of_pos_left he_lt hN1_pos
          _ ≤ ((N₂ - 1 : ℕ) : ℝ) * Real.exp (β * (c₂ - 1)) :=
            mul_le_mul_of_nonneg_right hNle_r (Real.exp_pos _).le
    have harg_pos : 0 < 1 + ((N₁ - 1 : ℕ) : ℝ) * Real.exp (β * (c₁ - 1)) := by positivity
    have hlog := Real.log_lt_log harg_pos (by linarith :
      1 + ((N₁ - 1 : ℕ) : ℝ) * Real.exp (β * (c₁ - 1)) <
      1 + ((N₂ - 1 : ℕ) : ℝ) * Real.exp (β * (c₂ - 1)))
    unfold deltaLog
    linarith
  have hinc : ∀ {N₁ N₂ m : ℕ} {c₁ c₂ β ρ r ε k_star : ℝ},
      1 < N₁ → N₁ ≤ N₂ → c₁ ≤ c₂ → (N₁ < N₂ ∨ c₁ < c₂) →
      0 < β → 0 < ρ → 4 < r → 0 ≤ ε → 0 < k_star →
      0 < deltaLog N₂ c₂ β m →
      alphaCrit N₁ c₁ β m ρ r ε k_star < alphaCrit N₂ c₂ β m ρ r ε k_star := by
    intro N₁ N₂ m c₁ c₂ β ρ r ε k_star hN1 hNle hcle hstrict hβ hρ hr4 hε hk hΔ2
    have hΔ_lt : deltaLog N₂ c₂ β m < deltaLog N₁ c₁ β m := hdec hN1 hNle hcle hstrict hβ
    have hr_pos : 0 < r := by linarith
    have h14r : 0 < 1 - 4 / r := by
      have : 4 / r < 1 := (div_lt_one hr_pos).mpr hr4
      linarith
    have hnum_pos : 0 < β * ρ * ((1 - 4 / r) * k_star + ε * (4 / r + 1)) := by positivity
    have hden2_pos : 0 < 2 * k_star * deltaLog N₂ c₂ β m := by positivity
    have hden_lt : 2 * k_star * deltaLog N₂ c₂ β m < 2 * k_star * deltaLog N₁ c₁ β m :=
      mul_lt_mul_of_pos_left hΔ_lt (by positivity)
    unfold alphaCrit
    exact div_lt_div_of_pos_left hnum_pos hden2_pos hden_lt
  refine ⟨hdec, hinc, ?_⟩
  intro ρ r ε k_star hρ hr4 hε hk
  have hsep := beta12_horizon_separation_rx14_ladder_vs_210
  exact ⟨
    hinc (by omega) (by omega) (by norm_num) (Or.inl (by omega)) (by norm_num) hρ hr4 hε hk hsep.2.1,
    hinc (by omega) (by omega) (by norm_num) (Or.inl (by omega)) (by norm_num) hρ hr4 hε hk hsep.2.2.1,
    hinc (by omega) (by omega) (by norm_num) (Or.inl (by omega)) (by norm_num) hρ hr4 hε hk hsep.2.2.2.1
  ⟩

/-! ## Section 4: Universal Composite-Ladder Global Quotient-Dominance & Zero-Work Autonomous Ascent -/

private lemma edgeAlign_abs_le_one {N D M_op E : ℕ}
    (edges : Fin E → RelEdge N M_op)
    (Q : Fin N → Fin D → ℝ) (R : Fin M_op → Matrix (Fin D) (Fin D) ℝ)
    (hunit : ∀ i, normSq (Q i) = 1) (hR : ∀ a, (R a)ᵀ * R a = 1) (e : Fin E) :
    |edgeAlign edges Q R e| ≤ 1 := by
  have hRq_unit : normSq (R (edges e).op *ᵥ Q (edges e).src) = 1 := by
    have h1 : dot (R (edges e).op *ᵥ Q (edges e).src) (R (edges e).op *ᵥ Q (edges e).src) =
        dot (Q (edges e).src) (((R (edges e).op)ᵀ * (R (edges e).op)) *ᵥ Q (edges e).src) := by
      simp only [dot, Matrix.mulVec, dotProduct, Matrix.mul_apply, Matrix.transpose_apply]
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

/-- **THEOREM 11 — CONDITIONAL SQUAREFREE-LADDER GLOBAL QUOTIENT-DOMINANCE & AUTONOMOUS ZERO-WORK ASCENT.**
For ANY finite family of `k ≥ 1` primes `p : Fin k → ℕ` (applied to pairwise distinct primes for
squarefree `N = compositeMod p` with direct-sum minimax cosine `c* = 1 - 1 / S(p)`), ANY graph with
`E > 0` edges (lie set `E_lie`, fraction `ρ_lie = |E_lie| / E`, average degree `d_bar = 2 E / N`),
ANY inverse temperature beyond the exact horizon `β > log((N - 1)/(m - 1)) / (1 - c*)` (`2 ≤ m < N`),
and ANY dimensionless repulsion `α > alphaCrit N c* β m ρ_lie r ε k*` (with `γ_d_eq = α * d_bar * k*`):
1. Under the ideal-witness hypotheses (exact true-edge alignment `c = 1` at resting bond `k*`,
   starved lie bonds `ε`, pairwise overlap `≤ c*`, favorable combined bulk-penalty ordering `hbulk`,
   and exact `m`-to-1 multiplicity at every shadow site), the faithful configuration strictly beats
   the exact `m`-to-1 collapsed shadow in `Foundation.Rung0.FaithfulGaugeCoherenceCapital.faithfulGaugeCapital`;
2. Every continuous-time autonomous trajectory at constant `γ_d_eq` maintains strictly positive
   living bonds `K_e(t) > 0` and nondecreasing (`MonotoneOn`) `faithfulGaugeCapital` across all
   of `[0, T]` with zero external work (`Ẇ ≡ 0`). -/
theorem composite_ladder_global_quotient_dominance_and_ascent
    {k D M_op E : ℕ} (hk : 0 < k)
    (p : Fin k → ℕ) (hprime : ∀ j, Nat.Prime (p j))
    (hE_pos : 0 < E) (m : ℕ) (hm : 2 ≤ m) (hNm : m < compositeMod p)
    (edges : Fin E → RelEdge (compositeMod p) M_op) (E_lie : Finset (Fin E))
    (r γ₁ γ₂ α β k_star ε : ℝ)
    (hr4 : 4 < r) (hα : 0 < α) (hβ : 0 < β) (hk_star : 0 < k_star) (hrest : clrCostSlope r k_star = 1)
    (hε_pos : 0 < ε) (hε_le : ε ≤ k_star)
    (hβ_hor : Real.log (((compositeMod p - 1 : ℕ) : ℝ) / ((m - 1 : ℕ) : ℝ)) /
        (1 - (1 - 1 / primeFactorSum p)) < β)
    (hα_thr : alphaCrit (compositeMod p) (1 - 1 / primeFactorSum p) β m
        ((E_lie.card : ℝ) / (E : ℝ)) r ε k_star < α) :
    let N := compositeMod p
    let c_star := 1 - 1 / primeFactorSum p
    let γ_d_eq := α * (2 * (E : ℝ) / (N : ℝ)) * k_star
    0 < deltaLog N c_star β m ∧
    0 < γ_d_eq ∧
    (∀ (Q_sep Q_sh : Fin N → Fin D → ℝ)
       (R_sep R_sh : Fin M_op → Matrix (Fin D) (Fin D) ℝ)
       (K_sep K_sh : Fin E → ℝ),
       (∀ i, normSq (Q_sep i) = 1) →
       (∀ i, normSq (Q_sh i) = 1) →
       (∀ a, (R_sep a)ᵀ * R_sep a = 1) →
       (∀ a, (R_sh a)ᵀ * R_sh a = 1) →
       (∀ e, 0 < K_sh e) →
       (∀ i j : Fin N, j ≠ i → dot (Q_sep i) (Q_sep j) ≤ c_star) →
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
  have hS : 0 < primeFactorSum p := primeFactorSum_pos hk hprime
  have hc_lt1 : 1 - 1 / primeFactorSum p < 1 := by
    have : 0 < 1 / primeFactorSum p := div_pos one_pos hS
    linarith
  have hΔ_pos : 0 < deltaLog (compositeMod p) (1 - 1 / primeFactorSum p) β m :=
    (inverse_temperature_horizon_law hm hNm hc_lt1).1.mpr hβ_hor
  have hN_gt0 : 0 < compositeMod p := lt_trans (by omega) hNm
  haveI : NeZero (compositeMod p) := ⟨hN_gt0.ne'⟩
  have hN_pos : (0 : ℝ) < (compositeMod p : ℝ) := Nat.cast_pos.mpr hN_gt0
  have hE_rpos : (0 : ℝ) < (E : ℝ) := Nat.cast_pos.mpr hE_pos
  let c_star : ℝ := 1 - 1 / primeFactorSum p
  let d_bar : ℝ := 2 * (E : ℝ) / (compositeMod p : ℝ)
  let ρ_lie : ℝ := (E_lie.card : ℝ) / (E : ℝ)
  let s_bound : ℝ := (1 - 4 / r) * k_star + ε * (4 / r + 1)
  let γ_d_eq : ℝ := α * d_bar * k_star
  have hd_bar_pos : 0 < d_bar := by positivity
  have hγd_pos : 0 < γ_d_eq := by positivity
  refine ⟨hΔ_pos, hγd_pos, ?_, ?_⟩
  · intro Q_sep Q_sh R_sep R_sh K_sep K_sh hunit_sep hunit_sh hR_sep hR_sh hK_sh_pos
      hsep hsh htrue_sep hlie_sep hbulk
    have hedge_diff :
        (∑ e : Fin E, (K_sh e * edgeAlign edges Q_sh R_sh e - clrCost r (K_sh e))) -
        (∑ e : Fin E, (K_sep e * edgeAlign edges Q_sep R_sep e - clrCost r (K_sep e))) ≤
        (E_lie.card : ℝ) * s_bound := by
      rw [← Finset.sum_sub_distrib]
      have hsplit :
          ∑ e : Fin E, ((K_sh e * edgeAlign edges Q_sh R_sh e - clrCost r (K_sh e)) -
            (K_sep e * edgeAlign edges Q_sep R_sep e - clrCost r (K_sep e))) ≤
          ∑ e : Fin E, (if e ∈ E_lie then s_bound else 0) := by
        refine Finset.sum_le_sum fun e _ => ?_
        have hc_sh : edgeAlign edges Q_sh R_sh e ≤ 1 :=
          (abs_le.mp (edgeAlign_abs_le_one edges Q_sh R_sh hunit_sh hR_sh e)).2
        by_cases he : e ∈ E_lie
        · rw [if_pos he, hlie_sep e he]
          exact clr_surplus_bound_helper hr hk_star hrest hε_pos hε_le (hK_sh_pos e) hc_sh
            (edgeAlign_abs_le_one edges Q_sep R_sep hunit_sep hR_sep e)
        · rw [if_neg he]
          obtain ⟨halign_one, hK_star_e⟩ := htrue_sep e he
          rw [halign_one, hK_star_e, mul_one]
          have hmax_only : K_sh e * edgeAlign edges Q_sh R_sh e - clrCost r (K_sh e) ≤
              k_star - clrCost r k_star := by
            have h1 : K_sh e * edgeAlign edges Q_sh R_sh e - clrCost r (K_sh e) ≤ K_sh e - clrCost r (K_sh e) := by
              have : K_sh e * edgeAlign edges Q_sh R_sh e ≤ K_sh e * 1 := mul_le_mul_of_nonneg_left hc_sh (hK_sh_pos e).le
              linarith
            have h2 : K_sh e - clrCost r (K_sh e) ≤ k_star - clrCost r k_star := by
              rcases lt_trichotomy (K_sh e) k_star with hlt | heq | hgt
              · have hcont : ContinuousOn (fun s => s - clrCost r s) (Set.Icc (K_sh e) k_star) := fun s hs =>
                  ((hasDerivAt_id s).sub (clrCost_hasDerivAt r s (lt_of_lt_of_le (hK_sh_pos e) hs.1))).continuousAt.continuousWithinAt
                have hdiff : ∀ s ∈ Set.Ioo (K_sh e) k_star,
                    HasDerivAt (fun x => x - clrCost r x) (1 - clrCostSlope r s) s := fun s hs =>
                  (hasDerivAt_id s).sub (clrCost_hasDerivAt r s (lt_trans (hK_sh_pos e) hs.1))
                obtain ⟨ξ, hξ, hslope⟩ := exists_hasDerivAt_eq_slope (fun s => s - clrCost r s)
                  (fun s => 1 - clrCostSlope r s) hlt hcont hdiff
                have hmono := clrCostSlope_strictMonoOn hr (lt_trans (hK_sh_pos e) hξ.1) hk_star hξ.2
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
          linarith
      have hsum_ite : (∑ e : Fin E, if e ∈ E_lie then s_bound else 0) = (E_lie.card : ℝ) * s_bound := by
        simp [Finset.univ_inter]
      linarith
    have hm_pos : 0 < m := by omega
    have hinfo_gap :
        (compositeMod p : ℝ) * (γ_d_eq / β) * deltaLog (compositeMod p) c_star β m ≤
        infoncePotential γ_d_eq β Q_sh - infoncePotential γ_d_eq β Q_sep :=
      (infonce_shadow_gap_and_log_factor_erasure_law hγd_pos hβ m hm_pos Q_sep Q_sh hunit_sep hsep hsh).2.2.2.1
    have hL_eq : (E_lie.card : ℝ) = (compositeMod p : ℝ) * ρ_lie * d_bar / 2 := by
      simp only [ρ_lie, d_bar]; field_simp [hN_pos.ne', hE_rpos.ne']
    have hγ_thr : (β * ρ_lie * s_bound / (2 * deltaLog (compositeMod p) c_star β m)) * d_bar < γ_d_eq := by
      unfold alphaCrit at hα_thr
      have hmul := mul_lt_mul_of_pos_right hα_thr (mul_pos hd_bar_pos hk_star)
      have hlhs :
          (β * ρ_lie * s_bound / (2 * k_star * deltaLog (compositeMod p) c_star β m)) * (d_bar * k_star) =
          (β * ρ_lie * s_bound / (2 * deltaLog (compositeMod p) c_star β m)) * d_bar := by
        field_simp [hk_star.ne', hΔ_pos.ne']
      have hrhs : α * (d_bar * k_star) = γ_d_eq := by simp only [γ_d_eq]; ring
      linarith
    have hstrict_gap : (E_lie.card : ℝ) * s_bound < (compositeMod p : ℝ) * (γ_d_eq / β) * deltaLog (compositeMod p) c_star β m := by
      rw [hL_eq]
      have hmul : (β * ρ_lie * s_bound / (2 * deltaLog (compositeMod p) c_star β m)) * d_bar *
            ((compositeMod p : ℝ) * deltaLog (compositeMod p) c_star β m / β) <
          γ_d_eq * ((compositeMod p : ℝ) * deltaLog (compositeMod p) c_star β m / β) :=
        mul_lt_mul_of_pos_right hγ_thr (div_pos (mul_pos hN_pos hΔ_pos) hβ)
      have hΔ_ne : deltaLog (compositeMod p) c_star β m ≠ 0 := hΔ_pos.ne'
      have hlhs : (β * ρ_lie * s_bound / (2 * deltaLog (compositeMod p) c_star β m)) * d_bar *
            ((compositeMod p : ℝ) * deltaLog (compositeMod p) c_star β m / β) =
          (compositeMod p : ℝ) * ρ_lie * d_bar / 2 * s_bound := by
        field_simp [hβ.ne', hΔ_ne]
      have hrhs : γ_d_eq * ((compositeMod p : ℝ) * deltaLog (compositeMod p) c_star β m / β) =
          (compositeMod p : ℝ) * (γ_d_eq / β) * deltaLog (compositeMod p) c_star β m := by
        field_simp [hβ.ne']
      linarith
    unfold faithfulGaugeCapital
    linarith
  · intro η_R η_K T hηR hηK Q R K hK0 hunit hRortho hQ hR hK
    have hbase := faithful_gauge_clr_ascent_on_interval edges r η_R η_K γ₁ γ₂ γ_d_eq β T
      hr hηR hηK hβ.ne' Q R K hK0 hunit hRortho hQ hR hK
    exact ⟨fun t ht e => (hbase.1 t ht e).1, hbase.2⟩

end

end Platonic.PrimeLadderPhase
