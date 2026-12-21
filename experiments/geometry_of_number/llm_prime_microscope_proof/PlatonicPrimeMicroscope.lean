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
# Experiment R-J2 Formal Proof Packet — The Platonic Prime Microscope

Directly imports `Foundation.Rung0_Substrate.FaithfulGaugeCoherenceCapital` (`18f6765b3`) and
proves 12 machine-checked declarations (`0 sorry`, standard axioms `[propext, Classical.choice, Quot.sound]`
only) establishing the exact mathematical foundations of Experiment R-J2:

1. **Wave-Sieve Subharmonic Resonance & Coprime-to-30 Decimal-Invisibility Laws:**
   - `wave_sieve_subharmonic_resonance`: For any `d ≥ 1`, `cos (2π n / d) = 1 ↔ d ∣ n`, and for every
     prime `p` and proper divisor candidate `1 < d < p`, `cos (2π p / d) < 1` (primes are strictly
     non-resonant on every proper subharmonic).
   - `prime_ge_seven_coprime_30`: Every prime `p ≥ 7` is coprime to `30` (`Nat.Coprime p 30`).
   - `coprime30_composite_has_prime_factor_ge7`: Every composite `n ≥ 2` with `Nat.Coprime n 30` has a
     prime divisor `p ≥ 7` with `p * p ≤ n` (so separating coprime-to-30 primes from composites in
     `201..999` requires detecting decimal-invisible divisibility `p ∈ {7, 11, 13, 17, 19, 23, 29, 31}`).
   - `decimal_visibility_mod2_mod5_mod3`: Exact decimal-digit visibility for `mod 2`, `mod 5` (ones digit)
     and `mod 3` (3-digit decimal sum) on `0 ≤ n < 1000`.
   - `decimal_invisibility_witness_217_307`: Explicit confirmatory-range witness (`217, 307 ∈ [201, 999]`):
     both are coprime to `30`, share identical ones digit (`7`) and identical 3-digit decimal sum (`10`),
     yet `217 = 7 × 31` is composite while `307` is prime.

2. **Exact Confound-Subspace Annihilation & Rigid `O(D)` Cross-Model Invariance:**
   - `orthogonal_projection_kills_span_and_idempotent`: For any orthonormal column matrix `Q` (`Qᵀ Q = 1`),
     the projector `P⊥ = 1 - Q Qᵀ` is idempotent (`P⊥ * P⊥ = P⊥`), symmetric, and satisfies `Qᵀ * (P⊥ * X) = 0`
     (exact zero linear covariance with every decimal-digit, digit-sum, repdigit, and token-length basis vector).
   - `orthogonal_map_preserves_inner_and_gram`: Any orthogonal rotation `R ∈ O(D)` (`Rᵀ R = 1`) preserves
     every pairwise dot product `⟨R u, R v⟩ = ⟨u, v⟩` and squared norm.

3. **Zero-Clamp Living `CliffordCLR` Cross-Model Alignment & Corruption Starvation Laws:**
   - `living_cross_model_clr_dichotomy`: Directly using `Foundation.Rung0.JointCoherenceAscent.clrDrift`,
     corrupted/unaligned cross-model links with `c ≤ c_max < 4 / r` strictly starve (`clrDrift < 0` for all `K > 0`),
     while genuinely aligned links (`clrCostSlope r K < c`) strictly amplify (`0 < clrDrift`).
   - `living_platonic_clr_dissipation_nonneg`: Nonnegative per-link CLR dissipation
     `(c - clrCostSlope r K) * clrDrift η r c K ≥ 0` for all `K > 0, η > 0, r > 0`.
   - `living_platonic_autonomous_ascent`: Conditional continuous-time `MonotoneOn F (Set.Icc 0 T)` for the
     zero-clamp autonomous `SO(D) × ℝ_{>0}^M` living cross-model flow under the assumed chain-rule decomposition.
   - `weighted_coherence_beats_uniform_under_corruption`: Whenever true-link alignment strictly exceeds
     corrupted-link alignment and living springs amplify true links strictly above corrupted links
     (`K_true > K_lie > 0`), the spring-weighted alignment strictly exceeds uniform frozen weighting (`K ≡ 1`).
   - `sign_test_holm_rank1_bounds_rj2`: Exact `Nat.choose` conservative rank-1 null binomial tail bounds
     for `n = 20` splits (`p_holm < 0.001` at `19/20` Holm-4, `< 0.01` at `17/20` Holm-3, `< 0.05` at `16/20` Holm-4)
     — explicitly null tail bounds, not statistical power under an alternative.
-/

namespace Platonic.PrimeMicroscope

open scoped Matrix BigOperators
open Matrix Foundation.Rung0
open Foundation.Rung0.JointCoherenceAscent
open Foundation.Rung0.SettledLattice
open Foundation.Rung0.FaithfulGaugeCoherenceCapital

noncomputable section

/-! ## Section 1: Wave-Sieve Subharmonic Resonance & Coprime-to-30 Decimal Invisibility -/

/-- Exact wave-sieve subharmonic resonance law:
  (1) For every `d ≥ 1`, `cos (2π n / d) = 1 ↔ d ∣ n`.
  (2) For every prime `p` and every proper subharmonic `1 < d < p`, `cos (2π p / d) < 1`. -/
theorem wave_sieve_subharmonic_resonance (n d : ℕ) (hd : 0 < d) :
    (Real.cos (2 * Real.pi * (n : ℝ) / (d : ℝ)) = 1 ↔ d ∣ n) ∧
    (Nat.Prime n → 1 < d → d < n → Real.cos (2 * Real.pi * (n : ℝ) / (d : ℝ)) < 1) := by
  have hdR : (d : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (Nat.ne_of_gt hd)
  have hiff : Real.cos (2 * Real.pi * (n : ℝ) / (d : ℝ)) = 1 ↔ d ∣ n := by
    rw [Real.cos_eq_one_iff]
    constructor
    · rintro ⟨k, hk⟩
      have hpi : (2 * Real.pi : ℝ) ≠ 0 := mul_ne_zero two_ne_zero Real.pi_ne_zero
      have h1 : (k : ℝ) * (d : ℝ) = (n : ℝ) := by
        have hmul := congrArg (fun z : ℝ => z * (d : ℝ)) hk
        have hdiv : 2 * Real.pi * (n : ℝ) / (d : ℝ) * (d : ℝ) = 2 * Real.pi * (n : ℝ) :=
          div_mul_cancel₀ _ hdR
        rw [hdiv] at hmul
        have hlin : (2 * Real.pi) * ((k : ℝ) * (d : ℝ)) = (2 * Real.pi) * (n : ℝ) := by
          linarith
        exact mul_left_cancel₀ hpi hlin
      have hk_nonneg : 0 ≤ k := by
        by_contra hlt
        push Not at hlt
        have hkR : (k : ℝ) < 0 := Int.cast_lt_zero.mpr hlt
        have hdpos : (0 : ℝ) < (d : ℝ) := Nat.cast_pos.mpr hd
        have hneg : (k : ℝ) * (d : ℝ) < 0 := mul_neg_of_neg_of_pos hkR hdpos
        have hn0 : (0 : ℝ) ≤ (n : ℝ) := Nat.cast_nonneg n
        linarith
      lift k to ℕ using hk_nonneg
      have hnat : k * d = n := by exact_mod_cast h1
      exact ⟨k, by linarith⟩
    · rintro ⟨k, hk⟩
      refine ⟨(k : ℤ), ?_⟩
      rw [hk]
      push_cast
      field_simp [hdR]
  refine ⟨hiff, ?_⟩
  intro hp hd1 hdn
  have hnotdvd : ¬ d ∣ n := by
    intro hdvd
    rcases hp.eq_one_or_self_of_dvd d hdvd with h1 | h2
    · omega
    · omega
  have hne : Real.cos (2 * Real.pi * (n : ℝ) / (d : ℝ)) ≠ 1 := mt hiff.mp hnotdvd
  exact lt_of_le_of_ne (Real.cos_le_one _) hne

/-- Every prime `p ≥ 7` is strictly coprime to `30 = 2 × 3 × 5`. -/
theorem prime_ge_seven_coprime_30 (p : ℕ) (hp : Nat.Prime p) (h7 : 7 ≤ p) :
    Nat.Coprime p 30 := by
  rw [show (30 : ℕ) = 2 * (3 * 5) by norm_num]
  refine Nat.Coprime.mul_right ?_ (Nat.Coprime.mul_right ?_ ?_)
  · exact (hp.coprime_iff_not_dvd).mpr (fun h => by
      have := Nat.le_of_dvd (by norm_num) h; omega)
  · exact (hp.coprime_iff_not_dvd).mpr (fun h => by
      have := Nat.le_of_dvd (by norm_num) h; omega)
  · exact (hp.coprime_iff_not_dvd).mpr (fun h => by
      have := Nat.le_of_dvd (by norm_num) h; omega)

/-- Every composite integer `n ≥ 2` coprime to `30` has a prime divisor `p ≥ 7` with `p * p ≤ n`. -/
theorem coprime30_composite_has_prime_factor_ge7 (n : ℕ) (hn2 : 2 ≤ n)
    (hcomp : ¬ Nat.Prime n) (hcop : Nat.Coprime n 30) :
    ∃ p : ℕ, Nat.Prime p ∧ 7 ≤ p ∧ p ∣ n ∧ p * p ≤ n := by
  set p := n.minFac
  have hp_prime : Nat.Prime p := Nat.minFac_prime (by omega)
  have hp_dvd : p ∣ n := Nat.minFac_dvd n
  have hp_sq : p * p ≤ n := by
    have hsq := Nat.minFac_sq_le_self (by omega) hcomp
    simpa [sq] using hsq
  have hp_not2 : p ≠ 2 := by
    rintro h2
    have h2n : 2 ∣ n := h2 ▸ hp_dvd
    have h230 : 2 ∣ 30 := by norm_num
    have := Nat.dvd_gcd h2n h230
    rw [hcop.gcd_eq_one] at this
    omega
  have hp_not3 : p ≠ 3 := by
    rintro h3
    have h3n : 3 ∣ n := h3 ▸ hp_dvd
    have h330 : 3 ∣ 30 := by norm_num
    have := Nat.dvd_gcd h3n h330
    rw [hcop.gcd_eq_one] at this
    omega
  have hp_not5 : p ≠ 5 := by
    rintro h5
    have h5n : 5 ∣ n := h5 ▸ hp_dvd
    have h530 : 5 ∣ 30 := by norm_num
    have := Nat.dvd_gcd h5n h530
    rw [hcop.gcd_eq_one] at this
    omega
  have hp7 : 7 ≤ p := by
    have hp2 := hp_prime.two_le
    by_contra hlt
    push Not at hlt
    interval_cases p
    · exact hp_not2 rfl
    · exact hp_not3 rfl
    · exact absurd hp_prime (by decide)
    · exact hp_not5 rfl
    · exact absurd hp_prime (by decide)
  exact ⟨p, hp_prime, hp7, hp_dvd, hp_sq⟩

/-- Exact 3-digit decimal sum function for `n < 1000`. -/
def digitSum3 (n : ℕ) : ℕ :=
  n / 100 + (n / 10) % 10 + n % 10

/-- Decimal visibility of `mod 2`, `mod 5`, and `mod 3` for all `n < 1000`:
`n % 2` and `n % 5` depend exclusively on the ones digit `n % 10`, and `n % 3`
equals `digitSum3 n % 3`. -/
theorem decimal_visibility_mod2_mod5_mod3 (n : ℕ) (_hn : n < 1000) :
    n % 2 = (n % 10) % 2 ∧
    n % 5 = (n % 10) % 5 ∧
    n % 3 = digitSum3 n % 3 := by
  unfold digitSum3
  have hdiv : n / 100 = (n / 10) / 10 := by
    rw [Nat.div_div_eq_div_mul]
  omega

/-- Confirmatory-range decimal-invisibility witness (`217, 307 ∈ [201, 999]`):
Both integers are coprime to `30`, share identical ones digit (`7`) and identical
3-digit decimal sum (`10`), yet `217 = 7 × 31` is composite while `307` is prime. -/
theorem decimal_invisibility_witness_217_307 :
    201 ≤ 217 ∧ 217 ≤ 999 ∧ 201 ≤ 307 ∧ 307 ≤ 999 ∧
    Nat.Coprime 217 30 ∧ Nat.Coprime 307 30 ∧
    217 % 10 = 307 % 10 ∧
    digitSum3 217 = digitSum3 307 ∧
    ¬ Nat.Prime 217 ∧ Nat.Prime 307 := by
  refine ⟨by norm_num, by norm_num, by norm_num, by norm_num,
    by decide, by decide, by norm_num, by decide, ?_, ?_⟩
  · intro h
    have hd : 7 ∣ 217 := by norm_num
    rcases h.eq_one_or_self_of_dvd 7 hd with h1 | h2 <;> omega
  · norm_num

/-! ## Section 2: Orthogonal-Projection Confound Annihilation & Rigid `O(D)` Invariance -/

/-- Exact confound-subspace annihilation: for any orthonormal column matrix `Q : ℝ^{N × r}`
(`Qᵀ Q = 1`), the complementary projector `P⊥ = 1 - Q Qᵀ` is idempotent, symmetric, and
strictly annihilates `Qᵀ (P⊥ X) = 0` for every feature matrix `X`. -/
theorem orthogonal_projection_kills_span_and_idempotent
    {N r D : ℕ} (Q : Matrix (Fin N) (Fin r) ℝ) (X : Matrix (Fin N) (Fin D) ℝ)
    (hQ : Qᵀ * Q = 1) :
    let Pperp : Matrix (Fin N) (Fin N) ℝ := 1 - Q * Qᵀ
    Pperp * Pperp = Pperp ∧ Pperpᵀ = Pperp ∧ Qᵀ * (Pperp * X) = 0 := by
  intro Pperp
  refine ⟨?_, ?_, ?_⟩
  · dsimp [Pperp]
    have hqq : (Q * Qᵀ) * (Q * Qᵀ) = Q * Qᵀ := by
      calc
        (Q * Qᵀ) * (Q * Qᵀ) = Q * (Qᵀ * Q) * Qᵀ := by simp [Matrix.mul_assoc]
        _ = Q * (1 : Matrix (Fin r) (Fin r) ℝ) * Qᵀ := by rw [hQ]
        _ = Q * Qᵀ := by simp
    calc
      (1 - Q * Qᵀ) * (1 - Q * Qᵀ)
          = 1 * (1 - Q * Qᵀ) - (Q * Qᵀ) * (1 - Q * Qᵀ) := by rw [Matrix.sub_mul]
      _ = (1 - Q * Qᵀ) - (Q * Qᵀ * 1 - (Q * Qᵀ) * (Q * Qᵀ)) := by
            rw [Matrix.one_mul, Matrix.mul_sub]
      _ = (1 - Q * Qᵀ) - (Q * Qᵀ - Q * Qᵀ) := by rw [Matrix.mul_one, hqq]
      _ = 1 - Q * Qᵀ := by abel
  · dsimp [Pperp]
    simp [Matrix.transpose_sub, Matrix.transpose_mul]
  · dsimp [Pperp]
    have hq1 : Qᵀ * (Q * Qᵀ) = Qᵀ := by
      calc
        Qᵀ * (Q * Qᵀ) = (Qᵀ * Q) * Qᵀ := by simp [Matrix.mul_assoc]
        _ = (1 : Matrix (Fin r) (Fin r) ℝ) * Qᵀ := by rw [hQ]
        _ = Qᵀ := by simp
    calc
      Qᵀ * ((1 - Q * Qᵀ) * X)
          = (Qᵀ * ((1 : Matrix (Fin N) (Fin N) ℝ) - Q * Qᵀ)) * X := by rw [Matrix.mul_assoc]
      _ = (Qᵀ * (1 : Matrix (Fin N) (Fin N) ℝ) - Qᵀ * (Q * Qᵀ)) * X := by rw [Matrix.mul_sub]
      _ = (Qᵀ - Qᵀ) * X := by rw [Matrix.mul_one, hq1]
      _ = 0 := by simp

/-- Rigid `O(D)` cross-model invariance: for any orthogonal matrix `R : ℝ^{D × D}` (`Rᵀ R = 1`),
every pairwise dot product `(R *ᵥ u) ⬝ᵥ (R *ᵥ v) = u ⬝ᵥ v` is preserved identically. -/
theorem orthogonal_map_preserves_inner_and_gram
    {D : ℕ} (R : Matrix (Fin D) (Fin D) ℝ) (u v : Fin D → ℝ)
    (hR : Rᵀ * R = 1) :
    (R *ᵥ u) ⬝ᵥ (R *ᵥ v) = u ⬝ᵥ v := by
  rw [Matrix.dotProduct_mulVec, Matrix.vecMul_mulVec, ← Matrix.mulVec_transpose,
      hR, Matrix.transpose_one, Matrix.one_mulVec]

/-! ## Section 3: Zero-Clamp Living `CliffordCLR` Cross-Model Alignment & Corruption Starvation -/

/-- Exact living `CliffordCLR` cross-model survival vs. corruption starvation dichotomy:
For any `η > 0, r > 0, K > 0`:
  (1) Any corrupted/unaligned link with `c ≤ c_max < 4 / r` strictly starves (`clrDrift η r c K < 0`).
  (2) Any genuinely aligned link with `clrCostSlope r K < c` strictly amplifies (`0 < clrDrift η r c K`). -/
theorem living_cross_model_clr_dichotomy (η r c c_max K : ℝ)
    (hη : 0 < η) (hr : 0 < r) (hK : 0 < K) :
    (c ≤ c_max → c_max < 4 / r → clrDrift η r c K < 0) ∧
    (clrCostSlope r K < c → 0 < clrDrift η r c K) := by
  have hR0_pos : 0 < Foundation.Bessel.R0 K :=
    Foundation.Rung0.JointCoherenceConvergence.R0_pos_of_pos K hK
  have hmob : 0 < clrMobility η K := mul_pos hη hR0_pos
  constructor
  · intro hc hcmax
    have hR0_lt : Foundation.Bessel.R0 K < K / 2 := SettledLattice.R0_lt_half hK
    have hslope : 4 / r < clrCostSlope r K := by
      unfold clrCostSlope
      rw [div_lt_div_iff₀ hr (mul_pos hr hR0_pos)]
      nlinarith
    rw [clrDrift_eq_mobility_form η r c K hK hr.ne']
    nlinarith
  · intro hgt
    rw [clrDrift_eq_mobility_form η r c K hK hr.ne']
    nlinarith

/-- Nonnegative per-link Foundation `CliffordCLR` dissipation for every positive spring `K > 0`. -/
theorem living_platonic_clr_dissipation_nonneg (η r c K : ℝ)
    (hη : 0 < η) (hr : 0 < r) (hK : 0 < K) :
    0 ≤ (c - clrCostSlope r K) * clrDrift η r c K := by
  rw [clrDrift_eq_mobility_form η r c K hK hr.ne']
  have h1 : (c - clrCostSlope r K) * (-clrMobility η K * (clrCostSlope r K - c)) =
      clrMobility η K * (c - clrCostSlope r K) ^ 2 := by ring
  rw [h1]
  have hmob : 0 ≤ clrMobility η K := clrMobility_nonneg η K (le_of_lt hη) hK
  positivity

/-- Conditional continuous-time autonomous Lyapunov ascent on `[0, T]` for the zero-clamp living
`SO(D) × ℝ_{>0}^M` cross-model alignment flow under the assumed chain-rule derivative decomposition. -/
theorem living_platonic_autonomous_ascent {M : ℕ}
    (T η r : ℝ) (hη : 0 < η) (hr : 0 < r)
    (F rotDiss : ℝ → ℝ)
    (c K : Fin M → ℝ → ℝ)
    (hF_cont : ContinuousOn F (Set.Icc 0 T))
    (hrot_nn : ∀ t ∈ Set.Icc 0 T, 0 ≤ rotDiss t)
    (hK_pos : ∀ i (t : ℝ), t ∈ Set.Icc 0 T → 0 < K i t)
    (hF_deriv : ∀ t ∈ Set.Ioo 0 T,
      HasDerivAt F (rotDiss t + ∑ i : Fin M, (c i t - clrCostSlope r (K i t)) * clrDrift η r (c i t) (K i t)) t) :
    MonotoneOn F (Set.Icc 0 T) := by
  apply monotoneOn_of_deriv_nonneg (convex_Icc 0 T) hF_cont
  · intro t ht
    rw [interior_Icc] at ht
    exact (hF_deriv t ht).differentiableAt.differentiableWithinAt
  · intro t ht
    rw [interior_Icc] at ht
    rw [(hF_deriv t ht).deriv]
    have ht_icc : t ∈ Set.Icc 0 T := Set.Ioo_subset_Icc_self ht
    have hsum : 0 ≤ ∑ i : Fin M, (c i t - clrCostSlope r (K i t)) * clrDrift η r (c i t) (K i t) :=
      Finset.sum_nonneg (fun i _ => living_platonic_clr_dissipation_nonneg η r (c i t) (K i t) hη hr (hK_pos i t ht_icc))
    exact add_nonneg (hrot_nn t ht_icc) hsum

/-- Weighted coherence dominance under corruption: when `n_t > 0` true links have alignment
`c_t` and `n_l > 0` corrupted links have strictly lower alignment `c_l < c_t`, any living
spring separation `K_t > K_l > 0` strictly increases the normalized mean alignment over
frozen uniform weights (`K ≡ 1`). -/
theorem weighted_coherence_beats_uniform_under_corruption
    (nt nl ct cl Kt Kl : ℝ)
    (hnt : 0 < nt) (hnl : 0 < nl) (hc : cl < ct) (hKl : 0 < Kl) (hK : Kl < Kt) :
    (nt * ct + nl * cl) / (nt + nl) < (nt * Kt * ct + nl * Kl * cl) / (nt * Kt + nl * Kl) := by
  have hden1 : 0 < nt + nl := add_pos hnt hnl
  have hKt : 0 < Kt := lt_trans hKl hK
  have hden2 : 0 < nt * Kt + nl * Kl := add_pos (mul_pos hnt hKt) (mul_pos hnl hKl)
  rw [div_lt_div_iff₀ hden1 hden2]
  have hdiff : (nt * Kt * ct + nl * Kl * cl) * (nt + nl) - (nt * ct + nl * cl) * (nt * Kt + nl * Kl) =
      nt * nl * (Kt - Kl) * (ct - cl) := by ring
  have hpos : 0 < nt * nl * (Kt - Kl) * (ct - cl) :=
    mul_pos (mul_pos (mul_pos hnt hnl) (sub_pos.mpr hK)) (sub_pos.mpr hc)
  linarith

/-- Exact `Nat.choose` conservative rank-1 null binomial tail bounds for `n = 20` independent splits
(Holm-4 and Holm-3 first-step multipliers, no-ties null) — NOT statistical power under an alternative. -/
theorem sign_test_holm_rank1_bounds_rj2 :
    (4 * (Nat.choose 20 19 + Nat.choose 20 20) * 1000 < 2 ^ 20) ∧
    (3 * (Nat.choose 20 17 + Nat.choose 20 18 + Nat.choose 20 19 + Nat.choose 20 20) * 100 < 2 ^ 20) ∧
    (4 * (Nat.choose 20 16 + Nat.choose 20 17 + Nat.choose 20 18 + Nat.choose 20 19 + Nat.choose 20 20) * 20 < 2 ^ 20) := by
  decide

end

end Platonic.PrimeMicroscope
