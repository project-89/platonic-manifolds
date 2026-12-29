import Mathlib
import Foundation.Rung0_Substrate.Bessel
import Foundation.Rung0_Substrate.CLR
import Foundation.Rung0_Substrate.JointCoherenceAscent
import Foundation.Rung0_Substrate.JointCoherenceConvergence
import Foundation.Rung0_Substrate.SettledLattice
import Foundation.Rung0_Substrate.MaxwellOrganogenesisAndScaleLaws

/-!
# Multi-Scale Modular Phase Cancellation, Living `CliffordCLR` Pre-Sweep Starvation, Maxwell Scale-Stepping, Byzantine Consensus, and the Local-Uniformity Obstruction (`MultiscalePhaseCancellation.lean`)

Directly imports `Foundation` (`1917d80260ef642eff53836c3453ae515a116980`, including
`Foundation.Rung0_Substrate.CLR`, `Foundation.Rung0_Substrate.SettledLattice`, and
`Foundation.Rung0_Substrate.MaxwellOrganogenesisAndScaleLaws`) and proves 12 machine-checked
declarations (`0 sorry`, standard axioms `[propext, Classical.choice, Quot.sound]` only)
establishing the complete positive-and-boundary theory of pre-sweep cross-scale cancellation
for a generalized multi-scale coupled-oscillator learning system:

1. **Exact Coprime Alias Destructive Cancellation & CRT Phase Closure:**
   - `coprime_alias_complex_sum_eq_zero`: For coprime scales `m₁, m₂` (`m₂ ≥ 2`), the complex
     rotor sum of all single-scale aliases of `m₁` evaluated on `m₂` vanishes identically (`= 0`).
   - `coprime_alias_cos_sin_sum_eq_zero`: Exact real (`cos`) and imaginary (`sin`) destructive
     cancellation of all single-scale aliases across any coprime scale.
   - `sin_sq_pi_div_lower_bound_of_not_dvd`: Exact non-divisible phase-error separation bound
     `sin²(π / m) ≤ sin²(π Δ / m)` and `cos(2π Δ / m) ≤ cos(2π / m) < 1`.
   - `multiscale_phase_closure_iff_prod_dvd`: Exact equivalence between unit multi-scale
     coherence (`meanCoh = 1` or `prodCoh = 1`) and full product divisibility `(∏ m_l) ∣ Δ`,
     with explicit strict separation gaps for every false hypothesis.

2. **High-Finesse Airy Multi-Scale Sharpening & Living `CliffordCLR` Exponential Extinction:**
   - `airy_multiscale_product_closure_and_single_failure_bound`: Even failing a single scale
     out of `L` collapses the multi-scale Airy transmittance below
     `(1 - γ)² / ((1 - γ)² + 4 γ sin²(π / m_max))`.
   - `living_clr_exponential_extinction_and_multiscale_starvation`: Rooted directly in
     `Foundation.Rung0.CLR.clrDrift` and `SettledLattice.R0_lt_half`: proves the explicit
     Grönwall exponential extinction ceiling `K(t) ≤ K(0) exp(-η (2/r - max c 0 / 2) t)` for
     every sub-threshold hypothesis `c < 4/r`, and proves that whenever Airy finesse satisfies
     `(r - 4)(1 - γ)² < 16 γ sin²(π / m_max)`, every wrong multi-scale hypothesis has
     `clrDrift < 0` for all `K > 0` while the unique true phase closure ignites (`c = 1 > 4/r`).

3. **Exponential Factorized Compression & Maxwell Multi-Scale Block-Locking Bridge:**
   - `factorized_multiscale_crt_compression_and_witness`: Additive oscillator budget
     `∑ m_l` uniquely indexes the full multiplicative state space `∏ m_l` via `ZMod.prodEquivPi`
     with exponential capacity separation (`b^L ≤ ∏ m_l` vs `∑ m_l ≤ L * B`), witnessed
     concretely on the first 10 primes (`129` oscillators indexing `6,469,693,230` states).
   - `maxwell_multiscale_block_preservation_and_timescale_bridge`: Direct bridge into
     `MaxwellOrganogenesisAndScaleLaws.coarse_scale_meta_oscillator_reduction_and_timescale_hierarchy`,
     certifying zero-drift `PR`/`S2`/`Spine.clr` equal-block coarse-graining and the conditional
     4-tier timescale separation (`0 < λ_bond < λ_wall < λ_angle < λ_intra_unused < λ_intra_sat`).

4. **Redundant Multi-Scale Byzantine Self-Correction (`CliffordCLR` Against Colluding Lying Scales):**
   - `redundant_multiscale_byzantine_clr_correction`: When honest scales `H` carry redundancy
     margin `a ≥ |Hᶜ|` over worst-case colluding lying scales `Hᶜ`, every false candidate
     `y ≠ x*` in the bounded window `|y - x*| < X` disagrees with at least `a + 1` honest
     scales and is strictly starved (`clrDrift < 0` for all `K > 0`) while `x*` stays above `4/r`.

5. **Pre-Sweep Multiplicative Constraint Pruning & Odd-Prime Quadratic Witness:**
   - `crt_constraint_density_factorization_and_exponential_pruning`: Under any local per-scale
     consistency sets `S_l ⊆ ZMod (m_l)`, global surviving fraction factorizes identically as
     `∏ (|S_l| / m_l)`, collapsing exponentially `≤ (1 - δ)^L` before sweeping whenever each
     scale rejects at least fraction `δ`.
   - `odd_prime_quadratic_residue_pruning_density`: Exact `2 * |Q_p| = p + 1` counting theorem
     for squares in `ZMod p` (odd prime `p`), giving per-scale density `≤ 2/3` (`p ≥ 3`) and
     `≤ 3/5` (`p ≥ 5`).

6. **The Honest Sharp Boundary — Bilinear Modular Local-Uniformity Obstruction:**
   - `bilinear_modular_local_uniformity_obstruction`: Proves that for any modulus `m ≥ 2` and
     any unit target `N ∈ (ZMod m)ˣ`, `a ↦ N * a⁻¹` bijectively pairs every unit `a` with a
     unique partner `b` satisfying `a * b = N`. Hence the per-scale admissible unit-factor set
     and every decoupled marginal wave/Airy functional are 100% identical across all targets
     coprime to `∏ m_l`, proving mathematically that pre-sweep pruning on locally uniform
     bilinear locks requires inter-scale carry coupling or non-uniform observables rather than
     uncoupled marginal filtering.
-/

namespace Platonic.MultiscalePhaseCancellation

open scoped BigOperators Function
open Foundation.Rung0
open Foundation.Rung0.SettledLattice
open Foundation.Rung0.JointCoherenceConvergence
open Foundation.Rung0.FiniteStepAlternatingCoherenceAscent
open Foundation.Rung0.LivingLLGGyrotropicCoherence
open Foundation.Rung0.SpectralLoheNystrom
open Foundation.Rung0.HankelRealizationEntanglement
open Foundation.Rung0.ContinuousThoughtAndOscillatorRoutingLaws
open Foundation.Rung0.CoherenceCapitalLohe
open Foundation.Rung0.MaxwellMetriplecticCore
open Foundation.Rung0.SpectralFreeCoherenceCapital
open Foundation.Rung0.MaxwellOrganogenesisAndScaleLaws

noncomputable section

/-! ## Section 1: Exact Coprime Alias Destructive Cancellation & Multi-Scale Phase Closure -/

/-- Exact complex destructive cancellation of all single-scale aliases of scale `m₁` when
projected onto any coprime scale `m₂ ≥ 2`. -/
theorem coprime_alias_complex_sum_eq_zero
    {m₁ m₂ : ℕ} (hm₂ : 2 ≤ m₂) (hcop : Nat.Coprime m₁ m₂) (φ : ℝ) :
    (∑ k ∈ Finset.range m₂,
      Complex.exp (((φ + 2 * Real.pi * (k : ℝ) * (m₁ : ℝ) / (m₂ : ℝ)) : ℝ) * Complex.I)) = 0 := by
  have hm₂_pos : 0 < m₂ := by omega
  have hm₂_ne : (m₂ : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hm₂_pos.ne'
  let ζ : ℂ := Complex.exp (((2 * Real.pi * (m₁ : ℝ) / (m₂ : ℝ)) : ℝ) * Complex.I)
  have hterm : ∀ k : ℕ,
      Complex.exp (((φ + 2 * Real.pi * (k : ℝ) * (m₁ : ℝ) / (m₂ : ℝ)) : ℝ) * Complex.I) =
      Complex.exp ((φ : ℂ) * Complex.I) * ζ ^ k := by
    intro k
    have hpow : ζ ^ k = Complex.exp ((((k : ℝ) * (2 * Real.pi * (m₁ : ℝ) / (m₂ : ℝ))) : ℝ) * Complex.I) := by
      dsimp only [ζ]
      rw [← Complex.exp_nat_mul]
      congr 1
      push_cast
      ring
    rw [hpow, ← Complex.exp_add]
    congr 1
    push_cast
    ring
  simp_rw [hterm, ← Finset.mul_sum]
  have hζ_ne : ζ ≠ 1 := by
    intro h1
    rw [Complex.exp_eq_one_iff] at h1
    rcases h1 with ⟨n, hn⟩
    have hre : (2 * Real.pi * (m₁ : ℝ) / (m₂ : ℝ)) = (n : ℝ) * (2 * Real.pi) := by
      have him := congrArg Complex.im hn
      simp only [Complex.mul_im, Complex.ofReal_re, Complex.ofReal_im, Complex.I_re, Complex.I_im,
        mul_one, mul_zero, add_zero, zero_mul, Complex.intCast_re, Complex.intCast_im,
        Complex.re_ofNat, Complex.im_ofNat] at him
      simpa [mul_assoc, mul_comm, mul_left_comm] using him
    have h2pi_ne : 2 * Real.pi ≠ 0 := by positivity
    have hdiv : (m₁ : ℝ) / (m₂ : ℝ) = (n : ℝ) := by
      have hmul : (2 * Real.pi) * ((m₁ : ℝ) / (m₂ : ℝ)) = (2 * Real.pi) * (n : ℝ) := by
        rw [mul_div_assoc] at hre
        linarith
      exact mul_left_cancel₀ h2pi_ne hmul
    have hint_r : (m₁ : ℝ) = (n : ℝ) * (m₂ : ℝ) := by
      exact (div_eq_iff hm₂_ne).mp hdiv
    have hint : (m₁ : ℤ) = n * (m₂ : ℤ) := by
      exact_mod_cast hint_r
    have hdvd_int : (m₂ : ℤ) ∣ (m₁ : ℤ) := ⟨n, by linarith⟩
    have hdvd_nat : m₂ ∣ m₁ := Int.ofNat_dvd.mp hdvd_int
    have hdvd_gcd : m₂ ∣ Nat.gcd m₁ m₂ := Nat.dvd_gcd hdvd_nat (dvd_refl m₂)
    rw [hcop.gcd_eq_one] at hdvd_gcd
    have hle : m₂ ≤ 1 := Nat.le_of_dvd one_pos hdvd_gcd
    omega
  have hζ_pow : ζ ^ m₂ = 1 := by
    dsimp only [ζ]
    rw [← Complex.exp_nat_mul]
    rw [Complex.exp_eq_one_iff]
    refine ⟨(m₁ : ℤ), ?_⟩
    have hm₂_c : (m₂ : ℂ) ≠ 0 := Nat.cast_ne_zero.mpr hm₂_pos.ne'
    push_cast
    field_simp [hm₂_c]
  rw [geom_sum_eq hζ_ne, hζ_pow, sub_self, zero_div, mul_zero]

/-- Real (`cos`) and imaginary (`sin`) projections of exact coprime alias cancellation. -/
theorem coprime_alias_cos_sin_sum_eq_zero
    {m₁ m₂ : ℕ} (hm₂ : 2 ≤ m₂) (hcop : Nat.Coprime m₁ m₂) (φ : ℝ) :
    (∑ k ∈ Finset.range m₂,
      Real.cos (φ + 2 * Real.pi * (k : ℝ) * (m₁ : ℝ) / (m₂ : ℝ))) = 0 ∧
    (∑ k ∈ Finset.range m₂,
      Real.sin (φ + 2 * Real.pi * (k : ℝ) * (m₁ : ℝ) / (m₂ : ℝ))) = 0 := by
  have hC := coprime_alias_complex_sum_eq_zero hm₂ hcop φ
  have hre := congrArg Complex.re hC
  have him := congrArg Complex.im hC
  simp only [Complex.zero_re, Complex.zero_im, Complex.re_sum, Complex.im_sum,
    Complex.exp_ofReal_mul_I_re, Complex.exp_ofReal_mul_I_im] at hre him
  exact ⟨hre, him⟩

/-- Exact non-divisible phase-error separation lemma: whenever `¬ (m ∣ Δ)` (`m ≥ 2`), the
modular phase error is at least `π / m`, forcing `sin²(π / m) ≤ sin²(π Δ / m)` and
`cos(2π Δ / m) ≤ cos(2π / m) < 1`. -/
lemma sin_sq_pi_div_lower_bound_of_not_dvd
    {m : ℕ} (hm : 2 ≤ m) {Δ : ℤ} (hndvd : ¬ ((m : ℤ) ∣ Δ)) :
    0 < Real.sin (Real.pi / (m : ℝ)) ^ 2 ∧
    Real.sin (Real.pi / (m : ℝ)) ^ 2 ≤ Real.sin (Real.pi * (Δ : ℝ) / (m : ℝ)) ^ 2 ∧
    Real.cos (2 * Real.pi * (Δ : ℝ) / (m : ℝ)) ≤ Real.cos (2 * Real.pi / (m : ℝ)) ∧
    Real.cos (2 * Real.pi / (m : ℝ)) < 1 := by
  have hm_pos : 0 < m := by omega
  have hm_r : (0 : ℝ) < (m : ℝ) := Nat.cast_pos.mpr hm_pos
  have hm_ne : (m : ℝ) ≠ 0 := hm_r.ne'
  have hpi_pos : 0 < Real.pi := Real.pi_pos
  have hpi_div_pos : 0 < Real.pi / (m : ℝ) := div_pos hpi_pos hm_r
  have hpi_div_le : Real.pi / (m : ℝ) ≤ Real.pi / 2 := by
    apply div_le_div_of_nonneg_left hpi_pos.le (by positivity)
    exact_mod_cast hm
  have hsin_min_pos : 0 < Real.sin (Real.pi / (m : ℝ)) :=
    Real.sin_pos_of_pos_of_lt_pi hpi_div_pos (lt_of_le_of_lt hpi_div_le (by linarith))
  have hsin_min_sq_pos : 0 < Real.sin (Real.pi / (m : ℝ)) ^ 2 := sq_pos_of_pos hsin_min_pos
  let q : ℤ := Δ / (m : ℤ)
  let r : ℤ := Δ % (m : ℤ)
  have hdiv_eq : (m : ℤ) * q + r = Δ := Int.mul_ediv_add_emod Δ (m : ℤ)
  have hr_nonneg : 0 ≤ r := Int.emod_nonneg Δ (Int.natCast_ne_zero.mpr hm_pos.ne')
  have hr_lt : r < (m : ℤ) := Int.emod_lt_of_pos Δ (Int.natCast_pos.mpr hm_pos)
  have hr_ne : r ≠ 0 := by
    intro hr0
    exact hndvd (Int.dvd_of_emod_eq_zero hr0)
  have hr_ge1 : (1 : ℤ) ≤ r := by omega
  have hr_le_m1 : r ≤ (m : ℤ) - 1 := by omega
  -- Periodicity of sin² under integer multiples of π
  have hsin_sq_eq : Real.sin (Real.pi * (Δ : ℝ) / (m : ℝ)) ^ 2 =
      Real.sin (Real.pi * (r : ℝ) / (m : ℝ)) ^ 2 := by
    have harg : Real.pi * (Δ : ℝ) / (m : ℝ) = Real.pi * (r : ℝ) / (m : ℝ) + (q : ℝ) * Real.pi := by
      have hcast : (Δ : ℝ) = (m : ℝ) * (q : ℝ) + (r : ℝ) := by exact_mod_cast hdiv_eq.symm
      rw [hcast]
      field_simp [hm_ne]
      ring
    rw [harg, Real.sin_add_int_mul_pi]
    rcases Int.even_or_odd q with ⟨k, hk⟩ | ⟨k, hk⟩
    · have : (-1 : ℝ) ^ q = 1 := by
        rw [hk]
        have : (k + k : ℤ) = 2 * k := by ring
        rw [this, zpow_mul]
        norm_num
      rw [this, one_mul]
    · have : (-1 : ℝ) ^ q = -1 := by
        rw [hk, zpow_add₀ (by norm_num : (-1 : ℝ) ≠ 0), zpow_mul]
        norm_num
      rw [this]
      ring
  have hsin_sq_ge : Real.sin (Real.pi / (m : ℝ)) ^ 2 ≤ Real.sin (Real.pi * (r : ℝ) / (m : ℝ)) ^ 2 := by
    have hmin_ge0 : 0 ≤ Real.sin (Real.pi / (m : ℝ)) := hsin_min_pos.le
    by_cases hhalf : (2 : ℤ) * r ≤ (m : ℤ)
    · have h1 : Real.pi / (m : ℝ) ≤ Real.pi * (r : ℝ) / (m : ℝ) := by
        have hr1 : (1 : ℝ) ≤ (r : ℝ) := by exact_mod_cast hr_ge1
        have : Real.pi * 1 / (m : ℝ) ≤ Real.pi * (r : ℝ) / (m : ℝ) := by
          apply div_le_div_of_nonneg_right _ hm_r.le
          exact mul_le_mul_of_nonneg_left hr1 hpi_pos.le
        simpa using this
      have h2 : Real.pi * (r : ℝ) / (m : ℝ) ≤ Real.pi / 2 := by
        have hr2 : 2 * (r : ℝ) ≤ (m : ℝ) := by exact_mod_cast hhalf
        rw [div_le_div_iff₀ hm_r (by positivity : (0 : ℝ) < 2)]
        nlinarith
      have hmono : Real.sin (Real.pi / (m : ℝ)) ≤ Real.sin (Real.pi * (r : ℝ) / (m : ℝ)) :=
        Real.sin_le_sin_of_le_of_le_pi_div_two
          (le_trans (by linarith) hpi_div_pos.le) h2 h1
      nlinarith
    · have hhalf' : (m : ℤ) < (2 : ℤ) * r := by omega
      let s : ℤ := (m : ℤ) - r
      have hs_ge1 : (1 : ℤ) ≤ s := by omega
      have hs_half : (2 : ℤ) * s ≤ (m : ℤ) := by omega
      have hsym : Real.sin (Real.pi * (r : ℝ) / (m : ℝ)) = Real.sin (Real.pi * (s : ℝ) / (m : ℝ)) := by
        have hs_r : (s : ℝ) = (m : ℝ) - (r : ℝ) := by exact_mod_cast rfl
        have harg : Real.pi * (s : ℝ) / (m : ℝ) = Real.pi - Real.pi * (r : ℝ) / (m : ℝ) := by
          rw [hs_r]
          field_simp [hm_ne]
        rw [harg, Real.sin_pi_sub]
      rw [hsym]
      have h1 : Real.pi / (m : ℝ) ≤ Real.pi * (s : ℝ) / (m : ℝ) := by
        have hs1 : (1 : ℝ) ≤ (s : ℝ) := by exact_mod_cast hs_ge1
        have : Real.pi * 1 / (m : ℝ) ≤ Real.pi * (s : ℝ) / (m : ℝ) := by
          apply div_le_div_of_nonneg_right _ hm_r.le
          exact mul_le_mul_of_nonneg_left hs1 hpi_pos.le
        simpa using this
      have h2 : Real.pi * (s : ℝ) / (m : ℝ) ≤ Real.pi / 2 := by
        have hs2 : 2 * (s : ℝ) ≤ (m : ℝ) := by exact_mod_cast hs_half
        rw [div_le_div_iff₀ hm_r (by positivity : (0 : ℝ) < 2)]
        nlinarith
      have hmono : Real.sin (Real.pi / (m : ℝ)) ≤ Real.sin (Real.pi * (s : ℝ) / (m : ℝ)) :=
        Real.sin_le_sin_of_le_of_le_pi_div_two
          (le_trans (by linarith) hpi_div_pos.le) h2 h1
      nlinarith
  have hsin_sq_final : Real.sin (Real.pi / (m : ℝ)) ^ 2 ≤ Real.sin (Real.pi * (Δ : ℝ) / (m : ℝ)) ^ 2 := by
    rwa [hsin_sq_eq]
  have hcos_id : ∀ x : ℝ, Real.cos (2 * x) = 1 - 2 * Real.sin x ^ 2 := by
    intro x
    rw [Real.cos_two_mul, Real.cos_sq']
    ring
  have hcos_Δ : Real.cos (2 * Real.pi * (Δ : ℝ) / (m : ℝ)) =
      1 - 2 * Real.sin (Real.pi * (Δ : ℝ) / (m : ℝ)) ^ 2 := by
    have : 2 * Real.pi * (Δ : ℝ) / (m : ℝ) = 2 * (Real.pi * (Δ : ℝ) / (m : ℝ)) := by ring
    rw [this, hcos_id]
  have hcos_m : Real.cos (2 * Real.pi / (m : ℝ)) = 1 - 2 * Real.sin (Real.pi / (m : ℝ)) ^ 2 := by
    have : 2 * Real.pi / (m : ℝ) = 2 * (Real.pi / (m : ℝ)) := by ring
    rw [this, hcos_id]
  refine ⟨hsin_min_sq_pos, hsin_sq_final, ?_, ?_⟩
  · linarith
  · linarith

/-- Mean multi-scale phase coherence across `L` scales. -/
def meanCoh {L : ℕ} (m : Fin L → ℕ) (Δ : ℤ) : ℝ :=
  (∑ l : Fin L, Real.cos (2 * Real.pi * (Δ : ℝ) / (m l : ℝ))) / (L : ℝ)

/-- Nonnegative product multi-scale phase coherence across `L` scales. -/
def prodCoh {L : ℕ} (m : Fin L → ℕ) (Δ : ℤ) : ℝ :=
  ∏ l : Fin L, (1 + Real.cos (2 * Real.pi * (Δ : ℝ) / (m l : ℝ))) / 2

/-- Pairwise coprime integers divide `Δ` individually iff their product divides `Δ`. -/
private lemma forall_dvd_iff_prod_dvd {L : ℕ} {m : Fin L → ℕ}
    (hcop : Pairwise (Nat.Coprime on m)) (Δ : ℤ) :
    (∀ l : Fin L, ((m l : ℕ) : ℤ) ∣ Δ) ↔ (((∏ l : Fin L, m l : ℕ) : ℤ) ∣ Δ) := by
  constructor
  · intro hall
    have hprod_int : (∏ l : Fin L, (m l : ℤ)) ∣ Δ := by
      refine Finset.prod_dvd_of_coprime ?_ (fun l _ => hall l)
      intro i _ j _ hij
      exact Nat.Coprime.isCoprime (hcop hij)
    simpa [Nat.cast_prod] using hprod_int
  · intro hprod l
    have hdvd_l : m l ∣ ∏ j : Fin L, m j :=
      Finset.dvd_prod_of_mem m (Finset.mem_univ l)
    exact dvd_trans (Int.ofNat_dvd.mpr hdvd_l) hprod

/-- Monotonicity of `sin²(π / m)` in `m ≥ 2`. -/
private lemma sin_sq_pi_div_antitone {m m_max : ℕ} (hm : 2 ≤ m) (hle : m ≤ m_max) :
    0 < Real.sin (Real.pi / (m_max : ℝ)) ^ 2 ∧
    Real.sin (Real.pi / (m_max : ℝ)) ^ 2 ≤ Real.sin (Real.pi / (m : ℝ)) ^ 2 := by
  have hm_pos : (0 : ℝ) < (m : ℝ) := by exact_mod_cast (by omega : 0 < m)
  have hmax_pos : (0 : ℝ) < (m_max : ℝ) := by exact_mod_cast (by omega : 0 < m_max)
  have h1 : Real.pi / (m_max : ℝ) ≤ Real.pi / (m : ℝ) :=
    div_le_div_of_nonneg_left Real.pi_pos.le hm_pos (by exact_mod_cast hle)
  have h2 : Real.pi / (m : ℝ) ≤ Real.pi / 2 :=
    div_le_div_of_nonneg_left Real.pi_pos.le (by positivity) (by exact_mod_cast hm)
  have hpos_max : 0 < Real.sin (Real.pi / (m_max : ℝ)) :=
    Real.sin_pos_of_pos_of_lt_pi (div_pos Real.pi_pos hmax_pos)
      (lt_of_le_of_lt (le_trans h1 h2) (half_lt_self Real.pi_pos))
  have hmono : Real.sin (Real.pi / (m_max : ℝ)) ≤ Real.sin (Real.pi / (m : ℝ)) :=
    Real.sin_le_sin_of_le_of_le_pi_div_two
      (le_trans (by linarith [Real.pi_pos]) (div_pos Real.pi_pos hmax_pos).le) h2 h1
  exact ⟨sq_pos_of_pos hpos_max, by nlinarith⟩

/-- Exact Multi-Scale Phase-Closure Uniqueness and Strict False-Hypothesis Separation Gap. -/
theorem multiscale_phase_closure_iff_prod_dvd
    {L : ℕ} (hL : 0 < L) {m : Fin L → ℕ}
    (hm : ∀ l, 2 ≤ m l) (hcop : Pairwise (Nat.Coprime on m))
    {m_max : ℕ} (hm_max : ∀ l, m l ≤ m_max) (Δ : ℤ) :
    (-1 ≤ meanCoh m Δ ∧ meanCoh m Δ ≤ 1 ∧ 0 ≤ prodCoh m Δ ∧ prodCoh m Δ ≤ 1) ∧
    (meanCoh m Δ = 1 ↔ (((∏ l : Fin L, m l : ℕ) : ℤ) ∣ Δ)) ∧
    (prodCoh m Δ = 1 ↔ (((∏ l : Fin L, m l : ℕ) : ℤ) ∣ Δ)) ∧
    (¬ (((∏ l : Fin L, m l : ℕ) : ℤ) ∣ Δ) →
      meanCoh m Δ ≤ 1 - (1 - Real.cos (2 * Real.pi / (m_max : ℝ))) / (L : ℝ) ∧
      meanCoh m Δ < 1 ∧
      prodCoh m Δ ≤ 1 - Real.sin (Real.pi / (m_max : ℝ)) ^ 2 ∧
      prodCoh m Δ < 1) := by
  have hL_r : (0 : ℝ) < (L : ℝ) := Nat.cast_pos.mpr hL
  have hL_ne : (L : ℝ) ≠ 0 := hL_r.ne'
  have hl0 : Fin L := ⟨0, hL⟩
  have hm_max_ge2 : 2 ≤ m_max := le_trans (hm hl0) (hm_max hl0)
  have hcos_bounds : ∀ l, -1 ≤ Real.cos (2 * Real.pi * (Δ : ℝ) / (m l : ℝ)) ∧
      Real.cos (2 * Real.pi * (Δ : ℝ) / (m l : ℝ)) ≤ 1 := fun l =>
    ⟨Real.neg_one_le_cos _, Real.cos_le_one _⟩
  have hmean_ge : -1 ≤ meanCoh m Δ := by
    unfold meanCoh
    rw [le_div_iff₀ hL_r]
    have hsum : (∑ _l : Fin L, (-1 : ℝ)) ≤ ∑ l : Fin L, Real.cos (2 * Real.pi * (Δ : ℝ) / (m l : ℝ)) :=
      Finset.sum_le_sum fun l _ => (hcos_bounds l).1
    simpa [Finset.sum_const, Finset.card_univ, Fintype.card_fin] using hsum
  have hmean_le : meanCoh m Δ ≤ 1 := by
    unfold meanCoh
    rw [div_le_iff₀ hL_r]
    have hsum : (∑ l : Fin L, Real.cos (2 * Real.pi * (Δ : ℝ) / (m l : ℝ))) ≤ ∑ _l : Fin L, (1 : ℝ) :=
      Finset.sum_le_sum fun l _ => (hcos_bounds l).2
    simpa [Finset.sum_const, Finset.card_univ, Fintype.card_fin] using hsum
  have hfac_bounds : ∀ l, 0 ≤ (1 + Real.cos (2 * Real.pi * (Δ : ℝ) / (m l : ℝ))) / 2 ∧
      (1 + Real.cos (2 * Real.pi * (Δ : ℝ) / (m l : ℝ))) / 2 ≤ 1 := fun l =>
    ⟨by linarith [(hcos_bounds l).1], by linarith [(hcos_bounds l).2]⟩
  have hprod_ge : 0 ≤ prodCoh m Δ :=
    Finset.prod_nonneg fun l _ => (hfac_bounds l).1
  have hprod_le : prodCoh m Δ ≤ 1 :=
    Finset.prod_le_one (fun l _ => (hfac_bounds l).1) (fun l _ => (hfac_bounds l).2)
  -- Helper: cos(2π Δ / m_l) = 1 iff m_l ∣ Δ
  have hcos_one_iff : ∀ l, Real.cos (2 * Real.pi * (Δ : ℝ) / (m l : ℝ)) = 1 ↔ ((m l : ℕ) : ℤ) ∣ Δ := by
    intro l
    constructor
    · intro h1
      by_contra hndvd
      have hsep := sin_sq_pi_div_lower_bound_of_not_dvd (hm l) hndvd
      linarith [hsep.2.2.1, hsep.2.2.2]
    · rintro ⟨q, hq⟩
      have hml_ne : (m l : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (by have := hm l; omega)
      have hcast : (Δ : ℝ) = (m l : ℝ) * (q : ℝ) := by exact_mod_cast hq
      have harg : 2 * Real.pi * (Δ : ℝ) / (m l : ℝ) = (q : ℝ) * (2 * Real.pi) := by
        rw [hcast]
        field_simp [hml_ne]
      rw [harg]
      exact Real.cos_int_mul_two_pi q
  -- False-hypothesis separation gap
  have hgap : ¬ (((∏ l : Fin L, m l : ℕ) : ℤ) ∣ Δ) →
      meanCoh m Δ ≤ 1 - (1 - Real.cos (2 * Real.pi / (m_max : ℝ))) / (L : ℝ) ∧
      meanCoh m Δ < 1 ∧
      prodCoh m Δ ≤ 1 - Real.sin (Real.pi / (m_max : ℝ)) ^ 2 ∧
      prodCoh m Δ < 1 := by
    intro hndvd_prod
    have hex : ∃ l₀ : Fin L, ¬ (((m l₀ : ℕ) : ℤ) ∣ Δ) := by
      by_contra hall
      push Not at hall
      exact hndvd_prod ((forall_dvd_iff_prod_dvd hcop Δ).mp hall)
    rcases hex with ⟨l₀, hl₀⟩
    have hsep := sin_sq_pi_div_lower_bound_of_not_dvd (hm l₀) hl₀
    have hanti := sin_sq_pi_div_antitone (hm l₀) (hm_max l₀)
    have hcos_id : ∀ x : ℝ, Real.cos (2 * x) = 1 - 2 * Real.sin x ^ 2 := by
      intro x; rw [Real.cos_two_mul, Real.cos_sq']; ring
    have hcos_max_ge : Real.cos (2 * Real.pi / (m l₀ : ℝ)) ≤ Real.cos (2 * Real.pi / (m_max : ℝ)) := by
      have h1 : Real.cos (2 * Real.pi / (m l₀ : ℝ)) = 1 - 2 * Real.sin (Real.pi / (m l₀ : ℝ)) ^ 2 := by
        have : 2 * Real.pi / (m l₀ : ℝ) = 2 * (Real.pi / (m l₀ : ℝ)) := by ring
        rw [this, hcos_id]
      have h2 : Real.cos (2 * Real.pi / (m_max : ℝ)) = 1 - 2 * Real.sin (Real.pi / (m_max : ℝ)) ^ 2 := by
        have : 2 * Real.pi / (m_max : ℝ) = 2 * (Real.pi / (m_max : ℝ)) := by ring
        rw [this, hcos_id]
      linarith [hanti.2]
    have hcos_max_lt1 : Real.cos (2 * Real.pi / (m_max : ℝ)) < 1 := by
      have h2 : Real.cos (2 * Real.pi / (m_max : ℝ)) = 1 - 2 * Real.sin (Real.pi / (m_max : ℝ)) ^ 2 := by
        have : 2 * Real.pi / (m_max : ℝ) = 2 * (Real.pi / (m_max : ℝ)) := by ring
        rw [this, hcos_id]
      linarith [hanti.1]
    have hcos_l₀_le : Real.cos (2 * Real.pi * (Δ : ℝ) / (m l₀ : ℝ)) ≤ Real.cos (2 * Real.pi / (m_max : ℝ)) :=
      le_trans hsep.2.2.1 hcos_max_ge
    -- Mean bound
    have hmean_gap : meanCoh m Δ ≤ 1 - (1 - Real.cos (2 * Real.pi / (m_max : ℝ))) / (L : ℝ) := by
      unfold meanCoh
      have hsum_split : (∑ l : Fin L, Real.cos (2 * Real.pi * (Δ : ℝ) / (m l : ℝ))) =
          Real.cos (2 * Real.pi * (Δ : ℝ) / (m l₀ : ℝ)) +
          ∑ l ∈ Finset.univ.erase l₀, Real.cos (2 * Real.pi * (Δ : ℝ) / (m l : ℝ)) :=
        (Finset.add_sum_erase _ _ (Finset.mem_univ l₀)).symm
      have herase_le : (∑ l ∈ Finset.univ.erase l₀, Real.cos (2 * Real.pi * (Δ : ℝ) / (m l : ℝ))) ≤
          ((L : ℝ) - 1) := by
        have h1 : (∑ l ∈ Finset.univ.erase l₀, Real.cos (2 * Real.pi * (Δ : ℝ) / (m l : ℝ))) ≤
            ∑ _l ∈ Finset.univ.erase l₀, (1 : ℝ) :=
          Finset.sum_le_sum fun l _ => (hcos_bounds l).2
        have hcard : (Finset.univ.erase l₀).card = L - 1 := by
          simp [Finset.card_erase_of_mem (Finset.mem_univ l₀)]
        rw [Finset.sum_const, hcard, nsmul_eq_mul, mul_one] at h1
        have hcast : ((L - 1 : ℕ) : ℝ) = (L : ℝ) - 1 := by
          rw [Nat.cast_sub (by omega : 1 ≤ L), Nat.cast_one]
        linarith
      have hsum_le : (∑ l : Fin L, Real.cos (2 * Real.pi * (Δ : ℝ) / (m l : ℝ))) ≤
          (L : ℝ) - (1 - Real.cos (2 * Real.pi / (m_max : ℝ))) := by
        linarith
      rw [div_le_iff₀ hL_r]
      have hsub : (1 - (1 - Real.cos (2 * Real.pi / (m_max : ℝ))) / (L : ℝ)) * (L : ℝ) =
          (L : ℝ) - (1 - Real.cos (2 * Real.pi / (m_max : ℝ))) := by
        field_simp [hL_ne]
      linarith
    have hmean_lt1 : meanCoh m Δ < 1 := by
      have hpos : 0 < (1 - Real.cos (2 * Real.pi / (m_max : ℝ))) / (L : ℝ) :=
        div_pos (by linarith) hL_r
      linarith
    -- Product bound
    have hprod_gap : prodCoh m Δ ≤ 1 - Real.sin (Real.pi / (m_max : ℝ)) ^ 2 := by
      unfold prodCoh
      rw [← Finset.mul_prod_erase _ _ (Finset.mem_univ l₀)]
      have her_le : (∏ l ∈ Finset.univ.erase l₀,
          (1 + Real.cos (2 * Real.pi * (Δ : ℝ) / (m l : ℝ))) / 2) ≤ 1 :=
        Finset.prod_le_one (fun l _ => (hfac_bounds l).1) (fun l _ => (hfac_bounds l).2)
      have hl₀_le : (1 + Real.cos (2 * Real.pi * (Δ : ℝ) / (m l₀ : ℝ))) / 2 ≤
          1 - Real.sin (Real.pi / (m_max : ℝ)) ^ 2 := by
        have h2 : Real.cos (2 * Real.pi / (m_max : ℝ)) = 1 - 2 * Real.sin (Real.pi / (m_max : ℝ)) ^ 2 := by
          have : 2 * Real.pi / (m_max : ℝ) = 2 * (Real.pi / (m_max : ℝ)) := by ring
          rw [this, hcos_id]
        linarith
      have hmul_le : ((1 + Real.cos (2 * Real.pi * (Δ : ℝ) / (m l₀ : ℝ))) / 2) *
          (∏ l ∈ Finset.univ.erase l₀, (1 + Real.cos (2 * Real.pi * (Δ : ℝ) / (m l : ℝ))) / 2) ≤
          ((1 + Real.cos (2 * Real.pi * (Δ : ℝ) / (m l₀ : ℝ))) / 2) * 1 :=
        mul_le_mul_of_nonneg_left her_le (hfac_bounds l₀).1
      linarith
    have hprod_lt1 : prodCoh m Δ < 1 := by linarith [hanti.1]
    exact ⟨hmean_gap, hmean_lt1, hprod_gap, hprod_lt1⟩
  -- Equivalences
  have hmean_iff : meanCoh m Δ = 1 ↔ (((∏ l : Fin L, m l : ℕ) : ℤ) ∣ Δ) := by
    constructor
    · intro h1
      by_contra hndvd
      linarith [(hgap hndvd).2.1]
    · intro hdvd
      have hall := (forall_dvd_iff_prod_dvd hcop Δ).mpr hdvd
      unfold meanCoh
      have hsum : (∑ l : Fin L, Real.cos (2 * Real.pi * (Δ : ℝ) / (m l : ℝ))) = (L : ℝ) := by
        have : (∑ l : Fin L, Real.cos (2 * Real.pi * (Δ : ℝ) / (m l : ℝ))) = ∑ _l : Fin L, (1 : ℝ) :=
          Finset.sum_congr rfl fun l _ => (hcos_one_iff l).mpr (hall l)
        simpa [Finset.sum_const, Finset.card_univ, Fintype.card_fin] using this
      rw [hsum, div_self hL_ne]
  have hprod_iff : prodCoh m Δ = 1 ↔ (((∏ l : Fin L, m l : ℕ) : ℤ) ∣ Δ) := by
    constructor
    · intro h1
      by_contra hndvd
      linarith [(hgap hndvd).2.2.2]
    · intro hdvd
      have hall := (forall_dvd_iff_prod_dvd hcop Δ).mpr hdvd
      unfold prodCoh
      refine Finset.prod_eq_one fun l _ => ?_
      rw [(hcos_one_iff l).mpr (hall l)]
      norm_num
  exact ⟨⟨hmean_ge, hmean_le, hprod_ge, hprod_le⟩, hmean_iff, hprod_iff, hgap⟩

/-! ## Section 2: High-Finesse Airy Multi-Scale Sharpening & Living `CliffordCLR` Exponential Extinction -/

/-- Nonnegative Fabry–Pérot Airy transmittance `T_γ(θ) ∈ (0, 1]`. -/
def airyTrans (γ θ : ℝ) : ℝ :=
  (1 - γ) ^ 2 / ((1 - γ) ^ 2 + 4 * γ * Real.sin (θ / 2) ^ 2)

/-- Multi-scale Airy product coherence across `L` scales. -/
def airyMultiCoh {L : ℕ} (γ : ℝ) (m : Fin L → ℕ) (Δ : ℤ) : ℝ :=
  ∏ l : Fin L, airyTrans γ (2 * Real.pi * (Δ : ℝ) / (m l : ℝ))

/-- Basic positivity, upper bound, and integer-harmonic unit peak of `airyTrans`. -/
private lemma airyTrans_bounds {γ : ℝ} (hγ0 : 0 < γ) (hγ1 : γ < 1) (θ : ℝ) :
    0 < airyTrans γ θ ∧ airyTrans γ θ ≤ 1 := by
  unfold airyTrans
  have hnum : 0 < (1 - γ) ^ 2 := sq_pos_of_pos (by linarith)
  have hadd : 0 ≤ 4 * γ * Real.sin (θ / 2) ^ 2 := by positivity
  have hden : 0 < (1 - γ) ^ 2 + 4 * γ * Real.sin (θ / 2) ^ 2 := by linarith
  exact ⟨div_pos hnum hden, (div_le_one hden).mpr (by linarith)⟩

/-- High-Finesse Airy Multi-Scale Product Closure and Single-Scale Failure Bound:
even a hypothesis that fools `L - 1` out of `L` scales is bounded by the single-scale Airy
sidelobe `(1 - γ)² / ((1 - γ)² + 4 γ sin²(π / m_max))`. -/
theorem airy_multiscale_product_closure_and_single_failure_bound
    {L : ℕ} (hL : 0 < L) {γ : ℝ} (hγ0 : 0 < γ) (hγ1 : γ < 1)
    {m : Fin L → ℕ} (hm : ∀ l, 2 ≤ m l) (hcop : Pairwise (Nat.Coprime on m))
    {m_max : ℕ} (hm_max : ∀ l, m l ≤ m_max) (Δ : ℤ) :
    (0 < airyMultiCoh γ m Δ ∧ airyMultiCoh γ m Δ ≤ 1) ∧
    (airyMultiCoh γ m Δ = 1 ↔ (((∏ l : Fin L, m l : ℕ) : ℤ) ∣ Δ)) ∧
    (¬ (((∏ l : Fin L, m l : ℕ) : ℤ) ∣ Δ) →
      airyMultiCoh γ m Δ ≤
        (1 - γ) ^ 2 / ((1 - γ) ^ 2 + 4 * γ * Real.sin (Real.pi / (m_max : ℝ)) ^ 2)) := by
  have hfac_pos : ∀ l, 0 < airyTrans γ (2 * Real.pi * (Δ : ℝ) / (m l : ℝ)) :=
    fun l => (airyTrans_bounds hγ0 hγ1 _).1
  have hfac_le1 : ∀ l, airyTrans γ (2 * Real.pi * (Δ : ℝ) / (m l : ℝ)) ≤ 1 :=
    fun l => (airyTrans_bounds hγ0 hγ1 _).2
  have hprod_pos : 0 < airyMultiCoh γ m Δ :=
    Finset.prod_pos fun l _ => hfac_pos l
  have hprod_le1 : airyMultiCoh γ m Δ ≤ 1 :=
    Finset.prod_le_one (fun l _ => (hfac_pos l).le) (fun l _ => hfac_le1 l)
  have hbound : ¬ (((∏ l : Fin L, m l : ℕ) : ℤ) ∣ Δ) →
      airyMultiCoh γ m Δ ≤
        (1 - γ) ^ 2 / ((1 - γ) ^ 2 + 4 * γ * Real.sin (Real.pi / (m_max : ℝ)) ^ 2) := by
    intro hndvd_prod
    have hex : ∃ l₀ : Fin L, ¬ (((m l₀ : ℕ) : ℤ) ∣ Δ) := by
      by_contra hall; push Not at hall
      exact hndvd_prod ((forall_dvd_iff_prod_dvd hcop Δ).mp hall)
    rcases hex with ⟨l₀, hl₀⟩
    have hsep := sin_sq_pi_div_lower_bound_of_not_dvd (hm l₀) hl₀
    have hanti := sin_sq_pi_div_antitone (hm l₀) (hm_max l₀)
    have hsin_le : Real.sin (Real.pi / (m_max : ℝ)) ^ 2 ≤
        Real.sin ((2 * Real.pi * (Δ : ℝ) / (m l₀ : ℝ)) / 2) ^ 2 := by
      have harg : (2 * Real.pi * (Δ : ℝ) / (m l₀ : ℝ)) / 2 = Real.pi * (Δ : ℝ) / (m l₀ : ℝ) := by ring
      rw [harg]
      exact le_trans hanti.2 hsep.2.1
    have hnum_pos : 0 < (1 - γ) ^ 2 := sq_pos_of_pos (by linarith)
    have hden_max_pos : 0 < (1 - γ) ^ 2 + 4 * γ * Real.sin (Real.pi / (m_max : ℝ)) ^ 2 := by positivity
    have hden_le : (1 - γ) ^ 2 + 4 * γ * Real.sin (Real.pi / (m_max : ℝ)) ^ 2 ≤
        (1 - γ) ^ 2 + 4 * γ * Real.sin ((2 * Real.pi * (Δ : ℝ) / (m l₀ : ℝ)) / 2) ^ 2 := by
      nlinarith
    have hl₀_le : airyTrans γ (2 * Real.pi * (Δ : ℝ) / (m l₀ : ℝ)) ≤
        (1 - γ) ^ 2 / ((1 - γ) ^ 2 + 4 * γ * Real.sin (Real.pi / (m_max : ℝ)) ^ 2) := by
      unfold airyTrans
      exact div_le_div_of_nonneg_left hnum_pos.le hden_max_pos hden_le
    unfold airyMultiCoh
    rw [← Finset.mul_prod_erase _ _ (Finset.mem_univ l₀)]
    have her_le1 : (∏ l ∈ Finset.univ.erase l₀, airyTrans γ (2 * Real.pi * (Δ : ℝ) / (m l : ℝ))) ≤ 1 :=
      Finset.prod_le_one (fun l _ => (hfac_pos l).le) (fun l _ => hfac_le1 l)
    have hmul : airyTrans γ (2 * Real.pi * (Δ : ℝ) / (m l₀ : ℝ)) *
        (∏ l ∈ Finset.univ.erase l₀, airyTrans γ (2 * Real.pi * (Δ : ℝ) / (m l : ℝ))) ≤
        airyTrans γ (2 * Real.pi * (Δ : ℝ) / (m l₀ : ℝ)) * 1 :=
      mul_le_mul_of_nonneg_left her_le1 (hfac_pos l₀).le
    linarith
  have hiff : airyMultiCoh γ m Δ = 1 ↔ (((∏ l : Fin L, m l : ℕ) : ℤ) ∣ Δ) := by
    constructor
    · intro h1
      by_contra hndvd
      have hle := hbound hndvd
      have hl0 : Fin L := ⟨0, hL⟩
      have hanti := sin_sq_pi_div_antitone (hm hl0) (hm_max hl0)
      have hnum_pos : 0 < (1 - γ) ^ 2 := sq_pos_of_pos (by linarith)
      have hden_pos : 0 < (1 - γ) ^ 2 + 4 * γ * Real.sin (Real.pi / (m_max : ℝ)) ^ 2 := by positivity
      have hlt1 : (1 - γ) ^ 2 / ((1 - γ) ^ 2 + 4 * γ * Real.sin (Real.pi / (m_max : ℝ)) ^ 2) < 1 := by
        rw [div_lt_one hden_pos]
        nlinarith [hanti.1]
      linarith
    · intro hdvd
      have hall := (forall_dvd_iff_prod_dvd hcop Δ).mpr hdvd
      unfold airyMultiCoh
      refine Finset.prod_eq_one fun l _ => ?_
      rcases hall l with ⟨q, hq⟩
      have hml_ne : (m l : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (by have := hm l; omega)
      have hcast : (Δ : ℝ) = (m l : ℝ) * (q : ℝ) := by exact_mod_cast hq
      have harg : (2 * Real.pi * (Δ : ℝ) / (m l : ℝ)) / 2 = (q : ℝ) * Real.pi := by
        rw [hcast]; field_simp [hml_ne]
      unfold airyTrans
      rw [harg, Real.sin_int_mul_pi]
      have hnum_ne : (1 - γ) ^ 2 ≠ 0 := (sq_pos_of_pos (by linarith)).ne'
      simp [hnum_ne]
  exact ⟨⟨hprod_pos, hprod_le1⟩, hiff, hbound⟩

/-- Living `CliffordCLR` Exponential Extinction Ceiling and Multi-Scale Pre-Sweep Starvation:
1. For ANY real coherence `c < 4 / r`, every positive living bond trajectory obeying
   `K̇ = clrDrift η r c K` decays exponentially at rate at least `λ = η * (2 / r - max c 0 / 2) > 0`:
   `K(t) ≤ K(0) exp(-λ t)` for all `t ≥ 0`.
2. Whenever Airy finesse `γ ∈ (0, 1)` satisfies `(r - 4)(1 - γ)² < 16 γ sin²(π / m_max)`,
   every wrong multi-scale hypothesis satisfies `airyMultiCoh < 4 / r` and `clrDrift < 0` for
   all `K > 0`, while the unique true multi-scale closure has `airyMultiCoh = 1 > 4 / r` and
   ignites (`clrDrift > 0` for all `K > 0` with `2 K / r < R₀(K)`). -/
theorem living_clr_exponential_extinction_and_multiscale_starvation :
    (∀ (η r c : ℝ) (K : ℝ → ℝ),
      0 < η → 0 < r → c < 4 / r →
      (∀ t : ℝ, 0 ≤ t → 0 < K t ∧ HasDerivAt K (clrDrift η r c (K t)) t) →
      let lam : ℝ := η * (2 / r - max c 0 / 2)
      0 < lam ∧
      (∀ t : ℝ, 0 ≤ t → clrDrift η r c (K t) < 0) ∧
      (∀ t : ℝ, 0 ≤ t → K t ≤ K 0 * Real.exp (-lam * t))) ∧
    (∀ {L : ℕ}, 0 < L → ∀ {γ η r : ℝ}
      {m : Fin L → ℕ}, (∀ l, 2 ≤ m l) → Pairwise (Nat.Coprime on m) →
      ∀ {m_max : ℕ}, (∀ l, m l ≤ m_max) →
      0 < γ → γ < 1 → 0 < η → 4 < r →
      (r - 4) * (1 - γ) ^ 2 < 16 * γ * Real.sin (Real.pi / (m_max : ℝ)) ^ 2 →
      (∀ Δ : ℤ, (((∏ l : Fin L, m l : ℕ) : ℤ) ∣ Δ) →
        airyMultiCoh γ m Δ = 1 ∧ 4 / r < airyMultiCoh γ m Δ ∧
        (∀ K : ℝ, 0 < K → 2 * K / r < Foundation.Bessel.R0 K →
          0 < clrDrift η r (airyMultiCoh γ m Δ) K)) ∧
      (∀ Δ : ℤ, ¬ (((∏ l : Fin L, m l : ℕ) : ℤ) ∣ Δ) →
        airyMultiCoh γ m Δ < 4 / r ∧
        (∀ K : ℝ, 0 < K → clrDrift η r (airyMultiCoh γ m Δ) K < 0))) := by
  refine ⟨?_, ?_⟩
  · -- Part 1: Explicit exponential decay ceiling under Foundation.Rung0.CLR.clrDrift
    intro η r c K hη hr hc hK lam
    have hmax_lt : max c 0 < 4 / r := max_lt hc (div_pos (by norm_num) hr)
    have hlam_pos : 0 < lam := by
      dsimp only [lam]
      apply mul_pos hη
      have h4r : 4 / r = 2 * (2 / r) := by ring
      linarith
    have hdrift_le : ∀ t : ℝ, 0 ≤ t → clrDrift η r c (K t) ≤ -lam * K t := by
      intro t ht
      have hKt := (hK t ht).1
      have hR0_pos : 0 < Foundation.Bessel.R0 (K t) := R0_pos_of_pos (K t) hKt
      have hR0_half : Foundation.Bessel.R0 (K t) < K t / 2 := R0_lt_half hKt
      have hcR0 : c * Foundation.Bessel.R0 (K t) ≤ max c 0 * (K t / 2) := by
        by_cases hc0 : 0 ≤ c
        · rw [max_eq_left hc0]
          exact mul_le_mul_of_nonneg_left hR0_half.le hc0
        · rw [max_eq_right (le_of_not_ge hc0), zero_mul]
          exact mul_nonpos_of_nonpos_of_nonneg (le_of_not_ge hc0) hR0_pos.le
      unfold clrDrift
      dsimp only [lam]
      have h2K : 2 * K t / r = (2 / r) * K t := by ring
      have hmc : max c 0 * (K t / 2) = (max c 0 / 2) * K t := by ring
      have hstep : c * Foundation.Bessel.R0 (K t) - 2 * K t / r ≤
          -(2 / r - max c 0 / 2) * K t := by
        linarith
      nlinarith
    have hdrift_neg : ∀ t : ℝ, 0 ≤ t → clrDrift η r c (K t) < 0 := by
      intro t ht
      have hKt := (hK t ht).1
      have hle := hdrift_le t ht
      nlinarith
    -- Define g(t) = K(t) * exp(lam * t) and prove g'(t) ≤ 0 on [0, ∞)
    let g : ℝ → ℝ := fun t => K t * Real.exp (lam * t)
    have hg_deriv : ∀ t : ℝ, 0 ≤ t →
        HasDerivAt g ((clrDrift η r c (K t) + lam * K t) * Real.exp (lam * t)) t := by
      intro t ht
      have h1 := (hK t ht).2
      have h2 : HasDerivAt (fun s => Real.exp (lam * s)) (Real.exp (lam * t) * lam) t := by
        have hlin : HasDerivAt (fun s => lam * s) lam t := by
          simpa using (hasDerivAt_id t).const_mul lam
        simpa [mul_comm] using hlin.exp
      have hmul := h1.mul h2
      convert hmul using 1
      ring
    have hg_anti : AntitoneOn g (Set.Ici 0) := by
      apply antitoneOn_of_deriv_nonpos (convex_Ici 0)
      · exact fun t ht => (hg_deriv t ht).continuousAt.continuousWithinAt
      · exact fun t ht => (hg_deriv t (le_of_lt (by simpa [interior_Ici] using ht))).differentiableAt.differentiableWithinAt
      · intro t ht
        have ht0 : 0 ≤ t := le_of_lt (by simpa [interior_Ici] using ht)
        rw [(hg_deriv t ht0).deriv]
        have hnonpos : clrDrift η r c (K t) + lam * K t ≤ 0 := by linarith [hdrift_le t ht0]
        exact mul_nonpos_of_nonpos_of_nonneg hnonpos (Real.exp_pos _).le
    refine ⟨hlam_pos, hdrift_neg, ?_⟩
    intro t ht
    have hgle : g t ≤ g 0 := hg_anti Set.self_mem_Ici ht ht
    dsimp only [g] at hgle
    simp only [mul_zero, Real.exp_zero, mul_one] at hgle
    have hmul := mul_le_mul_of_nonneg_right hgle (Real.exp_pos (-lam * t)).le
    have hexp_cancel : K t * Real.exp (lam * t) * Real.exp (-lam * t) = K t := by
      rw [mul_assoc, ← Real.exp_add]
      have : lam * t + -lam * t = 0 := by ring
      rw [this, Real.exp_zero, mul_one]
    linarith
  · -- Part 2: Multi-scale Airy + CliffordCLR starvation vs unique true ignition
    intro L hL γ η r m hm hcop m_max hm_max hγ0 hγ1 hη hr hsharp
    have hr_pos : 0 < r := by linarith
    refine ⟨?_, ?_⟩
    · intro Δ hdvd
      have h1 := (airy_multiscale_product_closure_and_single_failure_bound hL hγ0 hγ1 hm hcop hm_max Δ).2.1.mpr hdvd
      refine ⟨h1, ?_, ?_⟩
      · rw [h1]
        exact (div_lt_one hr_pos).mpr hr
      · intro K _hK hR0_gt
        rw [h1]
        unfold clrDrift
        rw [one_mul]
        exact mul_pos hη (by linarith)
    · intro Δ hndvd
      have hle := (airy_multiscale_product_closure_and_single_failure_bound hL hγ0 hγ1 hm hcop hm_max Δ).2.2 hndvd
      have hden_pos : 0 < (1 - γ) ^ 2 + 4 * γ * Real.sin (Real.pi / (m_max : ℝ)) ^ 2 := by positivity
      have hlt_4r : (1 - γ) ^ 2 / ((1 - γ) ^ 2 + 4 * γ * Real.sin (Real.pi / (m_max : ℝ)) ^ 2) < 4 / r := by
        rw [div_lt_div_iff₀ hden_pos hr_pos]
        linarith
      have hcoh_lt : airyMultiCoh γ m Δ < 4 / r := lt_of_le_of_lt hle hlt_4r
      refine ⟨hcoh_lt, ?_⟩
      intro K hK
      have hR0_pos : 0 < Foundation.Bessel.R0 K := R0_pos_of_pos K hK
      have hR0_half : Foundation.Bessel.R0 K < K / 2 := R0_lt_half hK
      have h1 : airyMultiCoh γ m Δ * Foundation.Bessel.R0 K < (4 / r) * Foundation.Bessel.R0 K :=
        mul_lt_mul_of_pos_right hcoh_lt hR0_pos
      have h2 : (4 / r) * Foundation.Bessel.R0 K < (4 / r) * (K / 2) :=
        mul_lt_mul_of_pos_left hR0_half (by positivity)
      have h3 : (4 / r) * (K / 2) = 2 * K / r := by ring
      unfold clrDrift
      exact mul_neg_of_pos_of_neg hη (by linarith)

/-! ## Section 3: Exponential Factorized Compression & Maxwell Multi-Scale Block-Locking Bridge -/

/-- Exact Zero-Sweep Factorized CRT Bijection, Exponential Capacity Compression (`b^L ≤ ∏ m_l`
vs additive budget `∑ m_l ≤ L * B`), and Concrete 10-Prime Witness (`129` oscillators uniquely
indexing `6,469,693,230` states). -/
theorem factorized_multiscale_crt_compression_and_witness :
    (∀ {L : ℕ} {m : Fin L → ℕ} (hcop : Pairwise (Nat.Coprime on m)),
      Function.Bijective (ZMod.prodEquivPi m hcop) ∧
      (∀ x y : Fin (∏ l : Fin L, m l),
        (∀ l : Fin L, x.val % m l = y.val % m l) ↔ x = y)) ∧
    (∀ {L b B : ℕ} {m : Fin L → ℕ},
      (∀ l, b ≤ m l) → (∀ l, m l ≤ B) →
      b ^ L ≤ (∏ l : Fin L, m l) ∧ (∑ l : Fin L, m l) ≤ L * B) ∧
    (∀ {L : ℕ}, 2 ≤ L → ∀ {m : Fin L → ℕ}, (∀ l, 3 ≤ m l) →
      (∑ l : Fin L, m l) < (∏ l : Fin L, m l)) ∧
    (let primes10 : Fin 10 → ℕ := ![2, 3, 5, 7, 11, 13, 17, 19, 23, 29]
     (∑ l : Fin 10, primes10 l) = 129 ∧
     (∏ l : Fin 10, primes10 l) = 6469693230 ∧
     50000000 * (∑ l : Fin 10, primes10 l) < (∏ l : Fin 10, primes10 l)) := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · -- Part 1: Exact CRT bijection & per-scale uniqueness on Fin (∏ m_l)
    intro L m hcop
    refine ⟨(ZMod.prodEquivPi m hcop).bijective, ?_⟩
    intro x y
    constructor
    · intro hmod
      have hdvd_each : ∀ l : Fin L, ((m l : ℕ) : ℤ) ∣ ((x.val : ℤ) - (y.val : ℤ)) := by
        intro l
        have h1 : (x.val : ℤ) % (m l : ℤ) = (y.val : ℤ) % (m l : ℤ) := by
          exact_mod_cast hmod l
        have hx_div := Int.mul_ediv_add_emod (x.val : ℤ) (m l : ℤ)
        have hy_div := Int.mul_ediv_add_emod (y.val : ℤ) (m l : ℤ)
        exact ⟨(x.val : ℤ) / (m l : ℤ) - (y.val : ℤ) / (m l : ℤ), by linarith⟩
      have hdvd_prod : (((∏ l : Fin L, m l : ℕ) : ℤ) ∣ ((x.val : ℤ) - (y.val : ℤ))) :=
        (forall_dvd_iff_prod_dvd hcop _).mp hdvd_each
      rcases hdvd_prod with ⟨k, hk⟩
      have hx : (x.val : ℤ) < ((∏ l : Fin L, m l : ℕ) : ℤ) := Int.ofNat_lt.mpr x.isLt
      have hy : (y.val : ℤ) < ((∏ l : Fin L, m l : ℕ) : ℤ) := Int.ofNat_lt.mpr y.isLt
      have hM_pos : (0 : ℤ) < ((∏ l : Fin L, m l : ℕ) : ℤ) := by omega
      have hk0 : k = 0 := by
        by_contra hkne
        rcases lt_or_gt_of_ne hkne with hkneg | hkpos
        · have : k ≤ -1 := by omega
          nlinarith
        · have : 1 ≤ k := by omega
          nlinarith
      have hval : x.val = y.val := by rw [hk0, mul_zero] at hk; omega
      exact Fin.ext hval
    · intro hxy l
      rw [hxy]
  · -- Part 2: Exponential capacity vs additive oscillator count
    intro L b B m hb hB
    constructor
    · calc b ^ L = ∏ _l : Fin L, b := by simp
        _ ≤ ∏ l : Fin L, m l := Finset.prod_le_prod' fun l _ => hb l
    · calc ∑ l : Fin L, m l ≤ ∑ _l : Fin L, B := Finset.sum_le_sum fun l _ => hB l
        _ = L * B := by simp
  · -- Part 3: Strict additive < multiplicative separation for L ≥ 2, m_l ≥ 3
    intro L hL
    induction L with
    | zero => omega
    | succ n ih =>
      intro m hm
      by_cases hn : n = 1
      · subst hn
        have h0 : 3 ≤ m 0 := hm 0
        have h1 : 3 ≤ m 1 := hm 1
        rw [Fin.sum_univ_two, Fin.prod_univ_two]
        nlinarith
      · have hn2 : 2 ≤ n := by omega
        let m' : Fin n → ℕ := fun i => m i.castSucc
        have hm' : ∀ i, 3 ≤ m' i := fun i => hm i.castSucc
        have hsub : (∑ i : Fin n, m' i) < (∏ i : Fin n, m' i) := ih hn2 hm'
        have hlast : 3 ≤ m (Fin.last n) := hm (Fin.last n)
        have hprod_ge : 3 ≤ ∏ i : Fin n, m' i := by
          have h0 : Fin n := ⟨0, by omega⟩
          have hdvd : m' h0 ∣ ∏ i : Fin n, m' i := Finset.dvd_prod_of_mem m' (Finset.mem_univ h0)
          have hpos : 0 < ∏ i : Fin n, m' i := Finset.prod_pos fun i _ => by have := hm' i; omega
          exact le_trans (hm' h0) (Nat.le_of_dvd hpos hdvd)
        rw [Fin.sum_univ_castSucc, Fin.prod_univ_castSucc]
        dsimp only [m'] at hsub hprod_ge
        nlinarith
  · -- Part 4: Concrete 10-prime compression witness
    decide

/-- Direct Maxwell Multi-Scale Block-Locking & 4-Tier Timescale Bridge:
invokes `Foundation.Rung0_Substrate.MaxwellOrganogenesisAndScaleLaws.coarse_scale_meta_oscillator_reduction_and_timescale_hierarchy`
to certify that lifting `K` coarse-scale meta-oscillators into `K` equal locked blocks of `M ≥ 2`
microscopic spins preserves `PR`, `renyi2Entropy`, `s2SpectralFreeCap`, tangent effective field
(`1/M` rescaling), exact intensive inter-block `Spine.clr` adaptation, and the conditional 4-tier
timescale separation `0 < λ_bond < λ_wall < λ_angle < λ_intra_unused < λ_intra_sat`. -/
theorem maxwell_multiscale_block_preservation_and_timescale_bridge
    {K M : ℕ} (hK : 0 < K) (hM : 2 ≤ M)
    (r T_spec α η k_intra k_star : ℝ)
    (h u : Fin K → Fin 3 → ℝ) (hu : ∀ c, vecNormSq (u c) = 1)
    (k_macro : Fin (strictPairs K).card → ℝ)
    (hr : 4 < r) (hα : 0 < α) (hη : 0 < η)
    (hk_in : 0 ≤ k_intra) (hk_mac : ∀ e, 0 ≤ k_macro e)
    (hk_star : 0 < k_star) (hclr_eq : Spine.clr 1 r⁻¹ 0 k_star = 0)
    (hT_pos : 0 < T_spec)
    (hT_upper : 12 * T_spec / ((K * M : ℕ) : ℝ) < (M : ℝ) * k_star)
    (hwall_lt : 2 * η / r < 8 * α * T_spec / ((K * M : ℕ) : ℝ)) :
    let hM_pos : 0 < M := by omega
    let x_lift : Fin (K * M) → Fin 3 → ℝ := fun i => u (blockOf hM_pos i)
    let hx_lift : ∀ i, vecNormSq (x_lift i) = 1 := fun i => hu (blockOf hM_pos i)
    let h_lift : Fin (K * M) → Fin 3 → ℝ := fun i => h (blockOf hM_pos i)
    let k_lift := liftedBlockK hM_pos k_intra k_macro
    let R0' : ℝ := 1 - Foundation.Bessel.R0 k_star ^ 2 - Foundation.Bessel.R0 k_star / k_star
    let lam_bond : ℝ := η * (2 / r - R0')
    let lam_wall : ℝ := 2 * η / r
    let lam_angle : ℝ := 8 * α * T_spec / ((K * M : ℕ) : ℝ)
    let lam_intra_unused : ℝ := α * ((M : ℝ) * k_star - 4 * T_spec / ((K * M : ℕ) : ℝ))
    let lam_intra_sat : ℝ := α * ((M : ℝ) * k_star)
    participationRatio (gramMatrix x_lift) = participationRatio (gramMatrix u) ∧
    renyi2Entropy (gramDensity x_lift) = renyi2Entropy (gramDensity u) ∧
    s2SpectralFreeCap r0Profile (completeGraph (K * M)) r T_spec h_lift x_lift hx_lift k_lift =
      (∑ e : Fin (strictPairs K).card,
        ((M : ℝ) ^ 2) * (k_macro e * dotProduct (u ((completeGraph K).src e)) (u ((completeGraph K).dst e)) -
          profileCost0 r0Profile r (k_macro e))) +
      (∑ c : Fin K, dotProduct ((M : ℝ) • h c) (u c)) +
      T_spec * Real.log (participationRatio (gramMatrix u)) +
      ((K * (M * (M - 1) / 2) : ℕ) : ℝ) * (k_intra - profileCost0 r0Profile r k_intra) ∧
    (∀ i : Fin (K * M),
      tangentProjVec (x_lift i) (specFreeField (completeGraph (K * M)) T_spec h_lift x_lift k_lift i) =
        (1 / (M : ℝ)) • tangentProjVec (u (blockOf hM_pos i))
          (macroMetaGradF M T_spec h u k_macro (blockOf hM_pos i))) ∧
    (∀ e : Fin (strictPairs (K * M)).card,
      ∀ hne : blockOf hM_pos ((completeGraph (K * M)).src e) ≠
              blockOf hM_pos ((completeGraph (K * M)).dst e),
        let c₁ := blockOf hM_pos ((completeGraph (K * M)).src e)
        let c₂ := blockOf hM_pos ((completeGraph (K * M)).dst e)
        let eM := (strictPairsEquiv K).symm (mkStrictPair c₁ c₂ hne)
        vecProfileClr r0Profile η r (x_lift ((completeGraph (K * M)).src e))
          (x_lift ((completeGraph (K * M)).dst e)) (k_lift e) =
          Spine.clr η r⁻¹ (vecBondAngle (u c₁) (u c₂)) (k_macro eM)) ∧
    (0 < lam_bond ∧ lam_bond < lam_wall ∧ lam_wall < lam_angle ∧
      lam_angle < lam_intra_unused ∧ lam_intra_unused < lam_intra_sat) := by
  have hM_pos : 0 < M := by omega
  have hr_pos : 0 < r := by linarith
  have hmain := coarse_scale_meta_oscillator_reduction_and_timescale_hierarchy
  have hpart1 := hmain.1 hK hM_pos r T_spec η k_intra h u hu k_macro hr_pos hk_in hk_mac
  have hpart2 := hmain.2 hK hM r T_spec α η k_star hr hα hη hk_star hclr_eq
  exact ⟨hpart1.2.1, hpart1.2.2.1, hpart1.2.2.2.1, hpart1.2.2.2.2.1, hpart1.2.2.2.2.2.1,
    hpart2.2.2.2 hT_pos hT_upper hwall_lt⟩

/-! ## Section 4: Redundant Multi-Scale Byzantine Self-Correction Against Colluding Lying Scales -/

/-- Redundant multi-scale Airy average score under an honest scale subset `H` and arbitrary
adversarial phases `ψ` on the corrupted/lying scales `Hᶜ`. -/
def byzantineAiryAvg {L : ℕ} (γ : ℝ) (m : Fin L → ℕ) (H : Finset (Fin L))
    (x_star : ℤ) (ψ : Fin L → ℝ) (y : ℤ) : ℝ :=
  ((∑ l ∈ H, airyTrans γ (2 * Real.pi * ((y - x_star : ℤ) : ℝ) / (m l : ℝ))) +
   (∑ l ∈ Hᶜ, airyTrans γ (2 * Real.pi * (y : ℝ) / (m l : ℝ) - ψ l))) / (L : ℝ)

/-- Living-Lattice Redundant Multi-Scale Byzantine Consensus Theorem:
Suppose `H ⊆ Fin L` are honest scales reporting true phases of `x*`, while `Hᶜ` report completely
arbitrary (even worst-case colluding) adversarial phases `ψ`. If every subset `S ⊆ H` of size
`|H| - a` has product `∏_{l ∈ S} m l ≥ X`, then:
1. The true state achieves `byzantineAiryAvg ≥ |H| / L`.
2. Every false state `y ≠ x*` with `|y - x*| < X` disagrees with at least `a + 1` honest scales
   and satisfies the universal upper ceiling
   `byzantineAiryAvg(y) ≤ ((|H| - (a + 1) + |Hᶜ|) + (a + 1) ε) / L`.
3. Whenever the Airy suppression margin exceeds the colluding liars (`|Hᶜ| + (a + 1) ε < a + 1`)
   and `r` sits in the critical `CliffordCLR` window separating the false ceiling from `|H| / L`,
   EVERY false candidate in the window has `clrDrift < 0` for all `K > 0` while `x*` stays strictly
   supercritical (`> 4/r`). -/
theorem redundant_multiscale_byzantine_clr_correction
    {L : ℕ} (hL : 0 < L) {γ η r : ℝ} (hγ0 : 0 < γ) (hγ1 : γ < 1) (hη : 0 < η) (hr : 0 < r)
    {m : Fin L → ℕ} (hm : ∀ l, 2 ≤ m l) (hcop : Pairwise (Nat.Coprime on m))
    {m_max : ℕ} (hm_max : ∀ l, m l ≤ m_max)
    (H : Finset (Fin L)) (X a : ℕ)
    (ha_le : a + 1 ≤ H.card)
    (hred : ∀ S : Finset (Fin L), S ⊆ H → H.card - a ≤ S.card → X ≤ ∏ l ∈ S, m l)
    (x_star : ℤ) (ψ : Fin L → ℝ) :
    let eps : ℝ := (1 - γ) ^ 2 / ((1 - γ) ^ 2 + 4 * γ * Real.sin (Real.pi / (m_max : ℝ)) ^ 2)
    let false_ceil : ℝ :=
      (((H.card - (a + 1) + Hᶜ.card : ℕ) : ℝ) + ((a + 1 : ℕ) : ℝ) * eps) / (L : ℝ)
    ((H.card : ℝ) / (L : ℝ) ≤ byzantineAiryAvg γ m H x_star ψ x_star) ∧
    (∀ y : ℤ, y ≠ x_star → (y - x_star).natAbs < X →
      byzantineAiryAvg γ m H x_star ψ y ≤ false_ceil) ∧
    ((Hᶜ.card : ℝ) + ((a + 1 : ℕ) : ℝ) * eps < ((a + 1 : ℕ) : ℝ) →
      false_ceil < (H.card : ℝ) / (L : ℝ)) ∧
    (false_ceil < 4 / r → 4 / r < (H.card : ℝ) / (L : ℝ) →
      4 / r < byzantineAiryAvg γ m H x_star ψ x_star ∧
      (∀ y : ℤ, y ≠ x_star → (y - x_star).natAbs < X →
        byzantineAiryAvg γ m H x_star ψ y < 4 / r ∧
        (∀ K : ℝ, 0 < K → clrDrift η r (byzantineAiryAvg γ m H x_star ψ y) K < 0))) := by
  intro eps false_ceil
  have hL_r : (0 : ℝ) < (L : ℝ) := Nat.cast_pos.mpr hL
  have hl0 : Fin L := ⟨0, hL⟩
  have hanti0 := sin_sq_pi_div_antitone (hm hl0) (hm_max hl0)
  have hnum_pos : 0 < (1 - γ) ^ 2 := sq_pos_of_pos (by linarith)
  have hden_max_pos : 0 < (1 - γ) ^ 2 + 4 * γ * Real.sin (Real.pi / (m_max : ℝ)) ^ 2 := by positivity
  have heps_lt1 : eps < 1 := by
    dsimp only [eps]
    rw [div_lt_one hden_max_pos]
    nlinarith [hanti0.1]
  -- Part 1: True state lower bound
  have htrue_ge : (H.card : ℝ) / (L : ℝ) ≤ byzantineAiryAvg γ m H x_star ψ x_star := by
    unfold byzantineAiryAvg
    apply div_le_div_of_nonneg_right _ hL_r.le
    have hH_sum : (∑ l ∈ H, airyTrans γ (2 * Real.pi * ((x_star - x_star : ℤ) : ℝ) / (m l : ℝ))) =
        (H.card : ℝ) := by
      have hterm : ∀ l ∈ H, airyTrans γ (2 * Real.pi * ((x_star - x_star : ℤ) : ℝ) / (m l : ℝ)) = 1 := by
        intro l _
        unfold airyTrans
        simp [hnum_pos.ne']
      rw [Finset.sum_congr rfl hterm, Finset.sum_const, nsmul_eq_mul, mul_one]
    have hB_nonneg : 0 ≤ ∑ l ∈ Hᶜ, airyTrans γ (2 * Real.pi * (x_star : ℝ) / (m l : ℝ) - ψ l) :=
      Finset.sum_nonneg fun l _ => (airyTrans_bounds hγ0 hγ1 _).1.le
    linarith
  -- Part 2: Universal false-state ceiling
  have hfalse_le : ∀ y : ℤ, y ≠ x_star → (y - x_star).natAbs < X →
      byzantineAiryAvg γ m H x_star ψ y ≤ false_ceil := by
    intro y hne hltX
    let Δ : ℤ := y - x_star
    have hΔ_ne : Δ ≠ 0 := sub_ne_zero.mpr hne
    have hΔ_pos : 0 < Δ.natAbs := Int.natAbs_pos.mpr hΔ_ne
    let S_hit : Finset (Fin L) := H.filter fun l => ((m l : ℕ) : ℤ) ∣ Δ
    let S_miss : Finset (Fin L) := H.filter fun l => ¬ (((m l : ℕ) : ℤ) ∣ Δ)
    have hhit_sub : S_hit ⊆ H := Finset.filter_subset _ H
    have hhit_lt : S_hit.card < H.card - a := by
      by_contra hge
      push Not at hge
      have hprod_geX : X ≤ ∏ l ∈ S_hit, m l := hred S_hit hhit_sub hge
      have hprod_int : (∏ l ∈ S_hit, (m l : ℤ)) ∣ Δ := by
        refine Finset.prod_dvd_of_coprime ?_ ?_
        · intro i _ j _ hij; exact Nat.Coprime.isCoprime (hcop hij)
        · intro l hl; exact (Finset.mem_filter.mp hl).2
      have hprod_dvd : (∏ l ∈ S_hit, m l) ∣ Δ.natAbs := by
        have : ((∏ l ∈ S_hit, m l : ℕ) : ℤ) ∣ Δ := by simpa [Nat.cast_prod] using hprod_int
        exact Int.natCast_dvd.mp this
      have hprod_le_Δ : ∏ l ∈ S_hit, m l ≤ Δ.natAbs := Nat.le_of_dvd hΔ_pos hprod_dvd
      omega
    have hpart_card : S_hit.card + S_miss.card = H.card :=
      Finset.card_filter_add_card_filter_not (s := H) (p := fun l => ((m l : ℕ) : ℤ) ∣ Δ)
    have hmiss_ge : a + 1 ≤ S_miss.card := by omega
    have hhit_le : S_hit.card ≤ H.card - (a + 1) := by omega
    -- Bound H sum via S_hit (≤ 1) and S_miss (≤ eps)
    have hH_split : (∑ l ∈ H, airyTrans γ (2 * Real.pi * (Δ : ℝ) / (m l : ℝ))) =
        (∑ l ∈ S_hit, airyTrans γ (2 * Real.pi * (Δ : ℝ) / (m l : ℝ))) +
        (∑ l ∈ S_miss, airyTrans γ (2 * Real.pi * (Δ : ℝ) / (m l : ℝ))) :=
      (Finset.sum_filter_add_sum_filter_not H (fun l => ((m l : ℕ) : ℤ) ∣ Δ) _).symm
    have hhit_sum_le : (∑ l ∈ S_hit, airyTrans γ (2 * Real.pi * (Δ : ℝ) / (m l : ℝ))) ≤ (S_hit.card : ℝ) := by
      have h1 : (∑ l ∈ S_hit, airyTrans γ (2 * Real.pi * (Δ : ℝ) / (m l : ℝ))) ≤ ∑ _l ∈ S_hit, (1 : ℝ) :=
        Finset.sum_le_sum fun l _ => (airyTrans_bounds hγ0 hγ1 _).2
      simpa using h1
    have hmiss_sum_le : (∑ l ∈ S_miss, airyTrans γ (2 * Real.pi * (Δ : ℝ) / (m l : ℝ))) ≤
        (S_miss.card : ℝ) * eps := by
      have hterm : ∀ l ∈ S_miss, airyTrans γ (2 * Real.pi * (Δ : ℝ) / (m l : ℝ)) ≤ eps := by
        intro l hl
        have hndvd : ¬ (((m l : ℕ) : ℤ) ∣ Δ) := (Finset.mem_filter.mp hl).2
        have hsep := sin_sq_pi_div_lower_bound_of_not_dvd (hm l) hndvd
        have hanti := sin_sq_pi_div_antitone (hm l) (hm_max l)
        have hsin_le : Real.sin (Real.pi / (m_max : ℝ)) ^ 2 ≤
            Real.sin ((2 * Real.pi * (Δ : ℝ) / (m l : ℝ)) / 2) ^ 2 := by
          have : (2 * Real.pi * (Δ : ℝ) / (m l : ℝ)) / 2 = Real.pi * (Δ : ℝ) / (m l : ℝ) := by ring
          rw [this]
          exact le_trans hanti.2 hsep.2.1
        unfold airyTrans
        dsimp only [eps]
        exact div_le_div_of_nonneg_left hnum_pos.le hden_max_pos (by nlinarith)
      have h1 : (∑ l ∈ S_miss, airyTrans γ (2 * Real.pi * (Δ : ℝ) / (m l : ℝ))) ≤ ∑ _l ∈ S_miss, eps :=
        Finset.sum_le_sum hterm
      simpa [Finset.sum_const, nsmul_eq_mul] using h1
    have hB_sum_le : (∑ l ∈ Hᶜ, airyTrans γ (2 * Real.pi * (y : ℝ) / (m l : ℝ) - ψ l)) ≤ (Hᶜ.card : ℝ) := by
      have h1 : (∑ l ∈ Hᶜ, airyTrans γ (2 * Real.pi * (y : ℝ) / (m l : ℝ) - ψ l)) ≤ ∑ _l ∈ Hᶜ, (1 : ℝ) :=
        Finset.sum_le_sum fun l _ => (airyTrans_bounds hγ0 hγ1 _).2
      simpa using h1
    -- Since eps < 1 and S_miss.card ≥ a + 1, S_hit + S_miss * eps ≤ (H.card - (a + 1)) + (a + 1) * eps
    have hcomb : (S_hit.card : ℝ) + (S_miss.card : ℝ) * eps ≤
        ((H.card - (a + 1) : ℕ) : ℝ) + ((a + 1 : ℕ) : ℝ) * eps := by
      have hsum_cast : (S_hit.card : ℝ) + (S_miss.card : ℝ) = (H.card : ℝ) := by exact_mod_cast hpart_card
      have hsub_cast : ((H.card - (a + 1) : ℕ) : ℝ) = (H.card : ℝ) - ((a + 1 : ℕ) : ℝ) :=
        Nat.cast_sub ha_le
      have hmiss_r : ((a + 1 : ℕ) : ℝ) ≤ (S_miss.card : ℝ) := by exact_mod_cast hmiss_ge
      nlinarith
    unfold byzantineAiryAvg
    dsimp only [false_ceil]
    apply div_le_div_of_nonneg_right _ hL_r.le
    have hcast_add : ((H.card - (a + 1) + Hᶜ.card : ℕ) : ℝ) =
        ((H.card - (a + 1) : ℕ) : ℝ) + (Hᶜ.card : ℝ) := by push_cast; ring
    dsimp only [Δ] at hH_split hhit_sum_le hmiss_sum_le
    linarith
  -- Part 3: Strict separation whenever Airy suppression margin (a + 1)(1 - eps) > |Hᶜ|
  have hstrict : (Hᶜ.card : ℝ) + ((a + 1 : ℕ) : ℝ) * eps < ((a + 1 : ℕ) : ℝ) →
      false_ceil < (H.card : ℝ) / (L : ℝ) := by
    intro hmargin
    dsimp only [false_ceil]
    apply div_lt_div_of_pos_right _ hL_r
    have hsub_cast : ((H.card - (a + 1) + Hᶜ.card : ℕ) : ℝ) =
        (H.card : ℝ) - ((a + 1 : ℕ) : ℝ) + (Hᶜ.card : ℝ) := by
      rw [Nat.cast_add, Nat.cast_sub ha_le]
    rw [hsub_cast]
    linarith
  -- Part 4: CliffordCLR starvation of ALL false hypotheses inside critical r-window
  have hclr_sep : false_ceil < 4 / r → 4 / r < (H.card : ℝ) / (L : ℝ) →
      4 / r < byzantineAiryAvg γ m H x_star ψ x_star ∧
      (∀ y : ℤ, y ≠ x_star → (y - x_star).natAbs < X →
        byzantineAiryAvg γ m H x_star ψ y < 4 / r ∧
        (∀ K : ℝ, 0 < K → clrDrift η r (byzantineAiryAvg γ m H x_star ψ y) K < 0)) := by
    intro hceil_lt htrue_gt
    refine ⟨lt_of_lt_of_le htrue_gt htrue_ge, ?_⟩
    intro y hne hltX
    have hlt := lt_of_le_of_lt (hfalse_le y hne hltX) hceil_lt
    refine ⟨hlt, ?_⟩
    intro K hK
    have hR0_pos : 0 < Foundation.Bessel.R0 K := R0_pos_of_pos K hK
    have hR0_half : Foundation.Bessel.R0 K < K / 2 := R0_lt_half hK
    have h1 : byzantineAiryAvg γ m H x_star ψ y * Foundation.Bessel.R0 K <
        (4 / r) * Foundation.Bessel.R0 K := mul_lt_mul_of_pos_right hlt hR0_pos
    have h2 : (4 / r) * Foundation.Bessel.R0 K < (4 / r) * (K / 2) :=
      mul_lt_mul_of_pos_left hR0_half (by positivity)
    have h3 : (4 / r) * (K / 2) = 2 * K / r := by ring
    unfold clrDrift
    exact mul_neg_of_pos_of_neg hη (by linarith)
  exact ⟨htrue_ge, hfalse_le, hstrict, hclr_sep⟩

/-! ## Section 5: Pre-Sweep Multiplicative Constraint Pruning & Odd-Prime Quadratic Witness -/

/-- Exact CRT Constraint Density Factorization and Exponential Pre-Sweep Pruning:
for any pairwise coprime scales `m_l ≥ 1` and per-scale admissible sets `S_l ⊆ ZMod (m_l)`,
the globally consistent set has exact cardinality `∏ |S_l|` and exact density `∏ (|S_l| / m_l)`,
which collapses exponentially `≤ (1 - δ)^L` whenever each scale rejects at least fraction `δ`. -/
theorem crt_constraint_density_factorization_and_exponential_pruning
    {L : ℕ} {m : Fin L → ℕ} (hm : ∀ l, 0 < m l) (hcop : Pairwise (Nat.Coprime on m))
    (S : ∀ l : Fin L, Finset (ZMod (m l))) :
    haveI : ∀ l, NeZero (m l) := fun l => ⟨(hm l).ne'⟩
    haveI : NeZero (∏ l : Fin L, m l) := ⟨(Finset.prod_pos fun l _ => hm l).ne'⟩
    let e := ZMod.prodEquivPi m hcop
    let S_glob : Finset (ZMod (∏ l : Fin L, m l)) :=
      Finset.univ.filter fun x => ∀ l : Fin L, e x l ∈ S l
    S_glob.card = (∏ l : Fin L, (S l).card) ∧
    (S_glob.card : ℝ) / ((∏ l : Fin L, m l : ℕ) : ℝ) =
      ∏ l : Fin L, ((S l).card : ℝ) / (m l : ℝ) ∧
    (∀ δ : ℝ, 0 ≤ δ → δ ≤ 1 →
      (∀ l : Fin L, ((S l).card : ℝ) / (m l : ℝ) ≤ 1 - δ) →
      (S_glob.card : ℝ) / ((∏ l : Fin L, m l : ℕ) : ℝ) ≤ (1 - δ) ^ L) := by
  haveI : ∀ l, NeZero (m l) := fun l => ⟨(hm l).ne'⟩
  haveI : NeZero (∏ l : Fin L, m l) := ⟨(Finset.prod_pos fun l _ => hm l).ne'⟩
  intro e S_glob
  -- S_glob corresponds bijectively via e to Fintype.piFinset S
  have hcard : S_glob.card = ∏ l : Fin L, (S l).card := by
    have hmap : S_glob.map e.toEquiv.toEmbedding = Fintype.piFinset S := by
      ext v
      simp only [Finset.mem_map, S_glob, Finset.mem_filter, Finset.mem_univ, true_and,
        Equiv.toEmbedding_apply, RingEquiv.toEquiv_eq_coe, EquivLike.coe_coe,
        Fintype.mem_piFinset]
      constructor
      · rintro ⟨x, hx, rfl⟩ l
        exact hx l
      · intro hv
        refine ⟨e.symm v, ?_, e.apply_symm_apply v⟩
        intro l
        simpa [e.apply_symm_apply v] using hv l
    calc S_glob.card = (S_glob.map e.toEquiv.toEmbedding).card := (Finset.card_map _).symm
      _ = (Fintype.piFinset S).card := by rw [hmap]
      _ = ∏ l : Fin L, (S l).card := Fintype.card_piFinset S
  have hdens : (S_glob.card : ℝ) / ((∏ l : Fin L, m l : ℕ) : ℝ) =
      ∏ l : Fin L, ((S l).card : ℝ) / (m l : ℝ) := by
    rw [hcard, Nat.cast_prod, Nat.cast_prod, Finset.prod_div_distrib]
  refine ⟨hcard, hdens, ?_⟩
  intro δ _hδ0 hδ1 hle
  rw [hdens]
  calc ∏ l : Fin L, ((S l).card : ℝ) / (m l : ℝ)
      ≤ ∏ _l : Fin L, (1 - δ) :=
        Finset.prod_le_prod (fun l _ => by positivity) (fun l _ => hle l)
    _ = (1 - δ) ^ L := by simp

/-- Exact Odd-Prime Quadratic-Residue Pruning Density:
for every odd prime `p`, the quadratic consistency set `Q_p = {a ∈ ZMod p | IsSquare a}` has
exact cardinality `2 * |Q_p| = p + 1`, giving surviving fraction `(p + 1) / (2 p)` (`≤ 2/3` for
`p ≥ 3` and `≤ 3/5` for `p ≥ 5`). -/
theorem odd_prime_quadratic_residue_pruning_density
    {p : ℕ} [Fact p.Prime] (hp2 : p ≠ 2) :
    let Q_p : Finset (ZMod p) := Finset.univ.filter fun a => IsSquare a
    2 * Q_p.card = p + 1 ∧
    (Q_p.card : ℝ) / (p : ℝ) = ((p : ℝ) + 1) / (2 * (p : ℝ)) ∧
    (Q_p.card : ℝ) / (p : ℝ) ≤ 2 / 3 ∧
    (5 ≤ p → (Q_p.card : ℝ) / (p : ℝ) ≤ 3 / 5) := by
  intro Q_p
  have hp_prime : p.Prime := Fact.out
  have hp3 : 3 ≤ p := by
    have hge2 := hp_prime.two_le
    omega
  have hp_pos : (0 : ℝ) < (p : ℝ) := Nat.cast_pos.mpr hp_prime.pos
  -- Count fibers of squaring map on nonzero elements of the finite field ZMod p
  let f : ZMod p → ZMod p := fun x => x * x
  have hQ_eq_img : Q_p = Finset.univ.image f := by
    ext a
    simp only [Q_p, Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_image, f]
    constructor
    · rintro ⟨x, rfl⟩; exact ⟨x, rfl⟩
    · rintro ⟨x, rfl⟩; exact ⟨x, rfl⟩
  have h0_mem : (0 : ZMod p) ∈ Q_p := by
    simp only [Q_p, Finset.mem_filter, Finset.mem_univ, true_and]
    exact ⟨0, by simp⟩
  let Q_nz : Finset (ZMod p) := Q_p.erase 0
  let U_nz : Finset (ZMod p) := Finset.univ.erase 0
  have htwo_ne : (2 : ZMod p) ≠ 0 := by
    intro h2
    have hdvd : p ∣ 2 := (ZMod.natCast_eq_zero_iff 2 p).mp h2
    have hle : p ≤ 2 := Nat.le_of_dvd (by norm_num) hdvd
    omega
  have hfiber_card : ∀ a ∈ Q_nz, (U_nz.filter fun x => f x = a).card = 2 := by
    intro a ha
    have ha_ne0 : a ≠ 0 := (Finset.mem_erase.mp ha).1
    have ha_sq : IsSquare a := (Finset.mem_filter.mp (Finset.mem_erase.mp ha).2).2
    rcases ha_sq with ⟨x, hx⟩
    have hx_ne0 : x ≠ 0 := by
      intro hx0; subst hx0; simp at hx; exact ha_ne0 hx
    have hx_ne_neg : x ≠ -x := by
      intro heq
      have h2x : (2 : ZMod p) * x = 0 := by
        calc (2 : ZMod p) * x = x + x := two_mul x
          _ = x + (-x) := by nth_rw 2 [heq]
          _ = 0 := add_neg_cancel x
      rcases mul_eq_zero.mp h2x with h2 | hx0
      · exact htwo_ne h2
      · exact hx_ne0 hx0
    have hset_eq : (U_nz.filter fun z => f z = a) = ({x, -x} : Finset (ZMod p)) := by
      ext z
      simp only [Finset.mem_filter, U_nz, Finset.mem_erase, Finset.mem_univ, and_true, f,
        Finset.mem_insert, Finset.mem_singleton]
      constructor
      · rintro ⟨_, hfz⟩
        have hsq : z * z - x * x = 0 := by rw [hfz, ← hx, sub_self]
        have hfac : (z - x) * (z + x) = 0 := by linear_combination hsq
        rcases mul_eq_zero.mp hfac with h1 | h2
        · left; exact sub_eq_zero.mp h1
        · right; exact eq_neg_of_add_eq_zero_left h2
      · rintro (rfl | rfl)
        · exact ⟨hx_ne0, hx.symm⟩
        · exact ⟨neg_ne_zero.mpr hx_ne0, by rw [neg_mul_neg, hx.symm]⟩
    rw [hset_eq, Finset.card_pair hx_ne_neg]
  have hmaps : ∀ x ∈ U_nz, f x ∈ Q_nz := by
    intro x hx
    have hx_ne0 : x ≠ 0 := (Finset.mem_erase.mp hx).1
    refine Finset.mem_erase.mpr ⟨mul_ne_zero hx_ne0 hx_ne0, ?_⟩
    exact Finset.mem_filter.mpr ⟨Finset.mem_univ _, ⟨x, rfl⟩⟩
  have hcard_Unz : U_nz.card = 2 * Q_nz.card := by
    have hsum := Finset.card_eq_sum_card_fiberwise hmaps
    rw [hsum]
    have hconst : (∑ a ∈ Q_nz, (U_nz.filter fun x => f x = a).card) = ∑ _a ∈ Q_nz, 2 :=
      Finset.sum_congr rfl hfiber_card
    rw [hconst, Finset.sum_const, smul_eq_mul, mul_comm]
  have hUnz_val : U_nz.card = p - 1 := by
    simp [U_nz, Finset.card_erase_of_mem (Finset.mem_univ (0 : ZMod p)), ZMod.card]
  have hQnz_val : Q_nz.card + 1 = Q_p.card := by
    have := Finset.card_erase_add_one h0_mem
    simpa [Q_nz] using this
  have h2Q : 2 * Q_p.card = p + 1 := by omega
  have hratio : (Q_p.card : ℝ) / (p : ℝ) = ((p : ℝ) + 1) / (2 * (p : ℝ)) := by
    have h2Qr : 2 * (Q_p.card : ℝ) = (p : ℝ) + 1 := by exact_mod_cast h2Q
    field_simp [hp_pos.ne']
    linarith
  refine ⟨h2Q, hratio, ?_, ?_⟩
  · rw [hratio, div_le_div_iff₀ (by positivity) (by positivity)]
    have hp3_r : (3 : ℝ) ≤ (p : ℝ) := by exact_mod_cast hp3
    linarith
  · intro hp5
    rw [hratio, div_le_div_iff₀ (by positivity) (by positivity)]
    have hp5_r : (5 : ℝ) ≤ (p : ℝ) := by exact_mod_cast hp5
    linarith

/-! ## Section 6: The Honest Sharp Boundary — Bilinear Modular Local-Uniformity Obstruction -/

/-- Locally admissible invertible first-factor set for `a * b = N` in `ZMod m`. -/
def marginalUnitFactors (m : ℕ) (N : ZMod m) : Set (ZMod m) :=
  { a : ZMod m | IsUnit a ∧ ∃ b : ZMod m, a * b = N }

/-- Exact Bilinear Modular Local-Uniformity Obstruction Theorem:
1. For any modulus `m ≥ 2` and any unit target `N ∈ (ZMod m)ˣ`, EVERY unit `a ∈ (ZMod m)ˣ`
   admits a UNIQUE unit partner `b` with `a * b = N`.
2. Consequently, `marginalUnitFactors m N = {a | IsUnit a}` is 100% independent of `N`, so
   any two unit targets `N₁, N₂` produce the EXACT SAME local solution set.
3. Over any multi-scale family `m_1, ..., m_L`, ANY decoupled marginal functional (wave score,
   Airy filter, or histogram) evaluated on the per-scale unit-factor sets assigns the EXACT SAME
   output to every two global targets `N₁, N₂` coprime to `∏ m_l`.
4. In particular, the complex phase sum over all locally admissible unit factors on scale `m` is
   identically invariant across all unit targets `N₁, N₂` (zero target-dependent phase shift on
   every uncoupled scale). -/
theorem bilinear_modular_local_uniformity_obstruction :
    (∀ (m : ℕ) (N : ZMod m), IsUnit N →
      ∀ a : (ZMod m)ˣ, ∃! b : (ZMod m)ˣ, (a : ZMod m) * (b : ZMod m) = N) ∧
    (∀ (m : ℕ) (N : ZMod m), IsUnit N →
      marginalUnitFactors m N = { a : ZMod m | IsUnit a }) ∧
    (∀ {L : ℕ} {α : Type*} (m : Fin L → ℕ)
      (N₁ N₂ : ℤ),
      (∀ l, IsUnit (N₁ : ZMod (m l))) →
      (∀ l, IsUnit (N₂ : ZMod (m l))) →
      ∀ (F : (∀ l : Fin L, Set (ZMod (m l))) → α),
      F (fun l => marginalUnitFactors (m l) (N₁ : ZMod (m l))) =
      F (fun l => marginalUnitFactors (m l) (N₂ : ZMod (m l)))) ∧
    (∀ (m : ℕ) [NeZero m] (N₁ N₂ : ZMod m) [DecidablePred (· ∈ marginalUnitFactors m N₁)]
      [DecidablePred (· ∈ marginalUnitFactors m N₂)],
      IsUnit N₁ → IsUnit N₂ →
      (∑ a ∈ Finset.univ.filter (· ∈ marginalUnitFactors m N₁),
        Complex.exp (((2 * Real.pi * (a.val : ℝ) / (m : ℝ)) : ℝ) * Complex.I)) =
      (∑ a ∈ Finset.univ.filter (· ∈ marginalUnitFactors m N₂),
        Complex.exp (((2 * Real.pi * (a.val : ℝ) / (m : ℝ)) : ℝ) * Complex.I))) := by
  have huniq : ∀ (m : ℕ) (N : ZMod m), IsUnit N →
      ∀ a : (ZMod m)ˣ, ∃! b : (ZMod m)ˣ, (a : ZMod m) * (b : ZMod m) = N := by
    intro m N hN a
    rcases hN with ⟨uN, rfl⟩
    refine ⟨a⁻¹ * uN, ?_, ?_⟩
    · simp [← mul_assoc]
    · intro b hb
      apply Units.ext
      have hmul : (a⁻¹ : ZMod m) * ((a : ZMod m) * (b : ZMod m)) = (a⁻¹ : ZMod m) * (uN : ZMod m) :=
        congrArg ((a⁻¹ : ZMod m) * ·) hb
      simpa [← mul_assoc] using hmul
  have hset : ∀ (m : ℕ) (N : ZMod m), IsUnit N →
      marginalUnitFactors m N = { a : ZMod m | IsUnit a } := by
    intro m N hN
    ext a
    simp only [marginalUnitFactors, Set.mem_setOf_eq]
    constructor
    · intro h; exact h.1
    · intro ha
      rcases ha with ⟨ua, rfl⟩
      rcases (huniq m N hN ua).exists with ⟨ub, hub⟩
      exact ⟨ua.isUnit, ub, hub⟩
  refine ⟨huniq, hset, ?_, ?_⟩
  · intro L α m N₁ N₂ h₁ h₂ F
    have hfun : (fun l => marginalUnitFactors (m l) (N₁ : ZMod (m l))) =
        (fun l => marginalUnitFactors (m l) (N₂ : ZMod (m l))) := by
      funext l
      rw [hset (m l) _ (h₁ l), hset (m l) _ (h₂ l)]
    rw [hfun]
  · intro m _ N₁ N₂ _ _ h₁ h₂
    have hfilt : Finset.univ.filter (· ∈ marginalUnitFactors m N₁) =
        Finset.univ.filter (· ∈ marginalUnitFactors m N₂) := by
      ext a
      simp only [Finset.mem_filter, Finset.mem_univ, true_and]
      rw [hset m N₁ h₁, hset m N₂ h₂]
    rw [hfilt]

end

end Platonic.MultiscalePhaseCancellation
