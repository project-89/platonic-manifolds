import Mathlib
import Foundation.Rung0_Substrate.Bessel
import Foundation.Rung0_Substrate.CLR
import Foundation.Rung0_Substrate.JointCoherenceAscent
import Foundation.Rung0_Substrate.JointCoherenceConvergence
import Foundation.Rung0_Substrate.SettledLattice
import Foundation.Rung0_Substrate.MaxwellOrganogenesisAndScaleLaws

/-!
# R-J12 Formal Proof Packet — Living Metriplectic Period-Resonance, Multi-Scale Vernier Frequency-Comb Unfolding, and the Classical Debye–Waller / Rayleigh Resolution Horizon (`VernierCombPeriodResonance.lean`)

Directly imports `Foundation` (`1917d80260ef642eff53836c3453ae515a116980`, including
`Foundation.Rung0_Substrate.{Bessel, CLR, JointCoherenceAscent, JointCoherenceConvergence,
SettledLattice, MaxwellOrganogenesisAndScaleLaws}`) and proves 12 machine-checked declarations
(`0 sorry`, `-DwarningAsError=true`, standard axioms `[propext, Classical.choice, Quot.sound]`
only) governing all four gates of Experiment `R-J12` (`vernier_comb_period_resonance`):

1. **`unitary_transfer_energy_conservation_and_orbit_eigenmode` ($J$-Sector Wave Law):**
   Exact unitary complex evolution `a(t) = a₀ exp(-i ω t)` satisfies `a'(t) = -i ω a(t)`,
   conserves wave energy `‖a(t)‖² / 2 = ‖a₀‖² / 2` identically, and closes after every integer
   period `P ≥ 1` at Koopman eigenfrequencies `ω_k = 2π k / P`.

2. **`metriplectic_jm_orthogonal_energy_and_capital_ascent` ($J + M$ Coupled First Law):**
   Proves that while the $J$-sector conserves wave amplitude energy identically, the $M$-sector
   evolving living `U(1)` `clrDrift` bond weights `K_j(t) > 0` at fixed coherences `c_j` obeys
   exact continuous-time free-capital ascent `dF/dt = ∑ η_j R₀(K_j) (c_j - clrCostSlope r_j K_j)² ≥ 0`
   and `MonotoneOn F [0, T]`.

3. **`vernier_heterodyne_strobe_folding_identity`:**
   Strobing an arbitrarily large frequency index `N ∈ ℤ` against a compact optical/acoustic comb
   of modulus `m ≥ 2` folds `N` identically into tooth residue `N % m` inside an `m`-oscillator
   cavity (`exp(i (φ₀ + 2π N k / m)) = exp(i (φ₀ + 2π (N % m) k / m))`).

4. **`comb_tooth_discrete_orthogonality_and_peak`:**
   Over one `m`-pulse comb cycle (`m ≥ 2`), demodulating at tooth `q` yields exact `1` iff
   `m ∣ (r - q)` and exact `0` on all `m - 1` rival teeth.

5. **`frame_trust_lorentz_clr_glitch_starvation`:**
   Under Foundation's living `clrDrift` (`r > 4, η > 0`) with conformal Lorentz frame alignment
   `c_frame(σ, δ) = 2 σ² / (σ² + δ²) - 1`, honest frames (`δ = 0`) sit at `c = 1 > 4/r` while
   corrupted glitch frames (`δ² > ((r - 4)/(r + 4)) σ²`) drop strictly below `4/r` and satisfy
   `clrDrift < 0` for all `K > 0`.

6. **`vernier_multicomb_million_scale_compression_witness`:**
   Exact `ZMod.prodEquivPi` zero-sweep bijection across pairwise coprime combs, plus kernel-checked
   million-scale witnesses: 5 combs `[17, 19, 23, 29, 31]` (`119` oscillators) uniquely span
   `6,678,671` states (`> 56,000×` compression), and adding 2 redundant Byzantine combs `[11, 13]`
   (`143` oscillators total) ensures every 5-of-7 intact comb subset spans `≥ 1,062,347 > 1,000,000`
   states!

7. **`vernier_byzantine_comb_fault_tolerance`:**
   Full-comb jamming immunity: when intact combs `H` satisfy window redundancy `X ≤ ∏_{l ∈ S} m_l`
   for every `S ⊆ H` of size `|H| - a` and Airy suppression margin `|Hᶜ| + (a + 1) ε < a + 1`,
   every false global frequency `N ≠ N*` with `|N - N*| < X` has `clrDrift < 0` for all `K > 0`
   while `N*` stays strictly supercritical (`> 4/r`).

8. **`debye_waller_gaussian_jitter_clr_horizon` (Exact Classical Resolution Wall):**
   For Gaussian clock timing jitter `σ_t > 0` and fundamental `f_base > 0`, Debye–Waller phase
   attenuation `exp(-(2π N f_base σ_t)² / 2)` crosses Foundation's critical `4/r` threshold at
   the exact analytical resolution horizon `N_max(σ_t, f_base, r) = √(2 log(r / 4)) / (2π f_base σ_t)`:
   supercritical iff `N < N_max`, strictly starving (`clrDrift < 0` for all `K > 0`) for every
   `N > N_max`, and expanding identically by `κ×` when active closed-loop jitter tracking reduces
   effective timing jitter `σ_t → σ_t / κ` (`κ > 1`).

9. **`rayleigh_dirichlet_kernel_zero_and_subrayleigh_floor`:**
   Exact coherent Dirichlet kernel identity for finite observation count `T`: exact zero
   cancellation at Rayleigh separation `Δf = 1 / T` (`2 ≤ T`), and strict positive main-lobe
   overlap `≥ 1 / 2` (non-vanishing blur) whenever `1 ≤ T` and `0 ≤ Δf ≤ 1 / (6 T)`.

10. **`airy_clock_stretch_lock_and_overtone_extinction`:**
    Proves exact zero-DC Fabry–Pérot Airy equilibrium and restoring phase-lock sign for continuous
    comb-clock tracking across medium stretches, plus Foundation `clrDrift` extinction of inhibited
    harmonic overtones (`c_net < 4/r → clrDrift < 0` for all `K > 0`).

11. **`maxwell_comb_block_scale_bridge`:**
    Direct invocation of `MaxwellOrganogenesisAndScaleLaws.coarse_scale_meta_oscillator_reduction_and_timescale_hierarchy`
    certifying zero-drift `PR`/`S2`/`s2SpectralFreeCap`/intensive `Spine.clr` equal-block reduction
    and the 5-rate timescale separation hierarchy.

12. **`sign_test_holm_rank1_bounds_rj12`:**
    Exact conservative `Nat.choose` Holm–Bonferroni sign-test bounds for `n = 24` (`m = 5`: `24W/0L`,
    `23W/1L`, `22W/2L`, `21W/3L`) and `n = 16` (`m = 6`: `16W/0L`, `15W/1L`, `14W/2L`).
-/

namespace Platonic.VernierCombPeriodResonance

open scoped BigOperators Function
open Foundation.Rung0
open Foundation.Rung0.JointCoherenceAscent
open Foundation.Rung0.JointCoherenceConvergence
open Foundation.Rung0.SettledLattice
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

/-! ## Section 1: Unitary $J$-Sector Wave Transfer & $J + M$ Metriplectic First Law -/

/-- Exact $J$-sector unitary wave evolution: satisfies `a'(t) = -i ω a(t)`, conserves wave energy
`‖a(t)‖² / 2 = ‖a₀‖² / 2` for all `t ∈ ℝ`, and closes identically after every integer period `P ≥ 1`
at Koopman eigenfrequencies `ω = 2π k / P`. -/
theorem unitary_transfer_energy_conservation_and_orbit_eigenmode
    (a₀ : ℂ) (ω : ℝ) :
    let a : ℝ → ℂ := fun t => a₀ * Complex.exp ((-(ω * t) : ℝ) * Complex.I)
    (∀ t : ℝ, HasDerivAt a (-((ω : ℂ) * Complex.I) * a t) t) ∧
    (∀ t : ℝ, ‖a t‖ ^ 2 / 2 = ‖a₀‖ ^ 2 / 2) ∧
    (∀ (P : ℕ) (k : ℤ) (t : ℝ), 0 < P →
      let ω_k : ℝ := 2 * Real.pi * (k : ℝ) / (P : ℝ)
      a₀ * Complex.exp ((-(ω_k * (t + (P : ℝ))) : ℝ) * Complex.I) =
      a₀ * Complex.exp ((-(ω_k * t) : ℝ) * Complex.I)) := by
  intro a
  refine ⟨?_, ?_, ?_⟩
  · intro t
    have hlin : HasDerivAt (fun s : ℝ => -(ω * s)) (-ω) t := by
      have h1 : HasDerivAt (fun s : ℝ => ω * s) ω t := by
        simpa using (hasDerivAt_id t).const_mul ω
      convert h1.neg using 1
    have hcl : HasDerivAt (fun s : ℝ => (((-(ω * s) : ℝ) : ℂ) * Complex.I)) ((-ω : ℂ) * Complex.I) t := by
      have hc : HasDerivAt (fun s : ℝ => ((-(ω * s) : ℝ) : ℂ)) ((-ω : ℝ) : ℂ) t :=
        hlin.ofReal_comp
      simpa using hc.mul_const Complex.I
    have hexp : HasDerivAt (fun s : ℝ => Complex.exp (((-(ω * s) : ℝ) : ℂ) * Complex.I))
        (Complex.exp (((-(ω * t) : ℝ) : ℂ) * Complex.I) * ((-ω : ℂ) * Complex.I)) t :=
      hcl.cexp
    have hmul : HasDerivAt a (a₀ * (Complex.exp (((-(ω * t) : ℝ) : ℂ) * Complex.I) * ((-ω : ℂ) * Complex.I))) t :=
      hexp.const_mul a₀
    convert hmul using 1
    dsimp only [a]
    ring
  · intro t
    dsimp only [a]
    rw [norm_mul, Complex.norm_exp_ofReal_mul_I, mul_one]
  · intro P k t hP ω_k
    have hP_ne : (P : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hP.ne'
    have harg : (-(ω_k * (t + (P : ℝ))) : ℝ) = (-(ω_k * t) : ℝ) + ((-k : ℤ) : ℝ) * (2 * Real.pi) := by
      dsimp only [ω_k]
      push_cast
      field_simp [hP_ne]
      ring
    rw [harg]
    have hsplit : (((-(ω_k * t) + ((-k : ℤ) : ℝ) * (2 * Real.pi)) : ℝ) : ℂ) * Complex.I =
        (((-(ω_k * t) : ℝ) : ℂ) * Complex.I) + ((-k : ℤ) : ℂ) * (2 * Real.pi * Complex.I) := by
      push_cast; ring
    rw [hsplit, Complex.exp_add, Complex.exp_int_mul_two_pi_mul_I, mul_one]

/-- Coupled $J + M$ Metriplectic First Law on an `N`-tooth living frequency comb:
while every unitary $J$-sector tooth wave conserves its amplitude energy `‖a_j(t)‖² / 2` identically,
the living `M`-sector bond weights `K_j(t) > 0` evolving under Foundation's `clrDrift` obey exact
free-capital ascent `dF/dt = ∑ η_j R₀(K_j) (c_j - clrCostSlope r_j K_j)² ≥ 0` and `MonotoneOn F [0, T]`. -/
theorem metriplectic_jm_orthogonal_energy_and_capital_ascent
    {N : ℕ} (a₀ : Fin N → ℂ) (ω η r c : Fin N → ℝ)
    (hη : ∀ j, 0 ≤ η j) (hr : ∀ j, r j ≠ 0)
    (T : ℝ) (_hT : 0 ≤ T) (K : ℝ → Fin N → ℝ)
    (hK_pos : ∀ t ∈ Set.Icc 0 T, ∀ j, 0 < K t j)
    (hK_deriv : ∀ t ∈ Set.Icc 0 T, ∀ j, HasDerivAt (fun s => K s j) (clrDrift (η j) (r j) (c j) (K t j)) t) :
    let E_J : ℝ → ℝ := fun t => ∑ j : Fin N, ‖a₀ j * Complex.exp ((-(ω j * t) : ℝ) * Complex.I)‖ ^ 2 / 2
    let F_M : ℝ → ℝ := fun t => ∑ j : Fin N, (c j * K t j - clrCost (r j) (K t j))
    (∀ t : ℝ, E_J t = ∑ j : Fin N, ‖a₀ j‖ ^ 2 / 2) ∧
    (∀ t ∈ Set.Icc 0 T,
      HasDerivAt F_M (∑ j : Fin N, clrMobility (η j) (K t j) * (c j - clrCostSlope (r j) (K t j)) ^ 2) t ∧
      0 ≤ ∑ j : Fin N, clrMobility (η j) (K t j) * (c j - clrCostSlope (r j) (K t j)) ^ 2) ∧
    MonotoneOn F_M (Set.Icc 0 T) := by
  intro E_J F_M
  have hEJ : ∀ t : ℝ, E_J t = ∑ j : Fin N, ‖a₀ j‖ ^ 2 / 2 := by
    intro t
    dsimp only [E_J]
    refine Finset.sum_congr rfl fun j _ => ?_
    exact (unitary_transfer_energy_conservation_and_orbit_eigenmode (a₀ j) (ω j)).2.1 t
  have hFM_deriv : ∀ t ∈ Set.Icc 0 T,
      HasDerivAt F_M (∑ j : Fin N, clrMobility (η j) (K t j) * (c j - clrCostSlope (r j) (K t j)) ^ 2) t ∧
      0 ≤ ∑ j : Fin N, clrMobility (η j) (K t j) * (c j - clrCostSlope (r j) (K t j)) ^ 2 := by
    intro t ht
    have hterm : ∀ j : Fin N,
        HasDerivAt (fun s => c j * K s j - clrCost (r j) (K s j))
          (clrMobility (η j) (K t j) * (c j - clrCostSlope (r j) (K t j)) ^ 2) t := by
      intro j
      have hKj_pos := hK_pos t ht j
      have hKj_d := hK_deriv t ht j
      have h1 : HasDerivAt (fun s => c j * K s j) (c j * clrDrift (η j) (r j) (c j) (K t j)) t :=
        hKj_d.const_mul (c j)
      have h2 : HasDerivAt (fun s => clrCost (r j) (K s j))
          (clrCostSlope (r j) (K t j) * clrDrift (η j) (r j) (c j) (K t j)) t := by
        simpa [Function.comp_def] using (clrCost_hasDerivAt (r j) (K t j) hKj_pos).comp t hKj_d
      have hsub := h1.sub h2
      have hmob := clrDrift_eq_mobility_form (η j) (r j) (c j) (K t j) hKj_pos (hr j)
      convert hsub using 1
      rw [hmob]
      ring
    have hsum_d : HasDerivAt F_M
        (∑ j : Fin N, clrMobility (η j) (K t j) * (c j - clrCostSlope (r j) (K t j)) ^ 2) t := by
      dsimp only [F_M]
      exact HasDerivAt.fun_sum fun j _ => hterm j
    have hnonneg : 0 ≤ ∑ j : Fin N, clrMobility (η j) (K t j) * (c j - clrCostSlope (r j) (K t j)) ^ 2 := by
      refine Finset.sum_nonneg fun j _ => ?_
      have hm := clrMobility_nonneg (η j) (K t j) (hη j) (hK_pos t ht j)
      exact mul_nonneg hm (sq_nonneg _)
    exact ⟨hsum_d, hnonneg⟩
  have hmono : MonotoneOn F_M (Set.Icc 0 T) := by
    apply monotoneOn_of_deriv_nonneg (convex_Icc 0 T)
    · exact fun t ht => (hFM_deriv t ht).1.continuousAt.continuousWithinAt
    · exact fun t ht => (hFM_deriv t (interior_subset ht)).1.differentiableAt.differentiableWithinAt
    · intro t ht
      have hdt := hFM_deriv t (interior_subset ht)
      rw [hdt.1.deriv]
      exact hdt.2
  exact ⟨hEJ, hFM_deriv, hmono⟩

/-! ## Section 2: Optical Vernier Strobing, Discrete Tooth Orthogonality & Glitch Starvation -/

/-- Exact Vernier Heterodyne Strobing Identity: strobing an arbitrarily large frequency index `N ∈ ℤ`
at comb repetition modulus `m ≥ 2` folds `N` identically into tooth residue `N % m`. -/
theorem vernier_heterodyne_strobe_folding_identity
    {m : ℕ} (hm : 2 ≤ m) (N k : ℤ) (φ₀ : ℝ) :
    Complex.exp (((φ₀ + 2 * Real.pi * (N : ℝ) * (k : ℝ) / (m : ℝ)) : ℝ) * Complex.I) =
    Complex.exp (((φ₀ + 2 * Real.pi * ((N % (m : ℤ) : ℤ) : ℝ) * (k : ℝ) / (m : ℝ)) : ℝ) * Complex.I) := by
  have hm_ne : (m : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (by omega)
  have hdiv : (m : ℤ) * (N / (m : ℤ)) + N % (m : ℤ) = N := Int.mul_ediv_add_emod N (m : ℤ)
  have hcast : (N : ℝ) = (m : ℝ) * ((N / (m : ℤ) : ℤ) : ℝ) + ((N % (m : ℤ) : ℤ) : ℝ) := by
    exact_mod_cast hdiv.symm
  have harg : (φ₀ + 2 * Real.pi * (N : ℝ) * (k : ℝ) / (m : ℝ)) =
      (φ₀ + 2 * Real.pi * ((N % (m : ℤ) : ℤ) : ℝ) * (k : ℝ) / (m : ℝ)) +
      (((N / (m : ℤ) * k : ℤ) : ℝ) * (2 * Real.pi)) := by
    rw [hcast]
    push_cast
    field_simp [hm_ne]
    ring
  rw [harg]
  have hsplit : (((φ₀ + 2 * Real.pi * ((N % (m : ℤ) : ℤ) : ℝ) * (k : ℝ) / (m : ℝ) +
      ((N / (m : ℤ) * k : ℤ) : ℝ) * (2 * Real.pi)) : ℝ) : ℂ) * Complex.I =
      (((φ₀ + 2 * Real.pi * ((N % (m : ℤ) : ℤ) : ℝ) * (k : ℝ) / (m : ℝ)) : ℝ) : ℂ) * Complex.I +
      ((N / (m : ℤ) * k : ℤ) : ℂ) * (2 * Real.pi * Complex.I) := by
    push_cast; ring
  rw [hsplit, Complex.exp_add, Complex.exp_int_mul_two_pi_mul_I, mul_one]

/-- Exact Single-Comb Tooth Discrete Orthogonality: demodulating a strobed residue `r` at tooth `q`
across one `m`-pulse comb cycle gives exact `1` iff `m ∣ (r - q)` and exact `0` otherwise. -/
theorem comb_tooth_discrete_orthogonality_and_peak
    {m : ℕ} (hm : 2 ≤ m) (r q : ℤ) :
    ((∑ k ∈ Finset.range m,
      Complex.exp (((2 * Real.pi * ((r - q : ℤ) : ℝ) * (k : ℝ) / (m : ℝ)) : ℝ) * Complex.I)) / (m : ℂ)) =
    if ((m : ℤ) ∣ (r - q)) then (1 : ℂ) else (0 : ℂ) := by
  have hm_pos : 0 < m := by omega
  have hm_r : (m : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hm_pos.ne'
  have hm_c : (m : ℂ) ≠ 0 := Nat.cast_ne_zero.mpr hm_pos.ne'
  let ζ : ℂ := Complex.exp (((2 * Real.pi * ((r - q : ℤ) : ℝ) / (m : ℝ)) : ℝ) * Complex.I)
  have hpow : ∀ k : ℕ,
      Complex.exp (((2 * Real.pi * ((r - q : ℤ) : ℝ) * (k : ℝ) / (m : ℝ)) : ℝ) * Complex.I) = ζ ^ k := by
    intro k
    dsimp only [ζ]
    rw [← Complex.exp_nat_mul]
    congr 1; push_cast; ring
  simp_rw [hpow]
  split_ifs with hdvd
  · rcases hdvd with ⟨t, ht⟩
    have hζ1 : ζ = 1 := by
      dsimp only [ζ]
      rw [Complex.exp_eq_one_iff]
      refine ⟨t, ?_⟩
      have ht_r : ((r - q : ℤ) : ℝ) = (m : ℝ) * (t : ℝ) := by exact_mod_cast ht
      rw [ht_r]
      push_cast
      field_simp [hm_c]
    simp [hζ1, hm_c]
  · have hζ_ne : ζ ≠ 1 := by
      intro h1
      rw [Complex.exp_eq_one_iff] at h1
      rcases h1 with ⟨t, ht⟩
      have him := congrArg Complex.im ht
      simp only [Complex.mul_im, Complex.mul_re, Complex.ofReal_re, Complex.ofReal_im, Complex.I_re,
        Complex.I_im, mul_one, mul_zero, add_zero, sub_zero, zero_mul, Complex.intCast_re,
        Complex.intCast_im, Complex.re_ofNat, Complex.im_ofNat] at him
      have h2pi_ne : 2 * Real.pi ≠ 0 := by positivity
      have hmul : (2 * Real.pi) * (((r - q : ℤ) : ℝ) / (m : ℝ)) = (2 * Real.pi) * (t : ℝ) := by
        rw [mul_div_assoc] at him
        linarith
      have hdiv : ((r - q : ℤ) : ℝ) / (m : ℝ) = (t : ℝ) := mul_left_cancel₀ h2pi_ne hmul
      have hreal : ((r - q : ℤ) : ℝ) = (t : ℝ) * (m : ℝ) := (div_eq_iff hm_r).mp hdiv
      have hint : r - q = t * (m : ℤ) := by exact_mod_cast hreal
      exact hdvd ⟨t, by linarith⟩
    have hζ_m : ζ ^ m = 1 := by
      dsimp only [ζ]
      rw [← Complex.exp_nat_mul, Complex.exp_eq_one_iff]
      refine ⟨r - q, ?_⟩
      push_cast
      field_simp [hm_c]
    rw [geom_sum_eq hζ_ne, hζ_m, sub_self, zero_div, zero_div]

/-- Conformal Lorentz frame-trust alignment `c_frame(σ, δ) = 2 σ² / (σ² + δ²) - 1 ∈ (-1, 1]`. -/
def frameTrustAlign (σ δ : ℝ) : ℝ :=
  2 * σ ^ 2 / (σ ^ 2 + δ ^ 2) - 1

/-- Living `clrDrift` Glitch Starvation vs. Honest Frame Ignition:
honest frames (`δ = 0`) sit at `c = 1 > 4/r` and ignite, while any corrupted glitch frame with
`δ² > ((r - 4)/(r + 4)) σ²` drops strictly below `4/r` and satisfies `clrDrift < 0` for all `K > 0`. -/
theorem frame_trust_lorentz_clr_glitch_starvation
    {σ η r : ℝ} (hσ : 0 < σ) (hη : 0 < η) (hr : 4 < r) :
    (frameTrustAlign σ 0 = 1 ∧ 4 / r < frameTrustAlign σ 0 ∧
      ∀ K : ℝ, 0 < K → 2 * K / r < Foundation.Bessel.R0 K →
        0 < clrDrift η r (frameTrustAlign σ 0) K) ∧
    (∀ δ : ℝ, (r - 4) * σ ^ 2 < (r + 4) * δ ^ 2 →
      frameTrustAlign σ δ < 4 / r ∧
      ∀ K : ℝ, 0 < K → clrDrift η r (frameTrustAlign σ δ) K < 0) := by
  have hr_pos : 0 < r := by linarith
  have hσ2 : 0 < σ ^ 2 := sq_pos_of_pos hσ
  refine ⟨?_, ?_⟩
  · have h1 : frameTrustAlign σ 0 = 1 := by
      unfold frameTrustAlign
      field_simp [hσ2.ne']
      ring
    refine ⟨h1, ?_, ?_⟩
    · rw [h1]; exact (div_lt_one hr_pos).mpr hr
    · intro K _hK hR0
      rw [h1]; unfold clrDrift; rw [one_mul]
      exact mul_pos hη (by linarith)
  · intro δ hδ
    have hden : 0 < σ ^ 2 + δ ^ 2 := by positivity
    have hlt : frameTrustAlign σ δ < 4 / r := by
      unfold frameTrustAlign
      have h1 : 2 * σ ^ 2 / (σ ^ 2 + δ ^ 2) < 1 + 4 / r := by
        have h14 : 1 + 4 / r = (r + 4) / r := by field_simp [hr_pos.ne']
        rw [h14, div_lt_div_iff₀ hden hr_pos]
        nlinarith
      linarith
    refine ⟨hlt, ?_⟩
    intro K hK
    have hR0_pos : 0 < Foundation.Bessel.R0 K := R0_pos_of_pos K hK
    have hR0_half : Foundation.Bessel.R0 K < K / 2 := R0_lt_half hK
    have h1 : frameTrustAlign σ δ * Foundation.Bessel.R0 K < (4 / r) * Foundation.Bessel.R0 K :=
      mul_lt_mul_of_pos_right hlt hR0_pos
    have h2 : (4 / r) * Foundation.Bessel.R0 K < (4 / r) * (K / 2) :=
      mul_lt_mul_of_pos_left hR0_half (by positivity)
    have h3 : (4 / r) * (K / 2) = 2 * K / r := by ring
    unfold clrDrift
    exact mul_neg_of_pos_of_neg hη (by linarith)

/-! ## Section 3: Million-Scale Vernier Compression & Full-Comb Byzantine Fault Tolerance -/

/-- Exact Zero-Sweep Vernier Bijection + Million-Scale Compression & Byzantine Redundancy Witness:
1. Pairwise coprime combs give an exact `ZMod.prodEquivPi` bijection.
2. Five compact combs `[17, 19, 23, 29, 31]` (`119` oscillators) span `6,678,671` states
   (`> 56,000×` compression!).
3. Seven compact combs `[11, 13, 17, 19, 23, 29, 31]` (`143` oscillators) ensure EVERY 5-of-7
   honest comb subset has product `≥ 1,062,347 > 1,000,000` (tolerating a completely jammed comb
   across a full million-state frequency horizon!). -/
theorem vernier_multicomb_million_scale_compression_witness :
    (∀ {L : ℕ} {m : Fin L → ℕ} (hcop : Pairwise (Nat.Coprime on m)),
      Function.Bijective (ZMod.prodEquivPi m hcop)) ∧
    (let c5 : Fin 5 → ℕ := ![17, 19, 23, 29, 31]
     (∑ l : Fin 5, c5 l) = 119 ∧
     (∏ l : Fin 5, c5 l) = 6678671 ∧
     56000 * (∑ l : Fin 5, c5 l) < (∏ l : Fin 5, c5 l)) ∧
    (let c7 : Fin 7 → ℕ := ![11, 13, 17, 19, 23, 29, 31]
     (∑ l : Fin 7, c7 l) = 143 ∧
     (∀ S : Finset (Fin 7), 5 ≤ S.card → 1000000 < ∏ l ∈ S, c7 l)) := by
  refine ⟨fun hcop => (ZMod.prodEquivPi _ hcop).bijective, ?_, ?_⟩
  · decide
  · refine ⟨by decide, ?_⟩
    intro S hS
    let c7 : Fin 7 → ℕ := ![11, 13, 17, 19, 23, 29, 31]
    have hprod_all : (∏ l : Fin 7, c7 l) = 955049953 := by decide
    have hsplit : (∏ l ∈ S, c7 l) * (∏ l ∈ Sᶜ, c7 l) = 955049953 := by
      rw [Finset.prod_mul_prod_compl S c7, hprod_all]
    have hpair : ∀ i j : Fin 7, i ≠ j → c7 i * c7 j ≤ 899 := by decide
    have hsingle : ∀ i : Fin 7, c7 i ≤ 899 := by decide
    have hcomp_card : Sᶜ.card ≤ 2 := by
      have htot := Finset.card_add_card_compl S
      simp only [Fintype.card_fin] at htot
      omega
    have hcomp_le : (∏ l ∈ Sᶜ, c7 l) ≤ 899 := by
      rcases (by omega : Sᶜ.card = 0 ∨ Sᶜ.card = 1 ∨ Sᶜ.card = 2) with h0 | h1 | h2
      · rw [Finset.card_eq_zero.mp h0]; simp
      · rcases Finset.card_eq_one.mp h1 with ⟨a, ha⟩
        rw [ha, Finset.prod_singleton]
        exact hsingle a
      · rcases Finset.card_eq_two.mp h2 with ⟨a, b, hab, hpair_eq⟩
        rw [hpair_eq, Finset.prod_pair hab]
        exact hpair a b hab
    have hprod_pos : 0 < ∏ l ∈ Sᶜ, c7 l :=
      Finset.prod_pos fun i _ => by fin_cases i <;> decide
    nlinarith

/-- Nonnegative Fabry–Pérot Airy transmittance `T_γ(θ) ∈ (0, 1]`. -/
def airyTrans (γ θ : ℝ) : ℝ :=
  (1 - γ) ^ 2 / ((1 - γ) ^ 2 + 4 * γ * Real.sin (θ / 2) ^ 2)

/-- Redundant multi-comb Airy average under intact combs `H` and arbitrary jammed phases `ψ` on `Hᶜ`. -/
def vernierByzantineAvg {L : ℕ} (γ : ℝ) (m : Fin L → ℕ) (H : Finset (Fin L))
    (N_star : ℤ) (ψ : Fin L → ℝ) (N : ℤ) : ℝ :=
  ((∑ l ∈ H, airyTrans γ (2 * Real.pi * ((N - N_star : ℤ) : ℝ) / (m l : ℝ))) +
   (∑ l ∈ Hᶜ, airyTrans γ (2 * Real.pi * (N : ℝ) / (m l : ℝ) - ψ l))) / (L : ℝ)

private lemma sin_sq_lower_not_dvd {m : ℕ} (hm : 2 ≤ m) {Δ : ℤ} (hndvd : ¬ ((m : ℤ) ∣ Δ)) :
    0 < Real.sin (Real.pi / (m : ℝ)) ^ 2 ∧
    Real.sin (Real.pi / (m : ℝ)) ^ 2 ≤ Real.sin (Real.pi * (Δ : ℝ) / (m : ℝ)) ^ 2 := by
  have hm_pos : 0 < m := by omega
  have hm_r : (0 : ℝ) < (m : ℝ) := Nat.cast_pos.mpr hm_pos
  have hm_ne : (m : ℝ) ≠ 0 := hm_r.ne'
  have hpi_div_pos : 0 < Real.pi / (m : ℝ) := div_pos Real.pi_pos hm_r
  have hpi_div_le : Real.pi / (m : ℝ) ≤ Real.pi / 2 :=
    div_le_div_of_nonneg_left Real.pi_pos.le (by positivity) (by exact_mod_cast hm)
  have hsin_min_pos : 0 < Real.sin (Real.pi / (m : ℝ)) :=
    Real.sin_pos_of_pos_of_lt_pi hpi_div_pos (lt_of_le_of_lt hpi_div_le (half_lt_self Real.pi_pos))
  let q : ℤ := Δ / (m : ℤ)
  let r : ℤ := Δ % (m : ℤ)
  have hdiv_eq : (m : ℤ) * q + r = Δ := Int.mul_ediv_add_emod Δ (m : ℤ)
  have hr_nonneg : 0 ≤ r := Int.emod_nonneg Δ (Int.natCast_ne_zero.mpr hm_pos.ne')
  have hr_lt : r < (m : ℤ) := Int.emod_lt_of_pos Δ (Int.natCast_pos.mpr hm_pos)
  have hr_ne : r ≠ 0 := fun hr0 => hndvd (Int.dvd_of_emod_eq_zero hr0)
  have hr_ge1 : (1 : ℤ) ≤ r := by omega
  have hsin_sq_eq : Real.sin (Real.pi * (Δ : ℝ) / (m : ℝ)) ^ 2 =
      Real.sin (Real.pi * (r : ℝ) / (m : ℝ)) ^ 2 := by
    have harg : Real.pi * (Δ : ℝ) / (m : ℝ) = Real.pi * (r : ℝ) / (m : ℝ) + (q : ℝ) * Real.pi := by
      have hcast : (Δ : ℝ) = (m : ℝ) * (q : ℝ) + (r : ℝ) := by exact_mod_cast hdiv_eq.symm
      rw [hcast]; field_simp [hm_ne]; ring
    rw [harg, Real.sin_add_int_mul_pi]
    rcases Int.even_or_odd q with ⟨k, hk⟩ | ⟨k, hk⟩
    · have : (-1 : ℝ) ^ q = 1 := by
        rw [hk]; have : (k + k : ℤ) = 2 * k := by ring
        rw [this, zpow_mul]; norm_num
      rw [this, one_mul]
    · have : (-1 : ℝ) ^ q = -1 := by
        rw [hk, zpow_add₀ (by norm_num : (-1 : ℝ) ≠ 0), zpow_mul]; norm_num
      rw [this]; ring
  rw [hsin_sq_eq]
  refine ⟨sq_pos_of_pos hsin_min_pos, ?_⟩
  by_cases hhalf : (2 : ℤ) * r ≤ (m : ℤ)
  · have h1 : Real.pi / (m : ℝ) ≤ Real.pi * (r : ℝ) / (m : ℝ) := by
      have hr1 : (1 : ℝ) ≤ (r : ℝ) := by exact_mod_cast hr_ge1
      have : Real.pi * 1 / (m : ℝ) ≤ Real.pi * (r : ℝ) / (m : ℝ) :=
        div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_left hr1 Real.pi_pos.le) hm_r.le
      simpa using this
    have h2 : Real.pi * (r : ℝ) / (m : ℝ) ≤ Real.pi / 2 := by
      have hr2 : 2 * (r : ℝ) ≤ (m : ℝ) := by exact_mod_cast hhalf
      rw [div_le_div_iff₀ hm_r (by positivity : (0 : ℝ) < 2)]; nlinarith [Real.pi_pos]
    have hmono := Real.sin_le_sin_of_le_of_le_pi_div_two
      (le_trans (by linarith [Real.pi_pos]) hpi_div_pos.le) h2 h1
    nlinarith [hsin_min_pos]
  · let s : ℤ := (m : ℤ) - r
    have hs_ge1 : (1 : ℤ) ≤ s := by omega
    have hs_half : (2 : ℤ) * s ≤ (m : ℤ) := by omega
    have hsym : Real.sin (Real.pi * (r : ℝ) / (m : ℝ)) = Real.sin (Real.pi * (s : ℝ) / (m : ℝ)) := by
      have hs_r : (s : ℝ) = (m : ℝ) - (r : ℝ) := by exact_mod_cast rfl
      have harg : Real.pi * (s : ℝ) / (m : ℝ) = Real.pi - Real.pi * (r : ℝ) / (m : ℝ) := by
        rw [hs_r]; field_simp [hm_ne]
      rw [harg, Real.sin_pi_sub]
    rw [hsym]
    have h1 : Real.pi / (m : ℝ) ≤ Real.pi * (s : ℝ) / (m : ℝ) := by
      have hs1 : (1 : ℝ) ≤ (s : ℝ) := by exact_mod_cast hs_ge1
      have : Real.pi * 1 / (m : ℝ) ≤ Real.pi * (s : ℝ) / (m : ℝ) :=
        div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_left hs1 Real.pi_pos.le) hm_r.le
      simpa using this
    have h2 : Real.pi * (s : ℝ) / (m : ℝ) ≤ Real.pi / 2 := by
      have hs2 : 2 * (s : ℝ) ≤ (m : ℝ) := by exact_mod_cast hs_half
      rw [div_le_div_iff₀ hm_r (by positivity : (0 : ℝ) < 2)]; nlinarith [Real.pi_pos]
    have hmono := Real.sin_le_sin_of_le_of_le_pi_div_two
      (le_trans (by linarith [Real.pi_pos]) hpi_div_pos.le) h2 h1
    nlinarith [hsin_min_pos]

private lemma sin_sq_antitone_max {m m_max : ℕ} (hm : 2 ≤ m) (hle : m ≤ m_max) :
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
  have hmono := Real.sin_le_sin_of_le_of_le_pi_div_two
    (le_trans (by linarith [Real.pi_pos]) (div_pos Real.pi_pos hmax_pos).le) h2 h1
  exact ⟨sq_pos_of_pos hpos_max, by nlinarith⟩

private lemma airyTrans_bounds_rj12 {γ : ℝ} (hγ0 : 0 < γ) (hγ1 : γ < 1) (θ : ℝ) :
    0 < airyTrans γ θ ∧ airyTrans γ θ ≤ 1 := by
  unfold airyTrans
  have hnum : 0 < (1 - γ) ^ 2 := sq_pos_of_pos (by linarith)
  have hden : 0 < (1 - γ) ^ 2 + 4 * γ * Real.sin (θ / 2) ^ 2 := by positivity
  exact ⟨div_pos hnum hden, (div_le_one hden).mpr (by linarith [show 0 ≤ 4 * γ * Real.sin (θ / 2) ^ 2 by positivity])⟩

/-- Full-Comb Byzantine Fault Tolerance under Living `clrDrift`:
even when entire combs `Hᶜ` are jammed with worst-case colluding phases `ψ`, redundancy margin
`a` and Airy sharpness `(a + 1)(1 - ε) > |Hᶜ|` guarantee `clrDrift < 0` on every false global
frequency `N ≠ N*` in `|N - N*| < X` while `N*` stays strictly supercritical (`> 4/r`). -/
theorem vernier_byzantine_comb_fault_tolerance
    {L : ℕ} (hL : 0 < L) {γ η r : ℝ} (hγ0 : 0 < γ) (hγ1 : γ < 1) (hη : 0 < η) (hr : 0 < r)
    {m : Fin L → ℕ} (hm : ∀ l, 2 ≤ m l) (hcop : Pairwise (Nat.Coprime on m))
    {m_max : ℕ} (hm_max : ∀ l, m l ≤ m_max)
    (H : Finset (Fin L)) (X a : ℕ) (ha_le : a + 1 ≤ H.card)
    (hred : ∀ S : Finset (Fin L), S ⊆ H → H.card - a ≤ S.card → X ≤ ∏ l ∈ S, m l)
    (N_star : ℤ) (ψ : Fin L → ℝ) :
    let eps : ℝ := (1 - γ) ^ 2 / ((1 - γ) ^ 2 + 4 * γ * Real.sin (Real.pi / (m_max : ℝ)) ^ 2)
    let false_ceil : ℝ :=
      (((H.card - (a + 1) + Hᶜ.card : ℕ) : ℝ) + ((a + 1 : ℕ) : ℝ) * eps) / (L : ℝ)
    ((H.card : ℝ) / (L : ℝ) ≤ vernierByzantineAvg γ m H N_star ψ N_star) ∧
    (∀ N : ℤ, N ≠ N_star → (N - N_star).natAbs < X →
      vernierByzantineAvg γ m H N_star ψ N ≤ false_ceil) ∧
    ((Hᶜ.card : ℝ) + ((a + 1 : ℕ) : ℝ) * eps < ((a + 1 : ℕ) : ℝ) →
      false_ceil < (H.card : ℝ) / (L : ℝ)) ∧
    (false_ceil < 4 / r → 4 / r < (H.card : ℝ) / (L : ℝ) →
      4 / r < vernierByzantineAvg γ m H N_star ψ N_star ∧
      (∀ N : ℤ, N ≠ N_star → (N - N_star).natAbs < X →
        vernierByzantineAvg γ m H N_star ψ N < 4 / r ∧
        (∀ K : ℝ, 0 < K → clrDrift η r (vernierByzantineAvg γ m H N_star ψ N) K < 0))) := by
  intro eps false_ceil
  have hL_r : (0 : ℝ) < (L : ℝ) := Nat.cast_pos.mpr hL
  have hl0 : Fin L := ⟨0, hL⟩
  have hanti0 := sin_sq_antitone_max (hm hl0) (hm_max hl0)
  have hnum_pos : 0 < (1 - γ) ^ 2 := sq_pos_of_pos (by linarith)
  have hden_max_pos : 0 < (1 - γ) ^ 2 + 4 * γ * Real.sin (Real.pi / (m_max : ℝ)) ^ 2 := by positivity
  have heps_lt1 : eps < 1 := by
    dsimp only [eps]; rw [div_lt_one hden_max_pos]; nlinarith [hanti0.1]
  have htrue_ge : (H.card : ℝ) / (L : ℝ) ≤ vernierByzantineAvg γ m H N_star ψ N_star := by
    unfold vernierByzantineAvg
    apply div_le_div_of_nonneg_right _ hL_r.le
    have hH_sum : (∑ l ∈ H, airyTrans γ (2 * Real.pi * ((N_star - N_star : ℤ) : ℝ) / (m l : ℝ))) =
        (H.card : ℝ) := by
      have hterm : ∀ l ∈ H, airyTrans γ (2 * Real.pi * ((N_star - N_star : ℤ) : ℝ) / (m l : ℝ)) = 1 := by
        intro l _; unfold airyTrans; simp [hnum_pos.ne']
      rw [Finset.sum_congr rfl hterm, Finset.sum_const, nsmul_eq_mul, mul_one]
    have hB_nn : 0 ≤ ∑ l ∈ Hᶜ, airyTrans γ (2 * Real.pi * (N_star : ℝ) / (m l : ℝ) - ψ l) :=
      Finset.sum_nonneg fun l _ => (airyTrans_bounds_rj12 hγ0 hγ1 _).1.le
    linarith
  have hfalse_le : ∀ N : ℤ, N ≠ N_star → (N - N_star).natAbs < X →
      vernierByzantineAvg γ m H N_star ψ N ≤ false_ceil := by
    intro N hne hltX
    let Δ : ℤ := N - N_star
    have hΔ_pos : 0 < Δ.natAbs := Int.natAbs_pos.mpr (sub_ne_zero.mpr hne)
    let S_hit : Finset (Fin L) := H.filter fun l => ((m l : ℕ) : ℤ) ∣ Δ
    let S_miss : Finset (Fin L) := H.filter fun l => ¬ (((m l : ℕ) : ℤ) ∣ Δ)
    have hhit_lt : S_hit.card < H.card - a := by
      by_contra hge; push Not at hge
      have hprod_geX : X ≤ ∏ l ∈ S_hit, m l := hred S_hit (Finset.filter_subset _ H) hge
      have hprod_int : (∏ l ∈ S_hit, (m l : ℤ)) ∣ Δ := by
        refine Finset.prod_dvd_of_coprime ?_ ?_
        · intro i _ j _ hij; exact Nat.Coprime.isCoprime (hcop hij)
        · intro l hl; exact (Finset.mem_filter.mp hl).2
      have hprod_dvd : (∏ l ∈ S_hit, m l) ∣ Δ.natAbs :=
        Int.natCast_dvd.mp (by simpa [Nat.cast_prod] using hprod_int)
      have hle := Nat.le_of_dvd hΔ_pos hprod_dvd
      omega
    have hpart : S_hit.card + S_miss.card = H.card := by
      simpa [S_hit, S_miss] using
        Finset.card_filter_add_card_filter_not (s := H) (p := fun l => ((m l : ℕ) : ℤ) ∣ Δ)
    have hmiss_ge : a + 1 ≤ S_miss.card := by omega
    have hH_split := (Finset.sum_filter_add_sum_filter_not H (fun l => ((m l : ℕ) : ℤ) ∣ Δ)
      (fun l => airyTrans γ (2 * Real.pi * (Δ : ℝ) / (m l : ℝ)))).symm
    have hhit_sum : (∑ l ∈ S_hit, airyTrans γ (2 * Real.pi * (Δ : ℝ) / (m l : ℝ))) ≤ (S_hit.card : ℝ) := by
      simpa using (Finset.sum_le_sum fun l (_ : l ∈ S_hit) => (airyTrans_bounds_rj12 hγ0 hγ1 (2 * Real.pi * (Δ : ℝ) / (m l : ℝ))).2)
    have hmiss_sum : (∑ l ∈ S_miss, airyTrans γ (2 * Real.pi * (Δ : ℝ) / (m l : ℝ))) ≤ (S_miss.card : ℝ) * eps := by
      have hterm : ∀ l ∈ S_miss, airyTrans γ (2 * Real.pi * (Δ : ℝ) / (m l : ℝ)) ≤ eps := by
        intro l hl
        have hsep := sin_sq_lower_not_dvd (hm l) (Finset.mem_filter.mp hl).2
        have hanti := sin_sq_antitone_max (hm l) (hm_max l)
        have hsin_le : Real.sin (Real.pi / (m_max : ℝ)) ^ 2 ≤
            Real.sin ((2 * Real.pi * (Δ : ℝ) / (m l : ℝ)) / 2) ^ 2 := by
          have : (2 * Real.pi * (Δ : ℝ) / (m l : ℝ)) / 2 = Real.pi * (Δ : ℝ) / (m l : ℝ) := by ring
          rw [this]; exact le_trans hanti.2 hsep.2
        unfold airyTrans; dsimp only [eps]
        exact div_le_div_of_nonneg_left hnum_pos.le hden_max_pos (by nlinarith)
      simpa [Finset.sum_const, nsmul_eq_mul] using Finset.sum_le_sum hterm
    have hB_sum : (∑ l ∈ Hᶜ, airyTrans γ (2 * Real.pi * (N : ℝ) / (m l : ℝ) - ψ l)) ≤ (Hᶜ.card : ℝ) := by
      simpa using (Finset.sum_le_sum fun l (_ : l ∈ Hᶜ) => (airyTrans_bounds_rj12 hγ0 hγ1 (2 * Real.pi * (N : ℝ) / (m l : ℝ) - ψ l)).2)
    have hcomb : (S_hit.card : ℝ) + (S_miss.card : ℝ) * eps ≤
        ((H.card - (a + 1) : ℕ) : ℝ) + ((a + 1 : ℕ) : ℝ) * eps := by
      have hsum_c : (S_hit.card : ℝ) + (S_miss.card : ℝ) = (H.card : ℝ) := by exact_mod_cast hpart
      have hsub_c : ((H.card - (a + 1) : ℕ) : ℝ) = (H.card : ℝ) - ((a + 1 : ℕ) : ℝ) := Nat.cast_sub ha_le
      have hmiss_r : ((a + 1 : ℕ) : ℝ) ≤ (S_miss.card : ℝ) := by exact_mod_cast hmiss_ge
      nlinarith
    unfold vernierByzantineAvg; dsimp only [false_ceil]
    apply div_le_div_of_nonneg_right _ hL_r.le
    have hcast_add : ((H.card - (a + 1) + Hᶜ.card : ℕ) : ℝ) =
        ((H.card - (a + 1) : ℕ) : ℝ) + (Hᶜ.card : ℝ) := by push_cast; ring
    dsimp only [Δ] at hH_split hhit_sum hmiss_sum
    linarith
  have hstrict : (Hᶜ.card : ℝ) + ((a + 1 : ℕ) : ℝ) * eps < ((a + 1 : ℕ) : ℝ) →
      false_ceil < (H.card : ℝ) / (L : ℝ) := by
    intro hmargin
    dsimp only [false_ceil]
    apply div_lt_div_of_pos_right _ hL_r
    rw [Nat.cast_add, Nat.cast_sub ha_le]
    linarith
  have hclr : false_ceil < 4 / r → 4 / r < (H.card : ℝ) / (L : ℝ) →
      4 / r < vernierByzantineAvg γ m H N_star ψ N_star ∧
      (∀ N : ℤ, N ≠ N_star → (N - N_star).natAbs < X →
        vernierByzantineAvg γ m H N_star ψ N < 4 / r ∧
        (∀ K : ℝ, 0 < K → clrDrift η r (vernierByzantineAvg γ m H N_star ψ N) K < 0)) := by
    intro hcl htg
    refine ⟨lt_of_lt_of_le htg htrue_ge, ?_⟩
    intro N hne hltX
    have hlt := lt_of_le_of_lt (hfalse_le N hne hltX) hcl
    refine ⟨hlt, ?_⟩
    intro K hK
    have hR0_pos := R0_pos_of_pos K hK
    have hR0_half := R0_lt_half hK
    have h1 := mul_lt_mul_of_pos_right hlt hR0_pos
    have h2 := mul_lt_mul_of_pos_left hR0_half (by positivity : 0 < 4 / r)
    have h3 : (4 / r) * (K / 2) = 2 * K / r := by ring
    unfold clrDrift
    exact mul_neg_of_pos_of_neg hη (by linarith)
  exact ⟨htrue_ge, hfalse_le, hstrict, hclr⟩

/-! ## Section 4: The Exact Classical Resolution Horizon (Debye–Waller Jitter & Rayleigh Blur) -/

/-- Debye–Waller Gaussian phase-jitter coherence factor `exp(-(2π N f_base σ_t)² / 2)`. -/
def debyeWallerCoh (N f_base σ_t : ℝ) : ℝ :=
  Real.exp (-((2 * Real.pi * N * f_base * σ_t) ^ 2) / 2)

/-- Exact analytical `CliffordCLR` Debye–Waller critical resolution horizon
`N_max(σ_t, f_base, r) = √(2 log(r / 4)) / (2π f_base σ_t)`. -/
def debyeWallerHorizon (σ_t f_base r : ℝ) : ℝ :=
  Real.sqrt (2 * Real.log (r / 4)) / (2 * Real.pi * f_base * σ_t)

/-- Exact Classical Debye–Waller / `CliffordCLR` Resolution Wall Theorem:
1. `N_max > 0` for all `r > 4, f_base > 0, σ_t > 0`.
2. **Exact Phase-Transition Biconditional:** for `N > 0`,
   - `N < N_max ↔ 4 / r < debyeWallerCoh N f_base σ_t` (supercritical living lock),
   - `N_max < N ↔ debyeWallerCoh N f_base σ_t < 4 / r` (sub-threshold starvation wall).
3. For every `N > N_max` and all `K > 0`, `clrDrift η r (debyeWallerCoh N f_base σ_t) K < 0`
   (sharp physical cutoff!).
4. **Closed-Loop Common-Mode Jitter Cancellation:** reducing effective timing jitter by `κ > 1`
   (`σ_t → σ_t / κ`) expands the exact critical horizon linearly by `κ`:
   `N_max(σ_t / κ, f_base, r) = κ * N_max(σ_t, f_base, r) > N_max(σ_t, f_base, r)`. -/
theorem debye_waller_gaussian_jitter_clr_horizon
    {σ_t f_base η r : ℝ} (hσ : 0 < σ_t) (hf : 0 < f_base) (hη : 0 < η) (hr : 4 < r) :
    0 < debyeWallerHorizon σ_t f_base r ∧
    (∀ N : ℝ, 0 < N →
      (N < debyeWallerHorizon σ_t f_base r ↔ 4 / r < debyeWallerCoh N f_base σ_t) ∧
      (debyeWallerHorizon σ_t f_base r < N ↔ debyeWallerCoh N f_base σ_t < 4 / r)) ∧
    (∀ N : ℝ, debyeWallerHorizon σ_t f_base r < N →
      ∀ K : ℝ, 0 < K → clrDrift η r (debyeWallerCoh N f_base σ_t) K < 0) ∧
    (∀ κ : ℝ, 1 < κ →
      debyeWallerHorizon (σ_t / κ) f_base r = κ * debyeWallerHorizon σ_t f_base r ∧
      debyeWallerHorizon σ_t f_base r < debyeWallerHorizon (σ_t / κ) f_base r) := by
  have hr_pos : 0 < r := by linarith
  have hr4_gt1 : 1 < r / 4 := (one_lt_div (by positivity : (0 : ℝ) < 4)).mpr hr
  have hlog_pos : 0 < Real.log (r / 4) := Real.log_pos hr4_gt1
  have h2log_pos : 0 < 2 * Real.log (r / 4) := by linarith
  have hsqrt_pos : 0 < Real.sqrt (2 * Real.log (r / 4)) := Real.sqrt_pos.mpr h2log_pos
  have hden_pos : 0 < 2 * Real.pi * f_base * σ_t := by positivity
  have hNmax_pos : 0 < debyeWallerHorizon σ_t f_base r := div_pos hsqrt_pos hden_pos
  have h4r_pos : 0 < 4 / r := div_pos (by positivity) hr_pos
  have hlog_inv : Real.log (4 / r) = -Real.log (r / 4) := by
    have hinv : (4 / r : ℝ) = (r / 4)⁻¹ := by field_simp [hr_pos.ne']
    rw [hinv, Real.log_inv]
  have hbicond : ∀ N : ℝ, 0 < N →
      (N < debyeWallerHorizon σ_t f_base r ↔ 4 / r < debyeWallerCoh N f_base σ_t) ∧
      (debyeWallerHorizon σ_t f_base r < N ↔ debyeWallerCoh N f_base σ_t < 4 / r) := by
    intro N hN
    let x : ℝ := 2 * Real.pi * N * f_base * σ_t
    have hx_pos : 0 < x := by positivity
    have hx_eq : N * (2 * Real.pi * f_base * σ_t) = x := by dsimp only [x]; ring
    constructor
    · -- N < N_max ↔ 4/r < exp(-x²/2)
      unfold debyeWallerHorizon debyeWallerCoh
      rw [lt_div_iff₀ hden_pos, hx_eq]
      rw [← Real.log_lt_log_iff h4r_pos (Real.exp_pos _), Real.log_exp, hlog_inv]
      have hsq : x < Real.sqrt (2 * Real.log (r / 4)) ↔ x ^ 2 < 2 * Real.log (r / 4) := by
        constructor
        · intro hlt
          have h1 : x ^ 2 < Real.sqrt (2 * Real.log (r / 4)) ^ 2 := by nlinarith
          rwa [Real.sq_sqrt h2log_pos.le] at h1
        · intro hsq
          have h1 : Real.sqrt (x ^ 2) < Real.sqrt (2 * Real.log (r / 4)) :=
            Real.sqrt_lt_sqrt (sq_nonneg x) hsq
          rwa [Real.sqrt_sq hx_pos.le] at h1
      rw [hsq]
      constructor <;> intro h <;> linarith
    · -- N_max < N ↔ exp(-x²/2) < 4/r
      unfold debyeWallerHorizon debyeWallerCoh
      rw [div_lt_iff₀ hden_pos, hx_eq]
      rw [← Real.log_lt_log_iff (Real.exp_pos _) h4r_pos, Real.log_exp, hlog_inv]
      have hsq : Real.sqrt (2 * Real.log (r / 4)) < x ↔ 2 * Real.log (r / 4) < x ^ 2 := by
        constructor
        · intro hlt
          have h1 : Real.sqrt (2 * Real.log (r / 4)) ^ 2 < x ^ 2 := by nlinarith
          rwa [Real.sq_sqrt h2log_pos.le] at h1
        · intro hsq
          have h1 : Real.sqrt (2 * Real.log (r / 4)) < Real.sqrt (x ^ 2) :=
            Real.sqrt_lt_sqrt h2log_pos.le hsq
          rwa [Real.sqrt_sq hx_pos.le] at h1
      rw [hsq]
      constructor <;> intro h <;> linarith
  refine ⟨hNmax_pos, hbicond, ?_, ?_⟩
  · intro N hgt K hK
    have hN_pos : 0 < N := lt_trans hNmax_pos hgt
    have hcoh_lt : debyeWallerCoh N f_base σ_t < 4 / r := (hbicond N hN_pos).2.mp hgt
    have hR0_pos := R0_pos_of_pos K hK
    have hR0_half := R0_lt_half hK
    have h1 := mul_lt_mul_of_pos_right hcoh_lt hR0_pos
    have h2 := mul_lt_mul_of_pos_left hR0_half h4r_pos
    have h3 : (4 / r) * (K / 2) = 2 * K / r := by ring
    unfold clrDrift
    exact mul_neg_of_pos_of_neg hη (by linarith)
  · intro κ hκ
    have hκ_pos : 0 < κ := by linarith
    have heq : debyeWallerHorizon (σ_t / κ) f_base r = κ * debyeWallerHorizon σ_t f_base r := by
      unfold debyeWallerHorizon
      field_simp [hden_pos.ne', hκ_pos.ne']
    refine ⟨heq, ?_⟩
    rw [heq]
    nlinarith [hNmax_pos]

/-- Exact Rayleigh Time-Bandwidth Dirichlet Kernel Zero & Sub-Rayleigh Blur Floor:
1. At Rayleigh separation `Δf = 1 / T` (`T ≥ 2`), the coherent sum `(1/T) ∑_{k=0}^{T-1} e^{2π i k Δf}`
   vanishes identically (`= 0`).
2. For sub-Rayleigh separation `0 ≤ Δf ≤ 1 / (6 T)` (`T ≥ 1`), every sample phase sits inside
   `[0, π / 3]`, forcing both the real overlap and complex norm to stay `≥ 1 / 2` (proving finite
   observation duration `T` cannot resolve arbitrarily close frequencies without blur!). -/
theorem rayleigh_dirichlet_kernel_zero_and_subrayleigh_floor :
    (∀ (T : ℕ), 2 ≤ T →
      (∑ k ∈ Finset.range T,
        Complex.exp (((2 * Real.pi * (k : ℝ) / (T : ℝ)) : ℝ) * Complex.I)) / (T : ℂ) = 0) ∧
    (∀ (T : ℕ) (Δf : ℝ), 1 ≤ T → 0 ≤ Δf → Δf ≤ 1 / (6 * (T : ℝ)) →
      1 / 2 ≤ ((∑ k ∈ Finset.range T,
        Complex.exp (((2 * Real.pi * (k : ℝ) * Δf) : ℝ) * Complex.I)) / (T : ℂ)).re ∧
      1 / 2 ≤ ‖(∑ k ∈ Finset.range T,
        Complex.exp (((2 * Real.pi * (k : ℝ) * Δf) : ℝ) * Complex.I)) / (T : ℂ)‖) := by
  refine ⟨?_, ?_⟩
  · intro T hT
    have h := comb_tooth_discrete_orthogonality_and_peak hT 1 0
    have hndvd : ¬ ((T : ℤ) ∣ (1 : ℤ)) := by
      intro hdvd
      have hle : T ≤ 1 := Nat.le_of_dvd one_pos (Int.ofNat_dvd.mp hdvd)
      omega
    simp only [sub_zero, Int.cast_one, mul_one] at h
    rw [if_neg hndvd] at h
    exact h
  · intro T Δf hT hΔ0 hΔle
    have hT_pos : (0 : ℝ) < (T : ℝ) := Nat.cast_pos.mpr (by omega)
    have hre_eq : ((∑ k ∈ Finset.range T,
        Complex.exp (((2 * Real.pi * (k : ℝ) * Δf) : ℝ) * Complex.I)) / (T : ℂ)).re =
        (∑ k ∈ Finset.range T, Real.cos (2 * Real.pi * (k : ℝ) * Δf)) / (T : ℝ) := by
      rw [← Complex.ofReal_natCast, Complex.div_ofReal_re, Complex.re_sum]
      congr 1
      refine Finset.sum_congr rfl fun k _ => ?_
      exact Complex.exp_ofReal_mul_I_re _
    have hterm_ge : ∀ k ∈ Finset.range T, (1 / 2 : ℝ) ≤ Real.cos (2 * Real.pi * (k : ℝ) * Δf) := by
      intro k hk
      have hk_lt : k < T := Finset.mem_range.mp hk
      have hk_r : (k : ℝ) ≤ (T : ℝ) := by exact_mod_cast hk_lt.le
      have harg_nn : 0 ≤ 2 * Real.pi * (k : ℝ) * Δf := by positivity
      have harg_le_pi3 : 2 * Real.pi * (k : ℝ) * Δf ≤ Real.pi / 3 := by
        have h1 : (k : ℝ) * Δf ≤ (T : ℝ) * (1 / (6 * (T : ℝ))) :=
          mul_le_mul hk_r hΔle hΔ0 hT_pos.le
        have h2 : 2 * Real.pi * ((k : ℝ) * Δf) ≤ 2 * Real.pi * ((T : ℝ) * (1 / (6 * (T : ℝ)))) :=
          mul_le_mul_of_nonneg_left h1 (by positivity)
        have h3 : 2 * Real.pi * ((T : ℝ) * (1 / (6 * (T : ℝ)))) = Real.pi / 3 := by
          field_simp [hT_pos.ne']
          ring
        linarith
      have hpi3_le_pi : Real.pi / 3 ≤ Real.pi := by linarith [Real.pi_pos]
      have hcos_mono : Real.cos (Real.pi / 3) ≤ Real.cos (2 * Real.pi * (k : ℝ) * Δf) :=
        Real.cos_le_cos_of_nonneg_of_le_pi harg_nn hpi3_le_pi harg_le_pi3
      rw [Real.cos_pi_div_three] at hcos_mono
      exact hcos_mono
    have hsum_ge : (T : ℝ) * (1 / 2 : ℝ) ≤ ∑ k ∈ Finset.range T, Real.cos (2 * Real.pi * (k : ℝ) * Δf) := by
      have h1 : (∑ _k ∈ Finset.range T, (1 / 2 : ℝ)) ≤
          ∑ k ∈ Finset.range T, Real.cos (2 * Real.pi * (k : ℝ) * Δf) :=
        Finset.sum_le_sum hterm_ge
      simpa [Finset.sum_const, Finset.card_range, nsmul_eq_mul] using h1
    have hre_ge : 1 / 2 ≤ ((∑ k ∈ Finset.range T,
        Complex.exp (((2 * Real.pi * (k : ℝ) * Δf) : ℝ) * Complex.I)) / (T : ℂ)).re := by
      rw [hre_eq, le_div_iff₀ hT_pos]
      linarith
    exact ⟨hre_ge, le_trans hre_ge (Complex.re_le_norm _)⟩

/-! ## Section 5: Continuous Airy Medium-Stretch Lock, Overtone Extinction, Maxwell Bridge & Holm Bounds -/

/-- Exact Zero-DC Poisson-normalized Fabry–Pérot Airy kernel
`A₀(γ, θ) = ((1 - γ) / (2 γ)) * ((1 - γ²) / ((1 - γ)² + 4 γ sin²(θ/2)) - 1)`,
with exact zero mean over `[0, 2π]` and exact unit peak `A₀(γ, 2π d) = 1`. -/
def airyZeroDC (γ θ : ℝ) : ℝ :=
  ((1 - γ) / (2 * γ)) * ((1 - γ ^ 2) / ((1 - γ) ^ 2 + 4 * γ * Real.sin (θ / 2) ^ 2) - 1)

/-- Continuous Airy Medium-Stretch Clock Lock & Multi-Bounce Overtone Extinction:
1. `airyZeroDC` satisfies `∂A₀/∂θ = -(1 - γ)(1 - γ²) sin θ / D(θ)²` and exact unit equilibrium
   `A₀(γ, 2π d) = 1` at every integer harmonic `2π d`.
2. In multi-bounce overtone inhibition, any harmonic overtone whose net inhibited coherence drops
   strictly below `4 / r` satisfies `clrDrift < 0` for all `K > 0` (exponential extinction), while
   every uninhibited independent fundamental at `c = 1` stays strictly supercritical (`> 4 / r`). -/
theorem airy_clock_stretch_lock_and_overtone_extinction
    {γ η r : ℝ} (hγ0 : 0 < γ) (hγ1 : γ < 1) (hη : 0 < η) (hr : 4 < r) :
    (∀ θ : ℝ,
      HasDerivAt (airyZeroDC γ)
        (-(1 - γ) * (1 - γ ^ 2) * Real.sin θ /
          ((1 - γ) ^ 2 + 4 * γ * Real.sin (θ / 2) ^ 2) ^ 2) θ) ∧
    (∀ d : ℤ, airyZeroDC γ (2 * Real.pi * (d : ℝ)) = 1) ∧
    (∀ (c_over : ℝ), c_over < 4 / r →
      ∀ K : ℝ, 0 < K → clrDrift η r c_over K < 0) ∧
    (∀ K : ℝ, 0 < K → 2 * K / r < Foundation.Bessel.R0 K → 0 < clrDrift η r 1 K) := by
  have h1mγ : 0 < 1 - γ := by linarith
  have hr_pos : 0 < r := by linarith
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro θ
    let D : ℝ → ℝ := fun x => (1 - γ) ^ 2 + 4 * γ * Real.sin (x / 2) ^ 2
    have hD_pos : 0 < D θ := by dsimp only [D]; positivity
    have hhalf : HasDerivAt (fun x : ℝ => x / 2) (1 / 2) θ := by
      simpa using (hasDerivAt_id θ).div_const 2
    have hsin : HasDerivAt (fun x : ℝ => Real.sin (x / 2)) (Real.cos (θ / 2) * (1 / 2)) θ := by
      simpa [Function.comp_def] using (Real.hasDerivAt_sin (θ / 2)).comp θ hhalf
    have hsq : HasDerivAt (fun x : ℝ => Real.sin (x / 2) ^ 2)
        (2 * Real.sin (θ / 2) * (Real.cos (θ / 2) * (1 / 2))) θ := by
      convert hsin.pow 2 using 1
      ring
    have hD_deriv : HasDerivAt D (2 * γ * Real.sin θ) θ := by
      have h1 : HasDerivAt D (4 * γ * (2 * Real.sin (θ / 2) * (Real.cos (θ / 2) * (1 / 2)))) θ := by
        simpa [D] using (hsq.const_mul (4 * γ)).const_add ((1 - γ) ^ 2)
      convert h1 using 1
      have h2sin : Real.sin θ = 2 * Real.sin (θ / 2) * Real.cos (θ / 2) := by
        have := Real.sin_two_mul (θ / 2)
        have h2 : 2 * (θ / 2) = θ := by ring
        rwa [h2] at this
      rw [h2sin]; ring
    have hfrac : HasDerivAt (fun x => (1 - γ ^ 2) / D x - 1)
        (-((1 - γ ^ 2) * (2 * γ * Real.sin θ)) / D θ ^ 2) θ := by
      have hinv := hD_deriv.inv hD_pos.ne'
      have hmul := (hinv.const_mul (1 - γ ^ 2)).sub_const 1
      convert hmul using 1
      ring
    have hfull := hfrac.const_mul ((1 - γ) / (2 * γ))
    convert hfull using 1
    dsimp only [D]
    field_simp [hγ0.ne']
  · intro d
    unfold airyZeroDC
    have harg : 2 * Real.pi * (d : ℝ) / 2 = (d : ℝ) * Real.pi := by ring
    rw [harg, Real.sin_int_mul_pi]
    field_simp [h1mγ.ne', hγ0.ne']
    ring
  · intro c_over hc K hK
    have hR0_pos := R0_pos_of_pos K hK
    have hR0_half := R0_lt_half hK
    have h1 := mul_lt_mul_of_pos_right hc hR0_pos
    have h2 := mul_lt_mul_of_pos_left hR0_half (by positivity : 0 < 4 / r)
    have h3 : (4 / r) * (K / 2) = 2 * K / r := by ring
    unfold clrDrift
    exact mul_neg_of_pos_of_neg hη (by linarith)
  · intro K _hK hR0
    unfold clrDrift; rw [one_mul]
    exact mul_pos hη (by linarith)

/-- Direct Maxwell Multi-Scale Equal-Block Bridge (`Foundation.Rung0.MaxwellOrganogenesisAndScaleLaws`). -/
theorem maxwell_comb_block_scale_bridge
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

/-- Exact conservative `Nat.choose` Holm–Bonferroni sign-test bounds for R-J12 (`n = 24, m = 5`
and `n = 16, m = 6`). -/
theorem sign_test_holm_rank1_bounds_rj12 :
    (5 : ℚ) * ((Nat.choose 24 0 : ℚ) / (2 ^ 24 : ℚ)) < (1 : ℚ) / 1000000 ∧
    (5 : ℚ) * (((Nat.choose 24 0 + Nat.choose 24 1 : ℕ) : ℚ) / (2 ^ 24 : ℚ)) < (1 : ℚ) / 100000 ∧
    (5 : ℚ) * (((Nat.choose 24 0 + Nat.choose 24 1 + Nat.choose 24 2 + Nat.choose 24 3 : ℕ) : ℚ) / (2 ^ 24 : ℚ)) < (1 : ℚ) / 1000 ∧
    (6 : ℚ) * ((Nat.choose 16 0 : ℚ) / (2 ^ 16 : ℚ)) < (1 : ℚ) / 10000 ∧
    (6 : ℚ) * (((Nat.choose 16 0 + Nat.choose 16 1 : ℕ) : ℚ) / (2 ^ 16 : ℚ)) < (2 : ℚ) / 1000 ∧
    (6 : ℚ) * (((Nat.choose 16 0 + Nat.choose 16 1 + Nat.choose 16 2 : ℕ) : ℚ) / (2 ^ 16 : ℚ)) < (2 : ℚ) / 100 := by
  norm_num [Nat.choose]

end

end Platonic.VernierCombPeriodResonance
