import Mathlib
import Foundation.Rung0_Substrate.Bessel
import Foundation.Rung0_Substrate.CLR
import Foundation.Rung0_Substrate.JointCoherenceAscent
import Foundation.Rung0_Substrate.JointCoherenceAscentExtensions
import Foundation.Rung0_Substrate.SettledLattice
import Foundation.Rung0_Substrate.ZeroNNFrontierTheorems
import Foundation.Rung0_Substrate.FaithfulGaugeCoherenceCapital

/-!
# R-J6 Formal Proof Packet — The Living Harmonic Wave Sieve (`LivingWaveSieve.lean`)

Directly imports `Foundation` (`18f6765b378fb3f6eda61cf53f9e10a4984bac7b`) and proves 14
machine-checked declarations (`0 sorry`, standard axioms `[propext, Classical.choice, Quot.sound]`
only) establishing the mathematical laws tested across Gates 1–4 of Experiment R-J6:

1. **Lossless Fabry–Pérot / Airy Cavity Transmittance & Zero-DC Alignment Kernel:**
   - `airyDenom_pos`: Strict positivity `0 < 1 - 2 γ cos θ + γ²` for all `γ ∈ (-1, 1)` and `θ ∈ ℝ`.
   - `airyZeroDC_at_zero_eq_cos`: At zero mirror reflectivity `γ = 0`, `airyZeroDC 0 θ = cos θ`.
   - `airy_affine_bridge_and_bounds`: Exact affine bridge `(1 + γ) airyPos γ θ - (1 - γ) = 2 γ airyZeroDC γ θ`
     and sharp bounds `-(1 - γ)/(1 + γ) ≤ airyZeroDC γ θ ≤ 1`, `0 < airyPos γ θ ≤ 1` for `γ ∈ [0, 1)`.
   - `airy_resonance_iff_cos_eq_one`: Exact peak resonance characterization `airyZeroDC γ θ = 1 ↔ cos θ = 1`.

2. **Subharmonic Divisibility Resonance, Prime Silence & Octave-Aliasing Resolution:**
   - `subharmonic_divisibility_resonance_iff`: For `n : ℕ` and `d > 0`, subharmonic cavity phase
     `2 π n / d` hits constructive peak resonance `airyZeroDC γ (2 π n / d) = 1` iff `d ∣ n`.
   - `prime_subharmonic_strict_silence`: An integer `n ≥ 2` is prime (`Nat.Prime n`) iff every proper
     subharmonic cavity `2 ≤ d < n` is strictly silent (`airyZeroDC γ (2 π n / d) < 1`).
   - `prime_subharmonic_sqrt_cone_iff`: Testing only subharmonic cavities inside the wave-train
     coherence cone `2 ≤ d` with `d * d ≤ n` is already necessary and sufficient for `Nat.Prime n`.
   - `subharmonic_octave_degeneracy_break`: At false octave `ω = 2 ω₀`, both fundamental `cos(ω x)`
     and half-subharmonic `cos((ω/2) x)` collapse to `+1` on all integer wavelengths `x = m λ₀`,
     whereas at true fundamental `ω = ω₀` every odd integer `(2k + 1) λ₀` evaluates to `-1` on `ω/2`.

3. **Symplectic Störmer–Verlet Wave Integrator — Area Preservation & Shadow Hamiltonian:**
   - `stormerVerlet_symplectic_and_shadow_conserved`: Exact unit Jacobian determinant (`det = 1`),
     strict positive-definiteness of `H_mod(q, p)` for `0 < |ω h| < 2`, and exact discrete energy
     invariance `H_mod(q_N, p_N) = H_mod(q_0, p_0)` for all step counts `N : ℕ`.

4. **Waveguide Cascade Composite Extinction, Shifted Re-Nucleation & Blind Conformal Ruler:**
   - `waveguide_cascade_composite_extinction_vs_linear_inclusion`: Upstream prime absorption bounds
     downstream transmittance in `[0, 1]`; sub-threshold composite cavities (`c ≤ c_max < 4 / r`)
     strictly decay under Foundation `clrDrift < 0` while aligned primes amplify (`clrDrift > 0`),
     whereas unthresholded linear positive leaky springs retain positive equilibrium `K_eq = τ c_pos > 0`
     for every `c_pos > 0`.
   - `shifted_clr_medium_shift_reawakening_dichotomy`: At `K = 0`, unshifted `clrDrift` is trapped at
     `0`, whereas shifted-nucleation `shiftedClrDrift` (`k_obs > 0`) re-nucleates iff `c > 0` and
     rejects `c ≤ 0`.
   - `conformal_sl2_blind_multiplicative_ruler`: On any affine integer crystal `x(n) = u₀ + s n` (`s ≠ 0`),
     active multiplicative pairs `n_dst = m n_src` (`m > 0, m ≠ 1`) vanish identically under conformal
     scale `λ = log m` around `u₀`, and `(m x_src - x_dst) / (m - 1) = u₀` recovers the exact zero
     origin and integer coordinates `(x(n) - u₀) / s = n` independent of `s` and window offset.
   - `living_wave_sieve_autonomous_ascent` & `sign_test_holm_rank1_bounds_rj6`: Continuous-time
     autonomous `MonotoneOn` free-capital ascent and exact `Nat.choose` conservative `n = 24` Holm bounds.
-/

namespace Platonic.LivingWaveSieve

open scoped Matrix BigOperators
open Foundation.Rung0
open Foundation.Rung0.JointCoherenceAscent
open Foundation.Rung0.SettledLattice
open Foundation.Rung0.ZeroNNFrontier
open Foundation.Rung0.FaithfulGaugeCoherenceCapital

noncomputable section

/-! ## Section 1: Lossless Fabry–Pérot / Airy Transmittance & Zero-DC Wave Alignment Kernel -/

/-- Fabry–Pérot interference denominator `1 - 2 γ cos θ + γ²`. -/
def airyDenom (γ θ : ℝ) : ℝ :=
  1 - 2 * γ * Real.cos θ + γ ^ 2

/-- Passive lossless Airy cavity transmittance `(1 - γ)² / (1 - 2 γ cos θ + γ²)`. -/
def airyPos (γ θ : ℝ) : ℝ :=
  (1 - γ) ^ 2 / airyDenom γ θ

/-- Smooth zero-DC Fabry–Pérot alignment kernel `(1 - γ)(cos θ - γ) / (1 - 2 γ cos θ + γ²)`. -/
def airyZeroDC (γ θ : ℝ) : ℝ :=
  (1 - γ) * (Real.cos θ - γ) / airyDenom γ θ

/-- Strict positivity of `airyDenom γ θ` for all mirror reflectivities `γ ∈ (-1, 1)` and phases `θ`. -/
lemma airyDenom_pos (γ θ : ℝ) (hlo : -1 < γ) (hhi : γ < 1) :
    0 < airyDenom γ θ := by
  unfold airyDenom
  have hc_lo : -1 ≤ Real.cos θ := Real.neg_one_le_cos θ
  have hc_hi : Real.cos θ ≤ 1 := Real.cos_le_one θ
  by_cases hγ : 0 ≤ γ
  · have h1 : (1 - γ) ^ 2 ≤ 1 - 2 * γ * Real.cos θ + γ ^ 2 := by nlinarith
    have h2 : 0 < (1 - γ) ^ 2 := sq_pos_of_pos (by linarith)
    linarith
  · have hγ_neg : γ < 0 := not_le.mp hγ
    have h1 : (1 + γ) ^ 2 ≤ 1 - 2 * γ * Real.cos θ + γ ^ 2 := by nlinarith
    have h2 : 0 < (1 + γ) ^ 2 := sq_pos_of_pos (by linarith)
    linarith

/-- At zero mirror reflectivity `γ = 0`, `airyZeroDC` reduces identically to `Real.cos θ`. -/
theorem airyZeroDC_at_zero_eq_cos (θ : ℝ) :
    airyZeroDC 0 θ = Real.cos θ := by
  unfold airyZeroDC airyDenom
  ring

/-- Exact affine bridge between passive Airy transmittance and zero-DC wave alignment,
together with sharp upper and lower bounds on `airyPos` and `airyZeroDC` for `γ ∈ [0, 1)`. -/
theorem airy_affine_bridge_and_bounds (γ θ : ℝ) (h0 : 0 ≤ γ) (h1 : γ < 1) :
    (1 + γ) * airyPos γ θ - (1 - γ) = 2 * γ * airyZeroDC γ θ ∧
    0 < airyPos γ θ ∧ airyPos γ θ ≤ 1 ∧
    -(1 - γ) / (1 + γ) ≤ airyZeroDC γ θ ∧ airyZeroDC γ θ ≤ 1 := by
  have hden : 0 < airyDenom γ θ := airyDenom_pos γ θ (by linarith) h1
  have hden_ne : airyDenom γ θ ≠ 0 := hden.ne'
  have hc_lo : -1 ≤ Real.cos θ := Real.neg_one_le_cos θ
  have hc_hi : Real.cos θ ≤ 1 := Real.cos_le_one θ
  have h1p : 0 < 1 + γ := by linarith
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · unfold airyPos airyZeroDC
    rw [eq_comm]
    calc
      2 * γ * ((1 - γ) * (Real.cos θ - γ) / airyDenom γ θ)
          = (2 * γ * (1 - γ) * (Real.cos θ - γ)) / airyDenom γ θ := by ring
      _ = ((1 + γ) * (1 - γ) ^ 2 - (1 - γ) * airyDenom γ θ) / airyDenom γ θ := by
            congr 1; unfold airyDenom; ring
      _ = (1 + γ) * ((1 - γ) ^ 2 / airyDenom γ θ) - (1 - γ) := by
            field_simp [hden_ne]
  · unfold airyPos
    exact div_pos (sq_pos_of_pos (by linarith)) hden
  · unfold airyPos
    rw [div_le_one hden]
    unfold airyDenom
    nlinarith
  · unfold airyZeroDC
    rw [div_le_div_iff₀ h1p hden]
    unfold airyDenom
    have hfac :
        (1 - γ) * (Real.cos θ - γ) * (1 + γ) - (-(1 - γ) * (1 - 2 * γ * Real.cos θ + γ ^ 2)) =
          (1 - γ) ^ 2 * (Real.cos θ + 1) := by ring
    have hnonneg : 0 ≤ (1 - γ) ^ 2 * (Real.cos θ + 1) :=
      mul_nonneg (sq_nonneg (1 - γ)) (by linarith)
    linarith
  · unfold airyZeroDC
    rw [div_le_one hden]
    unfold airyDenom
    nlinarith

/-- Exact Peak Resonance Characterization: for `γ ∈ [0, 1)`, `airyZeroDC γ θ = 1` iff `cos θ = 1`. -/
theorem airy_resonance_iff_cos_eq_one (γ θ : ℝ) (h0 : 0 ≤ γ) (h1 : γ < 1) :
    airyZeroDC γ θ = 1 ↔ Real.cos θ = 1 := by
  have hden : 0 < airyDenom γ θ := airyDenom_pos γ θ (by linarith) h1
  unfold airyZeroDC
  rw [div_eq_iff hden.ne']
  unfold airyDenom
  constructor
  · intro h
    have hfac : (1 + γ) * (Real.cos θ - 1) = 0 := by linarith
    have h1p : 1 + γ ≠ 0 := by linarith
    have hc : Real.cos θ - 1 = 0 := (mul_eq_zero.mp hfac).resolve_left h1p
    linarith
  · intro hc
    rw [hc]
    ring

/-! ## Section 2: Subharmonic Divisibility Resonance, Prime Silence & Octave-Aliasing Dichotomy -/

/-- Exact Subharmonic Divisibility Resonance Law:
For any natural number `n : ℕ`, resonator period `d > 0`, and mirror reflectivity `γ ∈ [0, 1)`,
the subharmonic cavity phase `2 π n / d` achieves peak resonance (`airyZeroDC = 1`) iff `d ∣ n`. -/
theorem subharmonic_divisibility_resonance_iff (γ : ℝ) (h0 : 0 ≤ γ) (h1 : γ < 1)
    (n d : ℕ) (hd : 0 < d) :
    airyZeroDC γ (2 * Real.pi * (n : ℝ) / (d : ℝ)) = 1 ↔ d ∣ n := by
  rw [airy_resonance_iff_cos_eq_one γ _ h0 h1]
  have hd_pos : (0 : ℝ) < (d : ℝ) := Nat.cast_pos.mpr hd
  have hd_ne : (d : ℝ) ≠ 0 := hd_pos.ne'
  constructor
  · intro hcos
    by_contra hndvd
    have hmod_ne : n % d ≠ 0 := fun h => hndvd (Nat.dvd_of_mod_eq_zero h)
    have hmod_pos : 0 < n % d := Nat.pos_of_ne_zero hmod_ne
    have hmod_lt : n % d < d := Nat.mod_lt n hd
    have hdecomp : (n : ℝ) = (d : ℝ) * ((n / d : ℕ) : ℝ) + ((n % d : ℕ) : ℝ) := by
      exact_mod_cast (Nat.div_add_mod n d).symm
    have hphase : 2 * Real.pi * (n : ℝ) / (d : ℝ) =
        2 * Real.pi * ((n % d : ℕ) : ℝ) / (d : ℝ) + ((n / d : ℕ) : ℝ) * (2 * Real.pi) := by
      rw [hdecomp]
      field_simp [hd_ne]
      ring
    rw [hphase, Real.cos_add_nat_mul_two_pi] at hcos
    set φ : ℝ := Real.pi * ((n % d : ℕ) : ℝ) / (d : ℝ)
    have h2φ : 2 * Real.pi * ((n % d : ℕ) : ℝ) / (d : ℝ) = 2 * φ := by
      dsimp only [φ]; ring
    rw [h2φ, Real.cos_two_mul'] at hcos
    have hφ_pos : 0 < φ := by
      dsimp only [φ]
      have hm : (0 : ℝ) < ((n % d : ℕ) : ℝ) := Nat.cast_pos.mpr hmod_pos
      positivity
    have hφ_lt_pi : φ < Real.pi := by
      dsimp only [φ]
      rw [div_lt_iff₀ hd_pos]
      have hm_lt : ((n % d : ℕ) : ℝ) < (d : ℝ) := Nat.cast_lt.mpr hmod_lt
      nlinarith [Real.pi_pos]
    have hsin_pos : 0 < Real.sin φ := Real.sin_pos_of_pos_of_lt_pi hφ_pos hφ_lt_pi
    have hsin_sq : 0 < Real.sin φ ^ 2 := sq_pos_of_pos hsin_pos
    have hsin_cos := Real.sin_sq_add_cos_sq φ
    nlinarith
  · rintro ⟨k, rfl⟩
    push_cast
    have hsimp : 2 * Real.pi * ((d : ℝ) * (k : ℝ)) / (d : ℝ) = (k : ℝ) * (2 * Real.pi) := by
      field_simp [hd_ne]
    rw [hsimp]
    exact Real.cos_nat_mul_two_pi k

/-- Exact Prime Subharmonic Silence Theorem ("the primes stand alone, silent, indivisible"):
For any `γ ∈ [0, 1)` and integer `n : ℕ`, `n` is prime (`Nat.Prime n`) if and only if `2 ≤ n`
and every proper subharmonic cavity `2 ≤ d < n` is strictly silent (`airyZeroDC γ (2 π n / d) < 1`). -/
theorem prime_subharmonic_strict_silence (γ : ℝ) (h0 : 0 ≤ γ) (h1 : γ < 1) (n : ℕ) :
    Nat.Prime n ↔
      (2 ≤ n ∧ ∀ d : ℕ, 2 ≤ d → d < n → airyZeroDC γ (2 * Real.pi * (n : ℝ) / (d : ℝ)) < 1) := by
  constructor
  · intro hp
    refine ⟨hp.two_le, fun d hd2 hdn => ?_⟩
    have hle : airyZeroDC γ (2 * Real.pi * (n : ℝ) / (d : ℝ)) ≤ 1 :=
      (airy_affine_bridge_and_bounds γ _ h0 h1).2.2.2.2
    have hne : airyZeroDC γ (2 * Real.pi * (n : ℝ) / (d : ℝ)) ≠ 1 := by
      intro heq
      have hdvd : d ∣ n :=
        (subharmonic_divisibility_resonance_iff γ h0 h1 n d (by omega)).mp heq
      rcases hp.eq_one_or_self_of_dvd d hdvd with rfl | rfl <;> omega
    exact lt_of_le_of_ne hle hne
  · rintro ⟨hn2, hsil⟩
    rw [Nat.prime_def_lt]
    refine ⟨hn2, fun m hm_lt hm_dvd => ?_⟩
    by_cases hm0 : m = 0
    · subst hm0
      simp at hm_dvd
      omega
    · by_cases hm1 : m = 1
      · exact hm1
      · have hm2 : 2 ≤ m := by omega
        have hlt := hsil m hm2 hm_lt
        have heq := (subharmonic_divisibility_resonance_iff γ h0 h1 n m (by omega)).mpr hm_dvd
        linarith

/-- Exact Wave-Train Cone (`d² ≤ n`) Subharmonic Primality Equivalence:
Testing only subharmonic cavities whose period `d ≥ 2` completes at least `d` oscillations across `n`
(`d * d ≤ n`) is already necessary and sufficient for primality (`Nat.Prime n`). -/
theorem prime_subharmonic_sqrt_cone_iff (γ : ℝ) (h0 : 0 ≤ γ) (h1 : γ < 1) (n : ℕ) :
    Nat.Prime n ↔
      (2 ≤ n ∧ ∀ d : ℕ, 2 ≤ d → d * d ≤ n → airyZeroDC γ (2 * Real.pi * (n : ℝ) / (d : ℝ)) < 1) := by
  constructor
  · intro hp
    have hall := (prime_subharmonic_strict_silence γ h0 h1 n).mp hp
    refine ⟨hall.1, fun d hd2 hsq => hall.2 d hd2 (by nlinarith)⟩
  · rintro ⟨hn2, hcone⟩
    by_contra hnp
    have hne1 : n ≠ 1 := by omega
    have hmin_p : Nat.Prime n.minFac := Nat.minFac_prime hne1
    have hmin_dvd : n.minFac ∣ n := Nat.minFac_dvd n
    have hmin_sq : n.minFac * n.minFac ≤ n := by
      have hsq := Nat.minFac_sq_le_self (by omega : 0 < n) hnp
      simpa [sq] using hsq
    have hlt := hcone n.minFac hmin_p.two_le hmin_sq
    have heq := (subharmonic_divisibility_resonance_iff γ h0 h1 n n.minFac (by linarith [hmin_p.two_le])).mpr hmin_dvd
    linarith

/-- Exact Subharmonic Resolution of Integer-Octave Carrier Aliasing:
For fundamental wavelength `λ₀ ≠ 0` (`ω₀ = 2 π / λ₀`):
  (1) At false octave `ω = 2 ω₀`, BOTH fundamental `cos(ω (m λ₀)) = 1` AND half-subharmonic
      `cos((ω / 2) (m λ₀)) = 1` collapse to `+1` on every integer multiple `m : ℤ`.
  (2) At true fundamental `ω = ω₀`, `cos(ω₀ ((2 k + 1) λ₀)) = 1` while the half-subharmonic
      evaluates to `-1` (`cos((ω₀ / 2) ((2 k + 1) λ₀)) = -1`) on every odd integer `2 k + 1`. -/
theorem subharmonic_octave_degeneracy_break (lam0 : ℝ) (hlam : lam0 ≠ 0) :
    let ω₀ : ℝ := 2 * Real.pi / lam0
    (∀ m : ℤ, Real.cos ((2 * ω₀) * ((m : ℝ) * lam0)) = 1 ∧
              Real.cos (((2 * ω₀) / 2) * ((m : ℝ) * lam0)) = 1) ∧
    (∀ k : ℤ, Real.cos (ω₀ * (((2 * k + 1 : ℤ) : ℝ) * lam0)) = 1 ∧
              Real.cos ((ω₀ / 2) * (((2 * k + 1 : ℤ) : ℝ) * lam0)) = -1) := by
  intro ω₀
  constructor
  · intro m
    have h1 : (2 * ω₀) * ((m : ℝ) * lam0) = ((2 * m : ℤ) : ℝ) * (2 * Real.pi) := by
      dsimp only [ω₀]; push_cast; field_simp [hlam]
    have h2 : ((2 * ω₀) / 2) * ((m : ℝ) * lam0) = (m : ℝ) * (2 * Real.pi) := by
      dsimp only [ω₀]; field_simp [hlam]
    rw [h1, h2]
    exact ⟨Real.cos_int_mul_two_pi (2 * m), Real.cos_int_mul_two_pi m⟩
  · intro k
    have h1 : ω₀ * (((2 * k + 1 : ℤ) : ℝ) * lam0) = ((2 * k + 1 : ℤ) : ℝ) * (2 * Real.pi) := by
      dsimp only [ω₀]; field_simp [hlam]
    have h2 : (ω₀ / 2) * (((2 * k + 1 : ℤ) : ℝ) * lam0) =
        Real.pi + (k : ℝ) * (2 * Real.pi) := by
      dsimp only [ω₀]; push_cast; field_simp [hlam]; ring
    rw [h1, h2, Real.cos_int_mul_two_pi (2 * k + 1), Real.cos_add_int_mul_two_pi, Real.cos_pi]
    exact ⟨rfl, rfl⟩

/-! ## Section 3: Störmer–Verlet Symplectic Wave Integrator & Shadow-Hamiltonian Conservation -/

/-- One step of the Störmer–Verlet (velocity-Verlet / leapfrog) symplectic integrator
for harmonic resonator `q'' + ω² q = 0` with step size `h`. -/
def stormerVerletStep (ω h : ℝ) (qp : ℝ × ℝ) : ℝ × ℝ :=
  let p_half := qp.2 - (h / 2) * (ω ^ 2) * qp.1
  let q_next := qp.1 + h * p_half
  let p_next := p_half - (h / 2) * (ω ^ 2) * q_next
  (q_next, p_next)

/-- Exact modified shadow Hamiltonian conserved by Störmer–Verlet on `q'' + ω² q = 0`. -/
def shadowHamiltonian (ω h : ℝ) (qp : ℝ × ℝ) : ℝ :=
  (1 / 2 : ℝ) * qp.2 ^ 2 + (1 / 2 : ℝ) * (ω ^ 2) * (1 - (h ^ 2 * ω ^ 2) / 4) * qp.1 ^ 2

/-- Exact Symplectic Area Preservation (`det = 1`), Shadow-Hamiltonian Positive-Definiteness
on `0 < |ω h| < 2`, and Multi-Step Discrete Energy Conservation (`N` steps):
Proves Störmer–Verlet introduces zero secular energy drift across arbitrary step counts `N`. -/
theorem stormerVerlet_symplectic_and_shadow_conserved (ω h : ℝ) :
    let a11 : ℝ := 1 - (h ^ 2 * ω ^ 2) / 2
    let a12 : ℝ := h
    let a21 : ℝ := -(ω ^ 2 * h) * (1 - (h ^ 2 * ω ^ 2) / 4)
    let a22 : ℝ := 1 - (h ^ 2 * ω ^ 2) / 2
    (∀ qp : ℝ × ℝ, stormerVerletStep ω h qp = (a11 * qp.1 + a12 * qp.2, a21 * qp.1 + a22 * qp.2)) ∧
    (a11 * a22 - a12 * a21 = 1) ∧
    (∀ qp : ℝ × ℝ, ω ≠ 0 → h ^ 2 * ω ^ 2 < 4 → (qp.1 ≠ 0 ∨ qp.2 ≠ 0) →
      0 < shadowHamiltonian ω h qp) ∧
    (∀ (N : ℕ) (qp : ℝ × ℝ),
      shadowHamiltonian ω h ((stormerVerletStep ω h)^[N] qp) = shadowHamiltonian ω h qp) := by
  refine ⟨?_, by ring, ?_, ?_⟩
  · intro qp
    unfold stormerVerletStep
    ext <;> dsimp only <;> ring
  · intro qp hω hstab hnz
    unfold shadowHamiltonian
    have hω2 : 0 < ω ^ 2 := sq_pos_of_ne_zero hω
    have hfac : 0 < 1 - (h ^ 2 * ω ^ 2) / 4 := by linarith
    rcases hnz with hq | hp
    · have hq2 : 0 < qp.1 ^ 2 := sq_pos_of_ne_zero hq
      have hp2 : 0 ≤ qp.2 ^ 2 := sq_nonneg qp.2
      have hterm : 0 < (1 / 2 : ℝ) * (ω ^ 2) * (1 - (h ^ 2 * ω ^ 2) / 4) * qp.1 ^ 2 := by positivity
      linarith
    · have hp2 : 0 < qp.2 ^ 2 := sq_pos_of_ne_zero hp
      have hq2 : 0 ≤ qp.1 ^ 2 := sq_nonneg qp.1
      have hterm : 0 ≤ (1 / 2 : ℝ) * (ω ^ 2) * (1 - (h ^ 2 * ω ^ 2) / 4) * qp.1 ^ 2 := by positivity
      linarith
  · intro N
    induction N with
    | zero => intro qp; rfl
    | succ k ih =>
      intro qp
      rw [Function.iterate_succ_apply']
      have h1 : ∀ u : ℝ × ℝ, shadowHamiltonian ω h (stormerVerletStep ω h u) = shadowHamiltonian ω h u := by
        intro u
        unfold shadowHamiltonian stormerVerletStep
        dsimp only
        ring
      rw [h1, ih]

/-! ## Section 4: Waveguide Cascade Composite Extinction vs Linear Leaky Inclusion -/

/-- Single-cavity waveguide amplitude transmission factor `1 - α I`. -/
def cascadeTrans (α I : ℝ) : ℝ :=
  1 - α * I

/-- Linear positive leaky integrator drift `K̇ = c_pos - K / τ` (`τ > 0`). -/
def linearPosDrift (τ c_pos K : ℝ) : ℝ :=
  c_pos - K / τ

/-- Waveguide Cascade Attenuation, Foundation CLR Composite Extinction vs Prime Amplification,
and Linear Leaky Positive Background Inclusion:
  (1) Physical cavity transmission stays in `[0, 1]` for `α, I ∈ [0, 1]`, and complete upstream
      prime absorption (`α_p = 1, I_p = 1`) zeroes downstream composite power (`cascadeTrans 1 1 = 0`).
  (2) Under Foundation CLR (`η > 0, r > 0`), any shadowed composite or off-resonant defect mode
      with alignment `c ≤ c_max < 4 / r` strictly decays (`clrDrift < 0`) for all `K > 0`, while
      any unshadowed prime mode with `clrCostSlope r K < c` strictly amplifies (`0 < clrDrift`).
  (3) Under linear positive leaky dynamics (`τ > 0`), ANY positive alignment `c_pos > 0` (even
      arbitrarily small off-resonant leak `0 < c_pos < 4 / r`) maintains a strictly positive
      equilibrium bond `K_eq = τ c_pos > 0` with zero drift (`linearPosDrift τ c_pos K_eq = 0`). -/
theorem waveguide_cascade_composite_extinction_vs_linear_inclusion
    (η r τ : ℝ) (hη : 0 < η) (hr : 0 < r) (hτ : 0 < τ) :
    ((∀ α I : ℝ, 0 ≤ α → α ≤ 1 → 0 ≤ I → I ≤ 1 → 0 ≤ cascadeTrans α I ∧ cascadeTrans α I ≤ 1) ∧
     cascadeTrans 1 1 = 0) ∧
    ((∀ c_max c K : ℝ, c_max < 4 / r → c ≤ c_max → 0 < K → clrDrift η r c K < 0) ∧
     (∀ c K : ℝ, 0 < K → clrCostSlope r K < c → 0 < clrDrift η r c K)) ∧
    (∀ c_pos : ℝ, 0 < c_pos → 0 < τ * c_pos ∧ linearPosDrift τ c_pos (τ * c_pos) = 0) := by
  refine ⟨⟨?_, by unfold cascadeTrans; ring⟩, ⟨?_, ?_⟩, ?_⟩
  · intro α I hα0 hα1 hI0 hI1
    unfold cascadeTrans
    have hprod0 : 0 ≤ α * I := mul_nonneg hα0 hI0
    have hprod1 : α * I ≤ 1 := by nlinarith
    exact ⟨by linarith, by linarith⟩
  · intro c_max c K hthr hc hK
    have hR0_pos : 0 < Foundation.Bessel.R0 K :=
      Foundation.Rung0.JointCoherenceConvergence.R0_pos_of_pos K hK
    have hR0_lt : Foundation.Bessel.R0 K < K / 2 := SettledLattice.R0_lt_half hK
    have hslope_gt : 4 / r < clrCostSlope r K := by
      unfold clrCostSlope
      rw [div_lt_div_iff₀ hr (mul_pos hr hR0_pos)]
      nlinarith
    have hmob : 0 < clrMobility η K := mul_pos hη hR0_pos
    rw [clrDrift_eq_mobility_form η r c K hK hr.ne']
    nlinarith
  · intro c K hK hgt
    have hR0_pos : 0 < Foundation.Bessel.R0 K :=
      Foundation.Rung0.JointCoherenceConvergence.R0_pos_of_pos K hK
    have hmob : 0 < clrMobility η K := mul_pos hη hR0_pos
    rw [clrDrift_eq_mobility_form η r c K hK hr.ne']
    nlinarith
  · intro c_pos hc
    refine ⟨mul_pos hτ hc, ?_⟩
    unfold linearPosDrift
    field_simp [hτ.ne']
    ring

/-! ## Section 5: Shifted-Nucleation Re-Awakening, Conformal `SL(2, ℝ)` Blind Ruler & Ascent -/

/-- Shifted-nucleation Foundation CLR drift `K̇ = η (R₀(K + k_obs) c - 2 K / r)`. -/
def shiftedClrDrift (η r k_obs c K : ℝ) : ℝ :=
  η * (Foundation.Bessel.R0 (K + k_obs) * c - 2 * K / r)

/-- Shifted-nucleation CLR cost slope `2 K / (r R₀(K + k_obs))`. -/
def shiftedClrSlope (r k_obs K : ℝ) : ℝ :=
  2 * K / (r * Foundation.Bessel.R0 (K + k_obs))

/-- Non-Stationary Medium-Shift Re-Awakening Dichotomy at `K = 0`:
When Epoch-1 starvation drives an Epoch-2 prime cavity to `K = 0`:
  (1) Unshifted CLR (`k_obs = 0`) is permanently trapped at `K = 0` (`clrDrift η r c 0 = 0`).
  (2) Shifted-nucleation CLR (`k_obs > 0`) strictly re-nucleates from `K = 0` iff `0 < c`,
      and rejects non-positive alignments (`c ≤ 0 → shiftedClrDrift ≤ 0`). -/
theorem shifted_clr_medium_shift_reawakening_dichotomy
    (η r k_obs : ℝ) (hη : 0 < η) (hk : 0 < k_obs) :
    (∀ c : ℝ, clrDrift η r c 0 = 0) ∧
    (∀ c : ℝ, 0 < shiftedClrDrift η r k_obs c 0 ↔ 0 < c) ∧
    (∀ c : ℝ, c ≤ 0 → shiftedClrDrift η r k_obs c 0 ≤ 0) := by
  have hR_pos : 0 < Foundation.Bessel.R0 k_obs :=
    Foundation.Rung0.JointCoherenceConvergence.R0_pos_of_pos k_obs hk
  refine ⟨?_, ?_, ?_⟩
  · intro c
    have hI1 : Foundation.Bessel.I1 0 = 0 := by
      unfold Foundation.Bessel.I1
      have he : (fun θ : ℝ => Real.exp (0 * Real.cos θ) * Real.cos θ) = fun θ => Real.cos θ := by
        funext θ; simp
      rw [he, integral_cos]
      simp
    unfold clrDrift Foundation.Bessel.R0
    simp [hI1]
  · intro c
    unfold shiftedClrDrift
    simp only [zero_add, mul_zero, zero_div, sub_zero]
    rw [mul_pos_iff_of_pos_left hη, mul_pos_iff_of_pos_left hR_pos]
  · intro c hc
    unfold shiftedClrDrift
    simp only [zero_add, mul_zero, zero_div, sub_zero]
    exact mul_nonpos_of_nonneg_of_nonpos hη.le (mul_nonpos_of_nonneg_of_nonpos hR_pos.le hc)

/-- Exact Soundness of the Blind 2D Conformal `SL(2, ℝ)` Multiplicative Ruler:
For any affine-embedded integer lattice `x(n) = u₀ + s * n` (`s ≠ 0`) and any active multiplicative
pair `n_dst = m * n_src` (`m > 0, m ≠ 1`):
  (1) The symmetric `SL(2, ℝ)` conformal residual `e^{-λ/2}(x_dst - u₀) - e^{λ/2}(x_src - u₀)`
      vanishes identically at `λ = log m`.
  (2) The label-free multiplicative fixed-point estimator `(m * x(n_src) - x(n_dst)) / (m - 1)`
      recovers `u₀` identically (independent of scale `s` and window start), and `(x(n) - u₀) / s = n`. -/
theorem conformal_sl2_blind_multiplicative_ruler
    (u₀ s m k n_src : ℝ) (hs : s ≠ 0) (hk : k ≠ 0) (hm_pos : 0 < m) (hm_ne : m ≠ 1) :
    let x : ℝ → ℝ := fun n => u₀ + s * n
    let lam : ℝ := Real.log m
    (Real.exp (-(lam / 2)) * (x (m * n_src) - u₀) - Real.exp (lam / 2) * (x n_src - u₀) = 0) ∧
    ((m * x n_src - x (m * n_src)) / (m - 1) = u₀) ∧
    ((x (n_src + k) - x n_src) / k = s) ∧
    (∀ n : ℝ, (x n - u₀) / s = n) := by
  intro x lam
  have hm1 : m - 1 ≠ 0 := sub_ne_zero.mpr hm_ne
  refine ⟨?_, ?_, ?_, ?_⟩
  · dsimp only [x, lam]
    have hexp : Real.exp (-(Real.log m / 2)) * m = Real.exp (Real.log m / 2) := by
      calc
        Real.exp (-(Real.log m / 2)) * m
            = Real.exp (-(Real.log m / 2)) * Real.exp (Real.log m) := by rw [Real.exp_log hm_pos]
        _ = Real.exp (-(Real.log m / 2) + Real.log m) := (Real.exp_add _ _).symm
        _ = Real.exp (Real.log m / 2) := by congr 1; ring
    calc
      Real.exp (-(Real.log m / 2)) * (u₀ + s * (m * n_src) - u₀) -
          Real.exp (Real.log m / 2) * (u₀ + s * n_src - u₀)
        = (Real.exp (-(Real.log m / 2)) * m - Real.exp (Real.log m / 2)) * (s * n_src) := by ring
      _ = 0 := by rw [hexp]; ring
  · dsimp only [x]
    field_simp [hm1]
    ring
  · dsimp only [x]
    field_simp [hk]
    ring
  · intro n
    dsimp only [x]
    field_simp [hs]
    ring

/-- Unified Continuous-Time Autonomous Free-Capital Ascent (Standard & Shifted-Nucleation CLR):
On any post-cooling zero-external-work interval `[T_auto, T_end]` (`k_obs ≥ 0`, `K t e > 0`,
`k_obs + K t e > 0`) satisfying the chain-rule derivative decomposition with nonnegative
geometric dissipation `D_geom t ≥ 0`, total Free Coherence Capital is nondecreasing
(`MonotoneOn F_tot (Set.Icc T_auto T_end)`). -/
theorem living_wave_sieve_autonomous_ascent {E : ℕ}
    (r η k_obs T_auto T_end : ℝ)
    (hr : 0 < r) (hη : 0 ≤ η) (hk_obs : 0 ≤ k_obs)
    (F_tot D_geom : ℝ → ℝ)
    (c K : ℝ → Fin E → ℝ)
    (hD_geom : ∀ t ∈ Set.Icc T_auto T_end, 0 ≤ D_geom t)
    (hK_pos : ∀ t ∈ Set.Icc T_auto T_end, ∀ e, 0 < K t e)
    (hF_deriv : ∀ t ∈ Set.Icc T_auto T_end, HasDerivAt F_tot
      (D_geom t + ∑ e : Fin E,
        (c t e - shiftedClrSlope r k_obs (K t e)) *
          shiftedClrDrift η r k_obs (c t e) (K t e)) t) :
    MonotoneOn F_tot (Set.Icc T_auto T_end) := by
  have hcont : ContinuousOn F_tot (Set.Icc T_auto T_end) := fun t ht =>
    (hF_deriv t ht).continuousAt.continuousWithinAt
  have hderiv_nn : ∀ t ∈ interior (Set.Icc T_auto T_end), 0 ≤ deriv F_tot t := by
    intro t ht
    have hmem : t ∈ Set.Icc T_auto T_end := interior_subset ht
    rw [(hF_deriv t hmem).deriv]
    have h1 := hD_geom t hmem
    have h2 : 0 ≤ ∑ e : Fin E,
        (c t e - shiftedClrSlope r k_obs (K t e)) *
          shiftedClrDrift η r k_obs (c t e) (K t e) := by
      refine Finset.sum_nonneg fun e _ => ?_
      have hK_tot : 0 < K t e + k_obs := by linarith [hK_pos t hmem e]
      have hR_pos : 0 < Foundation.Bessel.R0 (K t e + k_obs) :=
        Foundation.Rung0.JointCoherenceConvergence.R0_pos_of_pos _ hK_tot
      unfold shiftedClrDrift shiftedClrSlope
      have hrew : (c t e - 2 * K t e / (r * Foundation.Bessel.R0 (K t e + k_obs))) *
          (η * (Foundation.Bessel.R0 (K t e + k_obs) * c t e - 2 * K t e / r)) =
          η * Foundation.Bessel.R0 (K t e + k_obs) *
            (c t e - 2 * K t e / (r * Foundation.Bessel.R0 (K t e + k_obs))) ^ 2 := by
        field_simp [hr.ne', hR_pos.ne']
      rw [hrew]
      positivity
    linarith
  exact monotoneOn_of_deriv_nonneg (convex_Icc T_auto T_end) hcont
    (fun t ht => (hF_deriv t (interior_subset ht)).differentiableAt.differentiableWithinAt)
    hderiv_nn

/-- Exact Combinatorial Conservative Rank-1 Null Holm Sign-Test Bounds (`n = 24`, no ties):
Verifies exact conservative rank-1 null binomial tail bounds across Holm-6, Holm-5, Holm-4, and Holm-3
families (`21/24` clears `0.005` at Holm-6 and `0.001` at Holm-4/Holm-3; `20/24` clears `0.05` at Holm-6
and `0.01` at Holm-5/Holm-4; `19/24` clears `0.05` at Holm-5/Holm-4). -/
theorem sign_test_holm_rank1_bounds_rj6 :
    (6 * (Nat.choose 24 21 + Nat.choose 24 22 + Nat.choose 24 23 + Nat.choose 24 24) * 200 < 2 ^ 24) ∧
    (6 * (Nat.choose 24 20 + Nat.choose 24 21 + Nat.choose 24 22 + Nat.choose 24 23 + Nat.choose 24 24) * 20 < 2 ^ 24) ∧
    (5 * (Nat.choose 24 20 + Nat.choose 24 21 + Nat.choose 24 22 + Nat.choose 24 23 + Nat.choose 24 24) * 100 < 2 ^ 24) ∧
    (5 * (Nat.choose 24 19 + Nat.choose 24 20 + Nat.choose 24 21 + Nat.choose 24 22 + Nat.choose 24 23 + Nat.choose 24 24) * 20 < 2 ^ 24) ∧
    (4 * (Nat.choose 24 21 + Nat.choose 24 22 + Nat.choose 24 23 + Nat.choose 24 24) * 1000 < 2 ^ 24) ∧
    (3 * (Nat.choose 24 18 + Nat.choose 24 19 + Nat.choose 24 20 + Nat.choose 24 21 + Nat.choose 24 22 + Nat.choose 24 23 + Nat.choose 24 24) * 20 < 2 ^ 24) := by
  decide

end
end Platonic.LivingWaveSieve
