import Mathlib
import Foundation.Rung0_Substrate.Bessel
import Foundation.Rung0_Substrate.CLR
import Foundation.Rung0_Substrate.JointCoherenceAscent
import Foundation.Rung0_Substrate.JointCoherenceConvergence
import Foundation.Rung0_Substrate.SettledLattice
import Foundation.Rung0_Substrate.MaxwellOrganogenesisAndScaleLaws

/-!
# Universal Finite-Size Chiral Scaling Collapse & Closed-Loop Spectral Back-Action
# (`SpectralBackactionScaling.lean`, Experiment `R-J15`)

Directly imports `Foundation` (`e62d4f1b58e6bcb5eed017b36a42bb85d20dd6e8`) and proves 10
machine-checked declarations (`0 sorry`, `-DwarningAsError=true`, standard axioms
`[propext, Classical.choice, Quot.sound]` only) establishing the mathematical foundations of
Experiment `R-J15`:

1. **`orthogonal_harmonic_set_and_smooth_shift_bound`:**
   For every `q ≥ 43`, the harmonic set `{1, 4, 7}` is disjoint from its `{2, 3, 5}`-dilations
   modulo `q` (including negatives `a * m + m' ≢ 0 mod q`), and the smooth shift-commutator
   envelope satisfies `2 * sin(π m k / q)^2 ≤ 2 * (π m k / q)^2` (explicit `O(1 / q^2)` decay).

2. **`closed_loop_heisenberg_clr_purification_and_homeostasis`:**
   In the closed-loop live Heisenberg model with interaction energy fraction
   `ρ = E_int / (E_0 + E_int) ∈ (0, 1)`, shift drive `c_shift = ρ`, and Weyl drive
   `c_weyl = (E_0 + (2/3) E_int) / (E_0 + E_int) = 1 - ρ / 3`: inside the window
   `ρ < 4/r < 1 - ρ/3`, `Foundation.Rung0.clrDrift` strictly starves commuting shifts
   (`clrDrift < 0` for all `K > 0`), admits a unique positive Weyl resting equilibrium `K* > 0`,
   and exhibits exact negative-feedback homeostasis (`c_weyl` strictly decreases in `E_int` and
   strictly increases in `E_0`).

3. **`two_level_trs_protected_critical_point_and_spontaneous_ssb`:**
   For any two-level real-symmetric gap `Δ₀ > 0` perturbed by an imaginary antisymmetric chiral
   coupling `i φ a σ_y` (`a ≠ 0`), the intensive Spectral Form-Factor Distinguishability
   `S₂(φ) = -1 - exp(-(Δ₀² + 4 a² φ²) / (2 τ²))` and Mexican-hat free energy
   `F₂(φ) = S₂(φ) - μ (1 - cos φ)` satisfy: exact zero first derivative at `φ = 0`
   (TRS-protected critical point), exact strictly positive second derivative
   `S₂''(0) = (4 a² / τ²) exp(-Δ₀² / (2 τ²)) > 0`, exact Mexican-hat instability threshold
   `F₂''(0) = S₂''(0) - μ > 0 ↔ μ < S₂''(0)`, and strict chiral dominance `S₂(φ) > S₂(0)` for
   all `φ ≠ 0`.

4. **`sff_distinguishability_invariance_and_bounds`:**
   For any `n ≥ 1`, `τ > 0`, and spectrum `E : Fin n → ℝ`, the intensive Spectral Form-Factor
   Distinguishability `sffDist n τ E = -(1 / n) ∑_{i,j} exp(-(E_i - E_j)² / (2 τ²))` is exact
   shift-invariant, exact permutation-invariant, bounded in `[-n, -1]`, and attains `-n` if and
   only if all eigenvalues are degenerate (`∀ i j, E i = E j`).

5. **`pandey_mehta_dimension_scaling_law`:**
   Exact Pandey–Mehta transition parameter `Λ(q, φ) = (c_A q φ² / q²) / (B / q)² = (c_A / B²) q φ²`:
   strictly invariant across all dimensions `q₁, q₂ > 0` under `φ(q) = λ / √q`, whereas bare
   fixed `φ > 0` (`α = 0`) strictly increases with `q` (early saturation) and linear scaling
   `φ = λ / q` (`α = 1`, `λ ≠ 0`) strictly decreases with `q` (undershoot).

6. **`cross_octave_collapse_rmse_identities`:**
   Cross-octave curve-collapse dispersion `collapseVar` across three octave curves on a `G`-point
   grid (`G ≥ 1`) is nonnegative, vanishes iff all three octave curves coincide identically on
   every grid point, and satisfies `collapseVar ≥ δ² / (6 G)` whenever Octaves 1 and 3 differ by
   at least `δ > 0` at some grid point.

7. **`three_generator_chiral_hermiticity_and_trs_law`:**
   Full 3-generator Adelic Hamiltonian `H₃(V, Φ₂, Φ₃, Φ₅, K)` (`q ≥ 11`): exact Hermiticity,
   diagonal reduction at `K = 0`, transpose symmetry at `Φ = 0`, and computational-basis
   transpose breaking whenever `K ≠ 0` and `sin Φ₂ ≠ 0`.

8. **`wigner_surmise_short_gap_hierarchy_rj15`:**
   Exact Wigner-surmise short-gap density hierarchy `p_U(s) < p_O(s) < p_P(s)` for all
   `s ∈ (0, 1/4]` and CDF repulsion `F_GOE(s) < F_Pois(s)` for all `s ∈ (0, 1]`.

9. **`metriplectic_jm_component_laws_rj15`:**
   Component laws for the `J + M` metriplectic split: exact `J`-sector norm/energy orthogonality,
   nonnegative `M`-sector `Foundation.Rung0.clrDrift` dissipation sum, and `r_c = 4` threshold.

10. **`maxwell_coarse_graining_scale_bridge_rj15`:**
    Direct invocation of `Foundation.Rung0.MaxwellOrganogenesisAndScaleLaws.coarse_scale_meta_oscillator_reduction_and_timescale_hierarchy`.
-/

namespace Platonic.SpectralBackactionScaling

open scoped BigOperators Function Matrix ComplexConjugate
open Foundation.Bessel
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

/-! ## Section 1: Orthogonal Smooth Harmonics & Closed-Loop Heisenberg CLR Homeostasis -/

/-- Theorem 1: For all `q ≥ 43`, the smooth harmonic set `{1, 4, 7}` is disjoint from all
`{2, 3, 5}`-dilations (and their additive inverses modulo `q`), and every low-harmonic shift
commutator factor satisfies `2 sin²(π m k / q) ≤ 2 (π m k / q)²`. -/
theorem orthogonal_harmonic_set_and_smooth_shift_bound
    {q : ℕ} (hq : 43 ≤ q) :
    (∀ a ∈ ({2, 3, 5} : Finset ℕ), ∀ m ∈ ({1, 4, 7} : Finset ℕ), ∀ m' ∈ ({1, 4, 7} : Finset ℕ),
      ((a * m : ℕ) : ZMod q) ≠ (m' : ZMod q) ∧ ((a * m + m' : ℕ) : ZMod q) ≠ 0) ∧
    (∀ (m k : ℕ), 0 ≤ 2 * (Real.sin (Real.pi * (m : ℝ) * (k : ℝ) / (q : ℝ))) ^ 2 ∧
      2 * (Real.sin (Real.pi * (m : ℝ) * (k : ℝ) / (q : ℝ))) ^ 2 ≤
        2 * (Real.pi * (m : ℝ) * (k : ℝ) / (q : ℝ)) ^ 2) := by
  constructor
  · intro a ha m hm m' hm'
    have hneq : a * m ≠ m' ∧ 0 < a * m + m' ∧ a * m + m' < q := by
      simp only [Finset.mem_insert, Finset.mem_singleton] at ha hm hm'
      rcases ha with rfl | rfl | rfl <;>
        rcases hm with rfl | rfl | rfl <;>
        rcases hm' with rfl | rfl | rfl <;>
        omega
    have hlt1 : a * m < q := by omega
    have hlt2 : m' < q := by omega
    constructor
    · intro hEq
      have hmod := (ZMod.natCast_eq_natCast_iff' (a * m) m' q).mp hEq
      rw [Nat.mod_eq_of_lt hlt1, Nat.mod_eq_of_lt hlt2] at hmod
      exact hneq.1 hmod
    · intro hZero
      have hdvd : q ∣ (a * m + m') := (ZMod.natCast_eq_zero_iff (a * m + m') q).mp hZero
      have hle : q ≤ a * m + m' := Nat.le_of_dvd hneq.2.1 hdvd
      omega
  · intro m k
    set x : ℝ := Real.pi * (m : ℝ) * (k : ℝ) / (q : ℝ)
    have habs : |Real.sin x| ≤ |x| := Real.abs_sin_le_abs
    have hsq : (Real.sin x) ^ 2 ≤ x ^ 2 := by
      rw [← sq_abs (Real.sin x), ← sq_abs x]
      exact pow_le_pow_left₀ (abs_nonneg _) habs 2
    exact ⟨by positivity, by linarith⟩

/-- Live closed-loop Weyl commutator drive `c_weyl(E_0, E_int) = (E_0 + (2/3) E_int) / (E_0 + E_int)`. -/
def cWeylLive (E0 Eint : ℝ) : ℝ :=
  (E0 + (2 / 3 : ℝ) * Eint) / (E0 + Eint)

/-- Live closed-loop commuting-shift commutator drive `c_shift(E_0, E_int) = E_int / (E_0 + E_int)`. -/
def cShiftLive (E0 Eint : ℝ) : ℝ :=
  Eint / (E0 + Eint)

/-- Theorem 2: Exact closed-loop live Heisenberg purification (`Foundation.Rung0.clrDrift`)
and negative-feedback homeostasis (`cWeylLive` strictly decreases in `E_int` and strictly
increases in `E_0`). -/
theorem closed_loop_heisenberg_clr_purification_and_homeostasis
    {E0 Eint r η : ℝ} (hE0 : 0 < E0) (hEint : 0 < Eint) (hr : 4 < r) (hη : 0 < η)
    (hwin_lo : cShiftLive E0 Eint < 4 / r)
    (hwin_hi : 4 / r < cWeylLive E0 Eint) :
    (0 < cShiftLive E0 Eint ∧ cShiftLive E0 Eint < 1) ∧
    cWeylLive E0 Eint = 1 - (1 / 3 : ℝ) * cShiftLive E0 Eint ∧
    (∀ K : ℝ, 0 < K → clrDrift η r (cShiftLive E0 Eint) K < 0) ∧
    (∃! Kstar : ℝ, 0 < Kstar ∧ clrDrift η r (cWeylLive E0 Eint) Kstar = 0) ∧
    (∀ E1 E2 : ℝ, 0 < E1 → E1 < E2 → cWeylLive E0 E2 < cWeylLive E0 E1) ∧
    (∀ V1 V2 : ℝ, 0 < V1 → V1 < V2 → cWeylLive V1 Eint < cWeylLive V2 Eint) := by
  have hr_pos : 0 < r := by linarith
  have hsum : 0 < E0 + Eint := by linarith
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
  · unfold cShiftLive
    exact ⟨div_pos hEint hsum, (div_lt_one hsum).mpr (by linarith)⟩
  · unfold cWeylLive cShiftLive
    field_simp [hsum.ne']
    ring
  · intro K hK
    exact clrDrift_neg_of_le_four_div hη hr_pos hwin_lo.le hK
  · exact (clr_resting_existsUnique_iff hη hr_pos).mpr hwin_hi
  · intro E1 E2 hE1 h12
    unfold cWeylLive
    have hs1 : 0 < E0 + E1 := by linarith
    have hs2 : 0 < E0 + E2 := by linarith
    rw [div_lt_div_iff₀ hs2 hs1]
    nlinarith
  · intro V1 V2 hV1 h12
    unfold cWeylLive
    have hs1 : 0 < V1 + Eint := by linarith
    have hs2 : 0 < V2 + Eint := by linarith
    rw [div_lt_div_iff₀ hs1 hs2]
    nlinarith

/-! ## Section 2: Spontaneous Time-Reversal Symmetry Breaking via Spectral Distinguishability -/

/-- Exact two-level intensive Spectral Form-Factor Distinguishability
`S₂(φ) = -1 - exp(-(Δ₀² + 4 a² φ²) / (2 τ²))`. -/
def twoLevelSFF (Delta0 a tau phi : ℝ) : ℝ :=
  -1 - Real.exp (-((Delta0 ^ 2 + 4 * a ^ 2 * phi ^ 2) / (2 * tau ^ 2)))

/-- Mexican-hat chiral free energy `F₂(φ) = S₂(φ) - μ (1 - cos φ)`. -/
def twoLevelMexicanHat (Delta0 a tau mu phi : ℝ) : ℝ :=
  twoLevelSFF Delta0 a tau phi - mu * (1 - Real.cos phi)

private lemma hasDerivAt_twoLevelSFF (Delta0 a tau : ℝ) (htau : 0 < tau) (phi : ℝ) :
    HasDerivAt (twoLevelSFF Delta0 a tau)
      ((4 * a ^ 2 / tau ^ 2) * phi * Real.exp (-((Delta0 ^ 2 + 4 * a ^ 2 * phi ^ 2) / (2 * tau ^ 2))))
      phi := by
  have hinner : HasDerivAt (fun x : ℝ => -((Delta0 ^ 2 + 4 * a ^ 2 * x ^ 2) / (2 * tau ^ 2)))
      (-((4 * a ^ 2 * (2 * phi)) / (2 * tau ^ 2))) phi := by
    have h1 : HasDerivAt (fun x : ℝ => x ^ 2) (2 * phi) phi := by
      simpa using (hasDerivAt_pow 2 phi)
    have h2 : HasDerivAt (fun x : ℝ => Delta0 ^ 2 + 4 * a ^ 2 * x ^ 2) (4 * a ^ 2 * (2 * phi)) phi := by
      simpa using (h1.const_mul (4 * a ^ 2)).const_add (Delta0 ^ 2)
    exact (h2.div_const (2 * tau ^ 2)).fun_neg
  have hexp := hinner.exp
  have hsub := hexp.const_sub (-1 : ℝ)
  have hsimp : -Real.exp (-((Delta0 ^ 2 + 4 * a ^ 2 * phi ^ 2) / (2 * tau ^ 2))) *
      (-((4 * a ^ 2 * (2 * phi)) / (2 * tau ^ 2))) =
      (4 * a ^ 2 / tau ^ 2) * phi * Real.exp (-((Delta0 ^ 2 + 4 * a ^ 2 * phi ^ 2) / (2 * tau ^ 2))) := by
    field_simp [htau.ne']
  have hsub' : HasDerivAt (fun x : ℝ => -1 - Real.exp (-((Delta0 ^ 2 + 4 * a ^ 2 * x ^ 2) / (2 * tau ^ 2))))
      (-((Real.exp (-((Delta0 ^ 2 + 4 * a ^ 2 * phi ^ 2) / (2 * tau ^ 2)))) *
        (-((4 * a ^ 2 * (2 * phi)) / (2 * tau ^ 2))))) phi := hsub
  have hEq : -((Real.exp (-((Delta0 ^ 2 + 4 * a ^ 2 * phi ^ 2) / (2 * tau ^ 2)))) *
        (-((4 * a ^ 2 * (2 * phi)) / (2 * tau ^ 2)))) =
      (4 * a ^ 2 / tau ^ 2) * phi * Real.exp (-((Delta0 ^ 2 + 4 * a ^ 2 * phi ^ 2) / (2 * tau ^ 2))) := by
    linarith [hsimp]
  rw [hEq] at hsub'
  exact hsub'

private lemma hasDerivAt_twoLevelMexicanHat (Delta0 a tau mu : ℝ) (htau : 0 < tau) (phi : ℝ) :
    HasDerivAt (twoLevelMexicanHat Delta0 a tau mu)
      ((4 * a ^ 2 / tau ^ 2) * phi * Real.exp (-((Delta0 ^ 2 + 4 * a ^ 2 * phi ^ 2) / (2 * tau ^ 2))) -
        mu * Real.sin phi) phi := by
  have hS := hasDerivAt_twoLevelSFF Delta0 a tau htau phi
  have hcos : HasDerivAt (fun x : ℝ => mu * (1 - Real.cos x)) (mu * Real.sin phi) phi := by
    have h1 : HasDerivAt (fun x : ℝ => 1 - Real.cos x) (Real.sin phi) phi := by
      simpa using (Real.hasDerivAt_cos phi).const_sub (1 : ℝ)
    exact h1.const_mul mu
  exact hS.fun_sub hcos

/-- Theorem 3: Exact TRS-protected critical point (`S₂'(0) = F₂'(0) = 0`), strict positive
spontaneous symmetry-breaking curvature `S₂''(0) > 0`, exact Mexican-hat threshold
`F₂''(0) > 0 ↔ μ < S₂''(0)`, and global chiral dominance `S₂(φ) > S₂(0)` for all `φ ≠ 0`. -/
theorem two_level_trs_protected_critical_point_and_spontaneous_ssb
    {Delta0 a tau mu : ℝ} (ha : a ≠ 0) (htau : 0 < tau) :
    let curv0 : ℝ := (4 * a ^ 2 / tau ^ 2) * Real.exp (-(Delta0 ^ 2 / (2 * tau ^ 2)))
    HasDerivAt (twoLevelSFF Delta0 a tau) 0 0 ∧
    HasDerivAt (twoLevelMexicanHat Delta0 a tau mu) 0 0 ∧
    0 < curv0 ∧
    HasDerivAt (deriv (twoLevelSFF Delta0 a tau)) curv0 0 ∧
    HasDerivAt (deriv (twoLevelMexicanHat Delta0 a tau mu)) (curv0 - mu) 0 ∧
    (0 < curv0 - mu ↔ mu < curv0) ∧
    (∀ phi : ℝ, phi ≠ 0 → twoLevelSFF Delta0 a tau 0 < twoLevelSFF Delta0 a tau phi) := by
  intro curv0
  have hS0 : HasDerivAt (twoLevelSFF Delta0 a tau) 0 0 := by
    simpa using hasDerivAt_twoLevelSFF Delta0 a tau htau 0
  have hF0 : HasDerivAt (twoLevelMexicanHat Delta0 a tau mu) 0 0 := by
    simpa using hasDerivAt_twoLevelMexicanHat Delta0 a tau mu htau 0
  have hcurv_pos : 0 < curv0 := by
    have ha2 : 0 < a ^ 2 := sq_pos_of_ne_zero ha
    positivity
  have hderivS_eq : deriv (twoLevelSFF Delta0 a tau) =
      fun phi : ℝ => (4 * a ^ 2 / tau ^ 2) * phi *
        Real.exp (-((Delta0 ^ 2 + 4 * a ^ 2 * phi ^ 2) / (2 * tau ^ 2))) := by
    funext phi
    exact (hasDerivAt_twoLevelSFF Delta0 a tau htau phi).deriv
  have hderivF_eq : deriv (twoLevelMexicanHat Delta0 a tau mu) =
      fun phi : ℝ => (4 * a ^ 2 / tau ^ 2) * phi *
        Real.exp (-((Delta0 ^ 2 + 4 * a ^ 2 * phi ^ 2) / (2 * tau ^ 2))) - mu * Real.sin phi := by
    funext phi
    exact (hasDerivAt_twoLevelMexicanHat Delta0 a tau mu htau phi).deriv
  have hS2_at0 : HasDerivAt (deriv (twoLevelSFF Delta0 a tau)) curv0 0 := by
    rw [hderivS_eq]
    have hlin : HasDerivAt (fun x : ℝ => (4 * a ^ 2 / tau ^ 2) * x) (4 * a ^ 2 / tau ^ 2) 0 := by
      simpa using (hasDerivAt_id (0 : ℝ)).const_mul (4 * a ^ 2 / tau ^ 2)
    have hexp_inner : HasDerivAt (fun x : ℝ => -((Delta0 ^ 2 + 4 * a ^ 2 * x ^ 2) / (2 * tau ^ 2))) 0 0 := by
      have h1 : HasDerivAt (fun x : ℝ => x ^ 2) 0 0 := by
        simpa using (hasDerivAt_pow 2 (0 : ℝ))
      have h2 : HasDerivAt (fun x : ℝ => Delta0 ^ 2 + 4 * a ^ 2 * x ^ 2) 0 0 := by
        simpa using (h1.const_mul (4 * a ^ 2)).const_add (Delta0 ^ 2)
      simpa using (h2.div_const (2 * tau ^ 2)).fun_neg
    have hexp := hexp_inner.exp
    have hprod := hlin.fun_mul hexp
    simpa [curv0] using hprod
  have hF2_at0 : HasDerivAt (deriv (twoLevelMexicanHat Delta0 a tau mu)) (curv0 - mu) 0 := by
    rw [hderivF_eq]
    have h1 : HasDerivAt (fun phi : ℝ => (4 * a ^ 2 / tau ^ 2) * phi *
        Real.exp (-((Delta0 ^ 2 + 4 * a ^ 2 * phi ^ 2) / (2 * tau ^ 2)))) curv0 0 := by
      simpa [hderivS_eq] using hS2_at0
    have h2 : HasDerivAt (fun phi : ℝ => mu * Real.sin phi) mu 0 := by
      simpa using (Real.hasDerivAt_sin 0).const_mul mu
    exact h1.fun_sub h2
  refine ⟨hS0, hF0, hcurv_pos, hS2_at0, hF2_at0, by constructor <;> intro h <;> linarith, ?_⟩
  intro phi hphi
  unfold twoLevelSFF
  have ha2 : 0 < a ^ 2 := sq_pos_of_ne_zero ha
  have hphi2 : 0 < phi ^ 2 := sq_pos_of_ne_zero hphi
  have htau2 : 0 < 2 * tau ^ 2 := by positivity
  have harg : -((Delta0 ^ 2 + 4 * a ^ 2 * phi ^ 2) / (2 * tau ^ 2)) <
      -((Delta0 ^ 2 + 4 * a ^ 2 * (0 : ℝ) ^ 2) / (2 * tau ^ 2)) := by
    have hnum : Delta0 ^ 2 + 4 * a ^ 2 * (0 : ℝ) ^ 2 < Delta0 ^ 2 + 4 * a ^ 2 * phi ^ 2 := by
      nlinarith
    have hdiv := div_lt_div_of_pos_right hnum htau2
    linarith
  have hexp := Real.exp_lt_exp.mpr harg
  linarith

/-- Intensive Spectral Form-Factor Distinguishability of an `n`-level spectrum `E`. -/
def sffDist {n : ℕ} (tau : ℝ) (E : Fin n → ℝ) : ℝ :=
  -(1 / (n : ℝ)) * ∑ i : Fin n, ∑ j : Fin n, Real.exp (-((E i - E j) ^ 2 / (2 * tau ^ 2)))

/-- Theorem 4: Exact shift invariance, permutation (unitary-spectrum) invariance, tight bounds
`[-n, -1]`, and exact complete-degeneracy characterization of `sffDist`. -/
theorem sff_distinguishability_invariance_and_bounds
    {n : ℕ} (hn : 0 < n) {tau : ℝ} (htau : 0 < tau) (E : Fin n → ℝ) :
    (∀ c : ℝ, sffDist tau (fun i => E i + c) = sffDist tau E) ∧
    (∀ σ : Equiv.Perm (Fin n), sffDist tau (E ∘ σ) = sffDist tau E) ∧
    (-(n : ℝ) ≤ sffDist tau E ∧ sffDist tau E ≤ -1) ∧
    (sffDist tau E = -(n : ℝ) ↔ ∀ i j : Fin n, E i = E j) := by
  have hn_pos : (0 : ℝ) < (n : ℝ) := Nat.cast_pos.mpr hn
  have htau2 : 0 < 2 * tau ^ 2 := by positivity
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro c
    unfold sffDist
    congr 1
    refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
    have hsub : (E i + c) - (E j + c) = E i - E j := by ring
    rw [hsub]
  · intro σ
    unfold sffDist
    congr 1
    have h1 : ∀ i : Fin n,
        ∑ j : Fin n, Real.exp (-(((E ∘ σ) i - (E ∘ σ) j) ^ 2 / (2 * tau ^ 2))) =
        ∑ j : Fin n, Real.exp (-((E (σ i) - E j) ^ 2 / (2 * tau ^ 2))) := fun i =>
      Fintype.sum_equiv σ _ _ (fun j => rfl)
    simp_rw [h1]
    exact Fintype.sum_equiv σ _ _ (fun i => rfl)
  · constructor
    · unfold sffDist
      have hle_sum : ∑ i : Fin n, ∑ j : Fin n,
          Real.exp (-((E i - E j) ^ 2 / (2 * tau ^ 2))) ≤ (n : ℝ) * (n : ℝ) := by
        calc ∑ i : Fin n, ∑ j : Fin n, Real.exp (-((E i - E j) ^ 2 / (2 * tau ^ 2)))
            ≤ ∑ _i : Fin n, ∑ _j : Fin n, (1 : ℝ) := by
              refine Finset.sum_le_sum fun i _ => Finset.sum_le_sum fun j _ => ?_
              rw [Real.exp_le_one_iff]
              have : 0 ≤ (E i - E j) ^ 2 / (2 * tau ^ 2) := by positivity
              linarith
          _ = (n : ℝ) * (n : ℝ) := by simp [Finset.sum_const, nsmul_eq_mul]
      have hdiv : (1 / (n : ℝ)) * ∑ i : Fin n, ∑ j : Fin n,
          Real.exp (-((E i - E j) ^ 2 / (2 * tau ^ 2))) ≤ (n : ℝ) := by
        calc (1 / (n : ℝ)) * ∑ i : Fin n, ∑ j : Fin n,
              Real.exp (-((E i - E j) ^ 2 / (2 * tau ^ 2)))
            ≤ (1 / (n : ℝ)) * ((n : ℝ) * (n : ℝ)) :=
              mul_le_mul_of_nonneg_left hle_sum (by positivity)
          _ = (n : ℝ) := by field_simp [hn_pos.ne']
      linarith
    · unfold sffDist
      have hge_sum : (n : ℝ) ≤ ∑ i : Fin n, ∑ j : Fin n,
          Real.exp (-((E i - E j) ^ 2 / (2 * tau ^ 2))) := by
        calc (n : ℝ)
            = ∑ _i : Fin n, (1 : ℝ) := by simp [Finset.sum_const, nsmul_eq_mul]
          _ ≤ ∑ i : Fin n, ∑ j : Fin n, Real.exp (-((E i - E j) ^ 2 / (2 * tau ^ 2))) := by
              refine Finset.sum_le_sum fun i _ => ?_
              have hdiag : (1 : ℝ) = Real.exp (-((E i - E i) ^ 2 / (2 * tau ^ 2))) := by simp
              rw [hdiag]
              exact Finset.single_le_sum (f := fun j => Real.exp (-((E i - E j) ^ 2 / (2 * tau ^ 2))))
                (fun j _ => (Real.exp_pos _).le) (Finset.mem_univ i)
      have hdiv : (1 : ℝ) ≤ (1 / (n : ℝ)) * ∑ i : Fin n, ∑ j : Fin n,
          Real.exp (-((E i - E j) ^ 2 / (2 * tau ^ 2))) := by
        calc (1 : ℝ) = (1 / (n : ℝ)) * (n : ℝ) := by field_simp [hn_pos.ne']
          _ ≤ (1 / (n : ℝ)) * ∑ i : Fin n, ∑ j : Fin n,
              Real.exp (-((E i - E j) ^ 2 / (2 * tau ^ 2))) :=
            mul_le_mul_of_nonneg_left hge_sum (by positivity)
      linarith
  · constructor
    · intro heq
      unfold sffDist at heq
      have hsum_eq : ∑ i : Fin n, ∑ j : Fin n,
          Real.exp (-((E i - E j) ^ 2 / (2 * tau ^ 2))) = (n : ℝ) * (n : ℝ) := by
        have h1 : (1 / (n : ℝ)) * ∑ i : Fin n, ∑ j : Fin n,
            Real.exp (-((E i - E j) ^ 2 / (2 * tau ^ 2))) = (n : ℝ) := by linarith
        calc ∑ i : Fin n, ∑ j : Fin n, Real.exp (-((E i - E j) ^ 2 / (2 * tau ^ 2)))
            = (n : ℝ) * ((1 / (n : ℝ)) * ∑ i : Fin n, ∑ j : Fin n,
                Real.exp (-((E i - E j) ^ 2 / (2 * tau ^ 2)))) := by field_simp [hn_pos.ne']
          _ = (n : ℝ) * (n : ℝ) := by rw [h1]
      have hdiff0 : ∑ i : Fin n, ∑ j : Fin n,
          (1 - Real.exp (-((E i - E j) ^ 2 / (2 * tau ^ 2)))) = 0 := by
        have hones : ∑ _i : Fin n, ∑ _j : Fin n, (1 : ℝ) = (n : ℝ) * (n : ℝ) := by
          simp [Finset.sum_const, nsmul_eq_mul]
        simp_rw [Finset.sum_sub_distrib]
        linarith
      intro i j
      have hterm_nn : ∀ a ∈ (Finset.univ : Finset (Fin n)), ∀ b ∈ (Finset.univ : Finset (Fin n)),
          0 ≤ 1 - Real.exp (-((E a - E b) ^ 2 / (2 * tau ^ 2))) := by
        intro a _ b _
        have hle1 : Real.exp (-((E a - E b) ^ 2 / (2 * tau ^ 2))) ≤ 1 := by
          rw [Real.exp_le_one_iff]
          have : 0 ≤ (E a - E b) ^ 2 / (2 * tau ^ 2) := by positivity
          linarith
        linarith
      have hi0 : ∑ b : Fin n, (1 - Real.exp (-((E i - E b) ^ 2 / (2 * tau ^ 2)))) = 0 :=
        (Finset.sum_eq_zero_iff_of_nonneg (fun a ha => Finset.sum_nonneg (hterm_nn a ha))).mp
          hdiff0 i (Finset.mem_univ i)
      have hij0 : 1 - Real.exp (-((E i - E j) ^ 2 / (2 * tau ^ 2))) = 0 :=
        (Finset.sum_eq_zero_iff_of_nonneg (hterm_nn i (Finset.mem_univ i))).mp
          hi0 j (Finset.mem_univ j)
      have hexp1 : Real.exp (-((E i - E j) ^ 2 / (2 * tau ^ 2))) = Real.exp 0 := by
        rw [Real.exp_zero]; linarith
      have harg0 : -((E i - E j) ^ 2 / (2 * tau ^ 2)) = 0 := Real.exp_injective hexp1
      have hsq0 : (E i - E j) ^ 2 = 0 := by
        have hdiv0 : (E i - E j) ^ 2 / (2 * tau ^ 2) = 0 := by linarith
        exact (div_eq_zero_iff.mp hdiv0).resolve_right htau2.ne'
      linarith [sq_eq_zero_iff.mp hsq0]
    · intro hall
      unfold sffDist
      have hsum : ∑ i : Fin n, ∑ j : Fin n,
          Real.exp (-((E i - E j) ^ 2 / (2 * tau ^ 2))) = (n : ℝ) * (n : ℝ) := by
        have h1 : ∀ i j : Fin n, Real.exp (-((E i - E j) ^ 2 / (2 * tau ^ 2))) = 1 := by
          intro i j; rw [hall i j]; simp
        simp_rw [h1]
        simp [Finset.sum_const, nsmul_eq_mul]
      rw [hsum]
      field_simp [hn_pos.ne']

/-! ## Section 3: Pandey–Mehta Universal Finite-Size Scaling & Cross-Octave Collapse -/

/-- Exact Pandey–Mehta transition parameter `Λ = (‖H_antisym‖_F² / q²) / Δ²`
for sparse antisymmetric Frobenius norm squared `cA * q * φ²` and mean spacing `Δ = B / q`. -/
def pandeyLambda (q cA B phi : ℝ) : ℝ :=
  (cA * q * phi ^ 2 / q ^ 2) / (B / q) ^ 2

/-- Theorem 5: First-principles Pandey–Mehta dimension-scaling law:
exact collapse under `φ = λ / √q` (`α = 1/2`), strict early-saturation drift under bare
`φ > 0` (`α = 0`), and strict undershoot drift under linear `φ = λ / q` (`α = 1`). -/
theorem pandey_mehta_dimension_scaling_law
    {cA B : ℝ} (hcA : 0 < cA) (hB : 0 < B) :
    (∀ q phi : ℝ, 0 < q → pandeyLambda q cA B phi = (cA / B ^ 2) * q * phi ^ 2) ∧
    (∀ q1 q2 lam : ℝ, 0 < q1 → 0 < q2 →
      pandeyLambda q1 cA B (lam / Real.sqrt q1) = pandeyLambda q2 cA B (lam / Real.sqrt q2)) ∧
    (∀ q1 q2 phi : ℝ, 0 < q1 → q1 < q2 → phi ≠ 0 →
      pandeyLambda q1 cA B phi < pandeyLambda q2 cA B phi) ∧
    (∀ q1 q2 lam : ℝ, 0 < q1 → q1 < q2 → lam ≠ 0 →
      pandeyLambda q2 cA B (lam / q2) < pandeyLambda q1 cA B (lam / q1)) := by
  have hred : ∀ q phi : ℝ, 0 < q → pandeyLambda q cA B phi = (cA / B ^ 2) * q * phi ^ 2 := by
    intro q phi hq
    unfold pandeyLambda
    field_simp [hq.ne', hB.ne']
  have hcB : 0 < cA / B ^ 2 := by positivity
  refine ⟨hred, ?_, ?_, ?_⟩
  · intro q1 q2 lam hq1 hq2
    rw [hred q1 _ hq1, hred q2 _ hq2]
    have hs1 : (Real.sqrt q1) ^ 2 = q1 := Real.sq_sqrt hq1.le
    have hs2 : (Real.sqrt q2) ^ 2 = q2 := Real.sq_sqrt hq2.le
    rw [div_pow, hs1, div_pow, hs2]
    field_simp [hq1.ne', hq2.ne']
  · intro q1 q2 phi hq1 h12 hphi
    rw [hred q1 phi hq1, hred q2 phi (lt_trans hq1 h12)]
    have hphi2 : 0 < phi ^ 2 := sq_pos_of_ne_zero hphi
    have h1 : (cA / B ^ 2) * q1 < (cA / B ^ 2) * q2 := mul_lt_mul_of_pos_left h12 hcB
    exact mul_lt_mul_of_pos_right h1 hphi2
  · intro q1 q2 lam hq1 h12 hlam
    have hq2 : 0 < q2 := lt_trans hq1 h12
    rw [hred q2 _ hq2, hred q1 _ hq1]
    have hlam2 : 0 < lam ^ 2 := sq_pos_of_ne_zero hlam
    have hinv : (1 / q2) < (1 / q1) := one_div_lt_one_div_of_lt hq1 h12
    have hL : (cA / B ^ 2) * q2 * (lam / q2) ^ 2 = (cA / B ^ 2) * lam ^ 2 * (1 / q2) := by
      field_simp [hq2.ne']
    have hR : (cA / B ^ 2) * q1 * (lam / q1) ^ 2 = (cA / B ^ 2) * lam ^ 2 * (1 / q1) := by
      field_simp [hq1.ne']
    rw [hL, hR]
    exact mul_lt_mul_of_pos_left hinv (mul_pos hcB hlam2)

/-- Mean squared cross-octave dispersion across 3 octave curves on a `G`-point grid. -/
def collapseVar {G : ℕ} (f1 f2 f3 : Fin G → ℝ) : ℝ :=
  (1 / (3 * (G : ℝ))) * ∑ g : Fin G,
    let m := (f1 g + f2 g + f3 g) / 3
    ((f1 g - m) ^ 2 + (f2 g - m) ^ 2 + (f3 g - m) ^ 2)

/-- Theorem 6: Cross-octave collapse dispersion is nonnegative, vanishes iff all 3 octave curves
coincide identically on every grid point, and is bounded below by `δ² / (6 G)` whenever Octaves 1
and 3 differ by at least `δ > 0` at some grid point. -/
theorem cross_octave_collapse_rmse_identities
    {G : ℕ} (hG : 0 < G) (f1 f2 f3 : Fin G → ℝ) :
    0 ≤ collapseVar f1 f2 f3 ∧
    (collapseVar f1 f2 f3 = 0 ↔ ∀ g : Fin G, f1 g = f2 g ∧ f2 g = f3 g) ∧
    (∀ g0 : Fin G, ∀ δ : ℝ, 0 < δ → δ ≤ |f1 g0 - f3 g0| →
      δ ^ 2 / (6 * (G : ℝ)) ≤ collapseVar f1 f2 f3) := by
  have hG_pos : (0 : ℝ) < (G : ℝ) := Nat.cast_pos.mpr hG
  have h3G_pos : (0 : ℝ) < 3 * (G : ℝ) := by positivity
  have hterm_nn : ∀ g : Fin G,
      0 ≤ (f1 g - (f1 g + f2 g + f3 g) / 3) ^ 2 +
          (f2 g - (f1 g + f2 g + f3 g) / 3) ^ 2 +
          (f3 g - (f1 g + f2 g + f3 g) / 3) ^ 2 := fun g => by positivity
  refine ⟨?_, ?_, ?_⟩
  · unfold collapseVar
    exact mul_nonneg (by positivity) (Finset.sum_nonneg fun g _ => hterm_nn g)
  · unfold collapseVar
    constructor
    · intro h0
      have hsum0 : ∑ g : Fin G,
          ((f1 g - (f1 g + f2 g + f3 g) / 3) ^ 2 +
           (f2 g - (f1 g + f2 g + f3 g) / 3) ^ 2 +
           (f3 g - (f1 g + f2 g + f3 g) / 3) ^ 2) = 0 :=
        (mul_eq_zero.mp h0).resolve_left (by positivity)
      intro g
      have hg0 := (Finset.sum_eq_zero_iff_of_nonneg (fun i _ => hterm_nn i)).mp hsum0 g (Finset.mem_univ g)
      have ha : (f1 g - (f1 g + f2 g + f3 g) / 3) ^ 2 = 0 := by nlinarith [sq_nonneg (f1 g - (f1 g + f2 g + f3 g) / 3), sq_nonneg (f2 g - (f1 g + f2 g + f3 g) / 3), sq_nonneg (f3 g - (f1 g + f2 g + f3 g) / 3)]
      have hb : (f2 g - (f1 g + f2 g + f3 g) / 3) ^ 2 = 0 := by nlinarith [sq_nonneg (f1 g - (f1 g + f2 g + f3 g) / 3), sq_nonneg (f2 g - (f1 g + f2 g + f3 g) / 3), sq_nonneg (f3 g - (f1 g + f2 g + f3 g) / 3)]
      have hc : (f3 g - (f1 g + f2 g + f3 g) / 3) ^ 2 = 0 := by nlinarith [sq_nonneg (f1 g - (f1 g + f2 g + f3 g) / 3), sq_nonneg (f2 g - (f1 g + f2 g + f3 g) / 3), sq_nonneg (f3 g - (f1 g + f2 g + f3 g) / 3)]
      have h1 := sq_eq_zero_iff.mp ha
      have h2 := sq_eq_zero_iff.mp hb
      have h3 := sq_eq_zero_iff.mp hc
      exact ⟨by linarith, by linarith⟩
    · intro hall
      have hsum0 : ∑ g : Fin G,
          ((f1 g - (f1 g + f2 g + f3 g) / 3) ^ 2 +
           (f2 g - (f1 g + f2 g + f3 g) / 3) ^ 2 +
           (f3 g - (f1 g + f2 g + f3 g) / 3) ^ 2) = 0 := by
        refine Finset.sum_eq_zero fun g _ => ?_
        obtain ⟨h12, h23⟩ := hall g
        rw [h12, h23]; ring
      rw [hsum0, mul_zero]
  · intro g0 δ hδ hgap
    unfold collapseVar
    have hsq_gap : δ ^ 2 ≤ (f1 g0 - f3 g0) ^ 2 := by
      rw [← sq_abs (f1 g0 - f3 g0)]
      exact pow_le_pow_left₀ hδ.le hgap 2
    have halg : (f1 g0 - f3 g0) ^ 2 / 2 ≤
        (f1 g0 - (f1 g0 + f2 g0 + f3 g0) / 3) ^ 2 +
        (f2 g0 - (f1 g0 + f2 g0 + f3 g0) / 3) ^ 2 +
        (f3 g0 - (f1 g0 + f2 g0 + f3 g0) / 3) ^ 2 := by
      have hid : (f1 g0 - (f1 g0 + f2 g0 + f3 g0) / 3) ^ 2 +
          (f2 g0 - (f1 g0 + f2 g0 + f3 g0) / 3) ^ 2 +
          (f3 g0 - (f1 g0 + f2 g0 + f3 g0) / 3) ^ 2 - (f1 g0 - f3 g0) ^ 2 / 2 =
          (2 * f2 g0 - f1 g0 - f3 g0) ^ 2 / 6 := by ring
      have hnn : 0 ≤ (2 * f2 g0 - f1 g0 - f3 g0) ^ 2 / 6 := by positivity
      linarith
    have hsingle := Finset.single_le_sum
      (f := fun g : Fin G =>
        (f1 g - (f1 g + f2 g + f3 g) / 3) ^ 2 +
        (f2 g - (f1 g + f2 g + f3 g) / 3) ^ 2 +
        (f3 g - (f1 g + f2 g + f3 g) / 3) ^ 2)
      (fun g _ => hterm_nn g) (Finset.mem_univ g0)
    have hbound : δ ^ 2 / 2 ≤ ∑ g : Fin G,
        ((f1 g - (f1 g + f2 g + f3 g) / 3) ^ 2 +
         (f2 g - (f1 g + f2 g + f3 g) / 3) ^ 2 +
         (f3 g - (f1 g + f2 g + f3 g) / 3) ^ 2) := by linarith
    have hmul := mul_le_mul_of_nonneg_left hbound (by positivity : (0 : ℝ) ≤ 1 / (3 * (G : ℝ)))
    have hEq : (1 / (3 * (G : ℝ))) * (δ ^ 2 / 2) = δ ^ 2 / (6 * (G : ℝ)) := by
      field_simp [hG_pos.ne']; ring
    linarith

/-! ## Section 4: Full 3-Generator Adelic Hamiltonian, Wigner Repulsion & Metriplectic Laws -/

def shiftPowMat (q : ℕ) (k : ZMod q) : Matrix (ZMod q) (ZMod q) ℂ :=
  Matrix.of fun y x => if y = x + k then 1 else 0

def dilMat (q : ℕ) (a : ZMod q) : Matrix (ZMod q) (ZMod q) ℂ :=
  Matrix.of fun y x => if y = a * x then 1 else 0

def weylGen (q : ℕ) [NeZero q] (k a : ZMod q) : Matrix (ZMod q) (ZMod q) ℂ :=
  shiftPowMat q k * dilMat q a

private lemma weylGen_entry (q : ℕ) [NeZero q] (k a y x : ZMod q) :
    weylGen q k a y x = if y = a * x + k then 1 else 0 := by
  unfold weylGen
  simp only [Matrix.mul_apply, shiftPowMat, dilMat, Matrix.of_apply]
  have h1 : ∀ z : ZMod q,
      (if y = z + k then (1 : ℂ) else 0) * (if z = a * x then (1 : ℂ) else 0) =
      if z = a * x then (if y = a * x + k then 1 else 0) else 0 := by
    intro z; split_ifs <;> simp_all
  simp_rw [h1]
  rw [Finset.sum_ite_eq' Finset.univ (a * x)]
  simp

def fluxBlock {q : ℕ} (W : Matrix (ZMod q) (ZMod q) ℂ) (Φ : ℝ) : Matrix (ZMod q) (ZMod q) ℂ :=
  Complex.exp ((Φ : ℂ) * Complex.I) • W + Complex.exp (-((Φ : ℂ) * Complex.I)) • Wᴴ

def adelicH3 {q : ℕ} [NeZero q] (V : ZMod q → ℝ) (Φ₂ Φ₃ Φ₅ K : ℝ) : Matrix (ZMod q) (ZMod q) ℂ :=
  Matrix.diagonal (fun x => (V x : ℂ)) +
    ((K / 6 : ℝ) : ℂ) •
      (fluxBlock (weylGen q 1 2) Φ₂ + fluxBlock (weylGen q 2 3) Φ₃ + fluxBlock (weylGen q 3 5) Φ₅)

private lemma fluxBlock_herm {q : ℕ} (W : Matrix (ZMod q) (ZMod q) ℂ) (Φ : ℝ) :
    (fluxBlock W Φ)ᴴ = fluxBlock W Φ := by
  unfold fluxBlock
  rw [Matrix.conjTranspose_add, Matrix.conjTranspose_smul, Matrix.conjTranspose_smul,
    Matrix.conjTranspose_conjTranspose]
  have he1 : star (Complex.exp ((Φ : ℂ) * Complex.I)) = Complex.exp (-((Φ : ℂ) * Complex.I)) := by
    rw [Complex.star_def, ← Complex.exp_conj]; simp
  have he2 : star (Complex.exp (-((Φ : ℂ) * Complex.I))) = Complex.exp ((Φ : ℂ) * Complex.I) := by
    rw [Complex.star_def, ← Complex.exp_conj]; simp
  rw [he1, he2, add_comm]

private lemma weylGen_conjT_eq_T (q : ℕ) [NeZero q] (k a : ZMod q) :
    (weylGen q k a)ᴴ = (weylGen q k a)ᵀ := by
  ext i j
  simp only [Matrix.conjTranspose_apply, Matrix.transpose_apply, weylGen_entry]
  split_ifs <;> simp

private lemma zmod_nat_ne_zero {q n : ℕ} (hn : 0 < n) (hlt : n < q) :
    ((n : ℕ) : ZMod q) ≠ 0 := by
  intro h
  have hdvd : q ∣ n := (ZMod.natCast_eq_zero_iff n q).mp h
  exact absurd (Nat.le_of_dvd hn hdvd) (by omega)

/-- Theorem 7: Full 3-generator Adelic shift–dilation Hamiltonian symmetries for all `q ≥ 11`. -/
theorem three_generator_chiral_hermiticity_and_trs_law
    {q : ℕ} [NeZero q] (hq : 11 ≤ q) (V : ZMod q → ℝ) (Φ₂ Φ₃ Φ₅ K : ℝ) :
    (adelicH3 V Φ₂ Φ₃ Φ₅ K)ᴴ = adelicH3 V Φ₂ Φ₃ Φ₅ K ∧
    adelicH3 V Φ₂ Φ₃ Φ₅ 0 = Matrix.diagonal (fun x => (V x : ℂ)) ∧
    (adelicH3 V 0 0 0 K)ᵀ = adelicH3 V 0 0 0 K ∧
    (K ≠ 0 → Real.sin Φ₂ ≠ 0 → (adelicH3 V Φ₂ Φ₃ Φ₅ K)ᵀ ≠ adelicH3 V Φ₂ Φ₃ Φ₅ K) := by
  have hW2T := weylGen_conjT_eq_T q 1 2
  have hW3T := weylGen_conjT_eq_T q 2 3
  have hW5T := weylGen_conjT_eq_T q 3 5
  refine ⟨?_, ?_, ?_, ?_⟩
  · unfold adelicH3
    rw [Matrix.conjTranspose_add, Matrix.diagonal_conjTranspose, Matrix.conjTranspose_smul,
      Matrix.conjTranspose_add, Matrix.conjTranspose_add,
      fluxBlock_herm, fluxBlock_herm, fluxBlock_herm]
    have hdiag : star (fun x : ZMod q => (V x : ℂ)) = (fun x => (V x : ℂ)) := by funext x; simp
    have hKstar : star (((K / 6 : ℝ) : ℂ)) = ((K / 6 : ℝ) : ℂ) := by simp
    rw [hdiag, hKstar]
  · unfold adelicH3; simp
  · unfold adelicH3 fluxBlock
    simp only [Complex.ofReal_zero, zero_mul, neg_zero, Complex.exp_zero, one_smul]
    rw [Matrix.transpose_add, Matrix.diagonal_transpose, Matrix.transpose_smul,
      Matrix.transpose_add, Matrix.transpose_add,
      Matrix.transpose_add, Matrix.transpose_add, Matrix.transpose_add,
      hW2T, hW3T, hW5T,
      Matrix.transpose_transpose, Matrix.transpose_transpose, Matrix.transpose_transpose,
      add_comm (weylGen q 1 2)ᵀ, add_comm (weylGen q 2 3)ᵀ, add_comm (weylGen q 3 5)ᵀ]
  · intro hK hsin hsym
    have hent := congrFun (congrFun hsym (1 : ZMod q)) (0 : ZMod q)
    simp only [Matrix.transpose_apply, adelicH3, fluxBlock, Matrix.add_apply,
      Matrix.diagonal_apply, Matrix.smul_apply, smul_eq_mul, hW2T, hW3T, hW5T] at hent
    have h01 : (0 : ZMod q) ≠ 1 := by
      intro h; exact zmod_nat_ne_zero (by decide : 0 < 1) (by omega : 1 < q) (by simpa using h.symm)
    have h12 : (1 : ZMod q) ≠ 2 := by
      intro h
      have h10 : ((1 : ℕ) : ZMod q) = 0 := by
        have : (2 : ZMod q) - 1 = ((1 : ℕ) : ZMod q) := by norm_num
        rw [← this, ← h, sub_self]
      exact zmod_nat_ne_zero (by decide : 0 < 1) (by omega : 1 < q) h10
    have h13 : (1 : ZMod q) ≠ 3 := by
      intro h
      have h20 : ((2 : ℕ) : ZMod q) = 0 := by
        have : (3 : ZMod q) - 1 = ((2 : ℕ) : ZMod q) := by norm_num
        rw [← this, ← h, sub_self]
      exact zmod_nat_ne_zero (by decide : 0 < 2) (by omega : 2 < q) h20
    have h03 : (0 : ZMod q) ≠ (2 : ZMod q) + 1 := by
      intro h
      have : ((3 : ℕ) : ZMod q) = 0 := by
        have h3 : (2 : ZMod q) + 1 = ((3 : ℕ) : ZMod q) := by norm_num
        rw [← h3, ← h]
      exact zmod_nat_ne_zero (by decide : 0 < 3) (by omega : 3 < q) this
    have h05 : (0 : ZMod q) ≠ (3 : ZMod q) + 2 := by
      intro h
      have : ((5 : ℕ) : ZMod q) = 0 := by
        have h5 : (3 : ZMod q) + 2 = ((5 : ℕ) : ZMod q) := by norm_num
        rw [← h5, ← h]
      exact zmod_nat_ne_zero (by decide : 0 < 5) (by omega : 5 < q) this
    have h08 : (0 : ZMod q) ≠ (5 : ZMod q) + 3 := by
      intro h
      have : ((8 : ℕ) : ZMod q) = 0 := by
        have h8 : (5 : ZMod q) + 3 = ((8 : ℕ) : ZMod q) := by norm_num
        rw [← h8, ← h]
      exact zmod_nat_ne_zero (by decide : 0 < 8) (by omega : 8 < q) this
    have hW2_10 : weylGen q 1 2 1 0 = 1 := by rw [weylGen_entry]; simp
    have hW2_01 : weylGen q 1 2 0 1 = 0 := by rw [weylGen_entry]; simp [h03]
    have hW3_10 : weylGen q 2 3 1 0 = 0 := by rw [weylGen_entry]; simp [h12]
    have hW3_01 : weylGen q 2 3 0 1 = 0 := by rw [weylGen_entry]; simp [h05]
    have hW5_10 : weylGen q 3 5 1 0 = 0 := by rw [weylGen_entry]; simp [h13]
    have hW5_01 : weylGen q 3 5 0 1 = 0 := by rw [weylGen_entry]; simp [h08]
    simp only [h01, h01.symm, ↓reduceIte, zero_add, hW2_10, hW2_01, hW3_10, hW3_01,
      hW5_10, hW5_01, mul_zero, mul_one, add_zero, zero_add] at hent
    have hK6 : ((K / 6 : ℝ) : ℂ) ≠ 0 := Complex.ofReal_ne_zero.mpr (div_ne_zero hK (by norm_num))
    have hexp_eq : Complex.exp (-((Φ₂ : ℂ) * Complex.I)) = Complex.exp ((Φ₂ : ℂ) * Complex.I) :=
      mul_left_cancel₀ hK6 hent
    have him := congr_arg Complex.im hexp_eq
    have himL : (Complex.exp (-((Φ₂ : ℂ) * Complex.I))).im = -Real.sin Φ₂ := by
      have harg : -((Φ₂ : ℂ) * Complex.I) = ((-Φ₂ : ℝ) : ℂ) * Complex.I := by push_cast; ring
      rw [harg, Complex.exp_ofReal_mul_I_im, Real.sin_neg]
    have himR : (Complex.exp ((Φ₂ : ℂ) * Complex.I)).im = Real.sin Φ₂ :=
      Complex.exp_ofReal_mul_I_im Φ₂
    rw [himL, himR] at him
    exact hsin (by linarith)

def wignerPoisPDF (s : ℝ) : ℝ := Real.exp (-s)
def wignerGOEPDF (s : ℝ) : ℝ := (Real.pi / 2) * s * Real.exp (-(Real.pi * s ^ 2 / 4))
def wignerGUEPDF (s : ℝ) : ℝ := (32 / Real.pi ^ 2) * s ^ 2 * Real.exp (-(4 * s ^ 2 / Real.pi))

/-- Theorem 8: Exact Wigner-surmise short-gap density repulsion hierarchy
`p_U(s) < p_O(s) < p_P(s)` for all `s ∈ (0, 1/4]` and GOE–Poisson CDF ordering on `(0, 1]`. -/
theorem wigner_surmise_short_gap_hierarchy_rj15 :
    (∀ s : ℝ, 0 < s → s ≤ (1 / 4 : ℝ) →
      wignerGUEPDF s < wignerGOEPDF s ∧ wignerGOEPDF s < wignerPoisPDF s) ∧
    (∀ s : ℝ, 0 < s → s ≤ 1 →
      1 - Real.exp (-(Real.pi * s ^ 2 / 4)) < 1 - Real.exp (-s)) := by
  have hpi_lo : (3.14 : ℝ) < Real.pi := Real.pi_gt_d2
  have hpi_hi : Real.pi < (3.15 : ℝ) := Real.pi_lt_d2
  have hpi_pos : (0 : ℝ) < Real.pi := by linarith
  constructor
  · intro s hs0 hs4
    constructor
    · unfold wignerGUEPDF wignerGOEPDF
      have hpre : (32 / Real.pi ^ 2) * s < Real.pi / 2 := by
        rw [div_mul_eq_mul_div, div_lt_div_iff₀ (by positivity) (by norm_num : (0 : ℝ) < 2)]
        have hpi2 : (9 : ℝ) < Real.pi ^ 2 := by nlinarith
        have hpi3 : (27 : ℝ) < Real.pi ^ 3 := by nlinarith
        nlinarith
      have hpre_s : (32 / Real.pi ^ 2) * s ^ 2 < (Real.pi / 2) * s := by
        have := mul_lt_mul_of_pos_right hpre hs0; linarith
      have hexp_le : Real.exp (-(4 * s ^ 2 / Real.pi)) ≤ Real.exp (-(Real.pi * s ^ 2 / 4)) := by
        apply Real.exp_le_exp.mpr
        have h16 : Real.pi ^ 2 < 16 := by nlinarith
        have hcmp : Real.pi * s ^ 2 / 4 ≤ 4 * s ^ 2 / Real.pi := by
          rw [div_le_div_iff₀ (by norm_num : (0 : ℝ) < 4) hpi_pos]
          nlinarith [sq_nonneg s]
        linarith
      calc (32 / Real.pi ^ 2) * s ^ 2 * Real.exp (-(4 * s ^ 2 / Real.pi))
          ≤ (32 / Real.pi ^ 2) * s ^ 2 * Real.exp (-(Real.pi * s ^ 2 / 4)) :=
            mul_le_mul_of_nonneg_left hexp_le (by positivity)
        _ < (Real.pi / 2) * s * Real.exp (-(Real.pi * s ^ 2 / 4)) :=
            mul_lt_mul_of_pos_right hpre_s (Real.exp_pos _)
    · unfold wignerGOEPDF wignerPoisPDF
      have hexp1 : Real.exp (-(Real.pi * s ^ 2 / 4)) ≤ 1 := by
        rw [Real.exp_le_one_iff]
        have : 0 ≤ Real.pi * s ^ 2 / 4 := by positivity
        linarith
      have hlin : 1 - s ≤ Real.exp (-s) := by
        have := Real.add_one_le_exp (-s); linarith
      have hcoeff : (Real.pi / 2) * s < 1 - s := by nlinarith
      calc (Real.pi / 2) * s * Real.exp (-(Real.pi * s ^ 2 / 4))
          ≤ (Real.pi / 2) * s * 1 := mul_le_mul_of_nonneg_left hexp1 (by positivity)
        _ = (Real.pi / 2) * s := mul_one _
        _ < 1 - s := hcoeff
        _ ≤ Real.exp (-s) := hlin
  · intro s hs0 hs1
    have hlt : Real.pi * s ^ 2 / 4 < s := by
      have : Real.pi * s < 4 := by nlinarith
      nlinarith
    have hexp : Real.exp (-s) < Real.exp (-(Real.pi * s ^ 2 / 4)) :=
      Real.exp_lt_exp.mpr (by linarith)
    linarith

/-- Theorem 9: Component laws for the `J + M` metriplectic split (exact `J`-sector norm/energy
orthogonality, nonnegative `M`-sector `Foundation.CLR` dissipation sum, and `r_c = 4` threshold). -/
theorem metriplectic_jm_component_laws_rj15
    {n m : ℕ} (H : Matrix (Fin n) (Fin n) ℂ) (hH : Hᴴ = H) (ψ : Fin n → ℂ)
    {η r : ℝ} (hη : 0 < η) (hr_pos : 0 < r) (c K : Fin m → ℝ) (hK : ∀ e, 0 < K e) :
    dotProduct (star ψ) ((-Complex.I) • (H *ᵥ ψ)) +
      dotProduct (star ((-Complex.I) • (H *ᵥ ψ))) ψ = 0 ∧
    dotProduct (star ψ) (H *ᵥ ((-Complex.I) • (H *ᵥ ψ))) +
      dotProduct (star ((-Complex.I) • (H *ᵥ ψ))) (H *ᵥ ψ) = 0 ∧
    0 ≤ ∑ e : Fin m, η * Foundation.Bessel.R0 (K e) *
      (c e - 2 * K e / (r * Foundation.Bessel.R0 (K e))) ^ 2 ∧
    (r ≤ 4 → ∀ ce k : ℝ, ce ≤ 1 → 0 < k → clrDrift η r ce k < 0) ∧
    (4 < r → ∃! Kstar : ℝ, 0 < Kstar ∧ clrDrift η r 1 Kstar = 0) := by
  have hH_sym : ∀ u v : Fin n → ℂ, dotProduct (star (H *ᵥ u)) v = dotProduct (star u) (H *ᵥ v) := by
    intro u v
    calc dotProduct (star (H *ᵥ u)) v
        = dotProduct (star u ᵥ* Hᴴ) v := by rw [Matrix.star_mulVec]
      _ = dotProduct (star u ᵥ* H) v := by rw [hH]
      _ = dotProduct (star u) (H *ᵥ v) := (Matrix.dotProduct_mulVec (star u) H v).symm
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · rw [dotProduct_smul, star_smul, smul_dotProduct, hH_sym ψ ψ]
    simp only [smul_eq_mul, star_neg, Complex.star_def, Complex.conj_I, neg_neg]
    ring
  · rw [Matrix.mulVec_smul, dotProduct_smul, star_smul, smul_dotProduct, hH_sym ψ (H *ᵥ ψ)]
    simp only [smul_eq_mul, star_neg, Complex.star_def, Complex.conj_I, neg_neg]
    ring
  · exact Finset.sum_nonneg fun e _ =>
      mul_nonneg (mul_nonneg hη.le (R0_pos_of_pos (K e) (hK e)).le) (sq_nonneg _)
  · intro hr4 ce k hce hk
    have h4r : 1 ≤ 4 / r := (one_le_div hr_pos).mpr hr4
    exact clrDrift_neg_of_le_four_div hη hr_pos (le_trans hce h4r) hk
  · intro hr4
    exact (clr_resting_existsUnique_iff hη hr_pos).mpr ((div_lt_one hr_pos).mpr hr4)

/-- Theorem 10: Direct Maxwell Multi-Scale Equal-Block Bridge
(`Foundation.Rung0.MaxwellOrganogenesisAndScaleLaws`). -/
theorem maxwell_coarse_graining_scale_bridge_rj15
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
    (0 < lam_bond ∧ lam_bond < lam_wall ∧ lam_wall < lam_angle ∧
      lam_angle < lam_intra_unused ∧ lam_intra_unused < lam_intra_sat) := by
  have hM_pos : 0 < M := by omega
  have hr_pos : 0 < r := by linarith
  have hmain := coarse_scale_meta_oscillator_reduction_and_timescale_hierarchy
  have hpart1 := hmain.1 hK hM_pos r T_spec η k_intra h u hu k_macro hr_pos hk_in hk_mac
  have hpart2 := hmain.2 hK hM r T_spec α η k_star hr hα hη hk_star hclr_eq
  exact ⟨hpart1.2.1, hpart1.2.2.1, hpart1.2.2.2.1, hpart2.2.2.2 hT_pos hT_upper hwall_lt⟩

end

end Platonic.SpectralBackactionScaling
