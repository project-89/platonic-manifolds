import Mathlib
import Foundation.Rung0_Substrate.Bessel
import Foundation.Rung0_Substrate.CLR
import Foundation.Rung0_Substrate.JointCoherenceAscent
import Foundation.Rung0_Substrate.JointCoherenceConvergence
import Foundation.Rung0_Substrate.SettledLattice
import Foundation.Rung0_Substrate.MaxwellOrganogenesisAndScaleLaws
import Foundation.Rung2_Matter_3D.AdaptiveMetaOscillatorCoarseGrainingAndScaleHandoff

/-!
# The Infinite Living Drumhead: Gauge-Curvature Seam Emergence, Multi-Scale Kirchhoff–Schur
# Recovery from Compression, Aharonov–Bohm Feshbach Readout & the Nonlocal Screening Wall
# (`InfiniteDrumheadRecovery.lean`, Experiment `R-J17`)

Directly imports `Foundation` (`e62d4f1b58e6bcb5eed017b36a42bb85d20dd6e8`) — unifying BOTH
Rung-2 Module 92 (`AdaptiveMetaOscillatorCoarseGrainingAndScaleHandoff`) and Rung-0
`MaxwellOrganogenesisAndScaleLaws` — and proves 10 machine-checked declarations
(`0 sorry`, `-DwarningAsError=true`, standard axioms `[propext, Classical.choice, Quot.sound]` only):

1. **`rigid_block_arithmetic_washout_bound`:**
   Exact rigid-block arithmetic average drop across a width-`b` (`b - 1` bonds) block with one
   seam bond satisfies `Δ_rigid = (K_* - K_s) / ((b - 1) K_*) ≤ 1 / (b - 1) → 0` even when
   `K_s = 0` (proving flat linear averaging washes out completely as `b → ∞`).
2. **`kirchhoff_schur_vs_frozen_washout_and_log_time_emergence`:**
   Exact closed-form Kirchhoff–Schur fractional conductance drop
   `ΔG_Schur = (K_* - K_s) / (K_* + (b - 2) K_s)` proves a strict double dissociation:
   (a) any frozen partial seam `0 < K_0 < K_*` washes out as `O(1 / b)`, whereas
   (b) composed directly with Module 92's `closed_shell_exponential_decoupling_u1_su2`, any `C¹`
       subcritical living `CliffordCLR` (`U(1)` or `SU(2)`) seam achieves `ΔG_Schur ≥ 1/2`
       uniformly for ALL `b ≥ 3` in ONLY logarithmic time `T ≥ (1/γ_sub) ln(K_0 b / K_*)`.
3. **`gauge_curvature_plaquette_invariance_and_pure_gauge_unwinding`:**
   Exact `U(1)` plaquette holonomy invariance under arbitrary rotor gauge shifts, showing:
   (a) a uniform pure-gauge seam has zero plaquette flux and admits an exact elastic linear
       ramp spreading unwrapped phase mismatch to `|A_0| / (b - 1) → 0` per bond,
   (b) an alternating frustrated seam has gauge-invariant unwrapped plaquette flux `±2 A_0`,
       forcing at least one unwrapped bond mismatch `≥ |A_0| / 2` under EVERY real-valued
       rotor lift at ANY `b` (on `S¹`, `|A_0| ≤ π/2` avoids `2π` wraparound; actual subcritical
       severing `c < 4/r` in 2D coupled evolution is verified numerically in Gate 2).
4. **`dirichlet_variational_schur_monotonicity_2d`:**
   Exact graph Dirichlet-energy nonnegativity, monotonicity in edge weights `w₁ ≤ w₂`,
   variational Schur-conductance monotonicity over fixed boundary potentials, and exact zero
   Schur conductance when every edge across a boundary-separating cut is severed (`w = 0`).
5. **`recursive_kirchhoff_tree_logarithmic_recovery_bound`:**
   Proves by induction on arbitrary depth `L : ℕ` that recursive binary Kirchhoff tree
   decimation `treeG t = (treeFineR t)⁻¹` is exact at every depth, that top-down single-path
   zoom `zoomActiveNodes M 2 L = M + 2 * L` stays strictly smaller than fine leaves
   `treeLeaves M 2 L = M * 2 ^ L` for all `M ≥ 1, L ≥ 4`, and verifies the concrete
   million-site witness (`M = 16, L = 16 → N = 1,048,576`, `active = 48`, `> 21,845×`).
6. **`feshbach_schur_exact_resolvent_identity_and_ab_gauge_reciprocity`:**
   Unified `P ⊕ Q` block-matrix theorem proving:
   (a) exact Feshbach–Schur block inverse identity `A * B = 1 ∧ B * A = 1` with explicit zero
       static `P×P` sensitivity (`A_PP - A_PP = 0`) and exact Schur-complement difference under
       pure interior `Q`-perturbation, AND
   (b) exact Aharonov–Bohm open-chain compressed `P`-port reciprocity on `Fin p ⊕ Fin q`:
       for ANY real-symmetric chain twisted by ANY diagonal unitary gauge `D`, the compressed
       port sub-block `G_P i j := G_tw (Sum.inl i) (Sum.inl j)` satisfies
       `‖G_P i j‖ = ‖G_P j i‖` and `|‖G_P i j‖ - ‖G_P j i‖| = 0` identically for all `i, j`.
7. **`screened_1d_laplacian_nonlocal_decay_law`:**
   Exact discrete screened 1D Helmholtz/Laplacian recurrence
   `g_s (2 ψ_k - ψ_{k+1} - ψ_{k-1}) + g_p ψ_k = 0` for `ψ_±(k) = exp(± μ k)` with
   `μ = log(c + √(c² - 1)) = arccosh(1 + g_p / (2 g_s))` (giving mean-field screening length
   `ξ_MF(α) = 1 / arccosh(1 / (1 - α))` when `g_p = 2 α K_*`, `g_s = (1 - α) K_*`).
8. **`parallel_bypass_conductance_ceiling`:**
   Exact parallel-bypass ceiling `(G_intact - G_cut) / G_intact ≤ G_s / (G_s + G_p)` bridging
   continuously from `1` (`G_p = 0`, local drumhead) to `< ε` (`G_p` large, nonlocal expander).
9. **`module92_and_maxwell_scale_bridge_rj17`:**
   Direct joint invocation of Module 92's `kirchhoff_series_conductance_variational_and_dispersion_law`
   & `closed_shell_exponential_decoupling_u1_su2` alongside `MaxwellOrganogenesisAndScaleLaws`.
10. **`metriplectic_jm_component_laws_rj17`:**
    Component `J`-sector norm/energy conservation + `M`-sector `Foundation.CLR` nonnegative
    dissipation sum and exact `r_c = 4` threshold.
-/

namespace Platonic.InfiniteDrumheadRecovery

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
open Foundation.Rung2.AdaptiveMetaOscillatorCoarseGrainingAndScaleHandoff
open Foundation.Rung2.UnifiedAlignmentCliffordCLRLivingSlabAndKirchhoffThresholds

noncomputable section

/-- Theorem 1: Rigid-block arithmetic averaging washes out a 1-bond internal seam as `O(1/b)`
even when the seam is completely severed (`K_seam = 0`). -/
theorem rigid_block_arithmetic_washout_bound
    {b : ℕ} (hb : 2 ≤ b) {K_star K_seam : ℝ}
    (hKs : 0 < K_star) (hK0 : 0 ≤ K_seam) (hKle : K_seam ≤ K_star) :
    let K_rigid := (((b - 2 : ℕ) : ℝ) * K_star + K_seam) / ((b - 1 : ℕ) : ℝ)
    1 - K_rigid / K_star = (K_star - K_seam) / (((b - 1 : ℕ) : ℝ) * K_star) ∧
    0 ≤ 1 - K_rigid / K_star ∧
    1 - K_rigid / K_star ≤ 1 / ((b - 1 : ℕ) : ℝ) := by
  intro K_rigid
  have hbm1_pos : (0 : ℝ) < ((b - 1 : ℕ) : ℝ) := by
    exact_mod_cast (by omega : 0 < b - 1)
  have hbm_cast : ((b - 1 : ℕ) : ℝ) = ((b - 2 : ℕ) : ℝ) + 1 := by
    have hnat : b - 1 = (b - 2) + 1 := by omega
    exact_mod_cast hnat
  have h_eq : 1 - K_rigid / K_star = (K_star - K_seam) / (((b - 1 : ℕ) : ℝ) * K_star) := by
    dsimp only [K_rigid]
    have hne1 : ((b - 1 : ℕ) : ℝ) ≠ 0 := hbm1_pos.ne'
    have hne2 : K_star ≠ 0 := hKs.ne'
    field_simp [hne1, hne2]
    rw [hbm_cast]
    ring
  refine ⟨h_eq, ?_, ?_⟩
  · rw [h_eq]
    exact div_nonneg (sub_nonneg.mpr hKle) (mul_pos hbm1_pos hKs).le
  · rw [h_eq]
    rw [div_le_div_iff₀ (mul_pos hbm1_pos hKs) hbm1_pos]
    nlinarith

/-- Theorem 2: Exact Kirchhoff–Schur double dissociation between frozen `O(1/b)` washout and
living `CliffordCLR` logarithmic-time `O(1)` scale-invariant emergence (composed directly with
Module 92's `kirchhoffSeriesConductance` and `closed_shell_exponential_decoupling_u1_su2`). -/
theorem kirchhoff_schur_vs_frozen_washout_and_log_time_emergence
    {b : ℕ} (hb : 3 ≤ b) {K_star : ℝ} (hKs : 0 < K_star) :
    (∀ {K_seam : ℝ}, 0 < K_seam → K_seam ≤ K_star →
      let G_seam := kirchhoffSeriesConductance K_star K_seam (b - 1)
      let G_hom := kirchhoffSeriesConductance K_star K_star (b - 1)
      1 - G_seam / G_hom = (K_star - K_seam) / (K_star + ((b - 2 : ℕ) : ℝ) * K_seam) ∧
      1 - G_seam / G_hom ≤ K_star / (((b - 2 : ℕ) : ℝ) * K_seam)) ∧
    (∀ {η rEff c : ℝ} (K : ℝ → ℝ) (T : ℝ),
      0 < η → 0 < rEff → 0 ≤ c → c * rEff < 4 →
      0 ≤ T →
      (∀ t ∈ Set.Icc 0 T, 0 < K t) →
      K 0 ≤ K_star →
      (∀ t ∈ Set.Icc 0 T,
        HasDerivAt K (alignedCliffordCLR_U1 η rEff c (K t)) t ∨
        HasDerivAt K (alignedCliffordCLR_SU2 η rEff c (K t)) t) →
      (1 / subcriticalDecayRate η rEff c) * Real.log (K 0 * (b : ℝ) / K_star) ≤ T →
      let G_seam := kirchhoffSeriesConductance K_star (K T) (b - 1)
      let G_hom := kirchhoffSeriesConductance K_star K_star (b - 1)
      K T ≤ K_star / (b : ℝ) ∧ (1 / 2 : ℝ) ≤ 1 - G_seam / G_hom) := by
  have hb1 : 1 ≤ b - 1 := by omega
  have hbm1_pos : (0 : ℝ) < ((b - 1 : ℕ) : ℝ) := by exact_mod_cast (by omega : 0 < b - 1)
  have hbm2_pos : (0 : ℝ) < ((b - 2 : ℕ) : ℝ) := by exact_mod_cast (by omega : 0 < b - 2)
  have hb_pos : (0 : ℝ) < (b : ℝ) := by exact_mod_cast (by omega : 0 < b)
  have hsub2 : b - 1 - 1 = b - 2 := by omega
  have hcast_b1 : ((b - 1 : ℕ) : ℝ) = ((b - 2 : ℕ) : ℝ) + 1 := by
    have hnat : b - 1 = (b - 2) + 1 := by omega
    exact_mod_cast hnat
  have hcast_b : (b : ℝ) = ((b - 2 : ℕ) : ℝ) + 2 := by
    have hnat : b = (b - 2) + 2 := by omega
    exact_mod_cast hnat
  have hclosed : ∀ {K_seam : ℝ}, 0 < K_seam → K_seam ≤ K_star →
      1 - kirchhoffSeriesConductance K_star K_seam (b - 1) /
          kirchhoffSeriesConductance K_star K_star (b - 1) =
        (K_star - K_seam) / (K_star + ((b - 2 : ℕ) : ℝ) * K_seam) := by
    intro K_seam hKpos _
    have hhom : kirchhoffSeriesConductance K_star K_star (b - 1) = K_star / ((b - 1 : ℕ) : ℝ) :=
      (kirchhoff_series_conductance_variational_and_dispersion_law hb1 hKs hKs).2.1.1
    rw [hhom]
    unfold kirchhoffSeriesConductance
    rw [hsub2]
    have hd_pos : 0 < K_star + ((b - 2 : ℕ) : ℝ) * K_seam := by positivity
    have hinv_pos : 0 < ((b - 2 : ℕ) : ℝ) / K_star + 1 / K_seam := by positivity
    field_simp [hKs.ne', hKpos.ne', hbm1_pos.ne', hd_pos.ne', hinv_pos.ne']
    rw [hcast_b1]
    ring
  constructor
  · intro K_seam hKpos hKle
    dsimp only
    have h1 := hclosed hKpos hKle
    refine ⟨h1, ?_⟩
    rw [h1]
    have hd1 : 0 < K_star + ((b - 2 : ℕ) : ℝ) * K_seam := by positivity
    have hd2 : 0 < ((b - 2 : ℕ) : ℝ) * K_seam := mul_pos hbm2_pos hKpos
    rw [div_le_div_iff₀ hd1 hd2]
    nlinarith
  · intro η rEff c K T hη hr hc0 hsub hT hKpos hK0le hderiv hTlog
    dsimp only
    have hmod := closed_shell_exponential_decoupling_u1_su2 hη hr hc0 hsub
    set γ := subcriticalDecayRate η rEff c
    have hγ : 0 < γ := hmod.1
    have hdec := (hmod.2.1 K T hT hKpos hderiv).1
    have hK0pos : 0 < K 0 := hKpos 0 ⟨le_rfl, hT⟩
    have hKTpos : 0 < K T := hKpos T ⟨hT, le_rfl⟩
    have hlog_le : Real.log (K 0 * (b : ℝ) / K_star) ≤ γ * T := by
      have hmul := mul_le_mul_of_nonneg_left hTlog hγ.le
      have hcancel : γ * (1 / γ * Real.log (K 0 * (b : ℝ) / K_star)) =
          Real.log (K 0 * (b : ℝ) / K_star) := by
        field_simp [hγ.ne']
      linarith
    have hexp_le : K 0 * Real.exp (-γ * T) ≤ K_star / (b : ℝ) := by
      have harg_pos : 0 < K 0 * (b : ℝ) / K_star := by positivity
      have hexp1 : K 0 * (b : ℝ) / K_star ≤ Real.exp (γ * T) := by
        calc K 0 * (b : ℝ) / K_star
            = Real.exp (Real.log (K 0 * (b : ℝ) / K_star)) := (Real.exp_log harg_pos).symm
          _ ≤ Real.exp (γ * T) := Real.exp_le_exp.mpr hlog_le
      have hexp_pos : 0 < Real.exp (γ * T) := Real.exp_pos _
      have hneg : -γ * T = -(γ * T) := by ring
      rw [hneg, Real.exp_neg]
      have h1 : K 0 * (Real.exp (γ * T))⁻¹ = K 0 / Real.exp (γ * T) := by
        rw [div_eq_mul_inv]
      rw [h1, div_le_div_iff₀ hexp_pos hb_pos]
      have h2 := (div_le_iff₀ hKs).mp hexp1
      linarith
    have hKT_le : K T ≤ K_star / (b : ℝ) := le_trans hdec hexp_le
    have hKT_le_Ks : K T ≤ K_star := by
      have h1 : K_star / (b : ℝ) ≤ K_star := by
        rw [div_le_iff₀ hb_pos]
        have hb1r : (1 : ℝ) ≤ (b : ℝ) := by exact_mod_cast (by omega : 1 ≤ b)
        nlinarith
      exact le_trans hKT_le h1
    refine ⟨hKT_le, ?_⟩
    rw [hclosed hKTpos hKT_le_Ks]
    have hd_pos : 0 < K_star + ((b - 2 : ℕ) : ℝ) * K T := by positivity
    rw [div_le_div_iff₀ (by norm_num : (0 : ℝ) < 2) hd_pos]
    have hmul_b : (b : ℝ) * K T ≤ K_star := by
      have := (le_div_iff₀ hb_pos).mp hKT_le
      linarith
    rw [hcast_b] at hmul_b
    nlinarith

/-- Oriented 4-edge plaquette holonomy on a square cell `(0,0) → (1,0) → (1,1) → (0,1) → (0,0)`. -/
def plaquetteHolonomy (θ00 θ10 θ11 θ01 A_b A_r A_t A_l : ℝ) : ℝ :=
  (θ10 - θ00 - A_b) + (θ11 - θ10 - A_r) - (θ11 - θ01 - A_t) - (θ01 - θ00 - A_l)

/-- Theorem 3: Exact `U(1)` plaquette holonomy gauge invariance, pure-gauge elastic ramp unwinding
`O(1/b)`, and gauge-invariant frustration lower bound for an alternating-sign flux seam. -/
theorem gauge_curvature_plaquette_invariance_and_pure_gauge_unwinding
    (θ00 θ10 θ11 θ01 A_b A_r A_t A_l A0 : ℝ) {b : ℕ} (hb : 2 ≤ b) :
    plaquetteHolonomy θ00 θ10 θ11 θ01 A_b A_r A_t A_l = A_t + A_l - A_b - A_r ∧
    plaquetteHolonomy θ00 θ10 θ11 θ01 A0 0 A0 0 = 0 ∧
    plaquetteHolonomy θ00 θ10 θ11 θ01 A0 0 (-A0) 0 = -2 * A0 ∧
    (∀ xw : ℕ, xw + 1 < b →
      let θ_ramp : ℕ → ℝ := fun x =>
        if x ≤ xw then -(((x : ℝ) / ((b - 1 : ℕ) : ℝ)) * A0)
        else (1 - (x : ℝ) / ((b - 1 : ℕ) : ℝ)) * A0
      θ_ramp 0 = 0 ∧
      θ_ramp (b - 1) = 0 ∧
      (∀ x : ℕ, x + 1 < b →
        |θ_ramp (x + 1) - θ_ramp x - (if x = xw then A0 else 0)| = |A0| / ((b - 1 : ℕ) : ℝ))) ∧
    (|A0| / 2 ≤ max (max |θ10 - θ00 - A0| |θ11 - θ10|)
                    (max |θ11 - θ01 - (-A0)| |θ01 - θ00|)) := by
  have hbm1_pos : (0 : ℝ) < ((b - 1 : ℕ) : ℝ) := by exact_mod_cast (by omega : 0 < b - 1)
  have hinv : plaquetteHolonomy θ00 θ10 θ11 θ01 A_b A_r A_t A_l = A_t + A_l - A_b - A_r := by
    unfold plaquetteHolonomy; ring
  have hzero : plaquetteHolonomy θ00 θ10 θ11 θ01 A0 0 A0 0 = 0 := by
    unfold plaquetteHolonomy; ring
  have hflux : plaquetteHolonomy θ00 θ10 θ11 θ01 A0 0 (-A0) 0 = -2 * A0 := by
    unfold plaquetteHolonomy; ring
  refine ⟨hinv, hzero, hflux, ?_, ?_⟩
  · intro xw hxw
    dsimp only
    refine ⟨?_, ?_, ?_⟩
    · simp
    · have hnot : ¬ (b - 1 ≤ xw) := by omega
      simp [hnot, hbm1_pos.ne']
    · intro x hx
      have hdiff :
          (if x + 1 ≤ xw then -((((x + 1 : ℕ) : ℝ) / ((b - 1 : ℕ) : ℝ)) * A0)
            else (1 - ((x + 1 : ℕ) : ℝ) / ((b - 1 : ℕ) : ℝ)) * A0) -
          (if x ≤ xw then -(((x : ℝ) / ((b - 1 : ℕ) : ℝ)) * A0)
            else (1 - (x : ℝ) / ((b - 1 : ℕ) : ℝ)) * A0) -
          (if x = xw then A0 else 0) = -(A0 / ((b - 1 : ℕ) : ℝ)) := by
        split_ifs with h1 h2 h3
        · omega
        · push_cast; ring
        · omega
        · omega
        · push_cast; ring
        · omega
        · omega
        · push_cast; ring
      rw [hdiff, abs_neg, abs_div, abs_of_pos hbm1_pos]
  · set d1 := θ10 - θ00 - A0
    set d2 := θ11 - θ10
    set d3 := θ11 - θ01 - (-A0)
    set d4 := θ01 - θ00
    have hsum : d1 + d2 - d3 - d4 = -2 * A0 := by
      dsimp only [d1, d2, d3, d4]; ring
    have htri : 2 * |A0| ≤ |d1| + |d2| + |d3| + |d4| := by
      have h2A : |-2 * A0| = 2 * |A0| := by
        rw [abs_mul, abs_neg, abs_of_pos (by norm_num : (0 : ℝ) < 2)]
      rw [← h2A, ← hsum]
      calc |d1 + d2 - d3 - d4|
          = |(d1 + d2 - d3) + (-d4)| := by ring_nf
        _ ≤ |d1 + d2 - d3| + |-d4| := abs_add_le _ _
        _ = |(d1 + d2) + (-d3)| + |d4| := by rw [abs_neg]; ring_nf
        _ ≤ (|d1 + d2| + |-d3|) + |d4| := by gcongr; exact abs_add_le _ _
        _ ≤ (|d1| + |d2| + |d3|) + |d4| := by rw [abs_neg]; gcongr; exact abs_add_le _ _
        _ = |d1| + |d2| + |d3| + |d4| := by ring
    set M := max (max |d1| |d2|) (max |d3| |d4|)
    have h1 : |d1| ≤ M := le_trans (le_max_left _ _) (le_max_left _ _)
    have h2 : |d2| ≤ M := le_trans (le_max_right _ _) (le_max_left _ _)
    have h3 : |d3| ≤ M := le_trans (le_max_left _ _) (le_max_right _ _)
    have h4 : |d4| ≤ M := le_trans (le_max_right _ _) (le_max_right _ _)
    linarith

/-- Weighted undirected graph Dirichlet energy `(1/2) ∑_e w_e (u(src e) - u(dst e))²`. -/
def dirichletEnergy {n m : ℕ} (src dst : Fin m → Fin n) (w : Fin m → ℝ) (u : Fin n → ℝ) : ℝ :=
  (1 / 2 : ℝ) * ∑ e : Fin m, w e * (u (src e) - u (dst e)) ^ 2

/-- Theorem 4: Exact 2D/general-graph Dirichlet variational Schur conductance nonnegativity,
monotonicity in edge conductances `w₁ ≤ w₂`, and exact zero conductance across a severed cut. -/
theorem dirichlet_variational_schur_monotonicity_2d
    {n m : ℕ} (src dst : Fin m → Fin n) (w₁ w₂ : Fin m → ℝ)
    (hw₁ : ∀ e, 0 ≤ w₁ e) (hle : ∀ e, w₁ e ≤ w₂ e)
    (isBdry : Fin n → Bool) (vB : Fin n → ℝ) :
    (∀ u, 0 ≤ dirichletEnergy src dst w₁ u) ∧
    (∀ u, dirichletEnergy src dst w₁ u ≤ dirichletEnergy src dst w₂ u) ∧
    (∀ u₁ u₂ : Fin n → ℝ,
      (∀ i, isBdry i = true → u₁ i = vB i) →
      (∀ i, isBdry i = true → u₂ i = vB i) →
      (∀ u, (∀ i, isBdry i = true → u i = vB i) →
        dirichletEnergy src dst w₁ u₁ ≤ dirichletEnergy src dst w₁ u) →
      dirichletEnergy src dst w₁ u₁ ≤ dirichletEnergy src dst w₂ u₂) ∧
    (∀ (side : Fin n → Bool) (c0 c1 : ℝ),
      (∀ i, isBdry i = true → vB i = if side i then c1 else c0) →
      (∀ e, side (src e) ≠ side (dst e) → w₁ e = 0) →
      let u_cut : Fin n → ℝ := fun i => if side i then c1 else c0
      (∀ i, isBdry i = true → u_cut i = vB i) ∧
      dirichletEnergy src dst w₁ u_cut = 0) := by
  have hnn : ∀ u, 0 ≤ dirichletEnergy src dst w₁ u := by
    intro u
    unfold dirichletEnergy
    exact mul_nonneg (by norm_num) (Finset.sum_nonneg fun e _ => mul_nonneg (hw₁ e) (sq_nonneg _))
  have hmono : ∀ u, dirichletEnergy src dst w₁ u ≤ dirichletEnergy src dst w₂ u := by
    intro u
    unfold dirichletEnergy
    refine mul_le_mul_of_nonneg_left ?_ (by norm_num)
    exact Finset.sum_le_sum fun e _ => mul_le_mul_of_nonneg_right (hle e) (sq_nonneg _)
  refine ⟨hnn, hmono, ?_, ?_⟩
  · intro u₁ u₂ _ hu₂ hmin₁
    exact le_trans (hmin₁ u₂ hu₂) (hmono u₂)
  · intro side c0 c1 hbdry hcut
    dsimp only
    refine ⟨fun i hi => (hbdry i hi).symm, ?_⟩
    unfold dirichletEnergy
    have hsum0 : ∑ e : Fin m,
        w₁ e * ((if side (src e) then c1 else c0) - (if side (dst e) then c1 else c0)) ^ 2 = 0 := by
      refine Finset.sum_eq_zero fun e _ => ?_
      by_cases hs : side (src e) = side (dst e)
      · rw [hs]; simp
      · rw [hcut e hs, zero_mul]
    rw [hsum0, mul_zero]

/-- Complete binary Kirchhoff conductance tree of depth `L : ℕ` with real leaf conductances. -/
inductive KirchTree : ℕ → Type
  | leaf (k : ℝ) : KirchTree 0
  | node {L : ℕ} (left right : KirchTree L) : KirchTree (L + 1)

/-- Recursive bottom-up Kirchhoff series conductance of a depth-`L` binary tree. -/
def treeG : {L : ℕ} → KirchTree L → ℝ
  | 0, KirchTree.leaf k => k
  | _ + 1, KirchTree.node l r => ((treeG l)⁻¹ + (treeG r)⁻¹)⁻¹

/-- Total fine-scale series resistance summed directly over all `2^L` leaves of `t`. -/
def treeFineR : {L : ℕ} → KirchTree L → ℝ
  | 0, KirchTree.leaf k => k⁻¹
  | _ + 1, KirchTree.node l r => treeFineR l + treeFineR r

/-- Top-down single-path active node count (`M` coarse roots + `b` children per level across `L` levels). -/
def zoomActiveNodes (M b L : ℕ) : ℕ := M + b * L

/-- Total fine leaf count `M * b ^ L` of a depth-`L` `b`-ary tree over `M` roots. -/
def treeLeaves (M b L : ℕ) : ℕ := M * b ^ L

/-- Theorem 5: Arbitrary-depth recursive Kirchhoff tree exactness (`treeG t = (treeFineR t)⁻¹`
for ALL depths `L : ℕ` by induction), strict logarithmic-vs-exponential active-node advantage
`zoomActiveNodes M 2 L < treeLeaves M 2 L` for all `M ≥ 1, L ≥ 4`, and concrete million-site
witness (`M = 16, L = 16 → N = 1,048,576`, `active = 48`, compression `> 21,845×`). -/
theorem recursive_kirchhoff_tree_logarithmic_recovery_bound :
    (∀ {L : ℕ} (t : KirchTree L), treeG t = (treeFineR t)⁻¹) ∧
    (∀ L : ℕ, L + 1 ≤ 2 ^ L) ∧
    (∀ M L : ℕ, 1 ≤ M → 4 ≤ L → zoomActiveNodes M 2 L < treeLeaves M 2 L) ∧
    (treeLeaves 16 2 16 = 1048576 ∧ zoomActiveNodes 16 2 16 = 48 ∧
      zoomActiveNodes 16 2 16 * 21845 < treeLeaves 16 2 16) := by
  have htree : ∀ {L : ℕ} (t : KirchTree L), treeG t = (treeFineR t)⁻¹ := by
    intro L t
    induction t with
    | leaf k => simp [treeG, treeFineR]
    | node l r ihl ihr =>
      simp only [treeG, treeFineR, ihl, ihr, inv_inv]
  have hpow : ∀ L : ℕ, L + 1 ≤ 2 ^ L := by
    intro L
    induction L with
    | zero => norm_num
    | succ k ih =>
      have h1 : 1 ≤ 2 ^ k := Nat.one_le_two_pow
      have hpow_step : 2 ^ (k + 1) = 2 ^ k + 2 ^ k := by ring
      omega
  have hlt : ∀ M L : ℕ, 1 ≤ M → 4 ≤ L → zoomActiveNodes M 2 L < treeLeaves M 2 L := by
    intro M L hM hL
    unfold zoomActiveNodes treeLeaves
    have h2L : 2 * L + 1 < 2 ^ L := by
      induction L with
      | zero => omega
      | succ k ih =>
        by_cases hk : k = 3
        · subst hk; norm_num
        · have hk4 : 4 ≤ k := by omega
          have hih := ih hk4
          have hpow_step : 2 ^ (k + 1) = 2 ^ k + 2 ^ k := by ring
          omega
    have hmul : 1 * (2 ^ L - 1) ≤ M * (2 ^ L - 1) := Nat.mul_le_mul_right _ hM
    have h1 : 1 ≤ 2 ^ L := Nat.one_le_two_pow
    have hdist : M * 2 ^ L = M + M * (2 ^ L - 1) := by
      rw [Nat.mul_sub_left_distrib, Nat.mul_one]
      have : M ≤ M * 2 ^ L := Nat.le_mul_of_pos_right M (by omega)
      omega
    omega
  refine ⟨htree, hpow, hlt, ?_⟩
  unfold treeLeaves zoomActiveNodes
  norm_num

/-- Theorem 6: Unified `P ⊕ Q` block-matrix Feshbach–Schur resolvent identity, explicit zero
static `P×P` sensitivity under pure interior `Q`-perturbation (with exact Schur-complement
difference), AND exact Aharonov–Bohm open-chain compressed `P`-port reciprocity
`‖G_P i j‖ = ‖G_P j i‖` and `|‖G_P i j‖ - ‖G_P j i‖| = 0` on `Fin p ⊕ Fin q`. -/
theorem feshbach_schur_exact_resolvent_identity_and_ab_gauge_reciprocity
    {p q : ℕ}
    (A_PP : Matrix (Fin p) (Fin p) ℂ)
    (A_PQ1 A_PQ2 : Matrix (Fin p) (Fin q) ℂ)
    (A_QP1 A_QP2 : Matrix (Fin q) (Fin p) ℂ)
    (A_QQ1 A_QQ2 Q1_inv Q2_inv : Matrix (Fin q) (Fin q) ℂ)
    (hQ1_r : A_QQ1 * Q1_inv = 1) (hQ1_l : Q1_inv * A_QQ1 = 1)
    (S1_inv : Matrix (Fin p) (Fin p) ℂ)
    (hS1_r : (A_PP - A_PQ1 * Q1_inv * A_QP1) * S1_inv = 1)
    (hS1_l : S1_inv * (A_PP - A_PQ1 * Q1_inv * A_QP1) = 1)
    (H_real : Matrix (Fin p ⊕ Fin q) (Fin p ⊕ Fin q) ℂ) (hH_sym : H_realᵀ = H_real)
    (z : ℂ) (G_real : Matrix (Fin p ⊕ Fin q) (Fin p ⊕ Fin q) ℂ)
    (hG_r : (z • (1 : Matrix (Fin p ⊕ Fin q) (Fin p ⊕ Fin q) ℂ) - H_real) * G_real = 1)
    (φ : Fin p ⊕ Fin q → ℝ) :
    let A1 := Matrix.fromBlocks A_PP A_PQ1 A_QP1 A_QQ1
    let A2 := Matrix.fromBlocks A_PP A_PQ2 A_QP2 A_QQ2
    let B1 := Matrix.fromBlocks S1_inv (-S1_inv * A_PQ1 * Q1_inv)
      (-Q1_inv * A_QP1 * S1_inv) (Q1_inv + Q1_inv * A_QP1 * S1_inv * A_PQ1 * Q1_inv)
    let S1 := A_PP - A_PQ1 * Q1_inv * A_QP1
    let S2 := A_PP - A_PQ2 * Q2_inv * A_QP2
    let D : Matrix (Fin p ⊕ Fin q) (Fin p ⊕ Fin q) ℂ :=
      Matrix.diagonal (fun i => Complex.exp (Complex.I * (φ i : ℂ)))
    let Dinv : Matrix (Fin p ⊕ Fin q) (Fin p ⊕ Fin q) ℂ :=
      Matrix.diagonal (fun i => Complex.exp (-Complex.I * (φ i : ℂ)))
    let H_tw := D * H_real * Dinv
    let G_tw := D * G_real * Dinv
    let G_P : Matrix (Fin p) (Fin p) ℂ := fun i j => G_tw (Sum.inl i) (Sum.inl j)
    (A1 * B1 = 1 ∧ B1 * A1 = 1) ∧
    ((∀ i j : Fin p, A1 (Sum.inl i) (Sum.inl j) - A2 (Sum.inl i) (Sum.inl j) = 0) ∧
      S1 - S2 = A_PQ2 * Q2_inv * A_QP2 - A_PQ1 * Q1_inv * A_QP1) ∧
    ((z • (1 : Matrix (Fin p ⊕ Fin q) (Fin p ⊕ Fin q) ℂ) - H_tw) * G_tw = 1 ∧
      ∀ i j : Fin p, ‖G_P i j‖ = ‖G_P j i‖ ∧ |‖G_P i j‖ - ‖G_P j i‖| = 0) := by
  intro A1 A2 B1 S1 S2 D Dinv H_tw G_tw G_P
  have hAB : A1 * B1 = 1 := by
    dsimp only [A1, B1]
    rw [Matrix.fromBlocks_multiply, ← Matrix.fromBlocks_one]
    congr 1
    · calc A_PP * S1_inv + A_PQ1 * (-Q1_inv * A_QP1 * S1_inv)
          = (A_PP - A_PQ1 * Q1_inv * A_QP1) * S1_inv := by
              simp only [Matrix.sub_mul, Matrix.mul_neg, Matrix.neg_mul, Matrix.mul_assoc]
              abel
        _ = 1 := hS1_r
    · calc A_PP * (-S1_inv * A_PQ1 * Q1_inv) + A_PQ1 * (Q1_inv + Q1_inv * A_QP1 * S1_inv * A_PQ1 * Q1_inv)
          = -((A_PP - A_PQ1 * Q1_inv * A_QP1) * S1_inv) * A_PQ1 * Q1_inv + A_PQ1 * Q1_inv := by
              simp only [Matrix.mul_add, Matrix.sub_mul, Matrix.mul_neg, Matrix.neg_mul, Matrix.mul_assoc]
              abel
        _ = 0 := by
              rw [hS1_r]
              simp only [Matrix.neg_mul, Matrix.one_mul, neg_add_cancel]
    · calc A_QP1 * S1_inv + A_QQ1 * (-Q1_inv * A_QP1 * S1_inv)
          = A_QP1 * S1_inv - (A_QQ1 * Q1_inv) * A_QP1 * S1_inv := by
              simp only [Matrix.mul_neg, Matrix.neg_mul, Matrix.mul_assoc]
              abel
        _ = 0 := by rw [hQ1_r, Matrix.one_mul, sub_self]
    · calc A_QP1 * (-S1_inv * A_PQ1 * Q1_inv) + A_QQ1 * (Q1_inv + Q1_inv * A_QP1 * S1_inv * A_PQ1 * Q1_inv)
          = -(A_QP1 * S1_inv * A_PQ1 * Q1_inv) + A_QQ1 * Q1_inv + (A_QQ1 * Q1_inv) * A_QP1 * S1_inv * A_PQ1 * Q1_inv := by
              simp only [Matrix.mul_add, Matrix.mul_neg, Matrix.neg_mul, Matrix.mul_assoc]
              abel
        _ = 1 := by rw [hQ1_r, Matrix.one_mul]; abel
  have hBA : B1 * A1 = 1 := by
    dsimp only [A1, B1]
    rw [Matrix.fromBlocks_multiply, ← Matrix.fromBlocks_one]
    congr 1
    · calc S1_inv * A_PP + -S1_inv * A_PQ1 * Q1_inv * A_QP1
          = S1_inv * (A_PP - A_PQ1 * Q1_inv * A_QP1) := by
              simp only [Matrix.mul_sub, Matrix.neg_mul, Matrix.mul_assoc]
              abel
        _ = 1 := hS1_l
    · calc S1_inv * A_PQ1 + -S1_inv * A_PQ1 * Q1_inv * A_QQ1
          = S1_inv * A_PQ1 - S1_inv * A_PQ1 * (Q1_inv * A_QQ1) := by
              simp only [Matrix.neg_mul, Matrix.mul_assoc]
              abel
        _ = 0 := by rw [hQ1_l, Matrix.mul_one, sub_self]
    · calc -Q1_inv * A_QP1 * S1_inv * A_PP + (Q1_inv + Q1_inv * A_QP1 * S1_inv * A_PQ1 * Q1_inv) * A_QP1
          = -(Q1_inv * A_QP1 * (S1_inv * (A_PP - A_PQ1 * Q1_inv * A_QP1))) + Q1_inv * A_QP1 := by
              simp only [Matrix.add_mul, Matrix.mul_sub, Matrix.neg_mul, Matrix.mul_assoc]
              abel
        _ = 0 := by
              rw [hS1_l, Matrix.mul_one, neg_add_cancel]
    · calc -Q1_inv * A_QP1 * S1_inv * A_PQ1 + (Q1_inv + Q1_inv * A_QP1 * S1_inv * A_PQ1 * Q1_inv) * A_QQ1
          = -(Q1_inv * A_QP1 * S1_inv * A_PQ1) + Q1_inv * A_QQ1 + Q1_inv * A_QP1 * S1_inv * A_PQ1 * (Q1_inv * A_QQ1) := by
              simp only [Matrix.add_mul, Matrix.neg_mul, Matrix.mul_assoc]
              abel
        _ = 1 := by rw [hQ1_l, Matrix.mul_one]; abel
  have hstatic_zero : ∀ i j : Fin p, A1 (Sum.inl i) (Sum.inl j) - A2 (Sum.inl i) (Sum.inl j) = 0 := by
    intro i j
    simp [A1, A2]
  have hschur_diff : S1 - S2 = A_PQ2 * Q2_inv * A_QP2 - A_PQ1 * Q1_inv * A_QP1 := by
    dsimp only [S1, S2]
    abel
  have hDD : D * Dinv = 1 := by
    dsimp only [D, Dinv]
    rw [Matrix.diagonal_mul_diagonal]
    have hfun : (fun i : Fin p ⊕ Fin q =>
        Complex.exp (Complex.I * (φ i : ℂ)) * Complex.exp (-Complex.I * (φ i : ℂ))) = fun _ => 1 := by
      funext i
      rw [← Complex.exp_add]
      have : Complex.I * (φ i : ℂ) + -Complex.I * (φ i : ℂ) = 0 := by ring
      rw [this, Complex.exp_zero]
    rw [hfun, Matrix.diagonal_one]
  have hDinvD : Dinv * D = 1 := by
    dsimp only [D, Dinv]
    rw [Matrix.diagonal_mul_diagonal]
    have hfun : (fun i : Fin p ⊕ Fin q =>
        Complex.exp (-Complex.I * (φ i : ℂ)) * Complex.exp (Complex.I * (φ i : ℂ))) = fun _ => 1 := by
      funext i
      rw [← Complex.exp_add]
      have : -Complex.I * (φ i : ℂ) + Complex.I * (φ i : ℂ) = 0 := by ring
      rw [this, Complex.exp_zero]
    rw [hfun, Matrix.diagonal_one]
  have hG_tw_inv : (z • (1 : Matrix (Fin p ⊕ Fin q) (Fin p ⊕ Fin q) ℂ) - H_tw) * G_tw = 1 := by
    dsimp only [H_tw, G_tw]
    have h1 : (z • (1 : Matrix (Fin p ⊕ Fin q) (Fin p ⊕ Fin q) ℂ) - D * H_real * Dinv) =
        D * (z • (1 : Matrix (Fin p ⊕ Fin q) (Fin p ⊕ Fin q) ℂ) - H_real) * Dinv := by
      rw [Matrix.mul_sub, Matrix.sub_mul, Matrix.mul_smul, Matrix.smul_mul, Matrix.mul_one, hDD]
    rw [h1]
    calc D * (z • (1 : Matrix (Fin p ⊕ Fin q) (Fin p ⊕ Fin q) ℂ) - H_real) * Dinv * (D * G_real * Dinv)
        = D * (z • (1 : Matrix (Fin p ⊕ Fin q) (Fin p ⊕ Fin q) ℂ) - H_real) * (Dinv * D) * G_real * Dinv := by
            simp only [Matrix.mul_assoc]
      _ = D * ((z • (1 : Matrix (Fin p ⊕ Fin q) (Fin p ⊕ Fin q) ℂ) - H_real) * G_real) * Dinv := by
            rw [hDinvD, Matrix.mul_one]; simp only [Matrix.mul_assoc]
      _ = 1 := by rw [hG_r, Matrix.mul_one, hDD]
  have hG_real_sym : G_realᵀ = G_real := by
    have hM_sym : (z • (1 : Matrix (Fin p ⊕ Fin q) (Fin p ⊕ Fin q) ℂ) - H_real)ᵀ =
        z • (1 : Matrix (Fin p ⊕ Fin q) (Fin p ⊕ Fin q) ℂ) - H_real := by
      rw [Matrix.transpose_sub, Matrix.transpose_smul, Matrix.transpose_one, hH_sym]
    have htr : G_realᵀ * (z • (1 : Matrix (Fin p ⊕ Fin q) (Fin p ⊕ Fin q) ℂ) - H_real) = 1 := by
      have h := congrArg Matrix.transpose hG_r
      rw [Matrix.transpose_mul, Matrix.transpose_one, hM_sym] at h
      exact h
    calc G_realᵀ = G_realᵀ * 1 := (Matrix.mul_one _).symm
      _ = G_realᵀ * ((z • (1 : Matrix (Fin p ⊕ Fin q) (Fin p ⊕ Fin q) ℂ) - H_real) * G_real) := by rw [hG_r]
      _ = (G_realᵀ * (z • (1 : Matrix (Fin p ⊕ Fin q) (Fin p ⊕ Fin q) ℂ) - H_real)) * G_real := (Matrix.mul_assoc _ _ _).symm
      _ = G_real := by rw [htr, Matrix.one_mul]
  refine ⟨⟨hAB, hBA⟩, ⟨hstatic_zero, hschur_diff⟩, hG_tw_inv, ?_⟩
  intro i j
  have hentry : ∀ a b : Fin p ⊕ Fin q,
      G_tw a b = Complex.exp (Complex.I * (φ a : ℂ)) * G_real a b *
        Complex.exp (-Complex.I * (φ b : ℂ)) := by
    intro a b
    dsimp only [G_tw, D, Dinv]
    rw [Matrix.mul_diagonal, Matrix.diagonal_mul]
  have hnorm_exp : ∀ t : ℝ, ‖Complex.exp (Complex.I * (t : ℂ))‖ = 1 := by
    intro t
    have hmul : Complex.I * (t : ℂ) = (t : ℂ) * Complex.I := mul_comm _ _
    rw [hmul]
    exact Complex.norm_exp_ofReal_mul_I t
  have hnorm_nexp : ∀ t : ℝ, ‖Complex.exp (-Complex.I * (t : ℂ))‖ = 1 := by
    intro t
    have hmul : -Complex.I * (t : ℂ) = ((-t : ℝ) : ℂ) * Complex.I := by push_cast; ring
    rw [hmul]
    exact Complex.norm_exp_ofReal_mul_I (-t)
  have hEq : ‖G_P i j‖ = ‖G_P j i‖ := by
    dsimp only [G_P]
    rw [hentry (Sum.inl i) (Sum.inl j), hentry (Sum.inl j) (Sum.inl i),
        norm_mul, norm_mul, norm_mul, norm_mul,
        hnorm_exp, hnorm_nexp, hnorm_exp, hnorm_nexp, one_mul, mul_one, one_mul, mul_one]
    have hij : G_real (Sum.inl j) (Sum.inl i) = G_real (Sum.inl i) (Sum.inl j) := by
      have h := congrFun (congrFun hG_real_sym (Sum.inl i)) (Sum.inl j)
      simpa [Matrix.transpose_apply] using h
    rw [hij]
  exact ⟨hEq, by rw [hEq, sub_self, abs_zero]⟩

/-- Theorem 7: Exact discrete screened 1D Helmholtz/Laplacian recurrence and analytical nonlocal
screening length `ξ(α) = 1 / arccosh(1 + g_p / (2 g_s))` via the closed-form logarithm
`μ = log(c + √(c² - 1))` with `c = 1 + g_p / (2 g_s)`. -/
theorem screened_1d_laplacian_nonlocal_decay_law
    {g_s g_p : ℝ} (hgs : 0 < g_s) (hgp : 0 < g_p) :
    let c := 1 + g_p / (2 * g_s)
    let μ := Real.log (c + Real.sqrt (c ^ 2 - 1))
    0 < μ ∧
    Real.cosh μ = c ∧
    (∀ k : ℤ,
      let ψp : ℤ → ℝ := fun m => Real.exp (μ * (m : ℝ))
      let ψm : ℤ → ℝ := fun m => Real.exp (-μ * (m : ℝ))
      g_s * (2 * ψp k - ψp (k + 1) - ψp (k - 1)) + g_p * ψp k = 0 ∧
      g_s * (2 * ψm k - ψm (k + 1) - ψm (k - 1)) + g_p * ψm k = 0) ∧
    (∀ b : ℕ, 1 ≤ b → 0 < Real.exp (-μ * (b : ℝ)) ∧ Real.exp (-μ * (b : ℝ)) < 1) := by
  intro c μ
  have hratio : 0 < g_p / (2 * g_s) := by positivity
  have hgt1 : 1 < c := by dsimp only [c]; linarith
  have hsq_pos : 0 < c ^ 2 - 1 := by nlinarith
  have hsqrt_pos : 0 < Real.sqrt (c ^ 2 - 1) := Real.sqrt_pos.mpr hsq_pos
  have hplus_gt1 : 1 < c + Real.sqrt (c ^ 2 - 1) := by linarith
  have hplus_pos : 0 < c + Real.sqrt (c ^ 2 - 1) := by linarith
  have hμ_pos : 0 < μ := Real.log_pos hplus_gt1
  have hprod1 : (c + Real.sqrt (c ^ 2 - 1)) * (c - Real.sqrt (c ^ 2 - 1)) = 1 := by
    have hsq : Real.sqrt (c ^ 2 - 1) ^ 2 = c ^ 2 - 1 := Real.sq_sqrt hsq_pos.le
    nlinarith
  have hexp_pos_val : Real.exp μ = c + Real.sqrt (c ^ 2 - 1) := Real.exp_log hplus_pos
  have hexp_neg_val : Real.exp (-μ) = c - Real.sqrt (c ^ 2 - 1) := by
    rw [Real.exp_neg, hexp_pos_val]
    have hinv : (c + Real.sqrt (c ^ 2 - 1))⁻¹ * (c + Real.sqrt (c ^ 2 - 1)) = 1 :=
      inv_mul_cancel₀ hplus_pos.ne'
    nlinarith
  have hcosh : Real.cosh μ = c := by
    rw [Real.cosh_eq, hexp_pos_val, hexp_neg_val]
    ring
  have hexp_sum : Real.exp μ + Real.exp (-μ) = 2 * Real.cosh μ := by
    rw [Real.cosh_eq]; ring
  have h2cosh : 2 * g_s * Real.cosh μ = 2 * g_s + g_p := by
    rw [hcosh]
    dsimp only [c]
    field_simp [hgs.ne']
  have hbal0 : 2 * g_s + g_p - g_s * (2 * Real.cosh μ) = 0 := by linarith
  refine ⟨hμ_pos, hcosh, ?_, ?_⟩
  · intro k
    dsimp only
    constructor
    · have hp1 : Real.exp (μ * ((k + 1 : ℤ) : ℝ)) = Real.exp (μ * (k : ℝ)) * Real.exp μ := by
        rw [← Real.exp_add]; congr 1; push_cast; ring
      have hm1 : Real.exp (μ * ((k - 1 : ℤ) : ℝ)) = Real.exp (μ * (k : ℝ)) * Real.exp (-μ) := by
        rw [← Real.exp_add]; congr 1; push_cast; ring
      rw [hp1, hm1]
      have hfac : g_s * (2 * Real.exp (μ * (k : ℝ)) - Real.exp (μ * (k : ℝ)) * Real.exp μ -
            Real.exp (μ * (k : ℝ)) * Real.exp (-μ)) + g_p * Real.exp (μ * (k : ℝ)) =
          Real.exp (μ * (k : ℝ)) * (2 * g_s + g_p - g_s * (Real.exp μ + Real.exp (-μ))) := by ring
      rw [hfac, hexp_sum, hbal0, mul_zero]
    · have hp1 : Real.exp (-μ * ((k + 1 : ℤ) : ℝ)) = Real.exp (-μ * (k : ℝ)) * Real.exp (-μ) := by
        rw [← Real.exp_add]; congr 1; push_cast; ring
      have hm1 : Real.exp (-μ * ((k - 1 : ℤ) : ℝ)) = Real.exp (-μ * (k : ℝ)) * Real.exp μ := by
        rw [← Real.exp_add]; congr 1; push_cast; ring
      rw [hp1, hm1]
      have hfac : g_s * (2 * Real.exp (-μ * (k : ℝ)) - Real.exp (-μ * (k : ℝ)) * Real.exp (-μ) -
            Real.exp (-μ * (k : ℝ)) * Real.exp μ) + g_p * Real.exp (-μ * (k : ℝ)) =
          Real.exp (-μ * (k : ℝ)) * (2 * g_s + g_p - g_s * (Real.exp μ + Real.exp (-μ))) := by ring
      rw [hfac, hexp_sum, hbal0, mul_zero]
  · intro b hb
    have hb_pos : (0 : ℝ) < (b : ℝ) := by exact_mod_cast (by omega : 0 < b)
    refine ⟨Real.exp_pos _, ?_⟩
    rw [Real.exp_lt_one_iff]
    nlinarith

/-- Theorem 8: Exact parallel nonlocal bypass conductance ceiling bridging local recovery (`G_p = 0`)
to the nonlocal expander compression wall (`G_p ≫ G_s`). -/
theorem parallel_bypass_conductance_ceiling
    {G_s G_s' G_p : ℝ} (hGs : 0 < G_s) (hGs'0 : 0 ≤ G_s') (hGp : 0 ≤ G_p) :
    let G_intact := G_s + G_p
    let G_cut := G_s' + G_p
    (G_intact - G_cut) / G_intact = (G_s - G_s') / (G_s + G_p) ∧
    (G_intact - G_cut) / G_intact ≤ G_s / (G_s + G_p) ∧
    (G_p = 0 → G_s' = 0 → (G_intact - G_cut) / G_intact = 1) ∧
    (∀ ε : ℝ, 0 < ε → G_s * (1 / ε - 1) < G_p → (G_intact - G_cut) / G_intact < ε) := by
  intro G_intact G_cut
  have hden : 0 < G_s + G_p := by linarith
  have heq : (G_intact - G_cut) / G_intact = (G_s - G_s') / (G_s + G_p) := by
    dsimp only [G_intact, G_cut]; ring
  refine ⟨heq, ?_, ?_, ?_⟩
  · rw [heq]
    exact div_le_div_of_nonneg_right (by linarith) hden.le
  · intro hp0 hs0
    rw [heq, hp0, hs0, sub_zero, add_zero, div_self hGs.ne']
  · intro ε hε hbig
    have hle : (G_intact - G_cut) / G_intact ≤ G_s / (G_s + G_p) := by
      rw [heq]; exact div_le_div_of_nonneg_right (by linarith) hden.le
    have hlt : G_s / (G_s + G_p) < ε := by
      rw [div_lt_iff₀ hden]
      have h1 : G_s < ε * (G_s + G_p) := by
        have hmul := mul_lt_mul_of_pos_left hbig hε
        have hsimp : ε * (G_s * (1 / ε - 1)) = G_s - ε * G_s := by
          field_simp [hε.ne']
        linarith
      linarith
    exact lt_of_le_of_lt hle hlt

/-- Theorem 9: Direct joint bridge invoking BOTH Module 92
(`AdaptiveMetaOscillatorCoarseGrainingAndScaleHandoff`) AND Rung-0
`MaxwellOrganogenesisAndScaleLaws`. -/
theorem module92_and_maxwell_scale_bridge_rj17
    {b K M : ℕ} (hb : 1 ≤ b) (hK : 0 < K) (hM : 2 ≤ M)
    {K_int K_bar η rEff c : ℝ}
    (hKi : 0 < K_int) (hKb : 0 < K_bar)
    (hη : 0 < η) (hrEff : 0 < rEff) (hc0 : 0 ≤ c) (hsub : c * rEff < 4)
    (r T_spec α k_intra k_star : ℝ)
    (h u : Fin K → Fin 3 → ℝ) (hu : ∀ j, vecNormSq (u j) = 1)
    (k_macro : Fin (strictPairs K).card → ℝ)
    (hr : 4 < r) (hα : 0 < α)
    (hk_in : 0 ≤ k_intra) (hk_mac : ∀ e, 0 ≤ k_macro e)
    (hk_star : 0 < k_star) (hclr_eq : Spine.clr 1 r⁻¹ 0 k_star = 0)
    (hT_pos : 0 < T_spec)
    (hT_upper : 12 * T_spec / ((K * M : ℕ) : ℝ) < (M : ℝ) * k_star)
    (hwall_lt : 2 * η / r < 8 * α * T_spec / ((K * M : ℕ) : ℝ)) :
    kirchhoffSeriesConductance K_bar K_bar b = K_bar / (b : ℝ) ∧
    0 < subcriticalDecayRate η rEff c ∧
    (0 < kirchhoffSeriesConductance K_int K_bar b ∧
      kirchhoffSeriesConductance K_int K_bar b ≤ K_bar) ∧
    (let R0' : ℝ := 1 - Foundation.Bessel.R0 k_star ^ 2 - Foundation.Bessel.R0 k_star / k_star
     let lam_bond : ℝ := η * (2 / r - R0')
     let lam_wall : ℝ := 2 * η / r
     let lam_angle : ℝ := 8 * α * T_spec / ((K * M : ℕ) : ℝ)
     let lam_intra_unused : ℝ := α * ((M : ℝ) * k_star - 4 * T_spec / ((K * M : ℕ) : ℝ))
     let lam_intra_sat : ℝ := α * ((M : ℝ) * k_star)
     0 < lam_bond ∧ lam_bond < lam_wall ∧ lam_wall < lam_angle ∧
       lam_angle < lam_intra_unused ∧ lam_intra_unused < lam_intra_sat) ∧
    (let hM_pos : 0 < M := by omega
     let x_lift : Fin (K * M) → Fin 3 → ℝ := fun i => u (blockOf hM_pos i)
     participationRatio (gramMatrix x_lift) = participationRatio (gramMatrix u)) := by
  have hM_pos : 0 < M := by omega
  have hr_pos : 0 < r := by linarith
  have hkirch := kirchhoff_series_conductance_variational_and_dispersion_law hb hKi hKb
  have hdec := closed_shell_exponential_decoupling_u1_su2 hη hrEff hc0 hsub
  have hmax := coarse_scale_meta_oscillator_reduction_and_timescale_hierarchy
  have hpart1 := hmax.1 hK hM_pos r T_spec η k_intra h u hu k_macro hr_pos hk_in hk_mac
  have hpart2 := hmax.2 hK hM r T_spec α η k_star hr hα hη hk_star hclr_eq
  exact ⟨hkirch.2.1.1, hdec.1, ⟨hkirch.1.1, hkirch.1.2.1⟩,
         hpart2.2.2.2 hT_pos hT_upper hwall_lt, hpart1.2.1⟩

/-- Theorem 10: Component laws for the `J + M` metriplectic split (exact `J`-sector norm/energy
orthogonality, nonnegative `M`-sector `Foundation.CLR` dissipation sum, and `r_c = 4` threshold). -/
theorem metriplectic_jm_component_laws_rj17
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

end

end Platonic.InfiniteDrumheadRecovery
