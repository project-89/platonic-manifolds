import Mathlib
import Foundation.Rung0_Substrate.Bessel
import Foundation.Rung0_Substrate.CLR
import Foundation.Rung0_Substrate.JointCoherenceAscent
import Foundation.Rung0_Substrate.JointCoherenceConvergence
import Foundation.Rung0_Substrate.SettledLattice
import Foundation.Rung0_Substrate.MaxwellOrganogenesisAndScaleLaws
import Foundation.Rung2_Matter_3D.AdaptiveMetaOscillatorCoarseGrainingAndScaleHandoff

/-!
# Large Emergent Living 2D Sheets: Instantaneous Subcritical `Foundation.CLR` Drift on
# Frustrated Plaquettes, Conformal 2D Scale Invariance, Noise-Unit Independence,
# Scalar Ranking Inversion & the `O(1/L²)` Nonlocal Shortcut Bound
# (`LargeEmergent2DSheet.lean`, Experiment `R-J18`)

Directly imports `Foundation` (`e62d4f1b58e6bcb5eed017b36a42bb85d20dd6e8`) — unifying BOTH
Rung-2 Module 92 (`AdaptiveMetaOscillatorCoarseGrainingAndScaleHandoff`) and Rung-0
`MaxwellOrganogenesisAndScaleLaws` — and proves 10 machine-checked declarations
(`0 sorry`, `-DwarningAsError=true`, standard axioms `[propext, Classical.choice, Quot.sound]` only):

1. **`clr_r5_supercritical_bulk_and_pi_flux_gap`:**
   At `r_eff = 5`, healthy aligned bulk (`c = 1`) is strictly supercritical (`1 * 5 > 4`) with a
   unique positive resting equilibrium `K* > 0` (`Foundation.CLR`), while both `cos(π / 4) = √2 / 2`
   and `cos(13 / 20)` lie strictly below the critical alignment threshold `4 / 5`.
2. **`unbroken_pi_flux_plaquette_to_subcritical_clr_decay`:**
   Unbroken deductive chain closing R-J17's `P2-2`: for ANY four unwrapped edge phase mismatches
   `(d1, d2, d3, d4)` with `|d_i| ≤ π` and plaquette circulation `13 / 5 ≤ |d1 + d2 - d3 - d4|`
   (covering every simulated frustrated seam plaquette, whose flux is `2 A_0 ≥ 2.96 > 2.60 = 13/5`),
   at least one edge satisfies `13 / 20 ≤ |d_i|`, hence `cos(d_i) < 4 / 5`, hence for EVERY `K > 0`
   its instantaneous `Foundation.CLR` drift `clrDrift η 5 (cos d_i) K < 0` is strictly negative
   (sustained full-seam severing in coupled 2D evolution is measured numerically in Gates 2–4).
3. **`exact_curl_free_pure_gauge_zero_circulation`:**
   For any discrete scalar gauge field `χ : ℤ × ℤ → ℝ` with gradient gauge
   `A_h(y, x) = χ(y, x + 1) - χ(y, x)` and `A_v(y, x) = χ(y + 1, x) - χ(y, x)`, every 2D square
   plaquette has identically zero curl, and the gauge-shifted configuration `θ = χ` makes every
   gauge-covariant edge difference vanish (`cos = 1`, strictly supercritical at `r_eff = 5`).
4. **`square_2d_conductance_conformal_scale_invariance`:**
   Exact 2D scale invariance of a homogeneous `b × b` square tile (`b ≥ 2`):
   `G_hom^(2D)(b) = b * K* / (b - 1)` satisfies `K* < G_hom^(2D)(b) ≤ 2 * K*` for ALL `b ≥ 2`,
   contrasting sharply with 1D span conductance `G_hom^(1D)(b) = K* / (b - 1)` which shrinks as
   `O(1 / b)`.
5. **`spanning_seam_2d_schur_vs_rigid_gain_and_log_time`:**
   For a `b × b` square sheet (`b ≥ 3`) with a single spanning column seam `K_s ∈ (0, K*)` (strictly
   less than `K*`), proves the exact Schur-to-Rigid drop ratio
   `(G_hom - G_Schur) / (G_hom - G_Rigid) = (b - 1) / (1 + (b - 2) * (K_s / K*))` (identical in
   BOTH absolute and relative conductance units); composed directly with Module 92's
   `closed_shell_exponential_decoupling_u1_su2`, any `C¹` living seam held under constant subcritical
   alignment (`0 ≤ c`, `c * rEff < 4`) achieves `ΔG_Schur / G_hom ≥ 1 / 2` and `ΔG_Schur > K* / 2`
   for ALL `b ≥ 3` in logarithmic time `T ≥ (1 / γ_sub) ln(K_0 b / K*)`.
6. **`noise_unit_equivalence_2d_vs_1d_collapse`:**
   Formalizes why `d = 2` resolves R-J17's `P2-1` (relative vs. absolute noise): under fixed
   absolute conductance noise `σ_abs > 0`, a `b × b` 2D tile's normalized noise
   `σ_abs / G_hom^(2D)(b) = ((b - 1) / b) * (σ_abs / K*) < σ_abs / K*` stays `O(1)` at every `b`,
   while in 1D `σ_abs / G_hom^(1D)(b) = (b - 1) * (σ_abs / K*)` grows linearly with `b`.
7. **`conformal_2d_slit_dipole_linear_gain`:**
   Algebraic quotient and monotonicity identity for the continuum 2D slit-dipole ansatz definitions
   `dG_schur := (π / 4) * (ℓ / L)² * K*` and `dG_rigid := (ℓ / L²) * K*` (`0 < ℓ`, `0 < L`, `0 < K*`):
   proves `dG_schur / dG_rigid = (π / 4) * ℓ`, independent of `L` and strictly increasing in `ℓ`
   (the discrete 2D lattice realization is measured numerically in Gate 4A).
8. **`double_dissociation_ranking_inversion`:**
   Scalar ranking-inversion lemma: under the hypotheses `G_d0 < G_hom` (decoy starts weaker than
   healthy `G_hom`) and `G_fT < G_dT` (post-evolution fault conductance drops below decoy
   conductance), proves `G_hom - G_hom = 0 < G_hom - G_d0` and `G_hom - G_dT < G_hom - G_fT`
   (the physical evolution achieving `G_fT < G_dT` is measured numerically in Gates 2 and 3A).
9. **`planar_2d_weyl_screening_and_inv_L2_alpha_bound`:**
   Scalar algebraic identities `c = 1 / (1 - α)` and `cosh μ = 1 / (1 - α)` under the mean-field
   planar ansatz `g_s = (1 - α) K*`, `g_p = 2 α K*` (whose discrete 1D recurrence was proved in
   R-J17 Theorem 7), together with the exact non-asymptotic `O(1 / L²)` shortcut-fraction bound
   `0 < 1 - 1 / cosh(u / L) ≤ u² / (2 L²)` for all `u > 0, L ≥ 1`.
10. **`foundation_module92_and_maxwell_bridge_rj18`:**
    Direct joint invocation of BOTH Module 92 (`AdaptiveMetaOscillatorCoarseGrainingAndScaleHandoff`)
    and Rung-0 `MaxwellOrganogenesisAndScaleLaws` bridging living CLR timescale separation,
    Kirchhoff coarse-graining, and participation-ratio scale invariance.
-/

namespace Platonic.LargeEmergent2DSheet

open scoped BigOperators Function Matrix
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

/-- Theorem 1: At `r_eff = 5`, aligned bulk (`c = 1`) is strictly supercritical with a unique
positive resting equilibrium `K* > 0`, while both `cos(π / 4) = √2 / 2` and `cos(13 / 20)` lie
strictly below `4 / 5`. -/
theorem clr_r5_supercritical_bulk_and_pi_flux_gap
    {η : ℝ} (hη : 0 < η) :
    (∃! Kstar : ℝ, 0 < Kstar ∧ clrDrift η 5 1 Kstar = 0) ∧
    Real.cos (Real.pi / 4) = Real.sqrt 2 / 2 ∧
    Real.cos (Real.pi / 4) < (4 : ℝ) / 5 ∧
    Real.cos ((13 : ℝ) / 20) < (4 : ℝ) / 5 := by
  have hr5 : (0 : ℝ) < 5 := by norm_num
  have hex : ∃! Kstar : ℝ, 0 < Kstar ∧ clrDrift η 5 1 Kstar = 0 :=
    (clr_resting_existsUnique_iff hη hr5).mpr (by norm_num)
  have hcos : Real.cos (Real.pi / 4) = Real.sqrt 2 / 2 := Real.cos_pi_div_four
  have hsqrt_lt : Real.sqrt 2 < (8 : ℝ) / 5 := by
    have hsq : (2 : ℝ) < ((8 : ℝ) / 5) ^ 2 := by norm_num
    calc Real.sqrt 2 < Real.sqrt (((8 : ℝ) / 5) ^ 2) := Real.sqrt_lt_sqrt (by norm_num) hsq
      _ = (8 : ℝ) / 5 := Real.sqrt_sq (by norm_num)
  have hlt : Real.cos (Real.pi / 4) < (4 : ℝ) / 5 := by
    rw [hcos]; linarith
  have h13_abs : |(13 : ℝ) / 20| ≤ 1 := by norm_num
  have hcos13_bound := Real.cos_bound h13_abs
  have hcos13_lt : Real.cos ((13 : ℝ) / 20) < (4 : ℝ) / 5 := by
    have hup : Real.cos ((13 : ℝ) / 20) - (1 - ((13 : ℝ) / 20) ^ 2 / 2) ≤
        |(13 : ℝ) / 20| ^ 4 * (5 / 96) := (abs_le.mp hcos13_bound).2
    have hnum : (1 - ((13 : ℝ) / 20) ^ 2 / 2) + |(13 : ℝ) / 20| ^ 4 * (5 / 96) < (4 : ℝ) / 5 := by
      norm_num
    linarith
  exact ⟨hex, hcos, hlt, hcos13_lt⟩

/-- Theorem 2: Unbroken deductive chain from any frustrated 2D plaquette with unwrapped circulation
`13 / 5 ≤ |d1 + d2 - d3 - d4|` (strictly covering every simulated seam plaquette, whose flux is
`2 A_0 ≥ 2.96 > 2.60`) to instantaneously negative `Foundation.CLR` bond drift at `r_eff = 5`.
Sustained severing of the full seam in coupled 2D evolution is measured numerically in Gates 2–4. -/
theorem unbroken_pi_flux_plaquette_to_subcritical_clr_decay
    {η : ℝ} (hη : 0 < η)
    (d1 d2 d3 d4 : ℝ)
    (hb1 : |d1| ≤ Real.pi) (hb2 : |d2| ≤ Real.pi)
    (hb3 : |d3| ≤ Real.pi) (hb4 : |d4| ≤ Real.pi)
    (hflux : (13 : ℝ) / 5 ≤ |d1 + d2 - d3 - d4|) :
    ∃ d ∈ ({d1, d2, d3, d4} : Set ℝ),
      (13 : ℝ) / 20 ≤ |d| ∧
      Real.cos d < (4 : ℝ) / 5 ∧
      ∀ k : ℝ, 0 < k → clrDrift η 5 (Real.cos d) k < 0 := by
  have htri : |d1 + d2 - d3 - d4| ≤ |d1| + |d2| + |d3| + |d4| := by
    have h1 : |d1 + d2 - d3 - d4| ≤ |d1 + d2 - d3| + |d4| := abs_sub _ _
    have h2 : |d1 + d2 - d3| ≤ |d1 + d2| + |d3| := abs_sub _ _
    have h3 : |d1 + d2| ≤ |d1| + |d2| := abs_add_le _ _
    linarith
  have hsum : (13 : ℝ) / 5 ≤ |d1| + |d2| + |d3| + |d4| := le_trans hflux htri
  have hex_ge : ∃ d ∈ ({d1, d2, d3, d4} : Set ℝ), (13 : ℝ) / 20 ≤ |d| ∧ |d| ≤ Real.pi := by
    by_cases h1 : (13 : ℝ) / 20 ≤ |d1|
    · exact ⟨d1, by simp, h1, hb1⟩
    · by_cases h2 : (13 : ℝ) / 20 ≤ |d2|
      · exact ⟨d2, by simp, h2, hb2⟩
      · by_cases h3 : (13 : ℝ) / 20 ≤ |d3|
        · exact ⟨d3, by simp, h3, hb3⟩
        · by_cases h4 : (13 : ℝ) / 20 ≤ |d4|
          · exact ⟨d4, by simp, h4, hb4⟩
          · push Not at h1 h2 h3 h4
            linarith
  rcases hex_ge with ⟨d, hmem, hge, hle⟩
  have h13_mem : (13 : ℝ) / 20 ∈ Set.Icc (0 : ℝ) Real.pi := by
    constructor <;> linarith [Real.pi_gt_three]
  have hd_mem : |d| ∈ Set.Icc (0 : ℝ) Real.pi := ⟨abs_nonneg d, hle⟩
  have hcos_le : Real.cos d ≤ Real.cos ((13 : ℝ) / 20) := by
    rw [← Real.cos_abs d]
    exact Real.strictAntiOn_cos.antitoneOn h13_mem hd_mem hge
  have hgap : Real.cos ((13 : ℝ) / 20) < (4 : ℝ) / 5 :=
    (clr_r5_supercritical_bulk_and_pi_flux_gap hη).2.2.2
  have hcos_lt : Real.cos d < (4 : ℝ) / 5 := lt_of_le_of_lt hcos_le hgap
  refine ⟨d, hmem, hge, hcos_lt, ?_⟩
  intro k hk
  exact clrDrift_neg_of_le_four_div hη (by norm_num : (0 : ℝ) < 5) hcos_lt.le hk

/-- Theorem 3: Exact discrete gradient gauge `A = d χ` on a 2D square lattice has identically zero
plaquette curl everywhere and admits an exact zero-mismatch phase configuration `θ = χ` (`cos = 1`). -/
theorem exact_curl_free_pure_gauge_zero_circulation
    (χ : ℤ × ℤ → ℝ) :
    let Ah : ℤ × ℤ → ℝ := fun p => χ (p.1, p.2 + 1) - χ p
    let Av : ℤ × ℤ → ℝ := fun p => χ (p.1 + 1, p.2) - χ p
    (∀ y x : ℤ, Ah (y, x) + Av (y, x + 1) - Ah (y + 1, x) - Av (y, x) = 0) ∧
    (∀ y x : ℤ,
      (χ (y, x + 1) - χ (y, x) - Ah (y, x) = 0) ∧
      (χ (y + 1, x) - χ (y, x) - Av (y, x) = 0) ∧
      Real.cos (χ (y, x + 1) - χ (y, x) - Ah (y, x)) = 1 ∧
      Real.cos (χ (y + 1, x) - χ (y, x) - Av (y, x)) = 1) := by
  intro Ah Av
  constructor
  · intro y x
    dsimp only [Ah, Av]
    ring
  · intro y x
    dsimp only [Ah, Av]
    have h1 : χ (y, x + 1) - χ (y, x) - (χ (y, x + 1) - χ (y, x)) = 0 := by ring
    have h2 : χ (y + 1, x) - χ (y, x) - (χ (y + 1, x) - χ (y, x)) = 0 := by ring
    refine ⟨h1, h2, ?_, ?_⟩
    · rw [h1, Real.cos_zero]
    · rw [h2, Real.cos_zero]

/-- Theorem 4: Exact 2D conformal scale invariance of a homogeneous `b × b` square tile's
left-to-right conductance `G_hom^(2D)(b) = b * K* / (b - 1)`, staying strictly in `(K*, 2 K*]`
for ALL `b ≥ 2`, contrasting with 1D span conductance `G_hom^(1D)(b) = K* / (b - 1)`. -/
theorem square_2d_conductance_conformal_scale_invariance
    {b : ℕ} (hb : 2 ≤ b) {K_star : ℝ} (hKs : 0 < K_star) :
    let G2D := (b : ℝ) * K_star / ((b - 1 : ℕ) : ℝ)
    let G1D := K_star / ((b - 1 : ℕ) : ℝ)
    G2D = K_star + K_star / ((b - 1 : ℕ) : ℝ) ∧
    K_star < G2D ∧
    G2D ≤ 2 * K_star ∧
    G2D = (b : ℝ) * G1D := by
  intro G2D G1D
  have hbm1_pos : (0 : ℝ) < ((b - 1 : ℕ) : ℝ) := by exact_mod_cast (by omega : 0 < b - 1)
  have hbm1_ge1 : (1 : ℝ) ≤ ((b - 1 : ℕ) : ℝ) := by exact_mod_cast (by omega : 1 ≤ b - 1)
  have hb_cast : (b : ℝ) = ((b - 1 : ℕ) : ℝ) + 1 := by
    have hnat : b = (b - 1) + 1 := by omega
    exact_mod_cast hnat
  have hsplit : G2D = K_star + K_star / ((b - 1 : ℕ) : ℝ) := by
    dsimp only [G2D]
    rw [hb_cast]
    field_simp [hbm1_pos.ne']
  have hdiv_pos : 0 < K_star / ((b - 1 : ℕ) : ℝ) := div_pos hKs hbm1_pos
  have hdiv_le : K_star / ((b - 1 : ℕ) : ℝ) ≤ K_star := by
    rw [div_le_iff₀ hbm1_pos]
    nlinarith
  refine ⟨hsplit, by linarith, by linarith, ?_⟩
  dsimp only [G2D, G1D]
  ring

/-- Theorem 5: Exact Schur-to-Rigid amplification `(b - 1) / (1 + (b - 2) * (K_s / K*))` for a
spanning column seam `K_s ∈ (0, K*)` (strictly `< K*`) on a `b × b` 2D sheet (`b ≥ 3`), identical
in BOTH absolute and relative conductance units, composed directly with Module 92's logarithmic-time
living `CliffordCLR` decoupling bound under constant subcritical alignment (`0 ≤ c`, `c * rEff < 4`). -/
theorem spanning_seam_2d_schur_vs_rigid_gain_and_log_time
    {b : ℕ} (hb : 3 ≤ b) {K_star : ℝ} (hKs : 0 < K_star) :
    (∀ {K_s : ℝ}, 0 < K_s → K_s < K_star →
      let G_hom := (b : ℝ) * kirchhoffSeriesConductance K_star K_star (b - 1)
      let G_schur := (b : ℝ) * kirchhoffSeriesConductance K_star K_s (b - 1)
      let K_rigid := (((b - 2 : ℕ) : ℝ) * K_star + K_s) / ((b - 1 : ℕ) : ℝ)
      let G_rigid := (b : ℝ) * K_rigid / ((b - 1 : ℕ) : ℝ)
      (G_hom - G_schur) / (G_hom - G_rigid) =
        ((b - 1 : ℕ) : ℝ) / (1 + ((b - 2 : ℕ) : ℝ) * (K_s / K_star)) ∧
      ((G_hom - G_schur) / G_hom) / ((G_hom - G_rigid) / G_hom) =
        (G_hom - G_schur) / (G_hom - G_rigid)) ∧
    (∀ {η rEff c : ℝ} (K : ℝ → ℝ) (T : ℝ),
      0 < η → 0 < rEff → 0 ≤ c → c * rEff < 4 →
      0 ≤ T →
      (∀ t ∈ Set.Icc 0 T, 0 < K t) →
      K 0 ≤ K_star →
      (∀ t ∈ Set.Icc 0 T,
        HasDerivAt K (alignedCliffordCLR_U1 η rEff c (K t)) t ∨
        HasDerivAt K (alignedCliffordCLR_SU2 η rEff c (K t)) t) →
      (1 / subcriticalDecayRate η rEff c) * Real.log (K 0 * (b : ℝ) / K_star) ≤ T →
      let G_hom := (b : ℝ) * kirchhoffSeriesConductance K_star K_star (b - 1)
      let G_schur := (b : ℝ) * kirchhoffSeriesConductance K_star (K T) (b - 1)
      K T ≤ K_star / (b : ℝ) ∧
      (1 / 2 : ℝ) ≤ (G_hom - G_schur) / G_hom ∧
      K_star / 2 < G_hom - G_schur) := by
  have hb1 : 1 ≤ b - 1 := by omega
  have hb_pos : (0 : ℝ) < (b : ℝ) := by exact_mod_cast (by omega : 0 < b)
  have hbm1_pos : (0 : ℝ) < ((b - 1 : ℕ) : ℝ) := by exact_mod_cast (by omega : 0 < b - 1)
  have hbm2_pos : (0 : ℝ) < ((b - 2 : ℕ) : ℝ) := by exact_mod_cast (by omega : 0 < b - 2)
  have hsub2 : b - 1 - 1 = b - 2 := by omega
  have hcast_b1 : ((b - 1 : ℕ) : ℝ) = ((b - 2 : ℕ) : ℝ) + 1 := by
    have hnat : b - 1 = (b - 2) + 1 := by omega
    exact_mod_cast hnat
  have hcast_b : (b : ℝ) = ((b - 2 : ℕ) : ℝ) + 2 := by
    have hnat : b = (b - 2) + 2 := by omega
    exact_mod_cast hnat
  have hhom_eq : kirchhoffSeriesConductance K_star K_star (b - 1) = K_star / ((b - 1 : ℕ) : ℝ) := by
    have h := (kirchhoff_series_conductance_variational_and_dispersion_law hb1 hKs hKs).2.1.1
    exact h
  have hrel_closed : ∀ {K_s : ℝ}, 0 < K_s → K_s ≤ K_star →
      1 - kirchhoffSeriesConductance K_star K_s (b - 1) /
          kirchhoffSeriesConductance K_star K_star (b - 1) =
        (K_star - K_s) / (K_star + ((b - 2 : ℕ) : ℝ) * K_s) := by
    intro K_s hKsp hKsle
    rw [hhom_eq, kirchhoffSeriesConductance, hsub2]
    have hden1 : 0 < ((b - 2 : ℕ) : ℝ) / K_star + 1 / K_s := by positivity
    have hden2 : 0 < K_star + ((b - 2 : ℕ) : ℝ) * K_s := by positivity
    field_simp [hKs.ne', hKsp.ne', hbm1_pos.ne', hden1.ne', hden2.ne']
    rw [hcast_b1]
    ring
  constructor
  · intro K_s hKsp hKslt G_hom G_schur K_rigid G_rigid
    have hGhom_val : G_hom = (b : ℝ) * K_star / ((b - 1 : ℕ) : ℝ) := by
      dsimp only [G_hom]; rw [hhom_eq]; ring
    have hGhom_pos : 0 < G_hom := by rw [hGhom_val]; positivity
    have hSchur_rel : (G_hom - G_schur) / G_hom =
        (K_star - K_s) / (K_star + ((b - 2 : ℕ) : ℝ) * K_s) := by
      have h1 : (G_hom - G_schur) / G_hom =
          1 - kirchhoffSeriesConductance K_star K_s (b - 1) /
              kirchhoffSeriesConductance K_star K_star (b - 1) := by
        dsimp only [G_hom, G_schur]
        have hkh_pos : 0 < kirchhoffSeriesConductance K_star K_star (b - 1) := by
          rw [hhom_eq]; positivity
        field_simp [hb_pos.ne', hkh_pos.ne']
      rw [h1, hrel_closed hKsp hKslt.le]
    have hRigid_rel : (G_hom - G_rigid) / G_hom =
        (K_star - K_s) / (((b - 1 : ℕ) : ℝ) * K_star) := by
      rw [hGhom_val]
      dsimp only [G_rigid, K_rigid]
      field_simp [hb_pos.ne', hKs.ne', hbm1_pos.ne']
      rw [hcast_b1]
      ring
    have hdiff_pos : 0 < K_star - K_s := sub_pos.mpr hKslt
    have hRigid_drop_pos : 0 < G_hom - G_rigid := by
      have hpos_rel : 0 < (G_hom - G_rigid) / G_hom := by rw [hRigid_rel]; positivity
      exact (div_pos_iff_of_pos_right hGhom_pos).mp hpos_rel
    have hratio_eq : ((G_hom - G_schur) / G_hom) / ((G_hom - G_rigid) / G_hom) =
        (G_hom - G_schur) / (G_hom - G_rigid) := by
      field_simp [hGhom_pos.ne', hRigid_drop_pos.ne']
    have hmain : (G_hom - G_schur) / (G_hom - G_rigid) =
        ((b - 1 : ℕ) : ℝ) / (1 + ((b - 2 : ℕ) : ℝ) * (K_s / K_star)) := by
      rw [← hratio_eq, hSchur_rel, hRigid_rel]
      have hden_a : 0 < K_star + ((b - 2 : ℕ) : ℝ) * K_s := by positivity
      have hden_b : 0 < 1 + ((b - 2 : ℕ) : ℝ) * (K_s / K_star) := by positivity
      field_simp [hdiff_pos.ne', hKs.ne', hbm1_pos.ne', hden_a.ne', hden_b.ne']
    exact ⟨hmain, hratio_eq⟩
  · intro η rEff c K T hη hrEff hc0 hsub hT0 hKpos hK0le hderiv hTlog G_hom G_schur
    have hdec := closed_shell_exponential_decoupling_u1_su2 hη hrEff hc0 hsub
    have hγ_pos : 0 < subcriticalDecayRate η rEff c := hdec.1
    have hKT_exp : K T ≤ K 0 * Real.exp (-(subcriticalDecayRate η rEff c) * T) :=
      (hdec.2.1 K T hT0 hKpos hderiv).1
    have hK0_pos : 0 < K 0 := hKpos 0 ⟨le_refl 0, hT0⟩
    have hlog_le : Real.log (K 0 * (b : ℝ) / K_star) ≤ subcriticalDecayRate η rEff c * T := by
      have h1 := mul_le_mul_of_nonneg_left hTlog hγ_pos.le
      have hsimp : subcriticalDecayRate η rEff c *
          (1 / subcriticalDecayRate η rEff c * Real.log (K 0 * (b : ℝ) / K_star)) =
          Real.log (K 0 * (b : ℝ) / K_star) := by field_simp [hγ_pos.ne']
      linarith
    have hexp_le : K 0 * (b : ℝ) / K_star ≤ Real.exp (subcriticalDecayRate η rEff c * T) := by
      have harg_pos : 0 < K 0 * (b : ℝ) / K_star := by positivity
      calc K 0 * (b : ℝ) / K_star = Real.exp (Real.log (K 0 * (b : ℝ) / K_star)) :=
            (Real.exp_log harg_pos).symm
        _ ≤ Real.exp (subcriticalDecayRate η rEff c * T) := Real.exp_le_exp.mpr hlog_le
    have hKT_bound : K T ≤ K_star / (b : ℝ) := by
      have hinv : Real.exp (-(subcriticalDecayRate η rEff c) * T) ≤
          K_star / (K 0 * (b : ℝ)) := by
        have hneg : -(subcriticalDecayRate η rEff c) * T = -(subcriticalDecayRate η rEff c * T) := by ring
        rw [hneg, Real.exp_neg]
        have he_pos : 0 < Real.exp (subcriticalDecayRate η rEff c * T) := Real.exp_pos _
        have h1 : (K 0 * (b : ℝ) / K_star)⁻¹ = K_star / (K 0 * (b : ℝ)) := by
          field_simp [hKs.ne', hK0_pos.ne', hb_pos.ne']
        rw [← h1]
        exact inv_anti₀ (by positivity) hexp_le
      calc K T ≤ K 0 * Real.exp (-(subcriticalDecayRate η rEff c) * T) := hKT_exp
        _ ≤ K 0 * (K_star / (K 0 * (b : ℝ))) := mul_le_mul_of_nonneg_left hinv hK0_pos.le
        _ = K_star / (b : ℝ) := by field_simp [hK0_pos.ne', hb_pos.ne']
    have hKT_pos : 0 < K T := hKpos T ⟨hT0, le_refl T⟩
    have hKT_le_Ks : K T ≤ K_star := le_trans hKT_bound (by
      rw [div_le_iff₀ hb_pos]; nlinarith)
    have hGhom_val : G_hom = (b : ℝ) * K_star / ((b - 1 : ℕ) : ℝ) := by
      dsimp only [G_hom]; rw [hhom_eq]; ring
    have hGhom_gt_Ks : K_star < G_hom := by
      rw [hGhom_val]
      exact (square_2d_conductance_conformal_scale_invariance (by omega : 2 ≤ b) hKs).2.1
    have hSchur_rel : (G_hom - G_schur) / G_hom =
        (K_star - K T) / (K_star + ((b - 2 : ℕ) : ℝ) * K T) := by
      have h1 : (G_hom - G_schur) / G_hom =
          1 - kirchhoffSeriesConductance K_star (K T) (b - 1) /
              kirchhoffSeriesConductance K_star K_star (b - 1) := by
        dsimp only [G_hom, G_schur]
        have hkh_pos : 0 < kirchhoffSeriesConductance K_star K_star (b - 1) := by
          rw [hhom_eq]; positivity
        field_simp [hb_pos.ne', hkh_pos.ne']
      rw [h1, hrel_closed hKT_pos hKT_le_Ks]
    have hhalf : (1 / 2 : ℝ) ≤ (G_hom - G_schur) / G_hom := by
      rw [hSchur_rel]
      have hden : 0 < K_star + ((b - 2 : ℕ) : ℝ) * K T := by positivity
      rw [div_le_div_iff₀ (by norm_num : (0 : ℝ) < 2) hden]
      have hbKT : (b : ℝ) * K T ≤ K_star := (le_div_iff₀' hb_pos).mp hKT_bound
      rw [hcast_b] at hbKT
      nlinarith
    have habs : K_star / 2 < G_hom - G_schur := by
      have hGhom_pos : 0 < G_hom := lt_trans hKs hGhom_gt_Ks
      have hmul := mul_le_mul_of_nonneg_right hhalf hGhom_pos.le
      have hsimp : (G_hom - G_schur) / G_hom * G_hom = G_hom - G_schur :=
        div_mul_cancel₀ _ hGhom_pos.ne'
      linarith
    exact ⟨hKT_bound, hhalf, habs⟩

/-- Theorem 6: Noise-unit equivalence in 2D vs. 1D collapse under fixed absolute conductance
noise `σ_abs > 0`. In 2D, normalized noise `σ_abs / G_hom^(2D)(b)` stays strictly bounded below
`σ_abs / K*` for ALL `b ≥ 2`, while in 1D `σ_abs / G_hom^(1D)(b)` grows linearly as `(b - 1)`. -/
theorem noise_unit_equivalence_2d_vs_1d_collapse
    {b : ℕ} (hb : 2 ≤ b) {K_star σ_abs : ℝ} (hKs : 0 < K_star) (hσ : 0 < σ_abs) :
    let G2D := (b : ℝ) * K_star / ((b - 1 : ℕ) : ℝ)
    let G1D := K_star / ((b - 1 : ℕ) : ℝ)
    σ_abs / G2D = (((b - 1 : ℕ) : ℝ) / (b : ℝ)) * (σ_abs / K_star) ∧
    σ_abs / G2D < σ_abs / K_star ∧
    σ_abs / G1D = ((b - 1 : ℕ) : ℝ) * (σ_abs / K_star) ∧
    (σ_abs / G1D) / (σ_abs / G2D) = (b : ℝ) := by
  intro G2D G1D
  have hb_pos : (0 : ℝ) < (b : ℝ) := by exact_mod_cast (by omega : 0 < b)
  have hbm1_pos : (0 : ℝ) < ((b - 1 : ℕ) : ℝ) := by exact_mod_cast (by omega : 0 < b - 1)
  have hb_cast : (b : ℝ) = ((b - 1 : ℕ) : ℝ) + 1 := by
    have hnat : b = (b - 1) + 1 := by omega
    exact_mod_cast hnat
  have h2d : σ_abs / G2D = (((b - 1 : ℕ) : ℝ) / (b : ℝ)) * (σ_abs / K_star) := by
    dsimp only [G2D]; field_simp [hb_pos.ne', hbm1_pos.ne', hKs.ne']
  have h1d : σ_abs / G1D = ((b - 1 : ℕ) : ℝ) * (σ_abs / K_star) := by
    dsimp only [G1D]; field_simp [hbm1_pos.ne', hKs.ne']
  have hfrac_lt : ((b - 1 : ℕ) : ℝ) / (b : ℝ) < 1 := by
    rw [div_lt_one hb_pos]; linarith
  have hlt : σ_abs / G2D < σ_abs / K_star := by
    rw [h2d]
    have hr : 0 < σ_abs / K_star := div_pos hσ hKs
    nlinarith
  have hratio : (σ_abs / G1D) / (σ_abs / G2D) = (b : ℝ) := by
    rw [h1d, h2d]
    field_simp [hb_pos.ne', hbm1_pos.ne', hKs.ne', hσ.ne']
  exact ⟨h2d, hlt, h1d, hratio⟩

/-- Theorem 7: Algebraic quotient and monotonicity identity for the continuum 2D slit-dipole ansatz
definitions `dG_schur := (π / 4) * (ℓ / L)² * K*` and `dG_rigid := (ℓ / L²) * K*` (`0 < ℓ, L, K*`).
The discrete 2D lattice scaling is measured numerically in Gate 4A. -/
theorem conformal_2d_slit_dipole_linear_gain
    {ℓ L K_star : ℝ} (hℓ : 0 < ℓ) (hL : 0 < L) (hKs : 0 < K_star) :
    let dG_schur := (Real.pi / 4) * (ℓ / L) ^ 2 * K_star
    let dG_rigid := (ℓ / L ^ 2) * K_star
    dG_schur / dG_rigid = (Real.pi / 4) * ℓ ∧
    (∀ ℓ2 : ℝ, ℓ < ℓ2 →
      ((Real.pi / 4) * (ℓ / L) ^ 2 * K_star) / ((ℓ / L ^ 2) * K_star) <
      ((Real.pi / 4) * (ℓ2 / L) ^ 2 * K_star) / ((ℓ2 / L ^ 2) * K_star)) := by
  intro dG_schur dG_rigid
  have h1 : dG_schur / dG_rigid = (Real.pi / 4) * ℓ := by
    dsimp only [dG_schur, dG_rigid]
    field_simp [hℓ.ne', hL.ne', hKs.ne']
  refine ⟨h1, ?_⟩
  intro ℓ2 hlt
  have hℓ2 : 0 < ℓ2 := lt_trans hℓ hlt
  have h2 : ((Real.pi / 4) * (ℓ2 / L) ^ 2 * K_star) / ((ℓ2 / L ^ 2) * K_star) =
      (Real.pi / 4) * ℓ2 := by
    field_simp [hℓ2.ne', hL.ne', hKs.ne']
  rw [h1, h2]
  exact mul_lt_mul_of_pos_left hlt (by positivity)

/-- Theorem 8: Scalar ranking-inversion lemma: under the hypotheses `G_d0 < G_hom` and `G_fT < G_dT`,
proves `G_hom - G_hom = 0 < G_hom - G_d0` and `G_hom - G_dT < G_hom - G_fT`. The physical coupled
evolution achieving `G_fT < G_dT` is measured numerically in Gates 2 and 3A. -/
theorem double_dissociation_ranking_inversion
    {G_hom G_d0 G_fT G_dT : ℝ}
    (hd0_lt : G_d0 < G_hom)
    (hinv : G_fT < G_dT) :
    let d_f0 := G_hom - G_hom
    let d_d0 := G_hom - G_d0
    let d_fT := G_hom - G_fT
    let d_dT := G_hom - G_dT
    d_f0 = 0 ∧ d_f0 < d_d0 ∧ d_dT < d_fT := by
  intro d_f0 d_d0 d_fT d_dT
  dsimp only [d_f0, d_d0, d_fT, d_dT]
  exact ⟨sub_self G_hom, by linarith, by linarith⟩

/-- Helper lemma: `cosh x ≤ exp (x^2 / 2)` for all `x ≥ 0`, proved directly via monotonicity of
`g(x) = exp(-x^2 / 2) * cosh x`. -/
private lemma cosh_le_exp_half_sq {x : ℝ} (hx : 0 ≤ x) :
    Real.cosh x ≤ Real.exp (x ^ 2 / 2) := by
  -- Step 1: h(t) = t * cosh t - sinh t >= 0 for t >= 0 since h(0)=0 and h'(t) = t * sinh t >= 0
  have h_aux : ∀ t : ℝ, 0 ≤ t → 0 ≤ t * Real.cosh t - Real.sinh t := by
    intro t ht
    let h : ℝ → ℝ := fun s => s * Real.cosh s - Real.sinh s
    have hderiv : ∀ s ∈ Set.Icc (0 : ℝ) t, HasDerivAt h (s * Real.sinh s) s := by
      intro s _
      have h1 : HasDerivAt (fun u => u * Real.cosh u) (1 * Real.cosh s + s * Real.sinh s) s :=
        (hasDerivAt_id s).mul (Real.hasDerivAt_cosh s)
      have h2 := h1.sub (Real.hasDerivAt_sinh s)
      convert h2 using 1
      ring
    have hmono : MonotoneOn h (Set.Icc 0 t) := by
      apply monotoneOn_of_deriv_nonneg (convex_Icc 0 t)
      · exact (continuous_id.mul Real.continuous_cosh |>.sub Real.continuous_sinh).continuousOn
      · exact fun s hs => (hderiv s (interior_subset hs)).differentiableAt.differentiableWithinAt
      · intro s hs
        have hmem := interior_subset hs
        rw [(hderiv s hmem).deriv]
        have hs0 : 0 ≤ s := hmem.1
        have hsinh : 0 ≤ Real.sinh s := by
          rw [Real.sinh_eq]
          have h1 : Real.exp (-s) ≤ Real.exp s := Real.exp_le_exp.mpr (by linarith)
          linarith
        exact mul_nonneg hs0 hsinh
    have h0 : h 0 = 0 := by simp [h]
    have hle := hmono ⟨le_refl 0, ht⟩ ⟨ht, le_refl t⟩ ht
    linarith
  -- Step 2: g(t) = exp(-t^2 / 2) * cosh t is antitone on [0, x] since g'(t) = -exp(-t^2/2)*h(t) <= 0
  let g : ℝ → ℝ := fun s => Real.exp (-(s ^ 2 / 2)) * Real.cosh s
  have hgderiv : ∀ s ∈ Set.Icc (0 : ℝ) x,
      HasDerivAt g (Real.exp (-(s ^ 2 / 2)) * (Real.sinh s - s * Real.cosh s)) s := by
    intro s _
    have hpow : HasDerivAt (fun u => -(u ^ 2 / 2)) (-s) s := by
      have hp : HasDerivAt (fun u : ℝ => u ^ 2) (2 * s ^ (2 - 1)) s := hasDerivAt_pow 2 s
      have hdiv : HasDerivAt (fun u : ℝ => u ^ 2 / 2) ((2 * s ^ (2 - 1)) / 2) s := hp.div_const 2
      have hneg := hdiv.neg
      convert hneg using 1
      ring
    have hexp : HasDerivAt (fun u => Real.exp (-(u ^ 2 / 2)))
        (Real.exp (-(s ^ 2 / 2)) * (-s)) s := hpow.exp
    have hmul := hexp.mul (Real.hasDerivAt_cosh s)
    convert hmul using 1
    ring
  have hanti : AntitoneOn g (Set.Icc 0 x) := by
    apply antitoneOn_of_deriv_nonpos (convex_Icc 0 x)
    · exact ((Real.continuous_exp.comp ((continuous_pow 2).div_const 2 |>.neg)).mul
        Real.continuous_cosh).continuousOn
    · exact fun s hs => (hgderiv s (interior_subset hs)).differentiableAt.differentiableWithinAt
    · intro s hs
      have hmem := interior_subset hs
      rw [(hgderiv s hmem).deriv]
      have haux := h_aux s hmem.1
      exact mul_nonpos_of_nonneg_of_nonpos (Real.exp_pos _).le (by linarith)
  have hg0 : g 0 = 1 := by simp [g]
  have hgx_le : g x ≤ 1 := by
    have h := hanti ⟨le_refl 0, hx⟩ ⟨hx, le_refl x⟩ hx
    linarith
  have hexp_pos : 0 < Real.exp (x ^ 2 / 2) := Real.exp_pos _
  have hmul := mul_le_mul_of_nonneg_left hgx_le hexp_pos.le
  have hsimp : Real.exp (x ^ 2 / 2) * g x = Real.cosh x := by
    dsimp only [g]
    rw [← mul_assoc, ← Real.exp_add, add_neg_cancel, Real.exp_zero, one_mul]
  linarith

/-- Theorem 9: Scalar algebraic identities `c = 1 / (1 - α)` and `cosh μ = 1 / (1 - α)` under the
mean-field planar ansatz `g_s = (1 - α) K*`, `g_p = 2 α K*` (whose discrete 1D recurrence was proved
in R-J17 Theorem 7), together with the exact non-asymptotic `O(1 / L²)` shortcut-fraction bound
`0 < 1 - 1 / cosh(u / L) ≤ u² / (2 L²)` for all `u > 0, L ≥ 1`. -/
theorem planar_2d_weyl_screening_and_inv_L2_alpha_bound
    {α K_star u : ℝ} {L : ℕ}
    (hα0 : 0 < α) (hα1 : α < 1) (hKs : 0 < K_star) (hu : 0 < u) (hL : 1 ≤ L) :
    let g_s := (1 - α) * K_star
    let g_p := 2 * α * K_star
    let c := 1 + g_p / (2 * g_s)
    let μ := Real.log (c + Real.sqrt (c ^ 2 - 1))
    let α_req := 1 - 1 / Real.cosh (u / (L : ℝ))
    c = 1 / (1 - α) ∧
    Real.cosh μ = 1 / (1 - α) ∧
    0 < α_req ∧
    α_req ≤ u ^ 2 / (2 * (L : ℝ) ^ 2) := by
  intro g_s g_p c μ α_req
  have h1mα : 0 < 1 - α := sub_pos.mpr hα1
  have hgs : 0 < g_s := mul_pos h1mα hKs
  have hgp : 0 < g_p := by positivity
  have hc_eq : c = 1 / (1 - α) := by
    dsimp only [c, g_s, g_p]
    field_simp [h1mα.ne', hKs.ne']
    ring
  have hgt1 : 1 < c := by
    rw [hc_eq, one_lt_div h1mα]; linarith
  have hsq_pos : 0 < c ^ 2 - 1 := by nlinarith
  have hplus_pos : 0 < c + Real.sqrt (c ^ 2 - 1) := by
    linarith [Real.sqrt_pos.mpr hsq_pos]
  have hprod1 : (c + Real.sqrt (c ^ 2 - 1)) * (c - Real.sqrt (c ^ 2 - 1)) = 1 := by
    have hsq : Real.sqrt (c ^ 2 - 1) ^ 2 = c ^ 2 - 1 := Real.sq_sqrt hsq_pos.le
    nlinarith
  have hexp_p : Real.exp μ = c + Real.sqrt (c ^ 2 - 1) := Real.exp_log hplus_pos
  have hexp_m : Real.exp (-μ) = c - Real.sqrt (c ^ 2 - 1) := by
    rw [Real.exp_neg, hexp_p]
    have hinv : (c + Real.sqrt (c ^ 2 - 1))⁻¹ * (c + Real.sqrt (c ^ 2 - 1)) = 1 :=
      inv_mul_cancel₀ hplus_pos.ne'
    nlinarith
  have hcosh_μ : Real.cosh μ = 1 / (1 - α) := by
    rw [Real.cosh_eq, hexp_p, hexp_m, ← hc_eq]; ring
  have hL_pos : (0 : ℝ) < (L : ℝ) := by exact_mod_cast (by omega : 0 < L)
  set x : ℝ := u / (L : ℝ)
  have hx_pos : 0 < x := div_pos hu hL_pos
  have hcosh_gt1 : 1 < Real.cosh x := by
    have hex_gt1 : 1 < Real.exp x := Real.one_lt_exp_iff.mpr hx_pos
    have hprod : Real.exp x * Real.exp (-x) = 1 := by rw [← Real.exp_add, add_neg_cancel, Real.exp_zero]
    have hsq : 0 < (Real.exp x - 1) ^ 2 := sq_pos_of_pos (sub_pos.mpr hex_gt1)
    have hexp_pos : 0 < Real.exp x := Real.exp_pos x
    rw [Real.cosh_eq]
    have h1 : 2 < Real.exp x + Real.exp (-x) := by
      have hmul : Real.exp x * (Real.exp x + Real.exp (-x) - 2) = (Real.exp x - 1) ^ 2 := by
        nlinarith [hprod]
      nlinarith
    linarith
  have hα_req_pos : 0 < α_req := by
    dsimp only [α_req]
    have hlt1 : 1 / Real.cosh x < 1 := (div_lt_one (by linarith)).mpr hcosh_gt1
    linarith
  have hcosh_le : Real.cosh x ≤ Real.exp (x ^ 2 / 2) := cosh_le_exp_half_sq hx_pos.le
  have hinv_ge : Real.exp (-(x ^ 2 / 2)) ≤ 1 / Real.cosh x := by
    rw [Real.exp_neg, one_div]
    exact inv_anti₀ (by linarith) hcosh_le
  have hexp_lin : 1 - x ^ 2 / 2 ≤ Real.exp (-(x ^ 2 / 2)) := by
    have h := Real.add_one_le_exp (-(x ^ 2 / 2))
    linarith
  have hα_req_le : α_req ≤ u ^ 2 / (2 * (L : ℝ) ^ 2) := by
    have h1 : α_req ≤ x ^ 2 / 2 := by
      dsimp only [α_req]; linarith
    have h2 : x ^ 2 / 2 = u ^ 2 / (2 * (L : ℝ) ^ 2) := by
      dsimp only [x]; ring
    linarith
  exact ⟨hc_eq, hcosh_μ, hα_req_pos, hα_req_le⟩

/-- Theorem 10: Direct joint invocation of BOTH Foundation Module 92
(`AdaptiveMetaOscillatorCoarseGrainingAndScaleHandoff`) AND Rung-0
`MaxwellOrganogenesisAndScaleLaws` for Experiment `R-J18`. -/
theorem foundation_module92_and_maxwell_bridge_rj18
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

end

end Platonic.LargeEmergent2DSheet
