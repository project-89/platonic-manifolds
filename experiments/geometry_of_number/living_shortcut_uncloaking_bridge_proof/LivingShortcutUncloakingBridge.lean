import Mathlib
import Foundation.Rung0_Substrate.Bessel
import Foundation.Rung0_Substrate.CLR
import Foundation.Rung0_Substrate.JointCoherenceAscent
import Foundation.Rung0_Substrate.JointCoherenceConvergence
import Foundation.Rung0_Substrate.SettledLattice
import Foundation.Rung0_Substrate.MaxwellOrganogenesisAndScaleLaws
import Foundation.Rung2_Matter_3D.AdaptiveMetaOscillatorCoarseGrainingAndScaleHandoff

/-!
# Living-Shortcut Self-Uncloaking Bridge: Arbitrary-Graph `JointCoherenceAscent`,
# Two-Sided Timescale-Competition Separatrix, `O(1)` vs `O(1/L²)` Tolerance Gap,
# Spectral Cleavage & Three-Regime 2D Noise-Model SNR Laws
# (`LivingShortcutUncloakingBridge.lean`, Experiment `R-J19`)

Directly imports `Foundation` (`e62d4f1b58e6bcb5eed017b36a42bb85d20dd6e8`) — unifying
`JointCoherenceAscent`, `SettledLattice`, `MaxwellOrganogenesisAndScaleLaws`, and Rung-2
Module 92 (`AdaptiveMetaOscillatorCoarseGrainingAndScaleHandoff`) — and proves 10
machine-checked declarations (`0 sorry`, `-DwarningAsError=true`, standard axioms
`[propext, Classical.choice, Quot.sound]` only):

1. **`clr_joint_ascent_arbitrary_bond_graph`:**
   Time-rescaled lift of `Foundation.Rung0.JointCoherenceAscent.joint_coherence_ascent` to
   ANY finite `BondGraph n m` (covering both 2D sheets with arbitrary nonlocal Weyl shortcuts
   and zero-grid scrambled graphs) under `φ̇ = -η_θ ∂H/∂φ`, `k̇_e = clrDrift η_K r (cos Δφ_e) k_e`
   (`η_θ > 0, η_K ≥ 0, r > 0, k_e > 0`), proving exact nonnegative instantaneous free-capital
   ascent with zero external work.
2. **`obtuse_clr_strict_exponential_decay`:**
   For any `C¹` positive bond coupling obeying `Foundation.CLR` under obtuse phase mismatch
   (`cos φ(s) ≤ 0` on `[0, T]`), proves the exact non-asymptotic exponential decay upper bound
   `K(t) ≤ K(0) * exp(-(2 η_K / r) t)` for all `t ∈ [0, T]`.
3. **`universal_clr_decay_rate_floor`:**
   For any `C¹` positive bond coupling obeying `Foundation.CLR` under arbitrary phase evolution
   (using `Foundation`'s `0 < R₀(K) < K / 2`), proves the exact non-asymptotic lower bound
   `K(0) * exp(-η_K (1/2 + 2/r) t) ≤ K(t)` for all `t ∈ [0, T]`.
4. **`collective_two_domain_self_pruning_survival_theorem`:**
   Conservative `O(1)` (system-size independent) sufficient survival condition for the coupled
   2-domain mean-field ODE `φ' = -2 η_θ d_eff K sin φ`, `K' = clrDrift η_K r (cos φ) K` with
   `π/2 < φ(0) < π`: whenever `d_eff < (η_K / η_θ) * (φ(0) - π/2) / (r * K(0))` (`0.2521` at
   `η_K/η_θ = 2, φ(0) = 2.5`), proves for ALL `t ∈ [0, T]` that `π/2 < φ(t) ≤ φ(0)` AND
   `K(t) ≤ K(0) * exp(-(2 η_K / r) t)`. Finite-size spatially inhomogeneous realizations (including
   worlds whose realized `d_eff` exceeds this conservative sufficient bound) are measured
   numerically in Gates 2 and 3 rather than deductively covered by this theorem.
5. **`collective_two_domain_opposite_world_merger_theorem`:**
   Conservative `O(η_K / η_θ)` sufficient merger condition for the SAME coupled 2-domain ODE with
   `0 < φ_crit < φ(0) < π`: at `γ_max = η_K (1/2 + 2/r)`, `t_* = ln(2) / γ_max`,
   `s_min = min(sin φ_crit, sin φ(0))`, whenever
   `d_eff > (φ(0) - φ_crit) / (η_θ K(0) s_min t_*)` (`5.464` at `η_K/η_θ = 2, φ(0) = 2.5`),
   proves there exists an early crossing time `t₁ ∈ [0, t_*]` with `φ(t₁) < φ_crit` while
   `K(t₁) ≥ K(0) / 2` (subsequent healing to `K*` and empirical mergers inside the analytic gap
   `(0.252, 5.464)` are measured numerically in Gates 2 and 3).
6. **`living_O1_vs_frozen_inv_L2_tolerance_separation`:**
   Combines Theorem 4's `L`-independent `O(1)` living threshold `d_living` with the non-asymptotic
   frozen screening shortcut density `α_frozen(L) = 1 - 1 / cosh(u / L) ≤ u² / (2 L²)`, proving
   `d_living / α_frozen(L) ≥ (2 d_living / u²) * L²` (`Ω(L²)`) for all `L ≥ 1`.
7. **`subcritical_decoy_healing_at_r5`:**
   At `r_eff = 5`, proves via `Real.cos_bound` that `cos(9 / 20) > 4 / 5`, so for any angle
   `|Δφ| ≤ 9 / 20` (`0.45 rad`), alignment `cos Δφ` is strictly supercritical with a unique
   positive resting equilibrium `K* > 0` and strictly positive healing drift `clrDrift η 5 (cos Δφ) K > 0`
   for all `0 < K < K*`.
8. **`spectral_cleavage_rayleigh_upper_bound`:**
   For any 2-block bond graph on `2 M` nodes (`M ≥ 1`) with balanced block indicator
   `v_i = +1` (`i < M`), `v_i = -1` (`i ≥ M`), proves `∑ v_i = 0`, `∑ v_i² = 2 M`, exact
   Laplacian Rayleigh quotient `(∑_e w_e (v_{src e} - v_{dst e})²) / (∑ v_i²) = (2 / M) * ∑_{e ∈ cross} w_e`,
   AND for ANY `λ₂` satisfying the Courant-Fischer variational inequality on zero-sum vectors,
   proves `λ₂ ≤ (2 / M) * ∑_{e ∈ cross} w_e ≤ 2 * d_cross * ε` whenever all cross-block weights `≤ ε`.
9. **`noise_model_snr_and_clipped_seam_saturation`:**
   Exact algebraic conductance & SNR identities on a spanning-seam `L × L` 2D cylinder (`L ≥ 3`):
   (a) equal coarse readout noise `σ_read` (`Schur O(1)` vs `Rigid O(1/L)`, ratio `L - 1`);
   (b) multiplicative per-bond noise (shared `σ_mult K* / √(L(L-1))`, `Schur O(L)` vs `Rigid O(1)`,
   ratio `L - 1`); and (c) positive-floor additive-noise clipping (`0 < k_floor < K*` on the torn
   seam): exact Kirchhoff series drop `G_hom - G_clipped = (L/(L-1)) K* (K* - k_floor)/(K* + (L-2) k_floor)
   < (2 K*² / k_floor) / (L - 2)`, proving rigorously why positive additive-noise clipping forces
   the mean Schur drop to decay as `O(1/L)` and saturate at large `L` (measured in Gate 4B).
10. **`foundation_module92_maxwell_and_ascent_bridge_rj19`:**
    Direct joint invocation of `Foundation` Module 92
    (`AdaptiveMetaOscillatorCoarseGrainingAndScaleHandoff`), `MaxwellOrganogenesisAndScaleLaws`,
    and `JointCoherenceAscent` for Experiment `R-J19`.
-/

namespace Platonic.LivingShortcutUncloakingBridge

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

/-- Theorem 1: Time-rescaled lift of `Foundation.Rung0.JointCoherenceAscent.joint_coherence_ascent`
to ANY finite `BondGraph n m` (covering both 2D sheets with arbitrary Weyl shortcuts and zero-grid
scrambled graphs) with phase rate `η_θ > 0` and coupling rate `η_K ≥ 0`. -/
theorem clr_joint_ascent_arbitrary_bond_graph
    {n m : ℕ} (g : BondGraph n m)
    {η_θ η_K r : ℝ} (hηθ : 0 < η_θ) (hηK : 0 ≤ η_K) (hr : 0 < r)
    (φ : ℝ → Fin n → ℝ) (k : ℝ → Fin m → ℝ) (t : ℝ)
    (hpos : ∀ e, 0 < k t e)
    (hφ : ∀ i, HasDerivAt (fun s => φ s i) (-η_θ * phaseGrad g (φ t) (k t) i) t)
    (hk : ∀ e, HasDerivAt (fun s => k s e) (clrDrift η_K r (Real.cos (bondDiff g (φ t) e)) (k t e)) t) :
    HasDerivAt (fun s => freeCapital g r (φ s) (k s))
        (η_θ * ∑ i, phaseGrad g (φ t) (k t) i ^ 2 +
          ∑ e, clrMobility η_K (k t e) * (clrCostSlope r (k t e) - Real.cos (bondDiff g (φ t) e)) ^ 2) t ∧
      0 ≤ deriv (fun s => freeCapital g r (φ s) (k s)) t := by
  let φ_res : ℝ → Fin n → ℝ := fun τ => φ (τ / η_θ)
  let k_res : ℝ → Fin m → ℝ := fun τ => k (τ / η_θ)
  have hdiv_t : η_θ * t / η_θ = t := by field_simp [hηθ.ne']
  have hlin : HasDerivAt (fun τ : ℝ => τ / η_θ) (1 / η_θ) (η_θ * t) := by
    simpa using (hasDerivAt_id (η_θ * t)).div_const η_θ
  have hφ_res : ∀ i, HasDerivAt (fun τ => φ_res τ i)
      (-phaseGrad g (φ_res (η_θ * t)) (k_res (η_θ * t)) i) (η_θ * t) := by
    intro i
    have hφi : HasDerivAt (fun s => φ s i) (-η_θ * phaseGrad g (φ t) (k t) i) (η_θ * t / η_θ) := by
      rw [hdiv_t]; exact hφ i
    have hcomp := hφi.comp (η_θ * t) hlin
    convert hcomp using 1
    simp only [φ_res, k_res, hdiv_t]
    field_simp [hηθ.ne']
  have hk_res : ∀ e, HasDerivAt (fun τ => k_res τ e)
      (clrDrift (η_K / η_θ) r (Real.cos (bondDiff g (φ_res (η_θ * t)) e)) (k_res (η_θ * t) e)) (η_θ * t) := by
    intro e
    have hke : HasDerivAt (fun s => k s e)
        (clrDrift η_K r (Real.cos (bondDiff g (φ t) e)) (k t e)) (η_θ * t / η_θ) := by
      rw [hdiv_t]; exact hk e
    have hcomp := hke.comp (η_θ * t) hlin
    convert hcomp using 1
    simp only [φ_res, k_res, hdiv_t, clrDrift]
    field_simp [hηθ.ne']
  have hpos_res : ∀ e, 0 < k_res (η_θ * t) e := by
    intro e; simp only [k_res, hdiv_t]; exact hpos e
  have hasc := joint_coherence_ascent g (η_K / η_θ) r (div_nonneg hηK hηθ.le) hr.ne'
      φ_res k_res (η_θ * t) hpos_res hφ_res hk_res
  have hscale : HasDerivAt (fun s : ℝ => η_θ * s) η_θ t := by
    simpa using (hasDerivAt_id t).const_mul η_θ
  have hback := hasc.1.comp t hscale
  have hfun : (fun s => freeCapital g r (φ_res (η_θ * s)) (k_res (η_θ * s))) =
      (fun s => freeCapital g r (φ s) (k s)) := by
    funext s
    have hs : η_θ * s / η_θ = s := by field_simp [hηθ.ne']
    simp only [φ_res, k_res, hs]
  have hval :
      (∑ i, phaseGrad g (φ_res (η_θ * t)) (k_res (η_θ * t)) i ^ 2 +
        ∑ e, clrMobility (η_K / η_θ) (k_res (η_θ * t) e) *
          (clrCostSlope r (k_res (η_θ * t) e) - Real.cos (bondDiff g (φ_res (η_θ * t)) e)) ^ 2) * η_θ =
      η_θ * ∑ i, phaseGrad g (φ t) (k t) i ^ 2 +
        ∑ e, clrMobility η_K (k t e) *
          (clrCostSlope r (k t e) - Real.cos (bondDiff g (φ t) e)) ^ 2 := by
    simp only [φ_res, k_res, hdiv_t, add_mul]
    congr 1
    · ring
    · rw [Finset.sum_mul]
      refine Finset.sum_congr rfl fun e _ => ?_
      simp only [clrMobility]
      field_simp [hηθ.ne']
  have hderiv : HasDerivAt (fun s => freeCapital g r (φ s) (k s))
      (η_θ * ∑ i, phaseGrad g (φ t) (k t) i ^ 2 +
        ∑ e, clrMobility η_K (k t e) *
          (clrCostSlope r (k t e) - Real.cos (bondDiff g (φ t) e)) ^ 2) t := by
    rw [← hfun, ← hval]
    exact hback
  refine ⟨hderiv, ?_⟩
  rw [hderiv.deriv]
  have h1 : 0 ≤ η_θ * ∑ i, phaseGrad g (φ t) (k t) i ^ 2 :=
    mul_nonneg hηθ.le (Finset.sum_nonneg fun i _ => sq_nonneg _)
  have h2 : 0 ≤ ∑ e, clrMobility η_K (k t e) *
      (clrCostSlope r (k t e) - Real.cos (bondDiff g (φ t) e)) ^ 2 :=
    Finset.sum_nonneg fun e _ => mul_nonneg (clrMobility_nonneg η_K _ hηK (hpos e)) (sq_nonneg _)
  linarith

/-- Theorem 2: Exact non-asymptotic exponential decay bound for any `C¹` positive bond coupling
obeying `Foundation.CLR` under obtuse phase mismatch (`cos φ(s) ≤ 0` on `[0, T]`). -/
theorem obtuse_clr_strict_exponential_decay
    {η_K r T : ℝ} (hηK : 0 < η_K) (hr : 0 < r) (hT : 0 ≤ T)
    (K φ : ℝ → ℝ)
    (hKpos : ∀ s ∈ Set.Icc 0 T, 0 < K s)
    (hKderiv : ∀ s ∈ Set.Icc 0 T, HasDerivAt K (clrDrift η_K r (Real.cos (φ s)) (K s)) s)
    (hcos : ∀ s ∈ Set.Icc 0 T, Real.cos (φ s) ≤ 0) :
    ∀ t ∈ Set.Icc 0 T, K t ≤ K 0 * Real.exp (-(2 * η_K / r) * t) := by
  let γ : ℝ := 2 * η_K / r
  let g : ℝ → ℝ := fun s => Real.exp (γ * s) * K s
  have hgderiv : ∀ s ∈ Set.Icc 0 T,
      HasDerivAt g (Real.exp (γ * s) * (η_K * (Real.cos (φ s) * R0 (K s)))) s := by
    intro s hs
    have hlin : HasDerivAt (fun u : ℝ => γ * u) γ s := by
      simpa using (hasDerivAt_id s).const_mul γ
    have hexp : HasDerivAt (fun u : ℝ => Real.exp (γ * u)) (Real.exp (γ * s) * γ) s := hlin.exp
    have hmul := hexp.mul (hKderiv s hs)
    convert hmul using 1
    simp only [clrDrift, γ]
    field_simp [hr.ne']
    ring
  have hcont : ContinuousOn g (Set.Icc 0 T) := by
    intro s hs
    exact (hgderiv s hs).continuousAt.continuousWithinAt
  have hanti : AntitoneOn g (Set.Icc 0 T) := by
    apply antitoneOn_of_deriv_nonpos (convex_Icc 0 T) hcont
    · exact fun s hs => (hgderiv s (interior_subset hs)).differentiableAt.differentiableWithinAt
    · intro s hs
      have hmem := interior_subset hs
      rw [(hgderiv s hmem).deriv]
      have hR0 : 0 < R0 (K s) := R0_pos_of_pos (K s) (hKpos s hmem)
      have hc : Real.cos (φ s) ≤ 0 := hcos s hmem
      have hprod : Real.cos (φ s) * R0 (K s) ≤ 0 :=
        mul_nonpos_of_nonpos_of_nonneg hc hR0.le
      exact mul_nonpos_of_nonneg_of_nonpos (Real.exp_pos _).le (mul_nonpos_of_nonneg_of_nonpos hηK.le hprod)
  intro t ht
  have hle : g t ≤ g 0 := hanti ⟨le_refl 0, hT⟩ ht ht.1
  have hg0 : g 0 = K 0 := by simp [g]
  have hmul := mul_le_mul_of_nonneg_right (by linarith : Real.exp (γ * t) * K t ≤ K 0)
      (Real.exp_pos (-(γ * t))).le
  have hcancel : Real.exp (γ * t) * K t * Real.exp (-(γ * t)) = K t := by
    calc Real.exp (γ * t) * K t * Real.exp (-(γ * t))
        = (Real.exp (γ * t) * Real.exp (-(γ * t))) * K t := by ring
      _ = Real.exp (γ * t + -(γ * t)) * K t := by rw [← Real.exp_add]
      _ = K t := by simp
  have hneg : -(γ * t) = -(2 * η_K / r) * t := by simp only [γ]; ring
  rw [hcancel, hneg] at hmul
  exact hmul

/-- Theorem 3: Universal non-asymptotic lower bound on `Foundation.CLR` bond decay rate under
arbitrary phase evolution: since `cos φ ≥ -1` and `0 < R₀(K) < K / 2`, no positive bond can decay
faster than `exp(-η_K (1/2 + 2/r) t)`. -/
theorem universal_clr_decay_rate_floor
    {η_K r T : ℝ} (hηK : 0 < η_K) (hr : 0 < r) (hT : 0 ≤ T)
    (K φ : ℝ → ℝ)
    (hKpos : ∀ s ∈ Set.Icc 0 T, 0 < K s)
    (hKderiv : ∀ s ∈ Set.Icc 0 T, HasDerivAt K (clrDrift η_K r (Real.cos (φ s)) (K s)) s) :
    ∀ t ∈ Set.Icc 0 T, K 0 * Real.exp (-(η_K * (1 / 2 + 2 / r)) * t) ≤ K t := by
  let γ : ℝ := η_K * (1 / 2 + 2 / r)
  let h : ℝ → ℝ := fun s => Real.exp (γ * s) * K s
  have hhderiv : ∀ s ∈ Set.Icc 0 T,
      HasDerivAt h (Real.exp (γ * s) * (η_K * (K s / 2 + Real.cos (φ s) * R0 (K s)))) s := by
    intro s hs
    have hlin : HasDerivAt (fun u : ℝ => γ * u) γ s := by
      simpa using (hasDerivAt_id s).const_mul γ
    have hexp : HasDerivAt (fun u : ℝ => Real.exp (γ * u)) (Real.exp (γ * s) * γ) s := hlin.exp
    have hmul := hexp.mul (hKderiv s hs)
    convert hmul using 1
    simp only [clrDrift, γ]
    field_simp [hr.ne']
    ring
  have hcont : ContinuousOn h (Set.Icc 0 T) := by
    intro s hs
    exact (hhderiv s hs).continuousAt.continuousWithinAt
  have hmono : MonotoneOn h (Set.Icc 0 T) := by
    apply monotoneOn_of_deriv_nonneg (convex_Icc 0 T) hcont
    · exact fun s hs => (hhderiv s (interior_subset hs)).differentiableAt.differentiableWithinAt
    · intro s hs
      have hmem := interior_subset hs
      rw [(hhderiv s hmem).deriv]
      have hR0_pos : 0 < R0 (K s) := R0_pos_of_pos (K s) (hKpos s hmem)
      have hR0_lt : R0 (K s) < K s / 2 := R0_lt_half (hKpos s hmem)
      have hcos_ge : -1 ≤ Real.cos (φ s) := Real.neg_one_le_cos (φ s)
      have hterm : -R0 (K s) ≤ Real.cos (φ s) * R0 (K s) := by nlinarith
      have hpos_inner : 0 ≤ K s / 2 + Real.cos (φ s) * R0 (K s) := by linarith
      exact mul_nonneg (Real.exp_pos _).le (mul_nonneg hηK.le hpos_inner)
  intro t ht
  have hle : h 0 ≤ h t := hmono ⟨le_refl 0, hT⟩ ht ht.1
  have hh0 : h 0 = K 0 := by simp [h]
  have hmul := mul_le_mul_of_nonneg_right (by linarith : K 0 ≤ Real.exp (γ * t) * K t)
      (Real.exp_pos (-(γ * t))).le
  have hcancel : Real.exp (γ * t) * K t * Real.exp (-(γ * t)) = K t := by
    calc Real.exp (γ * t) * K t * Real.exp (-(γ * t))
        = (Real.exp (γ * t) * Real.exp (-(γ * t))) * K t := by ring
      _ = Real.exp (γ * t + -(γ * t)) * K t := by rw [← Real.exp_add]
      _ = K t := by simp
  have hneg : -(γ * t) = -(η_K * (1 / 2 + 2 / r)) * t := by simp only [γ]; ring
  rw [hcancel, hneg] at hmul
  exact hmul

/-- Theorem 4: Exact `O(1)` (system-size independent) self-pruning survival separatrix for the
coupled two-domain mean-field ODE `φ' = -2 η_θ d_eff K sin φ`, `K' = clrDrift η_K r (cos φ) K`.
Whenever `π/2 < φ(0) < π` and `d_eff < (η_K / η_θ) * (φ(0) - π/2) / (r * K(0))`, the phase gap
never reaches `π/2` on `[0, T]` and `K(t) ≤ K(0) * exp(-(2 η_K / r) t)` decays exponentially. -/
theorem collective_two_domain_self_pruning_survival_theorem
    {η_K η_θ r d_eff T : ℝ}
    (hηK : 0 < η_K) (hηθ : 0 < η_θ) (hr : 0 < r) (hd : 0 < d_eff) (hT : 0 ≤ T)
    (φ K : ℝ → ℝ)
    (hKpos : ∀ s ∈ Set.Icc 0 T, 0 < K s)
    (hφ0_lo : Real.pi / 2 < φ 0) (hφ0_hi : φ 0 < Real.pi)
    (hφ_deriv : ∀ s ∈ Set.Icc 0 T, HasDerivAt φ (-2 * η_θ * d_eff * K s * Real.sin (φ s)) s)
    (hK_deriv : ∀ s ∈ Set.Icc 0 T, HasDerivAt K (clrDrift η_K r (Real.cos (φ s)) (K s)) s)
    (h_thresh : d_eff < (η_K / η_θ) * (φ 0 - Real.pi / 2) / (r * K 0)) :
    ∀ t ∈ Set.Icc 0 T,
      Real.pi / 2 < φ t ∧
      φ t ≤ φ 0 ∧
      K t ≤ K 0 * Real.exp (-(2 * η_K / r) * t) := by
  have hK0_pos : 0 < K 0 := hKpos 0 ⟨le_refl 0, hT⟩
  have hφ_cont : ContinuousOn φ (Set.Icc 0 T) := fun s hs => (hφ_deriv s hs).continuousAt.continuousWithinAt
  -- Step 1: Prove the closed exit set E = {s ∈ [0, T] | φ s ≤ π/2 ∨ π ≤ φ s} is empty.
  let E : Set ℝ := {s ∈ Set.Icc 0 T | φ s ≤ Real.pi / 2 ∨ Real.pi ≤ φ s}
  have hE_empty : E = ∅ := by
    by_contra hne
    have hE_nonempty : E.Nonempty := Set.nonempty_iff_ne_empty.mpr hne
    have hE_bdd : BddBelow E := ⟨0, fun s hs => hs.1.1⟩
    have hE_closed : IsClosed E := by
      have h1 : IsClosed (Set.Icc (0 : ℝ) T) := isClosed_Icc
      have h2 : IsClosed ((Set.Iic (Real.pi / 2)) ∪ (Set.Ici Real.pi)) := isClosed_Iic.union isClosed_Ici
      have hEq : E = Set.Icc 0 T ∩ φ ⁻¹' (Set.Iic (Real.pi / 2) ∪ Set.Ici Real.pi) := by
        ext s; simp only [E, Set.mem_setOf_eq, Set.mem_inter_iff, Set.mem_preimage, Set.mem_union,
          Set.mem_Iic, Set.mem_Ici]
      rw [hEq]
      exact hφ_cont.preimage_isClosed_of_isClosed h1 h2
    set t_hit : ℝ := sInf E
    have ht_mem : t_hit ∈ E := hE_closed.csInf_mem hE_nonempty hE_bdd
    have ht_Icc : t_hit ∈ Set.Icc 0 T := ht_mem.1
    have ht_pos : 0 < t_hit := by
      rcases lt_or_eq_of_le ht_Icc.1 with hlt | heq
      · exact hlt
      · exfalso
        have h0_mem : (0 : ℝ) ∈ E := by rwa [heq]
        rcases h0_mem.2 with hle | hge <;> linarith
    -- For all s in [0, t_hit), s ∉ E so π/2 < φ s < π; by continuity π/2 ≤ φ s ≤ π on [0, t_hit].
    have hsub_Icc : Set.Icc 0 t_hit ⊆ Set.Icc 0 T := fun s hs => ⟨hs.1, le_trans hs.2 ht_Icc.2⟩
    have hband_lt : ∀ s ∈ Set.Ico 0 t_hit, Real.pi / 2 < φ s ∧ φ s < Real.pi := by
      intro s hs
      have hnot : s ∉ E := fun hmem => not_le.mpr hs.2 (csInf_le hE_bdd hmem)
      have hsT : s ∈ Set.Icc 0 T := hsub_Icc ⟨hs.1, hs.2.le⟩
      by_contra hbad
      push Not at hbad
      apply hnot
      refine ⟨hsT, ?_⟩
      by_cases hlo : φ s ≤ Real.pi / 2
      · exact Or.inl hlo
      · exact Or.inr (hbad (not_le.mp hlo))
    have hband : ∀ s ∈ Set.Icc 0 t_hit, Real.pi / 2 ≤ φ s ∧ φ s ≤ Real.pi := by
      intro s hs
      rcases lt_or_eq_of_le hs.2 with hlt | rfl
      · have h := hband_lt s ⟨hs.1, hlt⟩
        exact ⟨h.1.le, h.2.le⟩
      · -- s = t_hit: limit from the left using continuity of φ
        have hcont_at : ContinuousWithinAt φ (Set.Ico 0 t_hit) t_hit :=
          (hφ_deriv t_hit ht_Icc).continuousAt.continuousWithinAt
        have hnhds_ne : (nhdsWithin t_hit (Set.Ico 0 t_hit)).NeBot := by
          rw [← mem_closure_iff_nhdsWithin_neBot, closure_Ico ht_pos.ne]
          exact ⟨ht_pos.le, le_refl t_hit⟩
        have hlo_lim : Real.pi / 2 ≤ φ t_hit :=
          ge_of_tendsto hcont_at (Filter.eventually_of_mem self_mem_nhdsWithin fun u hu => (hband_lt u hu).1.le)
        have hhi_lim : φ t_hit ≤ Real.pi :=
          le_of_tendsto hcont_at (Filter.eventually_of_mem self_mem_nhdsWithin fun u hu => (hband_lt u hu).2.le)
        exact ⟨hlo_lim, hhi_lim⟩
    -- On [0, t_hit], sin(φ s) ≥ 0 so φ is antitone -> φ t_hit ≤ φ 0 < π, forcing φ t_hit ≤ π/2!
    have hφ_anti : AntitoneOn φ (Set.Icc 0 t_hit) := by
      apply antitoneOn_of_deriv_nonpos (convex_Icc 0 t_hit) (hφ_cont.mono hsub_Icc)
      · exact fun s hs => (hφ_deriv s (hsub_Icc (interior_subset hs))).differentiableAt.differentiableWithinAt
      · intro s hs
        have hmem := interior_subset hs
        rw [(hφ_deriv s (hsub_Icc hmem)).deriv]
        have hb := hband s hmem
        have hsin : 0 ≤ Real.sin (φ s) := Real.sin_nonneg_of_nonneg_of_le_pi (by linarith [Real.pi_pos]) hb.2
        have hKsp : 0 < K s := hKpos s (hsub_Icc hmem)
        have hcoef : 0 ≤ 2 * η_θ * d_eff * K s * Real.sin (φ s) := by positivity
        linarith
    have hφ_hit_le_0 : φ t_hit ≤ φ 0 := hφ_anti ⟨le_refl 0, ht_pos.le⟩ ⟨ht_pos.le, le_refl t_hit⟩ ht_pos.le
    have hφ_hit_le_half : φ t_hit ≤ Real.pi / 2 := by
      rcases ht_mem.2 with hlo | hhi
      · exact hlo
      · linarith
    -- On [0, t_hit], cos(φ s) ≤ 0, so by Theorem 2 K s ≤ K 0 * exp(-(2 η_K / r) s).
    have hcos_nonpos : ∀ s ∈ Set.Icc 0 t_hit, Real.cos (φ s) ≤ 0 := by
      intro s hs
      have hb := hband s hs
      exact Real.cos_nonpos_of_pi_div_two_le_of_le hb.1 (by linarith [Real.pi_pos])
    have hK_dec := obtuse_clr_strict_exponential_decay hηK hr ht_pos.le K φ
        (fun s hs => hKpos s (hsub_Icc hs))
        (fun s hs => hK_deriv s (hsub_Icc hs))
        hcos_nonpos
    -- Auxiliary function Ψ(s) = φ s - (η_θ / η_K) * r * d_eff * K 0 * exp(-(2 η_K / r) s) is monotone!
    let A : ℝ := (η_θ / η_K) * r * d_eff * K 0
    let γ : ℝ := 2 * η_K / r
    let Ψ : ℝ → ℝ := fun s => φ s - A * Real.exp (-γ * s)
    have hΨ_deriv : ∀ s ∈ Set.Icc 0 t_hit,
        HasDerivAt Ψ (-2 * η_θ * d_eff * K s * Real.sin (φ s) +
          2 * η_θ * d_eff * K 0 * Real.exp (-γ * s)) s := by
      intro s hs
      have hlin : HasDerivAt (fun u : ℝ => -γ * u) (-γ) s := by
        simpa using (hasDerivAt_id s).const_mul (-γ)
      have hexp : HasDerivAt (fun u : ℝ => A * Real.exp (-γ * u))
          (A * (Real.exp (-γ * s) * (-γ))) s := hlin.exp.const_mul A
      have hsub := (hφ_deriv s (hsub_Icc hs)).sub hexp
      convert hsub using 1
      simp only [A, γ]
      field_simp [hηK.ne', hr.ne']
      ring
    have hΨ_mono : MonotoneOn Ψ (Set.Icc 0 t_hit) := by
      apply monotoneOn_of_deriv_nonneg (convex_Icc 0 t_hit)
      · exact fun s hs => (hΨ_deriv s hs).continuousAt.continuousWithinAt
      · exact fun s hs => (hΨ_deriv s (interior_subset hs)).differentiableAt.differentiableWithinAt
      · intro s hs
        have hmem := interior_subset hs
        rw [(hΨ_deriv s hmem).deriv]
        have hKs_le : K s ≤ K 0 * Real.exp (-γ * s) := hK_dec s hmem
        have hsin_le : Real.sin (φ s) ≤ 1 := Real.sin_le_one (φ s)
        have hKsp : 0 < K s := hKpos s (hsub_Icc hmem)
        have h1 : K s * Real.sin (φ s) ≤ K s := by nlinarith
        have h2 : K s * Real.sin (φ s) ≤ K 0 * Real.exp (-γ * s) := le_trans h1 hKs_le
        have hc : 0 < 2 * η_θ * d_eff := by positivity
        nlinarith
    have hΨ_le : Ψ 0 ≤ Ψ t_hit := hΨ_mono ⟨le_refl 0, ht_pos.le⟩ ⟨ht_pos.le, le_refl t_hit⟩ ht_pos.le
    have hΨ0 : Ψ 0 = φ 0 - A := by simp [Ψ]
    have hA_lt : A < φ 0 - Real.pi / 2 := by
      have hmul := mul_lt_mul_of_pos_right h_thresh (mul_pos hr hK0_pos)
      have hmul2 := mul_lt_mul_of_pos_left hmul (div_pos hηθ hηK)
      have hL : (η_θ / η_K) * (d_eff * (r * K 0)) = A := by simp only [A]; ring
      have hR : (η_θ / η_K) * (((η_K / η_θ) * (φ 0 - Real.pi / 2) / (r * K 0)) * (r * K 0)) =
          φ 0 - Real.pi / 2 := by
        field_simp [hηK.ne', hηθ.ne', hr.ne', hK0_pos.ne']
      linarith
    have hA_pos : 0 < A := by simp only [A]; positivity
    have hexp_pos : 0 < Real.exp (-γ * t_hit) := Real.exp_pos _
    have hAexp_pos : 0 < A * Real.exp (-γ * t_hit) := mul_pos hA_pos hexp_pos
    have hφ_gt : Real.pi / 2 < φ t_hit := by
      simp only [Ψ] at hΨ_le
      linarith
    linarith
  -- Step 2: E = ∅ implies π/2 < φ s < π on all of [0, T]; deduce monotonicity and Theorem 2!
  have hband_all : ∀ s ∈ Set.Icc 0 T, Real.pi / 2 < φ s ∧ φ s < Real.pi := by
    intro s hs
    have hnot : s ∉ E := by rw [hE_empty]; simp
    by_contra hbad
    push Not at hbad
    apply hnot
    refine ⟨hs, ?_⟩
    by_cases hlo : φ s ≤ Real.pi / 2
    · exact Or.inl hlo
    · exact Or.inr (hbad (not_le.mp hlo))
  have hφ_anti_all : AntitoneOn φ (Set.Icc 0 T) := by
    apply antitoneOn_of_deriv_nonpos (convex_Icc 0 T) hφ_cont
    · exact fun s hs => (hφ_deriv s (interior_subset hs)).differentiableAt.differentiableWithinAt
    · intro s hs
      have hmem := interior_subset hs
      rw [(hφ_deriv s hmem).deriv]
      have hb := hband_all s hmem
      have hsin : 0 ≤ Real.sin (φ s) := Real.sin_nonneg_of_nonneg_of_le_pi (by linarith [Real.pi_pos]) hb.2.le
      have hKsp : 0 < K s := hKpos s hmem
      have hcoef : 0 ≤ 2 * η_θ * d_eff * K s * Real.sin (φ s) := by positivity
      linarith
  have hcos_all : ∀ s ∈ Set.Icc 0 T, Real.cos (φ s) ≤ 0 := by
    intro s hs
    have hb := hband_all s hs
    exact Real.cos_nonpos_of_pi_div_two_le_of_le hb.1.le (by linarith [Real.pi_pos])
  have hK_all := obtuse_clr_strict_exponential_decay hηK hr hT K φ hKpos hK_deriv hcos_all
  intro t ht
  exact ⟨(hband_all t ht).1, hφ_anti_all ⟨le_refl 0, hT⟩ ht ht.1, hK_all t ht⟩

/-- Helper lemma: on `[a, b] ⊆ (0, π)`, `min (sin a) (sin b) ≤ sin x` for every `x ∈ [a, b]`. -/
private lemma min_sin_le_sin_of_Icc {a b x : ℝ}
    (ha0 : 0 ≤ a) (hbpi : b ≤ Real.pi) (hax : a ≤ x) (hxb : x ≤ b) :
    min (Real.sin a) (Real.sin b) ≤ Real.sin x := by
  by_cases hx : x ≤ Real.pi / 2
  · have ha_mem : a ∈ Set.Icc (-(Real.pi / 2)) (Real.pi / 2) := ⟨by linarith [Real.pi_pos], le_trans hax hx⟩
    have hx_mem : x ∈ Set.Icc (-(Real.pi / 2)) (Real.pi / 2) := ⟨by linarith [Real.pi_pos], hx⟩
    exact le_trans (min_le_left _ _) (Real.strictMonoOn_sin.monotoneOn ha_mem hx_mem hax)
  · push Not at hx
    have hx_mem : x ∈ Set.Icc (Real.pi / 2) (Real.pi + Real.pi / 2) :=
      ⟨hx.le, by linarith [Real.pi_pos]⟩
    have hb_mem : b ∈ Set.Icc (Real.pi / 2) (Real.pi + Real.pi / 2) :=
      ⟨le_trans hx.le hxb, by linarith [Real.pi_pos]⟩
    have hcos_eq : ∀ u : ℝ, Real.sin u = Real.cos (u - Real.pi / 2) := fun u => by
      rw [Real.cos_sub_pi_div_two]
    have hanti : Real.sin b ≤ Real.sin x := by
      rw [hcos_eq b, hcos_eq x]
      have hx' : x - Real.pi / 2 ∈ Set.Icc 0 Real.pi := ⟨by linarith, by linarith⟩
      have hb' : b - Real.pi / 2 ∈ Set.Icc 0 Real.pi := ⟨by linarith, by linarith⟩
      exact Real.strictAntiOn_cos.antitoneOn hx' hb' (by linarith)
    exact le_trans (min_le_right _ _) hanti

/-- Theorem 5: Exact `O(η_K / η_θ)` opposite-world merger upper bound for the coupled two-domain
mean-field ODE. Whenever `0 < φ_crit < φ(0) < π` and `d_eff` exceeds the explicit timescale
threshold, the phase gap drops strictly below `φ_crit` at some `t₁ ∈ [0, t_*]` while cross-domain
couplings are still at least `K(0) / 2`. -/
theorem collective_two_domain_opposite_world_merger_theorem
    {η_K η_θ r d_eff φ_crit : ℝ}
    (hηK : 0 < η_K) (hηθ : 0 < η_θ) (hr : 0 < r) (hd : 0 < d_eff)
    (hcrit_pos : 0 < φ_crit)
    (φ K : ℝ → ℝ)
    (hφ0_gt : φ_crit < φ 0) (hφ0_lt : φ 0 < Real.pi)
    (t_star : ℝ) (ht_star : t_star = Real.log 2 / (η_K * (1 / 2 + 2 / r)))
    (hKpos : ∀ s ∈ Set.Icc 0 t_star, 0 < K s)
    (hφ_deriv : ∀ s ∈ Set.Icc 0 t_star, HasDerivAt φ (-2 * η_θ * d_eff * K s * Real.sin (φ s)) s)
    (hK_deriv : ∀ s ∈ Set.Icc 0 t_star, HasDerivAt K (clrDrift η_K r (Real.cos (φ s)) (K s)) s)
    (h_above : (φ 0 - φ_crit) / (η_θ * K 0 * min (Real.sin φ_crit) (Real.sin (φ 0)) * t_star) < d_eff) :
    ∃ t₁ ∈ Set.Icc 0 t_star, φ t₁ < φ_crit ∧ K 0 / 2 ≤ K t₁ := by
  set γ_max : ℝ := η_K * (1 / 2 + 2 / r)
  have hγ_pos : 0 < γ_max := by positivity
  have hlog2_pos : 0 < Real.log 2 := Real.log_pos (by norm_num)
  have ht_pos : 0 < t_star := by rw [ht_star]; exact div_pos hlog2_pos hγ_pos
  have hK0_pos : 0 < K 0 := hKpos 0 ⟨le_refl 0, ht_pos.le⟩
  have hK_floor := universal_clr_decay_rate_floor hηK hr ht_pos.le K φ hKpos hK_deriv
  have hK_half : ∀ s ∈ Set.Icc 0 t_star, K 0 / 2 ≤ K s := by
    intro s hs
    have h1 := hK_floor s hs
    have hexp_ge : Real.exp (-γ_max * t_star) ≤ Real.exp (-γ_max * s) :=
      Real.exp_le_exp.mpr (by nlinarith [hs.2])
    have hexp_half : Real.exp (-γ_max * t_star) = 1 / 2 := by
      have harg : -γ_max * t_star = -(Real.log 2) := by
        rw [ht_star]; field_simp [hγ_pos.ne']
      rw [harg, Real.exp_neg, Real.exp_log (by norm_num : (0 : ℝ) < 2), one_div]
    calc K 0 / 2 = K 0 * (1 / 2) := by ring
      _ = K 0 * Real.exp (-γ_max * t_star) := by rw [hexp_half]
      _ ≤ K 0 * Real.exp (-γ_max * s) := mul_le_mul_of_nonneg_left hexp_ge hK0_pos.le
      _ ≤ K s := h1
  -- Show by contradiction that φ cannot stay ≥ φ_crit on all of [0, t_star].
  by_contra hno
  push Not at hno
  have hge_all : ∀ s ∈ Set.Icc 0 t_star, φ_crit ≤ φ s := by
    intro s hs
    by_contra hlt
    push Not at hlt
    exact not_le.mpr (lt_of_lt_of_le (hno s hs hlt) (hK_half s hs)) (le_refl _)
  -- First show φ s < π on [0, t_star] (closed exit set {s ∈ [0, t_star] | π ≤ φ s} is empty).
  have hφ_cont : ContinuousOn φ (Set.Icc 0 t_star) := fun s hs => (hφ_deriv s hs).continuousAt.continuousWithinAt
  let U : Set ℝ := {s ∈ Set.Icc 0 t_star | Real.pi ≤ φ s}
  have hU_empty : U = ∅ := by
    by_contra hne
    have hU_ne : U.Nonempty := Set.nonempty_iff_ne_empty.mpr hne
    have hU_bdd : BddBelow U := ⟨0, fun s hs => hs.1.1⟩
    have hU_closed : IsClosed U := by
      have hEq : U = Set.Icc 0 t_star ∩ φ ⁻¹' Set.Ici Real.pi := by ext s; simp [U]
      rw [hEq]
      exact hφ_cont.preimage_isClosed_of_isClosed isClosed_Icc isClosed_Ici
    set t_u : ℝ := sInf U
    have htu_mem : t_u ∈ U := hU_closed.csInf_mem hU_ne hU_bdd
    have htu_Icc : t_u ∈ Set.Icc 0 t_star := htu_mem.1
    have htu_pos : 0 < t_u := by
      rcases lt_or_eq_of_le htu_Icc.1 with hlt | heq
      · exact hlt
      · exfalso
        have h0 : (0 : ℝ) ∈ U := by rwa [heq]
        linarith [h0.2]
    have hsub : Set.Icc 0 t_u ⊆ Set.Icc 0 t_star := fun s hs => ⟨hs.1, le_trans hs.2 htu_Icc.2⟩
    have hle_pi : ∀ s ∈ Set.Icc 0 t_u, φ s ≤ Real.pi := by
      intro s hs
      rcases lt_or_eq_of_le hs.2 with hlt | rfl
      · have hnot : s ∉ U := fun hm => not_le.mpr hlt (csInf_le hU_bdd hm)
        by_contra hgt
        push Not at hgt
        exact hnot ⟨hsub hs, hgt.le⟩
      · have hcont_at : ContinuousWithinAt φ (Set.Ico 0 t_u) t_u :=
          (hφ_deriv t_u htu_Icc).continuousAt.continuousWithinAt
        have hne_f : (nhdsWithin t_u (Set.Ico 0 t_u)).NeBot := by
          rw [← mem_closure_iff_nhdsWithin_neBot, closure_Ico htu_pos.ne]
          exact ⟨htu_pos.le, le_refl t_u⟩
        exact le_of_tendsto hcont_at (Filter.eventually_of_mem self_mem_nhdsWithin fun v hv => by
          have hnot : v ∉ U := fun hm => not_le.mpr hv.2 (csInf_le hU_bdd hm)
          by_contra hgt; push Not at hgt; exact hnot ⟨hsub ⟨hv.1, hv.2.le⟩, hgt.le⟩)
    have hanti_u : AntitoneOn φ (Set.Icc 0 t_u) := by
      apply antitoneOn_of_deriv_nonpos (convex_Icc 0 t_u) (hφ_cont.mono hsub)
      · exact fun s hs => (hφ_deriv s (hsub (interior_subset hs))).differentiableAt.differentiableWithinAt
      · intro s hs
        have hm := interior_subset hs
        rw [(hφ_deriv s (hsub hm)).deriv]
        have hsin : 0 ≤ Real.sin (φ s) :=
          Real.sin_nonneg_of_nonneg_of_le_pi (le_trans hcrit_pos.le (hge_all s (hsub hm))) (hle_pi s hm)
        have hKs : 0 < K s := hKpos s (hsub hm)
        have hcoef : 0 ≤ 2 * η_θ * d_eff * K s * Real.sin (φ s) := by positivity
        linarith
    have hle0 : φ t_u ≤ φ 0 := hanti_u ⟨le_refl 0, htu_pos.le⟩ ⟨htu_pos.le, le_refl t_u⟩ htu_pos.le
    linarith [htu_mem.2]
  have hlt_pi : ∀ s ∈ Set.Icc 0 t_star, φ s < Real.pi := by
    intro s hs
    have hnot : s ∉ U := by rw [hU_empty]; simp
    by_contra hge; push Not at hge; exact hnot ⟨hs, hge⟩
  have hanti_all : AntitoneOn φ (Set.Icc 0 t_star) := by
    apply antitoneOn_of_deriv_nonpos (convex_Icc 0 t_star) hφ_cont
    · exact fun s hs => (hφ_deriv s (interior_subset hs)).differentiableAt.differentiableWithinAt
    · intro s hs
      have hm := interior_subset hs
      rw [(hφ_deriv s hm).deriv]
      have hsin : 0 ≤ Real.sin (φ s) :=
        Real.sin_nonneg_of_nonneg_of_le_pi (le_trans hcrit_pos.le (hge_all s hm)) (hlt_pi s hm).le
      have hKs : 0 < K s := hKpos s hm
      have hcoef : 0 ≤ 2 * η_θ * d_eff * K s * Real.sin (φ s) := by positivity
      linarith
  set s_min : ℝ := min (Real.sin φ_crit) (Real.sin (φ 0))
  have hs_min_pos : 0 < s_min :=
    lt_min (Real.sin_pos_of_pos_of_lt_pi hcrit_pos (lt_trans hφ0_gt hφ0_lt))
      (Real.sin_pos_of_pos_of_lt_pi (lt_trans hcrit_pos hφ0_gt) hφ0_lt)
  -- Auxiliary function Φ(s) = φ s + η_θ * d_eff * K 0 * s_min * s is antitone on [0, t_star].
  let c_lin : ℝ := η_θ * d_eff * K 0 * s_min
  let Φ : ℝ → ℝ := fun s => φ s + c_lin * s
  have hΦ_deriv : ∀ s ∈ Set.Icc 0 t_star,
      HasDerivAt Φ (-2 * η_θ * d_eff * K s * Real.sin (φ s) + c_lin) s := by
    intro s hs
    have hlin : HasDerivAt (fun u : ℝ => c_lin * u) c_lin s := by
      simpa using (hasDerivAt_id s).const_mul c_lin
    exact (hφ_deriv s hs).add hlin
  have hΦ_anti : AntitoneOn Φ (Set.Icc 0 t_star) := by
    apply antitoneOn_of_deriv_nonpos (convex_Icc 0 t_star)
    · exact fun s hs => (hΦ_deriv s hs).continuousAt.continuousWithinAt
    · exact fun s hs => (hΦ_deriv s (interior_subset hs)).differentiableAt.differentiableWithinAt
    · intro s hs
      have hm := interior_subset hs
      rw [(hΦ_deriv s hm).deriv]
      have hφ_le0 : φ s ≤ φ 0 := hanti_all ⟨le_refl 0, ht_pos.le⟩ hm hm.1
      have hsin_ge : s_min ≤ Real.sin (φ s) :=
        min_sin_le_sin_of_Icc hcrit_pos.le hφ0_lt.le (hge_all s hm) hφ_le0
      have hK_ge : K 0 / 2 ≤ K s := hK_half s hm
      have hprod : (K 0 / 2) * s_min ≤ K s * Real.sin (φ s) :=
        mul_le_mul hK_ge hsin_ge hs_min_pos.le (hKpos s hm).le
      have hc : 0 < 2 * η_θ * d_eff := by positivity
      simp only [c_lin]
      nlinarith
  have hΦ_le : Φ t_star ≤ Φ 0 := hΦ_anti ⟨le_refl 0, ht_pos.le⟩ ⟨ht_pos.le, le_refl t_star⟩ ht_pos.le
  have hden_pos : 0 < η_θ * K 0 * s_min * t_star := by positivity
  have hdrop : φ 0 - φ_crit < c_lin * t_star := by
    have hmul := (div_lt_iff₀ hden_pos).mp h_above
    have heq : d_eff * (η_θ * K 0 * s_min * t_star) = c_lin * t_star := by simp only [c_lin]; ring
    linarith
  have hφ_end_lt : φ t_star < φ_crit := by
    simp only [Φ] at hΦ_le
    linarith
  exact not_le.mpr hφ_end_lt (hge_all t_star ⟨ht_pos.le, le_refl t_star⟩)

/-- Helper lemma: `cosh x ≤ exp (x^2 / 2)` for `x ≥ 0`. -/
private lemma cosh_le_exp_half_sq {x : ℝ} (hx : 0 ≤ x) :
    Real.cosh x ≤ Real.exp (x ^ 2 / 2) := by
  have h_aux : ∀ t : ℝ, 0 ≤ t → 0 ≤ t * Real.cosh t - Real.sinh t := by
    intro t ht
    let h : ℝ → ℝ := fun s => s * Real.cosh s - Real.sinh s
    have hderiv : ∀ s ∈ Set.Icc (0 : ℝ) t, HasDerivAt h (s * Real.sinh s) s := by
      intro s _
      have h1 : HasDerivAt (fun u => u * Real.cosh u) (1 * Real.cosh s + s * Real.sinh s) s :=
        (hasDerivAt_id s).mul (Real.hasDerivAt_cosh s)
      convert h1.sub (Real.hasDerivAt_sinh s) using 1
      ring
    have hmono : MonotoneOn h (Set.Icc 0 t) := by
      apply monotoneOn_of_deriv_nonneg (convex_Icc 0 t)
      · exact (continuous_id.mul Real.continuous_cosh |>.sub Real.continuous_sinh).continuousOn
      · exact fun s hs => (hderiv s (interior_subset hs)).differentiableAt.differentiableWithinAt
      · intro s hs
        have hm := interior_subset hs
        rw [(hderiv s hm).deriv]
        have hsinh : 0 ≤ Real.sinh s := by
          rw [Real.sinh_eq]
          have h1 : Real.exp (-s) ≤ Real.exp s := Real.exp_le_exp.mpr (by linarith [hm.1])
          linarith
        exact mul_nonneg hm.1 hsinh
    have h0 : h 0 = 0 := by simp [h]
    have hle := hmono ⟨le_refl 0, ht⟩ ⟨ht, le_refl t⟩ ht
    linarith
  let g : ℝ → ℝ := fun s => Real.exp (-(s ^ 2 / 2)) * Real.cosh s
  have hgderiv : ∀ s ∈ Set.Icc (0 : ℝ) x,
      HasDerivAt g (Real.exp (-(s ^ 2 / 2)) * (Real.sinh s - s * Real.cosh s)) s := by
    intro s _
    have hpow : HasDerivAt (fun u => -(u ^ 2 / 2)) (-s) s := by
      have hp : HasDerivAt (fun u : ℝ => u ^ 2) (2 * s ^ (2 - 1)) s := hasDerivAt_pow 2 s
      convert (hp.div_const 2).neg using 1
      ring
    convert hpow.exp.mul (Real.hasDerivAt_cosh s) using 1
    ring
  have hanti : AntitoneOn g (Set.Icc 0 x) := by
    apply antitoneOn_of_deriv_nonpos (convex_Icc 0 x)
    · exact ((Real.continuous_exp.comp ((continuous_pow 2).div_const 2 |>.neg)).mul
        Real.continuous_cosh).continuousOn
    · exact fun s hs => (hgderiv s (interior_subset hs)).differentiableAt.differentiableWithinAt
    · intro s hs
      have hm := interior_subset hs
      rw [(hgderiv s hm).deriv]
      exact mul_nonpos_of_nonneg_of_nonpos (Real.exp_pos _).le (by linarith [h_aux s hm.1])
  have hg0 : g 0 = 1 := by simp [g]
  have hgx_le : g x ≤ 1 := by
    have h := hanti ⟨le_refl 0, hx⟩ ⟨hx, le_refl x⟩ hx
    linarith
  have hmul := mul_le_mul_of_nonneg_left hgx_le (Real.exp_pos (x ^ 2 / 2)).le
  have hsimp : Real.exp (x ^ 2 / 2) * g x = Real.cosh x := by
    dsimp only [g]
    rw [← mul_assoc, ← Real.exp_add, add_neg_cancel, Real.exp_zero, one_mul]
  linarith

/-- Theorem 6: Quadratic `Ω(L²)` shortcut-tolerance separation between the `O(1)` living
self-pruning threshold `d_living` (Theorem 4) and the `O(1/L²)` frozen cloaking shortcut density
`α_frozen(L) = 1 - 1 / cosh(u / L)`. -/
theorem living_O1_vs_frozen_inv_L2_tolerance_separation
    {η_K η_θ r K_0 φ_0 u : ℝ} {L : ℕ}
    (hηK : 0 < η_K) (hηθ : 0 < η_θ) (hr : 0 < r) (hK0 : 0 < K_0)
    (hφ0 : Real.pi / 2 < φ_0) (hu : 0 < u) (hL : 1 ≤ L) :
    let d_living := (η_K / η_θ) * (φ_0 - Real.pi / 2) / (r * K_0)
    let α_frozen := 1 - 1 / Real.cosh (u / (L : ℝ))
    0 < d_living ∧
    0 < α_frozen ∧
    α_frozen ≤ u ^ 2 / (2 * (L : ℝ) ^ 2) ∧
    (2 * d_living / u ^ 2) * (L : ℝ) ^ 2 ≤ d_living / α_frozen := by
  intro d_living α_frozen
  have hL_pos : (0 : ℝ) < (L : ℝ) := by exact_mod_cast (by omega : 0 < L)
  have hd_pos : 0 < d_living := by
    dsimp only [d_living]
    have hdiff : 0 < φ_0 - Real.pi / 2 := sub_pos.mpr hφ0
    positivity
  set x : ℝ := u / (L : ℝ)
  have hx_pos : 0 < x := div_pos hu hL_pos
  have hcosh_gt1 : 1 < Real.cosh x := by
    have hex_gt1 : 1 < Real.exp x := Real.one_lt_exp_iff.mpr hx_pos
    have hprod : Real.exp x * Real.exp (-x) = 1 := by rw [← Real.exp_add, add_neg_cancel, Real.exp_zero]
    have hsq : 0 < (Real.exp x - 1) ^ 2 := sq_pos_of_pos (sub_pos.mpr hex_gt1)
    have hexp_pos : 0 < Real.exp x := Real.exp_pos x
    rw [Real.cosh_eq]
    have h1 : 2 < Real.exp x + Real.exp (-x) := by
      have hmul : Real.exp x * (Real.exp x + Real.exp (-x) - 2) = (Real.exp x - 1) ^ 2 := by nlinarith [hprod]
      nlinarith
    linarith
  have hα_pos : 0 < α_frozen := by
    dsimp only [α_frozen]
    have hlt1 : 1 / Real.cosh x < 1 := (div_lt_one (by linarith)).mpr hcosh_gt1
    linarith
  have hα_le : α_frozen ≤ u ^ 2 / (2 * (L : ℝ) ^ 2) := by
    have hcosh_le := cosh_le_exp_half_sq hx_pos.le
    have hinv_ge : Real.exp (-(x ^ 2 / 2)) ≤ 1 / Real.cosh x := by
      rw [Real.exp_neg, one_div]
      exact inv_anti₀ (by linarith) hcosh_le
    have hexp_lin : 1 - x ^ 2 / 2 ≤ Real.exp (-(x ^ 2 / 2)) := by
      have h := Real.add_one_le_exp (-(x ^ 2 / 2))
      linarith
    have h1 : α_frozen ≤ x ^ 2 / 2 := by dsimp only [α_frozen]; linarith
    have h2 : x ^ 2 / 2 = u ^ 2 / (2 * (L : ℝ) ^ 2) := by dsimp only [x]; ring
    linarith
  have hratio : (2 * d_living / u ^ 2) * (L : ℝ) ^ 2 ≤ d_living / α_frozen := by
    have hbound_pos : 0 < u ^ 2 / (2 * (L : ℝ) ^ 2) := by positivity
    have h1 : d_living / (u ^ 2 / (2 * (L : ℝ) ^ 2)) ≤ d_living / α_frozen :=
      div_le_div_of_nonneg_left hd_pos.le hα_pos hα_le
    have h2 : (2 * d_living / u ^ 2) * (L : ℝ) ^ 2 = d_living / (u ^ 2 / (2 * (L : ℝ) ^ 2)) := by
      field_simp [hu.ne', hL_pos.ne']
    linarith
  exact ⟨hd_pos, hα_pos, hα_le, hratio⟩

/-- Theorem 7: At `r_eff = 5`, `cos(9 / 20) > 4 / 5` (`0.45 rad`), so any subcritical decoy with
`|Δφ| ≤ 9 / 20` is strictly supercritical, possesses a unique positive resting equilibrium `K* > 0`,
and exhibits strictly positive healing drift `clrDrift η 5 (cos Δφ) K > 0` for every `0 < K < K*`. -/
theorem subcritical_decoy_healing_at_r5
    {η Δφ : ℝ} (hη : 0 < η) (hΔφ : |Δφ| ≤ (9 : ℝ) / 20) :
    (4 : ℝ) / 5 < Real.cos Δφ ∧
    (∃! Kstar : ℝ, 0 < Kstar ∧ clrDrift η 5 (Real.cos Δφ) Kstar = 0) ∧
    (∀ Kstar : ℝ, 0 < Kstar → clrDrift η 5 (Real.cos Δφ) Kstar = 0 →
      ∀ K : ℝ, 0 < K → K < Kstar → 0 < clrDrift η 5 (Real.cos Δφ) K) := by
  have h9_abs : |(9 : ℝ) / 20| ≤ 1 := by norm_num
  have hcos9_bound := Real.cos_bound h9_abs
  have hcos9_gt : (4 : ℝ) / 5 < Real.cos ((9 : ℝ) / 20) := by
    have hlo : -(|(9 : ℝ) / 20| ^ 4 * (5 / 96)) ≤
        Real.cos ((9 : ℝ) / 20) - (1 - ((9 : ℝ) / 20) ^ 2 / 2) := (abs_le.mp hcos9_bound).1
    have hnum : (4 : ℝ) / 5 < (1 - ((9 : ℝ) / 20) ^ 2 / 2) - |(9 : ℝ) / 20| ^ 4 * (5 / 96) := by
      norm_num
    linarith
  have hcos_ge : Real.cos ((9 : ℝ) / 20) ≤ Real.cos Δφ := by
    rw [← Real.cos_abs Δφ]
    have h1 : |Δφ| ∈ Set.Icc (0 : ℝ) Real.pi := ⟨abs_nonneg Δφ, by linarith [Real.pi_gt_three]⟩
    have h2 : (9 : ℝ) / 20 ∈ Set.Icc (0 : ℝ) Real.pi := ⟨by norm_num, by linarith [Real.pi_gt_three]⟩
    exact Real.strictAntiOn_cos.antitoneOn h1 h2 hΔφ
  have hcos_gt : (4 : ℝ) / 5 < Real.cos Δφ := lt_of_lt_of_le hcos9_gt hcos_ge
  have hr5 : (0 : ℝ) < 5 := by norm_num
  have hex : ∃! Kstar : ℝ, 0 < Kstar ∧ clrDrift η 5 (Real.cos Δφ) Kstar = 0 :=
    (clr_resting_existsUnique_iff hη hr5).mpr (by linarith)
  refine ⟨hcos_gt, hex, ?_⟩
  intro Kstar hKs hzero K hK hlt
  have hslope_eq : clrCostSlope 5 Kstar = Real.cos Δφ :=
    (clrDrift_eq_zero_iff hη.ne' hr5.ne' hKs).mp hzero
  have hslope_lt : clrCostSlope 5 K < clrCostSlope 5 Kstar :=
    clrCostSlope_strictMonoOn hr5 hK hKs hlt
  rw [clrDrift_eq_mobility_form η 5 (Real.cos Δφ) K hK hr5.ne']
  have hmob : 0 < clrMobility η K := mul_pos hη (R0_pos_of_pos K hK)
  have hdiff : 0 < Real.cos Δφ - clrCostSlope 5 K := by linarith
  nlinarith

/-- Theorem 8: Exact two-block spectral cleavage Rayleigh quotient identity and Courant-Fischer
`λ₂` upper bound on a `2 M`-node graph (`M ≥ 1`): the balanced block indicator `v_i = +1` (`i < M`),
`v_i = -1` (`i ≥ M`) satisfies `∑ v_i = 0`, `∑ v_i² = 2 M`, exact Rayleigh quotient
`(2 / M) * ∑_{e ∈ cross} w_e`, and for ANY `λ₂` obeying the Courant-Fischer variational inequality
on zero-sum vectors, `λ₂ ≤ (2 / M) * ∑_{e ∈ cross} w_e ≤ 2 * d_cross * ε` whenever all cross weights `≤ ε`. -/
theorem spectral_cleavage_rayleigh_upper_bound
    {M m : ℕ} (hM : 0 < M)
    (g : BondGraph (M + M) m) (w : Fin m → ℝ) :
    let v : Fin (M + M) → ℝ := fun i => if i.val < M then 1 else -1
    let isCross : Fin m → Prop := fun e => (g.src e).val < M ↔ ¬((g.dst e).val < M)
    letI : DecidablePred isCross := fun e => inferInstanceAs (Decidable ((g.src e).val < M ↔ ¬((g.dst e).val < M)))
    (∑ i : Fin (M + M), v i = 0) ∧
    (∑ i : Fin (M + M), v i ^ 2 = 2 * (M : ℝ)) ∧
    ((∑ e : Fin m, w e * (v (g.src e) - v (g.dst e)) ^ 2) / (∑ i : Fin (M + M), v i ^ 2) =
      (2 / (M : ℝ)) * ∑ e ∈ Finset.univ.filter isCross, w e) ∧
    (∀ lam2 : ℝ,
      (∀ x : Fin (M + M) → ℝ, (∑ i, x i = 0) →
        lam2 * (∑ i, x i ^ 2) ≤ ∑ e : Fin m, w e * (x (g.src e) - x (g.dst e)) ^ 2) →
      lam2 ≤ (2 / (M : ℝ)) * ∑ e ∈ Finset.univ.filter isCross, w e ∧
      (∀ ε : ℝ, (∀ e, isCross e → w e ≤ ε) →
        lam2 ≤ 2 * (((Finset.univ.filter isCross).card : ℝ) / (M : ℝ)) * ε)) := by
  intro v isCross
  letI : DecidablePred isCross := fun e => inferInstanceAs (Decidable ((g.src e).val < M ↔ ¬((g.dst e).val < M)))
  have hM_pos : (0 : ℝ) < (M : ℝ) := by exact_mod_cast hM
  have hsum_v : ∑ i : Fin (M + M), v i = 0 := by
    rw [Fin.sum_univ_add]
    have h1 : ∑ i : Fin M, v (Fin.castAdd M i) = (M : ℝ) := by
      simp [v, Fin.castAdd]
    have h2 : ∑ i : Fin M, v (Fin.natAdd M i) = -(M : ℝ) := by
      have hlt : ∀ i : Fin M, ¬(M + i.val < M) := fun i => by omega
      simp [v, Fin.natAdd, hlt]
    linarith
  have hsum_v2 : ∑ i : Fin (M + M), v i ^ 2 = 2 * (M : ℝ) := by
    have hsq : ∀ i : Fin (M + M), v i ^ 2 = 1 := by
      intro i; dsimp only [v]; split_ifs <;> norm_num
    simp [hsq, two_mul]
  have hquad : ∑ e : Fin m, w e * (v (g.src e) - v (g.dst e)) ^ 2 =
      4 * ∑ e ∈ Finset.univ.filter isCross, w e := by
    rw [Finset.mul_sum, Finset.sum_filter]
    refine Finset.sum_congr rfl fun e _ => ?_
    dsimp only [v, isCross]
    by_cases hs : (g.src e).val < M <;> by_cases hd : (g.dst e).val < M <;> simp [hs, hd] <;> ring
  have hray : (∑ e : Fin m, w e * (v (g.src e) - v (g.dst e)) ^ 2) / (∑ i : Fin (M + M), v i ^ 2) =
      (2 / (M : ℝ)) * ∑ e ∈ Finset.univ.filter isCross, w e := by
    rw [hquad, hsum_v2]
    field_simp [hM_pos.ne']
    ring
  refine ⟨hsum_v, hsum_v2, hray, ?_⟩
  intro lam2 hcf
  have hcf_v := hcf v hsum_v
  have hv2_pos : 0 < ∑ i : Fin (M + M), v i ^ 2 := by rw [hsum_v2]; positivity
  have hlam_le : lam2 ≤ (2 / (M : ℝ)) * ∑ e ∈ Finset.univ.filter isCross, w e := by
    rw [← hray]
    exact (le_div_iff₀ hv2_pos).mpr hcf_v
  refine ⟨hlam_le, ?_⟩
  intro ε hε
  have hsum_le : ∑ e ∈ Finset.univ.filter isCross, w e ≤
      ((Finset.univ.filter isCross).card : ℝ) * ε := by
    have h1 := Finset.sum_le_sum (s := Finset.univ.filter isCross) (f := w) (g := fun _ => ε)
      (fun e he => hε e (Finset.mem_filter.mp he).2)
    simpa [Finset.sum_const, nsmul_eq_mul] using h1
  have hcoef : 0 ≤ 2 / (M : ℝ) := by positivity
  have hmul := mul_le_mul_of_nonneg_left hsum_le hcoef
  have hrew : (2 / (M : ℝ)) * (((Finset.univ.filter isCross).card : ℝ) * ε) =
      2 * (((Finset.univ.filter isCross).card : ℝ) / (M : ℝ)) * ε := by
    field_simp [hM_pos.ne']
  linarith

/-- Theorem 9: Exact algebraic SNR and clipped-seam saturation laws on a spanning-seam `L × L` 2D
cylinder (`L ≥ 3`):
(1) Equal coarse readout noise `σ_read`: `SNR_Schur / SNR_Rigid = L - 1` (`O(1)` vs `O(1/L)`);
(2) Multiplicative per-bond noise (shared std `σ_mult K* / √(L(L-1))`): `SNR_Schur = O(L)`,
    `SNR_Rigid = O(1)`, ratio `= L - 1`;
(3) Positive-floor additive-noise clipping (`0 < k_floor < K*` residual seam floor): exact
    Kirchhoff drop `G_hom - G_clipped = (L/(L-1)) K* (K* - k_floor) / (K* + (L-2) k_floor)
    < (2 K*² / k_floor) / (L - 2)`, proving rigorously why positive additive-noise clipping
    forces the mean Schur drop to decay as `O(1/L)` at large `L`. -/
theorem noise_model_snr_and_clipped_seam_saturation
    {L : ℕ} (hL : 3 ≤ L) {K_star σ_read σ_mult k_floor : ℝ}
    (hKs : 0 < K_star) (hσr : 0 < σ_read) (hσm : 0 < σ_mult)
    (hkf_pos : 0 < k_floor) (hkf_lt : k_floor < K_star) :
    let dG_S := K_star
    let dG_R := K_star / ((L - 1 : ℕ) : ℝ)
    let std_mult := σ_mult * K_star / Real.sqrt ((L : ℝ) * ((L - 1 : ℕ) : ℝ))
    let G_hom := (L : ℝ) * kirchhoffSeriesConductance K_star K_star (L - 1)
    let G_clipped := (L : ℝ) * kirchhoffSeriesConductance K_star k_floor (L - 1)
    -- (1) Equal coarse readout noise: ratio = L - 1
    ((dG_S / σ_read) / (dG_R / σ_read) = ((L - 1 : ℕ) : ℝ)) ∧
    -- (2) Multiplicative per-bond noise: Schur grows O(L), Rigid stays O(1), ratio = L - 1
    ((dG_S / std_mult) = (1 / σ_mult) * Real.sqrt ((L : ℝ) * ((L - 1 : ℕ) : ℝ))) ∧
    ((dG_R / std_mult) = (1 / σ_mult) * Real.sqrt ((L : ℝ) / ((L - 1 : ℕ) : ℝ))) ∧
    ((dG_S / std_mult) / (dG_R / std_mult) = ((L - 1 : ℕ) : ℝ)) ∧
    -- (3) Clipped positive-floor seam: exact Kirchhoff drop and O(1/L) upper bound
    (G_hom - G_clipped =
      ((L : ℝ) / ((L - 1 : ℕ) : ℝ)) * K_star * (K_star - k_floor) /
        (K_star + ((L - 2 : ℕ) : ℝ) * k_floor)) ∧
    (G_hom - G_clipped < (2 * K_star ^ 2 / k_floor) / ((L - 2 : ℕ) : ℝ)) := by
  intro dG_S dG_R std_mult G_hom G_clipped
  have hL_pos : (0 : ℝ) < (L : ℝ) := by exact_mod_cast (by omega : 0 < L)
  have hLm1_pos : (0 : ℝ) < ((L - 1 : ℕ) : ℝ) := by exact_mod_cast (by omega : 0 < L - 1)
  have hLm2_pos : (0 : ℝ) < ((L - 2 : ℕ) : ℝ) := by exact_mod_cast (by omega : 0 < L - 2)
  have hb1 : 1 ≤ L - 1 := by omega
  have hsub2 : L - 1 - 1 = L - 2 := by omega
  have hcast_L1 : ((L - 1 : ℕ) : ℝ) = ((L - 2 : ℕ) : ℝ) + 1 := by
    have hnat : L - 1 = (L - 2) + 1 := by omega
    exact_mod_cast hnat
  have hcast_L : (L : ℝ) = ((L - 1 : ℕ) : ℝ) + 1 := by
    have hnat : L = (L - 1) + 1 := by omega
    exact_mod_cast hnat
  have hsqL : 0 < Real.sqrt (L : ℝ) := Real.sqrt_pos.mpr hL_pos
  have hsqLm1 : 0 < Real.sqrt ((L - 1 : ℕ) : ℝ) := Real.sqrt_pos.mpr hLm1_pos
  have hsqProd : Real.sqrt ((L : ℝ) * ((L - 1 : ℕ) : ℝ)) =
      Real.sqrt (L : ℝ) * Real.sqrt ((L - 1 : ℕ) : ℝ) := Real.sqrt_mul hL_pos.le _
  have hsqDiv : Real.sqrt ((L : ℝ) / ((L - 1 : ℕ) : ℝ)) =
      Real.sqrt (L : ℝ) / Real.sqrt ((L - 1 : ℕ) : ℝ) := Real.sqrt_div hL_pos.le _
  have hsqLm1_sq : Real.sqrt ((L - 1 : ℕ) : ℝ) ^ 2 = ((L - 1 : ℕ) : ℝ) := Real.sq_sqrt hLm1_pos.le
  have hsp : 0 < Real.sqrt ((L : ℝ) * ((L - 1 : ℕ) : ℝ)) := by rw [hsqProd]; positivity
  have hhom_eq : kirchhoffSeriesConductance K_star K_star (L - 1) = K_star / ((L - 1 : ℕ) : ℝ) :=
    (kirchhoff_series_conductance_variational_and_dispersion_law hb1 hKs hKs).2.1.1
  have hdrop_eq : G_hom - G_clipped =
      ((L : ℝ) / ((L - 1 : ℕ) : ℝ)) * K_star * (K_star - k_floor) /
        (K_star + ((L - 2 : ℕ) : ℝ) * k_floor) := by
    dsimp only [G_hom, G_clipped]
    rw [hhom_eq, kirchhoffSeriesConductance, hsub2]
    have hden1 : 0 < ((L - 2 : ℕ) : ℝ) / K_star + 1 / k_floor := by positivity
    have hden2 : 0 < K_star + ((L - 2 : ℕ) : ℝ) * k_floor := by positivity
    field_simp [hKs.ne', hkf_pos.ne', hLm1_pos.ne', hden1.ne', hden2.ne']
    rw [hcast_L1]
    ring
  refine ⟨?_, ?_, ?_, ?_, hdrop_eq, ?_⟩
  · dsimp only [dG_S, dG_R]
    field_simp [hKs.ne', hσr.ne', hLm1_pos.ne']
  · dsimp only [dG_S, std_mult]
    field_simp [hKs.ne', hσm.ne', hsp.ne']
  · dsimp only [dG_R, std_mult]
    rw [hsqProd, hsqDiv]
    have hmul : Real.sqrt ((L - 1 : ℕ) : ℝ) * Real.sqrt ((L - 1 : ℕ) : ℝ) = ((L - 1 : ℕ) : ℝ) := by
      rw [← sq]; exact hsqLm1_sq
    field_simp [hKs.ne', hσm.ne', hLm1_pos.ne', hsqL.ne', hsqLm1.ne']
    nlinarith [hmul]
  · dsimp only [dG_S, dG_R, std_mult]
    field_simp [hKs.ne', hσm.ne', hLm1_pos.ne', hsp.ne']
  · rw [hdrop_eq]
    have hLm1_ge1 : (1 : ℝ) ≤ ((L - 1 : ℕ) : ℝ) := by exact_mod_cast (by omega : 1 ≤ L - 1)
    have hL_div_le2 : (L : ℝ) / ((L - 1 : ℕ) : ℝ) ≤ 2 := by
      rw [div_le_iff₀ hLm1_pos, hcast_L]
      linarith
    have hnum_lt : ((L : ℝ) / ((L - 1 : ℕ) : ℝ)) * K_star * (K_star - k_floor) < 2 * K_star ^ 2 := by
      have h1 : ((L : ℝ) / ((L - 1 : ℕ) : ℝ)) * K_star ≤ 2 * K_star :=
        mul_le_mul_of_nonneg_right hL_div_le2 hKs.le
      have h2 : 0 < K_star - k_floor := sub_pos.mpr hkf_lt
      nlinarith
    have hden_gt : ((L - 2 : ℕ) : ℝ) * k_floor < K_star + ((L - 2 : ℕ) : ℝ) * k_floor := by linarith
    have hden1_pos : 0 < ((L - 2 : ℕ) : ℝ) * k_floor := by positivity
    have hden2_pos : 0 < K_star + ((L - 2 : ℕ) : ℝ) * k_floor := by positivity
    have hrew : (2 * K_star ^ 2 / k_floor) / ((L - 2 : ℕ) : ℝ) =
        (2 * K_star ^ 2) / (((L - 2 : ℕ) : ℝ) * k_floor) := by
      field_simp [hkf_pos.ne', hLm2_pos.ne']
    rw [hrew]
    calc ((L : ℝ) / ((L - 1 : ℕ) : ℝ)) * K_star * (K_star - k_floor) /
          (K_star + ((L - 2 : ℕ) : ℝ) * k_floor)
        < (2 * K_star ^ 2) / (K_star + ((L - 2 : ℕ) : ℝ) * k_floor) :=
          div_lt_div_of_pos_right hnum_lt hden2_pos
      _ < (2 * K_star ^ 2) / (((L - 2 : ℕ) : ℝ) * k_floor) :=
          div_lt_div_of_pos_left (by positivity) hden1_pos hden_gt

/-- Theorem 10: Direct joint invocation of Foundation Module 92
(`AdaptiveMetaOscillatorCoarseGrainingAndScaleHandoff`), Rung-0
`MaxwellOrganogenesisAndScaleLaws`, AND `JointCoherenceAscent` for Experiment `R-J19`. -/
theorem foundation_module92_maxwell_and_ascent_bridge_rj19
    {b K M n m : ℕ} (hb : 1 ≤ b) (hK : 0 < K) (hM : 2 ≤ M)
    {K_int K_bar η rEff c : ℝ}
    (hKi : 0 < K_int) (hKb : 0 < K_bar)
    (hη : 0 < η) (hrEff : 0 < rEff) (hc0 : 0 ≤ c) (hsub : c * rEff < 4)
    (g : BondGraph n m) (φ_t : ℝ → Fin n → ℝ) (k_t : ℝ → Fin m → ℝ) (t : ℝ)
    (hpos : ∀ e, 0 < k_t t e)
    (hφ : ∀ i, HasDerivAt (fun s => φ_t s i) (-phaseGrad g (φ_t t) (k_t t) i) t)
    (hk : ∀ e, HasDerivAt (fun s => k_t s e) (clrDrift η rEff (Real.cos (bondDiff g (φ_t t) e)) (k_t t e)) t)
    (r T_spec α k_intra k_star : ℝ)
    (h u : Fin K → Fin 3 → ℝ) (hu : ∀ j, vecNormSq (u j) = 1)
    (k_macro : Fin (strictPairs K).card → ℝ)
    (hr : 4 < r) (hα : 0 < α)
    (hk_in : 0 ≤ k_intra) (hk_mac : ∀ e, 0 ≤ k_macro e)
    (hk_star : 0 < k_star) (hclr_eq : Spine.clr 1 r⁻¹ 0 k_star = 0)
    (hT_pos : 0 < T_spec)
    (hT_upper : 12 * T_spec / ((K * M : ℕ) : ℝ) < (M : ℝ) * k_star)
    (hwall_lt : 2 * η / r < 8 * α * T_spec / ((K * M : ℕ) : ℝ)) :
    0 ≤ deriv (fun s => freeCapital g rEff (φ_t s) (k_t s)) t ∧
    kirchhoffSeriesConductance K_bar K_bar b = K_bar / (b : ℝ) ∧
    0 < subcriticalDecayRate η rEff c ∧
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
  have hasc := joint_coherence_ascent g η rEff hη.le hrEff.ne' φ_t k_t t hpos hφ hk
  have hkirch := kirchhoff_series_conductance_variational_and_dispersion_law hb hKi hKb
  have hdec := closed_shell_exponential_decoupling_u1_su2 hη hrEff hc0 hsub
  have hmax := coarse_scale_meta_oscillator_reduction_and_timescale_hierarchy
  have hpart1 := hmax.1 hK hM_pos r T_spec η k_intra h u hu k_macro hr_pos hk_in hk_mac
  have hpart2 := hmax.2 hK hM r T_spec α η k_star hr hα hη hk_star hclr_eq
  exact ⟨hasc.2, hkirch.2.1.1, hdec.1, hpart2.2.2.2 hT_pos hT_upper hwall_lt, hpart1.2.1⟩

end

end Platonic.LivingShortcutUncloakingBridge
