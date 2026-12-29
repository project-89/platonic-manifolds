import Mathlib
import Foundation.Rung0_Substrate.Bessel
import Foundation.Rung0_Substrate.CLR
import Foundation.Rung0_Substrate.JointCoherenceAscent
import Foundation.Rung0_Substrate.JointCoherenceAscentExtensions
import Foundation.Rung0_Substrate.SettledLattice
import Foundation.Rung0_Substrate.ZeroNNFrontierTheorems
import Foundation.Rung0_Substrate.FaithfulGaugeCoherenceCapital

/-!
# R-J11 Formal Proof Packet — Metallurgical Defect-Healing Convex Re-Annealing, High-Finesse Airy Blind Carrier Polishing, and Three-Rung Two-Organ Wave-Sieve Closure (`ConvexCaptureWaveSieve.lean`)

Directly imports `Foundation` (`18f6765b378fb3f6eda61cf53f9e10a4984bac7b`) and proves 25
machine-checked declarations (`0 sorry`, standard axioms `[propext, Classical.choice, Quot.sound]`
only) establishing the mathematical laws tested across Gates 1–4 of Experiment R-J11:

1. **Metallurgical Defect-Healing Convex Re-Annealing & Pre-Freeze Channel Balancing (`Organ 1`):**
   - `defect_healing_reanneal_convex_unfolding_and_renucleation` (**NEW in R-J11**):
     Proves the exact first and second spatial derivatives of the conformal Cauchy–Lorentz edge
     potential `V(σ, Δ) = 1 - c_e(σ, Δ) = 2 Δ² / (σ² + Δ²)`:
       `V'(σ, Δ) = 4 σ² Δ / (σ² + Δ²)²`,  `V''(σ, Δ) = 4 σ² (σ² - 3 Δ²) / (σ² + Δ²)³`;
     proves the exact Hookean convexity vs. spinodal seam-folding criterion
     (`0 < V''(σ, Δ) ↔ 3 Δ² < σ²`, while `σ_c² < 3 Δ² → V''(σ_c, Δ) < 0`); proves that a dead
     prematurely pruned bond (`K = 0`) at cold `σ_c ≤ Δ` remains non-growing (`K̇(0) ≤ 0`, and
     `< 0` for `σ_c < Δ`) even under `k_obs > 0`, whereas re-warming to `(r_e + 4) Δ² < (r_e - 4) σ_heal²`
     strictly re-awakens `K` from `0` (`c_e(σ_heal, Δ) > 4 / r_e` and `K̇(0) > 0`); and proves that
     the smooth `sin²(π t / t_bell)` re-annealing bell satisfies `w(0) = w(t_bell) = 0` and
     `w'(0) = w'(t_bell) = 0`, pasting `C¹`-smoothly onto the zero-work cold settle `[t_bell, T₁]`.
   - `channel_balanced_capital_equalizes_sparse_channels_and_dominates_drop` and
     `prefreeze_fluid_vs_postfreeze_glass_lorentz_gradient`.

2. **Courant Optical-Stability, Rouse Acoustic-Unfolding & Warp-Gated Capture (`Organ 1 Multi-Scale`):**
   - `courant_optical_stability_and_rouse_unfolding_scale_invariance`,
     `quadratic_lever_arm_warp_scaling_invariance`, `muGate_bounds_and_zero`,
     `eWarp_zero_even_and_nonneg`, `gCap_bounds_flat_iff_and_antitone`,
     `cwGated_bounds_peak_iff_and_unconditional_torque`,
     `warp_gated_clr_subthreshold_darkness_and_self_ignition`,
     `warp_gated_tomlinson_monomodal_capture`,
     `fk_unit_phase_slip_turns_odd_primes_even_composite`, and
     `prefreeze_channel_weighted_stiff_damped_autonomous_ascent`.

3. **High-Finesse Fabry–Pérot Airy Blind Carrier Phase-Lock Polishing, Sum-Frequency Coherence & Three-Rung Horizon (`Organ 2`):**
   - `airy_zero_dc_phase_lock_derivative_and_defect_extinction` (**NEW in R-J11**):
     Proves the exact phase derivative of the zero-DC Fabry–Pérot Airy kernel
     `∂A₀(γ, θ)/∂θ = -(1 - γ)(1 - γ²) sin θ / ((1 - γ)² + 4 γ sin²(θ/2))²`, exact integer-harmonic
     equilibrium `A₀(γ, 2π d) = 1` with `∂A₀/∂θ(2π d) = 0`, strict restoring phase-lock sign toward
     `2π d`, and strict Foundation `CliffordCLR` extinction (`A₀(γ, θ) ≤ 0` and `K̇ < 0`) of every
     non-integer defect resonator with `cos θ ≤ γ` (eliminating residual defect pull on `ω`).
   - `sum_frequency_carrier_wobble_phase_coherence_bound` (**NEW in R-J11**):
     Proves that an additive logarithmic scale offset `Δu` cancels identically for `m = 1`
     (`(u + Δu) - (u + Δu) = 0`) but accumulates as `-(m - 1) Δu` on `m`-factor sum-frequency
     composites (`m ≥ 2`), with exact quadratic high-frequency echo phase-loss bound
     `0 ≤ 1 - cos(γ_freq (m - 1) Δu) ≤ (γ_freq (m - 1) Δu)² / 2` and `1 / κ²` quadratic suppression
     whenever Airy carrier polishing reduces `|Δu_pol| ≤ |Δu_raw| / κ`.
   - `airy_half_angle_denominator_identity`,
     `bracketed_resonator_pull_in_isolates_shifted_medium_and_airy_detuning`,
     `blind_cloud_carrier_scale_cancellation`, `dmax_smooth_multi_bounce_horizon_iff_rj11`,
     `horizon_expansion_rescues_intermediate_band`,
     `three_rung_horizon_ladder_53_67_83_witnesses`,
     `dirichlet_sigma2_order_free_contraction_rj11`, and `sign_test_holm_rank1_bounds_rj11`.
-/

namespace Platonic.ConvexCaptureWaveSieve

open scoped Matrix BigOperators
open Foundation.Rung0
open Foundation.Rung0.JointCoherenceAscent
open Foundation.Rung0.SettledLattice
open Foundation.Rung0.ZeroNNFrontier
open Foundation.Rung0.FaithfulGaugeCoherenceCapital

noncomputable section

/-! ## Section 1: Channel Balancing, Fluid-vs-Glass Lorentz Law & Defect-Healing Convex Re-Annealing -/

/-- Channel-Balanced Coherence Capital Theorem. -/
theorem channel_balanced_capital_equalizes_sparse_channels_and_dominates_drop
    {M : ℕ} (hM : 2 ≤ M)
    (N : Fin M → ℝ) (hN_pos : ∀ o, 0 < N o)
    (o_sparse : Fin M)
    (σ_true σ_warp : ℝ) (_hσ_pos : 0 < σ_true)
    (h_modest : ((M : ℝ) - 1) * (σ_warp - σ_true) < σ_true) :
    let N_bar : ℝ := (∑ o : Fin M, N o) / (M : ℝ)
    let w : Fin M → ℝ := fun o => N_bar / N o
    (∀ o : Fin M, 0 < w o ∧ N o * w o = N_bar) ∧
    (∑ o : Fin M, N o * w o * (if o = o_sparse then (0 : ℝ) else σ_warp)) <
      (∑ o : Fin M, N o * w o * σ_true) ∧
    (N o_sparse * σ_true < (∑ o ∈ Finset.univ.erase o_sparse, N o) * (σ_warp - σ_true) →
      (∑ o : Fin M, N o * σ_true) <
        (∑ o : Fin M, N o * (if o = o_sparse then (0 : ℝ) else σ_warp))) := by
  intro N_bar w
  have hM_pos_nat : 0 < M := by omega
  have hM_pos : (0 : ℝ) < (M : ℝ) := by exact_mod_cast hM_pos_nat
  have hsum_pos : 0 < ∑ o : Fin M, N o :=
    Finset.sum_pos (fun o _ => hN_pos o) ⟨o_sparse, Finset.mem_univ o_sparse⟩
  have hNbar_pos : 0 < N_bar := div_pos hsum_pos hM_pos
  have hcap : ∀ o : Fin M, 0 < w o ∧ N o * w o = N_bar := by
    intro o
    refine ⟨div_pos hNbar_pos (hN_pos o), ?_⟩
    dsimp only [w]
    exact mul_div_cancel₀ N_bar (hN_pos o).ne'
  refine ⟨hcap, ?_, ?_⟩
  · have hrhs : (∑ o : Fin M, N o * w o * σ_true) = (M : ℝ) * N_bar * σ_true := by
      have h1 : (∑ o : Fin M, N o * w o * σ_true) = ∑ _o : Fin M, (N_bar * σ_true) := by
        refine Finset.sum_congr rfl fun o _ => ?_
        rw [(hcap o).2]
      rw [h1, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
      ring
    have hlhs : (∑ o : Fin M, N o * w o * (if o = o_sparse then (0 : ℝ) else σ_warp)) =
        ((M : ℝ) - 1) * N_bar * σ_warp := by
      have h1 : (∑ o : Fin M, N o * w o * (if o = o_sparse then (0 : ℝ) else σ_warp)) =
          ∑ o : Fin M, (if o = o_sparse then (0 : ℝ) else N_bar * σ_warp) := by
        refine Finset.sum_congr rfl fun o _ => ?_
        rw [(hcap o).2]
        split_ifs <;> ring
      rw [h1, ← Finset.add_sum_erase _ _ (Finset.mem_univ o_sparse)]
      simp only [↓reduceIte, zero_add]
      have her : (∑ o ∈ Finset.univ.erase o_sparse,
          (if o = o_sparse then (0 : ℝ) else N_bar * σ_warp)) =
          ∑ _o ∈ Finset.univ.erase o_sparse, (N_bar * σ_warp) := by
        refine Finset.sum_congr rfl fun o ho => ?_
        have hne : o ≠ o_sparse := (Finset.mem_erase.mp ho).1
        simp [hne]
      rw [her, Finset.sum_const, Finset.card_erase_of_mem (Finset.mem_univ o_sparse),
        Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
      have hcast : ((M - 1 : ℕ) : ℝ) = (M : ℝ) - 1 := by
        rw [Nat.cast_sub (by omega : 1 ≤ M)]
        simp
      rw [hcast]
      ring
    rw [hlhs, hrhs]
    have hdiff : 0 < (M : ℝ) * σ_true - ((M : ℝ) - 1) * σ_warp := by linarith
    nlinarith
  · intro h_unbal
    have hl : (∑ o : Fin M, N o * σ_true) =
        N o_sparse * σ_true + (∑ o ∈ Finset.univ.erase o_sparse, N o) * σ_true := by
      rw [← Finset.add_sum_erase _ _ (Finset.mem_univ o_sparse), Finset.sum_mul]
    have hr : (∑ o : Fin M, N o * (if o = o_sparse then (0 : ℝ) else σ_warp)) =
        (∑ o ∈ Finset.univ.erase o_sparse, N o) * σ_warp := by
      rw [← Finset.add_sum_erase _ _ (Finset.mem_univ o_sparse)]
      simp only [↓reduceIte, mul_zero, zero_add]
      have her : (∑ o ∈ Finset.univ.erase o_sparse,
          N o * (if o = o_sparse then (0 : ℝ) else σ_warp)) =
          ∑ o ∈ Finset.univ.erase o_sparse, N o * σ_warp := by
        refine Finset.sum_congr rfl fun o ho => ?_
        have hne : o ≠ o_sparse := (Finset.mem_erase.mp ho).1
        simp [hne]
      rw [her, ← Finset.sum_mul]
    rw [hl, hr]
    linarith

/-- Conformal Cauchy–Lorentz edge alignment kernel `c_e(σ, Δ) = (σ² - Δ²) / (σ² + Δ²)`. -/
def lorentzAlignment (sig delta : ℝ) : ℝ :=
  (sig ^ 2 - delta ^ 2) / (sig ^ 2 + delta ^ 2)

/-- Conformal Cauchy–Lorentz restoring force magnitude `F(σ, Δ) = 4 σ² Δ / (σ² + Δ²)²`. -/
def lorentzForce (sig delta : ℝ) : ℝ :=
  4 * sig ^ 2 * delta / (sig ^ 2 + delta ^ 2) ^ 2

/-- Conformal Cauchy–Lorentz edge potential `V(σ, Δ) = 1 - c_e(σ, Δ) = 2 Δ² / (σ² + Δ²)`. -/
def lorentzPotential (sig delta : ℝ) : ℝ :=
  2 * delta ^ 2 / (sig ^ 2 + delta ^ 2)

/-- Second spatial derivative (Hookean vs. spinodal curvature) of `lorentzPotential`:
`V''(σ, Δ) = 4 σ² (σ² - 3 Δ²) / (σ² + Δ²)³`. -/
def lorentzCurvature (sig delta : ℝ) : ℝ :=
  4 * sig ^ 2 * (sig ^ 2 - 3 * delta ^ 2) / (sig ^ 2 + delta ^ 2) ^ 3

/-- Smooth `C^∞` metallurgical re-annealing bell pulse `w_heal(t) = sin²(π t / t_bell)`. -/
def reannealBell (t_bell t : ℝ) : ℝ :=
  Real.sin (Real.pi * t / t_bell) ^ 2

/-- Pre-Freeze Fluid-Phase vs Post-Freeze Glass-Barrier Restoring-Gradient Law. -/
theorem prefreeze_fluid_vs_postfreeze_glass_lorentz_gradient
    (sig sig_c delta : ℝ)
    (hsig : 0 < sig) (hsigc : 0 < sig_c) (hdelta : 0 < delta) :
    HasDerivAt (fun x => lorentzAlignment sig x) (-lorentzForce sig delta) delta ∧
    lorentzForce delta delta = 1 / delta ∧
    lorentzForce sig delta ≤ lorentzForce delta delta ∧
    (lorentzForce sig delta = lorentzForce delta delta ↔ sig = delta) ∧
    lorentzForce sig_c delta < 4 * (sig_c / delta) ^ 2 * lorentzForce delta delta := by
  have hden_pos : 0 < sig ^ 2 + delta ^ 2 := by positivity
  have hden_c_pos : 0 < sig_c ^ 2 + delta ^ 2 := by positivity
  have hd_peak : lorentzForce delta delta = 1 / delta := by
    unfold lorentzForce
    field_simp [hdelta.ne']
    ring
  refine ⟨?_, hd_peak, ?_, ?_, ?_⟩
  · unfold lorentzAlignment lorentzForce
    have hx2 : HasDerivAt (fun x : ℝ => x ^ 2) (2 * delta) delta := by
      convert hasDerivAt_pow 2 delta using 1
      ring
    have hf : HasDerivAt (fun x : ℝ => sig ^ 2 - x ^ 2) (-(2 * delta)) delta :=
      hx2.const_sub (sig ^ 2)
    have hg : HasDerivAt (fun x : ℝ => sig ^ 2 + x ^ 2) (2 * delta) delta :=
      hx2.const_add (sig ^ 2)
    have hdiv := hf.div hg hden_pos.ne'
    convert hdiv using 1
    field_simp [hden_pos.ne']
    ring
  · rw [hd_peak]
    unfold lorentzForce
    rw [div_le_div_iff₀ (sq_pos_of_pos hden_pos) hdelta]
    nlinarith [sq_nonneg (sig ^ 2 - delta ^ 2)]
  · rw [hd_peak]
    unfold lorentzForce
    constructor
    · intro heq
      have hmul := (div_eq_div_iff (sq_pos_of_pos hden_pos).ne' hdelta.ne').mp heq
      have hsq0 : (sig ^ 2 - delta ^ 2) ^ 2 = 0 := by nlinarith
      have hdiff0 : sig ^ 2 - delta ^ 2 = 0 := sq_eq_zero_iff.mp hsq0
      have hfac : (sig - delta) * (sig + delta) = 0 := by
        linarith [show (sig - delta) * (sig + delta) = sig ^ 2 - delta ^ 2 by ring]
      rcases mul_eq_zero.mp hfac with h1 | h2
      · linarith
      · linarith
    · rintro rfl
      field_simp [hdelta.ne']
      ring
  · rw [hd_peak]
    unfold lorentzForce
    have hrhs : 4 * (sig_c / delta) ^ 2 * (1 / delta) = 4 * sig_c ^ 2 / delta ^ 3 := by
      field_simp [hdelta.ne']
    rw [hrhs, div_lt_div_iff₀ (sq_pos_of_pos hden_c_pos) (pow_pos hdelta 3)]
    have hsc2 : 0 < sig_c ^ 2 := sq_pos_of_pos hsigc
    have hd2 : 0 < delta ^ 2 := sq_pos_of_pos hdelta
    nlinarith [sq_pos_of_pos hsc2, mul_pos hsc2 hd2]

/-- Shifted-nucleation Foundation CLR drift `K̇ = η (R₀(K + k_obs) c - 2 K / r)`. -/
def shiftedClrDrift (η r k_obs c K : ℝ) : ℝ :=
  η * (Foundation.Bessel.R0 (K + k_obs) * c - 2 * K / r)

/-- Shifted-nucleation CLR cost slope `2 K / (r R₀(K + k_obs))`. -/
def shiftedClrSlope (r k_obs K : ℝ) : ℝ :=
  2 * K / (r * Foundation.Bessel.R0 (K + k_obs))

/-- Metallurgical Defect-Healing Convex Re-Annealing & Shifted-CLR Dead-Bond Re-Nucleation Theorem (`R-J11 Organ 1`):
(1) Exact First & Second Spatial Derivatives: `∂V(σ, Δ)/∂Δ = lorentzForce σ Δ` and
    `∂(lorentzForce σ Δ)/∂Δ = lorentzCurvature σ Δ = 4 σ² (σ² - 3 Δ²) / (σ² + Δ²)³`.
(2) Hookean Convexity vs. Spinodal Seam-Folding Criterion: `0 < lorentzCurvature σ_heal Δ ↔ 3 Δ² < σ_heal²`
    (eliminating brittle seam-fracture / ribbon-folding inside the warm healing cone), whereas in the cold
    crystal phase `σ_c² < 3 Δ² → lorentzCurvature σ_c Δ < 0`.
(3) Cold Dead-Bond Trapping vs. Warm Re-Nucleation from `K = 0`: For any stranded true edge displaced by
    `Δ > 0` with `σ_c < Δ`, `lorentzAlignment σ_c Δ < 0` and `shiftedClrDrift η r_e k_obs (lorentzAlignment σ_c Δ) 0 < 0`
    (stays dead at `K = 0`), whereas under the re-annealing bell `(r_e + 4) Δ² < (r_e - 4) σ_heal²`,
    `4 / r_e < lorentzAlignment σ_heal Δ` and `0 < shiftedClrDrift η r_e (k_obs + k_heal) (lorentzAlignment σ_heal Δ) 0`
    (strictly re-awakens from `K = 0` toward positive equilibrium).
(4) `C¹` Zero-Work Bell Boundary Conditions: `reannealBell t_bell 0 = 0`, `reannealBell t_bell t_bell = 0`,
    `HasDerivAt (reannealBell t_bell) 0 0`, and `HasDerivAt (reannealBell t_bell) 0 t_bell`. -/
theorem defect_healing_reanneal_convex_unfolding_and_renucleation
    (η r_e sig_c sig_heal delta k_obs k_heal t_bell : ℝ)
    (hη : 0 < η) (hre : 4 < r_e) (hsigc : 0 < sig_c) (hsigh : 0 < sig_heal)
    (hdelta : 0 < delta) (hk_obs : 0 < k_obs) (hk_heal : 0 ≤ k_heal) (htb : 0 < t_bell) :
    HasDerivAt (fun x => lorentzPotential sig_heal x) (lorentzForce sig_heal delta) delta ∧
    HasDerivAt (fun x => lorentzForce sig_heal x) (lorentzCurvature sig_heal delta) delta ∧
    (0 < lorentzCurvature sig_heal delta ↔ 3 * delta ^ 2 < sig_heal ^ 2) ∧
    (sig_c ^ 2 < 3 * delta ^ 2 → lorentzCurvature sig_c delta < 0) ∧
    (sig_c < delta →
      lorentzAlignment sig_c delta < 0 ∧
      shiftedClrDrift η r_e k_obs (lorentzAlignment sig_c delta) 0 < 0) ∧
    ((r_e + 4) * delta ^ 2 < (r_e - 4) * sig_heal ^ 2 →
      4 / r_e < lorentzAlignment sig_heal delta ∧
      0 < shiftedClrDrift η r_e (k_obs + k_heal) (lorentzAlignment sig_heal delta) 0) ∧
    (reannealBell t_bell 0 = 0 ∧
      reannealBell t_bell t_bell = 0 ∧
      HasDerivAt (reannealBell t_bell) 0 0 ∧
      HasDerivAt (reannealBell t_bell) 0 t_bell) := by
  have hden_h : 0 < sig_heal ^ 2 + delta ^ 2 := by positivity
  have hden_c : 0 < sig_c ^ 2 + delta ^ 2 := by positivity
  have hx2 : HasDerivAt (fun x : ℝ => x ^ 2) (2 * delta) delta := by
    convert hasDerivAt_pow 2 delta using 1
    ring
  have hg_h : HasDerivAt (fun x : ℝ => sig_heal ^ 2 + x ^ 2) (2 * delta) delta :=
    hx2.const_add (sig_heal ^ 2)
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · unfold lorentzPotential lorentzForce
    have hf : HasDerivAt (fun x : ℝ => 2 * x ^ 2) (4 * delta) delta := by
      convert hx2.const_mul 2 using 1
      ring
    have hdiv := hf.div hg_h hden_h.ne'
    convert hdiv using 1
    field_simp [hden_h.ne']
    ring
  · unfold lorentzForce lorentzCurvature
    have hf1 : HasDerivAt (fun x : ℝ => 4 * sig_heal ^ 2 * x) (4 * sig_heal ^ 2) delta := by
      convert (hasDerivAt_id delta).const_mul (4 * sig_heal ^ 2) using 1
      ring
    have hg2 : HasDerivAt (fun x : ℝ => (sig_heal ^ 2 + x ^ 2) ^ 2)
        (2 * (sig_heal ^ 2 + delta ^ 2) * (2 * delta)) delta := by
      have hsq_eq : (fun x : ℝ => (sig_heal ^ 2 + x ^ 2) ^ 2) =
          fun x : ℝ => (sig_heal ^ 2 + x ^ 2) * (sig_heal ^ 2 + x ^ 2) := by
        ext x; ring
      rw [hsq_eq]
      convert hg_h.mul hg_h using 1
      ring
    have hdiv2 := hf1.div hg2 (sq_pos_of_pos hden_h).ne'
    convert hdiv2 using 1
    field_simp [hden_h.ne']
    ring
  · unfold lorentzCurvature
    have hden3 : 0 < (sig_heal ^ 2 + delta ^ 2) ^ 3 := pow_pos hden_h 3
    have h4s : 0 < 4 * sig_heal ^ 2 := by positivity
    rw [div_pos_iff_of_pos_right hden3]
    constructor
    · intro hm
      have hsub : 0 < sig_heal ^ 2 - 3 * delta ^ 2 := pos_of_mul_pos_right hm h4s.le
      linarith
    · intro hlt
      exact mul_pos h4s (by linarith)
  · intro hspin
    unfold lorentzCurvature
    have hden3c : 0 < (sig_c ^ 2 + delta ^ 2) ^ 3 := pow_pos hden_c 3
    have h4sc : 0 < 4 * sig_c ^ 2 := by positivity
    have hnum_neg : 4 * sig_c ^ 2 * (sig_c ^ 2 - 3 * delta ^ 2) < 0 :=
      mul_neg_of_pos_of_neg h4sc (by linarith)
    exact div_neg_of_neg_of_pos hnum_neg hden3c
  · intro hsc_lt
    have hsq_lt : sig_c ^ 2 < delta ^ 2 := sq_lt_sq' (by linarith) hsc_lt
    have hce_neg : lorentzAlignment sig_c delta < 0 := by
      unfold lorentzAlignment
      exact div_neg_of_neg_of_pos (by linarith) hden_c
    refine ⟨hce_neg, ?_⟩
    unfold shiftedClrDrift
    simp only [zero_add, mul_zero, zero_div, sub_zero]
    have hR0 : 0 < Foundation.Bessel.R0 k_obs :=
      Foundation.Rung0.JointCoherenceConvergence.R0_pos_of_pos k_obs hk_obs
    exact mul_neg_of_pos_of_neg hη (mul_neg_of_pos_of_neg hR0 hce_neg)
  · intro hwarm
    have hre_pos : 0 < r_e := by linarith
    have hce_gt : 4 / r_e < lorentzAlignment sig_heal delta := by
      unfold lorentzAlignment
      rw [div_lt_div_iff₀ hre_pos hden_h]
      linarith
    refine ⟨hce_gt, ?_⟩
    unfold shiftedClrDrift
    simp only [zero_add, mul_zero, zero_div, sub_zero]
    have hkoh : 0 < k_obs + k_heal := by linarith
    have hR0 : 0 < Foundation.Bessel.R0 (k_obs + k_heal) :=
      Foundation.Rung0.JointCoherenceConvergence.R0_pos_of_pos _ hkoh
    have hce_pos : 0 < lorentzAlignment sig_heal delta :=
      lt_trans (by positivity : 0 < 4 / r_e) hce_gt
    exact mul_pos hη (mul_pos hR0 hce_pos)
  · refine ⟨?_, ?_, ?_, ?_⟩
    · unfold reannealBell; simp
    · unfold reannealBell
      have hp : Real.pi * t_bell / t_bell = Real.pi := mul_div_cancel_right₀ Real.pi htb.ne'
      rw [hp, Real.sin_pi]
      norm_num
    · unfold reannealBell
      have hlin : HasDerivAt (fun t : ℝ => Real.pi * t / t_bell) (Real.pi / t_bell) 0 := by
        have h1 : (fun t : ℝ => Real.pi * t / t_bell) = fun t : ℝ => (Real.pi / t_bell) * t := by
          ext t; ring
        rw [h1]
        convert (hasDerivAt_id (0 : ℝ)).const_mul (Real.pi / t_bell) using 1
        ring
      have hsin := hlin.sin
      have hsq := hsin.pow 2
      convert hsq using 1
      simp
    · unfold reannealBell
      have hlin : HasDerivAt (fun t : ℝ => Real.pi * t / t_bell) (Real.pi / t_bell) t_bell := by
        have h1 : (fun t : ℝ => Real.pi * t / t_bell) = fun t : ℝ => (Real.pi / t_bell) * t := by
          ext t; ring
        rw [h1]
        convert (hasDerivAt_id t_bell).const_mul (Real.pi / t_bell) using 1
        ring
      have hsin := hlin.sin
      have hsq := hsin.pow 2
      convert hsq using 1
      have hp : Real.pi * t_bell / t_bell = Real.pi := mul_div_cancel_right₀ Real.pi htb.ne'
      rw [hp, Real.sin_pi]
      simp

/-! ## Section 2: Courant/Rouse Multi-Scale Invariance, Warp Capture & Stiff-Damped Autonomous Ascent -/

/-- Size-scaled spatial kernel width `σ(W) = σ₀ * (W₀ / W)`. -/
def sigmaScaled (sig0 W0 W : ℝ) : ℝ :=
  sig0 * (W0 / W)

/-- Cold optical-mode spatial bond curvature `κ_opt(K_max, σ) = 4 * K_max / σ²`. -/
def opticalCurvature (K_max sig : ℝ) : ℝ :=
  4 * K_max / sig ^ 2

/-- Courant-invariant quadratic vertex mobility `η_u(W) = η₀ * (W₀ / W)²`. -/
def etaUCourant (eta0 W0 W : ℝ) : ℝ :=
  eta0 * (W0 / W) ^ 2

/-- Legacy inverse-linear vertex mobility `η_u^leg(W) = η₀ * (W₀ / W)`. -/
def etaULegacy (eta0 W0 W : ℝ) : ℝ :=
  eta0 * (W0 / W)

/-- Fundamental Rouse acoustic chain-bending decay rate `γ_Rouse = η_u * κ_opt * (π / W)²`. -/
def rouseDecayRate (eta_u kappa_opt W : ℝ) : ℝ :=
  eta_u * kappa_opt * (Real.pi / W) ^ 2

/-- Quadratic Rouse acoustic chain-unfolding horizon `T(W) = T₀ * (W / W₀)²`. -/
def rouseHorizon (T0 W0 W : ℝ) : ℝ :=
  T0 * (W / W0) ^ 2

/-- Courant Optical-Stability & Rouse Acoustic-Unfolding Multi-Scale Invariance Theorem. -/
theorem courant_optical_stability_and_rouse_unfolding_scale_invariance
    (dt eta0 K_max sig0 sigh0 T0 W0 W : ℝ)
    (hdt : 0 < dt) (heta0 : 0 < eta0) (hK : 0 < K_max)
    (hsig0 : 0 < sig0) (hW0 : 0 < W0) (hW : 0 < W) :
    (dt * etaUCourant eta0 W0 W * opticalCurvature K_max (sigmaScaled sig0 W0 W) =
      dt * eta0 * opticalCurvature K_max sig0 ∧
      (dt * eta0 * opticalCurvature K_max sig0 < 2 →
        dt * etaUCourant eta0 W0 W * opticalCurvature K_max (sigmaScaled sig0 W0 W) < 2)) ∧
    (dt * etaULegacy eta0 W0 W * opticalCurvature K_max (sigmaScaled sig0 W0 W) =
      (dt * eta0 * opticalCurvature K_max sig0) * (W / W0) ∧
      (2 * W0 / (dt * eta0 * opticalCurvature K_max sig0) < W →
        2 < dt * etaULegacy eta0 W0 W * opticalCurvature K_max (sigmaScaled sig0 W0 W))) ∧
    (rouseDecayRate (etaUCourant eta0 W0 W) (opticalCurvature K_max (sigmaScaled sig0 W0 W)) W *
        rouseHorizon T0 W0 W =
      rouseDecayRate eta0 (opticalCurvature K_max sig0) W0 * T0) ∧
    (sigmaScaled sigh0 W0 W / sigmaScaled sig0 W0 W = sigh0 / sig0) := by
  have hsig_scaled_ne : sigmaScaled sig0 W0 W ≠ 0 := by
    unfold sigmaScaled
    exact mul_ne_zero hsig0.ne' (div_ne_zero hW0.ne' hW.ne')
  have hcour_eq : dt * etaUCourant eta0 W0 W * opticalCurvature K_max (sigmaScaled sig0 W0 W) =
      dt * eta0 * opticalCurvature K_max sig0 := by
    unfold etaUCourant opticalCurvature sigmaScaled
    field_simp [hW.ne', hW0.ne', hsig0.ne', hsig_scaled_ne]
  have hleg_eq : dt * etaULegacy eta0 W0 W * opticalCurvature K_max (sigmaScaled sig0 W0 W) =
      (dt * eta0 * opticalCurvature K_max sig0) * (W / W0) := by
    unfold etaULegacy opticalCurvature sigmaScaled
    field_simp [hW.ne', hW0.ne', hsig0.ne', hsig_scaled_ne]
  refine ⟨⟨hcour_eq, fun hlt2 => by rwa [hcour_eq]⟩, ⟨hleg_eq, ?_⟩, ?_, ?_⟩
  · intro hW_crit
    rw [hleg_eq]
    have hkap_pos : 0 < opticalCurvature K_max sig0 := by
      unfold opticalCurvature
      positivity
    have hC0_pos : 0 < dt * eta0 * opticalCurvature K_max sig0 :=
      mul_pos (mul_pos hdt heta0) hkap_pos
    have h1 : 2 * W0 < W * (dt * eta0 * opticalCurvature K_max sig0) :=
      (div_lt_iff₀ hC0_pos).mp hW_crit
    have h2 : 2 * W0 / W0 < (W * (dt * eta0 * opticalCurvature K_max sig0)) / W0 :=
      div_lt_div_of_pos_right h1 hW0
    have h3 : 2 * W0 / W0 = 2 := mul_div_cancel_right₀ 2 hW0.ne'
    have h4 : (W * (dt * eta0 * opticalCurvature K_max sig0)) / W0 =
        (dt * eta0 * opticalCurvature K_max sig0) * (W / W0) := by ring
    linarith
  · unfold rouseDecayRate etaUCourant opticalCurvature sigmaScaled rouseHorizon
    field_simp [hW.ne', hW0.ne', hsig0.ne', hsig_scaled_ne]
  · unfold sigmaScaled
    field_simp [hW.ne', hW0.ne', hsig0.ne']

/-- Smooth `C^∞` dilation gate `μ(λ) = sinh²(λ / 2) / (lg² + sinh²(λ / 2))`. -/
def muGate (lg lam : ℝ) : ℝ :=
  Real.sinh (lam / 2) ^ 2 / (lg ^ 2 + Real.sinh (lam / 2) ^ 2)

/-- Exact bounds, evenness, zero-transparency, and non-additive activation of `muGate`. -/
theorem muGate_bounds_and_zero (lg lam : ℝ) (hg : lg ≠ 0) :
    muGate lg 0 = 0 ∧
    muGate lg (-lam) = muGate lg lam ∧
    0 ≤ muGate lg lam ∧
    muGate lg lam < 1 ∧
    (lam ≠ 0 → 0 < muGate lg lam) := by
  have hg2 : 0 < lg ^ 2 := sq_pos_of_ne_zero hg
  have hden : 0 < lg ^ 2 + Real.sinh (lam / 2) ^ 2 := by
    linarith [sq_nonneg (Real.sinh (lam / 2))]
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · unfold muGate; simp
  · unfold muGate
    have hneg : -lam / 2 = -(lam / 2) := by ring
    rw [hneg, Real.sinh_neg, neg_sq]
  · unfold muGate
    exact div_nonneg (sq_nonneg _) hden.le
  · unfold muGate
    rw [div_lt_one hden]
    linarith
  · intro hlam
    unfold muGate
    have hhalf : lam / 2 ≠ 0 := div_ne_zero hlam two_ne_zero
    have hsh : Real.sinh (lam / 2) ≠ 0 := fun h0 => hhalf (Real.sinh_eq_zero.mp h0)
    exact div_pos (sq_pos_of_ne_zero hsh) hden

/-- Single-channel multiplicative-transparent projective-warp energy. -/
def eWarp (lg lc lam : ℝ) : ℝ :=
  (1 - muGate lg lam) ^ 6 * (Real.sinh (lam / 2) / lc) ^ 2

/-- `eWarp` vanishes at `λ = 0`, is even and nonnegative, and is strictly positive for `λ ≠ 0`. -/
theorem eWarp_zero_even_and_nonneg (lg lc lam : ℝ) (hg : lg ≠ 0) (hc : lc ≠ 0) :
    eWarp lg lc 0 = 0 ∧
    eWarp lg lc (-lam) = eWarp lg lc lam ∧
    0 ≤ eWarp lg lc lam ∧
    (lam ≠ 0 → 0 < eWarp lg lc lam) := by
  have hmu := muGate_bounds_and_zero lg lam hg
  refine ⟨?_, ?_, ?_, ?_⟩
  · unfold eWarp; simp
  · unfold eWarp
    rw [hmu.2.1]
    have hneg : -lam / 2 = -(lam / 2) := by ring
    rw [hneg, Real.sinh_neg, neg_div, neg_sq]
  · unfold eWarp
    positivity
  · intro hlam
    unfold eWarp
    have hom : 0 < 1 - muGate lg lam := by linarith [hmu.2.2.2.1]
    have hhalf : lam / 2 ≠ 0 := div_ne_zero hlam two_ne_zero
    have hsh : Real.sinh (lam / 2) ≠ 0 := fun h0 => hhalf (Real.sinh_eq_zero.mp h0)
    have hdiv : Real.sinh (lam / 2) / lc ≠ 0 := div_ne_zero hsh hc
    exact mul_pos (pow_pos hom 6) (sq_pos_of_ne_zero hdiv)

/-- Smooth `C^∞` autonomous projective-warp capture gate `G_cap(E) = 1 / (1 + E)`. -/
def gCap (E : ℝ) : ℝ :=
  1 / (1 + E)

/-- Exact `(0, 1]` range, flatness characterization, and strict warp-antitonicity. -/
theorem gCap_bounds_flat_iff_and_antitone (E E₁ E₂ : ℝ)
    (hE : 0 ≤ E) (hE₁ : 0 ≤ E₁) (h12 : E₁ < E₂) :
    0 < gCap E ∧
    gCap E ≤ 1 ∧
    (gCap E = 1 ↔ E = 0) ∧
    gCap E₂ < gCap E₁ := by
  have hden : 0 < 1 + E := by linarith
  have hden1 : 0 < 1 + E₁ := by linarith
  refine ⟨?_, ?_, ?_, ?_⟩
  · unfold gCap; exact one_div_pos.mpr hden
  · unfold gCap
    rw [div_le_one hden]
    linarith
  · unfold gCap
    rw [div_eq_one_iff_eq hden.ne']
    constructor <;> intro h <;> linarith
  · unfold gCap
    exact one_div_lt_one_div_of_lt hden1 (by linarith)

/-- Quadratic lever-arm scaled warp-capture threshold `λ_cap(W) = lc0 * (W0 / W)²`. -/
def lamCapScaled (lc0 W0 W : ℝ) : ℝ :=
  lc0 * (W0 / W) ^ 2

/-- Cumulative parabolic midpoint phase bow `(1 / 8) * |ε| * W²` across an integer span `W`. -/
def parabolicPhaseBow (eps W : ℝ) : ℝ :=
  (1 / 8) * |eps| * W ^ 2

/-- Quadratic Lever-Arm Warp-Scaling Invariance Theorem. -/
theorem quadratic_lever_arm_warp_scaling_invariance
    (lc0 W0 W s_ign : ℝ)
    (hlc : 0 < lc0) (hW0 : 0 < W0) (hW : 0 < W) (hs : 0 ≤ s_ign) :
    0 < lamCapScaled lc0 W0 W ∧
    parabolicPhaseBow (s_ign * lamCapScaled lc0 W0 W) W =
      parabolicPhaseBow (s_ign * lc0) W0 ∧
    (s_ign * lc0 * W0 ^ 2 < 4 →
      parabolicPhaseBow (s_ign * lamCapScaled lc0 W0 W) W < 1 / 2) ∧
    (W0 < W → 0 < s_ign →
      parabolicPhaseBow (s_ign * lc0) W0 < parabolicPhaseBow (s_ign * lc0) W) := by
  have hscaled_pos : 0 < lamCapScaled lc0 W0 W := by
    unfold lamCapScaled
    positivity
  have hinv : parabolicPhaseBow (s_ign * lamCapScaled lc0 W0 W) W =
      parabolicPhaseBow (s_ign * lc0) W0 := by
    unfold parabolicPhaseBow lamCapScaled
    have hnn1 : 0 ≤ s_ign * (lc0 * (W0 / W) ^ 2) := by positivity
    have hnn2 : 0 ≤ s_ign * lc0 := by positivity
    rw [abs_of_nonneg hnn1, abs_of_nonneg hnn2]
    field_simp [hW.ne']
  refine ⟨hscaled_pos, hinv, ?_, ?_⟩
  · intro hlt4
    rw [hinv]
    unfold parabolicPhaseBow
    have hnn2 : 0 ≤ s_ign * lc0 := by positivity
    rw [abs_of_nonneg hnn2]
    linarith
  · intro hW_lt hs_pos
    unfold parabolicPhaseBow
    have hpos2 : 0 < s_ign * lc0 := mul_pos hs_pos hlc
    rw [abs_of_pos hpos2]
    have hsq : W0 ^ 2 < W ^ 2 := sq_lt_sq' (by linarith) hW_lt
    nlinarith

/-- Warp-gated site optical-lattice alignment `c_w(E, φ) = G_cap(E) * ((3 + cos φ) / 2) - 1`. -/
def cwGated (E phi : ℝ) : ℝ :=
  gCap E * ((3 + Real.cos phi) / 2) - 1

/-- Exact `(-1, 1]` bounds, joint flatness-and-crest peak characterization, and unconditional positive torque. -/
theorem cwGated_bounds_peak_iff_and_unconditional_torque (E phi Kw : ℝ)
    (hE : 0 ≤ E) (hKw : 0 < Kw) :
    -1 < cwGated E phi ∧
    cwGated E phi ≤ 1 ∧
    (cwGated E phi = 1 ↔ E = 0 ∧ Real.cos phi = 1) ∧
    0 < Kw * ((3 + Real.cos phi) / 2) := by
  have hcos_ge : -1 ≤ Real.cos phi := Real.neg_one_le_cos phi
  have hcos_le : Real.cos phi ≤ 1 := Real.cos_le_one phi
  have hm_ge1 : 1 ≤ (3 + Real.cos phi) / 2 := by linarith
  have hm_le2 : (3 + Real.cos phi) / 2 ≤ 2 := by linarith
  have hden : 0 < 1 + E := by linarith
  have hg_pos : 0 < gCap E := by unfold gCap; exact one_div_pos.mpr hden
  have hg_le1 : gCap E ≤ 1 := by unfold gCap; rw [div_le_one hden]; linarith
  refine ⟨?_, ?_, ?_, ?_⟩
  · unfold cwGated
    have hprod_pos : 0 < gCap E * ((3 + Real.cos phi) / 2) := by nlinarith
    linarith
  · unfold cwGated
    have hprod_le2 : gCap E * ((3 + Real.cos phi) / 2) ≤ 2 := by nlinarith
    linarith
  · constructor
    · intro hpeak
      unfold cwGated gCap at hpeak
      have hdiv : (3 + Real.cos phi) / 2 = 2 * (1 + E) := by
        have h1 : 1 / (1 + E) * ((3 + Real.cos phi) / 2) = 2 := by linarith
        have h2 : ((3 + Real.cos phi) / 2) / (1 + E) = 2 := by
          have hrw : ((3 + Real.cos phi) / 2) / (1 + E) = 1 / (1 + E) * ((3 + Real.cos phi) / 2) := by ring
          rw [hrw, h1]
        exact (div_eq_iff hden.ne').mp h2
      constructor <;> linarith
    · rintro ⟨rfl, hcos1⟩
      unfold cwGated gCap
      rw [hcos1]
      norm_num
  · nlinarith

/-- Warp-Gated Foundation `CliffordCLR` Sub-Threshold Darkness & Un-Warped Self-Ignition Law. -/
theorem warp_gated_clr_subthreshold_darkness_and_self_ignition
    (η r_w k_obs E phi K : ℝ)
    (hη : 0 < η) (hrw : 4 < r_w) (hk_obs : 0 < k_obs) (hK : 0 < K)
    (hE_warped : (r_w - 4) / (r_w + 4) < E) :
    cwGated E phi < 4 / r_w ∧
    shiftedClrDrift η r_w 0 (cwGated E phi) K < 0 ∧
    (Real.cos phi = 1 → 0 < shiftedClrDrift η r_w k_obs (cwGated 0 phi) 0) := by
  have hrw_pos : 0 < r_w := by linarith
  have hrp4 : 0 < r_w + 4 := by linarith
  have hE_pos : 0 < E := lt_of_le_of_lt (div_nonneg (by linarith) hrp4.le) hE_warped
  have hden : 0 < 1 + E := by linarith
  have hcos_le : (3 + Real.cos phi) / 2 ≤ 2 := by linarith [Real.cos_le_one phi]
  have hcw_lt : cwGated E phi < 4 / r_w := by
    unfold cwGated gCap
    have hle_max : 1 / (1 + E) * ((3 + Real.cos phi) / 2) - 1 ≤ 2 / (1 + E) - 1 := by
      have hg_nn : 0 ≤ 1 / (1 + E) := (one_div_pos.mpr hden).le
      have hm := mul_le_mul_of_nonneg_left hcos_le hg_nn
      have hrew : 1 / (1 + E) * 2 = 2 / (1 + E) := by ring
      linarith
    have hlt_th : 2 / (1 + E) - 1 < 4 / r_w := by
      have h1 : (r_w - 4) < E * (r_w + 4) := (div_lt_iff₀ hrp4).mp hE_warped
      have h2 : 2 * r_w < (4 + r_w) * (1 + E) := by nlinarith
      have h3 : 2 / (1 + E) < (4 + r_w) / r_w := by
        rw [div_lt_div_iff₀ hden hrw_pos]
        linarith
      have h4 : (4 + r_w) / r_w = 4 / r_w + 1 := by
        field_simp [hrw_pos.ne']
      linarith
    exact lt_of_le_of_lt hle_max hlt_th
  refine ⟨hcw_lt, ?_, ?_⟩
  · unfold shiftedClrDrift
    simp only [add_zero]
    have hR0_pos : 0 < Foundation.Bessel.R0 K :=
      Foundation.Rung0.JointCoherenceConvergence.R0_pos_of_pos K hK
    have hR0_lt_half : Foundation.Bessel.R0 K < K / 2 :=
      SettledLattice.R0_lt_half hK
    have hprod1 : Foundation.Bessel.R0 K * cwGated E phi < Foundation.Bessel.R0 K * (4 / r_w) :=
      mul_lt_mul_of_pos_left hcw_lt hR0_pos
    have hprod2 : Foundation.Bessel.R0 K * (4 / r_w) < (K / 2) * (4 / r_w) :=
      mul_lt_mul_of_pos_right hR0_lt_half (by positivity)
    have hsimp : (K / 2) * (4 / r_w) = 2 * K / r_w := by ring
    have hinner : Foundation.Bessel.R0 K * cwGated E phi - 2 * K / r_w < 0 := by linarith
    exact mul_neg_of_pos_of_neg hη hinner
  · intro hcos1
    unfold shiftedClrDrift cwGated gCap
    rw [hcos1]
    simp only [zero_add, mul_zero, zero_div, sub_zero]
    have h1 : (1 : ℝ) / (1 + 0) * ((3 + 1) / 2) - 1 = 1 := by norm_num
    rw [h1, mul_one]
    have hR0_obs : 0 < Foundation.Bessel.R0 k_obs :=
      Foundation.Rung0.JointCoherenceConvergence.R0_pos_of_pos k_obs hk_obs
    exact mul_pos hη hR0_obs

/-- Warp-Gated Tomlinson Monomodal Origin-Capture Theorem. -/
theorem warp_gated_tomlinson_monomodal_capture
    (g_sw E K_sum kw κ₀ u₀ u_w : ℝ)
    (hgsw : 0 ≤ g_sw) (hE : 0 ≤ E) (hK : 0 ≤ K_sum) (hkw : 0 < kw)
    (hTom : (1 / 2) * g_sw * gCap E * K_sum * kw ^ 2 < κ₀) :
    (1 / 2) * g_sw * gCap E * K_sum * kw * Real.sin (kw * (u₀ - u_w)) - κ₀ * (u_w - u₀) = 0 ↔
      u_w = u₀ := by
  set A : ℝ := (1 / 2) * g_sw * gCap E * K_sum
  have hg_pos : 0 < gCap E := by
    unfold gCap
    exact one_div_pos.mpr (by linarith)
  have hA : 0 ≤ A := by positivity
  constructor
  · intro hgrad
    by_contra hne
    have hpos : 0 < |u_w - u₀| := abs_pos.mpr (sub_ne_zero.mpr hne)
    have hsin_le : |Real.sin (kw * (u₀ - u_w))| ≤ |kw * (u₀ - u_w)| := Real.abs_sin_le_abs
    have habs_arg : |kw * (u₀ - u_w)| = kw * |u_w - u₀| := by
      rw [abs_mul, abs_of_pos hkw, abs_sub_comm]
    have h1 : |A * kw * Real.sin (kw * (u₀ - u_w))| ≤ A * kw ^ 2 * |u_w - u₀| := by
      rw [abs_mul, abs_mul, abs_of_nonneg hA, abs_of_pos hkw]
      have hmul := mul_le_mul_of_nonneg_left hsin_le (mul_nonneg hA hkw.le)
      rw [habs_arg] at hmul
      linarith
    have hκ_pos : 0 < κ₀ := lt_of_le_of_lt (by positivity) hTom
    have h2 : A * kw ^ 2 * |u_w - u₀| < |κ₀ * (u_w - u₀)| := by
      rw [abs_mul, abs_of_pos hκ_pos]
      exact mul_lt_mul_of_pos_right hTom hpos
    have heq_abs : |A * kw * Real.sin (kw * (u₀ - u_w))| = |κ₀ * (u_w - u₀)| := by
      have hrew : A * kw * Real.sin (kw * (u₀ - u_w)) = κ₀ * (u_w - u₀) :=
        sub_eq_zero.mp (by simpa [A, mul_assoc] using hgrad)
      rw [hrew]
    linarith
  · intro hu
    subst hu
    simp

/-- Exact Arithmetic Proof of `+1` Frenkel–Kontorova Phase-Slip Prime-Silence Breakdown. -/
theorem fk_unit_phase_slip_turns_odd_primes_even_composite
    (p : ℕ) (hp : Nat.Prime p) (hodd : p ≠ 2) :
    2 ∣ (p + 1) ∧
    ¬ Nat.Prime (p + 1) ∧
    ∃ m : ℕ, 2 ≤ m ∧ p + 1 = 2 * m ∧
      Real.log (2 : ℝ) + Real.log (m : ℝ) = Real.log ((p + 1 : ℕ) : ℝ) := by
  have hdvd : 2 ∣ (p + 1) := by
    rcases hp.eq_two_or_odd with rfl | h1
    · exact (hodd rfl).elim
    · omega
  rcases hdvd with ⟨m, hm_eq⟩
  have hm2 : 2 ≤ m := by
    have h2 := hp.two_le
    omega
  have hnot_pr : ¬ Nat.Prime (p + 1) := by
    intro hpr
    rcases hpr.eq_one_or_self_of_dvd 2 ⟨m, hm_eq⟩ with h | h <;> omega
  refine ⟨⟨m, hm_eq⟩, hnot_pr, m, hm2, hm_eq, ?_⟩
  have h2r : (0 : ℝ) < (2 : ℝ) := by norm_num
  have hmr : (0 : ℝ) < (m : ℝ) := by positivity
  rw [← Real.log_mul h2r.ne' hmr.ne', hm_eq, Nat.cast_mul]
  norm_num

/-- Post-Re-Anneal Channel-Weighted State-Damped & Warp-Stiffness-Damped 8-Sector Autonomous Ascent (`MonotoneOn`). -/
theorem prefreeze_channel_weighted_stiff_damped_autonomous_ascent {E_cnt W M_op : ℕ}
    (r_e r_w η_e η_w η_uw0 γ_damp g_sw k_obs T_auto T_end : ℝ)
    (hre : 0 < r_e) (hrw : 0 < r_w) (hηe : 0 ≤ η_e) (hηw : 0 ≤ η_w)
    (hηuw : 0 ≤ η_uw0) (hγ : 0 ≤ γ_damp) (hgsw : 0 ≤ g_sw) (hk_obs : 0 ≤ k_obs)
    (w_e : Fin E_cnt → ℝ) (hw_nn : ∀ e, 0 ≤ w_e e)
    (η_lam0 : Fin M_op → ℝ) (hηlam_nn : ∀ o, 0 ≤ η_lam0 o)
    (γ_stiff g_lam : ℝ → Fin M_op → ℝ)
    (hγ_stiff_nn : ∀ t ∈ Set.Icc T_auto T_end, ∀ o, 0 ≤ γ_stiff t o)
    (F_wc D_rest g_uw : ℝ → ℝ)
    (c_e K_e : ℝ → Fin E_cnt → ℝ)
    (c_w K_w : ℝ → Fin W → ℝ)
    (hDrest : ∀ t ∈ Set.Icc T_auto T_end, 0 ≤ D_rest t)
    (hKe_pos : ∀ t ∈ Set.Icc T_auto T_end, ∀ e, 0 < K_e t e)
    (hKw_pos : ∀ t ∈ Set.Icc T_auto T_end, ∀ i, 0 < K_w t i)
    (hF_deriv : ∀ t ∈ Set.Icc T_auto T_end, HasDerivAt F_wc
      (D_rest t +
        (∑ o : Fin M_op, (η_lam0 o / (1 + γ_stiff t o)) * (g_lam t o) ^ 2) +
        (η_uw0 / (1 + γ_damp * (∑ i : Fin W, K_w t i) ^ 2)) * (g_uw t) ^ 2 +
        (∑ e : Fin E_cnt,
          w_e e * (c_e t e - shiftedClrSlope r_e k_obs (K_e t e)) *
            shiftedClrDrift η_e r_e k_obs (c_e t e) (K_e t e)) +
        g_sw * (∑ i : Fin W,
          (c_w t i - shiftedClrSlope r_w k_obs (K_w t i)) *
            shiftedClrDrift η_w r_w k_obs (c_w t i) (K_w t i))) t) :
    MonotoneOn F_wc (Set.Icc T_auto T_end) := by
  have hcont : ContinuousOn F_wc (Set.Icc T_auto T_end) := fun t ht =>
    (hF_deriv t ht).continuousAt.continuousWithinAt
  have hderiv_nn : ∀ t ∈ interior (Set.Icc T_auto T_end), 0 ≤ deriv F_wc t := by
    intro t ht
    have hmem : t ∈ Set.Icc T_auto T_end := interior_subset ht
    rw [(hF_deriv t hmem).deriv]
    have h1 := hDrest t hmem
    have hlam_nn : 0 ≤ ∑ o : Fin M_op, (η_lam0 o / (1 + γ_stiff t o)) * (g_lam t o) ^ 2 := by
      refine Finset.sum_nonneg fun o _ => ?_
      have hden_o : 0 < 1 + γ_stiff t o := by linarith [hγ_stiff_nn t hmem o]
      have hη_o := hηlam_nn o
      positivity
    have huw_nn : 0 ≤ (η_uw0 / (1 + γ_damp * (∑ i : Fin W, K_w t i) ^ 2)) * (g_uw t) ^ 2 := by
      have hden_uw : 0 < 1 + γ_damp * (∑ i : Fin W, K_w t i) ^ 2 := by positivity
      positivity
    have h_edge : 0 ≤ ∑ e : Fin E_cnt,
        w_e e * (c_e t e - shiftedClrSlope r_e k_obs (K_e t e)) *
          shiftedClrDrift η_e r_e k_obs (c_e t e) (K_e t e) := by
      refine Finset.sum_nonneg fun e _ => ?_
      have hKt : 0 < K_e t e + k_obs := by linarith [hKe_pos t hmem e]
      have hR : 0 < Foundation.Bessel.R0 (K_e t e + k_obs) :=
        Foundation.Rung0.JointCoherenceConvergence.R0_pos_of_pos _ hKt
      have hw := hw_nn e
      unfold shiftedClrDrift shiftedClrSlope
      have hrew : w_e e * (c_e t e - 2 * K_e t e / (r_e * Foundation.Bessel.R0 (K_e t e + k_obs))) *
          (η_e * (Foundation.Bessel.R0 (K_e t e + k_obs) * c_e t e - 2 * K_e t e / r_e)) =
          w_e e * η_e * Foundation.Bessel.R0 (K_e t e + k_obs) *
            (c_e t e - 2 * K_e t e / (r_e * Foundation.Bessel.R0 (K_e t e + k_obs))) ^ 2 := by
        field_simp [hre.ne', hR.ne']
      rw [hrew]
      positivity
    have h_wave : 0 ≤ ∑ i : Fin W,
        (c_w t i - shiftedClrSlope r_w k_obs (K_w t i)) *
          shiftedClrDrift η_w r_w k_obs (c_w t i) (K_w t i) := by
      refine Finset.sum_nonneg fun i _ => ?_
      have hKt : 0 < K_w t i + k_obs := by linarith [hKw_pos t hmem i]
      have hR : 0 < Foundation.Bessel.R0 (K_w t i + k_obs) :=
        Foundation.Rung0.JointCoherenceConvergence.R0_pos_of_pos _ hKt
      unfold shiftedClrDrift shiftedClrSlope
      have hrew : (c_w t i - 2 * K_w t i / (r_w * Foundation.Bessel.R0 (K_w t i + k_obs))) *
          (η_w * (Foundation.Bessel.R0 (K_w t i + k_obs) * c_w t i - 2 * K_w t i / r_w)) =
          η_w * Foundation.Bessel.R0 (K_w t i + k_obs) *
            (c_w t i - 2 * K_w t i / (r_w * Foundation.Bessel.R0 (K_w t i + k_obs))) ^ 2 := by
        field_simp [hrw.ne', hR.ne']
      rw [hrew]
      positivity
    nlinarith [mul_nonneg hgsw h_wave]
  exact monotoneOn_of_deriv_nonneg (convex_Icc T_auto T_end) hcont
    (fun t ht => (hF_deriv t (interior_subset ht)).differentiableAt.differentiableWithinAt)
    hderiv_nn

/-! ## Section 3: High-Finesse Airy Blind Carrier Phase-Lock Polishing, Sum-Frequency Coherence & 3-Rung Horizon -/

/-- Exact Cancellation-Free Half-Angle Fabry–Pérot Airy Denominator Identity. -/
theorem airy_half_angle_denominator_identity (γ theta : ℝ) :
    1 - 2 * γ * Real.cos theta + γ ^ 2 = (1 - γ) ^ 2 + 4 * γ * Real.sin (theta / 2) ^ 2 := by
  have h2 : theta = theta / 2 + theta / 2 := by ring
  have hc : Real.cos theta = Real.cos (theta / 2) ^ 2 - Real.sin (theta / 2) ^ 2 := by
    rw [h2, Real.cos_add]
    ring
  have hsc : Real.sin (theta / 2) ^ 2 + Real.cos (theta / 2) ^ 2 = 1 :=
    Real.sin_sq_add_cos_sq (theta / 2)
  rw [hc]
  nlinarith

/-- Lossless Fabry–Pérot Airy cavity transmittance `(1 - γ)² / ((1 - γ)² + 4 γ sin²(θ / 2))`. -/
def airyTrans (γ theta : ℝ) : ℝ :=
  (1 - γ) ^ 2 / ((1 - γ) ^ 2 + 4 * γ * Real.sin (theta / 2) ^ 2)

/-- Zero-DC Fabry–Pérot Airy cavity alignment kernel
`A₀(γ, θ) = (1 - γ)(cos θ - γ) / ((1 - γ)² + 4 γ sin²(θ / 2))`. -/
def airyZeroDC (γ theta : ℝ) : ℝ :=
  ((1 - γ) * (Real.cos theta - γ)) / ((1 - γ) ^ 2 + 4 * γ * Real.sin (theta / 2) ^ 2)

/-- Exact analytical phase derivative of `airyZeroDC`:
`∂A₀(γ, θ)/∂θ = -(1 - γ)(1 - γ²) sin θ / ((1 - γ)² + 4 γ sin²(θ / 2))²`. -/
def airyZeroDCDeriv (γ theta : ℝ) : ℝ :=
  -((1 - γ) * (1 - γ ^ 2) * Real.sin theta) / ((1 - γ) ^ 2 + 4 * γ * Real.sin (theta / 2) ^ 2) ^ 2

/-- High-Finesse Fabry–Pérot Airy Blind Carrier Phase-Lock Derivative & Non-Integer Defect Extinction Law (`R-J11 Organ 2`):
For `0 < γ < 1`:
(1) Exact Phase-Lock Derivative: `HasDerivAt (airyZeroDC γ) (airyZeroDCDeriv γ θ) θ`.
(2) Integer Resonator Equilibrium: For every `d : ℤ`, `airyZeroDC γ (2π d) = 1` and `airyZeroDCDeriv γ (2π d) = 0`.
(3) Strict Restoring Phase-Lock Sign: `sin θ > 0 → airyZeroDCDeriv γ θ < 0` and `sin θ < 0 → airyZeroDCDeriv γ θ > 0`.
(4) Non-Integer Defect Extinction: Whenever `cos θ ≤ γ` (e.g. `|δd| ≥ 0.08` at `γ = 0.92`), `airyZeroDC γ θ ≤ 0`
    and unshifted Foundation `CliffordCLR` strictly starves the defect bond (`shiftedClrDrift η r_car 0 (airyZeroDC γ θ) K < 0`
    for all `η, r_car, K > 0`). -/
theorem airy_zero_dc_phase_lock_derivative_and_defect_extinction
    (γ theta η r_car K : ℝ) (d : ℤ)
    (hγ0 : 0 < γ) (hγ1 : γ < 1)
    (hη : 0 < η) (hrc : 0 < r_car) (hK : 0 < K) :
    HasDerivAt (airyZeroDC γ) (airyZeroDCDeriv γ theta) theta ∧
    (airyZeroDC γ (2 * Real.pi * (d : ℝ)) = 1 ∧ airyZeroDCDeriv γ (2 * Real.pi * (d : ℝ)) = 0) ∧
    ((0 < Real.sin theta → airyZeroDCDeriv γ theta < 0) ∧
      (Real.sin theta < 0 → 0 < airyZeroDCDeriv γ theta)) ∧
    (Real.cos theta ≤ γ →
      airyZeroDC γ theta ≤ 0 ∧
      shiftedClrDrift η r_car 0 (airyZeroDC γ theta) K < 0) := by
  have homg : 0 < 1 - γ := by linarith
  have homg2 : 0 < 1 - γ ^ 2 := by nlinarith
  have hden_half : 0 < (1 - γ) ^ 2 + 4 * γ * Real.sin (theta / 2) ^ 2 := by positivity
  have hden_cos : 0 < 1 - 2 * γ * Real.cos theta + γ ^ 2 := by
    rw [airy_half_angle_denominator_identity]
    exact hden_half
  refine ⟨?_, ?_, ?_, ?_⟩
  · have hfun : airyZeroDC γ =
        fun x : ℝ => ((1 - γ) * (Real.cos x - γ)) / (1 - 2 * γ * Real.cos x + γ ^ 2) := by
      ext x
      unfold airyZeroDC
      rw [airy_half_angle_denominator_identity]
    rw [hfun]
    have hcos_d : HasDerivAt Real.cos (-Real.sin theta) theta := Real.hasDerivAt_cos theta
    have hf : HasDerivAt (fun x : ℝ => (1 - γ) * (Real.cos x - γ))
        ((1 - γ) * (-Real.sin theta)) theta :=
      (hcos_d.sub_const γ).const_mul (1 - γ)
    have hg : HasDerivAt (fun x : ℝ => 1 - 2 * γ * Real.cos x + γ ^ 2)
        (2 * γ * Real.sin theta) theta := by
      have h1 : HasDerivAt (fun x : ℝ => 2 * γ * Real.cos x) (2 * γ * (-Real.sin theta)) theta :=
        hcos_d.const_mul (2 * γ)
      have h2 : HasDerivAt (fun x : ℝ => 1 - 2 * γ * Real.cos x) (-(2 * γ * (-Real.sin theta))) theta :=
        h1.const_sub 1
      convert h2.add_const (γ ^ 2) using 1
      ring
    have hdiv := hf.div hg hden_cos.ne'
    convert hdiv using 1
    unfold airyZeroDCDeriv
    rw [← airy_half_angle_denominator_identity]
    field_simp [hden_cos.ne']
    ring
  · have hrew : 2 * Real.pi * (d : ℝ) = (d : ℝ) * (2 * Real.pi) := by ring
    have hcos1 : Real.cos (2 * Real.pi * (d : ℝ)) = 1 := by
      rw [hrew]; exact Real.cos_int_mul_two_pi d
    have hsin0 : Real.sin (2 * Real.pi * (d : ℝ)) = 0 := by
      rw [hrew]
      have hper : Real.sin ((d : ℝ) * (2 * Real.pi)) = Real.sin (0 + (d : ℝ) * (2 * Real.pi)) := by simp
      rw [hper, Real.sin_add_int_mul_two_pi, Real.sin_zero]
    refine ⟨?_, ?_⟩
    · unfold airyZeroDC
      rw [← airy_half_angle_denominator_identity, hcos1]
      have hden1 : 1 - 2 * γ * 1 + γ ^ 2 = (1 - γ) ^ 2 := by ring
      rw [hden1]
      field_simp [homg.ne']
    · unfold airyZeroDCDeriv
      rw [hsin0]
      simp
  · have hden2 : 0 < ((1 - γ) ^ 2 + 4 * γ * Real.sin (theta / 2) ^ 2) ^ 2 := sq_pos_of_pos hden_half
    have hcoef : 0 < (1 - γ) * (1 - γ ^ 2) := mul_pos homg homg2
    refine ⟨fun hsp => ?_, fun hsn => ?_⟩
    · unfold airyZeroDCDeriv
      exact div_neg_of_neg_of_pos (neg_neg_of_pos (mul_pos hcoef hsp)) hden2
    · unfold airyZeroDCDeriv
      have hneg : (1 - γ) * (1 - γ ^ 2) * Real.sin theta < 0 := mul_neg_of_pos_of_neg hcoef hsn
      exact div_pos (neg_pos.mpr hneg) hden2
  · intro hdef
    have hle0 : airyZeroDC γ theta ≤ 0 := by
      unfold airyZeroDC
      have hnum_le : (1 - γ) * (Real.cos theta - γ) ≤ 0 :=
        mul_nonpos_of_nonneg_of_nonpos homg.le (by linarith)
      exact div_nonpos_of_nonpos_of_nonneg hnum_le hden_half.le
    refine ⟨hle0, ?_⟩
    unfold shiftedClrDrift
    simp only [add_zero]
    have hR0 : 0 < Foundation.Bessel.R0 K :=
      Foundation.Rung0.JointCoherenceConvergence.R0_pos_of_pos K hK
    have h1 : Foundation.Bessel.R0 K * airyZeroDC γ theta ≤ 0 :=
      mul_nonpos_of_nonneg_of_nonpos hR0.le hle0
    have h2 : 0 < 2 * K / r_car := by positivity
    exact mul_neg_of_pos_of_neg hη (by linarith)

/-- Sum-Frequency Carrier-Wobble Non-Cancellation & Quadratic High-Frequency Phase-Loss Bound (`R-J11 Organ 2`):
When every inferred logarithmic length shifts additively by `Δu` (`u ↦ u + Δu` under relative carrier
wobble `ω_est = ω_true (1 + δ)`):
(1) Non-Cancellation on `m`-Factor Composites (`m = u_factors.length`): If `u_factors.sum = u_X`, then
    `(u_X + Δu) - (u_factors.map (fun u => u + Δu)).sum = -(((u_factors.length : ℝ) - 1) * Δu)`
    (cancelling identically at `m = 1`, while leaving residual shift `-(m - 1) Δu` for all `m ≥ 2`).
(2) Exact Two-Sided Trigonometric Phase-Loss Bound: For all `φ : ℝ`, `0 ≤ 1 - cos φ ≤ φ² / 2`.
(3) Quadratic Polishing Gain (`1 / κ²`): Whenever Airy carrier polishing tightens `|Δu_pol| ≤ |Δu_raw| / κ`
    (`κ > 0`), the high-frequency echo phase loss at frequency `γ_freq` satisfies
    `1 - cos (γ_freq * ((u_factors.length : ℝ) - 1) * Δu_pol) ≤ ((γ_freq * ((u_factors.length : ℝ) - 1) * Δu_raw)² / 2) / κ²`. -/
theorem sum_frequency_carrier_wobble_phase_coherence_bound
    (u_factors : List ℝ) (u_X Δu_raw Δu_pol γ_freq κ : ℝ)
    (hsum : u_factors.sum = u_X) (hκ : 0 < κ)
    (h_polish : |Δu_pol| ≤ |Δu_raw| / κ) :
    ((u_X + Δu_raw) - (u_factors.map (fun u : ℝ => u + Δu_raw)).sum =
      -(((u_factors.length : ℝ) - 1) * Δu_raw)) ∧
    (∀ φ : ℝ, 0 ≤ 1 - Real.cos φ ∧ 1 - Real.cos φ ≤ φ ^ 2 / 2) ∧
    (1 - Real.cos (γ_freq * ((u_factors.length : ℝ) - 1) * Δu_pol) ≤
      ((γ_freq * ((u_factors.length : ℝ) - 1) * Δu_raw) ^ 2 / 2) / κ ^ 2) := by
  have hmap_sum : ∀ (L : List ℝ) (d : ℝ),
      (L.map (fun u : ℝ => u + d)).sum = L.sum + (L.length : ℝ) * d := by
    intro L d
    induction L with
    | nil => simp
    | cons a tl ih =>
        simp only [List.map_cons, List.sum_cons, List.length_cons, ih]
        push_cast
        ring
  have hcos_bound : ∀ φ : ℝ, 0 ≤ 1 - Real.cos φ ∧ 1 - Real.cos φ ≤ φ ^ 2 / 2 := by
    intro φ
    refine ⟨by linarith [Real.cos_le_one φ], ?_⟩
    have hid := airy_half_angle_denominator_identity 1 φ
    have h1 : 1 - Real.cos φ = 2 * Real.sin (φ / 2) ^ 2 := by linarith
    rw [h1]
    have hsin : |Real.sin (φ / 2)| ≤ |φ / 2| := Real.abs_sin_le_abs
    have hsq : Real.sin (φ / 2) ^ 2 ≤ (φ / 2) ^ 2 := by
      have hmul := mul_le_mul hsin hsin (abs_nonneg _) (abs_nonneg _)
      rw [abs_mul_abs_self, abs_mul_abs_self, ← sq, ← sq] at hmul
      exact hmul
    linarith
  refine ⟨?_, hcos_bound, ?_⟩
  · rw [hmap_sum u_factors Δu_raw, hsum]
    ring
  · set c_m : ℝ := γ_freq * ((u_factors.length : ℝ) - 1)
    have hb := (hcos_bound (c_m * Δu_pol)).2
    have h_abs : |c_m * Δu_pol| ≤ |c_m * Δu_raw| / κ := by
      rw [abs_mul c_m Δu_pol, abs_mul c_m Δu_raw]
      have hm := mul_le_mul_of_nonneg_left h_polish (abs_nonneg c_m)
      linarith [show |c_m| * (|Δu_raw| / κ) = (|c_m| * |Δu_raw|) / κ by ring]
    have h_sq : (c_m * Δu_pol) ^ 2 ≤ (c_m * Δu_raw) ^ 2 / κ ^ 2 := by
      have hm := mul_le_mul h_abs h_abs (abs_nonneg _) (div_nonneg (abs_nonneg _) hκ.le)
      have hrew : (|c_m * Δu_raw| / κ) * (|c_m * Δu_raw| / κ) = |c_m * Δu_raw| ^ 2 / κ ^ 2 := by ring
      rw [abs_mul_abs_self, ← sq, hrew, sq_abs] at hm
      exact hm
    have h_half : (c_m * Δu_pol) ^ 2 / 2 ≤ ((c_m * Δu_raw) ^ 2 / 2) / κ ^ 2 := by
      have hrew : ((c_m * Δu_raw) ^ 2 / 2) / κ ^ 2 = ((c_m * Δu_raw) ^ 2 / κ ^ 2) / 2 := by ring
      rw [hrew]
      linarith
    exact le_trans hb h_half

/-- Wave-Train-Bracketed Resonator-Anchored Pull-In & High-Finesse Airy Detuning Law. -/
theorem bracketed_resonator_pull_in_isolates_shifted_medium_and_airy_detuning
    (om1 om2 om_train δ_drift δ_pull γ theta_det M : ℝ) (d : ℤ)
    (hom2 : 0 < om2) (hd_nn : 0 ≤ δ_drift) (hp_pos : 0 < δ_pull) (hp_lt1 : δ_pull < 1)
    (h_pull_dom : δ_drift * (1 + δ_pull) < δ_pull)
    (h_train_err : |om_train - om2| ≤ δ_drift * om2)
    (h_shift_sep : (δ_drift + δ_pull * (1 + δ_drift)) * om2 < |om1 - om2|)
    (_hγ0 : 0 < γ) (hγ1 : γ < 1) (hM : 0 < M)
    (h_detune : (1 - γ) ^ 2 * M < 2 * γ * (1 - Real.cos theta_det)) :
    (om_train * (1 - δ_pull) < om2 ∧ om2 < om_train * (1 + δ_pull)) ∧
    (om1 < om_train * (1 - δ_pull) ∨ om_train * (1 + δ_pull) < om1) ∧
    airyTrans γ (2 * Real.pi * (d : ℝ)) = 1 ∧
    airyTrans γ theta_det < 1 / (1 + M) := by
  have htr_bounds := abs_sub_le_iff.mp h_train_err
  have htr_lo : (1 - δ_drift) * om2 ≤ om_train := by linarith [htr_bounds.2]
  have htr_hi : om_train ≤ (1 + δ_drift) * om2 := by linarith [htr_bounds.1]
  have h_in_lo : om_train * (1 - δ_pull) < om2 := by
    have h1 : om_train * (1 - δ_pull) ≤ (1 + δ_drift) * om2 * (1 - δ_pull) :=
      mul_le_mul_of_nonneg_right htr_hi (by linarith)
    have h2 : (1 + δ_drift) * (1 - δ_pull) < 1 := by nlinarith
    have h3 : (1 + δ_drift) * om2 * (1 - δ_pull) < 1 * om2 := by
      have hrw : (1 + δ_drift) * om2 * (1 - δ_pull) = ((1 + δ_drift) * (1 - δ_pull)) * om2 := by ring
      rw [hrw]
      exact mul_lt_mul_of_pos_right h2 hom2
    linarith
  have h_in_hi : om2 < om_train * (1 + δ_pull) := by
    have h1 : (1 - δ_drift) * om2 * (1 + δ_pull) ≤ om_train * (1 + δ_pull) :=
      mul_le_mul_of_nonneg_right htr_lo (by linarith)
    have h2 : 1 < (1 - δ_drift) * (1 + δ_pull) := by nlinarith
    have h3 : 1 * om2 < (1 - δ_drift) * om2 * (1 + δ_pull) := by
      have hrw : (1 - δ_drift) * om2 * (1 + δ_pull) = ((1 - δ_drift) * (1 + δ_pull)) * om2 := by ring
      rw [hrw]
      exact mul_lt_mul_of_pos_right h2 hom2
    linarith
  refine ⟨⟨h_in_lo, h_in_hi⟩, ?_, ?_, ?_⟩
  · by_contra hnot
    rw [not_or, not_lt, not_lt] at hnot
    have habs1 : |om1 - om_train| ≤ δ_pull * om_train := by
      rw [abs_sub_le_iff]
      constructor <;> linarith [hnot.1, hnot.2]
    have habs2 : δ_pull * om_train ≤ δ_pull * (1 + δ_drift) * om2 := by
      have hm := mul_le_mul_of_nonneg_left htr_hi hp_pos.le
      linarith
    have htri : |om1 - om2| ≤ |om1 - om_train| + |om_train - om2| := by
      have hrew : om1 - om2 = (om1 - om_train) + (om_train - om2) := by ring
      rw [hrew]
      exact abs_add_le _ _
    linarith
  · unfold airyTrans
    rw [← airy_half_angle_denominator_identity]
    have hcos1 : Real.cos (2 * Real.pi * (d : ℝ)) = 1 := by
      have hrw : 2 * Real.pi * (d : ℝ) = (d : ℝ) * (2 * Real.pi) := by ring
      rw [hrw]
      exact Real.cos_int_mul_two_pi d
    rw [hcos1]
    have hden_eq : 1 - 2 * γ * 1 + γ ^ 2 = (1 - γ) ^ 2 := by ring
    rw [hden_eq]
    have hnum_pos : 0 < (1 - γ) ^ 2 := sq_pos_of_ne_zero (by linarith)
    exact div_self hnum_pos.ne'
  · unfold airyTrans
    rw [← airy_half_angle_denominator_identity]
    have hnum_pos : 0 < (1 - γ) ^ 2 := sq_pos_of_ne_zero (by linarith)
    have h1M_pos : 0 < 1 + M := by linarith
    have hden_id : 1 - 2 * γ * Real.cos theta_det + γ ^ 2 =
        (1 - γ) ^ 2 + 2 * γ * (1 - Real.cos theta_det) := by ring
    have hden_gt : (1 - γ) ^ 2 * (1 + M) < 1 - 2 * γ * Real.cos theta_det + γ ^ 2 := by
      rw [hden_id]
      linarith
    have hden_pos : 0 < 1 - 2 * γ * Real.cos theta_det + γ ^ 2 :=
      lt_trans (mul_pos hnum_pos h1M_pos) hden_gt
    rw [div_lt_div_iff₀ hden_pos h1M_pos]
    nlinarith

/-- Blind Cloud Carrier Scale Cancellation Law. -/
theorem blind_cloud_carrier_scale_cancellation
    (lam0 d_a r_v : ℝ) (hlam : 0 < lam0) (hda : 0 < d_a) :
    let L_a : ℝ := d_a * lam0
    let om_cloud : ℝ := 2 * Real.pi / lam0
    let lam_est : ℝ := 2 * Real.pi / om_cloud
    lam_est = lam0 ∧
    Real.log (L_a / lam_est) = Real.log d_a ∧
    (lam_est * r_v) / L_a = r_v / d_a := by
  intro L_a om_cloud lam_est
  have hpi : 2 * Real.pi ≠ 0 := by positivity
  have hle : lam_est = lam0 := by
    dsimp only [lam_est, om_cloud]
    field_simp [hlam.ne', hpi]
  refine ⟨hle, ?_, ?_⟩
  · dsimp only [L_a]
    rw [hle, mul_div_cancel_right₀ d_a hlam.ne']
  · dsimp only [L_a]
    rw [hle]
    field_simp [hlam.ne', hda.ne']

/-- Helper lemma: the sum of logarithms of positive natural numbers equals the logarithm of their product. -/
lemma sum_log_eq_log_prod_rj11 (M : List ℕ) (hM_pos : ∀ p ∈ M, 0 < p) :
    (M.map (fun p : ℕ => Real.log (p : ℝ))).sum = Real.log ((M.prod : ℕ) : ℝ) := by
  induction M with
  | nil => simp
  | cons a tl ih =>
      have ha_pos : 0 < a := hM_pos a (by simp)
      have htl_pos : ∀ p ∈ tl, 0 < p := fun p hp => hM_pos p (by simp [hp])
      have htl_prod_pos : 0 < tl.prod := List.prod_pos htl_pos
      simp only [List.map_cons, List.sum_cons, List.prod_cons]
      rw [ih htl_pos]
      have ha_r : (0 : ℝ) < (a : ℝ) := by exact_mod_cast ha_pos
      have htl_r : (0 : ℝ) < ((tl.prod : ℕ) : ℝ) := by exact_mod_cast htl_prod_pos
      rw [Nat.cast_mul]
      exact (Real.log_mul ha_r.ne' htl_r.ne').symm

/-- Helper lemma: exponentiating the sum of logarithms of a positive natural list recovers the product. -/
lemma prod_eq_of_sum_log_eq_rj11 (L : List ℕ) (n : ℕ)
    (hL_pos : ∀ p ∈ L, 0 < p) (hn_pos : 0 < n)
    (hsum : (L.map (fun p : ℕ => Real.log (p : ℝ))).sum = Real.log (n : ℝ)) :
    L.prod = n := by
  have hprod_pos : 0 < L.prod := List.prod_pos hL_pos
  rw [sum_log_eq_log_prod_rj11 L hL_pos] at hsum
  have h1 : (0 : ℝ) < ((L.prod : ℕ) : ℝ) := by exact_mod_cast hprod_pos
  have h2 : (0 : ℝ) < (n : ℝ) := by exact_mod_cast hn_pos
  have heq_r : ((L.prod : ℕ) : ℝ) = (n : ℝ) :=
    Real.log_injOn_pos (Set.mem_Ioi.mpr h1) (Set.mem_Ioi.mpr h2) hsum
  exact_mod_cast heq_r

/-- Exact `D_max`-Smoothness Horizon Theorem for Multi-Bounce Logarithmic Dirichlet Cavities. -/
theorem dmax_smooth_multi_bounce_horizon_iff_rj11 (D_max n : ℕ) (hn2 : 2 ≤ n) :
    (∃ L : List ℕ, 2 ≤ L.length ∧ (∀ p ∈ L, Nat.Prime p ∧ p ≤ D_max) ∧
      (L.map (fun p : ℕ => Real.log (p : ℝ))).sum = Real.log (n : ℝ)) ↔
    (¬ Nat.Prime n ∧ ∀ p : ℕ, Nat.Prime p → p ∣ n → p ≤ D_max) := by
  have hn_pos : 0 < n := by omega
  constructor
  · rintro ⟨L, hlen, hL_pr, hsum⟩
    have hL_pos : ∀ p ∈ L, 0 < p := fun p hp => (hL_pr p hp).1.pos
    have hprod : L.prod = n := prod_eq_of_sum_log_eq_rj11 L n hL_pos hn_pos hsum
    refine ⟨?_, ?_⟩
    · intro hprime
      rcases L with _ | ⟨a, _ | ⟨b, tl⟩⟩
      · simp at hlen
      · simp at hlen
      · simp only [List.prod_cons] at hprod
        have ha_pr : Nat.Prime a := (hL_pr a (by simp)).1
        have hb_pr : Nat.Prime b := (hL_pr b (by simp)).1
        have htl_pos : 0 < tl.prod := List.prod_pos (fun q hq => hL_pos q (by simp [hq]))
        have ha_dvd : a ∣ n := ⟨b * tl.prod, hprod.symm⟩
        rcases hprime.eq_one_or_self_of_dvd a ha_dvd with rfl | rfl
        · exact ha_pr.ne_one rfl
        · have hb_gt1 : 1 < b * tl.prod := by
            have hb2 := hb_pr.two_le
            nlinarith
          nlinarith [ha_pr.pos]
    · intro p hp hdvd
      rw [← hprod] at hdvd
      rcases hp.prime.dvd_prod_iff.mp hdvd with ⟨q, hq_mem, hp_dvd_q⟩
      have hq_pr : Nat.Prime q := (hL_pr q hq_mem).1
      have hq_le : q ≤ D_max := (hL_pr q hq_mem).2
      rcases hq_pr.eq_one_or_self_of_dvd p hp_dvd_q with rfl | h_eq
      · exact (hp.ne_one rfl).elim
      · omega
  · rintro ⟨hnot_pr, hsmooth⟩
    refine ⟨n.primeFactorsList, ?_, ?_, ?_⟩
    · have hne_nil : n.primeFactorsList ≠ [] := by
        intro hnil
        have : n = 0 ∨ n = 1 := (Nat.primeFactorsList_eq_nil n).mp hnil
        omega
      rcases hlist : n.primeFactorsList with _ | ⟨a, _ | ⟨b, tl⟩⟩
      · exact (hne_nil hlist).elim
      · have hprod := Nat.prod_primeFactorsList (by omega : n ≠ 0)
        rw [hlist] at hprod
        simp at hprod
        have ha_mem : a ∈ n.primeFactorsList := by simp [hlist]
        have ha_pr : Nat.Prime a := Nat.prime_of_mem_primeFactorsList ha_mem
        rw [hprod] at ha_pr
        exact (hnot_pr ha_pr).elim
      · simp
    · intro p hp_mem
      have hp_pr : Nat.Prime p := Nat.prime_of_mem_primeFactorsList hp_mem
      have hp_dvd : p ∣ n := Nat.dvd_of_mem_primeFactorsList hp_mem
      exact ⟨hp_pr, hsmooth p hp_pr hp_dvd⟩
    · have hprod : n.primeFactorsList.prod = n := Nat.prod_primeFactorsList (by omega)
      have hpos_list : ∀ p ∈ n.primeFactorsList, 0 < p :=
        fun p hp => (Nat.prime_of_mem_primeFactorsList hp).pos
      rw [sum_log_eq_log_prod_rj11 n.primeFactorsList hpos_list, hprod]

/-- Smoothness-Horizon Expansion Theorem (`D₁ ≤ D₂`). -/
theorem horizon_expansion_rescues_intermediate_band
    (D₁ D₂ n q : ℕ) (h12 : D₁ ≤ D₂) (hn2 : 2 ≤ n)
    (hcomp : ¬ Nat.Prime n)
    (hsmooth2 : ∀ p : ℕ, Nat.Prime p → p ∣ n → p ≤ D₂)
    (hq_pr : Nat.Prime q) (hq_dvd : q ∣ n) (hq_gt : D₁ < q) :
    (¬ ∃ L : List ℕ, 2 ≤ L.length ∧ (∀ p ∈ L, Nat.Prime p ∧ p ≤ D₁) ∧
      (L.map (fun p : ℕ => Real.log (p : ℝ))).sum = Real.log (n : ℝ)) ∧
    (∃ L : List ℕ, 2 ≤ L.length ∧ (∀ p ∈ L, Nat.Prime p ∧ p ≤ D₂) ∧
      (L.map (fun p : ℕ => Real.log (p : ℝ))).sum = Real.log (n : ℝ)) ∧
    (∀ m : ℕ, 2 ≤ m →
      (∃ L : List ℕ, 2 ≤ L.length ∧ (∀ p ∈ L, Nat.Prime p ∧ p ≤ D₁) ∧
        (L.map (fun p : ℕ => Real.log (p : ℝ))).sum = Real.log (m : ℝ)) →
      (∃ L : List ℕ, 2 ≤ L.length ∧ (∀ p ∈ L, Nat.Prime p ∧ p ≤ D₂) ∧
        (L.map (fun p : ℕ => Real.log (p : ℝ))).sum = Real.log (m : ℝ))) := by
  refine ⟨?_, ?_, ?_⟩
  · intro hex1
    have hsm1 := ((dmax_smooth_multi_bounce_horizon_iff_rj11 D₁ n hn2).mp hex1).2
    have hle : q ≤ D₁ := hsm1 q hq_pr hq_dvd
    omega
  · exact (dmax_smooth_multi_bounce_horizon_iff_rj11 D₂ n hn2).mpr ⟨hcomp, hsmooth2⟩
  · intro m hm2 ⟨L, hlen, hL1, hsum⟩
    exact ⟨L, hlen, fun p hp => ⟨(hL1 p hp).1, le_trans (hL1 p hp).2 h12⟩, hsum⟩

/-- Concrete Machine-Checked Three-Rung Gate-4 Horizon-Ladder Witnesses (`D_max = 53 → 67 → 83`). -/
theorem three_rung_horizon_ladder_53_67_83_witnesses :
    (¬ Nat.Prime 3599 ∧
      (¬ ∃ L : List ℕ, 2 ≤ L.length ∧ (∀ p ∈ L, Nat.Prime p ∧ p ≤ 53) ∧
        (L.map (fun p : ℕ => Real.log (p : ℝ))).sum = Real.log (3599 : ℝ)) ∧
      (∃ L : List ℕ, 2 ≤ L.length ∧ (∀ p ∈ L, Nat.Prime p ∧ p ≤ 67) ∧
        (L.map (fun p : ℕ => Real.log (p : ℝ))).sum = Real.log (3599 : ℝ))) ∧
    (¬ Nat.Prime 5041 ∧
      (¬ ∃ L : List ℕ, 2 ≤ L.length ∧ (∀ p ∈ L, Nat.Prime p ∧ p ≤ 67) ∧
        (L.map (fun p : ℕ => Real.log (p : ℝ))).sum = Real.log (5041 : ℝ)) ∧
      (∃ L : List ℕ, 2 ≤ L.length ∧ (∀ p ∈ L, Nat.Prime p ∧ p ≤ 83) ∧
        (L.map (fun p : ℕ => Real.log (p : ℝ))).sum = Real.log (5041 : ℝ))) ∧
    (¬ Nat.Prime 5183 ∧
      (¬ ∃ L : List ℕ, 2 ≤ L.length ∧ (∀ p ∈ L, Nat.Prime p ∧ p ≤ 67) ∧
        (L.map (fun p : ℕ => Real.log (p : ℝ))).sum = Real.log (5183 : ℝ)) ∧
      (∃ L : List ℕ, 2 ≤ L.length ∧ (∀ p ∈ L, Nat.Prime p ∧ p ≤ 83) ∧
        (L.map (fun p : ℕ => Real.log (p : ℝ))).sum = Real.log (5183 : ℝ))) ∧
    (¬ Nat.Prime 7921 ∧
      (¬ ∃ L : List ℕ, 2 ≤ L.length ∧ (∀ p ∈ L, Nat.Prime p ∧ p ≤ 83) ∧
        (L.map (fun p : ℕ => Real.log (p : ℝ))).sum = Real.log (7921 : ℝ))) := by
  have hnp3599 : ¬ Nat.Prime 3599 := by
    intro hp
    rcases hp.eq_one_or_self_of_dvd 59 ⟨61, by norm_num⟩ with h | h <;> omega
  have hnp5041 : ¬ Nat.Prime 5041 := by
    intro hp
    rcases hp.eq_one_or_self_of_dvd 71 ⟨71, by norm_num⟩ with h | h <;> omega
  have hnp5183 : ¬ Nat.Prime 5183 := by
    intro hp
    rcases hp.eq_one_or_self_of_dvd 71 ⟨73, by norm_num⟩ with h | h <;> omega
  have hnp7921 : ¬ Nat.Prime 7921 := by
    intro hp
    rcases hp.eq_one_or_self_of_dvd 89 ⟨89, by norm_num⟩ with h | h <;> omega
  refine ⟨⟨hnp3599, ?_, ?_⟩, ⟨hnp5041, ?_, ?_⟩, ⟨hnp5183, ?_, ?_⟩, ⟨hnp7921, ?_⟩⟩
  · intro hex53
    have hsm := ((dmax_smooth_multi_bounce_horizon_iff_rj11 53 3599 (by decide)).mp hex53).2
    have h59 : 59 ≤ 53 := hsm 59 (by decide) (by decide)
    omega
  · refine ⟨[59, 61], by simp, ?_, ?_⟩
    · intro p hp
      simp only [List.mem_cons, List.not_mem_nil, or_false] at hp
      rcases hp with rfl | rfl <;> exact ⟨by decide, by decide⟩
    · simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, add_zero]
      push_cast
      rw [← Real.log_mul (by norm_num : (59 : ℝ) ≠ 0) (by norm_num : (61 : ℝ) ≠ 0)]
      norm_num
  · intro hex67
    have hsm := ((dmax_smooth_multi_bounce_horizon_iff_rj11 67 5041 (by decide)).mp hex67).2
    have h71 : 71 ≤ 67 := hsm 71 (by decide) (by decide)
    omega
  · refine ⟨[71, 71], by simp, ?_, ?_⟩
    · intro p hp
      simp only [List.mem_cons, List.not_mem_nil, or_false] at hp
      rcases hp with rfl | rfl <;> exact ⟨by decide, by decide⟩
    · simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, add_zero]
      push_cast
      rw [← Real.log_mul (by norm_num : (71 : ℝ) ≠ 0) (by norm_num : (71 : ℝ) ≠ 0)]
      norm_num
  · intro hex67
    have hsm := ((dmax_smooth_multi_bounce_horizon_iff_rj11 67 5183 (by decide)).mp hex67).2
    have h71 : 71 ≤ 67 := hsm 71 (by decide) (by decide)
    omega
  · refine ⟨[71, 73], by simp, ?_, ?_⟩
    · intro p hp
      simp only [List.mem_cons, List.not_mem_nil, or_false] at hp
      rcases hp with rfl | rfl <;> exact ⟨by decide, by decide⟩
    · simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, add_zero]
      push_cast
      rw [← Real.log_mul (by norm_num : (71 : ℝ) ≠ 0) (by norm_num : (73 : ℝ) ≠ 0)]
      norm_num
  · intro hex83
    have hsm := ((dmax_smooth_multi_bounce_horizon_iff_rj11 83 7921 (by decide)).mp hex83).2
    have h89 : 89 ≤ 83 := hsm 89 (by decide) (by decide)
    omega

/-- Order-Free `σ = 2` Dirichlet Cavity Permutation Invariance & Contraction (`< 1`). -/
theorem dirichlet_sigma2_order_free_contraction_rj11 (K : ℕ) :
    (∀ (f : Fin K → ℝ) (σ_perm : Equiv.Perm (Fin K)),
      (∑ i : Fin K, f (σ_perm i)) = ∑ i : Fin K, f i) ∧
    ((∑ k ∈ Finset.range K, (1 : ℝ) / ((k : ℝ) + 2) ^ 2) ≤ 1 - 1 / ((K : ℝ) + 1)) ∧
    ((∑ k ∈ Finset.range K, (1 : ℝ) / ((k : ℝ) + 2) ^ 2) < 1) := by
  have hle : (∑ k ∈ Finset.range K, (1 : ℝ) / ((k : ℝ) + 2) ^ 2) ≤ 1 - 1 / ((K : ℝ) + 1) := by
    induction K with
    | zero => simp
    | succ m ih =>
        rw [Finset.sum_range_succ]
        have hm1 : (0 : ℝ) < (m : ℝ) + 1 := by positivity
        have hm2 : (0 : ℝ) < (m : ℝ) + 2 := by positivity
        have hstep : (1 : ℝ) / ((m : ℝ) + 2) ^ 2 ≤ 1 / ((m : ℝ) + 1) - 1 / ((m : ℝ) + 2) := by
          have hsub : 1 / ((m : ℝ) + 1) - 1 / ((m : ℝ) + 2) =
              1 / (((m : ℝ) + 1) * ((m : ℝ) + 2)) := by
            field_simp [hm1.ne', hm2.ne']
            ring
          rw [hsub]
          apply one_div_le_one_div_of_le (mul_pos hm1 hm2)
          nlinarith
        push_cast
        have heq2 : (m : ℝ) + 1 + 1 = (m : ℝ) + 2 := by ring
        rw [heq2]
        linarith
  refine ⟨fun f σ_perm => Equiv.sum_comp σ_perm f, hle, ?_⟩
  have hpos : (0 : ℝ) < 1 / ((K : ℝ) + 1) := one_div_pos.mpr (by positivity)
  linarith

/-- Exact Combinatorial Conservative Rank-1 Null Holm Sign-Test Bounds (`n = 24` and `n = 16`, no ties) for R-J11. -/
theorem sign_test_holm_rank1_bounds_rj11 :
    (5 * (Nat.choose 24 20 + Nat.choose 24 21 + Nat.choose 24 22 + Nat.choose 24 23 + Nat.choose 24 24) * 100 < 2 ^ 24) ∧
    (5 * (Nat.choose 24 19 + Nat.choose 24 20 + Nat.choose 24 21 + Nat.choose 24 22 + Nat.choose 24 23 + Nat.choose 24 24) * 20 < 2 ^ 24) ∧
    (8 * (Nat.choose 16 14 + Nat.choose 16 15 + Nat.choose 16 16) * 20 < 2 ^ 16) ∧
    (8 * (Nat.choose 16 15 + Nat.choose 16 16) * 200 < 2 ^ 16) ∧
    (7 * (Nat.choose 16 14 + Nat.choose 16 15 + Nat.choose 16 16) * 20 < 2 ^ 16) ∧
    (7 * (Nat.choose 16 15 + Nat.choose 16 16) * 200 < 2 ^ 16) := by
  decide

end
end Platonic.ConvexCaptureWaveSieve
