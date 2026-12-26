import Mathlib
import Foundation.Rung0_Substrate.Bessel
import Foundation.Rung0_Substrate.CLR
import Foundation.Rung0_Substrate.JointCoherenceAscent
import Foundation.Rung0_Substrate.JointCoherenceAscentExtensions
import Foundation.Rung0_Substrate.SettledLattice
import Foundation.Rung0_Substrate.ZeroNNFrontierTheorems
import Foundation.Rung0_Substrate.FaithfulGaugeCoherenceCapital

/-!
# R-J9 Formal Proof Packet — Channel-Balanced Wave-Crystal Scaling, Quadratic Lever-Arm Warp Capture, and Resonator-Anchored Two-Organ Medium Shift (`ChannelBalancedWaveSieve.lean`)

Directly imports `Foundation` (`18f6765b378fb3f6eda61cf53f9e10a4984bac7b`) and proves 19
machine-checked declarations (`0 sorry`, standard axioms `[propext, Classical.choice, Quot.sound]`
only) establishing the mathematical laws tested across Gates 1–4 of Experiment R-J9:

1. **Channel-Balanced Coherence Capital & Sparse-Multiplier Protection (`Refinement 1`):**
   - `channel_balanced_capital_equalizes_sparse_channels_and_dominates_drop`: Inverse-cardinality
     anonymous channel weights `w_o = N̄ / N_o > 0` equalize per-channel coherence capacity
     `N_o * w_o = N̄` across all `M ≥ 2` channels and guarantee that a full `M`-channel crystal
     strictly dominates a warped `(M - 1)`-channel state that sacrifices a sparse channel `o_sparse`
     whenever `(M - 1)(σ_warp - σ_true) < σ_true` — whereas unweighted sums falsely prefer dropping
     `o_sparse` whenever `N_{o_sparse} σ_true < (∑_{o ≠ o_sparse} N_o)(σ_warp - σ_true)`.
   - `channel_weighted_warp_gated_autonomous_ascent`: Continuous-time autonomous `MonotoneOn`
     free-capital ascent across `[T_auto, T_end]` for channel-weighted 8-sector Free Coherence
     Capital (`w_e ≥ 0`) under unchanged shifted-nucleation `CliffordCLR` and state-damped origin
     mobility `η_uw(K_w) > 0`.

2. **Quadratic Lever-Arm Warp-Capture Scaling & Self-Timed Optical Capture (`Refinement 2`):**
   - `muGate_bounds_and_zero`, `eWarp_zero_even_and_nonneg`, `gCap_bounds_flat_iff_and_antitone`:
     Multiplicative-transparent projective-warp energy and autonomous capture gate `G_cap(E) = 1/(1+E)`.
   - `quadratic_lever_arm_warp_scaling_invariance`: Scaling `λ_cap(W) = λ_cap,0 (W₀ / W)²` renders
     the cumulative parabolic phase bow `Δr_sag(ε, W) = (1/8) |ε| W²` at lasing ignition strictly
     invariant with respect to crystal size `W > 0` and universally `< 1/2` groove whenever
     `s_ign λ_cap,0 W₀² < 4`, whereas an unscaled constant `λ_cap,0` grows strictly with `W²`.
   - `cwGated_bounds_peak_iff_and_unconditional_torque`,
     `warp_gated_clr_subthreshold_darkness_and_self_ignition`,
     `warp_gated_tomlinson_monomodal_capture`,
     `fk_unit_phase_slip_turns_odd_primes_even_composite`.

3. **Wave-Train-Bracketed Resonator-Anchored Medium Shift & Two-Organ Horizon (`Refinement 3`):**
   - `bracketed_resonator_pull_in_isolates_shifted_medium_and_airy_detuning`: Whenever Organ-1
     relative wave-train drift satisfies `δ_drift (1 + δ_pull) < δ_pull` and medium separation
     exceeds `(δ_drift + δ_pull (1 + δ_drift)) ω₂`, the pull-in bracket
     `(ω_train (1 - δ_pull), ω_train (1 + δ_pull))` strictly contains the active medium `ω₂` and
     strictly excludes the stale pre-shift medium `ω₁`; locking onto physical integer resonators
     inside that bracket achieves exact `T_γ(2π d) = 1`, whereas unrefined wave-train detuning
     collapses high-finesse Airy transmittance below `1 / (1 + M)`.
   - `blind_cloud_carrier_scale_cancellation`, `dmax_smooth_multi_bounce_horizon_iff_rj9`,
     `horizon_expansion_rescues_intermediate_band`, `horizon_shift_53_to_67_concrete_witnesses`,
     `dirichlet_sigma2_order_free_contraction_rj9`, and `sign_test_holm_rank1_bounds_rj9`.
-/

namespace Platonic.ChannelBalancedWaveSieve

open scoped Matrix BigOperators
open Foundation.Rung0
open Foundation.Rung0.JointCoherenceAscent
open Foundation.Rung0.SettledLattice
open Foundation.Rung0.ZeroNNFrontier
open Foundation.Rung0.FaithfulGaugeCoherenceCapital

noncomputable section

/-! ## Section 1: Channel-Balanced Sparse-Multiplier Protection & Lever-Arm Warp Scaling -/

/-- Channel-Balanced Coherence Capital Theorem (`Refinement 1`):
Given `M ≥ 2` anonymous operator channels with positive edge counts `N o > 0`, mean count
`N_bar = (∑ o, N o) / M`, and inverse-cardinality weights `w o = N_bar / N o`:
(1) Every channel `o` has strictly positive weight `0 < w o` and identical total capacity `N o * w o = N_bar`.
(2) Under channel-balanced weights `w o`, an `M`-channel crystal achieving per-edge net surplus `σ_true > 0`
    across all `M` channels strictly dominates a warped `(M - 1)`-channel competitor (which achieves `σ_warp`
    on `o ≠ o_sparse` and `0` on `o_sparse`) whenever `(M - 1) * (σ_warp - σ_true) < σ_true`, regardless of
    how sparse `N o_sparse` is.
(3) By contrast, under unweighted edge sums (`w ≡ 1`), whenever `N o_sparse * σ_true < (∑_{o ≠ o_sparse} N o) * (σ_warp - σ_true)`,
    the warped `(M - 1)`-channel configuration strictly outscores the `M`-channel crystal. -/
theorem channel_balanced_capital_equalizes_sparse_channels_and_dominates_drop
    {M : ℕ} (hM : 2 ≤ M)
    (N : Fin M → ℝ) (hN_pos : ∀ o, 0 < N o)
    (o_sparse : Fin M)
    (σ_true σ_warp : ℝ) (hσ_pos : 0 < σ_true)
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
      simp only [ ↓reduceIte, zero_add]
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

/-- Single-channel multiplicative-transparent projective-warp energy
`eWarp(λ) = (1 - μ(λ))⁶ * (sinh(λ / 2) / lc)²`. -/
def eWarp (lg lc lam : ℝ) : ℝ :=
  (1 - muGate lg lam) ^ 6 * (Real.sinh (lam / 2) / lc) ^ 2

/-- `eWarp` vanishes at flat Euclidean translation `λ = 0`, is even and nonnegative, and is strictly
positive for all `λ ≠ 0`. -/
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

/-- Exact `(0, 1]` range, flatness characterization `G_cap(E) = 1 ↔ E = 0`, and strict warp-antitonicity. -/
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

/-- Quadratic Lever-Arm Warp-Scaling Invariance Theorem (`Refinement 2`):
Scaling `λ_cap(W) = lc0 * (W0 / W)²` guarantees that at any fixed dimensionless ignition ratio `s_ign ≥ 0`
(`ε = s_ign * λ_cap(W)`), the cumulative parabolic phase bow `(1/8) |ε| W²` across `[1, W]` is strictly
invariant with respect to crystal size `W > 0` and stays strictly below `1/2` washboard groove whenever
`s_ign * lc0 * W0² < 4`, whereas an unscaled constant `lc0` grows strictly as `W²`. -/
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

/-! ## Section 2: Warp-Gated Lasing Threshold, Tomlinson Capture & Channel-Weighted Ascent -/

/-- Warp-gated site optical-lattice alignment `c_w(E, φ) = G_cap(E) * ((3 + cos φ) / 2) - 1`. -/
def cwGated (E phi : ℝ) : ℝ :=
  gCap E * ((3 + Real.cos phi) / 2) - 1

/-- Exact `(-1, 1]` bounds, joint flatness-and-crest peak characterization, and unconditional positive
warp-descent weight `0 < K_w * ((3 + cos φ) / 2)` for every phase `φ : ℝ`. -/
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

/-- Shifted-nucleation Foundation CLR drift `K̇ = η (R₀(K + k_obs) c - 2 K / r)`. -/
def shiftedClrDrift (η r k_obs c K : ℝ) : ℝ :=
  η * (Foundation.Bessel.R0 (K + k_obs) * c - 2 * K / r)

/-- Shifted-nucleation CLR cost slope `2 K / (r R₀(K + k_obs))`. -/
def shiftedClrSlope (r k_obs K : ℝ) : ℝ :=
  2 * K / (r * Foundation.Bessel.R0 (K + k_obs))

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
  have hp3 : 3 ≤ p := by
    have h2 := hp.two_le
    omega
  have hmod2 : p % 2 = 1 := by
    rcases hp.eq_two_or_odd with rfl | h1
    · exact (hodd rfl).elim
    · exact h1
  have hdvd : 2 ∣ (p + 1) := by omega
  rcases hdvd with ⟨m, hm_eq⟩
  have hm2 : 2 ≤ m := by omega
  have hnot_pr : ¬ Nat.Prime (p + 1) := by
    intro hpr
    rcases hpr.eq_one_or_self_of_dvd 2 ⟨m, hm_eq⟩ with h | h <;> omega
  refine ⟨⟨m, hm_eq⟩, hnot_pr, m, hm2, hm_eq, ?_⟩
  have h2r : (0 : ℝ) < (2 : ℝ) := by norm_num
  have hmr : (0 : ℝ) < (m : ℝ) := by positivity
  rw [← Real.log_mul h2r.ne' hmr.ne', hm_eq, Nat.cast_mul]
  norm_num

/-- Channel-Weighted State-Damped Warp-Gated Autonomous Free-Capital Ascent (`MonotoneOn`):
Across the entire post-cooling autonomous window `[T_auto, T_end]` — with nonnegative time-independent
channel-balance edge weights `w_e ≥ 0`, unchanged shifted-nucleation `CliffordCLR` edge & washboard
drift, and state-damped positive origin mobility `η_uw(K_w) = η₀ / (1 + γ (∑ K_w)²) > 0`
(equivalently `η₀ / (1 + (γ W²) K̄_w²)` for mean bond `K̄_w`) — channel-balanced Free Coherence
Capital `F_wc` is nondecreasing (`MonotoneOn F_wc (Set.Icc T_auto T_end)`). -/
theorem channel_weighted_warp_gated_autonomous_ascent {E_cnt W : ℕ}
    (r_e r_w η_e η_w η_uw0 γ_damp g_sw k_obs T_auto T_end : ℝ)
    (hre : 0 < r_e) (hrw : 0 < r_w) (hηe : 0 ≤ η_e) (hηw : 0 ≤ η_w)
    (hηuw : 0 ≤ η_uw0) (hγ : 0 ≤ γ_damp) (hgsw : 0 ≤ g_sw) (hk_obs : 0 ≤ k_obs)
    (w_e : Fin E_cnt → ℝ) (hw_nn : ∀ e, 0 ≤ w_e e)
    (F_wc D_cryst g_uw : ℝ → ℝ)
    (c_e K_e : ℝ → Fin E_cnt → ℝ)
    (c_w K_w : ℝ → Fin W → ℝ)
    (hDcryst : ∀ t ∈ Set.Icc T_auto T_end, 0 ≤ D_cryst t)
    (hKe_pos : ∀ t ∈ Set.Icc T_auto T_end, ∀ e, 0 < K_e t e)
    (hKw_pos : ∀ t ∈ Set.Icc T_auto T_end, ∀ i, 0 < K_w t i)
    (hF_deriv : ∀ t ∈ Set.Icc T_auto T_end, HasDerivAt F_wc
      (D_cryst t +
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
    have h1 := hDcryst t hmem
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

/-! ## Section 3: Resonator-Anchored Pull-In, Scale Cancellation & `D_max = 53 → 67` Horizon Shift -/

/-- Lossless Fabry–Pérot Airy cavity transmittance `(1 - γ)² / (1 - 2 γ cos θ + γ²)`. -/
def airyTrans (γ theta : ℝ) : ℝ :=
  (1 - γ) ^ 2 / (1 - 2 * γ * Real.cos theta + γ ^ 2)

/-- Wave-Train-Bracketed Resonator-Anchored Pull-In & High-Finesse Airy Detuning Law (`Refinement 3`):
(1) Active-vs-Stale Medium Isolation: When Organ 1's distorted wave-train locates `om_train` within
    `|om_train - om2| ≤ δ_drift * om2` (`δ_drift * (1 + δ_pull) < δ_pull`) and the stale pre-shift
    medium `om1` satisfies `(δ_drift + δ_pull * (1 + δ_drift)) * om2 < |om1 - om2|`, the pull-in
    bracket `(om_train * (1 - δ_pull), om_train * (1 + δ_pull))` strictly contains the active medium
    `om2` and strictly excludes the stale medium `om1`.
(2) Resonator Lock vs Wave-Train Detuning Collapse: Locking onto physical integer tubes (`θ = 2π d`)
    inside that bracket achieves unit Fabry–Pérot transmittance `airyTrans γ (2π d) = 1` across all
    harmonics `d : ℤ`, whereas unrefined wave-train detuning `theta_det` satisfying
    `(1 - γ)² * M < 2 * γ * (1 - cos theta_det)` collapses transmittance strictly below `1 / (1 + M)`. -/
theorem bracketed_resonator_pull_in_isolates_shifted_medium_and_airy_detuning
    (om1 om2 om_train δ_drift δ_pull γ theta_det M : ℝ) (d : ℤ)
    (hom2 : 0 < om2) (hd_nn : 0 ≤ δ_drift) (hp_pos : 0 < δ_pull) (hp_lt1 : δ_pull < 1)
    (h_pull_dom : δ_drift * (1 + δ_pull) < δ_pull)
    (h_train_err : |om_train - om2| ≤ δ_drift * om2)
    (h_shift_sep : (δ_drift + δ_pull * (1 + δ_drift)) * om2 < |om1 - om2|)
    (hγ0 : 0 < γ) (hγ1 : γ < 1) (hM : 0 < M)
    (h_detune : (1 - γ) ^ 2 * M < 2 * γ * (1 - Real.cos theta_det)) :
    (om_train * (1 - δ_pull) < om2 ∧ om2 < om_train * (1 + δ_pull)) ∧
    (om1 < om_train * (1 - δ_pull) ∨ om_train * (1 + δ_pull) < om1) ∧
    airyTrans γ (2 * Real.pi * (d : ℝ)) = 1 ∧
    airyTrans γ theta_det < 1 / (1 + M) := by
  have htr_bounds := abs_sub_le_iff.mp h_train_err
  have htr_lo : (1 - δ_drift) * om2 ≤ om_train := by linarith [htr_bounds.2]
  have htr_hi : om_train ≤ (1 + δ_drift) * om2 := by linarith [htr_bounds.1]
  have hd_lt_p : δ_drift < δ_pull := by nlinarith
  have hom_tr_pos : 0 < om_train := by
    have h1 : 0 < (1 - δ_drift) * om2 := mul_pos (by linarith) hom2
    linarith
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
    push_neg at hnot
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
lemma sum_log_eq_log_prod_rj9 (M : List ℕ) (hM_pos : ∀ p ∈ M, 0 < p) :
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
lemma prod_eq_of_sum_log_eq_rj9 (L : List ℕ) (n : ℕ)
    (hL_pos : ∀ p ∈ L, 0 < p) (hn_pos : 0 < n)
    (hsum : (L.map (fun p : ℕ => Real.log (p : ℝ))).sum = Real.log (n : ℝ)) :
    L.prod = n := by
  have hprod_pos : 0 < L.prod := List.prod_pos hL_pos
  rw [sum_log_eq_log_prod_rj9 L hL_pos] at hsum
  have h1 : (0 : ℝ) < ((L.prod : ℕ) : ℝ) := by exact_mod_cast hprod_pos
  have h2 : (0 : ℝ) < (n : ℝ) := by exact_mod_cast hn_pos
  have heq_r : ((L.prod : ℕ) : ℝ) = (n : ℝ) :=
    Real.log_injOn_pos (Set.mem_Ioi.mpr h1) (Set.mem_Ioi.mpr h2) hsum
  exact_mod_cast heq_r

/-- Exact `D_max`-Smoothness Horizon Theorem for Multi-Bounce Logarithmic Dirichlet Cavities. -/
theorem dmax_smooth_multi_bounce_horizon_iff_rj9 (D_max n : ℕ) (hn2 : 2 ≤ n) :
    (∃ L : List ℕ, 2 ≤ L.length ∧ (∀ p ∈ L, Nat.Prime p ∧ p ≤ D_max) ∧
      (L.map (fun p : ℕ => Real.log (p : ℝ))).sum = Real.log (n : ℝ)) ↔
    (¬ Nat.Prime n ∧ ∀ p : ℕ, Nat.Prime p → p ∣ n → p ≤ D_max) := by
  have hn_pos : 0 < n := by omega
  constructor
  · rintro ⟨L, hlen, hL_pr, hsum⟩
    have hL_pos : ∀ p ∈ L, 0 < p := fun p hp => (hL_pr p hp).1.pos
    have hprod : L.prod = n := prod_eq_of_sum_log_eq_rj9 L n hL_pos hn_pos hsum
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
      rw [sum_log_eq_log_prod_rj9 n.primeFactorsList hpos_list, hprod]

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
    have hsm1 := ((dmax_smooth_multi_bounce_horizon_iff_rj9 D₁ n hn2).mp hex1).2
    have hle : q ≤ D₁ := hsm1 q hq_pr hq_dvd
    omega
  · exact (dmax_smooth_multi_bounce_horizon_iff_rj9 D₂ n hn2).mpr ⟨hcomp, hsmooth2⟩
  · intro m hm2 ⟨L, hlen, hL1, hsum⟩
    exact ⟨L, hlen, fun p hp => ⟨(hL1 p hp).1, le_trans (hL1 p hp).2 h12⟩, hsum⟩

/-- Concrete Machine-Checked Gate-4 Horizon-Shift Witnesses (`D_max = 53 → 67`: `3599 = 59 * 61`, `5041 = 71²`). -/
theorem horizon_shift_53_to_67_concrete_witnesses :
    (¬ Nat.Prime 3599 ∧
      (¬ ∃ L : List ℕ, 2 ≤ L.length ∧ (∀ p ∈ L, Nat.Prime p ∧ p ≤ 53) ∧
        (L.map (fun p : ℕ => Real.log (p : ℝ))).sum = Real.log (3599 : ℝ)) ∧
      (∃ L : List ℕ, 2 ≤ L.length ∧ (∀ p ∈ L, Nat.Prime p ∧ p ≤ 67) ∧
        (L.map (fun p : ℕ => Real.log (p : ℝ))).sum = Real.log (3599 : ℝ))) ∧
    (¬ Nat.Prime 5041 ∧
      (¬ ∃ L : List ℕ, 2 ≤ L.length ∧ (∀ p ∈ L, Nat.Prime p ∧ p ≤ 67) ∧
        (L.map (fun p : ℕ => Real.log (p : ℝ))).sum = Real.log (5041 : ℝ))) := by
  have hnp3599 : ¬ Nat.Prime 3599 := by
    intro hp
    rcases hp.eq_one_or_self_of_dvd 59 ⟨61, by norm_num⟩ with h | h <;> omega
  have hnp5041 : ¬ Nat.Prime 5041 := by
    intro hp
    rcases hp.eq_one_or_self_of_dvd 71 ⟨71, by norm_num⟩ with h | h <;> omega
  refine ⟨⟨hnp3599, ?_, ?_⟩, ⟨hnp5041, ?_⟩⟩
  · intro hex53
    have hsm := ((dmax_smooth_multi_bounce_horizon_iff_rj9 53 3599 (by decide)).mp hex53).2
    have h59 : 59 ≤ 53 := hsm 59 (by decide) (by decide)
    omega
  · refine ⟨[59, 61], by simp, ?_, ?_⟩
    · intro p hp
      simp only [List.mem_cons, List.not_mem_nil, or_false] at hp
      rcases hp with rfl | rfl
      · exact ⟨by decide, by decide⟩
      · exact ⟨by decide, by decide⟩
    · simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, add_zero]
      push_cast
      have h59 : (59 : ℝ) ≠ 0 := by norm_num
      have h61 : (61 : ℝ) ≠ 0 := by norm_num
      rw [← Real.log_mul h59 h61]
      norm_num
  · intro hex67
    have hsm := ((dmax_smooth_multi_bounce_horizon_iff_rj9 67 5041 (by decide)).mp hex67).2
    have h71 : 71 ≤ 67 := hsm 71 (by decide) (by decide)
    omega

/-- Order-Free `σ = 2` Dirichlet Cavity Permutation Invariance & Contraction (`< 1`). -/
theorem dirichlet_sigma2_order_free_contraction_rj9 (K : ℕ) :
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

/-- Exact Combinatorial Conservative Rank-1 Null Holm Sign-Test Bounds (`n = 24`, no ties) for R-J9. -/
theorem sign_test_holm_rank1_bounds_rj9 :
    (6 * (Nat.choose 24 21 + Nat.choose 24 22 + Nat.choose 24 23 + Nat.choose 24 24) * 200 < 2 ^ 24) ∧
    (6 * (Nat.choose 24 20 + Nat.choose 24 21 + Nat.choose 24 22 + Nat.choose 24 23 + Nat.choose 24 24) * 20 < 2 ^ 24) ∧
    (5 * (Nat.choose 24 20 + Nat.choose 24 21 + Nat.choose 24 22 + Nat.choose 24 23 + Nat.choose 24 24) * 100 < 2 ^ 24) ∧
    (5 * (Nat.choose 24 19 + Nat.choose 24 20 + Nat.choose 24 21 + Nat.choose 24 22 + Nat.choose 24 23 + Nat.choose 24 24) * 20 < 2 ^ 24) ∧
    (4 * (Nat.choose 24 21 + Nat.choose 24 22 + Nat.choose 24 23 + Nat.choose 24 24) * 1000 < 2 ^ 24) ∧
    (3 * (Nat.choose 24 18 + Nat.choose 24 19 + Nat.choose 24 20 + Nat.choose 24 21 + Nat.choose 24 22 + Nat.choose 24 23 + Nat.choose 24 24) * 20 < 2 ^ 24) := by
  decide

end
end Platonic.ChannelBalancedWaveSieve
