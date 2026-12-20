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
# R-X17 Formal Proof Packet — The Adiabatic One-Wave Bridge

Directly imports `Foundation.Rung0_Substrate.FaithfulGaugeCoherenceCapital` (`18f6765b3`) and
proves the exact mathematical foundations underlying Experiment R-X17 (extending the core
One-Wave Bridge theorems in `one_wave_bridge_proof/OneWaveBridge.lean` with the exact
stiffness, explicit-RK2 stability, post-window CLR, phase-warp coherence, autonomous ascent,
and statistical-power theorems motivated by the R-X16 failure autopsy):

1. **Conformal Open-Line Curvature & `e^{λ}` Stiffness Law:**
   - `conformal_cauchy_curvature_exact_and_bound`: For `c(σ, d) = (σ² - d²) / (σ² + d²)` (`σ > 0`),
     exact first and second derivatives hold everywhere, `c''(σ, 0) = -4 / σ²`, and
     `|c''(σ, d)| ≤ 4 / σ²` globally for all `d ∈ ℝ`.
   - `conformal_edge_source_curvature`: For the scaled open-line edge alignment
     `x_s ↦ K * c(σ, e^{-λ/2} x_d - e^{λ/2} x_s - b)`, the exact second derivative at zero residual
     equals `-(4 * K / σ²) * e^{λ}`, establishing the `e^{λ}` multiplier-stiffness law.

2. **Explicit Midpoint RK2 Stability Ceiling:**
   - `rk2_midpoint_stability_iff`: For the scalar linear test amplification factor
     `g(z) = 1 - z + z² / 2` (`z = h μ > 0`), `|g(z)| < 1 ↔ z < 2`, and `z > 2 → 1 < g(z)`.

3. **Premature-Window vs. Post-Window Living CLR Dichotomy:**
   - `premature_window_clr_starvation`: Whenever `0 ≤ env < 4 / r` and `c ≤ 1`, living Foundation
     CLR yields strictly negative drift `clrDrift η r (env * c) K < 0` for ALL `K > 0` — even for
     perfectly aligned pairs (`c = 1`), explaining why turning on `K_wave` CLR before `env = 1`
     starves long-range wave springs prematurely.
   - `post_window_clr_dichotomy`: Once `env = 1`, any pair with `c ≤ c_max < 4 / r` (shuffled or
     stalled) obeys strict starvation `clrDrift η r c K < 0` for all `K > 0`, whereas any locked
     pair with `clrCostSlope r K < c` obeys strict amplification `0 < clrDrift η r c K`.

4. **Warped-Line Phase-Drift Identity:**
   - `phase_drift_warped_line_identity`: For a faithful compact crystal `Q_i = exp(n_i • A) q₀`
     (`Aᵀ = -A`) coupled to a warped open line `x_i = a * (n_i + δ_i)` (`a ≠ 0`) through
     `Ω = a⁻¹ • A`, the pairwise wave alignment reduces identically to
     `⟨q₀, exp((δ_j - δ_i) • A) q₀⟩`, isolating the warp-times-frequency phase error.

5. **Conditional Autonomous Joint Free Coherence Capital Ascent & Exact Sign-Test Power:**
   - `adiabatic_autonomous_ascent`: On any post-schedule autonomous interval `[T_auto, T_end]`
     satisfying the assumed continuous-time chain-rule decomposition with nonnegative geometric
     and carrier dissipation and Foundation CLR on all three positive spring families, `F_tot` is
     nondecreasing (`MonotoneOn F_tot (Set.Icc T_auto T_end)`).
   - `sign_test_power_n24_holm4_vs_n12_holm6`: Exact `Nat.choose` combinatorial certificate
     proving that `n = 24` Holm-4 clears `p_holm < 0.01` even with `4` losses (`20/24` wins) and
     `p_holm < 0.05` even with `5` losses (`19/24` wins), whereas `n = 12` Holm-6 fails `p_holm < 0.01`
     after even a single loss (`11/12` wins).
-/

namespace Platonic.AdiabaticOneWave

open scoped Matrix BigOperators
open Matrix Foundation.Rung0
open Foundation.Rung0.JointCoherenceAscent
open Foundation.Rung0.SettledLattice
open Foundation.Rung0.ZeroNNFrontier
open Foundation.Rung0.FaithfulGaugeCoherenceCapital

noncomputable section

/-! ## Section 1: Conformal Cauchy-Lorentz Curvature & `e^{λ}` Stiffness Law -/

/-- Open-line Cauchy-Lorentz edge alignment `c(σ, d) = (σ² - d²) / (σ² + d²)`. -/
def conformalAlign (σ d : ℝ) : ℝ :=
  (σ ^ 2 - d ^ 2) / (σ ^ 2 + d ^ 2)

/-- First derivative of `conformalAlign σ` with respect to `d`. -/
def conformalAlignDeriv (σ d : ℝ) : ℝ :=
  -(4 * σ ^ 2 * d) / (σ ^ 2 + d ^ 2) ^ 2

/-- Second derivative of `conformalAlign σ` with respect to `d`. -/
def conformalAlignDeriv2 (σ d : ℝ) : ℝ :=
  4 * σ ^ 2 * (3 * d ^ 2 - σ ^ 2) / (σ ^ 2 + d ^ 2) ^ 3

/-- Exact first and second derivatives and global curvature bound `|c''(σ, d)| ≤ 4 / σ²`
for the conformal Cauchy-Lorentz potential `conformalAlign σ d` (`σ > 0`). -/
theorem conformal_cauchy_curvature_exact_and_bound (σ : ℝ) (hσ : 0 < σ) :
    (∀ d : ℝ, HasDerivAt (conformalAlign σ) (conformalAlignDeriv σ d) d) ∧
    (∀ d : ℝ, HasDerivAt (conformalAlignDeriv σ) (conformalAlignDeriv2 σ d) d) ∧
    conformalAlignDeriv2 σ 0 = -(4 / σ ^ 2) ∧
    (∀ d : ℝ, |conformalAlignDeriv2 σ d| ≤ 4 / σ ^ 2) := by
  have hσ2 : 0 < σ ^ 2 := sq_pos_of_pos hσ
  have hden : ∀ d : ℝ, 0 < σ ^ 2 + d ^ 2 := fun d => by positivity
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro d
    have hnum : HasDerivAt (fun u : ℝ => σ ^ 2 - u ^ 2) (-(2 * d)) d := by
      have h1 := (hasDerivAt_const d (σ ^ 2)).sub (hasDerivAt_pow 2 d)
      convert h1 using 1; ring
    have hbot : HasDerivAt (fun u : ℝ => σ ^ 2 + u ^ 2) (2 * d) d := by
      have h1 := (hasDerivAt_const d (σ ^ 2)).add (hasDerivAt_pow 2 d)
      convert h1 using 1; ring
    have hq := hnum.div hbot (hden d).ne'
    convert hq using 1
    unfold conformalAlignDeriv
    have hne : σ ^ 2 + d ^ 2 ≠ 0 := (hden d).ne'
    field_simp [hne]
    ring
  · intro d
    have hnum : HasDerivAt (fun u : ℝ => -(4 * σ ^ 2 * u)) (-(4 * σ ^ 2)) d := by
      have h1 := ((hasDerivAt_id d).const_mul (4 * σ ^ 2)).neg
      convert h1 using 1; ring
    have hbot : HasDerivAt (fun u : ℝ => (σ ^ 2 + u ^ 2) ^ 2) (4 * d * (σ ^ 2 + d ^ 2)) d := by
      have hi : HasDerivAt (fun u : ℝ => σ ^ 2 + u ^ 2) (2 * d) d := by
        have h1 := (hasDerivAt_const d (σ ^ 2)).add (hasDerivAt_pow 2 d)
        convert h1 using 1; ring
      have hp := hi.pow 2
      convert hp using 1; ring
    have hne2 : (σ ^ 2 + d ^ 2) ^ 2 ≠ 0 := pow_ne_zero 2 (hden d).ne'
    have hq := hnum.div hbot hne2
    convert hq using 1
    unfold conformalAlignDeriv2
    have hne : σ ^ 2 + d ^ 2 ≠ 0 := (hden d).ne'
    field_simp [hne]
    ring
  · unfold conformalAlignDeriv2
    have hne : σ ≠ 0 := hσ.ne'
    field_simp [hne]
    ring
  · intro d
    unfold conformalAlignDeriv2
    have hpos3 : 0 < (σ ^ 2 + d ^ 2) ^ 3 := pow_pos (hden d) 3
    rw [abs_le]
    constructor
    · rw [le_div_iff₀ hpos3]
      have h1 : -(4 / σ ^ 2) * (σ ^ 2 + d ^ 2) ^ 3 ≤ 4 * σ ^ 2 * (3 * d ^ 2 - σ ^ 2) := by
        rw [show -(4 / σ ^ 2) * (σ ^ 2 + d ^ 2) ^ 3 = -(4 * (σ ^ 2 + d ^ 2) ^ 3) / σ ^ 2 by ring]
        rw [div_le_iff₀ hσ2]
        nlinarith [sq_nonneg d, sq_nonneg (σ ^ 2), sq_nonneg (d ^ 2)]
      exact h1
    · rw [div_le_iff₀ hpos3]
      rw [show (4 / σ ^ 2) * (σ ^ 2 + d ^ 2) ^ 3 = (4 * (σ ^ 2 + d ^ 2) ^ 3) / σ ^ 2 by ring]
      rw [le_div_iff₀ hσ2]
      nlinarith [sq_nonneg d, sq_nonneg (σ ^ 2), sq_nonneg (d ^ 2), sq_nonneg (σ ^ 2 - d ^ 2)]

/-- Exact `e^{λ}` Source-Vertex Curvature Law:
For an open-line edge potential `x_s ↦ K * conformalAlign σ (e^{-λ/2} x_d - e^{λ/2} x_s - b)`,
the exact second derivative with respect to `x_s` at any zero-residual alignment equals
`-(4 * K / σ²) * e^{λ}`. -/
theorem conformal_edge_source_curvature (σ K lam x_d b x_s : ℝ) (hσ : 0 < σ)
    (hres : Real.exp (-(lam / 2)) * x_d - Real.exp (lam / 2) * x_s - b = 0) :
    let d_fn : ℝ → ℝ := fun u => Real.exp (-(lam / 2)) * x_d - Real.exp (lam / 2) * u - b
    let f : ℝ → ℝ := fun u => K * conformalAlign σ (d_fn u)
    let df : ℝ → ℝ := fun u => K * conformalAlignDeriv σ (d_fn u) * (-Real.exp (lam / 2))
    (∀ u : ℝ, HasDerivAt f (df u) u) ∧
    HasDerivAt df (-(4 * K / σ ^ 2) * Real.exp lam) x_s := by
  intro d_fn f df
  have hcurv := conformal_cauchy_curvature_exact_and_bound σ hσ
  have hd_fn : ∀ u : ℝ, HasDerivAt d_fn (-Real.exp (lam / 2)) u := by
    intro u
    have h1 : HasDerivAt (fun t : ℝ => Real.exp (-(lam / 2)) * x_d - Real.exp (lam / 2) * t)
        (-Real.exp (lam / 2)) u := by
      have ha := (hasDerivAt_const u (Real.exp (-(lam / 2)) * x_d)).sub
        ((hasDerivAt_id u).const_mul (Real.exp (lam / 2)))
      convert ha using 1; ring
    have h2 := h1.sub (hasDerivAt_const u b)
    convert h2 using 1; ring
  constructor
  · intro u
    have hc := (hcurv.1 (d_fn u)).comp u (hd_fn u)
    have hmul := hc.const_mul K
    convert hmul using 1
    ring
  · have hc2 := (hcurv.2.1 (d_fn x_s)).comp x_s (hd_fn x_s)
    have hmul1 := hc2.const_mul K
    have hmul2 := hmul1.mul_const (-Real.exp (lam / 2))
    convert hmul2 using 1
    have hd0 : d_fn x_s = 0 := hres
    rw [hd0, hcurv.2.2.1]
    have hexp : Real.exp (lam / 2) * Real.exp (lam / 2) = Real.exp lam := by
      rw [← Real.exp_add]; ring_nf
    calc
      -(4 * K / σ ^ 2) * Real.exp lam
          = -(4 * K / σ ^ 2) * (Real.exp (lam / 2) * Real.exp (lam / 2)) := by rw [hexp]
      _ = K * (-(4 / σ ^ 2) * -Real.exp (lam / 2)) * -Real.exp (lam / 2) := by ring

/-! ## Section 2: Explicit Midpoint RK2 Stability Ceiling -/

/-- Scalar explicit midpoint RK2 amplification factor `g(z) = 1 - z + z² / 2`. -/
def rk2Amp (z : ℝ) : ℝ :=
  1 - z + z ^ 2 / 2

/-- Exact Explicit Midpoint RK2 Stability Interval:
For any positive dimensionless stiffness `z = h μ > 0`, explicit midpoint RK2 is strictly
contractive (`|rk2Amp z| < 1`) if and only if `z < 2`; whenever `z > 2`, `rk2Amp z > 1`
(unstable amplification / overshoot). -/
theorem rk2_midpoint_stability_iff (z : ℝ) (hz : 0 < z) :
    (|rk2Amp z| < 1 ↔ z < 2) ∧ (2 < z → 1 < rk2Amp z) := by
  unfold rk2Amp
  constructor
  · rw [abs_lt]
    constructor
    · intro ⟨_, hlt⟩
      nlinarith
    · intro hz2
      constructor
      · nlinarith [sq_nonneg (z - 1)]
      · nlinarith
  · intro hz2
    nlinarith

/-! ## Section 3: Premature-Window vs. Post-Window Living Foundation CLR -/

/-- Premature-Window CLR Starvation Theorem:
If living Foundation CLR (`η > 0, r > 0`) runs while a Gaussian reach envelope satisfies
`0 ≤ env < 4 / r`, then for ANY alignment `c ≤ 1` — even exact crystal lock `c = 1` —
and ANY positive spring `K > 0`, the CLR drift `clrDrift η r (env * c) K` is strictly negative. -/
theorem premature_window_clr_starvation (η r env c K : ℝ)
    (hη : 0 < η) (hr : 0 < r) (henv_nn : 0 ≤ env) (henv_lt : env < 4 / r)
    (hc : c ≤ 1) (hK : 0 < K) :
    clrDrift η r (env * c) K < 0 := by
  have hR0_pos : 0 < Foundation.Bessel.R0 K := Foundation.Rung0.JointCoherenceConvergence.R0_pos_of_pos K hK
  have hR0_lt : Foundation.Bessel.R0 K < K / 2 := SettledLattice.R0_lt_half hK
  have hslope_gt : 4 / r < clrCostSlope r K := by
    unfold clrCostSlope
    rw [div_lt_div_iff₀ hr (mul_pos hr hR0_pos)]
    nlinarith
  have hec : env * c < 4 / r := by nlinarith
  rw [clrDrift_eq_mobility_form η r (env * c) K hK hr.ne']
  have hmob : 0 < clrMobility η K := mul_pos hη hR0_pos
  nlinarith

/-- Post-Window Living CLR Dichotomy (`env = 1`):
Once the reach envelope opens completely (`env = 1`):
  (1) Any unaligned/shuffled pair with `c ≤ c_max < 4 / r` strictly starves (`clrDrift < 0`)
      for every `K > 0`.
  (2) Any locked pair whose alignment exceeds the current cost slope (`clrCostSlope r K < c`)
      strictly amplifies (`0 < clrDrift`). -/
theorem post_window_clr_dichotomy (η r : ℝ) (hη : 0 < η) (hr : 0 < r) :
    (∀ c_max c K : ℝ, c_max < 4 / r → c ≤ c_max → 0 < K → clrDrift η r c K < 0) ∧
    (∀ c K : ℝ, 0 < K → clrCostSlope r K < c → 0 < clrDrift η r c K) := by
  constructor
  · intro c_max c K hthr hc hK
    have hR0_pos : 0 < Foundation.Bessel.R0 K := Foundation.Rung0.JointCoherenceConvergence.R0_pos_of_pos K hK
    have hR0_lt : Foundation.Bessel.R0 K < K / 2 := SettledLattice.R0_lt_half hK
    have hslope_gt : 4 / r < clrCostSlope r K := by
      unfold clrCostSlope
      rw [div_lt_div_iff₀ hr (mul_pos hr hR0_pos)]
      nlinarith
    rw [clrDrift_eq_mobility_form η r c K hK hr.ne']
    have hmob : 0 < clrMobility η K := mul_pos hη hR0_pos
    nlinarith
  · intro c K hK hgt
    have hR0_pos : 0 < Foundation.Bessel.R0 K := Foundation.Rung0.JointCoherenceConvergence.R0_pos_of_pos K hK
    rw [clrDrift_eq_mobility_form η r c K hK hr.ne']
    have hmob : 0 < clrMobility η K := mul_pos hη hR0_pos
    nlinarith

/-! ## Section 4: Warped-Line Phase-Drift Identity -/

/-- Real matrix exponential `NormedSpace.exp (t • Ω)` on `so(D)`. -/
def waveProp {D : ℕ} (t : ℝ) (Ω : Matrix (Fin D) (Fin D) ℝ) : Matrix (Fin D) (Fin D) ℝ :=
  NormedSpace.exp (t • Ω)

/-- Skew-symmetric matrix exponential orthogonality and group law. -/
lemma waveProp_transpose_and_group {D : ℕ} (Ω : Matrix (Fin D) (Fin D) ℝ) (hΩ : Ωᵀ = -Ω) (s t : ℝ) :
    (waveProp t Ω)ᵀ = waveProp (-t) Ω ∧
    waveProp (s + t) Ω = waveProp s Ω * waveProp t Ω := by
  unfold waveProp
  constructor
  · rw [← Matrix.exp_transpose, Matrix.transpose_smul, hΩ, smul_neg, neg_smul]
  · have hcomm : Commute (s • Ω) (t • Ω) := by
      unfold Commute SemiconjBy
      simp [smul_smul, mul_comm]
    rw [add_smul]
    exact Matrix.exp_add_of_commute _ _ hcomm

/-- Warped-Line Phase-Drift Identity:
If a faithful compact crystal `Q_i = exp(n_i • A) q₀` (`Aᵀ = -A`) is coupled to a warped
open line `x_i = a * (n_i + δ_i)` (`a ≠ 0`) through the exact carrier frequency `Ω = a⁻¹ • A`,
then the pairwise wave alignment equals `⟨q₀, exp((δ_j - δ_i) • A) q₀⟩` — depending solely
on the dimensionless relative warp `δ_j - δ_i` times the compact generator `A`. -/
theorem phase_drift_warped_line_identity {W D : ℕ}
    (A : Matrix (Fin D) (Fin D) ℝ) (hA : Aᵀ = -A) (q₀ : Fin D → ℝ)
    (a : ℝ) (ha : a ≠ 0) (n δ : Fin W → ℝ) (i j : Fin W) :
    let x : Fin W → ℝ := fun k => a * (n k + δ k)
    let Q : Fin W → Fin D → ℝ := fun k => (waveProp (n k) A).mulVec q₀
    let Ω : Matrix (Fin D) (Fin D) ℝ := a⁻¹ • A
    dot (Q j) ((waveProp (x j - x i) Ω).mulVec (Q i)) =
      dot q₀ ((waveProp (δ j - δ i) A).mulVec q₀) := by
  intro x Q Ω
  have hΩ_step : (x j - x i) • Ω = ((n j - n i) + (δ j - δ i)) • A := by
    show (a * (n j + δ j) - a * (n i + δ i)) • (a⁻¹ • A) = _
    rw [smul_smul]
    congr 1
    field_simp [ha]
    ring
  have h1 : waveProp (x j - x i) Ω = waveProp ((n j - n i) + (δ j - δ i)) A := by
    unfold waveProp; rw [hΩ_step]
  have hQ_lhs :
      dot (Q j) ((waveProp (x j - x i) Ω).mulVec (Q i)) =
      dot q₀ (((waveProp (n j) A)ᵀ * (waveProp (x j - x i) Ω * waveProp (n i) A)).mulVec q₀) := by
    show dot ((waveProp (n j) A).mulVec q₀) ((waveProp (x j - x i) Ω).mulVec ((waveProp (n i) A).mulVec q₀)) = _
    have hdot_adj : ∀ (M : Matrix (Fin D) (Fin D) ℝ) (u v : Fin D → ℝ),
        dot (M.mulVec u) v = dot u (Mᵀ.mulVec v) := by
      intro M u v
      unfold dot
      simp only [Matrix.mulVec, dotProduct, Matrix.transpose_apply, Finset.mul_sum, Finset.sum_mul]
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun r _ => Finset.sum_congr rfl fun c _ => ?_
      ring
    rw [hdot_adj, Matrix.mulVec_mulVec, Matrix.mulVec_mulVec, Matrix.mul_assoc]
  rw [hQ_lhs, h1]
  have ht := (waveProp_transpose_and_group A hA 0 (n j)).1
  have hg1 := (waveProp_transpose_and_group A hA ((n j - n i) + (δ j - δ i)) (n i)).2
  have hg2 := (waveProp_transpose_and_group A hA (-n j) (((n j - n i) + (δ j - δ i)) + n i)).2
  rw [ht, ← hg1, ← hg2]
  have hexp : -n j + ((n j - n i) + (δ j - δ i) + n i) = δ j - δ i := by ring
  rw [hexp]

/-! ## Section 5: Conditional Autonomous Joint Ascent & Exact Sign-Test Power Certificate -/

/-- Pointwise CLR Spring Dissipation Lemma (for any positive bond `K > 0`). -/
lemma clr_spring_dissipation_nonneg (η r c K : ℝ) (hη : 0 ≤ η) (hr : 0 < r) (hK : 0 < K) :
    0 ≤ (c - clrCostSlope r K) * clrDrift η r c K := by
  rw [clrDrift_eq_mobility_form η r c K hK hr.ne']
  have h1 : (c - clrCostSlope r K) * (-clrMobility η K * (clrCostSlope r K - c)) =
      clrMobility η K * (c - clrCostSlope r K) ^ 2 := by ring
  rw [h1]
  exact mul_nonneg (clrMobility_nonneg η K hη hK) (sq_nonneg _)

/-- Conditional Autonomous Post-Schedule Joint Free Coherence Capital Ascent Theorem:
On the post-schedule autonomous interval `[T_auto, T_end]` (`w_gate ≡ 1`, `win_alpha ≡ 0`,
stiffness-matched `η_u(W) > 0`), for any smooth trajectory satisfying the stated chain-rule
derivative decomposition with nonnegative geometric/carrier dissipation and Foundation CLR on
all three positive spring families, `F_tot` is nondecreasing (`MonotoneOn F_tot (Set.Icc T_auto T_end)`). -/
theorem adiabatic_autonomous_ascent {E_ar E_fi W : ℕ}
    (r η_ar η_fi η_w w_scale T_auto T_end : ℝ)
    (hr : 0 < r) (hη_ar : 0 ≤ η_ar) (hη_fi : 0 ≤ η_fi) (hη_w : 0 ≤ η_w) (hw : 0 ≤ w_scale)
    (F_tot D_geom D_Om : ℝ → ℝ)
    (c_ar K_ar : ℝ → Fin E_ar → ℝ)
    (c_fi K_fi : ℝ → Fin E_fi → ℝ)
    (c_w K_w : ℝ → Fin W → Fin W → ℝ)
    (hD_geom : ∀ t ∈ Set.Icc T_auto T_end, 0 ≤ D_geom t)
    (hD_Om : ∀ t ∈ Set.Icc T_auto T_end, 0 ≤ D_Om t)
    (hK_ar_pos : ∀ t ∈ Set.Icc T_auto T_end, ∀ e, 0 < K_ar t e)
    (hK_fi_pos : ∀ t ∈ Set.Icc T_auto T_end, ∀ e, 0 < K_fi t e)
    (hK_w_pos : ∀ t ∈ Set.Icc T_auto T_end, ∀ i j, i ≠ j → 0 < K_w t i j)
    (hF_deriv : ∀ t ∈ Set.Icc T_auto T_end, HasDerivAt F_tot
      (D_geom t + D_Om t
        + ∑ e : Fin E_ar, (c_ar t e - clrCostSlope r (K_ar t e)) * clrDrift η_ar r (c_ar t e) (K_ar t e)
        + ∑ e : Fin E_fi, (c_fi t e - clrCostSlope r (K_fi t e)) * clrDrift η_fi r (c_fi t e) (K_fi t e)
        + (1 / 2 : ℝ) * w_scale *
            ∑ i : Fin W, ∑ j : Fin W,
              if i = j then 0
              else (c_w t i j - clrCostSlope r (K_w t i j)) * clrDrift η_w r (c_w t i j) (K_w t i j)) t) :
    MonotoneOn F_tot (Set.Icc T_auto T_end) := by
  have hcont : ContinuousOn F_tot (Set.Icc T_auto T_end) := fun t ht =>
    (hF_deriv t ht).continuousAt.continuousWithinAt
  have hderiv_nn : ∀ t ∈ interior (Set.Icc T_auto T_end), 0 ≤ deriv F_tot t := by
    intro t ht
    have hmem : t ∈ Set.Icc T_auto T_end := interior_subset ht
    rw [(hF_deriv t hmem).deriv]
    have h1 := hD_geom t hmem
    have h2 := hD_Om t hmem
    have h3 : 0 ≤ ∑ e : Fin E_ar,
        (c_ar t e - clrCostSlope r (K_ar t e)) * clrDrift η_ar r (c_ar t e) (K_ar t e) :=
      Finset.sum_nonneg fun e _ =>
        clr_spring_dissipation_nonneg η_ar r (c_ar t e) (K_ar t e) hη_ar hr (hK_ar_pos t hmem e)
    have h4 : 0 ≤ ∑ e : Fin E_fi,
        (c_fi t e - clrCostSlope r (K_fi t e)) * clrDrift η_fi r (c_fi t e) (K_fi t e) :=
      Finset.sum_nonneg fun e _ =>
        clr_spring_dissipation_nonneg η_fi r (c_fi t e) (K_fi t e) hη_fi hr (hK_fi_pos t hmem e)
    have h5 : 0 ≤ (1 / 2 : ℝ) * w_scale *
        ∑ i : Fin W, ∑ j : Fin W,
          if i = j then 0
          else (c_w t i j - clrCostSlope r (K_w t i j)) * clrDrift η_w r (c_w t i j) (K_w t i j) := by
      refine mul_nonneg (by positivity) ?_
      refine Finset.sum_nonneg fun i _ => Finset.sum_nonneg fun j _ => ?_
      by_cases hij : i = j
      · simp [hij]
      · simp only [hij, ↓reduceIte]
        exact clr_spring_dissipation_nonneg η_w r (c_w t i j) (K_w t i j) hη_w hr (hK_w_pos t hmem i j hij)
    linarith
  exact monotoneOn_of_deriv_nonneg (convex_Icc T_auto T_end) hcont
    (fun t ht => (hF_deriv t (interior_subset ht)).differentiableAt.differentiableWithinAt)
    hderiv_nn

/-- Exact Combinatorial Conservative Rank-1 Holm Sign-Test Bounds (`n = 24` Holm-4 vs `n = 12` Holm-6):
Verifies via exact `Nat.choose` null binomial tail sums (assuming no ties, `n_eff = n`) the
conservative first-step (rank-1, multiplier `m`) Holm-Bonferroni bounds — NOT statistical power
under an alternative distribution (at later step-down ranks with multiplier `< m`, smaller `p_holm`
values can occur):
  - Under R-X17 (`n = 24`, rank-1 Holm-4 multiplier `4`):
      * `21/24` wins (`3` losses) clears the registered `0.001` threshold (`4 * P < 1/1000`);
      * `20/24` wins (`4` losses) clears `0.01` (`4 * P < 1/100`);
      * `19/24` wins (`5` losses) clears the registered `lam_err` `0.05` threshold (`4 * P < 1/20`).
  - Under R-X16 (`n = 12`, rank-1 Holm-6 multiplier `6`):
      * even `11/12` wins exceeds `0.01` at rank 1 (`6 * P > 1/100`),
      * and even `12/12` unanimous wins exceeds `0.001` at rank 1 (`6 * P > 1/1000`). -/
theorem sign_test_holm_rank1_bounds_n24_vs_n12 :
    (4 * (Nat.choose 24 21 + Nat.choose 24 22 + Nat.choose 24 23 + Nat.choose 24 24) * 1000 < 2 ^ 24) ∧
    (4 * (Nat.choose 24 20 + Nat.choose 24 21 + Nat.choose 24 22 + Nat.choose 24 23 + Nat.choose 24 24) * 100 < 2 ^ 24) ∧
    (4 * (Nat.choose 24 19 + Nat.choose 24 20 + Nat.choose 24 21 + Nat.choose 24 22 + Nat.choose 24 23 + Nat.choose 24 24) * 20 < 2 ^ 24) ∧
    (2 ^ 12 < 6 * (Nat.choose 12 11 + Nat.choose 12 12) * 100) ∧
    (2 ^ 12 < 6 * Nat.choose 12 12 * 1000) := by
  decide

end
end Platonic.AdiabaticOneWave
