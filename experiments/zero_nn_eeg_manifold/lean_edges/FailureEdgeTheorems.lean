/-
Failure-Edge Formalization v3 — Pure-Physics BCI, Manifold & Transformer Injection Boundaries
(Companion Lean 4 module for `experiments/zero_nn_eeg_manifold/`, compiled against
`project-89/Foundation` Lean 4.31.0-rc1 + Mathlib, `0 sorry`, standard axioms only).

Honest Scope Boundary:
  These theorems formalize exact geometric, probabilistic, spectral/Riemannian, dynamical,
  differential, and order-theoretic mechanisms characterizing the six empirical failure edges
  observed across our EEG/fMRI/motor-cortex and frozen-transformer experiments (`Pilots A-F4c`
  and live Muse Studio Blind Target tests). No theorem below asserts that a physical headset,
  biological cortex, or trained LLM checkpoint satisfies its idealized hypotheses without
  empirical measurement.

Six Failure-Edge Theorem Families (35 Kernel-Checked Theorems, ALL audited via `#print axioms`):
  Edge 1 — Covariate Shift, Riemannian Orthogonal Equivariance, Rank-1 Berger Obstruction,
           Lead-Field Kernel & Living-Mind CLR Mode-Collapse vs. Class-Share Guard (11 theorems):
    1a. `berger_unit_sphere_mode_collapse` (tight constant `R` + unit-sphere normalization `unitDir`)
    1b. `approx_recentering_margin_stability` (`|Δmargin| ≤ ‖δ - μ‖ * ‖p₁ - p₂‖`)
    1c. `approx_recentering_preserves_decision` (sufficient margin preservation under imperfect rest mean)
    1d. `spd_congruence_cancels_sensor_gain` (left-inverse congruence `W C_obs Wᵀ = C_true` when `W A = 1`)
    1e. `temporal_lead_field_kernel_blindspot` (multi-sample trajectory lift: ANY temporal/spectral/SPD
        decoder is strictly blind to cortical trajectories in `ker L`)
    1f. `symmetric_whitening_log_spd_orthogonal_invariance` (symmetric rest whitening `W (A Aᵀ) Wᵀ = 1`
        yields orthogonal polar factor `Q = W A ∈ O(n)`, commuting with Mathlib's spectral `cfc`
        functional calculus — including `cfc Real.log` — and preserving Log-SPD Frobenius distances)
    1g. `rank1_berger_source_surge_log_spd_obstruction` (rank-1 Berger alpha source-power surge
        `I + γ u uᵀ` has spectrum `{1, 1 + γ}`, exact Riemannian matrix logarithm
        `cfc Real.log (I + γ u uᵀ) = log(1 + γ) • (u uᵀ)`, and nonzero shift `(log(1 + γ))² > 0`)
    1h. `rank1_alpha_deflation_cancels_berger_surge` (`P_⊥ (I + γ u uᵀ) P_⊥ᵀ = P_⊥` identically)
    1i. `clr_unconstrained_absorbing_collapse` (exponential competitor decay & drift capture under EMA)
    1j. `clr_self_reinforcing_absorbing_basin` (inductive proof that greedy self-labeled EMA plasticity
        traps `argmax` on `c*` FOREVER from any strictly positive `t = 0` lead)
    1k. `clr_class_share_guard_prevents_capture` (share-capped EMA preserves simplex & bounds every
        class share strictly below `τ + α(1 - τ) < 1` for ALL `t` and ALL adversarial predictions)
  Edge 2 — Two-Sided `Θ(√d_η)` High-D kNN Phase Transition & Estimated-Projector Bounds (7 theorems):
    2a. `chebyshev_finite_prob_tail` (exact finite-probability Chebyshev tail inequality)
    2b. `high_dim_knn_inversion_chebyshev_bound` (upper bound `P(inversion) ≤ d_η v / Δ⁴`: safe regime)
    2c. `estimated_projector_distance_perturbation` (`|‖P̂(x-y)‖ - ‖s_x - s_y‖| ≤ ε * ‖x - y‖`)
    2d. `estimated_projector_preserves_knn_order` (finite-sample operator-error margin for kNN ranking)
    2e. `paley_zygmund_finite_prob` (exact finite-probability Paley-Zygmund inequality via Cauchy-Schwarz)
    2f. `fourth_moment_fourwise_indep_sum` (exact 4-way disjoint quadruple expansion
        `E[(∑ Z_r)⁴] ≤ d_η κ v² + 3 d_η (d_η - 1) v² ≤ (κ + 3)(d_η v)²`)
    2g. `high_dim_knn_anticoncentration_lower_bound` (anti-concentration LOWER bound: whenever
        `Δ² ≤ √(θ d_η v)`, `P(kNN inversion) ≥ (1 - θ)² / (2(κ + 3)) > 0`, completing the two-sided
        `Θ(√d_η)` phase transition with Theorem 2b)
  Edge 3 — Pre-Norm Residual Growth, `RMSNorm` Scale Invariance & Two-Sided Goldilocks Corridor (7 theorems):
    3a. `unit_chordal_step_le_two_kick` (`‖unitDir(x+w) - unitDir x‖ ≤ 2 * ‖w‖ / ‖x‖`)
    3b. `remaining_kick_budget_margin_bound` (quantitative lower bound on residual target distance)
    3c. `rmsnorm_block_relative_kick_bound` (`‖f(RMSNorm x)‖ / ‖x‖ ≤ (‖f 0‖ + L_f √d) / ‖x‖`)
    3d. `downstream_sensitivity_norm_decay` (additive perturbation sensitivity decay `≤ 2 K_rem ‖δ‖/(λ ‖x‖)`)
    3e. `rmsnorm_pos_scale_invariant` (`rmsNorm d (λ • h) = rmsNorm d h` for all `λ > 0`)
    3f. `prenorm_two_sided_asymptotic_collapse` (BOTH `λ → ∞` frozen-stream bound `≤ 2‖w‖/(λ‖h‖)` AND
        `λ → 0⁺` single-block context-overwrite bound `≤ 2λ‖h‖/‖w‖` for `λ • h + f(rmsNorm d (λ • h))`)
    3g. `prenorm_goldilocks_norm_corridor` (necessary finite two-sided Goldilocks corridor
        `(δ_keep ‖w‖)/(2 ‖h‖) ≤ λ ≤ (2 ‖w‖)/(δ_write ‖h‖)` explaining symmetric `Pilot D3E` Exp A collapse)
  Edge 4 — Exact Softmax Sink Derivative & Value-Coupled Attention Output Perturbation (3 theorems):
    4a. `softmax_content_mass_hasDerivAt` (`d/ds₀ [Z/(e^{s₀}+Z)] = -m(1-m)`)
    4b. `softmax_content_mass_strictAnti` (strict monotonicity for `Z > 0`)
    4c. `sink_value_and_logit_attention_perturbation` (exact closed-form decomposition and norm
        bounds coupling BOTH sink logit `s₀ → s₀'` AND sink value `v₀ → v₀'`)
  Edge 5 — Continuous `√K` SNR Scaling vs. Probabilistic `√(log |V|)` Hubness Ceiling (4 theorems):
    5a. `continuous_coherent_snr_sqrt_K_growth` (`|V|`-independent `√K` SNR & `O(σ²/(K μ²))` error tail)
    5b. `noisy_hard_argmax_hub_inversion` (single noise-aligned distractor hub flips hard top-1)
    5c. `indep_vocab_max_exceedance_lower_bound` (`P(∃ m < M, G_m ≥ μ) ≥ 1 - (1 - p₀)^M ≥ 1 - exp(-M p₀)`)
    5d. `vocab_log_hubness_failure_ceiling` (for sub-Gaussian tail `c_tail exp(-c_rate (μ/σ)²)`, whenever
        `(μ/σ)² ≤ (1/c_rate) log(c_tail M)`, hard top-1 failure probability is `≥ 1 - e⁻¹ > 0.632`)
  Edge 6 — Exact Mann-Whitney ROC-AUC Invariance vs. Block Mean & Variance Label-Shift Breach (3 theorems):
    6a. `mann_whitney_auc_strict_mono_invariant` (exact finite-sample ROC-AUC with `1/2` tie credit is
        invariant under ANY strictly increasing map `φ`)
    6b. `block_zscore_label_shift_threshold_breach` (exact mixture mean shift `(p_cal - p_eval)(μ₊ - μ₋)`)
    6c. `block_full_zscore_variance_shrinkage_amplification` (exact law of total variance
        `Var_mix(p) = v₀ + p(1-p)(μ₊ - μ₋)²` shrinks away from `p = 1/2`, strictly amplifying full
        `(s - m(p)) / σ(p)` static-threshold breaches on skewed blocks)
-/

import Mathlib

open scoped BigOperators RealInnerProductSpace Matrix
open Finset Real

namespace ZeroNNFailureEdges

/-! ## Shared Geometric Primitives -/

section SharedGeometry

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Unit-sphere normalization map `u(x) = ‖x‖⁻¹ • x`. -/
noncomputable def unitDir (x : E) : E :=
  (‖x‖⁻¹ : ℝ) • x

/-- Squared Frobenius norm `‖M‖_F² = tr(Mᵀ M)` on real square matrices. -/
def frobSq {n : ℕ} (M : Matrix (Fin n) (Fin n) ℝ) : ℝ :=
  Matrix.trace (Mᵀ * M)

end SharedGeometry

/-! ## Edge 1: Covariate-Shift Mode Collapse, Approximate Recentering, Riemannian SPD Whitening,
    Rank-1 Berger Obstruction, Temporal Lead-Field Blindspot & Living-Mind CLR Stability -/

section Edge1CovariateAndLeadField

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- **Theorem 1a (`berger_unit_sphere_mode_collapse`):**
With the TIGHT constant `R` (not `2R`) AND unit-sphere normalization `unitDir (x + δ)`:
if a covariate shift `δ` favors prototype `p c_star` over every competitor `p c` (`c ≠ c_star`)
by strictly more than `R * ‖p c_star - p c‖`, then for EVERY bounded centered neural state `x`
with `‖x‖ ≤ R` and nonzero `x + δ`, the unit-normalized shifted observation `unitDir (x + δ)`
strictly prefers `p c_star` over `p c`. -/
theorem berger_unit_sphere_mode_collapse
    {ι : Type*} (p : ι → E) (c_star : ι) (δ x : E) (R : ℝ)
    (hx : ‖x‖ ≤ R) (hne : x + δ ≠ 0)
    (hdom : ∀ c, c ≠ c_star →
      R * ‖p c_star - p c‖ < inner ℝ δ (p c_star - p c))
    (c : ι) (hc : c ≠ c_star) :
    inner ℝ (unitDir (x + δ)) (p c) < inner ℝ (unitDir (x + δ)) (p c_star) := by
  have hcs : |inner ℝ x (p c_star - p c)| ≤ ‖x‖ * ‖p c_star - p c‖ :=
    abs_real_inner_le_norm x (p c_star - p c)
  have hbound : -inner ℝ x (p c_star - p c) ≤ R * ‖p c_star - p c‖ := by
    have h1 : -inner ℝ x (p c_star - p c) ≤ |inner ℝ x (p c_star - p c)| := neg_le_abs _
    have h2 : ‖x‖ * ‖p c_star - p c‖ ≤ R * ‖p c_star - p c‖ :=
      mul_le_mul_of_nonneg_right hx (norm_nonneg _)
    linarith
  have hraw : 0 < inner ℝ (x + δ) (p c_star - p c) := by
    rw [inner_add_left]
    have hd := hdom c hc
    linarith
  have hinv_pos : 0 < (‖x + δ‖⁻¹ : ℝ) := inv_pos.mpr (norm_pos_iff.mpr hne)
  have hunit : 0 < inner ℝ (unitDir (x + δ)) (p c_star - p c) := by
    unfold unitDir
    rw [real_inner_smul_left]
    exact mul_pos hinv_pos hraw
  rw [inner_sub_right] at hunit
  linarith

/-- **Theorem 1b (`approx_recentering_margin_stability`):**
When subtracting an estimated rest baseline `μ` (which may differ from the true covariate shift `δ`),
the resulting inner-product decision-margin error between prototypes `p₁` and `p₂` is bounded by
`‖δ - μ‖ * ‖p₁ - p₂‖`. -/
theorem approx_recentering_margin_stability
    (x δ μ p₁ p₂ : E) :
    |(inner ℝ ((x + δ) - μ) p₁ - inner ℝ ((x + δ) - μ) p₂) -
        (inner ℝ x p₁ - inner ℝ x p₂)| ≤
      ‖δ - μ‖ * ‖p₁ - p₂‖ := by
  have hdiff :
      (inner ℝ ((x + δ) - μ) p₁ - inner ℝ ((x + δ) - μ) p₂) -
        (inner ℝ x p₁ - inner ℝ x p₂) =
      inner ℝ (δ - μ) (p₁ - p₂) := by
    rw [← inner_sub_right, ← inner_sub_right, ← inner_sub_left]
    congr 1
    abel
  rw [hdiff]
  exact abs_real_inner_le_norm (δ - μ) (p₁ - p₂)

/-- **Theorem 1c (`approx_recentering_preserves_decision`):**
Whenever the clean signal margin `inner ℝ x (p₁ - p₂)` strictly exceeds the residual rest-estimation
error `‖δ - μ‖ * ‖p₁ - p₂‖`, approximate rest recentering strictly preserves the correct decision. -/
theorem approx_recentering_preserves_decision
    (x δ μ p₁ p₂ : E)
    (hmargin : ‖δ - μ‖ * ‖p₁ - p₂‖ < inner ℝ x p₁ - inner ℝ x p₂) :
    inner ℝ ((x + δ) - μ) p₂ < inner ℝ ((x + δ) - μ) p₁ := by
  have hstab := approx_recentering_margin_stability x δ μ p₁ p₂
  have hlow : -(‖δ - μ‖ * ‖p₁ - p₂‖) ≤
      (inner ℝ ((x + δ) - μ) p₁ - inner ℝ ((x + δ) - μ) p₂) -
        (inner ℝ x p₁ - inner ℝ x p₂) :=
    neg_le_of_abs_le hstab
  linarith

/-- **Theorem 1d (`spd_congruence_cancels_sensor_gain`):**
Special case where `W` is an exact left-inverse of sensor gain `A` (`W * A = 1`, e.g., diagonal
electrode-impedance rescaling): congruence whitening yields `W * (A * C_true * Aᵀ) * Wᵀ = C_true`.
(See Theorem `1f` for general invertible mixing `A` under symmetric rest whitening `W = (A Aᵀ)^{-1/2}`,
where `Q = W * A ∈ O(n)` is an orthogonal polar factor, and Theorems `1g`–`1h` for the additive rank-1
Berger alpha source-power shift.) -/
theorem spd_congruence_cancels_sensor_gain
    {n : ℕ} (W A C_true : Matrix (Fin n) (Fin n) ℝ)
    (hWA : W * A = 1) :
    W * (A * C_true * Aᵀ) * Wᵀ = C_true := by
  have hATWT : Aᵀ * Wᵀ = 1 := by
    rw [← Matrix.transpose_mul, hWA, Matrix.transpose_one]
  calc
    W * (A * C_true * Aᵀ) * Wᵀ
        = (W * A) * C_true * (Aᵀ * Wᵀ) := by simp [Matrix.mul_assoc]
    _ = 1 * C_true * 1 := by rw [hWA, hATWT]
    _ = C_true := by simp

/-- **Theorem 1e (`temporal_lead_field_kernel_blindspot`):**
Lifting spatial rank-nullity to FULL multi-sample EEG recordings (`Fin T → Fin C → ℝ`):
for ANY linear lead-field operator `L : (Fin N → ℝ) →ₗ[ℝ] (Fin C → ℝ)` with `C < N`, there exists
a nonzero cortical source pattern `v ≠ 0` in `ker L` such that adding ANY time-varying activation
`a(t) • v` across `T` time samples leaves the ENTIRE `T × C` sensor recording unchanged.
Consequently, EVERY downstream temporal, spectral, or Log-SPD covariance decoder
`f : (Fin T → Fin C → ℝ) → α` is strictly blind to all dynamics along `v`. -/
theorem temporal_lead_field_kernel_blindspot
    {N C T : ℕ} (hCN : C < N)
    (L : (Fin N → ℝ) →ₗ[ℝ] (Fin C → ℝ)) :
    ∃ v : Fin N → ℝ, v ≠ 0 ∧ L v = 0 ∧
      ∀ {α : Type*} (f : (Fin T → Fin C → ℝ) → α)
        (S : Fin T → Fin N → ℝ) (a : Fin T → ℝ),
        f (fun t => L (S t + a t • v)) = f (fun t => L (S t)) := by
  have hfin : Module.finrank ℝ (Fin C → ℝ) < Module.finrank ℝ (Fin N → ℝ) := by
    simpa [Module.finrank_fin_fun] using hCN
  have hker_ne : LinearMap.ker L ≠ ⊥ := by
    intro hbot
    have hinj : Function.Injective L := LinearMap.ker_eq_bot.mp hbot
    have hle : Module.finrank ℝ (Fin N → ℝ) ≤ Module.finrank ℝ (Fin C → ℝ) :=
      LinearMap.finrank_le_finrank_of_injective hinj
    omega
  obtain ⟨v, hv_mem, hv_ne⟩ := Submodule.exists_mem_ne_zero_of_ne_bot hker_ne
  refine ⟨v, hv_ne, hv_mem, ?_⟩
  intro α f S a
  congr 1
  funext t
  have hLv : L v = 0 := hv_mem
  rw [map_add, map_smul, hLv, smul_zero, add_zero]

/-- **Theorem 1f (`symmetric_whitening_log_spd_orthogonal_invariance`):**
General square invertible sensor mixing `A` under symmetric rest whitening `W`
(`W * (A * Aᵀ) * Wᵀ = 1`, where rest source covariance is normalized to identity `C_rest = I`):
  (1) The polar factor `Q := W * A` is strictly orthogonal (`Q * Qᵀ = 1 ∧ Qᵀ * Q = 1`),
  (2) Whitening maps `A C Aᵀ` to the orthogonal conjugate `Q C Qᵀ`,
  (3) Mathlib's spectral continuous functional calculus `cfc f` (including the exact Riemannian
      matrix logarithm `f = Real.log`!) commutes with whitening up to the orthogonal rotation `Q`:
      `cfc f (W (A C₁ Aᵀ) Wᵀ) = Q * cfc f C₁ * Qᵀ`,
  (4) Consequently, the Log-SPD / functional-calculus Frobenius squared DISTANCE between ANY two
      symmetric covariances `C₁, C₂` is IDENTICALLY INVARIANT under `A` and `W`.
(Honest caveat: raw entrywise Log-SPD coordinates rotate by the unknown `Q ∈ O(n)`, so decoders
working in fixed coordinates across sessions — e.g. cross-session warm-start without re-alignment —
are not covered by `1f`.) -/
theorem symmetric_whitening_log_spd_orthogonal_invariance
    {n : ℕ} (W A C₁ C₂ : Matrix (Fin n) (Fin n) ℝ)
    (hW_white : W * (A * Aᵀ) * Wᵀ = 1)
    (hC₁ : C₁ᵀ = C₁) (hC₂ : C₂ᵀ = C₂)
    (f : ℝ → ℝ) :
    let Q := W * A
    (Q * Qᵀ = 1 ∧ Qᵀ * Q = 1) ∧
    cfc f (W * (A * C₁ * Aᵀ) * Wᵀ) = Q * cfc f C₁ * Qᵀ ∧
    frobSq (cfc f (W * (A * C₁ * Aᵀ) * Wᵀ) - cfc f (W * (A * C₂ * Aᵀ) * Wᵀ)) =
      frobSq (cfc f C₁ - cfc f C₂) := by
  intro Q
  have hQQ : Q * Qᵀ = 1 := by
    change (W * A) * (W * A)ᵀ = 1
    rw [Matrix.transpose_mul]
    simpa [Matrix.mul_assoc] using hW_white
  have hQTQ : Qᵀ * Q = 1 := mul_eq_one_comm.mp hQQ
  have hconj_eq : ∀ C : Matrix (Fin n) (Fin n) ℝ,
      W * (A * C * Aᵀ) * Wᵀ = Q * C * Qᵀ := by
    intro C
    change W * (A * C * Aᵀ) * Wᵀ = (W * A) * C * (W * A)ᵀ
    rw [Matrix.transpose_mul]
    simp [Matrix.mul_assoc]
  have hQ_star : star Q = Qᵀ := by
    rw [Matrix.star_eq_conjTranspose, Matrix.conjTranspose_eq_transpose_of_trivial]
  let U_Q : unitary (Matrix (Fin n) (Fin n) ℝ) :=
    ⟨Q, by
      show star Q * Q = 1 ∧ Q * star Q = 1
      rw [hQ_star]
      exact ⟨hQTQ, hQQ⟩⟩
  let φ := Unitary.conjStarAlgAut ℝ (Matrix (Fin n) (Fin n) ℝ) U_Q
  have hφ_apply : ∀ X : Matrix (Fin n) (Fin n) ℝ, φ X = Q * X * Qᵀ := by
    intro X
    change Q * X * star Q = Q * X * Qᵀ
    rw [hQ_star]
  have hφ_cont : Continuous φ := by
    have hfun : (φ : Matrix (Fin n) (Fin n) ℝ → Matrix (Fin n) (Fin n) ℝ) =
        fun X => Q * X * Qᵀ := funext hφ_apply
    rw [hfun]
    fun_prop
  have hcfc_comm : ∀ C : Matrix (Fin n) (Fin n) ℝ, Cᵀ = C →
      cfc f (W * (A * C * Aᵀ) * Wᵀ) = Q * cfc f C * Qᵀ := by
    intro C hCsym
    have hC_sa : IsSelfAdjoint C := by
      rw [IsSelfAdjoint, Matrix.star_eq_conjTranspose, Matrix.conjTranspose_eq_transpose_of_trivial]
      exact hCsym
    have hφC_sa : IsSelfAdjoint (φ C) := by
      rw [hφ_apply, IsSelfAdjoint, Matrix.star_eq_conjTranspose,
        Matrix.conjTranspose_eq_transpose_of_trivial]
      calc
        (Q * C * Qᵀ)ᵀ = (Qᵀ)ᵀ * (Q * C)ᵀ := Matrix.transpose_mul (Q * C) Qᵀ
        _ = Q * (Cᵀ * Qᵀ) := by rw [Matrix.transpose_transpose, Matrix.transpose_mul]
        _ = Q * C * Qᵀ := by simp [Q, hCsym, Matrix.mul_assoc]
    have hcont_f : ContinuousOn f (spectrum ℝ C) := by
      rw [continuousOn_iff_continuous_restrict]
      fun_prop
    have hmap := StarAlgHomClass.map_cfc φ f C hcont_f hφ_cont hC_sa hφC_sa
    rw [hconj_eq C, ← hφ_apply C, ← hmap, hφ_apply]
  have hcfc1 := hcfc_comm C₁ hC₁
  have hcfc2 := hcfc_comm C₂ hC₂
  have hfrob_conj : ∀ X : Matrix (Fin n) (Fin n) ℝ, frobSq (Q * X * Qᵀ) = frobSq X := by
    intro X
    unfold frobSq
    have hT : (Q * X * Qᵀ)ᵀ = Q * Xᵀ * Qᵀ := by
      calc
        (Q * X * Qᵀ)ᵀ = (Qᵀ)ᵀ * (Q * X)ᵀ := Matrix.transpose_mul (Q * X) Qᵀ
        _ = Q * (Xᵀ * Qᵀ) := by rw [Matrix.transpose_transpose, Matrix.transpose_mul]
        _ = Q * Xᵀ * Qᵀ := by simp [Q, Matrix.mul_assoc]
    have hprod : (Q * X * Qᵀ)ᵀ * (Q * X * Qᵀ) = Q * (Xᵀ * X) * Qᵀ := by
      rw [hT]
      calc
        (Q * Xᵀ * Qᵀ) * (Q * X * Qᵀ)
            = Q * Xᵀ * (Qᵀ * Q) * X * Qᵀ := by simp [Matrix.mul_assoc]
        _ = Q * Xᵀ * 1 * X * Qᵀ := by rw [hQTQ]
        _ = Q * (Xᵀ * X) * Qᵀ := by simp [Matrix.mul_assoc]
    rw [hprod, Matrix.trace_mul_comm (Q * (Xᵀ * X)) Qᵀ, ← Matrix.mul_assoc, hQTQ, Matrix.one_mul]
  refine ⟨⟨hQQ, hQTQ⟩, hcfc1, ?_⟩
  rw [hcfc1, hcfc2]
  have hsub : Q * cfc f C₁ * Qᵀ - Q * cfc f C₂ * Qᵀ = Q * (cfc f C₁ - cfc f C₂) * Qᵀ := by
    rw [Matrix.mul_sub, Matrix.sub_mul]
  rw [hsub, hfrob_conj]

/-- **Theorem 1g (`rank1_berger_source_surge_log_spd_obstruction`):**
Direct Riemannian model of the eyes-closed Berger alpha source-power surge (`C_surge = I + γ u uᵀ`,
with unit alpha-source direction `uᵀ u = 1` and power surge `γ > 0`, after rest whitening):
  (1) `I + γ u uᵀ` has exact eigenvalue `1 + γ` along `u` and `1` on `u^⊥`,
  (2) Its exact Riemannian matrix logarithm via Mathlib's spectral `cfc Real.log` equals
      `cfc Real.log (1 + γ • (u uᵀ)) = Real.log (1 + γ) • (u uᵀ)`,
  (3) Its exact Log-SPD squared Frobenius displacement from the whitened identity is
      `frobSq (cfc Real.log (1 + γ • (u uᵀ))) = (Real.log (1 + γ))² > 0`.
Thus rest-covariance whitening alone CANNOT cancel a state-dependent rank-1 Berger power surge! -/
theorem rank1_berger_source_surge_log_spd_obstruction
    {n : ℕ} (u : Fin n → ℝ) (hu : dotProduct u u = 1)
    (γ : ℝ) (hγ : 0 < γ) :
    let P_u : Matrix (Fin n) (Fin n) ℝ := Matrix.vecMulVec u u
    let M : Matrix (Fin n) (Fin n) ℝ := (1 : Matrix (Fin n) (Fin n) ℝ) + γ • P_u
    M *ᵥ u = (1 + γ) • u ∧
    (∀ v : Fin n → ℝ, dotProduct u v = 0 → M *ᵥ v = v) ∧
    cfc Real.log M = Real.log (1 + γ) • P_u ∧
    frobSq (cfc Real.log M) = (Real.log (1 + γ)) ^ 2 ∧
    0 < frobSq (cfc Real.log M) := by
  intro P_u M
  have hP_sym : P_uᵀ = P_u := by
    ext i j
    simp [P_u, Matrix.vecMulVec_apply, mul_comm]
  have hP_mulVec : ∀ v : Fin n → ℝ, P_u *ᵥ v = (dotProduct u v) • u := by
    intro v
    ext i
    simp only [P_u, Matrix.mulVec, dotProduct, Matrix.vecMulVec_apply, Pi.smul_apply, smul_eq_mul]
    calc
      ∑ j : Fin n, u i * u j * v j
          = ∑ j : Fin n, (u j * v j) * u i := by
              apply Finset.sum_congr rfl; intro j _; ring
      _ = (∑ j : Fin n, u j * v j) * u i := (Finset.sum_mul _ _ _).symm
  have hP_idem : P_u * P_u = P_u := by
    ext i j
    simp only [P_u, Matrix.mul_apply, Matrix.vecMulVec_apply]
    calc
      ∑ k : Fin n, (u i * u k) * (u k * u j)
          = (u i * u j) * ∑ k : Fin n, u k * u k := by
              rw [Finset.mul_sum]; apply Finset.sum_congr rfl; intro k _; ring
      _ = (u i * u j) * dotProduct u u := rfl
      _ = u i * u j := by rw [hu, mul_one]
  have hP_trace : Matrix.trace P_u = 1 := by
    change ∑ i : Fin n, u i * u i = 1
    exact hu
  have hMu : M *ᵥ u = (1 + γ) • u := by
    simp only [M, Matrix.add_mulVec, Matrix.one_mulVec, Matrix.smul_mulVec, hP_mulVec u, hu, one_smul]
    module
  have hMv : ∀ v : Fin n → ℝ, dotProduct u v = 0 → M *ᵥ v = v := by
    intro v hv
    simp only [M, Matrix.add_mulVec, Matrix.one_mulVec, Matrix.smul_mulVec, hP_mulVec v, hv,
      zero_smul, smul_zero, add_zero]
  have hM_sym : Mᵀ = M := by
    simp [M, Matrix.transpose_add, Matrix.transpose_smul, Matrix.transpose_one, hP_sym]
  have hM_sa : IsSelfAdjoint M := by
    rw [IsSelfAdjoint, Matrix.star_eq_conjTranspose, Matrix.conjTranspose_eq_transpose_of_trivial]
    exact hM_sym
  have hM_herm : Matrix.IsHermitian M := hM_sa
  have hquad_zero : (M - 1) * (M - (1 + γ) • (1 : Matrix (Fin n) (Fin n) ℝ)) = 0 := by
    have h1 : M - 1 = γ • P_u := by simp [M]
    have h2 : M - (1 + γ) • (1 : Matrix (Fin n) (Fin n) ℝ) = γ • (P_u - 1) := by
      simp only [M, add_smul, one_smul, smul_sub]
      abel
    rw [h1, h2, Matrix.smul_mul, Matrix.mul_smul, smul_smul, Matrix.mul_sub, hP_idem,
      Matrix.mul_one, sub_self, smul_zero]
  have hspec_sub : ∀ t ∈ spectrum ℝ M, t = 1 ∨ t = 1 + γ := by
    intro t ht
    rw [hM_herm.spectrum_real_eq_range_eigenvalues] at ht
    obtain ⟨j, rfl⟩ := ht
    set e : Fin n → ℝ := ⇑(hM_herm.eigenvectorBasis j)
    have he_ne : e ≠ 0 := by
      intro hzero
      have hne_lp := hM_herm.eigenvectorBasis.orthonormal.ne_zero j
      apply hne_lp
      ext i
      exact congr_fun hzero i
    have hMe : M *ᵥ e = (hM_herm.eigenvalues j) • e := hM_herm.mulVec_eigenvectorBasis j
    have hA1 : (M - (1 + γ) • (1 : Matrix (Fin n) (Fin n) ℝ)) *ᵥ e =
        (hM_herm.eigenvalues j - (1 + γ)) • e := by
      rw [Matrix.sub_mulVec, hMe, Matrix.smul_mulVec, Matrix.one_mulVec, sub_smul]
    have hA2 : (M - 1) *ᵥ e = (hM_herm.eigenvalues j - 1) • e := by
      rw [Matrix.sub_mulVec, hMe, Matrix.one_mulVec]
      module
    have hzero_vec : ((hM_herm.eigenvalues j - 1) * (hM_herm.eigenvalues j - (1 + γ))) • e = 0 := by
      calc
        ((hM_herm.eigenvalues j - 1) * (hM_herm.eigenvalues j - (1 + γ))) • e
            = (hM_herm.eigenvalues j - (1 + γ)) • ((M - 1) *ᵥ e) := by
                rw [hA2, smul_smul, mul_comm]
        _ = (M - 1) *ᵥ ((hM_herm.eigenvalues j - (1 + γ)) • e) := by
                rw [Matrix.mulVec_smul]
        _ = (M - 1) *ᵥ ((M - (1 + γ) • (1 : Matrix (Fin n) (Fin n) ℝ)) *ᵥ e) := by
                rw [hA1]
        _ = ((M - 1) * (M - (1 + γ) • (1 : Matrix (Fin n) (Fin n) ℝ))) *ᵥ e := by
                rw [Matrix.mulVec_mulVec]
        _ = 0 := by rw [hquad_zero, Matrix.zero_mulVec]
    have hprod_zero : (hM_herm.eigenvalues j - 1) * (hM_herm.eigenvalues j - (1 + γ)) = 0 := by
      rcases smul_eq_zero.mp hzero_vec with hsc | hvec
      · exact hsc
      · exact absurd hvec he_ne
    rcases mul_eq_zero.mp hprod_zero with h1 | h2
    · left; linarith
    · right; linarith
  set c : ℝ := Real.log (1 + γ) / γ
  have heqOn : (spectrum ℝ M).EqOn Real.log (fun t : ℝ => c * (t - 1)) := by
    intro t ht
    rcases hspec_sub t ht with rfl | rfl
    · simp
    · dsimp only [c]
      field_simp [hγ.ne']
      ring
  have hcfc_log : cfc Real.log M = Real.log (1 + γ) • P_u := by
    have h1 : cfc Real.log M = cfc (fun t : ℝ => c * (t - 1)) M := cfc_congr heqOn
    have h2 : cfc (fun t : ℝ => c * (t - 1)) M = c • cfc (fun t : ℝ => t - 1) M :=
      cfc_const_mul c (fun t : ℝ => t - 1) M
    have h3 : cfc (fun t : ℝ => t - 1) M = cfc (fun t : ℝ => t) M - cfc (fun _ : ℝ => (1 : ℝ)) M :=
      cfc_sub (a := M) (f := fun t : ℝ => t) (g := fun _ : ℝ => (1 : ℝ))
    have h4 : cfc (fun t : ℝ => t) M = M := cfc_id' ℝ M hM_sa
    have h5 : cfc (fun _ : ℝ => (1 : ℝ)) M = 1 := cfc_const_one ℝ M
    rw [h1, h2, h3, h4, h5]
    have hsub : M - 1 = γ • P_u := by simp [M]
    rw [hsub, smul_smul]
    congr 1
    dsimp only [c]
    field_simp [hγ.ne']
  have hfrob : frobSq (cfc Real.log M) = (Real.log (1 + γ)) ^ 2 := by
    rw [hcfc_log]
    unfold frobSq
    rw [Matrix.transpose_smul, hP_sym, Matrix.smul_mul, Matrix.mul_smul, smul_smul, hP_idem,
      Matrix.trace_smul, hP_trace, smul_eq_mul, mul_one, sq]
  have hlog_pos : 0 < Real.log (1 + γ) := Real.log_pos (by linarith)
  refine ⟨hMu, hMv, hcfc_log, hfrob, ?_⟩
  rw [hfrob]
  exact sq_pos_of_pos hlog_pos

/-- **Theorem 1h (`rank1_alpha_deflation_cancels_berger_surge`):**
Projecting the whitened Berger-perturbed covariance `1 + γ • (u uᵀ)` onto the orthogonal complement
`P_⊥ = 1 - u uᵀ` cancels the state-dependent Berger power surge `γ` identically for ALL `γ ∈ ℝ`.
(Honest caveat: `P_⊥` is singular rank-`n - 1` PSD, so feeding deflated covariances into a matrix
logarithm requires projecting onto an `(n - 1) × n` orthonormal complement basis `V_⊥` with
`V_⊥ V_⊥ᵀ = I_{n-1}` rather than applying `logm` directly in `ℝ^{n × n}`; assumes exact `u` and
erases any task signal collinear with `u`.) -/
theorem rank1_alpha_deflation_cancels_berger_surge
    {n : ℕ} (u : Fin n → ℝ) (hu : dotProduct u u = 1) (γ : ℝ) :
    let P_u : Matrix (Fin n) (Fin n) ℝ := Matrix.vecMulVec u u
    let P_perp : Matrix (Fin n) (Fin n) ℝ := 1 - P_u
    P_perp * (1 + γ • P_u) * P_perpᵀ = P_perp := by
  intro P_u P_perp
  have hP_sym : P_uᵀ = P_u := by
    ext i j
    simp [P_u, Matrix.vecMulVec_apply, mul_comm]
  have hP_idem : P_u * P_u = P_u := by
    ext i j
    simp only [P_u, Matrix.mul_apply, Matrix.vecMulVec_apply]
    calc
      ∑ k : Fin n, (u i * u k) * (u k * u j)
          = (u i * u j) * ∑ k : Fin n, u k * u k := by
              rw [Finset.mul_sum]; apply Finset.sum_congr rfl; intro k _; ring
      _ = (u i * u j) * dotProduct u u := rfl
      _ = u i * u j := by rw [hu, mul_one]
  have hperp_sym : P_perpᵀ = P_perp := by
    simp [P_perp, Matrix.transpose_sub, Matrix.transpose_one, hP_sym]
  have hperp_Pu : P_perp * P_u = 0 := by
    simp [P_perp, Matrix.sub_mul, hP_idem]
  have hperp_idem : P_perp * P_perp = P_perp := by
    calc
      P_perp * P_perp = P_perp * (1 - P_u) := rfl
      _ = P_perp * 1 - P_perp * P_u := Matrix.mul_sub _ _ _
      _ = P_perp := by rw [Matrix.mul_one, hperp_Pu, sub_zero]
  rw [hperp_sym, Matrix.mul_add, Matrix.mul_one, Matrix.mul_smul, hperp_Pu, smul_zero, add_zero,
    hperp_idem]

/-! ### Edge 1 / Living Mind: Unconstrained CLR Absorbing Collapse vs. Class-Share Cap Guard -/

/-- Unconstrained EMA weight update `W(t+1, c) = (1 - α) W(t, c) + α * 1[pred = c]`. -/
def clrWeightStep {ι : Type*} [DecidableEq ι] (α : ℝ) (W : ι → ℝ) (pred : ι) : ι → ℝ :=
  fun c => (1 - α) * W c + if pred = c then α else 0

/-- Unconstrained EMA prototype update `Z(t+1, c) = (1 - α) • Z(t, c) + α * 1[pred = c] • u`. -/
def clrProtoStep {ι E : Type*} [DecidableEq ι] [AddCommGroup E] [Module ℝ E]
    (α : ℝ) (Z : ι → E) (pred : ι) (u : E) : ι → E :=
  fun c => (1 - α) • Z c + if pred = c then α • u else 0

/-- Idealized share-guarded probability-simplex EMA weight update. -/
noncomputable def clrGuardedWeightStep {ι : Type*} [DecidableEq ι]
    (α τ : ℝ) (W : ι → ℝ) (pred : ι) : ι → ℝ :=
  if W pred < τ then clrWeightStep α W pred else W

/-- **Theorem 1i (`clr_unconstrained_absorbing_collapse`):**
Under unconstrained self-labeled EMA plasticity locked onto a single class `c_star` with drift
vector `u_drift` (`0 < α < 1`):
  (1) Total class-weight mass remains `1`,
  (2) Every competitor class `c ≠ c_star` decays exponentially (`W t c = (1 - α)^t W 0 c` and
      `‖Z t c‖ = (1 - α)^t ‖Z 0 c‖`),
  (3) The captured class's share converges exponentially to `1`: `1 - W t c_star = (1 - α)^t (1 - W 0 c_star)`,
  (4) The captured prototype converges exponentially to `u_drift`: `‖Z t c_star - u_drift‖ = (1 - α)^t ‖Z 0 c_star - u_drift‖`. -/
theorem clr_unconstrained_absorbing_collapse
    {ι : Type*} [Fintype ι] [DecidableEq ι]
    (α : ℝ) (hα0 : 0 < α) (hα1 : α < 1)
    (c_star : ι) (u_drift : E)
    (W : ℕ → ι → ℝ) (Z : ℕ → ι → E)
    (hW_sum0 : ∑ c : ι, W 0 c = 1)
    (hW_step : ∀ t, W (t + 1) = clrWeightStep α (W t) c_star)
    (hZ_step : ∀ t, Z (t + 1) = clrProtoStep α (Z t) c_star u_drift)
    (t : ℕ) :
    (∑ c : ι, W t c = 1) ∧
    (∀ c, c ≠ c_star →
      W t c = (1 - α) ^ t * W 0 c ∧
      Z t c = (1 - α) ^ t • Z 0 c ∧
      ‖Z t c‖ = (1 - α) ^ t * ‖Z 0 c‖) ∧
    (1 - W t c_star = (1 - α) ^ t * (1 - W 0 c_star)) ∧
    (Z t c_star - u_drift = (1 - α) ^ t • (Z 0 c_star - u_drift) ∧
      ‖Z t c_star - u_drift‖ = (1 - α) ^ t * ‖Z 0 c_star - u_drift‖) := by
  have h1m_pos : 0 < 1 - α := by linarith
  have h1m_pow_nonneg : ∀ k : ℕ, 0 ≤ (1 - α) ^ k := fun k => pow_nonneg h1m_pos.le k
  have hsum : ∀ k, ∑ c : ι, W k c = 1 := by
    intro k
    induction k with
    | zero => exact hW_sum0
    | succ k ih =>
        rw [hW_step k]
        unfold clrWeightStep
        rw [Finset.sum_add_distrib, ← Finset.mul_sum, ih]
        have hdelta : ∑ c : ι, (if c_star = c then α else 0) = α := by
          simp
        rw [hdelta]
        ring
  have hcomp_W : ∀ k c, c ≠ c_star → W k c = (1 - α) ^ k * W 0 c := by
    intro k
    induction k with
    | zero => intro c _; simp
    | succ k ih =>
        intro c hc
        rw [hW_step k]
        unfold clrWeightStep
        have hne : c_star ≠ c := hc.symm
        simp only [hne, ↓reduceIte, add_zero, ih c hc, pow_succ]
        ring
  have hcomp_Z : ∀ k c, c ≠ c_star → Z k c = (1 - α) ^ k • Z 0 c := by
    intro k
    induction k with
    | zero => intro c _; simp
    | succ k ih =>
        intro c hc
        rw [hZ_step k]
        unfold clrProtoStep
        have hne : c_star ≠ c := hc.symm
        simp only [hne, ↓reduceIte, add_zero, ih c hc, smul_smul, pow_succ]
        congr 1
        ring
  have hcap_W : ∀ k, 1 - W k c_star = (1 - α) ^ k * (1 - W 0 c_star) := by
    intro k
    induction k with
    | zero => simp
    | succ k ih =>
        rw [hW_step k]
        unfold clrWeightStep
        simp only [↓reduceIte, pow_succ]
        nlinarith [ih]
  have hcap_Z : ∀ k, Z k c_star - u_drift = (1 - α) ^ k • (Z 0 c_star - u_drift) := by
    intro k
    induction k with
    | zero => simp
    | succ k ih =>
        rw [hZ_step k]
        unfold clrProtoStep
        simp only [↓reduceIte]
        have hstep : (1 - α) • Z k c_star + α • u_drift - u_drift =
            (1 - α) • (Z k c_star - u_drift) := by
          module
        rw [hstep, ih, smul_smul, pow_succ]
        congr 1
        ring
  refine ⟨hsum t, ?_, hcap_W t, hcap_Z t, ?_⟩
  · intro c hc
    refine ⟨hcomp_W t c hc, hcomp_Z t c hc, ?_⟩
    rw [hcomp_Z t c hc, norm_smul, Real.norm_eq_abs, abs_of_nonneg (h1m_pow_nonneg t)]
  · rw [hcap_Z t, norm_smul, Real.norm_eq_abs, abs_of_nonneg (h1m_pow_nonneg t)]

/-- **Theorem 1j (`clr_self_reinforcing_absorbing_basin`):**
True dynamical-systems absorbing-basin theorem (NO assumption that `pred t = c_star` for `t > 0`!):
Under ANY greedy argmax policy `pred t ∈ argmax_c ⟪u_drift, Z t c⟫` driving unconstrained EMA
plasticity `Z (t + 1) = clrProtoStep α (Z t) (pred t) u_drift` with nonzero constant drift
`u_drift ≠ 0` and `0 < α < 1`:
if `c_star` has ANY strictly positive initial lead at `t = 0` alone
(`∀ c ≠ c_star, ⟪u_drift, Z 0 c⟫ < ⟪u_drift, Z 0 c_star⟫`), THEN by induction for ALL `t : ℕ`:
  (1) `pred t = c_star` FOREVER (greedy self-labeling stays permanently trapped on `c_star`),
  (2) `∀ c ≠ c_star`, the margin obeys the exact growth law
      `⟪u_drift, Z t c_star - Z t c⟫ = (1 - α)^t ⟪u_drift, Z 0 c_star - Z 0 c⟫ + (1 - (1 - α)^t) ‖u_drift‖² > 0`. -/
theorem clr_self_reinforcing_absorbing_basin
    {ι : Type*} [DecidableEq ι]
    (α : ℝ) (hα0 : 0 < α) (hα1 : α < 1)
    (c_star : ι) (u_drift : E) (hu_ne : u_drift ≠ 0)
    (Z : ℕ → ι → E) (pred : ℕ → ι)
    (hgreedy : ∀ t c, inner ℝ u_drift (Z t c) ≤ inner ℝ u_drift (Z t (pred t)))
    (hZ_step : ∀ t, Z (t + 1) = clrProtoStep α (Z t) (pred t) u_drift)
    (hinit : ∀ c, c ≠ c_star → inner ℝ u_drift (Z 0 c) < inner ℝ u_drift (Z 0 c_star)) :
    ∀ t : ℕ,
      pred t = c_star ∧
      (∀ c, c ≠ c_star →
        inner ℝ u_drift (Z t c) < inner ℝ u_drift (Z t c_star) ∧
        inner ℝ u_drift (Z t c_star - Z t c) =
          (1 - α) ^ t * inner ℝ u_drift (Z 0 c_star - Z 0 c) +
            (1 - (1 - α) ^ t) * ‖u_drift‖ ^ 2) := by
  have hu2_pos : 0 < ‖u_drift‖ ^ 2 := sq_pos_of_pos (norm_pos_iff.mpr hu_ne)
  have h1m_pos : 0 < 1 - α := by linarith
  have hmain : ∀ t : ℕ,
      ∀ c, c ≠ c_star →
        inner ℝ u_drift (Z t c) < inner ℝ u_drift (Z t c_star) ∧
        inner ℝ u_drift (Z t c_star - Z t c) =
          (1 - α) ^ t * inner ℝ u_drift (Z 0 c_star - Z 0 c) +
            (1 - (1 - α) ^ t) * ‖u_drift‖ ^ 2 := by
    intro t
    induction t with
    | zero =>
        intro c hc
        exact ⟨hinit c hc, by simp⟩
    | succ t ih =>
        have hpred_t : pred t = c_star := by
          by_contra hne
          have hlt := (ih (pred t) hne).1
          have hge := hgreedy t c_star
          linarith
        intro c hc
        have hdiff : Z (t + 1) c_star - Z (t + 1) c =
            (1 - α) • (Z t c_star - Z t c) + α • u_drift := by
          rw [hZ_step t, hpred_t]
          unfold clrProtoStep
          have hne : c_star ≠ c := hc.symm
          simp only [↓reduceIte, hne, add_zero]
          module
        have hinner : inner ℝ u_drift (Z (t + 1) c_star - Z (t + 1) c) =
            (1 - α) * inner ℝ u_drift (Z t c_star - Z t c) + α * ‖u_drift‖ ^ 2 := by
          rw [hdiff, inner_add_right, real_inner_smul_right, real_inner_smul_right,
            real_inner_self_eq_norm_sq]
        have hprev := ih c hc
        have hprev_pos : 0 < inner ℝ u_drift (Z t c_star - Z t c) := by
          rw [inner_sub_right]; linarith [hprev.1]
        have hnext_pos : 0 < inner ℝ u_drift (Z (t + 1) c_star - Z (t + 1) c) := by
          rw [hinner]
          nlinarith
        have hlt_next : inner ℝ u_drift (Z (t + 1) c) < inner ℝ u_drift (Z (t + 1) c_star) := by
          rw [inner_sub_right] at hnext_pos
          linarith
        have hform : inner ℝ u_drift (Z (t + 1) c_star - Z (t + 1) c) =
            (1 - α) ^ (t + 1) * inner ℝ u_drift (Z 0 c_star - Z 0 c) +
              (1 - (1 - α) ^ (t + 1)) * ‖u_drift‖ ^ 2 := by
          rw [hinner, hprev.2, pow_succ]
          ring
        exact ⟨hlt_next, hform⟩
  intro t
  refine ⟨?_, hmain t⟩
  by_contra hne
  have hlt := (hmain t (pred t) hne).1
  have hge := hgreedy t c_star
  linarith

/-- **Theorem 1k (`clr_class_share_guard_prevents_capture`):**
Idealized probability-simplex share-capped EMA weight guard (`clrGuardedWeightStep`, all-class
decay, fixed step `α ∈ (0, 1)`, cap `τ < 1`, simplex initialization `∑ W 0 = 1`):
For ANY (even permanently adversarial!) prediction sequence `pred : ℕ → ι`:
  (1) `W t` stays on the probability simplex (`∀ c, 0 ≤ W t c` and `∑ c, W t c = 1`),
  (2) Every class share stays strictly bounded by `W t c ≤ τ + α * (1 - τ) < 1`,
  (3) For EVERY class `c_star`, remaining competitor mass satisfies
      `∑ c ∈ Finset.univ.erase c_star, W t c ≥ (1 - α) * (1 - τ) > 0` for ALL `t : ℕ`!
(Honest caveat: this formalizes the idealized simplex guard, NOT `muse_engine.py`'s current
unnormalized heuristic — which starts weights at `0`, skips the guard for `clr_updates < 6`,
decays only `pred_i`, and adds variable `w_b = 0.45 * r_t * c12` — and caps weight shares rather
than coupling back into prototype drift `Z t`.) -/
theorem clr_class_share_guard_prevents_capture
    {ι : Type*} [Fintype ι] [DecidableEq ι]
    (α τ : ℝ) (hα0 : 0 < α) (hα1 : α < 1) (hτ1 : τ < 1)
    (W : ℕ → ι → ℝ) (pred : ℕ → ι)
    (hW0_nonneg : ∀ c, 0 ≤ W 0 c)
    (hW0_sum : ∑ c : ι, W 0 c = 1)
    (hW0_cap : ∀ c, W 0 c ≤ τ + α * (1 - τ))
    (hW_step : ∀ t, W (t + 1) = clrGuardedWeightStep α τ (W t) (pred t)) :
    (τ + α * (1 - τ) < 1) ∧
    (0 < (1 - α) * (1 - τ)) ∧
    ∀ t : ℕ,
      (∀ c, 0 ≤ W t c) ∧
      (∑ c : ι, W t c = 1) ∧
      (∀ c, W t c ≤ τ + α * (1 - τ)) ∧
      (∀ c_star : ι, (1 - α) * (1 - τ) ≤ ∑ c ∈ Finset.univ.erase c_star, W t c) := by
  have h1mα : 0 < 1 - α := by linarith
  have h1mτ : 0 < 1 - τ := by linarith
  have hprod_pos : 0 < (1 - α) * (1 - τ) := mul_pos h1mα h1mτ
  have hcap_lt1 : τ + α * (1 - τ) < 1 := by nlinarith
  have hinv : ∀ t : ℕ,
      (∀ c, 0 ≤ W t c) ∧ (∑ c : ι, W t c = 1) ∧ (∀ c, W t c ≤ τ + α * (1 - τ)) := by
    intro t
    induction t with
    | zero => exact ⟨hW0_nonneg, hW0_sum, hW0_cap⟩
    | succ t ih =>
        rcases ih with ⟨hnn, hsum, hcap⟩
        rw [hW_step t]
        unfold clrGuardedWeightStep
        split_ifs with hlt
        · refine ⟨?_, ?_, ?_⟩
          · intro c
            unfold clrWeightStep
            have h1 : 0 ≤ (1 - α) * W t c := mul_nonneg h1mα.le (hnn c)
            split_ifs <;> linarith
          · unfold clrWeightStep
            rw [Finset.sum_add_distrib, ← Finset.mul_sum, hsum]
            have hdelta : ∑ c : ι, (if pred t = c then α else 0) = α := by simp
            rw [hdelta]
            ring
          · intro c
            unfold clrWeightStep
            split_ifs with hpc
            · subst hpc
              nlinarith
            · have hle : (1 - α) * W t c ≤ W t c := by nlinarith [hnn c]
              linarith [hcap c]
        · exact ⟨hnn, hsum, hcap⟩
  refine ⟨hcap_lt1, hprod_pos, ?_⟩
  intro t
  rcases hinv t with ⟨hnn, hsum, hcap⟩
  refine ⟨hnn, hsum, hcap, ?_⟩
  intro c_star
  have hsplit := Finset.add_sum_erase Finset.univ (fun c => W t c) (Finset.mem_univ c_star)
  have hc := hcap c_star
  nlinarith

end Edge1CovariateAndLeadField

/-! ## Edge 2: Two-Sided `Θ(√d_η)` High-Dimensional Distance Concentration / Anti-Concentration
    & Estimated-Projector Bounds -/

section Edge2HighDimConcentration

/-- Finite probability space expectation `∑ ω, w ω * X ω`. -/
def finExpect {Ω : Type*} [Fintype Ω] (w : Ω → ℝ) (X : Ω → ℝ) : ℝ :=
  ∑ ω : Ω, w ω * X ω

/-- Finite probability space tail probability `P(X ≥ t)`. -/
noncomputable def finProbGe {Ω : Type*} [Fintype Ω] [DecidableEq Ω]
    (w : Ω → ℝ) (X : Ω → ℝ) (t : ℝ) : ℝ :=
  ∑ ω ∈ Finset.univ.filter (fun ω => t ≤ X ω), w ω

/-- **Theorem 2a (`chebyshev_finite_prob_tail`):**
Exact Chebyshev upper bound on any finite probability space `(Ω, w)`: for any random variable `X`
with `E[X] = μ` and threshold `t > 0`, `P(X - μ ≥ t) ≤ E[(X - μ)²] / t²`. -/
theorem chebyshev_finite_prob_tail
    {Ω : Type*} [Fintype Ω] [DecidableEq Ω]
    (w : Ω → ℝ) (hw_nonneg : ∀ ω, 0 ≤ w ω)
    (X : Ω → ℝ) (μ t : ℝ) (ht : 0 < t) :
    finProbGe w (fun ω => X ω - μ) t ≤
      finExpect w (fun ω => (X ω - μ) ^ 2) / t ^ 2 := by
  classical
  have ht2 : 0 < t ^ 2 := sq_pos_of_pos ht
  rw [le_div_iff₀ ht2]
  unfold finProbGe finExpect
  rw [Finset.sum_mul]
  calc
    ∑ ω ∈ Finset.univ.filter (fun ω => t ≤ X ω - μ), w ω * t ^ 2
        ≤ ∑ ω ∈ Finset.univ.filter (fun ω => t ≤ X ω - μ), w ω * (X ω - μ) ^ 2 := by
          apply Finset.sum_le_sum
          intro ω hω
          have hge : t ≤ X ω - μ := (Finset.mem_filter.mp hω).2
          have hsq : t ^ 2 ≤ (X ω - μ) ^ 2 := by
            nlinarith
          exact mul_le_mul_of_nonneg_left hsq (hw_nonneg ω)
    _ ≤ ∑ ω : Ω, w ω * (X ω - μ) ^ 2 := by
          apply Finset.sum_le_univ_sum_of_nonneg
          intro ω
          exact mul_nonneg (hw_nonneg ω) (sq_nonneg _)

/-- **Theorem 2b (`high_dim_knn_inversion_chebyshev_bound`):**
UPPER tail bound (sufficient condition for kNN safety when `Δ² ≫ √(d_η v_coord)`):
Across `d_η` pairwise-uncorrelated zero-mean ambient nuisance coordinate differences `Z_r` with
`E[Z_r²] ≤ v_coord`, `P(∑_{r < d_η} Z_r ≥ Δ²) ≤ (d_η * v_coord) / Δ⁴`.
(Paired with Theorem `2g`'s Paley-Zygmund anti-concentration LOWER bound to establish the full
two-sided `Θ(√d_η)` phase transition.) -/
theorem high_dim_knn_inversion_chebyshev_bound
    {Ω : Type*} [Fintype Ω] [DecidableEq Ω] {d_η : ℕ}
    (w : Ω → ℝ) (hw_nonneg : ∀ ω, 0 ≤ w ω)
    (Z : Fin d_η → Ω → ℝ) (v_coord Δ_sq : ℝ)
    (hΔ : 0 < Δ_sq)
    (hvar : ∀ r : Fin d_η, finExpect w (fun ω => (Z r ω) ^ 2) ≤ v_coord)
    (huncorr : ∀ r₁ r₂ : Fin d_η, r₁ ≠ r₂ →
      finExpect w (fun ω => Z r₁ ω * Z r₂ ω) = 0) :
    finProbGe w (fun ω => ∑ r : Fin d_η, Z r ω) Δ_sq ≤
      ((d_η : ℝ) * v_coord) / Δ_sq ^ 2 := by
  have hcheb := chebyshev_finite_prob_tail w hw_nonneg (fun ω => ∑ r : Fin d_η, Z r ω) 0 Δ_sq hΔ
  simp only [sub_zero] at hcheb
  have hsum_sq :
      finExpect w (fun ω => (∑ r : Fin d_η, Z r ω) ^ 2) =
        ∑ r : Fin d_η, finExpect w (fun ω => (Z r ω) ^ 2) := by
    unfold finExpect
    have hexpand : ∀ ω : Ω,
        w ω * (∑ r : Fin d_η, Z r ω) ^ 2 =
          ∑ r₁ : Fin d_η, ∑ r₂ : Fin d_η, w ω * (Z r₁ ω * Z r₂ ω) := by
      intro ω
      rw [sq, Finset.sum_mul_sum, Finset.mul_sum]
      apply Finset.sum_congr rfl
      intro r₁ _
      rw [Finset.mul_sum]
    simp_rw [hexpand]
    rw [Finset.sum_comm]
    have hswap :
        ∑ r₁ : Fin d_η, ∑ ω : Ω, ∑ r₂ : Fin d_η, w ω * (Z r₁ ω * Z r₂ ω) =
          ∑ r₁ : Fin d_η, ∑ r₂ : Fin d_η, ∑ ω : Ω, w ω * (Z r₁ ω * Z r₂ ω) := by
      apply Finset.sum_congr rfl
      intro r₁ _
      exact Finset.sum_comm
    rw [hswap]
    apply Finset.sum_congr rfl
    intro r₁ _
    rw [Finset.sum_eq_single r₁]
    · apply Finset.sum_congr rfl
      intro ω _
      rw [sq]
    · intro r₂ _ hne
      exact huncorr r₁ r₂ hne.symm
    · intro hnot; exact absurd (Finset.mem_univ r₁) hnot
  have hbound_var :
      finExpect w (fun ω => (∑ r : Fin d_η, Z r ω) ^ 2) ≤ (d_η : ℝ) * v_coord := by
    rw [hsum_sq]
    calc
      ∑ r : Fin d_η, finExpect w (fun ω => (Z r ω) ^ 2)
          ≤ ∑ _r : Fin d_η, v_coord := Finset.sum_le_sum (fun r _ => hvar r)
      _ = (d_η : ℝ) * v_coord := by simp
  calc
    finProbGe w (fun ω => ∑ r : Fin d_η, Z r ω) Δ_sq
        ≤ finExpect w (fun ω => (∑ r : Fin d_η, Z r ω) ^ 2) / Δ_sq ^ 2 := hcheb
    _ ≤ ((d_η : ℝ) * v_coord) / Δ_sq ^ 2 :=
        div_le_div_of_nonneg_right hbound_var (sq_nonneg Δ_sq)

/-- **Theorem 2e (`paley_zygmund_finite_prob`):**
Exact finite-probability Paley-Zygmund anti-concentration inequality via Cauchy-Schwarz:
For ANY non-negative random variable `Y ≥ 0` on a finite probability space `(Ω, w)` (`∑ w = 1`)
with `E[Y²] > 0` and any `θ ∈ [0, 1]`,
`P(Y ≥ θ E[Y]) ≥ (1 - θ)² (E[Y])² / E[Y²]`. -/
theorem paley_zygmund_finite_prob
    {Ω : Type*} [Fintype Ω] [DecidableEq Ω]
    (w : Ω → ℝ) (hw_nonneg : ∀ ω, 0 ≤ w ω) (hw_sum : ∑ ω : Ω, w ω = 1)
    (Y : Ω → ℝ) (hY_nonneg : ∀ ω, 0 ≤ Y ω)
    (θ : ℝ) (hθ0 : 0 ≤ θ) (hθ1 : θ ≤ 1)
    (hY2_pos : 0 < finExpect w (fun ω => (Y ω) ^ 2)) :
    ((1 - θ) ^ 2 * (finExpect w Y) ^ 2) / finExpect w (fun ω => (Y ω) ^ 2) ≤
      finProbGe w Y (θ * finExpect w Y) := by
  classical
  set μ : ℝ := finExpect w Y
  set t : ℝ := θ * μ
  set S : Finset Ω := Finset.univ.filter (fun ω => t ≤ Y ω)
  set Sc : Finset Ω := Finset.univ.filter (fun ω => ¬(t ≤ Y ω))
  have hμ_nonneg : 0 ≤ μ := Finset.sum_nonneg (fun ω _ => mul_nonneg (hw_nonneg ω) (hY_nonneg ω))
  have ht_nonneg : 0 ≤ t := mul_nonneg hθ0 hμ_nonneg
  have hsplit : μ = (∑ ω ∈ S, w ω * Y ω) + (∑ ω ∈ Sc, w ω * Y ω) := by
    simpa [μ, finExpect, S, Sc] using
      (Finset.sum_filter_add_sum_filter_not Finset.univ (fun ω => t ≤ Y ω) (fun ω => w ω * Y ω)).symm
  have hSc_le : ∑ ω ∈ Sc, w ω * Y ω ≤ t := by
    calc
      ∑ ω ∈ Sc, w ω * Y ω
          ≤ ∑ ω ∈ Sc, w ω * t := by
            apply Finset.sum_le_sum
            intro ω hω
            have hlt : Y ω < t := not_le.mp (Finset.mem_filter.mp hω).2
            exact mul_le_mul_of_nonneg_left hlt.le (hw_nonneg ω)
      _ = (∑ ω ∈ Sc, w ω) * t := (Finset.sum_mul _ _ _).symm
      _ ≤ (∑ ω : Ω, w ω) * t :=
            mul_le_mul_of_nonneg_right (Finset.sum_le_univ_sum_of_nonneg hw_nonneg) ht_nonneg
      _ = t := by rw [hw_sum, one_mul]
  have htail_ge : (1 - θ) * μ ≤ ∑ ω ∈ S, w ω * Y ω := by
    have : (1 - θ) * μ = μ - t := by dsimp only [t]; ring
    linarith
  have htail_nonneg : 0 ≤ (1 - θ) * μ := mul_nonneg (by linarith) hμ_nonneg
  have hcs := Finset.sum_mul_sq_le_sq_mul_sq S
    (fun ω => Real.sqrt (w ω)) (fun ω => Real.sqrt (w ω) * Y ω)
  have hcs_lhs :
      ∑ ω ∈ S, Real.sqrt (w ω) * (Real.sqrt (w ω) * Y ω) = ∑ ω ∈ S, w ω * Y ω := by
    apply Finset.sum_congr rfl
    intro ω _
    rw [← mul_assoc, Real.mul_self_sqrt (hw_nonneg ω)]
  have hcs_r1 : ∑ ω ∈ S, (Real.sqrt (w ω)) ^ 2 = finProbGe w Y t := by
    unfold finProbGe
    apply Finset.sum_congr rfl
    intro ω _
    exact Real.sq_sqrt (hw_nonneg ω)
  have hcs_r2 : ∑ ω ∈ S, (Real.sqrt (w ω) * Y ω) ^ 2 ≤ finExpect w (fun ω => (Y ω) ^ 2) := by
    have heq : ∑ ω ∈ S, (Real.sqrt (w ω) * Y ω) ^ 2 = ∑ ω ∈ S, w ω * (Y ω) ^ 2 := by
      apply Finset.sum_congr rfl
      intro ω _
      rw [mul_pow, Real.sq_sqrt (hw_nonneg ω)]
    rw [heq]
    exact Finset.sum_le_univ_sum_of_nonneg (fun ω => mul_nonneg (hw_nonneg ω) (sq_nonneg _))
  rw [hcs_lhs, hcs_r1] at hcs
  have hprob_nonneg : 0 ≤ finProbGe w Y t :=
    Finset.sum_nonneg (fun ω _ => hw_nonneg ω)
  have hsq_le : ((1 - θ) * μ) ^ 2 ≤ finProbGe w Y t * finExpect w (fun ω => (Y ω) ^ 2) := by
    calc
      ((1 - θ) * μ) ^ 2
          ≤ (∑ ω ∈ S, w ω * Y ω) ^ 2 := by nlinarith
      _ ≤ finProbGe w Y t * (∑ ω ∈ S, (Real.sqrt (w ω) * Y ω) ^ 2) := hcs
      _ ≤ finProbGe w Y t * finExpect w (fun ω => (Y ω) ^ 2) :=
            mul_le_mul_of_nonneg_left hcs_r2 hprob_nonneg
  rw [div_le_iff₀ hY2_pos]
  calc
    (1 - θ) ^ 2 * μ ^ 2 = ((1 - θ) * μ) ^ 2 := by ring
    _ ≤ finProbGe w Y t * finExpect w (fun ω => (Y ω) ^ 2) := hsq_le

/-- **Theorem 2f (`fourth_moment_fourwise_indep_sum`):**
Exact 4-way disjoint quadruple moment expansion for a `d_η`-coordinate sum `S = ∑_{r < d_η} Z_r`
whose non-paired fourth cross-moments vanish (e.g., 4-wise independent zero-mean coordinates) with
`E[Z_r⁴] ≤ κ v²` and `E[Z_{r₁}² Z_{r₂}²] ≤ v²`:
  (1) `E[S⁴] ≤ d_η * κ * v² + 3 * d_η * (d_η - 1) * v²`,
  (2) `E[S⁴] ≤ (κ + 3) * (d_η * v)²`. -/
theorem fourth_moment_fourwise_indep_sum
    {Ω : Type*} [Fintype Ω] [DecidableEq Ω] {d_η : ℕ}
    (w : Ω → ℝ)
    (Z : Fin d_η → Ω → ℝ) (v κ : ℝ) (hκ : 0 ≤ κ)
    (hfourth : ∀ r : Fin d_η, finExpect w (fun ω => (Z r ω) ^ 4) ≤ κ * v ^ 2)
    (hpair_sq : ∀ r₁ r₂ : Fin d_η, r₁ ≠ r₂ →
      finExpect w (fun ω => (Z r₁ ω) ^ 2 * (Z r₂ ω) ^ 2) ≤ v ^ 2)
    (hodd_zero : ∀ a b c d : Fin d_η,
      ¬((a = b ∧ c = d) ∨ (a = c ∧ b = d) ∨ (a = d ∧ b = c)) →
      finExpect w (fun ω => Z a ω * Z b ω * Z c ω * Z d ω) = 0) :
    finExpect w (fun ω => (∑ r : Fin d_η, Z r ω) ^ 4) ≤
      (d_η : ℝ) * κ * v ^ 2 + 3 * (d_η : ℝ) * ((d_η : ℝ) - 1) * v ^ 2 ∧
    finExpect w (fun ω => (∑ r : Fin d_η, Z r ω) ^ 4) ≤
      (κ + 3) * ((d_η : ℝ) * v) ^ 2 := by
  let g : Fin d_η → Fin d_η → Fin d_η → Fin d_η → ℝ :=
    fun a b c d => finExpect w (fun ω => Z a ω * Z b ω * Z c ω * Z d ω)
  have hexpand :
      finExpect w (fun ω => (∑ r : Fin d_η, Z r ω) ^ 4) =
        ∑ a : Fin d_η, ∑ b : Fin d_η, ∑ c : Fin d_η, ∑ d : Fin d_η, g a b c d := by
    unfold finExpect g
    have hpt : ∀ ω : Ω,
        w ω * (∑ r : Fin d_η, Z r ω) ^ 4 =
          ∑ a : Fin d_η, ∑ b : Fin d_η, ∑ c : Fin d_η, ∑ d : Fin d_η,
            w ω * (Z a ω * Z b ω * Z c ω * Z d ω) := by
      intro ω
      have h4 : (∑ r : Fin d_η, Z r ω) ^ 4 =
          (∑ a : Fin d_η, Z a ω) * ((∑ b : Fin d_η, Z b ω) *
            ((∑ c : Fin d_η, Z c ω) * (∑ d : Fin d_η, Z d ω))) := by ring
      rw [h4]
      simp only [Finset.sum_mul, Finset.mul_sum]
      apply Finset.sum_congr rfl; intro a _
      apply Finset.sum_congr rfl; intro b _
      apply Finset.sum_congr rfl; intro c _
      apply Finset.sum_congr rfl; intro d _
      ring
    simp_rw [hpt]
    rw [Finset.sum_comm]
    apply Finset.sum_congr rfl; intro a _
    rw [Finset.sum_comm]
    apply Finset.sum_congr rfl; intro b _
    rw [Finset.sum_comm]
    apply Finset.sum_congr rfl; intro c _
    exact Finset.sum_comm
  have hper_a : ∀ a : Fin d_η,
      ∑ b : Fin d_η, ∑ c : Fin d_η, ∑ d : Fin d_η, g a b c d ≤
        κ * v ^ 2 + 3 * ((d_η : ℝ) - 1) * v ^ 2 := by
    intro a
    rw [← Finset.add_sum_erase _ _ (Finset.mem_univ a)]
    -- Term 1: b = a
    have hb_eq : ∑ c : Fin d_η, ∑ d : Fin d_η, g a a c d ≤
        κ * v ^ 2 + ((d_η : ℝ) - 1) * v ^ 2 := by
      have hinner : ∀ c : Fin d_η, ∑ d : Fin d_η, g a a c d = g a a c c := by
        intro c
        rw [Finset.sum_eq_single c]
        · intro d _ hdc
          apply hodd_zero a a c d
          rintro (⟨_, hcd⟩ | ⟨hac, had⟩ | ⟨had, hac⟩)
          · exact hdc hcd.symm
          · exact hdc (by rw [← had, ← hac])
          · exact hdc (by rw [← had, ← hac])
        · intro hnot; exact absurd (Finset.mem_univ c) hnot
      simp_rw [hinner]
      rw [← Finset.add_sum_erase _ _ (Finset.mem_univ a)]
      have hdiag : g a a a a ≤ κ * v ^ 2 := by
        have hrew : g a a a a = finExpect w (fun ω => (Z a ω) ^ 4) := by
          unfold g finExpect
          apply Finset.sum_congr rfl; intro ω _; ring
        rw [hrew]; exact hfourth a
      have hoff : ∑ c ∈ Finset.univ.erase a, g a a c c ≤ ((d_η : ℝ) - 1) * v ^ 2 := by
        calc
          ∑ c ∈ Finset.univ.erase a, g a a c c
              ≤ ∑ _c ∈ Finset.univ.erase a, v ^ 2 := by
                apply Finset.sum_le_sum
                intro c hc
                have hca : a ≠ c := (Finset.ne_of_mem_erase hc).symm
                have hrew : g a a c c = finExpect w (fun ω => (Z a ω) ^ 2 * (Z c ω) ^ 2) := by
                  unfold g finExpect
                  apply Finset.sum_congr rfl; intro ω _; ring
                rw [hrew]; exact hpair_sq a c hca
          _ = ((Finset.univ.erase a).card : ℝ) * v ^ 2 := by simp
          _ = ((d_η : ℝ) - 1) * v ^ 2 := by
                have hpos : 1 ≤ d_η := Nat.pos_of_ne_zero (by intro h0; exact Fin.elim0 (h0 ▸ a))
                rw [Finset.card_erase_of_mem (Finset.mem_univ a), Finset.card_univ,
                  Fintype.card_fin, Nat.cast_sub hpos, Nat.cast_one]
      linarith
    -- Term 2: b ≠ a
    have hb_ne : ∑ b ∈ Finset.univ.erase a, ∑ c : Fin d_η, ∑ d : Fin d_η, g a b c d ≤
        2 * ((d_η : ℝ) - 1) * v ^ 2 := by
      have hfor_b : ∀ b ∈ Finset.univ.erase a,
          ∑ c : Fin d_η, ∑ d : Fin d_η, g a b c d ≤ 2 * v ^ 2 := by
        intro b hb
        have hab : a ≠ b := (Finset.ne_of_mem_erase hb).symm
        rw [← Finset.add_sum_erase _ _ (Finset.mem_univ a)]
        have hb_mem : b ∈ Finset.univ.erase a := hb
        rw [← Finset.add_sum_erase _ _ hb_mem]
        have hc_a : ∑ d : Fin d_η, g a b a d = g a b a b := by
          rw [Finset.sum_eq_single b]
          · intro d _ hdb
            apply hodd_zero a b a d
            rintro (⟨h1, _⟩ | ⟨_, h2⟩ | ⟨_, h3⟩)
            · exact hab h1
            · exact hdb h2.symm
            · exact hab h3.symm
          · intro hnot; exact absurd (Finset.mem_univ b) hnot
        have hc_b : ∑ d : Fin d_η, g a b b d = g a b b a := by
          rw [Finset.sum_eq_single a]
          · intro d _ hda
            apply hodd_zero a b b d
            rintro (⟨h1, _⟩ | ⟨h2, _⟩ | ⟨h3, _⟩)
            · exact hab h1
            · exact hab h2
            · exact hda h3.symm
          · intro hnot; exact absurd (Finset.mem_univ a) hnot
        have hc_rest : ∑ c ∈ (Finset.univ.erase a).erase b, ∑ d : Fin d_η, g a b c d = 0 := by
          apply Finset.sum_eq_zero
          intro c hc
          have hcb : c ≠ b := Finset.ne_of_mem_erase hc
          have hca : c ≠ a := Finset.ne_of_mem_erase (Finset.mem_of_mem_erase hc)
          apply Finset.sum_eq_zero
          intro d _
          apply hodd_zero a b c d
          rintro (⟨h1, _⟩ | ⟨h2, _⟩ | ⟨_, h3⟩)
          · exact hab h1
          · exact hca h2.symm
          · exact hcb h3.symm
        rw [hc_a, hc_b, hc_rest, add_zero]
        have h1 : g a b a b ≤ v ^ 2 := by
          have hrew : g a b a b = finExpect w (fun ω => (Z a ω) ^ 2 * (Z b ω) ^ 2) := by
            unfold g finExpect
            apply Finset.sum_congr rfl; intro ω _; ring
          rw [hrew]; exact hpair_sq a b hab
        have h2 : g a b b a ≤ v ^ 2 := by
          have hrew : g a b b a = finExpect w (fun ω => (Z a ω) ^ 2 * (Z b ω) ^ 2) := by
            unfold g finExpect
            apply Finset.sum_congr rfl; intro ω _; ring
          rw [hrew]; exact hpair_sq a b hab
        linarith
      calc
        ∑ b ∈ Finset.univ.erase a, ∑ c : Fin d_η, ∑ d : Fin d_η, g a b c d
            ≤ ∑ _b ∈ Finset.univ.erase a, (2 * v ^ 2) := Finset.sum_le_sum hfor_b
        _ = ((Finset.univ.erase a).card : ℝ) * (2 * v ^ 2) := by simp
        _ = 2 * ((d_η : ℝ) - 1) * v ^ 2 := by
              have hpos : 1 ≤ d_η := Nat.pos_of_ne_zero (by intro h0; exact Fin.elim0 (h0 ▸ a))
              rw [Finset.card_erase_of_mem (Finset.mem_univ a), Finset.card_univ,
                Fintype.card_fin, Nat.cast_sub hpos, Nat.cast_one]
              ring
    linarith
  have hbound1 :
      finExpect w (fun ω => (∑ r : Fin d_η, Z r ω) ^ 4) ≤
        (d_η : ℝ) * κ * v ^ 2 + 3 * (d_η : ℝ) * ((d_η : ℝ) - 1) * v ^ 2 := by
    rw [hexpand]
    calc
      ∑ a : Fin d_η, ∑ b : Fin d_η, ∑ c : Fin d_η, ∑ d : Fin d_η, g a b c d
          ≤ ∑ _a : Fin d_η, (κ * v ^ 2 + 3 * ((d_η : ℝ) - 1) * v ^ 2) :=
            Finset.sum_le_sum (fun a _ => hper_a a)
      _ = (d_η : ℝ) * (κ * v ^ 2 + 3 * ((d_η : ℝ) - 1) * v ^ 2) := by
            rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
      _ = (d_η : ℝ) * κ * v ^ 2 + 3 * (d_η : ℝ) * ((d_η : ℝ) - 1) * v ^ 2 := by ring
  refine ⟨hbound1, ?_⟩
  rcases Nat.eq_zero_or_pos d_η with rfl | hpos
  · simp at hbound1 ⊢
    exact hbound1
  · have hd1 : (1 : ℝ) ≤ (d_η : ℝ) := by exact_mod_cast hpos
    have hd_sq : (d_η : ℝ) ≤ (d_η : ℝ) ^ 2 := by nlinarith
    have hv2 : 0 ≤ v ^ 2 := sq_nonneg v
    have hstep1 : (d_η : ℝ) * κ * v ^ 2 ≤ (d_η : ℝ) ^ 2 * κ * v ^ 2 := by
      have : (d_η : ℝ) * (κ * v ^ 2) ≤ (d_η : ℝ) ^ 2 * (κ * v ^ 2) :=
        mul_le_mul_of_nonneg_right hd_sq (mul_nonneg hκ hv2)
      linarith
    have hstep2 : 3 * (d_η : ℝ) * ((d_η : ℝ) - 1) * v ^ 2 ≤ 3 * (d_η : ℝ) ^ 2 * v ^ 2 := by
      have : (d_η : ℝ) * ((d_η : ℝ) - 1) ≤ (d_η : ℝ) ^ 2 := by nlinarith
      have hmul : 3 * ((d_η : ℝ) * ((d_η : ℝ) - 1)) * v ^ 2 ≤ 3 * ((d_η : ℝ) ^ 2) * v ^ 2 := by
        nlinarith
      linarith
    have hcomb : (d_η : ℝ) ^ 2 * κ * v ^ 2 + 3 * (d_η : ℝ) ^ 2 * v ^ 2 =
        (κ + 3) * ((d_η : ℝ) * v) ^ 2 := by ring
    linarith

/-- **Theorem 2g (`high_dim_knn_anticoncentration_lower_bound`):**
Anti-concentration LOWER bound completing the two-sided `Θ(√d_η)` phase transition with Theorem `2b`:
For a symmetric (`σ`-invariant, `S (σ ω) = -S ω`) sum `S = ∑_{r < d_η} Z_r` of `d_η ≥ 1`
4-wise-uncorrelated ambient nuisance differences with `E[Z_r²] = v > 0`, `E[Z_r⁴] ≤ κ v²`, and
`E[Z_{r₁}² Z_{r₂}²] ≤ v²`, whenever semantic squared separation lies below the `√(d_η v)` barrier
(`Δ² ≤ √(θ * d_η * v)` with `0 ≤ θ ≤ 1`), kNN edge inversion satisfies:
  `P(kNN inversion) ≥ (1 - θ)² / (2 * (κ + 3))` (strictly positive for `θ < 1`, uniform in `d_η`).
Together with Theorem `2b` (`P ≤ d_η v / Δ⁴`), this proves that `Δ² = Θ(√(d_η v))` is BOTH
sufficient AND necessary for high-dimensional isotropic kNN survival! -/
theorem high_dim_knn_anticoncentration_lower_bound
    {Ω : Type*} [Fintype Ω] [DecidableEq Ω] {d_η : ℕ} (hd : 0 < d_η)
    (w : Ω → ℝ) (hw_nonneg : ∀ ω, 0 ≤ w ω) (hw_sum : ∑ ω : Ω, w ω = 1)
    (Z : Fin d_η → Ω → ℝ) (v κ θ Δ_sq : ℝ)
    (hv : 0 < v) (hκ : 0 ≤ κ) (hθ0 : 0 ≤ θ) (hθ1 : θ ≤ 1) (hΔ_nonneg : 0 ≤ Δ_sq)
    (hvar_eq : ∀ r : Fin d_η, finExpect w (fun ω => (Z r ω) ^ 2) = v)
    (huncorr : ∀ r₁ r₂ : Fin d_η, r₁ ≠ r₂ →
      finExpect w (fun ω => Z r₁ ω * Z r₂ ω) = 0)
    (hfourth : ∀ r : Fin d_η, finExpect w (fun ω => (Z r ω) ^ 4) ≤ κ * v ^ 2)
    (hpair_sq : ∀ r₁ r₂ : Fin d_η, r₁ ≠ r₂ →
      finExpect w (fun ω => (Z r₁ ω) ^ 2 * (Z r₂ ω) ^ 2) ≤ v ^ 2)
    (hodd_zero : ∀ a b c d : Fin d_η,
      ¬((a = b ∧ c = d) ∨ (a = c ∧ b = d) ∨ (a = d ∧ b = c)) →
      finExpect w (fun ω => Z a ω * Z b ω * Z c ω * Z d ω) = 0)
    (σ : Ω → Ω) (hσ_inv : Function.Involutive σ)
    (hσ_w : ∀ ω, w (σ ω) = w ω)
    (hσ_sign : ∀ ω, (∑ r : Fin d_η, Z r (σ ω)) = -(∑ r : Fin d_η, Z r ω))
    (hregime : Δ_sq ^ 2 ≤ θ * ((d_η : ℝ) * v)) :
    ((1 - θ) ^ 2) / (2 * (κ + 3)) ≤
      finProbGe w (fun ω => ∑ r : Fin d_η, Z r ω) Δ_sq := by
  classical
  set S : Ω → ℝ := fun ω => ∑ r : Fin d_η, Z r ω
  set Y : Ω → ℝ := fun ω => (S ω) ^ 2
  have hdv_pos : 0 < (d_η : ℝ) * v := mul_pos (Nat.cast_pos.mpr hd) hv
  -- Step 1: E[Y] = d_η * v
  have hEY : finExpect w Y = (d_η : ℝ) * v := by
    unfold finExpect Y S
    have hexpand : ∀ ω : Ω,
        w ω * (∑ r : Fin d_η, Z r ω) ^ 2 =
          ∑ r₁ : Fin d_η, ∑ r₂ : Fin d_η, w ω * (Z r₁ ω * Z r₂ ω) := by
      intro ω
      rw [sq, Finset.sum_mul_sum, Finset.mul_sum]
      apply Finset.sum_congr rfl; intro r₁ _; rw [Finset.mul_sum]
    simp_rw [hexpand]
    rw [Finset.sum_comm]
    have hswap :
        ∑ r₁ : Fin d_η, ∑ ω : Ω, ∑ r₂ : Fin d_η, w ω * (Z r₁ ω * Z r₂ ω) =
          ∑ r₁ : Fin d_η, ∑ r₂ : Fin d_η, ∑ ω : Ω, w ω * (Z r₁ ω * Z r₂ ω) := by
      apply Finset.sum_congr rfl; intro r₁ _; exact Finset.sum_comm
    rw [hswap]
    have hdiag :
        ∑ r₁ : Fin d_η, ∑ r₂ : Fin d_η, ∑ ω : Ω, w ω * (Z r₁ ω * Z r₂ ω) =
          ∑ r₁ : Fin d_η, finExpect w (fun ω => (Z r₁ ω) ^ 2) := by
      apply Finset.sum_congr rfl; intro r₁ _
      rw [Finset.sum_eq_single r₁]
      · unfold finExpect; apply Finset.sum_congr rfl; intro ω _; dsimp only; rw [sq]
      · intro r₂ _ hne; exact huncorr r₁ r₂ hne.symm
      · intro hnot; exact absurd (Finset.mem_univ r₁) hnot
    rw [hdiag]
    simp [hvar_eq]
  -- Step 2: 0 < E[Y²] ≤ (κ + 3) (d_η v)²
  have hEY2_eq : finExpect w (fun ω => (Y ω) ^ 2) = finExpect w (fun ω => (S ω) ^ 4) := by
    unfold finExpect Y
    apply Finset.sum_congr rfl; intro ω _; ring
  have hEY2_pos : 0 < finExpect w (fun ω => (Y ω) ^ 2) := by
    have hcs := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ
      (fun ω => Real.sqrt (w ω)) (fun ω => Real.sqrt (w ω) * Y ω)
    have hlhs : ∑ ω : Ω, Real.sqrt (w ω) * (Real.sqrt (w ω) * Y ω) = finExpect w Y := by
      unfold finExpect; apply Finset.sum_congr rfl; intro ω _
      rw [← mul_assoc, Real.mul_self_sqrt (hw_nonneg ω)]
    have hr1 : ∑ ω : Ω, (Real.sqrt (w ω)) ^ 2 = 1 := by
      calc
        ∑ ω : Ω, (Real.sqrt (w ω)) ^ 2 = ∑ ω : Ω, w ω := by
          apply Finset.sum_congr rfl; intro ω _; exact Real.sq_sqrt (hw_nonneg ω)
        _ = 1 := hw_sum
    have hr2 : ∑ ω : Ω, (Real.sqrt (w ω) * Y ω) ^ 2 = finExpect w (fun ω => (Y ω) ^ 2) := by
      unfold finExpect; apply Finset.sum_congr rfl; intro ω _
      rw [mul_pow, Real.sq_sqrt (hw_nonneg ω)]
    rw [hlhs, hr1, hr2, one_mul, hEY] at hcs
    have hsq_pos : 0 < ((d_η : ℝ) * v) ^ 2 := sq_pos_of_pos hdv_pos
    linarith
  have hEY2_le : finExpect w (fun ω => (Y ω) ^ 2) ≤ (κ + 3) * ((d_η : ℝ) * v) ^ 2 := by
    rw [hEY2_eq]
    exact (fourth_moment_fourwise_indep_sum w Z v κ hκ hfourth hpair_sq hodd_zero).2
  -- Step 3: Paley-Zygmund on Y = S²
  have hpz := paley_zygmund_finite_prob w hw_nonneg hw_sum Y (fun ω => sq_nonneg (S ω))
    θ hθ0 hθ1 hEY2_pos
  rw [hEY] at hpz
  have hκ3_pos : 0 < κ + 3 := by linarith
  have hY_tail_θ : (1 - θ) ^ 2 / (κ + 3) ≤ finProbGe w Y (θ * ((d_η : ℝ) * v)) := by
    have hdiv_le :
        (1 - θ) ^ 2 / (κ + 3) ≤
          ((1 - θ) ^ 2 * ((d_η : ℝ) * v) ^ 2) / finExpect w (fun ω => (Y ω) ^ 2) := by
      have heq : (1 - θ) ^ 2 / (κ + 3) =
          ((1 - θ) ^ 2 * ((d_η : ℝ) * v) ^ 2) / ((κ + 3) * ((d_η : ℝ) * v) ^ 2) := by
        field_simp [hκ3_pos.ne', hdv_pos.ne']
      rw [heq]
      exact div_le_div_of_nonneg_left
        (mul_nonneg (sq_nonneg _) (sq_nonneg _)) hEY2_pos hEY2_le
    linarith
  -- Step 4: Monotonicity from Δ² ≤ θ (d_η v)
  have hY_tail_Δ : finProbGe w Y (θ * ((d_η : ℝ) * v)) ≤ finProbGe w Y (Δ_sq ^ 2) := by
    unfold finProbGe
    apply Finset.sum_le_sum_of_subset_of_nonneg
    · intro ω hω
      rw [Finset.mem_filter] at hω ⊢
      exact ⟨hω.1, le_trans hregime hω.2⟩
    · intro ω _ _; exact hw_nonneg ω
  -- Step 5: Symmetry `P(S² ≥ Δ²) ≤ 2 P(S ≥ Δ)` via measure-preserving involution `σ`
  have hsym_bound : finProbGe w Y (Δ_sq ^ 2) ≤ 2 * finProbGe w S Δ_sq := by
    set A : Finset Ω := Finset.univ.filter (fun ω => Δ_sq ≤ S ω)
    set B : Finset Ω := Finset.univ.filter (fun ω => Δ_sq ≤ S (σ ω))
    set C : Finset Ω := Finset.univ.filter (fun ω => Δ_sq ^ 2 ≤ (S ω) ^ 2)
    have hsub : C ⊆ A ∪ B := by
      intro ω hω
      rw [Finset.mem_filter] at hω
      rw [Finset.mem_union, Finset.mem_filter, Finset.mem_filter]
      have hsq : Δ_sq ^ 2 ≤ (S ω) ^ 2 := hω.2
      by_cases hpos : 0 ≤ S ω
      · left; exact ⟨Finset.mem_univ ω, by nlinarith⟩
      · right
        refine ⟨Finset.mem_univ ω, ?_⟩
        have hneg : S (σ ω) = -S ω := hσ_sign ω
        nlinarith
    have hB_eq_A : ∑ ω ∈ B, w ω = ∑ ω ∈ A, w ω := by
      apply Finset.sum_bij (fun ω _ => σ ω)
      · intro ω hω
        rw [Finset.mem_filter] at hω ⊢
        exact ⟨Finset.mem_univ _, hω.2⟩
      · intro ω₁ _ ω₂ _ heq
        have := congrArg σ heq
        rwa [hσ_inv ω₁, hσ_inv ω₂] at this
      · intro ω hω
        refine ⟨σ ω, ?_, hσ_inv ω⟩
        rw [Finset.mem_filter] at hω ⊢
        refine ⟨Finset.mem_univ _, ?_⟩
        rw [hσ_inv ω]
        exact hω.2
      · intro ω _
        exact (hσ_w ω).symm
    have hC_le : ∑ ω ∈ C, w ω ≤ (∑ ω ∈ A, w ω) + (∑ ω ∈ B, w ω) := by
      have hunion_le : ∑ ω ∈ A ∪ B, w ω ≤ (∑ ω ∈ A, w ω) + (∑ ω ∈ B, w ω) := by
        have hinc := Finset.sum_union_inter (s₁ := A) (s₂ := B) (f := w)
        have hinter_nn : 0 ≤ ∑ ω ∈ A ∩ B, w ω :=
          Finset.sum_nonneg (fun ω _ => hw_nonneg ω)
        linarith
      calc
        ∑ ω ∈ C, w ω ≤ ∑ ω ∈ A ∪ B, w ω :=
          Finset.sum_le_sum_of_subset_of_nonneg hsub (fun ω _ _ => hw_nonneg ω)
        _ ≤ (∑ ω ∈ A, w ω) + (∑ ω ∈ B, w ω) := hunion_le
    change ∑ ω ∈ C, w ω ≤ 2 * ∑ ω ∈ A, w ω
    linarith [hC_le, hB_eq_A]
  have hfinal : (1 - θ) ^ 2 / (κ + 3) ≤ 2 * finProbGe w S Δ_sq := by linarith
  have hdiv2 : ((1 - θ) ^ 2) / (2 * (κ + 3)) = ((1 - θ) ^ 2 / (κ + 3)) / 2 := by
    field_simp [hκ3_pos.ne']
  rw [hdiv2]
  linarith

section EstimatedProjector

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- **Theorem 2c (`estimated_projector_distance_perturbation`):**
Quantifies finite-sample projector estimation error (`P̂ ≠ P`): if `P` is the ideal signal projector
(`P s = s, P η = 0`) and an empirically estimated projector `P̂` satisfies operator-error bound
`‖(P̂ - P) v‖ ≤ ε * ‖v‖` for all `v`, then projected pairwise distances deviate from true semantic
distances by at most `ε * ‖(s_a + η_a) - (s_b + η_b)‖`. -/
theorem estimated_projector_distance_perturbation
    (P P_hat : E →ₗ[ℝ] E) (ε : ℝ)
    (herr : ∀ v : E, ‖P_hat v - P v‖ ≤ ε * ‖v‖)
    (s_a s_b η_a η_b : E)
    (hPa : P s_a = s_a) (hPb : P s_b = s_b)
    (hPηa : P η_a = 0) (hPηb : P η_b = 0) :
    |‖P_hat ((s_a + η_a) - (s_b + η_b))‖ - ‖s_a - s_b‖| ≤
      ε * ‖(s_a + η_a) - (s_b + η_b)‖ := by
  have hPval : P ((s_a + η_a) - (s_b + η_b)) = s_a - s_b := by
    rw [map_sub, map_add, map_add, hPa, hPb, hPηa, hPηb]
    abel
  rw [← hPval]
  calc
    |‖P_hat ((s_a + η_a) - (s_b + η_b))‖ - ‖P ((s_a + η_a) - (s_b + η_b))‖|
        ≤ ‖P_hat ((s_a + η_a) - (s_b + η_b)) - P ((s_a + η_a) - (s_b + η_b))‖ :=
          abs_norm_sub_norm_le _ _
    _ ≤ ε * ‖(s_a + η_a) - (s_b + η_b)‖ := herr _

/-- **Theorem 2d (`estimated_projector_preserves_knn_order`):**
Finite-sample kNN preservation under an imperfect estimated projector `P̂`:
if `s_i = s_j` and `ε * (‖x_i - x_j‖ + ‖x_i - x_k‖) < ‖s_i - s_k‖`, then `P̂` strictly ranks
the true semantic neighbor `(i, j)` closer than unrelated point `(i, k)` even with nonzero
estimation error `ε > 0` and nonzero ambient noise `η`. -/
theorem estimated_projector_preserves_knn_order
    (P P_hat : E →ₗ[ℝ] E) (ε : ℝ)
    (herr : ∀ v : E, ‖P_hat v - P v‖ ≤ ε * ‖v‖)
    (s_i s_k η_i η_j η_k : E)
    (hPi : P s_i = s_i) (hPk : P s_k = s_k)
    (hPηi : P η_i = 0) (hPηj : P η_j = 0) (hPηk : P η_k = 0)
    (hmargin : ε * (‖(s_i + η_i) - (s_i + η_j)‖ + ‖(s_i + η_i) - (s_k + η_k)‖) < ‖s_i - s_k‖) :
    ‖P_hat ((s_i + η_i) - (s_i + η_j))‖ < ‖P_hat ((s_i + η_i) - (s_k + η_k))‖ := by
  have hij := estimated_projector_distance_perturbation P P_hat ε herr s_i s_i η_i η_j hPi hPi hPηi hPηj
  have hik := estimated_projector_distance_perturbation P P_hat ε herr s_i s_k η_i η_k hPi hPk hPηi hPηk
  simp only [sub_self, norm_zero, sub_zero, abs_norm] at hij
  have hik_low : ‖s_i - s_k‖ - ε * ‖(s_i + η_i) - (s_k + η_k)‖ ≤ ‖P_hat ((s_i + η_i) - (s_k + η_k))‖ := by
    have h1 := neg_le_of_abs_le hik
    linarith
  linarith

end EstimatedProjector

end Edge2HighDimConcentration

/-! ## Edge 3: Pre-Norm Residual Growth, `RMSNorm` Scale Invariance & Two-Sided Goldilocks Corridor -/

section Edge3PreNormAndSensitivity

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- **Theorem 3a (`unit_chordal_step_le_two_kick`):**
For ANY residual block update `x' = x + w` with nonzero `x` and `x'`, the unit-sphere chordal
displacement satisfies `‖unitDir (x + w) - unitDir x‖ ≤ 2 * (‖w‖ / ‖x‖)`. -/
theorem unit_chordal_step_le_two_kick
    (x w : E) (hx : x ≠ 0) (hxw : x + w ≠ 0) :
    ‖unitDir (x + w) - unitDir x‖ ≤ 2 * (‖w‖ / ‖x‖) := by
  have hnx : 0 < ‖x‖ := norm_pos_iff.mpr hx
  have hnxw : 0 < ‖x + w‖ := norm_pos_iff.mpr hxw
  have hdecomp :
      unitDir (x + w) - unitDir x =
        (‖x‖⁻¹ : ℝ) • w + (‖x + w‖⁻¹ - ‖x‖⁻¹) • (x + w) := by
    unfold unitDir
    rw [sub_smul, smul_add, smul_add]
    abel
  rw [hdecomp]
  have h1 : ‖(‖x‖⁻¹ : ℝ) • w‖ = ‖w‖ / ‖x‖ := by
    rw [norm_smul, Real.norm_eq_abs, abs_of_pos (inv_pos.mpr hnx), inv_mul_eq_div]
  have h2 : ‖(‖x + w‖⁻¹ - ‖x‖⁻¹) • (x + w)‖ ≤ ‖w‖ / ‖x‖ := by
    rw [norm_smul, Real.norm_eq_abs]
    have hid : ‖x + w‖⁻¹ - ‖x‖⁻¹ = (‖x‖ - ‖x + w‖) / (‖x + w‖ * ‖x‖) := by
      field_simp [hnx.ne', hnxw.ne']
    rw [hid, abs_div, abs_of_pos (mul_pos hnxw hnx)]
    have hrev : |‖x‖ - ‖x + w‖| ≤ ‖w‖ := by
      have hsub : |‖x‖ - ‖x + w‖| ≤ ‖x - (x + w)‖ := abs_norm_sub_norm_le x (x + w)
      have hsimp : x - (x + w) = -w := by abel
      rw [hsimp, norm_neg] at hsub
      exact hsub
    have hcancel :
        |‖x‖ - ‖x + w‖| / (‖x + w‖ * ‖x‖) * ‖x + w‖ = |‖x‖ - ‖x + w‖| / ‖x‖ := by
      field_simp [hnx.ne', hnxw.ne']
    rw [hcancel]
    exact div_le_div_of_nonneg_right hrev hnx.le
  calc
    ‖(‖x‖⁻¹ : ℝ) • w + (‖x + w‖⁻¹ - ‖x‖⁻¹) • (x + w)‖
        ≤ ‖(‖x‖⁻¹ : ℝ) • w‖ + ‖(‖x + w‖⁻¹ - ‖x‖⁻¹) • (x + w)‖ := norm_add_le _ _
    _ ≤ ‖w‖ / ‖x‖ + ‖w‖ / ‖x‖ := add_le_add (le_of_eq h1) h2
    _ = 2 * (‖w‖ / ‖x‖) := by ring

/-- **Theorem 3b (`remaining_kick_budget_margin_bound`):**
Quantitative distance-margin lower bound across layers `L .. L + m`:
`‖target - unitDir (x L)‖ - 2 * ∑_{k < m} ‖x(L+k+1) - x(L+k)‖ / ‖x(L+k)‖ ≤ ‖target - unitDir (x(L+m))‖`.
(Honest caveat: this triangle-inequality lower bound is non-vacuous only when `2 * ∑ kick_k < 2`,
whereas empirical mid-layer cumulative kick budgets exceed `2`; see Theorems `3e`–`3g` for the
non-vacuous single-block two-sided Goldilocks norm corridor.) -/
theorem remaining_kick_budget_margin_bound
    (x : ℕ → E) (L m : ℕ) (target : E)
    (hne : ∀ k ≤ m, x (L + k) ≠ 0) :
    ‖target - unitDir (x L)‖ -
        2 * (∑ k ∈ Finset.range m, ‖x (L + k + 1) - x (L + k)‖ / ‖x (L + k)‖) ≤
      ‖target - unitDir (x (L + m))‖ := by
  have htele : ∀ n ≤ m,
      ‖unitDir (x (L + n)) - unitDir (x L)‖ ≤
        2 * (∑ k ∈ Finset.range n, ‖x (L + k + 1) - x (L + k)‖ / ‖x (L + k)‖) := by
    intro n hn
    induction n with
    | zero => simp
    | succ k ih =>
        have hk_le : k ≤ m := Nat.le_of_succ_le hn
        have ih' := ih hk_le
        have hidx : L + (k + 1) = L + k + 1 := by omega
        have hne_next : x (L + k + 1) ≠ 0 := by
          rw [← hidx]; exact hne (k + 1) hn
        have hstep :=
          unit_chordal_step_le_two_kick (x (L + k)) (x (L + k + 1) - x (L + k))
            (hne k hk_le) (by simpa [add_sub_cancel] using hne_next)
        have hstep' :
            ‖unitDir (x (L + k + 1)) - unitDir (x (L + k))‖ ≤
              2 * (‖x (L + k + 1) - x (L + k)‖ / ‖x (L + k)‖) := by
          simpa [add_sub_cancel] using hstep
        have htri :
            ‖unitDir (x (L + (k + 1))) - unitDir (x L)‖ ≤
              ‖unitDir (x (L + k + 1)) - unitDir (x (L + k))‖ +
                ‖unitDir (x (L + k)) - unitDir (x L)‖ := by
          have hrew :
              unitDir (x (L + (k + 1))) - unitDir (x L) =
                (unitDir (x (L + k + 1)) - unitDir (x (L + k))) +
                  (unitDir (x (L + k)) - unitDir (x L)) := by
            rw [hidx]; abel
          rw [hrew]; exact norm_add_le _ _
        rw [Finset.sum_range_succ, mul_add]
        linarith
  have htri_tgt :
      ‖target - unitDir (x L)‖ ≤
        ‖target - unitDir (x (L + m))‖ + ‖unitDir (x (L + m)) - unitDir (x L)‖ := by
    have hrew : target - unitDir (x L) =
        (target - unitDir (x (L + m))) + (unitDir (x (L + m)) - unitDir (x L)) := by abel
    rw [hrew]; exact norm_add_le _ _
  have hm := htele m le_rfl
  linarith

/-- Scale-invariant `RMSNorm` projection `RMSNorm_d(x) = (√d / ‖x‖) • x` onto the `√d`-sphere. -/
noncomputable def rmsNorm (d : ℕ) (x : E) : E :=
  (Real.sqrt (d : ℝ) / ‖x‖) • x

/-- **Theorem 3c (`rmsnorm_block_relative_kick_bound`):**
For ANY pre-norm transformer sublayer `f : E → E` with Lipschitz constant `L_f ≥ 0`
(`‖f u - f 0‖ ≤ L_f * ‖u‖`) reading an `RMSNorm`-normalized residual state `rmsNorm d x` (`x ≠ 0`),
its relative angular write shrinks inversely with residual norm `‖x‖`:
`‖f (rmsNorm d x)‖ / ‖x‖ ≤ (‖f 0‖ + L_f * √d) / ‖x‖`. -/
theorem rmsnorm_block_relative_kick_bound
    (d : ℕ) (f : E → E) (L_f : ℝ)
    (hlip : ∀ u : E, ‖f u - f 0‖ ≤ L_f * ‖u‖)
    (x : E) (hx : x ≠ 0) :
    ‖f (rmsNorm d x)‖ / ‖x‖ ≤ (‖f 0‖ + L_f * Real.sqrt (d : ℝ)) / ‖x‖ := by
  have hnx : 0 < ‖x‖ := norm_pos_iff.mpr hx
  have hrms_norm : ‖rmsNorm d x‖ = Real.sqrt (d : ℝ) := by
    unfold rmsNorm
    rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg (div_nonneg (Real.sqrt_nonneg _) hnx.le)]
    field_simp [hnx.ne']
  have hfu : ‖f (rmsNorm d x)‖ ≤ ‖f 0‖ + L_f * Real.sqrt (d : ℝ) := by
    have htri : ‖f (rmsNorm d x)‖ ≤ ‖f 0‖ + ‖f (rmsNorm d x) - f 0‖ := by
      simpa [add_sub_cancel] using norm_add_le (f 0) (f (rmsNorm d x) - f 0)
    have h1 := hlip (rmsNorm d x)
    rw [hrms_norm] at h1
    linarith
  exact div_le_div_of_nonneg_right hfu hnx.le

/-- **Theorem 3d (`downstream_sensitivity_norm_decay`):**
Additive perturbation sensitivity bound for a `unitDir`-dependent readout `F`:
Adding an injected perturbation `δ_inj` onto a residual state `λ • x_L` (`λ > 0`) shifts `F` by
at most `K_rem * (2 * ‖δ_inj‖ / (λ * ‖x_L‖))`. (Note: for pure multiplicative rescaling `x_L ↦ λ x_L`
with `δ_inj = 0` inside a pre-norm `RMSNorm` block as in `Pilot D3E` Exp A, see Theorems `3e`–`3g`,
which prove BOTH the `λ → ∞` frozen-stream limit AND the `λ → 0⁺` single-block overwrite limit.) -/
theorem downstream_sensitivity_norm_decay
    (F : E → ℝ) (K_rem : ℝ) (hK : 0 ≤ K_rem)
    (hFlip : ∀ u v : E, |F u - F v| ≤ K_rem * ‖u - v‖)
    (x_L δ_inj : E) (lam : ℝ) (hlam : 0 < lam)
    (hx : x_L ≠ 0) (hxδ : lam • x_L + δ_inj ≠ 0) :
    |F (unitDir (lam • x_L + δ_inj)) - F (unitDir (lam • x_L))| ≤
      K_rem * (2 * (‖δ_inj‖ / (lam * ‖x_L‖))) := by
  have hlamx : lam • x_L ≠ 0 := smul_ne_zero hlam.ne' hx
  have hstep := unit_chordal_step_le_two_kick (lam • x_L) δ_inj hlamx hxδ
  have hnorm_lam : ‖lam • x_L‖ = lam * ‖x_L‖ := by
    rw [norm_smul, Real.norm_eq_abs, abs_of_pos hlam]
  rw [hnorm_lam] at hstep
  calc
    |F (unitDir (lam • x_L + δ_inj)) - F (unitDir (lam • x_L))|
        ≤ K_rem * ‖unitDir (lam • x_L + δ_inj) - unitDir (lam • x_L)‖ := hFlip _ _
    _ ≤ K_rem * (2 * (‖δ_inj‖ / (lam * ‖x_L‖))) := mul_le_mul_of_nonneg_left hstep hK

/-- **Theorem 3e (`rmsnorm_pos_scale_invariant`):**
Zero-homogeneity of idealized (`ε = 0`) `RMSNorm` under positive residual rescaling:
for ALL `lam > 0` and ALL `h : E`, `rmsNorm d (lam • h) = rmsNorm d h`.
Hence scaling a pre-norm residual stream by `lam` leaves the first sublayer write
`w = f (rmsNorm d h)` unscaled while rescaling the skip connection by `lam` (note: in real
transformers, `RMSNorm`'s finite `ε > 0` breaks exact invariance in the strict `λ → 0⁺` limit). -/
theorem rmsnorm_pos_scale_invariant
    (d : ℕ) (h : E) (lam : ℝ) (hlam : 0 < lam) :
    rmsNorm d (lam • h) = rmsNorm d h := by
  unfold rmsNorm
  rw [norm_smul, Real.norm_eq_abs, abs_of_pos hlam, smul_smul]
  by_cases hh : h = 0
  · simp [hh]
  · have hnh : ‖h‖ ≠ 0 := (norm_pos_iff.mpr hh).ne'
    congr 1
    field_simp [hlam.ne', hnh]

/-- **Theorem 3f (`prenorm_two_sided_asymptotic_collapse`):**
Exact TWO-SIDED failure limits of a pre-norm `RMSNorm` residual block `h_next(λ) = λ • h + f (rmsNorm d (λ • h))`:
Let `w := f (rmsNorm d h)` (`h ≠ 0, w ≠ 0, λ > 0, h_next(λ) ≠ 0`). Then:
  (1) `h_next(λ) = λ • h + w` (`w` is strictly independent of `λ`),
  (2) **Large-`λ` Frozen-Stream Limit (`λ → ∞`):**
      `‖unitDir h_next(λ) - unitDir h‖ ≤ 2 * ‖w‖ / (λ * ‖h‖)` (the sublayer write vanishes),
  (3) **Small-`λ` Context-Overwrite Limit (`λ → 0⁺`):**
      `‖unitDir h_next(λ) - unitDir w‖ ≤ 2 * (λ * ‖h‖) / ‖w‖` (incoming context `h` is overwritten
      by the single sublayer output `w`). -/
theorem prenorm_two_sided_asymptotic_collapse
    (d : ℕ) (f : E → E) (h : E) (lam : ℝ)
    (hh : h ≠ 0) (hlam : 0 < lam)
    (hw : f (rmsNorm d h) ≠ 0)
    (hnext_ne : lam • h + f (rmsNorm d (lam • h)) ≠ 0) :
    let w := f (rmsNorm d h)
    let h_next := lam • h + f (rmsNorm d (lam • h))
    h_next = lam • h + w ∧
    ‖unitDir h_next - unitDir h‖ ≤ 2 * ‖w‖ / (lam * ‖h‖) ∧
    ‖unitDir h_next - unitDir w‖ ≤ 2 * (lam * ‖h‖) / ‖w‖ := by
  intro w h_next
  have hrew : h_next = lam • h + w := by
    dsimp only [h_next, w]
    rw [rmsnorm_pos_scale_invariant d h lam hlam]
  have hunit_lam : unitDir (lam • h) = unitDir h := by
    unfold unitDir
    rw [norm_smul, Real.norm_eq_abs, abs_of_pos hlam, smul_smul]
    have hnh : ‖h‖ ≠ 0 := (norm_pos_iff.mpr hh).ne'
    congr 1
    field_simp [hlam.ne', hnh]
  have hnorm_lam : ‖lam • h‖ = lam * ‖h‖ := by
    rw [norm_smul, Real.norm_eq_abs, abs_of_pos hlam]
  have hlamh_ne : lam • h ≠ 0 := smul_ne_zero hlam.ne' hh
  have hbound_large : ‖unitDir h_next - unitDir h‖ ≤ 2 * ‖w‖ / (lam * ‖h‖) := by
    have hstep := unit_chordal_step_le_two_kick (lam • h) w hlamh_ne (by rwa [← hrew])
    rw [← hrew, hunit_lam, hnorm_lam] at hstep
    linarith [show 2 * (‖w‖ / (lam * ‖h‖)) = 2 * ‖w‖ / (lam * ‖h‖) by ring]
  have hbound_small : ‖unitDir h_next - unitDir w‖ ≤ 2 * (lam * ‖h‖) / ‖w‖ := by
    have hcomm : w + lam • h = h_next := by rw [hrew, add_comm]
    have hstep := unit_chordal_step_le_two_kick w (lam • h) hw (by rwa [hcomm])
    rw [hcomm, hnorm_lam] at hstep
    linarith [show 2 * (lam * ‖h‖ / ‖w‖) = 2 * (lam * ‖h‖) / ‖w‖ by ring]
  exact ⟨hrew, hbound_large, hbound_small⟩

/-- **Theorem 3g (`prenorm_goldilocks_norm_corridor`):**
Necessary TWO-SIDED **Goldilocks Residual-Norm Corridor** for a single idealized pre-norm `RMSNorm` block:
If `h_next(λ) = λ • h + f (rmsNorm d (λ • h))` simultaneously achieves:
  - non-trivial sublayer angular write `‖unitDir h_next(λ) - unitDir h‖ ≥ δ_write > 0`, AND
  - non-trivial incoming-context preservation `‖unitDir h_next(λ) - unitDir w‖ ≥ δ_keep`,
THEN `λ` MUST lie inside the finite two-sided Goldilocks corridor:
  `(δ_keep * ‖w‖) / (2 * ‖h‖) ≤ λ ≤ (2 * ‖w‖) / (δ_write * ‖h‖)`.
(Honest caveat: this is a consistent single-block mechanism whose constants `‖w‖/‖h‖, δ_write, δ_keep`
are not measured in `Pilot D3E` Exp A; multi-layer MLP/attention propagation and `RMSNorm` `ε > 0`
are not formalized, and `Llama L = 8` retained `86.9%` readout at `0.25×`.) -/
theorem prenorm_goldilocks_norm_corridor
    (d : ℕ) (f : E → E) (h : E) (lam δ_write δ_keep : ℝ)
    (hh : h ≠ 0) (hlam : 0 < lam) (hδw : 0 < δ_write)
    (hw : f (rmsNorm d h) ≠ 0)
    (hnext_ne : lam • h + f (rmsNorm d (lam • h)) ≠ 0)
    (hwrite : δ_write ≤ ‖unitDir (lam • h + f (rmsNorm d (lam • h))) - unitDir h‖)
    (hkeep : δ_keep ≤ ‖unitDir (lam • h + f (rmsNorm d (lam • h))) - unitDir (f (rmsNorm d h))‖) :
    let w := f (rmsNorm d h)
    (δ_keep * ‖w‖) / (2 * ‖h‖) ≤ lam ∧ lam ≤ (2 * ‖w‖) / (δ_write * ‖h‖) := by
  intro w
  have hnh : 0 < ‖h‖ := norm_pos_iff.mpr hh
  have hnw : 0 < ‖w‖ := norm_pos_iff.mpr hw
  have htwo := prenorm_two_sided_asymptotic_collapse d f h lam hh hlam hw hnext_ne
  have hupper_raw : δ_write ≤ 2 * ‖w‖ / (lam * ‖h‖) := le_trans hwrite htwo.2.1
  have hlower_raw : δ_keep ≤ 2 * (lam * ‖h‖) / ‖w‖ := le_trans hkeep htwo.2.2
  constructor
  · rw [div_le_iff₀ (by positivity)]
    have h1 : δ_keep * ‖w‖ ≤ 2 * (lam * ‖h‖) := (le_div_iff₀ hnw).mp hlower_raw
    linarith
  · rw [le_div_iff₀ (mul_pos hδw hnh)]
    have h2 : δ_write * (lam * ‖h‖) ≤ 2 * ‖w‖ := (le_div_iff₀ (mul_pos hlam hnh)).mp hupper_raw
    linarith

end Edge3PreNormAndSensitivity

/-! ## Edge 4: Exact Softmax Sink Derivative & Value-Coupled Attention Perturbation -/

section Edge4AttentionSink

/-- Total content attention mass `m(s₀) = Z / (exp s₀ + Z)` for content partition `Z = ∑ exp(s_j)`. -/
noncomputable def sinkContentMass (Z : ℝ) (s₀ : ℝ) : ℝ :=
  Z / (Real.exp s₀ + Z)

/-- **Theorem 4a (`softmax_content_mass_hasDerivAt`):**
Exact logistic derivative of total content attention mass with respect to the Token-0 sink logit `s₀`:
`d/ds₀ [Z / (e^{s₀} + Z)] = - m(s₀) * (1 - m(s₀))` for all `Z ≥ 0` and `s₀ ∈ ℝ`. -/
theorem softmax_content_mass_hasDerivAt
    (Z : ℝ) (hZ : 0 ≤ Z) (s₀ : ℝ) :
    HasDerivAt (sinkContentMass Z) (-(sinkContentMass Z s₀ * (1 - sinkContentMass Z s₀))) s₀ := by
  have hden_pos : 0 < Real.exp s₀ + Z := add_pos_of_pos_of_nonneg (Real.exp_pos s₀) hZ
  have hden : Real.exp s₀ + Z ≠ 0 := hden_pos.ne'
  have h1 : HasDerivAt (fun x => Real.exp x + Z) (Real.exp s₀) s₀ := by
    have h := (Real.hasDerivAt_exp s₀).add (hasDerivAt_const s₀ Z)
    rw [add_zero] at h
    exact h
  have hq : HasDerivAt (fun x => Z / (Real.exp x + Z))
      ((0 * (Real.exp s₀ + Z) - Z * Real.exp s₀) / (Real.exp s₀ + Z) ^ 2) s₀ :=
    (hasDerivAt_const s₀ Z).div h1 hden
  have hval :
      (0 * (Real.exp s₀ + Z) - Z * Real.exp s₀) / (Real.exp s₀ + Z) ^ 2 =
        -(sinkContentMass Z s₀ * (1 - sinkContentMass Z s₀)) := by
    unfold sinkContentMass
    field_simp [hden]
    ring
  rw [hval] at hq
  exact hq

/-- **Theorem 4b (`softmax_content_mass_strictAnti`):**
For any positive content partition `Z > 0`, `sinkContentMass Z` is STRICTLY decreasing in `s₀`. -/
theorem softmax_content_mass_strictAnti
    (Z : ℝ) (hZ : 0 < Z) :
    StrictAnti (sinkContentMass Z) := by
  intro a b hab
  unfold sinkContentMass
  have hden_a : 0 < Real.exp a + Z := add_pos (Real.exp_pos a) hZ
  have hexp : Real.exp a < Real.exp b := Real.exp_lt_exp.mpr hab
  exact div_lt_div_of_pos_left hZ hden_a (by linarith)

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Token-0 attention sink probability `α₀(s₀) = exp(s₀) / (exp(s₀) + ∑ exp(s_j))`. -/
noncomputable def sinkAlpha {K : ℕ} (s₀ : ℝ) (s : Fin K → ℝ) : ℝ :=
  Real.exp s₀ / (Real.exp s₀ + ∑ j : Fin K, Real.exp (s j))

/-- Full value-coupled attention output with Token-0 sink `(s₀, v₀)` and `K` content slots `(s, v)`. -/
noncomputable def sinkAttnOut {K : ℕ} (s₀ : ℝ) (v₀ : E) (s : Fin K → ℝ) (v : Fin K → E) : E :=
  sinkAlpha s₀ s • v₀ +
    ∑ j : Fin K, (Real.exp (s j) / (Real.exp s₀ + ∑ k : Fin K, Real.exp (s k))) • v j

/-- Sink-invariant content barycenter `c̄ = (∑ exp(s_j) • v_j) / (∑ exp(s_j))`. -/
noncomputable def contentBarycenter {K : ℕ} (s : Fin K → ℝ) (v : Fin K → E) : E :=
  (∑ k : Fin K, Real.exp (s k))⁻¹ • (∑ j : Fin K, Real.exp (s j) • v j)

/-- **Theorem 4c (`sink_value_and_logit_attention_perturbation`):**
Value-coupled attention-sink corruption theorem (directly modeling overwriting Position 0 in `Pilot D3B`!):
For ANY nonempty content slots `K ≥ 1`, overwriting an ideal zero-value sink `(s₀, 0)` with
corrupted `(s₀', v₀')` satisfies:
  (1) Exact decomposition: `sinkAttnOut s₀' v₀' s v - sinkAttnOut s₀ 0 s v = α₀(s₀') • v₀' - (α₀(s₀') - α₀(s₀)) • c̄`,
  (2) Exact lower & upper norm bounds:
      `α₀(s₀') * ‖v₀'‖ - |α₀(s₀') - α₀(s₀)| * ‖c̄‖ ≤ ‖ΔAttn‖ ≤ α₀(s₀') * ‖v₀'‖ + |α₀(s₀') - α₀(s₀)| * ‖c̄‖`. -/
theorem sink_value_and_logit_attention_perturbation
    {K : ℕ} [Nonempty (Fin K)]
    (s₀ s₀' : ℝ) (v₀' : E) (s : Fin K → ℝ) (v : Fin K → E) :
    sinkAttnOut s₀' v₀' s v - sinkAttnOut s₀ 0 s v =
      sinkAlpha s₀' s • v₀' - (sinkAlpha s₀' s - sinkAlpha s₀ s) • contentBarycenter s v ∧
    sinkAlpha s₀' s * ‖v₀'‖ - |sinkAlpha s₀' s - sinkAlpha s₀ s| * ‖contentBarycenter s v‖ ≤
      ‖sinkAttnOut s₀' v₀' s v - sinkAttnOut s₀ 0 s v‖ ∧
    ‖sinkAttnOut s₀' v₀' s v - sinkAttnOut s₀ 0 s v‖ ≤
      sinkAlpha s₀' s * ‖v₀'‖ + |sinkAlpha s₀' s - sinkAlpha s₀ s| * ‖contentBarycenter s v‖ := by
  set Z : ℝ := ∑ k : Fin K, Real.exp (s k)
  have hZpos : 0 < Z :=
    Finset.sum_pos (fun k _ => Real.exp_pos (s k)) Finset.univ_nonempty
  have hdecomp : ∀ (t₀ : ℝ) (u₀ : E),
      sinkAttnOut t₀ u₀ s v =
        sinkAlpha t₀ s • u₀ + (1 - sinkAlpha t₀ s) • contentBarycenter s v := by
    intro t₀ u₀
    have hden_pos : 0 < Real.exp t₀ + Z := add_pos (Real.exp_pos t₀) hZpos
    have hden : Real.exp t₀ + Z ≠ 0 := hden_pos.ne'
    have h1m : 1 - sinkAlpha t₀ s = Z / (Real.exp t₀ + Z) := by
      unfold sinkAlpha
      change 1 - Real.exp t₀ / (Real.exp t₀ + Z) = Z / (Real.exp t₀ + Z)
      field_simp [hden]
      ring
    unfold sinkAttnOut contentBarycenter
    congr 1
    rw [h1m, smul_smul, Finset.smul_sum]
    apply Finset.sum_congr rfl
    intro j _
    rw [smul_smul]
    congr 1
    change Real.exp (s j) / (Real.exp t₀ + Z) = (Z / (Real.exp t₀ + Z) * Z⁻¹) * Real.exp (s j)
    field_simp [hden, hZpos.ne']
  have hexact :
      sinkAttnOut s₀' v₀' s v - sinkAttnOut s₀ 0 s v =
        sinkAlpha s₀' s • v₀' - (sinkAlpha s₀' s - sinkAlpha s₀ s) • contentBarycenter s v := by
    rw [hdecomp s₀' v₀', hdecomp s₀ 0, smul_zero, zero_add]
    module
  have hα_nonneg : 0 ≤ sinkAlpha s₀' s := by
    unfold sinkAlpha
    exact div_nonneg (Real.exp_pos s₀').le (add_pos (Real.exp_pos s₀') hZpos).le
  refine ⟨hexact, ?_, ?_⟩
  · rw [hexact]
    have hrev := norm_sub_norm_le (sinkAlpha s₀' s • v₀') ((sinkAlpha s₀' s - sinkAlpha s₀ s) • contentBarycenter s v)
    rw [norm_smul, norm_smul, Real.norm_eq_abs, Real.norm_eq_abs, abs_of_nonneg hα_nonneg] at hrev
    exact hrev
  · rw [hexact]
    have htri := norm_sub_le (sinkAlpha s₀' s • v₀') ((sinkAlpha s₀' s - sinkAlpha s₀ s) • contentBarycenter s v)
    rw [norm_smul, norm_smul, Real.norm_eq_abs, Real.norm_eq_abs, abs_of_nonneg hα_nonneg] at htri
    exact htri

end Edge4AttentionSink

/-! ## Edge 5: Continuous Coherent `√K` SNR Scaling vs. Probabilistic `√(log |V|)` Hubness Ceiling -/

section Edge5ContinuousSNRVsHardArgmax

/-- **Theorem 5a (`continuous_coherent_snr_sqrt_K_growth`):**
Exact `√K` coherent SNR scaling and `O(σ² / (K μ²))` Chebyshev sign-error decay (INDEPENDENT of
vocabulary size `|V|`):
Across `K ≥ 1` segments/dimensions with positive per-slot signal `μ > 0` and pairwise-uncorrelated
noise `ξ_k` (`E[ξ_k] = 0`, `E[ξ_k²] ≤ σ²`, `σ > 0`):
  (1) The aggregate SNR equals `(K * μ) / √(K * σ²) = √K * (μ / σ)`, and
  (2) The continuous coherent matched-filter sign-error probability `P(∑ (μ + ξ_k) ≤ 0)` is
      bounded above by `σ² / (K * μ²)`, vanishing as `1/K` even when per-slot SNR `μ/σ ≪ 1`. -/
theorem continuous_coherent_snr_sqrt_K_growth
    {Ω : Type*} [Fintype Ω] [DecidableEq Ω] {K : ℕ} (hK : 0 < K)
    (w : Ω → ℝ) (hw_nonneg : ∀ ω, 0 ≤ w ω)
    (ξ : Fin K → Ω → ℝ) (μ σ : ℝ) (hμ : 0 < μ) (hσ : 0 < σ)
    (hvar : ∀ k : Fin K, finExpect w (fun ω => (ξ k ω) ^ 2) ≤ σ ^ 2)
    (huncorr : ∀ k₁ k₂ : Fin K, k₁ ≠ k₂ →
      finExpect w (fun ω => ξ k₁ ω * ξ k₂ ω) = 0) :
    ((K : ℝ) * μ) / Real.sqrt ((K : ℝ) * σ ^ 2) = Real.sqrt (K : ℝ) * (μ / σ) ∧
    finProbGe w (fun ω => -(∑ k : Fin K, (μ + ξ k ω))) 0 ≤ σ ^ 2 / ((K : ℝ) * μ ^ 2) := by
  have hKr : (0 : ℝ) < (K : ℝ) := Nat.cast_pos.mpr hK
  constructor
  · rw [Real.sqrt_mul hKr.le, Real.sqrt_sq hσ.le]
    have hsqK : Real.sqrt (K : ℝ) ≠ 0 := (Real.sqrt_pos.mpr hKr).ne'
    have hKeq : Real.sqrt (K : ℝ) * Real.sqrt (K : ℝ) = (K : ℝ) := Real.mul_self_sqrt hKr.le
    field_simp [hsqK, hσ.ne']
    nlinarith [hKeq]
  · have hset :
        Finset.univ.filter (fun ω : Ω => (0 : ℝ) ≤ -(∑ k : Fin K, (μ + ξ k ω))) =
          Finset.univ.filter (fun ω : Ω => (K : ℝ) * μ ≤ ∑ k : Fin K, (-ξ k ω)) := by
      ext ω
      simp only [Finset.mem_filter, Finset.mem_univ, true_and]
      have hrew : ∑ k : Fin K, (μ + ξ k ω) = (K : ℝ) * μ + ∑ k : Fin K, ξ k ω := by
        rw [Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
      have hneg : ∑ k : Fin K, (-ξ k ω) = -(∑ k : Fin K, ξ k ω) :=
        Finset.sum_neg_distrib (f := fun k => ξ k ω)
      rw [hrew, hneg]
      constructor <;> intro h <;> linarith
    have hprob_eq :
        finProbGe w (fun ω => -(∑ k : Fin K, (μ + ξ k ω))) 0 =
          finProbGe w (fun ω => ∑ k : Fin K, (-ξ k ω)) ((K : ℝ) * μ) := by
      unfold finProbGe
      rw [hset]
    rw [hprob_eq]
    have hcheb := high_dim_knn_inversion_chebyshev_bound w hw_nonneg
      (fun k ω => -ξ k ω) (σ ^ 2) ((K : ℝ) * μ) (mul_pos hKr hμ)
      (by intro k; simpa [neg_sq] using hvar k)
      (by intro k₁ k₂ hne; simpa [neg_mul_neg] using huncorr k₁ k₂ hne)
    have hsimp : ((K : ℝ) * σ ^ 2) / ((K : ℝ) * μ) ^ 2 = σ ^ 2 / ((K : ℝ) * μ ^ 2) := by
      field_simp [hKr.ne', hμ.ne']
    linarith

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- **Theorem 5b (`noisy_hard_argmax_hub_inversion`):**
Deterministic single-slot hub-flip geometry: if `⟪η, w_hub - w_true⟫ > ⟪s, w_true - w_hub⟫`,
hard top-1 vocabulary lookup flips to `w_hub` while continuous projection onto `s` stays positive
whenever `⟪η, s⟫ > -‖s‖²`. (See Theorems `5c`–`5d` for the probabilistic `|V|`-scaling `√(log |V|)`
hubness ceiling.) -/
theorem noisy_hard_argmax_hub_inversion
    (s η w_true w_hub : E)
    (hhub : inner ℝ s (w_true - w_hub) < inner ℝ η (w_hub - w_true))
    (hcont : -(‖s‖ ^ 2) < inner ℝ η s) :
    inner ℝ (s + η) w_true < inner ℝ (s + η) w_hub ∧ 0 < inner ℝ (s + η) s := by
  constructor
  · have h1 : 0 < inner ℝ (s + η) (w_hub - w_true) := by
      rw [inner_add_left]
      have hflip : inner ℝ s (w_hub - w_true) = -inner ℝ s (w_true - w_hub) := by
        rw [← inner_neg_right, neg_sub]
      linarith
    rw [inner_sub_right] at h1
    linarith
  · rw [inner_add_left, real_inner_self_eq_norm_sq]
    linarith

/-- **Theorem 5c (`indep_vocab_max_exceedance_lower_bound`):**
Probabilistic `M`-word distractor extreme-value lower bound (where `M = |V| - 1` is the distractor
vocabulary size): if `M` independent distractor alignment margins `G_m` each exceed the true word's
margin `μ` with probability at least `p₀ ∈ [0, 1]`, then hard top-1 vocabulary lookup fails with
probability:
  `P(∃ m < M, G_m ≥ μ) ≥ 1 - (1 - p₀)^M ≥ 1 - exp(-M * p₀)`. -/
theorem indep_vocab_max_exceedance_lower_bound
    {Ω : Type*} [Fintype Ω] [DecidableEq Ω] {M : ℕ}
    (w : Ω → ℝ) (hw_nonneg : ∀ ω, 0 ≤ w ω) (hw_sum : ∑ ω : Ω, w ω = 1)
    (G : Fin M → Ω → ℝ) (μ p₀ : ℝ) (hp1 : p₀ ≤ 1)
    (htail : ∀ m : Fin M, p₀ ≤ finProbGe w (G m) μ)
    (hindep :
      ∑ ω ∈ Finset.univ.filter (fun ω => ∀ m : Fin M, G m ω < μ), w ω =
        ∏ m : Fin M, (1 - finProbGe w (G m) μ)) :
    1 - (1 - p₀) ^ M ≤
      ∑ ω ∈ Finset.univ.filter (fun ω => ∃ m : Fin M, μ ≤ G m ω), w ω ∧
    1 - Real.exp (-(M : ℝ) * p₀) ≤
      ∑ ω ∈ Finset.univ.filter (fun ω => ∃ m : Fin M, μ ≤ G m ω), w ω := by
  classical
  have hcomp :
      Finset.univ.filter (fun ω => ¬(∃ m : Fin M, μ ≤ G m ω)) =
        Finset.univ.filter (fun ω => ∀ m : Fin M, G m ω < μ) := by
    ext ω
    simp only [Finset.mem_filter, Finset.mem_univ, true_and, not_exists, not_le]
  have hsplit :=
    Finset.sum_filter_add_sum_filter_not Finset.univ (fun ω => ∃ m : Fin M, μ ≤ G m ω) w
  rw [hcomp, hw_sum, hindep] at hsplit
  have hprod_le : ∏ m : Fin M, (1 - finProbGe w (G m) μ) ≤ (1 - p₀) ^ M := by
    calc
      ∏ m : Fin M, (1 - finProbGe w (G m) μ)
          ≤ ∏ _m : Fin M, (1 - p₀) := by
            apply Finset.prod_le_prod
            · intro m _
              have hle1 : finProbGe w (G m) μ ≤ 1 := by
                unfold finProbGe
                calc
                  ∑ ω ∈ Finset.univ.filter (fun ω => μ ≤ G m ω), w ω
                      ≤ ∑ ω : Ω, w ω := Finset.sum_le_univ_sum_of_nonneg hw_nonneg
                  _ = 1 := hw_sum
              linarith
            · intro m _
              linarith [htail m]
      _ = (1 - p₀) ^ M := by simp
  have hbound1 :
      1 - (1 - p₀) ^ M ≤
        ∑ ω ∈ Finset.univ.filter (fun ω => ∃ m : Fin M, μ ≤ G m ω), w ω := by
    linarith
  have hexp_step : (1 - p₀) ^ M ≤ Real.exp (-(M : ℝ) * p₀) := by
    have h1 : 1 - p₀ ≤ Real.exp (-p₀) := by
      have := Real.add_one_le_exp (-p₀)
      linarith
    calc
      (1 - p₀) ^ M ≤ (Real.exp (-p₀)) ^ M := pow_le_pow_left₀ (by linarith) h1 M
      _ = Real.exp ((M : ℝ) * (-p₀)) := (Real.exp_nat_mul (-p₀) M).symm
      _ = Real.exp (-(M : ℝ) * p₀) := by ring_nf
  refine ⟨hbound1, by linarith⟩

/-- **Theorem 5d (`vocab_log_hubness_failure_ceiling`):**
Explicit `√(log |V|)` single-slot vocabulary hubness SNR ceiling:
Suppose `M = |V| - 1` independent distractor words satisfy a sub-Gaussian tail lower bound
`P(G_m ≥ μ) ≥ c_tail * exp(-c_rate * (μ / σ)²)` (`0 < c_tail ≤ 1, c_rate > 0`).
Whenever the per-slot SNR falls below the logarithmic vocabulary threshold
`(μ / σ)² ≤ (1 / c_rate) * log(c_tail * M)` (i.e., `μ / σ ≤ √(log(c_tail * |V|) / c_rate)`):
  (1) Expected distractor exceedances satisfy `M * p₀ ≥ 1`,
  (2) Single-slot hard top-1 vocabulary discretization fails with probability `≥ 1 - exp(-1)` (`> 63.2%`).
(Honest caveat: contrasts single-slot `M`-way lookup against Theorem `5a`'s `K`-averaged binary
detection; note that an argmax over `K`-averaged scores also gains `√K` — shifting the failure
ceiling to `K * (μ/σ)² ≲ log M` — and shared `D`-dimensional embedding noise limits `log M_eff ≲ D`.) -/
theorem vocab_log_hubness_failure_ceiling
    {Ω : Type*} [Fintype Ω] [DecidableEq Ω] {M : ℕ}
    (w : Ω → ℝ) (hw_nonneg : ∀ ω, 0 ≤ w ω) (hw_sum : ∑ ω : Ω, w ω = 1)
    (G : Fin M → Ω → ℝ) (μ σ c_tail c_rate : ℝ)
    (hct0 : 0 < c_tail) (hct1 : c_tail ≤ 1) (hcr : 0 < c_rate)
    (hM_pos : 0 < c_tail * (M : ℝ))
    (htail : ∀ m : Fin M,
      c_tail * Real.exp (-c_rate * (μ / σ) ^ 2) ≤ finProbGe w (G m) μ)
    (hindep :
      ∑ ω ∈ Finset.univ.filter (fun ω => ∀ m : Fin M, G m ω < μ), w ω =
        ∏ m : Fin M, (1 - finProbGe w (G m) μ))
    (hsnr_low : (μ / σ) ^ 2 ≤ (1 / c_rate) * Real.log (c_tail * (M : ℝ))) :
    1 ≤ (M : ℝ) * (c_tail * Real.exp (-c_rate * (μ / σ) ^ 2)) ∧
    1 - Real.exp (-1) ≤
      ∑ ω ∈ Finset.univ.filter (fun ω => ∃ m : Fin M, μ ≤ G m ω), w ω := by
  set p₀ : ℝ := c_tail * Real.exp (-c_rate * (μ / σ) ^ 2)
  have hp1 : p₀ ≤ 1 := by
    have hexp_le1 : Real.exp (-c_rate * (μ / σ) ^ 2) ≤ 1 := by
      rw [Real.exp_le_one_iff]
      nlinarith [sq_nonneg (μ / σ)]
    calc
      p₀ = c_tail * Real.exp (-c_rate * (μ / σ) ^ 2) := rfl
      _ ≤ c_tail * 1 := mul_le_mul_of_nonneg_left hexp_le1 hct0.le
      _ ≤ 1 := by linarith
  have hexp_arg : -Real.log (c_tail * (M : ℝ)) ≤ -c_rate * (μ / σ) ^ 2 := by
    have hmul : c_rate * (μ / σ) ^ 2 ≤ Real.log (c_tail * (M : ℝ)) := by
      have := mul_le_mul_of_nonneg_left hsnr_low hcr.le
      have hsimp : c_rate * ((1 / c_rate) * Real.log (c_tail * (M : ℝ))) =
          Real.log (c_tail * (M : ℝ)) := by field_simp [hcr.ne']
      linarith
    linarith
  have hMp0 : 1 ≤ (M : ℝ) * p₀ := by
    have hexp_ge : Real.exp (-Real.log (c_tail * (M : ℝ))) ≤
        Real.exp (-c_rate * (μ / σ) ^ 2) := Real.exp_le_exp.mpr hexp_arg
    rw [Real.exp_neg, Real.exp_log hM_pos] at hexp_ge
    have hmul := mul_le_mul_of_nonneg_left hexp_ge hM_pos.le
    rw [mul_inv_cancel₀ hM_pos.ne'] at hmul
    have hrew : c_tail * (M : ℝ) * Real.exp (-c_rate * (μ / σ) ^ 2) = (M : ℝ) * p₀ := by
      dsimp only [p₀]; ring
    linarith
  have hlow := (indep_vocab_max_exceedance_lower_bound w hw_nonneg hw_sum G μ p₀ hp1 htail hindep).2
  have hexp_neg1 : Real.exp (-(M : ℝ) * p₀) ≤ Real.exp (-1) := by
    apply Real.exp_le_exp.mpr
    linarith
  exact ⟨hMp0, by linarith⟩

end Edge5ContinuousSNRVsHardArgmax

/-! ## Edge 6: Exact Mann-Whitney ROC-AUC Invariance vs. Block Mean & Variance Label-Shift Breach -/

section Edge6ExactROCAndLabelShift

/-- Exact finite-sample Mann-Whitney U / ROC-AUC with `1/2` credit for ties over positive set `P`
and negative set `N`. -/
noncomputable def mannWhitneyAUC {α : Type*} (P N : Finset α) (s : α → ℝ) : ℝ :=
  (∑ x ∈ P, ∑ y ∈ N,
      if s y < s x then (1 : ℝ) else if s y = s x then (1 / 2 : ℝ) else 0) /
    ((P.card : ℝ) * (N.card : ℝ))

/-- **Theorem 6a (`mann_whitney_auc_strict_mono_invariant`):**
For ANY finite positive/negative sets `P, N` and ANY strictly increasing transformation `φ : ℝ → ℝ`
(including arbitrary positive affine rescalings `x ↦ (x - m) / σ` with `σ > 0`), the exact
finite-sample ROC-AUC (with exact `1/2` tie handling) is identically invariant. -/
theorem mann_whitney_auc_strict_mono_invariant
    {α : Type*} (P N : Finset α) (s : α → ℝ) (φ : ℝ → ℝ) (hφ : StrictMono φ) :
    mannWhitneyAUC P N (fun a => φ (s a)) = mannWhitneyAUC P N s := by
  unfold mannWhitneyAUC
  congr 1
  apply Finset.sum_congr rfl
  intro x _
  apply Finset.sum_congr rfl
  intro y _
  simp only [hφ.lt_iff_lt, hφ.injective.eq_iff]

/-- Mixture mean `m(p) = p * μ₊ + (1 - p) * μ₋` of a block with positive class prior `p`. -/
def blockMixtureMean (p μ_pos μ_neg : ℝ) : ℝ :=
  p * μ_pos + (1 - p) * μ_neg

/-- Exact mixture variance `Var_mix(p) = v₀ + p(1 - p)(μ₊ - μ₋)²` of a two-class block with
positive class prior `p`, class means `μ₊, μ₋`, and common within-class variance `v₀`. -/
def blockMixtureVar (p μ_pos μ_neg v₀ : ℝ) : ℝ :=
  v₀ + p * (1 - p) * (μ_pos - μ_neg) ^ 2

/-- **Theorem 6b (`block_zscore_label_shift_threshold_breach`):**
Mean-shift component of per-block centering under label-prior shift `p_cal → p_eval`:
  (1) `m(p_cal) - m(p_eval) = (p_cal - p_eval) * (μ₊ - μ₋)`,
  (2) Moving from a higher-positive block (`p_cal`) to a lower-positive block (`p_eval`) shifts
      centered negative scores upward, breaching static threshold `τ` whenever
      `τ - (s_neg - m(p_cal)) < (p_cal - p_eval)(μ₊ - μ₋)`.
(See Theorem `6c` for the compounding variance-shrinkage amplification in full z-scoring
`(s - m(p)) / σ(p)`.) -/
theorem block_zscore_label_shift_threshold_breach
    (p_cal p_eval μ_pos μ_neg s_neg τ : ℝ)
    (hbreach : τ - (s_neg - blockMixtureMean p_cal μ_pos μ_neg) <
      (p_cal - p_eval) * (μ_pos - μ_neg)) :
    blockMixtureMean p_cal μ_pos μ_neg - blockMixtureMean p_eval μ_pos μ_neg =
      (p_cal - p_eval) * (μ_pos - μ_neg) ∧
    τ < s_neg - blockMixtureMean p_eval μ_pos μ_neg := by
  have hshift :
      blockMixtureMean p_cal μ_pos μ_neg - blockMixtureMean p_eval μ_pos μ_neg =
        (p_cal - p_eval) * (μ_pos - μ_neg) := by
    unfold blockMixtureMean
    ring
  refine ⟨hshift, ?_⟩
  linarith

/-- **Theorem 6c (`block_full_zscore_variance_shrinkage_amplification`):**
Full block z-scoring `(s - m(p)) / σ(p)` under balanced-to-private-majority shift (`p_cal = 1/2 → p_eval < 1/2`):
Using the defined equal-variance mixture formula `blockMixtureVar(p) = v₀ + p(1 - p)(μ₊ - μ₋)²`
(maximized at `p = 1/2` since `1/4 - p(1 - p) = (p - 1/2)² > 0`):
  (1) Mixture variance AND standard deviation strictly SHRINK:
      `σ(p_eval) = √(Var_mix(p_eval)) < √(Var_mix(1/2)) = σ(1/2)`,
  (2) Consequently, for any score `s_neg` exceeding `m(p_eval)`, BOTH numerator growth AND
      denominator shrinkage compound, strictly amplifying `(s_neg - m(p)) / σ(p)`.
(Honest caveat: this models balanced-to-low-prior (`0.5 → < 0.5`) deployment; in Kunz
`chittychittybangbang` `Pilot F3c` Step 4, the leak direction is `Block 6 p = 0.70 → Block 5 p = 0.475`,
which moves TOWARD `1/2` so mixture variance grows rather than shrinks, meaning `6b`'s mean shift
— and feature-level scaling — rather than `6c`'s variance shrinkage drives those leaks.) -/
theorem block_full_zscore_variance_shrinkage_amplification
    (p_eval μ_pos μ_neg v₀ s_neg : ℝ)
    (hv₀ : 0 < v₀) (hμ : μ_neg < μ_pos)
    (hp0 : 0 < p_eval) (hp_half : p_eval < 1 / 2)
    (hpos_dev : 0 < s_neg - blockMixtureMean p_eval μ_pos μ_neg) :
    blockMixtureVar p_eval μ_pos μ_neg v₀ < blockMixtureVar (1 / 2) μ_pos μ_neg v₀ ∧
    Real.sqrt (blockMixtureVar p_eval μ_pos μ_neg v₀) <
      Real.sqrt (blockMixtureVar (1 / 2) μ_pos μ_neg v₀) ∧
    (s_neg - blockMixtureMean (1 / 2) μ_pos μ_neg) /
        Real.sqrt (blockMixtureVar (1 / 2) μ_pos μ_neg v₀) <
      (s_neg - blockMixtureMean p_eval μ_pos μ_neg) /
        Real.sqrt (blockMixtureVar p_eval μ_pos μ_neg v₀) := by
  have hgap_pos : 0 < μ_pos - μ_neg := by linarith
  have hvar_lt : blockMixtureVar p_eval μ_pos μ_neg v₀ < blockMixtureVar (1 / 2) μ_pos μ_neg v₀ := by
    unfold blockMixtureVar
    have hdiff : ((1 / 2 : ℝ) * (1 - 1 / 2) - p_eval * (1 - p_eval)) = (p_eval - 1 / 2) ^ 2 := by
      ring
    have hsq_pos : 0 < (p_eval - 1 / 2) ^ 2 := sq_pos_of_ne_zero (by linarith)
    have hgap2 : 0 < (μ_pos - μ_neg) ^ 2 := sq_pos_of_pos hgap_pos
    nlinarith
  have hvar_eval_pos : 0 < blockMixtureVar p_eval μ_pos μ_neg v₀ := by
    unfold blockMixtureVar
    have hp1m : 0 < p_eval * (1 - p_eval) := mul_pos hp0 (by linarith)
    nlinarith [sq_nonneg (μ_pos - μ_neg)]
  have hvar_half_pos : 0 < blockMixtureVar (1 / 2) μ_pos μ_neg v₀ := lt_trans hvar_eval_pos hvar_lt
  have hsd_eval_pos : 0 < Real.sqrt (blockMixtureVar p_eval μ_pos μ_neg v₀) :=
    Real.sqrt_pos.mpr hvar_eval_pos
  have hsd_half_pos : 0 < Real.sqrt (blockMixtureVar (1 / 2) μ_pos μ_neg v₀) :=
    Real.sqrt_pos.mpr hvar_half_pos
  have hsd_lt :
      Real.sqrt (blockMixtureVar p_eval μ_pos μ_neg v₀) <
        Real.sqrt (blockMixtureVar (1 / 2) μ_pos μ_neg v₀) :=
    Real.sqrt_lt_sqrt hvar_eval_pos.le hvar_lt
  have hmean_lt : blockMixtureMean p_eval μ_pos μ_neg < blockMixtureMean (1 / 2) μ_pos μ_neg := by
    unfold blockMixtureMean
    nlinarith
  have hnum_lt :
      s_neg - blockMixtureMean (1 / 2) μ_pos μ_neg <
        s_neg - blockMixtureMean p_eval μ_pos μ_neg := by linarith
  have hz_lt :
      (s_neg - blockMixtureMean (1 / 2) μ_pos μ_neg) /
          Real.sqrt (blockMixtureVar (1 / 2) μ_pos μ_neg v₀) <
        (s_neg - blockMixtureMean p_eval μ_pos μ_neg) /
          Real.sqrt (blockMixtureVar p_eval μ_pos μ_neg v₀) := by
    have hstep1 :
        (s_neg - blockMixtureMean (1 / 2) μ_pos μ_neg) /
            Real.sqrt (blockMixtureVar (1 / 2) μ_pos μ_neg v₀) <
          (s_neg - blockMixtureMean p_eval μ_pos μ_neg) /
            Real.sqrt (blockMixtureVar (1 / 2) μ_pos μ_neg v₀) :=
      div_lt_div_of_pos_right hnum_lt hsd_half_pos
    have hstep2 :
        (s_neg - blockMixtureMean p_eval μ_pos μ_neg) /
            Real.sqrt (blockMixtureVar (1 / 2) μ_pos μ_neg v₀) <
          (s_neg - blockMixtureMean p_eval μ_pos μ_neg) /
            Real.sqrt (blockMixtureVar p_eval μ_pos μ_neg v₀) :=
      div_lt_div_of_pos_left hpos_dev hsd_eval_pos hsd_lt
    exact lt_trans hstep1 hstep2
  exact ⟨hvar_lt, hsd_lt, hz_lt⟩

end Edge6ExactROCAndLabelShift

/-! ## Complete Axiom Verification Checks (ALL 35 Theorems Audited — Standard Core Axioms Only) -/

-- Edge 1 (11 theorems)
#print axioms berger_unit_sphere_mode_collapse
#print axioms approx_recentering_margin_stability
#print axioms approx_recentering_preserves_decision
#print axioms spd_congruence_cancels_sensor_gain
#print axioms temporal_lead_field_kernel_blindspot
#print axioms symmetric_whitening_log_spd_orthogonal_invariance
#print axioms rank1_berger_source_surge_log_spd_obstruction
#print axioms rank1_alpha_deflation_cancels_berger_surge
#print axioms clr_unconstrained_absorbing_collapse
#print axioms clr_self_reinforcing_absorbing_basin
#print axioms clr_class_share_guard_prevents_capture

-- Edge 2 (7 theorems)
#print axioms chebyshev_finite_prob_tail
#print axioms high_dim_knn_inversion_chebyshev_bound
#print axioms paley_zygmund_finite_prob
#print axioms fourth_moment_fourwise_indep_sum
#print axioms high_dim_knn_anticoncentration_lower_bound
#print axioms estimated_projector_distance_perturbation
#print axioms estimated_projector_preserves_knn_order

-- Edge 3 (7 theorems)
#print axioms unit_chordal_step_le_two_kick
#print axioms remaining_kick_budget_margin_bound
#print axioms rmsnorm_block_relative_kick_bound
#print axioms downstream_sensitivity_norm_decay
#print axioms rmsnorm_pos_scale_invariant
#print axioms prenorm_two_sided_asymptotic_collapse
#print axioms prenorm_goldilocks_norm_corridor

-- Edge 4 (3 theorems)
#print axioms softmax_content_mass_hasDerivAt
#print axioms softmax_content_mass_strictAnti
#print axioms sink_value_and_logit_attention_perturbation

-- Edge 5 (4 theorems)
#print axioms continuous_coherent_snr_sqrt_K_growth
#print axioms noisy_hard_argmax_hub_inversion
#print axioms indep_vocab_max_exceedance_lower_bound
#print axioms vocab_log_hubness_failure_ceiling

-- Edge 6 (3 theorems)
#print axioms mann_whitney_auc_strict_mono_invariant
#print axioms block_zscore_label_shift_threshold_breach
#print axioms block_full_zscore_variance_shrinkage_amplification

end ZeroNNFailureEdges
