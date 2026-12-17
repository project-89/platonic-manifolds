# M3D-17 · Spatial Specificity of Schur-Product 3D Fusion & Distance-Preserving Living Coherence Dynamics

**HYPOTHESIS · 17 December 2026 · local preregistration**

[M3D-16](LIVING3D_RESULTS.md) established two clear empirical facts on the locked 1,011-drug cohort: (1) replacing naive `16:7` feature stacking with parameter-free Schur-product Kernel PCA sharply improved Qwen2.5-1.5B L14 and ZeroNN retrieval, with the exploratory full-range `schur_uniform_3d` block reaching `32.38%` Qwen Top-10 (`+1.12 pp` over `live_2d`), `25.62%` 768-label class recall (`+1.35 pp`), and `27.71%` strict stem-free Qwen Top-10 (`+3.82 pp`) — **but without a matched `schur_uniform_2d_graph` spatial control or matched sham placebo**; and (2) isolated intra-molecular living CLR (`r = 8, λ = 0.25, T = 8`) attenuated `100%` of nonbonded contacts beyond `6 Å` when read out through `W_ij = ½ K_ij(T)(1 + G_ij(T))`, halving long-range resonant weight share relative to frozen controls.

Here we run a focused, decoupled two-gate local CPU study resolving both open questions before advancing to reciprocal / cross-modal couplings:

1. **Gate A (Spatial Specificity of Parameter-Free Schur Fusion):** Compare a smooth, zero-clipping, zero-knob signed logarithmic continuation of the LP096 full-range Debye + charge spectrum on true 3D Euclidean distances (`schur_safe_3d`) against `live_2d`, an **identically fused 2D bond-length shortest-path control (`schur_safe_graph`)**, and a **matched correspondence placebo (`schur_safe_sham`)**, paired with historical M3D-02 legacy bridges, linear-vs-log ablations, and `D1` (density) vs `D2` (charge) factorizations.
2. **Gate B (Distance-Preserving Living Intra-Molecular Coherence Readout):** Retain M3D-16's exact locked Gaussian intra-molecular free-capital dynamics (`r = 8, λ = 0.25, η = 1, T = 8, 48` midpoint steps) and isolate the **distance-preserving full-coherence readout** `W = (J + G(T)) / 2` (`W_ii = 1`, exact PSD), testing whether living pair-specific phase organization (`schur_coh_live_3d`) beats **all eight** mandatory comparators — including exact **mean-alignment (consensus-matched)** and **frozen-rank-matched** controls — with a secondary long-range Yukawa (`r = 16, λ = 1.0`) mechanistic probe.

**PRELIMINARY / EXPLORATORY** is the epistemic ceiling. The 1,011-drug development cohort, the 15 archived M2D-01 splits, and prior M3D-02 / M3D-16 scores are previously studied. Outcome-blind archive checks verified only transform fidelity and pilot numerical diagnostics with zero predictive target evaluation. Lock this protocol prior to code execution.

---

## 1. Gate A — Graph-Safe Full-Range Spectrum & Spatial Controls

For each explicit-H pH 7.4 molecule (`n` atoms, verified archived order, LP096 living atomic form factors `f_i(k)` on the locked 24-point grid `k ∈ [0.3, 6.0] Å⁻¹`, `Z = ∑_i f_i(0)`, archived MMFF94s + enolate-symmetrized partial charges `q_i`, and pairwise distance matrix `d_ij` in Ångströms):

### Exact Unified Pair-Weighted Debye & Charge Readout
Given any symmetric pair-weight matrix `W` with unit diagonal (`W_ii = 1`):
$$P_W(k) = \frac{\sum_{i=1}^n f_i(k)^2 + 2\sum_{i<j} W_{ij}\, f_i(k)\, f_j(k)\, \operatorname{sinc}(k d_{ij})}{Z^2},$$
$$S_{q,W}(k) = \frac{\sum_{i=1}^n q_i^2 + 2\sum_{i<j} W_{ij}\, q_i q_j\, \operatorname{sinc}(k d_{ij})}{\sum_{i=1}^n q_i^2}, \qquad U_{\text{scr}} = \frac{C_e}{\varepsilon_w\, n} \sum_{i<j} s_{ij}\, \frac{q_i q_j}{d_{ij}} e^{-\kappa d_{ij}},$$
using exact `r3d_v1_physics.py` constants (`C_e = 332.063713`, `ε_w = 78.4`, `κ = 1/7.85`, `s_ij = 0` for hops `≤ 2`, `0.75` for hops `= 3`, `1.0` for hops `≥ 4`, `sinc(x) = sin(x)/x`). When `W = J` (all ones), `P_J(k)` and `[S_{q,J}(k), U_scr]` match archived M3D-02 `P_rho_raw` and `D2` identically (`< 1e-13`).

### Zero-Clipping Smooth Signed Logarithmic Continuation (`T_s`)
To preserve logarithmic dynamic range across `k` without clipping on non-Euclidean shortest-path metrics (e.g., Buprenorphine row 917 negative raw bin and row 795 near-zero bin), define the predetermined zero-knob physical scale `s = Z⁻²` (corresponding to `1` squared electron in the unnormalized scattering sum) and apply:
$$T_s(P) = \log s + \operatorname{asinh}\!\left(\frac{P}{2s}\right) = \log\!\left(\frac{P + \sqrt{P^2 + 4s^2}}{2}\right).$$
Implemented via `np.log(s) + np.arcsinh(P / (2 * s))` to avoid cancellation for negative `P`. Smooth, strictly increasing for all `P ∈ ℝ`, zero clipping on both Euclidean and shortest-path metrics, and satisfies `0 ≤ T_s(P) − log P ≤ s² / P²` for `P > 0`.

### Gate A Molecular Arms (49D unless noted)
1. `safe_3d` **(Gate A Primary)**: `[T_s(P_J), S_{q,J}, U_scr]` on 3D Euclidean `d_ij`.
2. `safe_graph`: Identical formula on Pyykkö–Atsumi 2D bond-length shortest-path `d_ij` (`v1.build_bond_length_graph_matrix`), zero Euclidean coordinates.
3. `safe_sham` (per-split): Reference-only cyclic derangement of train-residualized `safe_3d` (`default_rng([split_seed, 302])`), query unchanged.
4. `legacy_3d`, `legacy_graph`: Exact archived M3D-02 `geometry01` `space` and `graph` 49D blocks (`D1_log` with `1e-12` floor + `D2`), explicitly retaining and logging Buprenorphine's 1 clipped graph bin as a historical bridge.
5. `linear_3d`, `linear_graph`: `[P_J, S_{q,J}, U_scr]` — replacing **only** `T_s(P_J)` with linear `P_J` to isolate logarithmic compression.
6. `d1_3d`, `d1_graph` (24D): `T_s(P_J)` density-only blocks.
7. `d2_3d`, `d2_graph` (25D): `[S_{q,J}, U_scr]` charge-only blocks.

---

## 2. Gate B — Distance-Preserving Living Coherence Readout & Consensus Controls

Retain M3D-16's exact locked Gaussian intra-molecular free-capital dynamics (`living3d_physics.build_k0` & `evolve_molecule`: `U(0) = I_n`, `r_mol = 8.0`, `λ = 0.25`, `η = 1.0`, `T = 8.0`, `48` midpoint steps, verifying pilot free-capital monotonicity and `48` vs `96` step refinement). Replace M3D-16's eroded `K_ij(T)(1 + G_ij(T))/2` readout with the full-range PSD coherence weight matrix:
$$W = \frac{J + G(T)}{2}, \qquad G(T) = U(T) U(T)^\top, \qquad W_{ii} = 1,$$
evaluated through the **exact same** 49D graph-safe readout `[T_s(P_W), S_{q,W}, U_scr]` as Gate A (`U_scr` unchanged across all fixed-geometry arms).

### Gate B Molecular Arms (All 49D, Tested via Identical Schur Fusion)
1. `coh_live_3d` **(Gate B Primary)**: Living `(U(T), K(T))` (`dK/dt ≠ 0`) on 3D Euclidean distances.
2. `coh_frozen_3d`: Oscillator relaxation on frozen `K(t) ≡ K⁰` (`dK/dt = 0`).
3. `coh_gain_3d`: Oscillator relaxation on M3D-16's step-by-step Frobenius norm-matched `K_gain(t)`.
4. `coh_static_3d`: Static identity `G = I_n` (`W_ij = 1/2` for `i ≠ j`, `W_ii = 1`).
5. `coh_mean_3d`: **Consensus-matched control** setting every off-diagonal weight to `(1 + m_live) / 2`, where `m_live = mean_{i<j} G_live[i, j]`, matching the exact mean alignment of `coh_live_3d`.
6. `coh_frozrank_3d`: **Frozen-rank-matched control** assigning `coh_live_3d`'s off-diagonal upper-triangle weight multiset in the exact ascending rank order of `G_frozen[i, j]`, averaging assigned weights uniformly across any tie group (`|Δg| ≤ 1e-12`) to preserve exact atom-permutation invariance, then symmetrizing and setting `W_ii = 1`.
7. `coh_live_graph`: Identical living dynamics and `W = (J + G(T))/2` readout on 2D bond-length shortest-path distances.
8. Plus `safe_3d` (`W = J`, uniform Gate A) and `live_2d` (unaugmented 2D baseline).

### Secondary Mechanistic Probe — Long-Range Yukawa Living Dynamics (`r_mol = 16, λ = 1.0`)
In addition to the primary Gaussian dynamics, evaluate a secondary long-range physical Yukawa coupling envelope `w_yuk(d) = min(1, r_sum / d) exp(−κ d)` (`κ = 1/7.85 Å⁻¹`, `r_mol = 16.0`, `λ = 1.0`, `η = 1.0`, `T = 8.0`, `48` midpoint steps) with its own matched controls (`yukawa_live_3d`, `yukawa_frozen_3d`, `yukawa_gain_3d`, `yukawa_live_graph`) using the same `W = (J + G(T))/2` safe readout. Record distance-stratified attenuation, `> 6 Å` weight shares, and exact pair-covariance residual shares (`∑(W − W̄)(a − ā)`) for both Gaussian and Yukawa trajectories.

---

## 3. Shared 2D Bath, Schur-Product Fusion & Transfer Protocol

Reuse the exact locked 15 splits from `M2D-01` / `M3D-02` / `M3D-16` (`5` multi-ring-scaffold- and cluster-disjoint folds × `3` draws, `N = 768` references, `469` intact groups, `27` ATC-2 classes, cached `Qwen2.5-1.5B` L14 and `ZeroNN` 1,024D targets). Execute **one** `sweep.capital` 2D bath per split (`D = 256, p = 0.5, steps = 400`) and verify exact bitwise parity against archived `M2D-01` / `M3D-02` `live_2d` class predictions and Top-10 Qwen/ZeroNN decisions, plus exact parity of `schur_legacy_3d` against M3D-16's `schur_uniform_3d`.

For every molecular arm `X` in each split:
1. Fit `v1.TrainOnly2DSizeResidualizer` strictly on `tr` against the exact 9-covariate nuisance matrix (raw + signed-log, ridge `0.01`) and row-L2-normalize to unit vectors `B_tr, B_te`.
2. Form the parameter-free Schur-product kernel `K_tt = (Z_tr Z_trᵀ) ⊙ (1 + B_tr B_trᵀ)/2`, `K_qt = (Z_te Z_trᵀ) ⊙ (1 + B_te B_trᵀ)/2`.
3. **Class readout (`128` and `768` labels):** Unweighted 10-NN stable vote (`sweep.predict`) directly on `K_qt[:, :m]`.
4. **Language readout (`Qwen L14`, `ZeroNN`):** Reference-centered Kernel PCA (`d = 256`, verify `rank ≥ 256`), orthogonal Procrustes on `768` references only, scored in full training-centered native target space (`align.score`). Include standalone 32D block-only probes (`only_safe_3d`, `only_safe_graph`, `only_coh_live_3d`, `only_coh_frozen_3d`, `only_coh_live_graph`), shuffled-reference controls, and privileged spelling-residual sensitivity.

---

## 4. Preregistered Decisions (`m = 4` Holm–Bonferroni, `α = 0.05`) & Kill Conditions

Average draws (`d = 0, 1, 2`) within molecule first (`1,011` rows), aggregate into the `469` intact structure groups (fixed inverse-class weights for 768-label macro recall; uniform `1/1011` weights for Qwen L14 Top-10). Compute conditional 95% bands via `4,000` common group multinomial resamples (`default_rng(20261215)`) and 1-sided paired group sign-flip p-values via `10,000` common Rademacher draws (`default_rng(20261217)`, conditional on assumed groupwise sign symmetry and fixed fitted galleries).

| Decision | Primary Arm | Endpoint | Mandatory Superiority Comparators (ALL required) |
|---|---|---|---|
| **A1** | `schur_safe_3d` | 768-label Macro Recall | `live_2d`, `schur_safe_graph`, `schur_safe_sham` |
| **A2** | `schur_safe_3d` | Qwen2.5-1.5B L14 Top-10 | `live_2d`, `schur_safe_graph`, `schur_safe_sham` |
| **B1** | `schur_coh_live_3d` | 768-label Macro Recall | `live_2d`, `schur_safe_3d`, `schur_coh_static_3d`, `schur_coh_frozen_3d`, `schur_coh_gain_3d`, `schur_coh_mean_3d`, `schur_coh_frozrank_3d`, `schur_coh_live_graph` |
| **B2** | `schur_coh_live_3d` | Qwen2.5-1.5B L14 Top-10 | Same 8 comparators |

For each decision `D`, composite `p_raw(D) = max_c p_c`. Apply Holm–Bonferroni across the 4 decisions (`p_holm4`). **PASS** requires `min_c Δ_c > 0`, `min_c CI_lo_c > 0`, and `p_holm4 < 0.05`. Strict stem-free Qwen Top-10 (`n = 166`), ZeroNN Top-10, swaps, Top-1, 128-label recall, `D1`/`D2` ablations, `linear`, `legacy`, and `yukawa` probes are **secondary**.

### Explicit Kill Conditions & Path-2 Handoff
- `schur_safe_3d` beats `schur_safe_sham` but ties/loses to `schur_safe_graph` → spatial specificity unestablished; carry matched graph control into Path 2.
- `schur_safe_3d` beats `schur_safe_graph` but ties/loses to `live_2d` → relative 3D signal without absolute predictive lift.
- `schur_coh_live_3d` fails against `schur_safe_3d`, `schur_coh_mean_3d`, `schur_coh_frozrank_3d`, `schur_coh_frozen_3d`, or `schur_coh_gain_3d` → pair-specific autonomous living readout benefit unestablished; proceed to Path 2 (reciprocal / cross-modal couplings) without further autonomous readout tuning on this cohort.
- Any split leakage, parity failure, nonfinite output, pilot monotonicity violation, or unexpected clipping in `safe` arms invalidates the run.

### Lean 4 Formal Companion (`lean/SchurBridge.lean`)
Verify under `lean -DwarningAsError=true` (`0 sorry`, standard axioms `[propext, Classical.choice, Quot.sound]` only):
1. **`signed_log_positive_and_error`:** For `s > 0` and all `P : ℝ`, `(P + √(P² + 4s²))/2 > 0`, strict monotonicity in `P`, exact identity `log((P + √(P² + 4s²))/2) = log s + arcsinh(P/(2s))`, and `0 ≤ T_s(P) − log P ≤ s² / P²` for `P > 0`.
2. **`centered_schur_feature_gram`:** Exact PSD of full coherence matrix `W = (J + U Uᵀ)/2`, explicit tensor feature map `Φ(z, b) = (z, z ⊗ b)/√2` realizing `(z_i·z_j)(1 + b_i·b_j)/2`, and reference-centered PSD closure of the Schur Gram matrix.
3. **`consensus_decomposition_bound`:** Exact identity `∑_e W_e a_e = W̄ ∑_e a_e + ∑_e (W_e − W̄)(a_e − ā)`, Cauchy–Schwarz bound `(∑_e (W_e − W̄)(a_e − ā))² ≤ (∑_e (W_e − W̄)²)(∑_e (a_e − ā)²)`, and exact vanishing of the residual when `W_e ≡ W̄`.
