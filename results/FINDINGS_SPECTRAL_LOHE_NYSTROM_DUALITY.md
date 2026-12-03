---
# PROJECT 89 DOCUMENT METADATA
doc_id: spectral-lohe-nystrom-duality-findings-001
version: 1.0.0
last_updated: 2026-11-28
status: verified-formal-and-exploratory-empirical
author: Michael Sharpe, Antigravity
contributors:
  - Claude Fable 5.2 (Independent 2-Round Lean 4 Adversarial Audit — PASS 0 P0 / 0 P1)
parent_docs:
  - doc_id: r3d-v3-kabsch-bioisostere-findings-001
    relationship: extends
related_docs:
  - doc_id: coherence-lattice-convergence-ledger-001
    relationship: updates
domain: intelligence
sub_domain: spectral-oscillator-duality
keywords: nematic-lohe, nystrom, fiedler, water-filling, burg-logdet, laplacian-resolvent, heat-kernel, jordan-wielandt, lean4, bioisostere
last_sync: 2026-11-28
sync_notes: v1.0.0 — Unifies 38-theorem Lean 4 module SpectralLoheNystromDuality.lean (Fable 5.2 2-round PASS, 0 P0 / 0 P1) with exploratory 20x5 R3D v3.2 empirical validation across Cohort B (N=597, 28 targets) and Cohort A Tier 1 (N=1,011, 27 ATC-2 classes).
---

# Spectral Lohe–Nyström–Fiedler Duality & Analytical Full-Rank Cures

**Data attribution:** Data from the ChEMBL Database (https://chembl.gitbook.io/chembl-interface-documentation/about).

---

## Executive Summary

Across four independent tracks (`Paper A` Pareto collapse, `R3D v2/v3` molecular manifolds, `Bridge v2.1`, and `Gate 20A` LM initializers), fixed-$\gamma$ **Nematic Lohe** consistently exhibited a participation-ratio ceiling (`PR ≈ 28.8/192` in `R3D v3`; `PR = 4.25/256` in `Gate 20A`) and trailed closed-form **Diffusion Nyström**. Here we resolve that puzzle completely — first by **machine-checked Lean 4 proof**, and then by **zero-leakage `20 × 5` empirical validation** on both strict novel-scaffold molecular cohorts:

1. **Exact Lean 4 Unification (`Foundation/Rung0_Substrate/SpectralLoheNystromDuality.lean` — 38 registered theorems, 2 `.rooted` + 36 `.mathematics`, `0 sorry`, `38/38` `[propext, Classical.choice, Quot.sound]`, Fable 5.2 2-round adversarial audit `PASS: 0 P0, 0 P1`):**
   - **Square Completion & Spine Bridge:** Nematic Lohe (= 2nd-order InfoNCE uniformity) completes the square into an exact Frobenius projection onto the spectrahedron (`‖G − (N/γ)K‖_F²`), with two `.rooted` bridges linking directly to `SpineSU2.su2Energy`, `SpineSU2.su2Flow`, and `BridgeLohe.loheRHS`.
   - **Spectral Water-Filling & Exact Fiedler Bifurcation:** Its unique global minimizer shares the exact eigenbasis of $K = dI - \mathcal{L}$ with water-filling eigenvalues $\sigma_m^*(\gamma) = \frac{N}{\gamma}(\lambda_m - \tau(\gamma))_+$. Mode $k$ activates iff $\gamma > \gamma_{\text{crit}}(k) = \sum_{m < k}(\lambda_m - \lambda_k)$. In particular, **$\gamma_{\text{crit}}(1) = \lambda_0 - \lambda_1 = \mu_F$ (the Fiedler value)**: for $0 < \gamma \le \mu_F$, Nematic Lohe collapses strictly to rank-1 consensus, and for $\gamma \le \gamma_{\text{crit}}(k)$, $\mathrm{PR}(G^*) \le k$ regardless of ambient $D \ge k$.
   - **Exact Nematic Lohe $\equiv$ Positive-Spectral Diffusion Nyström ($t = 1/2$):** At the exact trace-matched coupling $\gamma_{\text{Nys}} = \mathrm{Tr}(K_+)$, the threshold hits $\tau = 0$ and $G_{\text{Lohe}}^*(\gamma_{\text{Nys}}) = \frac{N}{\mathrm{Tr}(K_+)} K_+$. Because $\mathrm{Tr}(K_+) = O(N)$, any fixed $O(1)$ constant $\gamma$ necessarily rank-starves as sample size $N$ grows.
   - **Schatten-$p$ Generalization & Two Strictly Full-Rank Cures:**
     - *Schatten-$p$ Generalization* ($p = 1 + \frac{1}{2t}$) recovers arbitrary-time positive-spectral Diffusion Nyström $K_+^{2t}$, **while still retaining a hard water-filling cutoff** (disclosed explicitly; not a full-rank cure).
     - *Full-Rank Cure 1 — Von Neumann Entropic Lohe* ($\frac{1}{2\beta}\mathrm{Tr}(G\log G)$) $\Longleftrightarrow$ **Graph Heat Kernel** $\propto \exp(\beta K) \propto \exp(-\beta\mathcal{L})$ (strictly positive-definite, full rank for all $\beta > 0$).
     - *Full-Rank Cure 2 — Burg Log-Det Lohe* ($-\frac{\alpha}{2}\log\det G$, sitewise oscillator force $+\frac{\alpha}{N} C^{-1} z_i$ matching $\alpha I$ or $+\alpha C^{-1} z_i$ matching $\alpha N \cdot I$ at $D = N$, with infinite logarithmic barrier against collapse) $\Longleftrightarrow$ **Exact Graph Laplacian Resolvent** $\alpha(\tau I - K)^{-1} = \alpha((\tau - d)I + \mathcal{L})^{-1}$ (strictly positive-definite, full rank for all $\alpha > 0$).
   - **Directed Bipartite Duality:** Jordan–Wielandt symmetric dilation $\mathcal{H}(M) = \begin{pmatrix} 0 & M \\ M^\top & 0 \end{pmatrix}$ maps directed singular-value geometry onto the same Hermitian spectral theory, and for unit-sphere product embeddings $e_i = \frac{1}{\sqrt{2}}(z_{L,i} \oplus z_{R,i}) \in S^{d/2-1} \times S^{d/2-1}$ proves the exact harmonic-mean PR lower bound $\frac{2}{1/\mathrm{PR}(z_L) + 1/\mathrm{PR}(z_R)} \le \mathrm{PR}(e)$ (strictly boosted whenever $G(z_L) \neq G(z_R)$).

2. **Exploratory `20 × 5` Empirical Validation (`results_r3d_v3_2_spectral_duality.json`, strictly exploratory follow-up to frozen `R3D v3.1.1`, `0.00e+00` inductive drift across all solvers, `max OOF ECFP4 < 0.40` on all `20/20` repeats):**
   - **Water-filling prediction confirmed:** On `FUSE_V3` (`D = 192`), exact water-filling predicts `WF_PR(γ=10) = 26.2` vs. empirical `PR = 28.8` (Cohort B) and `26.1` vs. `32.8` (Cohort A), while $\gamma_{\text{Nys}} = \mathrm{Tr}(K_+)$ scales linearly with train set size (`28.23` on Cohort B `n_tr ≈ 478` $\to$ `48.67` on Cohort A `n_tr ≈ 809`).
   - **Trace-matched `lohe_auto_gamma` ($\gamma = \mathrm{Tr}(K_+)$) recovers `+5.25 pp` (Cohort B) and `+5.36 pp` (Cohort A)** over fixed-$\gamma = 10$ Lohe (`p_holm42 = 0.0042` on both cohorts) and matches Diffusion Nyström ($t = 0.5$) in both `PR` (`75.8` vs. `69.8` B; `117.6` vs. `106.5` A) and Cohort A accuracy (`31.40%` vs. `31.70%`).
   - **Purely local, zero-eigendecomposition Burg Log-Det Lohe (`burg_lohe_a3`) is scale-invariant (`PR = 188.9` B / `188.4` A), strictly Lyapunov-decreasing (`ΔE = -0.299` B / `-0.251` A), and matches its exact closed-form Graph Laplacian Resolvent optimum (`tikh_resolvent`) to `0.01 pp` on Cohort B (`45.86%` vs. `45.87%`) while beating it by `+0.58 pp` on Cohort A (`33.99%` vs. `33.41%`):**
     - Beats fixed-$\gamma = 10$ Lohe by **`+9.93 pp`** on Cohort B (`p_holm42 = 0.0042`) and **`+7.95 pp`** on Cohort A (`p_holm42 = 0.0042`).
     - Beats Diffusion Nyström ($t = 0.5$) on both cohorts (`+2.84 pp` B, `CI = [+0.35, +5.22]`, nominal `p = 0.0113`; `+2.29 pp` A, `CI = [+0.48, +4.35]`, nominal `p = 0.0069`), while `tikh_resolvent` (`+2.86 pp`, `p_holm42 = 0.0042`) and `tikh_nys_t00` (`+3.38 pp`, `p_holm42 = 0.0105`) clear even `m = 42` Holm on Cohort B.
   - **3D lift over `2D_E7c` clears `m = 42` Holm across all three cured geometries on both cohorts** (`+4.65 to +5.30 pp` Cohort B; `+3.38 to +3.92 pp` Cohort A; all `p_holm42 ∈ [0.0238, 0.0279]`).
   - **Explicit statistical boundaries (zero overclaiming):** Against the strongest placebo (`FUSE_PURE_SCHUR_2D_x_SIZE_CHARGE`), `V3_FULL` achieves positive `95%` CIs on every cure and both cohorts (`+2.90 to +3.79 pp`, nominal `p = 0.0064–0.0124`) but does not clear the strict `m = 42` exploratory Holm bar (`p_holm42 = 0.16–0.20`); similarly, `burg_lohe_a3` and `tikh_resolvent` trend `+1.04 to +2.83 pp` above unembedded `rawknn` on `V3_FULL` with `95%` CIs crossing `0` (`ns`). All `R3D v3.2` empirical comparisons are explicitly exploratory follow-ups to the frozen confirmatory `R3D v3.1.1` benchmark.

---

## 1. Formal Lean 4 Architecture & Audited Boundaries

**File:** `Foundation/Rung0_Substrate/SpectralLoheNystromDuality.lean` (`5,112` lines, `38` registered theorems, `0` public lemmas, `41` private lemmas, `0 sorry`, `38/38` `[propext, Classical.choice, Quot.sound]`).  
**Audit archive:** [FABLE_AUDIT_SPECTRAL_LOHE_NYSTROM_LEAN_2026-11-28.md](../audits/FABLE_AUDIT_SPECTRAL_LOHE_NYSTROM_LEAN_2026-11-28.md) — Round 1 `FAIL (0 P0, 4 P1 prose/statement gaps, 12 P2)` $\to$ all 4 P1s + 11 P2s closed + 38th multi-mode `C₄(2, 1)` witness added $\to$ Round 2 **`PASS (0 P0, 0 P1, 4 non-blocking P2)`**.

| Family | Nodes | Root Flags | Core Formalized Results |
|---|---:|---|---|
| **1. Gram–Cov–PR Duality & Spine Bridges** | 10 | `2 .rooted`, `8 .mathematics` | `gramMatrix_posSemidef`, `participationRatio_gram_eq_nematicCov`, `unit_sphere_participationRatio_bounds`, `matrixNematicLoheEnergy_complete_square`, `nematicLoheEnergy_eq_dirichlet_and_infonce`, `nematicLohe_sitewise_directional_deriv`, **`nematicLoheEnergy_su2Energy_bridge`**, **`nematicLohe_quat_descent_eq_loheRHS_sub_nematic`** |
| **2. Spectral Water-Filling, Nyström ($t=\frac{1}{2}$) & Fiedler** | 9 | `9 .mathematics` | `spectral_waterfilling_threshold_exists_unique`, `spectral_waterfilling_global_minimizer`, `nematicLohe_eq_diffusionNystrom_half_at_trace_gamma`, `waterfilling_mode_activation_iff`, `nematicLohe_rank_saturation_ceiling`, `regular_graph_fiedler_spectrum_characterization`, `fiedler_bifurcation_threshold_and_rank1_collapse`, `fiedler_centered_subspace_breaks_collapse` |
| **3. Schatten-$p$ Generalization & Two Full-Rank Cures** | 8 | `8 .mathematics` | `schatten_p_lohe_global_minimizer`, `schatten_p_lohe_eq_diffusionNystrom_t` (retains hard cutoff), `entropicLohe_eq_graphHeatKernel_full_rank`, `entropicLohe_heatKernel_matrix_posDef_and_no_collapse`, `burg_resolvent_threshold_exists_unique`, `burgLogDetLohe_eq_laplacianResolvent_full_rank`, `burg_logDet_sitewise_directional_deriv` (incl. `D = N` `det G = N^N det C` bridge) |
| **4. Directed Bipartite Jordan–Wielandt Duality** | 6 | `6 .mathematics` | `jordanWielandt_isHermitian`, `jordanWielandt_eigenpair_iff_svd`, `jordanWielandt_sq_eq_blockDiag`, `jordanWielandt_loheHamiltonian_eq_two_directed_coupling`, `bipartite_productSphere_norm_and_inner`, `bipartite_productSphere_frobSq_identity` (incl. unit-sphere harmonic-mean PR lower bound & equality iff `G_L = G_R`) |
| **5. Concrete Finite-Matrix Non-Vacuity Witnesses** | 5 | `5 .mathematics` | `witness_K2_simpleFiedler_and_connected`, `witness_K2_waterfilling_phase_transition`, `witness_K2_cures_strict_full_rank`, `witness_directed_shift_jordanWielandt_and_productSphere`, `witness_C4_alternating_higher_modes` (`C₄(2, 1)`, `μ_F = 2`, `γ_crit(2) = 6`, `γ = 4` active rank `2`, `PR = 8/5`) |

**Formal Hard Boundaries (Explicitly Preserved from Fable 5.2 Audit):**
- *Spectrahedron vs. Elliptope:* Families 2–3 solve the exact spectrahedron relaxation $\{G \succeq 0 : \mathrm{Tr}(G) = N\}$ rather than the unit-diagonal elliptope $\{G \succeq 0 : G_{ii} = 1\}$; the unit-sphere empirical solvers project rows onto $S^{D-1}$, which explains why empirical `PR` tracks water-filling `WF_PR` closely (`28.8` vs. `26.2`) without exact numerical equality on irregular molecular graphs.
- *Schatten-$p$ is a generalization, not a full-rank cure:* Although $p = 1 + \frac{1}{2t}$ recovers arbitrary-$t$ positive-spectral Diffusion Nyström, it still hard-clips modes with $\lambda_m \le \tau$. Only Von Neumann Entropic Lohe (Heat Kernel) and Burg Log-Det Lohe (Laplacian Resolvent) enforce strictly positive eigenvalues on all modes.
- *Burg Log-Det normalization & $D = N$ split:* `burgLogDetLohe_eq_laplacianResolvent_full_rank` optimizes $-\frac{\alpha}{2}\log\det G$ on the $N$-dimensional positive spectrum, whereas the sitewise covariance barrier $-\frac{\alpha}{2}\log\det C$ has force $+\frac{\alpha}{N} C^{-1} z_i$ (or $+\alpha C^{-1} z_i$ for the trace-scaled $-\frac{\alpha N}{2}\log\det C$), coinciding via $\det G = N^N \det C$ at $D = N$; in practical $D < N$ embeddings (`D = 192 < n_tr`), `solve_burg_logdet_lohe` applies the well-conditioned ridge $(C + \varepsilon I_D)^{-1}$ with $\varepsilon = 0.2/D$.

---

## 2. Full `20 × 5` Exploratory Empirical Validation (`R3D v3.2`)

**Script:** [bench_spectral_duality_v3_2.py](../experiments/r3d_v3_kabsch_bioisostere/bench_spectral_duality_v3_2.py)  
**Raw results:** [results_r3d_v3_2_spectral_duality.json](results_r3d_v3_2_spectral_duality.json)  
**Protocol:** Identical `20 × 5` distinct `StratifiedGroupKFold` splits to frozen `R3D v3.1.1` (`max OOF ECFP4 < 0.40` asserted on all `20/20` repeats; `100` folds per cohort; $D = 192$, `diag = 0.0`, `knn_k = 25`), two-level cluster-paired inference (`10,000` bootstrap resamples & separate-RNG `10,000` donor-cluster sign-flip permutations; unified exploratory Holm-Bonferroni `m = 42`).  
**Inductive isolation CI Gate (`T_iso_duality`):** **PASS** on both cohorts (`tr_drift = 0.00e+00`, `other_te_drift = 0.00e+00` bit-for-bit across all solvers; `nys_t05` matches `bv4.inductive_nystrom_sym_loo` to `< 1e-6`).

### 2.1 Balanced Accuracy Across All 8 Solvers & Matched Placebos (`20 × 5` Mean)

#### Cohort B — Expanded ChEMBL `SINGLE PROTEIN` Bioisosteres (`N = 597`, `28` targets, `287` clusters, chance `3.57%`)

| Solver | `2D_E7c` | `P2CAL` (2D placebo) | `SZ+Q` (best placebo) | `RAND` | `R3D_v3_PSD` | `R3D_v3_full` | `V3_PSD` (`2D⊙3D`) | `V3_FULL` (`2D⊙3D`) | `V3 − 2D` | `V3 − SZ+Q` | `PR(V3)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `rawknn` | 40.60% | 37.10% | 41.23% | 39.00% | 28.18% | 29.42% | 42.52% | 43.05% | +2.44 pp | +1.82 pp | — |
| `lohe_g10` (fixed $\gamma=10$) | 32.72% | 28.33% | 32.90% | 33.04% | 22.82% | 26.64% | 34.71% | 35.93% | +3.21 pp | +3.03 pp | 28.8 |
| `lohe_auto_gamma` ($\gamma=\mathrm{Tr}(K_+)$) | 37.83% | 31.36% | 38.68% | 37.43% | 26.09% | 29.03% | 40.10% | 41.18% | +3.35 pp | +2.50 pp | 75.8 |
| `nys_t05` (`R3D v3` baseline) | 38.72% | 33.58% | 39.65% | 38.07% | 26.62% | 29.12% | 41.81% | 43.02% | +4.30 pp | +3.37 pp | 69.8 |
| `tikh_heat_b2` (Heat Kernel $\beta=2$) | 39.24% | 34.02% | 39.86% | 38.70% | 27.71% | 29.24% | 42.13% | 43.29% | +4.05 pp | +3.43 pp | 70.7 |
| **`burg_lohe_a3` (Burg Log-Det Lohe)** | **41.21%** | 37.01% | 42.78% | 40.73% | 28.38% | 30.00% | **44.77%** | **45.86%** | **+4.65 pp** | +3.08 pp | **188.9** |
| **`tikh_resolvent` (Exact Resolvent)** | 40.58% | 35.99% | 42.09% | 40.22% | **29.11%** | **30.48%** | **44.62%** | **45.87%** | **+5.29 pp** | +3.79 pp | 106.6 |
| **`tikh_nys_t00` (Whitened $t=0$)** | 41.10% | 36.75% | 42.79% | 40.82% | 29.10% | 30.38% | **45.34%** | **46.40%** | **+5.30 pp** | +3.62 pp | 120.3 |

#### Cohort A Tier 1 — WHO ATC-2 (`N = 1,011`, `27` classes, `469` clusters, chance `3.70%`)

| Solver | `2D_E7c` | `P2CAL` (2D placebo) | `SZ+Q` (best placebo) | `RAND` | `R3D_v3_PSD` | `R3D_v3_full` | `V3_PSD` (`2D⊙3D`) | `V3_FULL` (`2D⊙3D`) | `V3 − 2D` | `V3 − SZ+Q` | `PR(V3)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `rawknn` | 28.87% | 29.62% | 28.76% | 27.43% | 23.11% | 24.32% | 31.89% | 32.37% | +3.50 pp | +3.61 pp | — |
| `lohe_g10` (fixed $\gamma=10$) | 23.95% | 24.90% | 23.42% | 24.46% | 21.79% | 22.18% | 25.67% | 26.04% | +2.09 pp | +2.62 pp | 32.8 |
| `lohe_auto_gamma` ($\gamma=\mathrm{Tr}(K_+)$) | 28.40% | 27.18% | 28.09% | 28.12% | 24.19% | 24.48% | 30.97% | 31.40% | +2.99 pp | +3.31 pp | 117.6 |
| `nys_t05` (`R3D v3` baseline) | 29.00% | 27.62% | 28.46% | 27.94% | 24.21% | 24.42% | 31.47% | 31.70% | +2.69 pp | +3.24 pp | 106.5 |
| `tikh_heat_b2` (Heat Kernel $\beta=2$) | 28.77% | 27.50% | 28.53% | 27.90% | 24.19% | 24.39% | 31.61% | 31.78% | +3.01 pp | +3.25 pp | 101.1 |
| **`burg_lohe_a3` (Burg Log-Det Lohe)** | 30.07% | 28.53% | 31.00% | 29.32% | **25.09%** | **26.21%** | **33.28%** | **33.99%** | **+3.92 pp** | +2.98 pp | **188.4** |
| **`tikh_resolvent` (Exact Resolvent)** | 30.02% | 28.38% | 30.50% | 29.31% | 24.64% | 25.48% | **33.14%** | **33.41%** | **+3.39 pp** | +2.90 pp | 144.3 |
| **`tikh_nys_t00` (Whitened $t=0$)** | **30.38%** | 28.64% | 30.89% | 29.51% | 24.80% | 25.86% | **33.38%** | **34.02%** | **+3.64 pp** | +3.13 pp | 161.9 |

### 2.2 Spectral Water-Filling Theory vs. Empirical Diagnostics (`FUSE_V3`)

| Cohort | Mean `fiedler_gap` $\mu_F$ | Mean $\gamma_{\text{Nys}} = \mathrm{Tr}(K_+)$ | Predicted `WF_PR(10)` | Empirical `PR(lohe_g10)` | `PR(auto_γ)` | `PR(nys_t05)` | `PR(burg_a3)` | Mean `ΔE(burg_a3)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Cohort B (`n_tr ≈ 478`) | 0.0370 | **28.23** | 26.2 | 28.8 | 75.8 | 69.8 | **188.9** | `-0.2987` |
| Cohort A (`n_tr ≈ 809`) | 0.0377 | **48.67** | 26.1 | 32.8 | 117.6 | 106.5 | **188.4** | `-0.2511` |

### 2.3 Key Exploratory Contrasts (`m = 42` Unified Holm-Bonferroni)

| Contrast | Cohort | Arm A vs. Arm B | Δ (pp) | 95% CI (pp) | 1-sided `p` | `p_holm42` | Status |
|---|---|---|---:|---|---:|---:|---|
| `auto_gamma > lohe_g10` on `V3` | Cohort B | 41.18% vs 35.93% | +5.25 | `[+2.76, +8.12]` | 0.000100 | **0.0042** | **SIG** |
| `auto_gamma > lohe_g10` on `V3` | Cohort A | 31.40% vs 26.04% | +5.36 | `[+3.44, +7.51]` | 0.000100 | **0.0042** | **SIG** |
| `burg_a3 > lohe_g10` on `V3` | Cohort B | 45.86% vs 35.93% | +9.93 | `[+5.87, +13.95]` | 0.000100 | **0.0042** | **SIG** |
| `burg_a3 > lohe_g10` on `V3` | Cohort A | 33.99% vs 26.04% | +7.95 | `[+4.75, +11.42]` | 0.000100 | **0.0042** | **SIG** |
| `tikh_res > lohe_g10` on `V3` | Cohort B | 45.87% vs 35.93% | +9.95 | `[+6.69, +13.50]` | 0.000100 | **0.0042** | **SIG** |
| `tikh_res > lohe_g10` on `V3` | Cohort A | 33.41% vs 26.04% | +7.36 | `[+4.55, +10.51]` | 0.000100 | **0.0042** | **SIG** |
| `tikh_res > nys_t05` on `V3` | Cohort B | 45.87% vs 43.02% | +2.86 | `[+1.33, +4.39]` | 0.000100 | **0.0042** | **SIG** |
| `tikh_nys00 > nys_t05` on `V3` | Cohort B | 46.40% vs 43.02% | +3.38 | `[+1.46, +5.37]` | 0.000300 | **0.0105** | **SIG** |
| `burg_a3 > nys_t05` on `V3` | Cohort B | 45.86% vs 43.02% | +2.84 | `[+0.35, +5.22]` | 0.011299 | 0.2034 | ns (nom. `p=0.011`) |
| `burg_a3 > nys_t05` on `V3` | Cohort A | 33.99% vs 31.70% | +2.29 | `[+0.48, +4.35]` | 0.006899 | 0.1656 | ns (nom. `p=0.007`) |
| `burg_a3`: `V3_full > 2D` | Cohort B | 45.86% vs 41.21% | +4.65 | `[+1.84, +7.54]` | 0.000800 | **0.0264** | **SIG** |
| `burg_a3`: `V3_full > 2D` | Cohort A | 33.99% vs 30.07% | +3.92 | `[+1.60, +6.42]` | 0.000700 | **0.0238** | **SIG** |
| `tikh_res`: `V3_full > 2D` | Cohort B | 45.87% vs 40.58% | +5.29 | `[+2.14, +8.44]` | 0.000800 | **0.0264** | **SIG** |
| `tikh_res`: `V3_full > 2D` | Cohort A | 33.41% vs 30.02% | +3.38 | `[+1.23, +5.63]` | 0.000900 | **0.0279** | **SIG** |
| `tikh_nys00`: `V3_full > 2D` | Cohort B | 46.40% vs 41.10% | +5.30 | `[+2.14, +8.41]` | 0.000900 | **0.0279** | **SIG** |
| `tikh_nys00`: `V3_full > 2D` | Cohort A | 34.02% vs 30.38% | +3.64 | `[+1.44, +5.77]` | 0.000900 | **0.0279** | **SIG** |
| `burg_a3`: `V3_full > best placebo` (`SZ+Q`) | Cohort B | 45.86% vs 42.78% | +3.08 | `[+0.30, +5.99]` | 0.007799 | 0.1716 | ns (nom. `p=0.008`) |
| `tikh_res`: `V3_full > best placebo` (`SZ+Q`) | Cohort B | 45.87% vs 42.09% | +3.79 | `[+0.71, +6.83]` | 0.006399 | 0.1600 | ns (nom. `p=0.006`) |
| `burg_a3`: `V3_full > best placebo` (`SZ+Q`) | Cohort A | 33.99% vs 31.00% | +2.98 | `[+0.52, +5.88]` | 0.008099 | 0.1716 | ns (nom. `p=0.008`) |
| `burg_a3 > rawknn` on `V3` | Cohort B | 45.86% vs 43.05% | +2.81 | `[-0.84, +6.65]` | 0.081692 | 0.4326 | ns |

---

## 3. Packaged Reusable Primitives (`platonic-manifolds` `zero_nn` `v0.2.0`)

All analytical cures and the directed product-sphere manifold are packaged in `zero_nn/burg_resolvent.py` with `8/8` passing CPU invariant tests (`tests/test_zero_nn_invariants.py`), verifying:
1. Exact `K₂` Fiedler transition (`μ_F = 2`) and alternating `C₄(2, 1)` active rank (`2`) & `PR = 8/5`.
2. Strict Burg Log-Det Lohe Lyapunov descent (`ΔE < 0`), full-rank anti-collapse, and bit-for-bit `0.0` anchor & inter-query drift (`insert_online_burg_lohe`).
3. Closed-form floor-free Tikhonov Resolvent & Heat Kernel zero anchor drift (`solve_tikhonov_resolvent`, `solve_tikhonov_heat_kernel`).
4. Jordan–Wielandt directed bipartite product sphere (`solve_directed_bipartite_product_sphere`) unit-sphere norms (`< 1e-14`) and exact Lean 4 harmonic-mean PR boost.
