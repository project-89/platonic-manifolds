---
# PROJECT 89 DOCUMENT METADATA
doc_id: findings-coherence-capital-lohe-2026-11-29
version: 1.1.1
last_updated: 2026-11-29
status: active
author: Antigravity
contributors: []

# DOCUMENT RELATIONSHIPS
parent_docs:
  - doc_id: findings-overnight-spectral-dynamics-2026-11-29
    relationship: extends
child_docs: []
related_docs:
  - doc_id: findings-spectral-lohe-nystrom-duality
    relationship: complements

# CONTENT CLASSIFICATION
domain: intelligence
sub_domain: coherence-lattice
keywords: coherence-capital, nematic-lohe, zero-gamma, scale-invariance, platonic-manifolds, r3d, pure-physics

# SYNCHRONIZATION
last_sync: 2026-11-29
sync_notes: v1.1.1 prose accuracy polish following Round-2 PASS (0 P0, 0 P1): fixed Cohort B n_pos note (P2-1), clarified Tr(K_+) vs non-trivial gamma_Nys (P2-2), and fixed 3 minor text slips (P2-6); zero code/JSON changes
---

# Pure-Physics Coherence Capital Solver ($C_p(Z) = I_\phi(Z)\cdot \mathrm{PR}(Z)^p$): Zero-$\gamma$, Eigendecomposition-Free Nematic Lohe

> **Core Philosophy:** *No AI, No Neural Networks, All Physics / Math / Geometry.* Every embedding in this study is an analytical or variational equilibrium of a physical coupling operator $K$ on the unit hypersphere $(S^{D-1})^N$ — discovering natural relational geometry with zero neural weights, zero gradient backpropagation through parameters, and (for Coherence Capital) zero eigendecompositions and zero coupling-strength ($\gamma$) hyperparameter.

## 1. Executive Summary & Analytically Derived Identities

We instantiate `Foundation/Rung0_Substrate/Capital.lean`'s abstract product definition `capital (Iφ ρ : ℝ) := Iφ * ρ` with the concrete spectral richness choice $\rho := \mathrm{PR}(Z)$ (a modeling choice not made in `Capital.lean`, which keeps $\rho$ abstract over $\mathbb{R}$ and explicitly notes that the capital ascent law is not proved there):
$$C_p(Z) \;=\; I_\phi(Z) \cdot \mathrm{PR}(Z)^p, \qquad I_\phi(Z) = \langle K, Z Z^\top \rangle, \qquad \mathrm{PR}(Z) = \frac{N^2}{\|Z^\top Z\|_F^2}.$$
The solver family has **zero coupling-strength parameter** (no $\gamma$, no eigendecomposition) and a **single richness exponent $p \ge 0$ with two canonical values**: $p = 0.5$ (the trace-only spectrahedron Cauchy–Schwarz relaxation point) and $p = 1.0$ (the unweighted product $C_1(Z) = I_\phi(Z) \cdot \mathrm{PR}(Z)$). Once $p$ is fixed to either canonical value, the objective has no remaining hyperparameters.

Taking the exact Euclidean log-capital gradient yields self-tuning, scale-invariant Nematic Lohe oscillator dynamics:
$$\nabla_Z \log C_p(Z) \;=\; \frac{2}{I_\phi(Z)}\!\left(K Z - \frac{\gamma_{\text{auto}}(Z)}{N} Z (Z^\top Z)\right), \qquad \gamma_{\text{auto}}(Z) \;=\; \frac{2 p N I_\phi(Z)}{\|Z^\top Z\|_F^2}.$$

The following three properties are **analytically derived paper identities verified numerically in our test suite** (they are **not** Lean 4 kernel theorems):

1. **Spectrahedron Relaxation Bound at $p = \tfrac{1}{2}$ (Cauchy–Schwarz):** On the trace-only spectrahedron relaxation $\{G \succeq 0,\, \mathrm{Tr}(G) = N\}$ with $K = K_+ - K_-$,
   $$C_{1/2}(G) \;=\; N \frac{\langle K, G \rangle}{\|G\|_F} \;\le\; N \frac{\langle K_+, G \rangle}{\|G\|_F} \;\le\; N \|K_+\|_F,$$
   with unique relaxation maximizer $G^\star = \frac{N}{\mathrm{Tr}(K_+)} K_+$ (Diffusion Nyström $t = \tfrac{1}{2}$) and $\gamma_{\text{auto}}(G^\star) = \mathrm{Tr}(K_+)$. The unit-sphere rank-$\le D$ solver operates under additional unit-row and rank constraints, so it **approaches** this relaxation bound without eigendecomposition (achieving $\gamma_{\text{self}} / \mathrm{Tr}(K_+)$ between `0.734` and `1.003` against the full positive trace $\mathrm{Tr}(K_+)$, and `0.750` to `1.095` against the non-trivial trace $\gamma_{\text{Nys}} = \mathrm{Tr}(K_+) - 1$ reported by `water_filling_diagnostics` after dropping the $\lambda_0 = 1$ stationary mode).
2. **Exact Virial Identity and Spectrahedron $\tau^\star(p)$ KKT Equation:** By the definition of $\gamma_{\text{auto}}(Z)$, for **every** unit-sphere configuration $Z \in (S^{D-1})^N$, summing the frozen-bath local site energies $E_{\text{loc}}(z_i) = -\langle (KZ)_i, z_i \rangle + \frac{\gamma_{\text{auto}}}{2N} z_i^\top (Z^\top Z) z_i$ satisfies the exact identity
   $$\sum_{i=1}^N E_{\text{loc}}(z_i) \;=\; (p - 1)\, I_\phi(Z),$$
   which vanishes identically at $p = 1.0$ (exact 1:1 balance between attractive phase-alignment energy and repulsive structural energy). On the trace-only spectrahedron relaxation, KKT stationarity $G^\star \propto (K - \tau^\star I)_+$ obeys
   $$\frac{1}{2p} - 1 \;=\; \tau^\star \frac{\sum_{\lambda_i > \tau^\star}(\lambda_i - \tau^\star)}{\sum_{\lambda_i > \tau^\star}(\lambda_i - \tau^\star)^2},$$
   yielding $\tau^\star > 0$ for $p < \tfrac{1}{2}$ (low-rank positive water-filling), $\tau^\star = 0$ for $p = \tfrac{1}{2}$ (exact $K_+$ support), and $\tau^\star < 0$ for $p > \tfrac{1}{2}$ (shifting all eigenvalues upward by $|\tau^\star|$, which whitens positive modes and can also activate negative eigenmodes when $D > n_{\text{pos}}(K)$).
3. **Exact $K \mapsto c K$ Scale Invariance & Certified `CapitalLegal` Monotonicity:** Under any positive rescaling $K \mapsto c K$ ($c > 0$), $C_p(c K, Z) = c\,C_p(K, Z)$ is homogeneous of degree 1. Overflow/underflow-safe Frobenius non-dimensionalization $K_{\text{unit}} = K / \|K\|_F$ combined with backtracking retraction gated by `CertifiedCoherenceGrowth.legalityGate` ($C_p(Z_{\text{cand}}) \ge C_p(Z)$) guarantees a monotone capital trace ($C_0 \le C_1 \le \dots \le C_T$) and machine-precision scale invariance. Frozen-bath online query insertion (`insert_online_coherence_capital`) uses a structural analogy to `Growth.lean`'s `localSpawnEnergy_ge` (which proves attractive-only consensus descent on $S^1$, extended here to $S^{D-1}$ with frozen nematic repulsion) to guarantee exact `0.0` anchor and inter-query drift.

### Headline Verified Results

- **Unit & Invariant Suite (`pytest`):** **21/21 tests PASS** (`11` in `tests/test_coherence_capital.py` in `~1.1 s` call time + `10` in `tests/test_zero_nn_invariants.py`), verifying monotone `CapitalLegal` ascent (both internal trace and external step-budget recomputation), `< 1e-11` scale invariance across $c \in \{10^{-4}, 1.0, 10^4\}$ plus extreme scales $c \in \{10^{-170}, 10^{160}\}$, `< 1e-8` ambient Euclidean & spherical-tangent finite-difference gradients for BOTH `C_p` and `log C_Burg`, the $p = \tfrac{1}{2}$ Cauchy–Schwarz relaxation bound (2,000 feasible PSD checks), the Virial identity, the $\tau^\star(p)$ KKT equation, bit-for-bit `0.0` anchor & inter-query drift, isolated zero-row safety (including under `center_K=True`), Fiedler collapse escape on $K_2$ / $C_4$, input guards, and zero local path leaks in `platonic-manifolds/`.
- **Part 1 — 5 Real 7B–9B LLMs (`n_tr=900, val=241, test=388`, `C=92` test object clusters, exact Pillar-1 `symLOO` protocol):**
  - Strictly selected on `val_241`: **`coherence_capital_p=0.5`** (`val_241` Top-10 = **`77.76%`**, highest on `val_241`), self-converging to $\gamma_{\text{self}} = 44.86$ vs exact `eigh` $\gamma_{\text{Nys}} = \mathrm{Tr}(K_+) = 45.39$ (ratio `0.9883`, `0 eigh`). On `test_388`, it reaches **`68.87%` Top-10** (`68.54 ± 0.21%` across 5 seeds; `59.94%` combined-629), beating fixed-$\gamma = 10$ Nematic Lohe (`58.76%`) by **`+10.10 pp`** (`95% CI [+6.96, +14.26]`, `p_2s = 0.0001`, `p_holm = 0.0010` [MC floor upper bound]) and matching `nystrom_t=0.5` (`68.14%`; seed-42 `Δ = +0.72 pp`, `p_2s = 0.4925`; 5-seed mean `Δ = +0.39 pp`, `p_2s = 0.5673`) and `nematic_lohe_auto_g=45.4` (`68.66%`; `Δ = +0.21 pp`, `p_2s = 0.6723`).
  - Canonical **`coherence_capital_p=1.0`** ($C_1 = I_\phi \cdot \mathrm{PR}$) reaches **`68.25%` test Top-10** under `symLOO` (`68.26 ± 0.36%` across 5 seeds; matching `nystrom_t=0.5` `68.14%`, 5-seed `Δ = +0.11 pp`, `p_2s = 0.8488`, and beating `nematic_lohe_g=10` by **`+9.48 pp`**, `p_holm = 0.0010`). Under the matched `anchor_eq` readout (comparing `anchor_eq` strictly against matched `nystrom_t=0.5__anchor_eq` at `68.35%`), `coherence_capital_p=1.0__anchor_eq` reaches **`69.64%`** (`69.26 ± 0.21%` across 5 seeds; `60.57%` combined-629): seed-42 `Δ = +1.29 pp` (`CI [-0.04, +3.10]`, `p_2s = 0.0818`, `p_holm = 0.4908`, ns) and 5-seed mean `Δ = +0.91 pp` (`CI [-0.39, +2.66]`, `p_2s = 0.1967`, `p_holm = 0.7867`, ns).
- **Part 2 — $10^6\times$ Scale-Invariance & $4.5\times$ Graph-Size Scaling (`N = 200, 450, 900`):**
  - Across $c \in \{10^{-3}, 1.0, 10^3\}$ on the real 5-LLM graph, fixed-$\gamma = 10$ Nematic Lohe collapses to **`5.52%`** and fixed-$\gamma = 45.4$ Nematic Lohe collapses to **`4.74%`** (`PR = 3.16`), whereas `coherence_capital_p=0.5` (`max|ΔZ| = 9.59e-13`) and `coherence_capital_p=1.0` (`max|ΔZ| = 6.99e-15`) maintain **`0.00 pp`** retrieval drift across all 6 orders of magnitude (deterministic numerical invariance vs fixed-$\gamma$, fixed-step Lohe; exact-arithmetic Nyström is also scale-invariant and $\mathrm{Tr}(K_+)$ rescales linearly via `eigh`).
  - Across $N \in \{200, 450, 900\}$ (`dim = 128`), `nematic_lohe_g=10` starts best at `N = 200` (`17.42%`, where fixed $\gamma = 10$ happens to sit right beside $\gamma_{\text{Nys}}(200) = 10.82$), then rank-saturates (`PR ≈ 38.5–42.0`) as $N$ grows, falling `-8.71 pp` behind `coherence_capital_p=1.0` (`67.11%`) at `N = 900`. At `N = 200, dim = 128` (`n_pos = 78 < dim = 128`), `p = 1.0` exhibits an over-whitening failure (`11.08%`) analyzed in Section 6.2.
- **Part 3 — Cross-Domain Evaluation on R3D v3.2 Cohort B (`2D_E7c`, `N=597`, `28` ChEMBL SINGLE PROTEIN targets, `287` scaffold clusters, `20 × 5 = 100` strict novel-scaffold folds, `max OOF ECFP4 < 0.40`):**
  - **5-LLM `val_241`-selected transfer (`p = 0.5`):** Self-discovers $\bar\gamma_{\text{self}} = 28.63$ vs exact $\bar\gamma_{\text{Nys}} = 27.58$ (ratio `1.0381`, `0 eigh`, `100/100` folds `monotone_legal = True`) and matches `lohe_auto_gamma` (`37.98% ± 1.19%` vs `37.83% ± 1.24%`, `Δ = +0.15 pp`, `p_holm = 1.0000`), beating `lohe_g10` by **`+5.27 pp`** (`p_holm = 0.0011`) while ranking 7th of 9 and trailing `nys_t05` slightly (`-0.74 pp`, `p_2s = 0.0106`, `p_holm = 0.0742`).
  - **Canonical product point (`p = 1.0`, $C_1 = I_\phi \cdot \mathrm{PR}$, not selected by 5-LLM `val_241`):** Achieves **`41.32% ± 1.77%` balanced accuracy (`39.91%` macro-F1)** (`100/100` folds `monotone_legal = True`, `0 eigh`):
    - Statistically outperforms `lohe_g10` (`32.72%`, **`+8.60 pp`**, `p_holm = 0.0011`), `lohe_auto_gamma` (`37.83%`, **`+3.49 pp`**, `p_holm = 0.0018`), and `nys_t05` (`38.72%`, **`+2.60 pp`**, `p_holm = 0.0120`) across Holm `m = 11`.
    - Statistically tied with the top spectral and log-det baselines: `burg_lohe_a3` (`41.21%`, higher macro-F1 `40.02%`; `Δ = +0.11 pp`, `p_holm = 1.0000`), `tikh_nys_t00` (`41.10%`, `Δ = +0.22 pp`, `p_holm = 1.0000`), `rawknn` (`40.60%`, `Δ = +0.72 pp`, `p_holm = 1.0000`), and `tikh_resolvent` (`40.58%`, `Δ = +0.74 pp`, `p_holm = 0.7464`) — without eigendecomposition, matrix inversion, or $\gamma / \alpha / \varepsilon$ tuning.

---

## 2. Provenance, Controls & Inductive Isolation Gates

- **Solver module:** `platonic-manifolds/zero_nn/coherence_capital.py` (SHA-256: `dd15d2912373c69fba4b0680b5e37c26e37a516caba0fd6a0dc0b87af0f1ab80`)
- **Benchmark driver:** `experiments/zero_nn_e7_frontier/bench_coherence_capital_lohe_5llm.py` (SHA-256: `fd719e0590e80937fd514106535f90d9448bc3060176326e2f6a8fda0db4ea4c`)
- **Raw results artifact:** `experiments/zero_nn_e7_frontier/results_coherence_capital_lohe_5llm.json` (`version = coherence_capital_lohe_5llm_1.1.0`, `978.1 s` total elapsed under concurrent CPU load)
- **World-graph hashes (5-LLM):** `kt_tt_sha256 = 4c84666092c872fe82d6c36bdc80da2819073025efd1dd545a6e704b0712d052`, `kt_at_sha256 = 86b948d5888334833c5d85516a8124d863480ea42bc4938bb86ef326754246eb`.
- **Runtime determinism:** Single-thread pinned BLAS (`OMP/OPENBLAS/MKL/VECLIB/NUMEXPR = 1`), deterministic NumPy generators, sorted vocabulary/feature/regex/cluster ordering (`build_train_only_blocks_sym_loo_sorted` and `_compile_ban_regex_deterministic`), verified bit-for-bit identical `Kt_tt` and `Kt_at` across `PYTHONHASHSEED = 0`, `12345`, and `99999`. Zero local machine paths in `coherence_capital.py`, `test_coherence_capital.py`, or `bench_coherence_capital_lohe_5llm.py`.
- **Data attribution (Part 3):** Data from the ChEMBL Database (<https://chembl.gitbook.io/chembl-interface-documentation/about>).
- **Gate 0A — Exact Bit-for-Bit Inductive Isolation (`tr_drift == 0.0`, `other_te_drift == 0.0`):** PASSED across all 11 tested 5-LLM solver arms (`coherence_capital_p=0.5/1.0` in both `symLOO` and `anchor_eq`, `coherence_capital_burg`, `nystrom_t=0.5` in both `symLOO` and `anchor_eq`, `nematic_lohe`, `burg_lohe`, `tikh_resolvent`, `tikh_heat_kernel`) AND both `coherence_capital_p=0.5/1.0` arms on R3D Cohort B repeat 0 fold 0. Perturbing a single test row changed that row (`pert_te0_diff` in `[0.00853, 0.49847]`) while leaving every training anchor and every other test row unchanged at **`0.0`**.
- **Gate 0B — Exact Evaluator Equivalence:** The cached-target-SVD 5-LLM Procrustes evaluator matched `bench_pareto_burg_resolvent_directed_5llm.eval_5llms_split` with **`0.0`** metric discrepancy and `< 1e-13` per-item vector difference on `nystrom_t=0.5`, and `inductive_nystrom_with_anchors` matched `bv4.inductive_nystrom_sym_loo` with `0.0` max absolute difference.
- **Gate 0C — Asserted Exact R3D v3.2 Baseline Reproduction:** Asserted in code against `results_r3d_v3_2_spectral_duality.json` across all 7 shared Cohort B `2D_E7c` baselines (`rawknn = 0.40603`, `lohe_g10 = 0.32717`, `lohe_auto_gamma = 0.37833`, `burg_lohe_a3 = 0.41207`, `nys_t05 = 0.38722`, `tikh_resolvent = 0.40579`, `tikh_nys_t00 = 0.41103`): **`max_abs_bal_acc_diff = 0.0`**.

---

## 3. Part 1: 5-LLM World Graph Comparison (`n_tr=900, val=241, test=388, C=92`)

All five real 7B–9B LLMs (`llama3_8b`, `qwen25_7b`, `gemma2_9b`, `mistral_7b`, `falcon3_7b`) are evaluated on the fail-closed Wikipedia + Wikidata world graph (sorted vocabulary for `PYTHONHASHSEED` invariance; `D = 256`, Procrustes `D_proj = 192`, `gamma_Nys = 45.3887`, `gamma_nys_top_dim = 44.2491`, `n_pos = 336`, Fiedler gap `0.1203`).

### 3.1 Primary Apples-to-Apples Table (`symLOO` Readout for Every Solver)

| Solver | `eigh` | $\gamma_{\text{eff}}$ | `PR_train` | `val_241` Top-10 | `test_388` Top-1 | `test_388` Top-10 | `comb_629` Top-10 | Legal | Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `nystrom_t=0.5` (Pillar-1 baseline) | 1 | — | 146.56 | 76.85% | 23.56% | 68.14% | 59.27% | — | 0.35 |
| `nematic_lohe_g=10` (rank-saturated) | 0 | 10.00 | 38.49 | 69.63% | 13.71% | 58.76% | 48.55% | — | 8.23 |
| `nematic_lohe_auto_g=45.4` (Pillar-1 winner) | 1 | 45.39 | 146.28 | 77.43% | 23.45% | 68.66% | **60.13%** | — | 8.05 |
| `tikh_resolvent_d=1.0` | 1 | — | 193.86 | 76.76% | 23.45% | 67.16% | 59.68% | — | 0.34 |
| `tikh_heat_kernel_b=2.0` | 1 | — | 153.49 | 77.01% | 22.99% | 67.63% | 59.46% | — | 0.34 |
| `burg_logdet_lohe_a=2.0` | 0 | — | 214.44 | 75.85% | 23.61% | 66.49% | 58.63% | — | 10.99 |
| `coherence_capital_p=0.25` | 0 | 5.41 | 19.44 | 61.24% | 8.14% | 48.25% | 37.33% | **True** | 9.43 |
| **`coherence_capital_p=0.5` (`val`-selected)** | **0** | **44.86** | **144.75** | **77.76%** | 23.30% | **68.87%** | 59.94% | **True** | 6.83 |
| `coherence_capital_p=0.75` | 0 | 75.84 | 184.13 | 76.85% | **23.92%** | 68.66% | 59.62% | **True** | 5.66 |
| **`coherence_capital_p=1.0` ($C_1 = I_\phi \cdot \mathrm{PR}$)** | **0** | **102.45** | **197.75** | 77.18% | 23.66% | **68.25%** | 59.68% | **True** | 5.00 |
| `coherence_capital_p=1.5` | 0 | 151.58 | 207.88 | 77.10% | 23.20% | 67.32% | 59.78% | **True** | 4.67 |
| `coherence_capital_burg_b1_a1` | 0 | — | 97.27 | 72.45% | 18.66% | 62.22% | 53.99% | **True** | 4.34 |

- **Monotone `CapitalLegal` Ascent Logs (all `400` accepted steps, `0` warm-in steps, `monotone_legal = True` on every run):**
  - `p = 0.25`: $C_0 = 0.3298 \to C_{400} = 1126.28$ (`3415.2×` gain, `137` rejected probes, `final_rel_grad = 0.00145`)
  - `p = 0.50`: $C_0 = 1.2399 \to C_{400} = 3271.70$ (`2638.7×` gain, `139` rejected probes, `final_rel_grad = 0.00168`, `gamma_self / gamma_Nys = 0.9883`)
  - `p = 0.75`: $C_0 = 4.6615 \to C_{400} = 12031.01$ (`2580.9×` gain, `137` rejected probes, `final_rel_grad = 0.00617`)
  - `p = 1.00`: $C_0 = 17.5256 \to C_{400} = 46104.19$ (`2630.7×` gain, `137` rejected probes, `final_rel_grad = 0.00724`)
  - `p = 1.50`: $C_0 = 247.723 \to C_{400} = 704489.58$ (`2843.9×` gain, `137` rejected probes, `final_rel_grad = 0.00890`)

### 3.2 Matched `anchor_eq` Readout Ablation (Strictly `anchor_eq` vs `anchor_eq`)

Every arm below uses exact in-sample training anchor coordinates (`U_tr * lam^0.5` for Nyström, converged `Z_anchors` for iterative baths) on `[:n_tr]` and identical out-of-sample rows on `[n_tr:]` (all passing exact `0.0` drift):

| Solver (`anchor_eq` readout) | `eigh` | `PR_train` | `val_241` Top-10 | `test_388` Top-1 | `test_388` Top-10 | `comb_629` Top-10 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `nystrom_t=0.5__anchor_eq` | 1 | 140.79 | 76.10% | 22.53% | 68.35% | 59.11% |
| `nematic_lohe_auto_g=45.4__anchor_eq` | 1 | 160.27 | 76.60% | 22.53% | 68.76% | 59.55% |
| `burg_logdet_lohe_a=2.0__anchor_eq` | 0 | 250.47 | 76.76% | **23.40%** | 68.76% | **60.76%** |
| `coherence_capital_p=0.5__anchor_eq` | 0 | 157.70 | 76.76% | 22.27% | 68.66% | 59.40% |
| **`coherence_capital_p=1.0__anchor_eq`** | **0** | **226.38** | 76.76% | 23.30% | **69.64%** | 60.57% |

### 3.3 Five-Seed Initialization Stability (`seeds = 42, 101, 202, 303, 404`)

Every seed satisfies `monotone_legal = True` (`5/5` at both $p = 0.5$ and $p = 1.0$) and converges to virtually identical $\gamma_{\text{self}}$ (`CV < 0.004%`). Notice `seed = 42` sits at the upper end of the 5-seed range for `p = 0.5 symLOO` (`68.87%` vs mean `68.54%`) and `p = 1.0 anchor_eq` (`69.64%` vs mean `69.26%`), so Section 3.4 reports **both** seed-42 and 5-seed-mean paired contrasts:

| Config | $\gamma_{\text{self}}$ (mean ± SD) | `PR_bath` (mean ± SD) | `symLOO` `test_388` Top-10 | `anchor_eq` `test_388` Top-10 | `anchor_eq` `comb_629` Top-10 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `p = 0.5` (`5` seeds) | `44.8542 ± 0.0017` | `152.24 ± 0.01` | `68.54 ± 0.21%` (`68.30–68.87%`) | `68.70 ± 0.07%` (`68.66–68.81%`) | `59.47 ± 0.05%` |
| `p = 1.0` (`5` seeds) | `102.4539 ± 0.0013` | `224.31 ± 0.03` | `68.26 ± 0.36%` (`67.73–68.66%`) | **`69.26 ± 0.21%`** (`69.12–69.64%`) | **`60.54 ± 0.08%`** |

### 3.4 Object-Cluster Paired Contrasts on `test_388` (`C = 92` Clusters, Two-Sided + Holm)

All Monte Carlo sign-flip p-values use `10,000` draws (minimum possible `p_2s = 1/10001 ≈ 0.0001`, so `p_holm = 0.0010` is a Monte Carlo upper bound). Every contrast below compares strictly matched readouts (`symLOO` vs `symLOO`, `anchor_eq` vs `anchor_eq`):

| Family | Contrast (`test_388`) | Metric | Mean A | Mean B | $\Delta$ (pp) | 95% Cluster CI (pp) | $p_{2\text{s}}$ | $p_{\text{Holm}}$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `symLOO` (`m=10`) | `cc_p1.0` vs `nystrom_t=0.5` | Top-10 | 68.25% | 68.14% | +0.10 | `[-0.94, +1.57]` | 0.8684 | 1.0000 |
| `symLOO` (`m=10`) | `cc_p1.0` vs `nystrom_t=0.5` | Top-1 | 23.66% | 23.56% | +0.10 | `[-0.98, +1.23]` | 0.8363 | 1.0000 |
| `symLOO` (`m=10`) | `cc_p1.0` vs `nematic_auto_g=45.4` | Top-10 | 68.25% | 68.66% | -0.41 | `[-1.76, +1.29]` | 0.7500 | 1.0000 |
| `symLOO` (`m=10`) | `cc_p1.0` vs `nematic_auto_g=45.4` | Top-1 | 23.66% | 23.45% | +0.21 | `[-0.73, +1.41]` | 0.7829 | 1.0000 |
| `symLOO` (`m=10`) | **`cc_p1.0` vs `nematic_lohe_g=10`** | **Top-10** | **68.25%** | **58.76%** | **+9.48** | **`[+5.14, +14.97]`** | **0.0001** | **0.0010** |
| `symLOO` (`m=10`) | `cc_p0.5` (`val`-sel) vs `nystrom_t=0.5` | Top-10 | 68.87% | 68.14% | +0.72 | `[-0.89, +2.07]` | 0.4925 | 1.0000 |
| `symLOO` (`m=10`) | `cc_p0.5` vs `nystrom_t=0.5` | Top-1 | 23.30% | 23.56% | -0.26 | `[-1.84, +1.00]` | 0.7680 | 1.0000 |
| `symLOO` (`m=10`) | `cc_p0.5` vs `nematic_auto_g=45.4` | Top-10 | 68.87% | 68.66% | +0.21 | `[-0.66, +0.90]` | 0.6723 | 1.0000 |
| `symLOO` (`m=10`) | `cc_p0.5` vs `nematic_auto_g=45.4` | Top-1 | 23.30% | 23.45% | -0.15 | `[-0.97, +0.42]` | 0.5449 | 1.0000 |
| `symLOO` (`m=10`) | **`cc_p0.5` vs `nematic_lohe_g=10`** | **Top-10** | **68.87%** | **58.76%** | **+10.10** | **`[+6.96, +14.26]`** | **0.0001** | **0.0010** |
| `anchor_eq` (`m=6`) | `cc_p1.0_anc` vs `nystrom_anc` | Top-10 | 69.64% | 68.35% | +1.29 | `[-0.04, +3.10]` | 0.0818 | 0.4908 |
| `anchor_eq` (`m=6`) | `cc_p1.0_anc` vs `nystrom_anc` | Top-1 | 23.30% | 22.53% | +0.77 | `[-0.34, +2.01]` | 0.2152 | 0.8055 |
| `anchor_eq` (`m=6`) | `cc_p1.0_anc` vs `nematic_auto_anc` | Top-10 | 69.64% | 68.76% | +0.88 | `[-0.41, +2.45]` | 0.2014 | 0.8055 |
| `anchor_eq` (`m=6`) | `cc_p1.0_anc` vs `burg_a2_anc` | Top-10 | 69.64% | 68.76% | +0.88 | `[-0.09, +1.99]` | 0.1208 | 0.6039 |
| `anchor_eq` (`m=6`) | `cc_p0.5_anc` vs `nystrom_anc` | Top-10 | 68.66% | 68.35% | +0.31 | `[-0.59, +1.22]` | 0.5292 | 1.0000 |
| `anchor_eq` (`m=6`) | `cc_p0.5_anc` vs `nematic_auto_anc` | Top-10 | 68.66% | 68.76% | -0.10 | `[-0.43, +0.19]` | 0.6258 | 1.0000 |
| `5-seed` (`m=4`) | `cc_p0.5_5seed_sym` vs `nystrom_t=0.5` | Top-10 | 68.54% | 68.14% | +0.39 | `[-0.93, +1.46]` | 0.5673 | 1.0000 |
| `5-seed` (`m=4`) | `cc_p1.0_5seed_sym` vs `nystrom_t=0.5` | Top-10 | 68.26% | 68.14% | +0.11 | `[-0.83, +1.47]` | 0.8488 | 1.0000 |
| `5-seed` (`m=4`) | `cc_p0.5_5seed_anc` vs `nystrom_anc` | Top-10 | 68.70% | 68.35% | +0.35 | `[-0.44, +1.24]` | 0.3973 | 1.0000 |
| `5-seed` (`m=4`) | `cc_p1.0_5seed_anc` vs `nystrom_anc` | Top-10 | 69.26% | 68.35% | +0.91 | `[-0.39, +2.66]` | 0.1967 | 0.7867 |

*(Pooling all 16 single-seed `symLOO` + `anchor_eq` contrasts into one family changes the two significant `nematic_lohe_g=10` Holm bounds from `0.0010` to `0.0016`, leaving every decision unchanged.)*

**Honest Interpretation (Part 1):** On the 5-LLM world graph at natural scale $c = 1$, Coherence Capital (`p = 0.5` and `p = 1.0`) achieves **statistical parity** with closed-form Diffusion Nyström (`eigh`) and trace-matched Nematic Lohe (`eigh`) under both `symLOO` and matched `anchor_eq` readouts, while eliminating both the eigendecomposition and the $\gamma$ hyperparameter and significantly outperforming fixed-$\gamma = 10$ Nematic Lohe by `+9.48 pp` to `+10.10 pp` (`p_holm = 0.0010`).

---

## 4. Part 2: $10^6\times$ Scale-Invariance & $4.5\times$ Graph-Size Scaling Stress Tests

### 4.1 $10^6\times$ Scale-Invariance Stress Test (`N = 900`, $K \mapsto c K$, $c \in \{10^{-3}, 1.0, 10^3\}$)

| Solver | $c = 10^{-3}$ `test_388` T10 (`PR`) | $c = 1.0$ `test_388` T10 (`PR`) | $c = 10^3$ `test_388` T10 (`PR`) | $\max_c \|Z(cK) - Z(K)\|_\infty$ | $\max_c |\gamma(cK)/c - \gamma(K)| / \gamma(K)$ | $\max_c |\Delta\mathrm{PR}|/\mathrm{PR}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `nematic_lohe_g=10` | 58.56% (`79.56`) | 58.76% (`38.49`) | **5.52%** (`7.43`) | `3.56e-01` | `9.99e+02` | `1.03e+00` |
| `nematic_lohe_fixed_g=45.4` | **58.56%** (`82.32`) | 68.66% (`146.28`) | **4.74%** (`3.16`) | `3.82e-01` | `9.99e+02` | `9.84e-01` |
| **`coherence_capital_p=0.5`** | **68.87%** (`144.75`) | **68.87%** (`144.75`) | **68.87%** (`144.75`) | **`9.59e-13`** | **`6.59e-14`** | **`1.29e-13`** |
| **`coherence_capital_p=1.0`** | **68.25%** (`197.75`) | **68.25%** (`197.75`) | **68.25%** (`197.75`) | **`6.99e-15`** | **`1.39e-16`** | **`2.53e-16`** |

Fixed-$\gamma$, fixed-step Nematic Lohe — even when pre-tuned to $\gamma_{\text{Nys}} = 45.39$ at $c = 1$ — drops `-10.10 pp` at $c = 10^{-3}$ and collapses to near-chance (`4.74%`, `PR = 3.16`) at $c = 10^3$. Both Coherence Capital solvers remain invariant to **12–14 significant digits** ($\le 9.59 \times 10^{-13}$ in $Z$, $\le 1.29 \times 10^{-13}$ relative in $\gamma / c$ and `PR`) across the $10^6\times$ swing with `0.00 pp` retrieval drift. *(Note: exact-arithmetic Nyström is also scale-invariant and $\mathrm{Tr}(K_+)$ rescales linearly when `eigh` is recomputed; the scale-invariance advantage here is specifically among eigendecomposition-free local Lohe solvers.)*

### 4.2 $4.5\times$ Graph-Size Scaling (`N ∈ {200, 450, 900}`, fixed `dim = 128`, `D_proj = 128`, evaluated on fixed `test_388`)

| Prefix $N$ | `n_pos` | Ref $\gamma_{\text{Nys}}(N)$ (`eigh`) | `cc_p=0.5` $\gamma_{\text{self}}$ (ratio) | `cc_p=0.5` `PR` / `test` T10 | `cc_p=1.0` $\gamma_{\text{self}}$ / `PR` / `test` T10 | `nematic_g=10` `PR` / `test` T10 | `nystrom_t=0.5` `PR` / `test` T10 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `200` | `78` | `10.82` | `11.85` (`1.095`) | `48.9` / `16.70%` | `31.38` / `30.9` (`PR_bath=94.6`) / `11.08%` | `41.9` / **`17.42%`** | `42.8` / `16.44%` |
| `450` | `174` | `25.78` | `25.46` (`0.988`) | `85.2` / **`42.42%`** | `56.55` / `109.2` / `41.55%` | `42.0` / `35.52%` | `85.4` / `41.03%` |
| `900` | `336` | `45.39` | `34.03` (`0.750`) | `95.6` / `66.34%` | `73.21` / `114.5` / **`67.11%`** | `38.5` / `58.40%` | `92.1` / `64.90%` |

- At `N = 200`, fixed `nematic_lohe_g=10` scores highest (`17.42%`, beating both Coherence Capital arms) precisely because $\gamma = 10$ happens to sit right beside $\gamma_{\text{Nys}}(200) = 10.82$. As $N$ scales $4.5\times$ (`200 → 900`), `nematic_lohe_g=10` remains pinned at its water-filling ceiling (`PR = 41.9 → 42.0 → 38.5`), falling `-8.71 pp` behind `coherence_capital_p=1.0` (`67.11%`) and `-7.94 pp` behind `coherence_capital_p=0.5` (`66.34%`) at `N = 900`.
- With zero `eigh`, `coherence_capital_p=0.5` tracks $\gamma_{\text{Nys}}(N)$ automatically (dropping below $1.0\times$ once `dim = 128` caps the `336` positive modes at `N = 900`) and outperforms `nystrom_t=0.5` at all three graph sizes.
- At `N = 200, dim = 128`, exact `n_pos = 78 < dim = 128` triggers over-whitening for `p = 1.0` (`11.08%`, `PR_bath = 94.64`, `PR_train = 30.94`) — analyzed in Section 6.2.

---

## 5. Part 3: Cross-Domain Evaluation on R3D v3.2 Cohort B (`20 × 5` CV)

Cohort B comprises `N = 597` ChEMBL `SINGLE PROTEIN` bioisosteres across `28` targets and `287` scaffold clusters under the exact `R3D v3.2` `20 × 5` strict novel-scaffold split (`max OOF ECFP4 = 0.3951 < 0.40` across all 20 repeats, `2D_E7c` train-only kernel, `knn_k = 25`, `D = 192`, kNN-10 cosine readout). Both canonical exponents ($p = 0.5$, selected on 5-LLM `val_241`, and $p = 1.0$, the unweighted product $I_\phi \cdot \mathrm{PR}$) are evaluated directly with no per-cohort retuning; Cohort B has no separate validation split.

### 5.1 Cohort B `2D_E7c` (`20 × 5 = 100` Folds) Performance Table

| Solver | `eigh` | Mean $\gamma$ | Mean `PR_train` | Balanced Acc (Mean ± SD) | Macro-F1 | Monotone Legal |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`coherence_capital_p=1.0` ($C_1 = I_\phi \cdot \mathrm{PR}$)** | **0** | **73.74** | **123.29** | **`41.32% ± 1.77%`** | 39.91% | **100/100 (100%)** |
| `burg_lohe_a3` (local log-det, $\alpha = 3.0$) | 0 | — | 189.09 | `41.21% ± 1.64%` | **40.02%** | — |
| `tikh_nys_t00` (whitened Nyström $t = 0.0, \eta = 0.05$) | 1 | — | 121.84 | `41.10% ± 1.67%` | 39.47% | — |
| `rawknn` (unembedded kernel) | 0 | — | — | `40.60% ± 0.96%` | 39.79% | — |
| `tikh_resolvent` ($\delta = 1.0, \eta = 0.05$) | 1 | — | 107.51 | `40.58% ± 1.64%` | 39.01% | — |
| `nys_t05` (Diffusion Nyström $t = 0.5$) | 1 | — | 70.27 | `38.72% ± 1.29%` | 37.14% | — |
| **`coherence_capital_p=0.5` (5-LLM `val`-sel transfer)** | **0** | **28.63** | **79.52** | **`37.98% ± 1.19%`** | 36.42% | **100/100 (100%)** |
| `lohe_auto_gamma` ($\gamma = \mathrm{Tr}(K_+)$) | 1 | 27.58 | 76.39 | `37.83% ± 1.24%` | 36.28% | — |
| `lohe_g10` (fixed $\gamma = 10$) | 0 | 10.00 | 28.92 | `32.72% ± 1.38%` | 30.89% | — |

### 5.2 Two-Level Scaffold-Cluster Paired Contrasts (`287` Clusters, `10,000` Resamples, Holm `m = 11`)

*(Statistical note: `p_2s = 0.0001` is the 10,000-draw Monte Carlo floor, so `p_holm = 0.0011` is an upper bound; as in `R3D v3.2`, the two-level cluster sign-flip treats scaffold clusters as exchangeable despite overlapping CV training sets.)*

| Contrast (Cohort B `2D_E7c`) | Mean A | Mean B | $\Delta$ (pp) | 95% Cluster CI (pp) | $p_{2\text{s}}$ | $p_{\text{Holm}}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`cc_p1.0` vs `lohe_g10`** | **41.32%** | **32.72%** | **+8.60** | **`[+5.57, +12.02]`** | **0.0001** | **0.0011** |
| **`cc_p1.0` vs `lohe_auto_gamma`** | **41.32%** | **37.83%** | **+3.49** | **`[+1.72, +5.46]`** | **0.0002** | **0.0018** |
| **`cc_p1.0` vs `nys_t05`** | **41.32%** | **38.72%** | **+2.60** | **`[+0.96, +4.37]`** | **0.0015** | **0.0120** |
| `cc_p1.0` vs `tikh_resolvent` | 41.32% | 40.58% | +0.74 | `[-0.47, +1.90]` | 0.1493 | 0.7464 |
| `cc_p1.0` vs `tikh_nys_t00` | 41.32% | 41.10% | +0.22 | `[-1.03, +1.45]` | 0.6677 | 1.0000 |
| `cc_p1.0` vs `burg_lohe_a3` | 41.32% | 41.21% | +0.11 | `[-1.65, +2.04]` | 0.9041 | 1.0000 |
| `cc_p1.0` vs `rawknn` | 41.32% | 40.60% | +0.72 | `[-1.88, +3.47]` | 0.5767 | 1.0000 |
| **`cc_p0.5` vs `lohe_g10`** | **37.98%** | **32.72%** | **+5.27** | **`[+3.22, +7.64]`** | **0.0001** | **0.0011** |
| `cc_p0.5` vs `lohe_auto_gamma` | 37.98% | 37.83% | +0.15 | `[-0.22, +0.57]` | 0.2971 | 1.0000 |
| `cc_p0.5` vs `nys_t05` | 37.98% | 38.72% | -0.74 | `[-1.57, -0.02]` | 0.0106 | 0.0742 |
| `cc_p0.5` vs `burg_lohe_a3` | 37.98% | 41.21% | -3.22 | `[-5.83, -0.46]` | 0.0212 | 0.1272 |

**Honest Cross-Domain Interpretation:** On Cohort B where $\gamma_{\text{Nys}}$ drops from `45.39` (5-LLM) to `27.58`:
1. The **5-LLM `val_241`-selected exponent (`p = 0.5`)** self-discovers $\bar\gamma_{\text{self}} = 28.63$ (`1.038×` $\gamma_{\text{Nys}}$, `0 eigh`), beats `lohe_g10` (`+5.27 pp`, `p_holm = 0.0011`), and matches `lohe_auto_gamma` (`37.98%` vs `37.83%`), but places 7th of 9 because $t = 0.5$ Diffusion Nyström weighting under-whitens bioisostere neighborhoods compared to resolvent/whitened charts.
2. The **canonical unweighted product (`p = 1.0`, $C_1 = I_\phi \cdot \mathrm{PR}$)** automatically shifts $\tau^\star < 0$, whitening the molecular spectrum to `PR = 123.3` (closely matching `tikh_nys_t00` at `PR = 121.8`). It reaches `41.32%` balanced accuracy — **statistically beating `lohe_g10`, `lohe_auto_gamma`, and `nys_t05` (`p_holm ≤ 0.0120`)** and **statistically tying the top four baselines (`burg_lohe_a3` at `41.21%` [higher macro-F1 `40.02%`], `tikh_nys_t00` at `41.10%`, `rawknn` at `40.60%`, and `tikh_resolvent` at `40.58%`)** with zero eigendecomposition, zero matrix inversion, and zero coupling-strength tuning. Because 5-LLM `val_241` selected $p = 0.5$ whereas Cohort B favors $p = 1.0$, selecting between the two canonical exponents remains a domain-dependent modeling decision (or an inner-CV choice).

---

## 6. Honest Scientific Boundaries & Scope Limits

1. **Positive Phase-Alignment Basin Requirement ($I_\phi > 0$):** Maximizing $\log C_p(Z) = \log I_\phi(Z) + p \log \mathrm{PR}(Z)$ requires a reachable unit-sphere configuration $Z \in (S^{D-1})^N$ with $I_\phi(Z) = \langle K, Z Z^\top \rangle > 0$. Note that $\lambda_{\max}(K) > 0$ is necessary but **not** sufficient on unit rows: for example, $K = \mathrm{diag}(1, -10)$ has $\lambda_{\max} = 1 > 0$, yet $\langle K, Z Z^\top \rangle = 1 - 10 = -9 < 0$ for every unit-norm $Z$ (correctly rejected with `ValueError`, tested in `test_guards_and_negative_init_warm_in`). On zero-diagonal graphs with a reachable positive basin, `solve_coherence_capital_lohe` automatically runs a scale-invariant attractive warm-in whenever random initialization lands in $I_\phi \le 0$.
2. **Over-Whitening Boundary for $p = 1.0$ Under Severe Over-Parameterization ($D \gg n_{\text{pos}}(K)$):** Because $p > \tfrac{1}{2}$ places $\tau^\star < 0$, $p = 1.0$ shifts all eigenvalues upward by $|\tau^\star|$ and can activate null/negative-eigenvalue directions when the embedding dimension $D$ substantially exceeds $n_{\text{pos}}(K)$. In Part 2B at `N = 200, dim = 128`, `n_pos = 78` (`dim / n_pos = 1.64`): `p = 1.0` spread anchors to `PR_bath = 94.64` ($\gamma_{\text{self}} = 31.38 \approx 2.9\,\gamma_{\text{Nys}}$) and dropped `symLOO` retrieval to `11.08%`, whereas `p = 0.5` ($\tau^\star = 0$, supported on $K_+$) stayed at `16.70%` (above `nystrom_t=0.5` `16.44%`). By contrast, `p = 1.0` performed strongly both when `n_pos > dim` (`N = 450` with `n_pos = 174`, `N = 900` with `n_pos = 336`, `dim / n_pos ≤ 0.76`) AND under mild over-parameterization on Cohort B (where folds have `n_pos ∈ [161, 182]` vs `dim = 192`, `dim / n_pos ≈ 1.09`, yet `p = 1.0` reached `41.32%`). Empirically, severe over-whitening appeared at `dim / n_pos ≈ 1.64` and not at `dim / n_pos ≤ 1.09`; use `p = 0.5` whenever `dim / n_pos` is large or strict $K_+$ spectral support is required.
3. **Role of Exponent $p$:** The family eliminates $\gamma$ and `eigh` completely, leaving a single exponent $p \ge 0$ with two canonical values ($p = 0.5$ and $p = 1.0$). Across the 5-LLM grid $p \in [0.25, 1.5]$, test Top-10 spans `48.25%` ($p = 0.25$) to `68.87%` ($p = 0.5$). On 5-LLM (`symLOO`), `val_241` selected $p = 0.5$; on Cohort B molecules, $p = 1.0$ outperformed $p = 0.5$ by `+3.34 pp` (`41.32%` vs `37.98%`).
4. **Finite-Step Stopping Status (`steps = 400`):** On 5-LLM (`N = 900, D = 256`), `solve_coherence_capital_lohe` uses all `400` accepted monotone steps (`converged = False`, `stop_reason = "max_steps"`, reaching relative tangent gradients `0.00145–0.00890`). Every accepted step satisfied `CapitalLegal` (`monotone_legal = True` on 100% of runs across all seeds, scales, prefix sizes, and all 100 Cohort B folds).
5. **Unscaled Burg Capital (`solve_coherence_capital_burg`) Is Not Scale-Invariant:** Unlike $C_p(Z) = I_\phi \cdot \mathrm{PR}^p$, $\log C_{\text{Burg}}(Z) = \beta I_\phi(Z) + \alpha \log\det(Z^\top Z + \varepsilon I)$ mixes an $O(N\|K\|)$ term with an $O(D)$ log-determinant term. At default `beta = 1.0, alpha = 1.0` on 5-LLM (`N = 900, D = 256`), attraction outweighed log-det repulsion (`PR_bath = 1.51`, `test_388` Top-10 = `62.22%`), highlighting why multiplicative $C_p(Z) = I_\phi \cdot \mathrm{PR}^p$ is uniquely self-scaling.
6. **Summary of Verified Advantages vs Non-Significant Differences:**
   - **Statistically significant empirical wins (cluster-paired, Holm-adjusted):** (i) eliminating fixed-$\gamma = 10$ Nematic Lohe rank saturation across both domains (`+5.27 pp` to `+10.10 pp`, `p_holm ≤ 0.0011`), and (ii) on Cohort B novel-scaffold molecules, canonical $p = 1.0$ outperforming both `lohe_auto_gamma` (`+3.49 pp`, `p_holm = 0.0018`) and `nys_t05` (`+2.60 pp`, `p_holm = 0.0120`) without eigendecomposition.
   - **Deterministic numerical invariance advantage (not a hypothesis test):** exact $\le 9.59 \times 10^{-13}$ invariance across $10^6\times$ coupling rescaling, eliminating catastrophic scale collapse of fixed-$\gamma$, fixed-step Lohe (`4.74%–5.52%`).
   - **Statistical parity (non-significant differences):** On 5-LLM `test_388`, margins over `nystrom_t=0.5` (`+0.72 pp` seed-42 / `+0.39 pp` 5-seed `symLOO` at $p = 0.5$; `+1.29 pp` seed-42 / `+0.91 pp` 5-seed matched `anchor_eq` at $p = 1.0$) are not statistically distinguishable from zero (`p_holm ≥ 0.4908`). On Cohort B, $p = 1.0$ (`41.32%`) is statistically tied with `burg_lohe_a3` (`41.21%`), `tikh_nys_t00` (`41.10%`), `rawknn` (`40.60%`), and `tikh_resolvent` (`40.58%`) (`p_holm ≥ 0.7464`).
