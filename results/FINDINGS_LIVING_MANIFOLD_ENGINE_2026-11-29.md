---
# PROJECT 89 DOCUMENT METADATA
doc_id: living-manifold-engine-findings-001
version: 2.1.0
last_updated: 2026-11-29
status: complete-fable-r2-pass
author: Michael Sharpe, Antigravity
contributors:
  - Claude Fable 5.2 (Round-1: 0 P0, 5 P1, 14 P2; Round-2: PASS — 0 P0, 0 P1, 4 P2, all polished in v2.1.0)
parent_docs:
  - doc_id: overnight-spectral-dynamics-findings-001
    relationship: extends
related_docs:
  - doc_id: coherence-lattice-convergence-ledger-001
    relationship: informs
domain: intelligence
sub_domain: living-manifold-and-active-anchor-geometry
keywords: living-platonic-manifold, sherman-morrison, matrix-determinant-lemma, active-anchor-selection, d-optimal, procrustes, surprise-detection, zero-nn, 5-llm, chembl-molecules
last_sync: 2026-11-29
sync_notes: v2.1.0 — Incorporates Round-2 Claude Fable 5.2 PASS (0 P0, 0 P1) and polishes all 4 remaining wording/disclosure P2s (R-1 resolvent-operator attribution, N-1 1-ULP conditioning sensitivity disclosure, N-2 Experiment B headline scoping, N-3 prose precision on stream-position gap and MRR parenthetical). No benchmark numbers changed.
---

# Pure-Physics Zero-NN Living Knowledge & Surprise Engine (`LivingPlatonicManifold`): Invariants, Streaming Novelty Boundaries, and D-Optimal Active Anchor Selection Across 5 Real LLMs & 2D Drugs

**Epistemic Status:** All empirical results below are **exploratory** (CPU-only, single-thread BLAS pinned via `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `VECLIB_MAXIMUM_THREADS=1`, `PYTHONHASHSEED=0`, verified bit-identical across distinct `PYTHONHASHSEED` values; zero neural networks, zero backpropagation, 100% pure NumPy/SciPy analytical geometry). Every primary hypothesis is tested against strong chart-matched geometry and raw-kernel controls with cluster-level two-sided inference and per-family Holm–Bonferroni correction. Negative and null results are reported in full alongside confirmed geometric gains.

**Audit Provenance (`v1.0.0 → v2.1.0`):** Independent Round-1 and Round-2 adversarial audits by Claude Fable 5.2 ([FABLE_AUDIT_LIVING_MANIFOLD_2026-11-29.md](../audits/FABLE_AUDIT_LIVING_MANIFOLD_2026-11-29.md)) found **0 P0**, **5 P1**, and **14 P2** in `v1.0.0`; after `v2.0.0` remediation, Round-2 issued **`PASS` — `0 P0, 0 P1, 4 P2`** (`0/3,688` non-timing JSON leaf differences across hash seeds `0` and `777`, `0/861` table/prose mismatches, `17/17` tests passing). All 4 Round-2 wording/disclosure P2s (`R-1`, `N-1`, `N-2`, `N-3`) are closed below in `v2.1.0`.

**Artifacts & Code:**
- Engine: `platonic-manifolds/zero_nn/living_manifold.py` (`LivingPlatonicManifold`, `select_max_surprise_subset`, `ratio_margin_score`, `scale_invariant_sep_ratio`)
- Unit tests: `platonic-manifolds/tests/test_living_manifold.py` (`7/7` pass; `17/17` combined with `tests/test_zero_nn_invariants.py`, `< 2 s`)
- Benchmark driver: `experiments/zero_nn_e7_frontier/bench_living_manifold_surprise_5llm.py` (`v2.0.0`)
- Raw results JSON: `experiments/zero_nn_e7_frontier/results_living_manifold_surprise_5llm.json`

---

## Executive Summary

1. **Gate 0 — Exact Zero-Drift Streaming, FP64 Precision Invariants & Sub-Millisecond Throughput (`n_anc = 900`, `n_stream = 629`, `D = 256`, `active_rank = 256/256`):**
   - `LivingPlatonicManifold` verifies **exact `0.0` anchor drift** and **exact `0.0` batch-composition inter-query drift** across all three streaming modes (`frozen_resolvent`, `frozen_burg_ode`, `frozen_nematic_ode`). *(Single-item `ingest()` vs. batched `ingest_batch()` embeddings can differ by `≤ 1e-15` from BLAS GEMV vs. GEMM ordering.)*
   - Across `629` sequential rank-1 Sherman–Morrison updates (`5` isolated zero-pull held-out items mapped cleanly to zero vectors with `is_isolated=True`, `surprise = 0.0`) at `D = 256` in FP64, the Matrix Determinant Lemma telescoping error is `0.00e+00` (`logdet_0 = 379.236229`, `total_logdet_gain = 99.635073`) and dense inverse fidelity is `‖S_T P_T - I‖_F = 2.287e-14`.
   - Interleaved median-of-5 single-thread CPU throughput for `frozen_resolvent` is **`0.2055 ms/item`** (single-item `ingest()`, `[0.2012, 0.2157]`) and **`0.1562 ms/item`** (`ingest_batch()`, `[0.1502, 0.1711]`); 40-step ODE batch modes run at `0.2480 ms/item` (`frozen_burg_ode`) and `0.2461 ms/item` (`frozen_nematic_ode`). *(Wall-clock timings are machine-load-dependent single-thread measurements.)*

2. **Experiment A — Real-Time Novel-Domain / Novel-Class OOD Surprise Detection (HONEST MIXED / NEGATIVE STATIC RESULT + MODEST POSITION-MATCHED ONLINE ADAPTATION):**
   - **Static Sherman–Morrison surprise $I_0 = \log(1 + z^\top P_0 z)$ on frozen-resolvent $S^{D-1}$ embeddings is NOT a universal static OOD detector and loses decisively to simple raw-kernel distance on 2D drugs:**
     - **A1 (5-LLM World Graph, 4-fold Leave-One-Domain-Out, all `active_rank = 128/128`):** Macro AUROC is **`0.6181`** (`sm_static_eps1`) vs. `0.6122` (`mean_knn10_novelty`), `0.5983` (`max_cosine_novelty`), and `0.5390` (`raw_kernel_novelty`). Performance is domain-dependent: `sm_static_eps1` wins strongly on `D3_cities` (`0.7220` vs. `0.5048` 1-NN, `Δ = +0.2172`, `p_holm12 ≤ 0.0060`; vs. `0.4171` raw kernel, `Δ = +0.3049`, `p_holm12 ≤ 0.0060`) and trends ahead on `D5_products` (`0.6461` vs. `0.5688` / `0.5787`, not Holm-significant; note `C_ood = 8 < 15` low-cluster caveat), but trails on `D2_countries` (`0.5892` vs. `0.6999` 10-NN, `Δ = -0.1107`, `p_holm12 = 0.0400`) and `D4_languages` (`0.5150` vs. `0.6290` 1-NN, `Δ = -0.1140`, `p_2s = 0.0245`, `p_holm12 = 0.1959`).
     - **A2 (2D ChEMBL FDA Drugs, `N = 408`, 4-fold Leave-One-Superclass-Out, zero InChIKey-14 cross-split twins; spectral atlases have positive active ranks `42, 43, 59, 61` out of requested `dim = 64`):** Pure **`raw_kernel_novelty` ($1 - \max_j K_{\text{raw}}$) beats `sm_static_eps1` on 4/4 drug superclasses** (macro AUROC **`0.8626`** vs. **`0.6253`**; every fold `Δ ∈ [-0.3132, -0.1842]`, all 4 `p_holm12 ≤ 0.0080`), and `max_cosine_novelty` (1-NN on $Z_0$, macro `0.7570`) also beats `sm_static_eps1` on 4/4 superclasses (Holm-significant on `CNS` and `cardio_renal_hema`).
   - **Empirical Signal-Loss Ablation (`P2-3` / `R-1`):** On A2 ChEMBL drugs, macro AUROC drops from `0.8626` (`raw_kernel_novelty`) to `0.7606` (`raw_knn_degree_novelty`, sum of top-25 raw similarities before degree normalization) and sharply to **`0.5589`** (`prenorm_resolvent_radius_novelty`, $-\|K_{t,\text{ho}} P_{\text{op}}\|_2$, *before* spherical L2 normalization), before recovering partially to `0.6253` (`sm_static_eps1`). Thus the sharpest molecular OOD signal loss occurs when the degree-normalized query row passes through the resolvent-weighted operator $P_{\text{op}}$ (combining query/anchor scaling and resolvent spectral weighting), rather than during final spherical L2 projection.
   - **Online Causal Updating $P_{t-1}$ (`150` Stream Permutations, True Stream-Position-Matched ID Control, `P1-2`):** Online updating lowers global OOD-vs-ID AUROC on **100% of permutations across all 8 folds** (per-permutation mean AUROC `0.2942–0.5593` on A1, `0.4121–0.5545` on A2; static minus online `Δ ∈ [+0.0895, +0.2208]`, all SE `≤ 0.0041`) because repeated OOD arrivals are assimilated into $P_t$. Under a **true stream-position-matched ID decay control** (`DiD_pm` matching exact head/tail stream-position windows across 150 permutations), domain-specific excess OOD decay is **positive (`> 6 SE`) on 7 of 8 folds** (`+0.0054 ± 0.0008` to `+0.0274 ± 0.0016`) and null on `cardio_renal_hema` (`+0.0008 ± 0.0006`)—confirming modest real-time adaptation on top of global Loewner contraction $P_t \preceq P_{t-1}$.
   - **A3 (`ratio_margin_score` Diagnostic):** Across all `628` seen-domain held-out 5-LLM items (`5` domains), nearest-centroid accuracy is `75.16%`, cosine `ratio_margin_score` separates correct vs. misclassified predictions with **`0.7780` AUROC**, and maximum positive scale-invariance error across all 628 items (`7.3 * z`, `0.19 * centroids`) is **`4.441e-16`**.

3. **Experiment B — Zero-NN Active Anchor Selection for 5-LLM Procrustes Alignment (CONFIRMED, HOLM-20 SIGNIFICANT GAINS OVER FAIR CHART-MATCHED CONTROLS; ALL 4 AT `B1 N = 128`):**
   - Operating *inside* the known pure-physics anchor geometry (zero LLM labels touched during selection; `n_tr = 900`, `n_ho = 629`, 5 real LLMs, `C = 118` held-out object clusters, 10 paired seeds, unified `Holm-20` primary family against `random_uniform`, chart-matched randomized `leverage_sampling_zp64`, chart-matched `kmeanspp_zp64`, and `farthest_point_cosine`):
   - **Protocol B1 (E7b-exact Unpaired PCA `d_proj = 64` + `N` labeled pairs for $R_0 \in O(64)$; note `N = 16, 32` are underdetermined with `N < d_proj`):**
     - **`N = 64` (critical symmetry-breaking rank $N = d = 64$):** `max_surprise_sm_eps1` reaches **`28.82% ± 1.66%`** Top-10 (`eps0=10`: `29.18%`, `eps0=0.1`: `28.86%`), winning on **5/5 LLMs** and beating `random_uniform` (`23.49% ± 2.00%`) by **`+5.33 pp`** (95% CI `[+3.50, +7.50]`, `p_holm20 ≤ 0.0020`), `leverage_sampling_zp64` (`25.28% ± 1.13%`) by **`+3.54 pp`** (`p_holm20 = 0.0032`), `kmeanspp_zp64` (`24.17% ± 2.35%`) by **`+4.65 pp`** (`p_holm20 ≤ 0.0020`), and `farthest_point_cosine` (`26.73% ± 1.13%`) by `+2.09 pp` (CI `[+0.65, +3.85]`, unadjusted `p_2s = 0.0105`, `p_holm20 = 0.1155`). `64` SM anchors (`28.82%`) land within `3.17 pp` of `128` random anchors (`31.99%`).
     - **`N = 128`:** `max_surprise_sm_eps1` reaches **`36.34% ± 0.70%`** Top-10 (`MRR = 0.1618`; `eps0=10`: `36.79%`, `MRR = 0.1642`), beating **ALL FOUR** fair 10-seed baselines with unified `p_holm20 ≤ 0.0032` and winning on **5/5 LLMs**: vs. `random_uniform` (`31.99%`, **`+4.35 pp`**, `p_holm20 ≤ 0.0020`), vs. `leverage_sampling_zp64` (`33.65%`, **`+2.69 pp`**, `p_holm20 = 0.0032`), vs. `kmeanspp_zp64` (`33.06%`, **`+3.28 pp`**, `p_holm20 ≤ 0.0020`), and vs. `farthest_point_cosine` (`33.15%`, **`+3.20 pp`**, `p_holm20 = 0.0032`).
     - **`N = 256`:** `max_surprise_sm_eps1` reaches **`41.49% ± 0.54%`** (`eps0=0.1`: `41.74%`), beating `random_uniform` (`39.17%`) by **`+2.32 pp`** (`p_holm20 = 0.0182`) and trending ahead of `leverage_sampling_zp64` (`+1.23 pp`, `p_2s = 0.0080`, `p_holm20 = 0.0960`), `kmeanspp_zp64` (`+1.41 pp`, `p_2s = 0.0294`, `p_holm20 = 0.2646`), and `farthest_point_cosine` (`+1.92 pp`, `p_2s = 0.0835`, `p_holm20 = 0.5010`).
     - **Secondary Known-Weak Deterministic Top-$k$ Leverage Controls (`Holm-15`):** Naive deterministic top-$k$ leverage (`leverage_zp64_topk_det`, `leverage_spectral_topk_det`, `leverage_ridge_topk_det`) clusters on outliers and trails `SM` by `8.39–11.90 pp` at `N = 64, 128` (all `p_holm15 ≤ 0.0055`), confirming why randomized leverage sampling (`+2.69` to `+3.54 pp` margin) is the fair baseline.
   - **Protocol B2 (Pure Labeled-Only `LivingPlatonicManifold.attach_compass`, zero unlabeled `H_tr`, clamped `d_eff = min(64, N - 1) = 15, 31, 63, 64, 64`):** `max_surprise_sm_eps1` beats `random_uniform` (`+4.65 pp`, `p_holm20 = 0.0057`), `leverage_sampling_zp64` (`+3.32 pp`, `p_holm20 = 0.0136`), and `kmeanspp_zp64` (`+4.89 pp`, `p_holm20 ≤ 0.0020`) at `N = 64` (`28.19%`), and beats `random_uniform` (`+4.10 pp`, `p_holm20 = 0.0136`) and `farthest_point_cosine` (`+4.85 pp`, `p_holm20 = 0.0057`) at `N = 128` (`31.83%`). `farthest_point_cosine` regresses below random at `N = 128` (`26.98%` vs. `27.73%`) and `N = 256` (`27.80%` vs. `32.07%`; SM advantage `+6.43 pp`, `p_holm20 = 0.0280`).
   - **Mechanistic Ablation & Rank Correlation (`P2-4`):** Selecting in ambient `D = 256` (`ablation_sm_eps1_Z256`: `24.32%` at `N = 64`, `34.11%` at `N = 128`) loses `4.50 pp` at `N = 64` vs. chart-aligned `Zp64` (`28.82%`). Across all 12 methods, B1 Top-10 is **strongly rank-correlated** with subset log-determinant volume $\log\det(I_{64} + Z_{p,S}^\top Z_{p,S})$: Spearman $\rho = 0.8662$ (`N=16`), `0.9072` (`N=32`), **`0.9597`** (`N=64`), `0.8881` (`N=128`), and `0.6923` (`N=256`).

---

## 1. Engine Architecture, Invariants & Throughput Gate

`LivingPlatonicManifold` (`zero_nn/living_manifold.py`) provides four analytical anchor geometries (`"tikhonov_resolvent"`, `"tikhonov_heat_kernel"`, `"burg_logdet_lohe"`, `"nematic_lohe_auto"`), spectral water-filling diagnostics, explicit `active_rank` reporting with rank-deficiency warnings when fewer than `dim` positive eigenvalues (`> 1e-10`) exist, separate warnings for small-ridge over-whitening (`eps0`, `eta`, `eps_scale/dim`) vs. resolvent spectral concentration (`delta < 0.05`), strict finite/NaN input validation, read-only immutable `Z_anchors` / `P_op` / `P_init`, a frozen rigid orthogonal compass (`attach_compass` / `project_to_compass`), zero-drift row-wise streaming ingestion (`frozen_resolvent`, `frozen_burg_ode`, `frozen_nematic_ode`), exact $O(D^2)$ Sherman–Morrison surprise updates, scale-invariant active probing (`ratio_margin_score`, `scale_invariant_sep_ratio`), and $O(N D^2 + k(N D + D^2))$ Loewner-contraction D-optimal subset selection (`select_max_surprise_subset`).

### Gate 0 Verification (`n_anchors = 900`, `n_streamed = 629`, `D = 256`, `active_rank = 256/256`, `eps0 = 1.0`)

| Streaming Mode | Anchor Drift | Batch Inter-Query Drift | Batch Median (ms/item) | Batch [Min, Max] (ms/item) | Single-Item Median [Min, Max] (ms/item) |
|---|---:|---:|---:|---:|---:|
| `frozen_resolvent` (0 ODE steps) | `0.0` | `0.0` | `0.1562` | `[0.1502, 0.1711]` | `0.2055 [0.2012, 0.2157]` |
| `frozen_burg_ode` (40 ODE steps) | `0.0` | `0.0` | `0.2480` | `[0.2427, 0.3102]` | — |
| `frozen_nematic_ode` (40 ODE steps) | `0.0` | `0.0` | `0.2461` | `[0.2308, 0.2543]` | — |

- **Anchor fit time (`tikhonov_resolvent`, `N_0 = 900, D = 256`):** `0.2489 s`.
- **Isolated held-out queries:** `5 / 629` have zero anchor coupling pull and map deterministically to the zero vector (`is_isolated=True`, `surprise = 0.0`).
- **FP64 Precision Invariants after `629` sequential updates:** `logdet_0 = 379.236229`, `total_logdet_gain = 99.635073`, `|logdet_direct - (logdet_0 + sum I_t)| = 0.00e+00`, `‖S_T P_T - I‖_F = 2.287e-14`.
- **Reproducibility & Tests:** Verified bit-for-bit identical SHA-256 hashes of `Kt_tt`, `Zp64`, and `select_max_surprise_subset(Zp64, k=64)` across `PYTHONHASHSEED=0` and `987654321` (and independently confirmed bit-identical across all 3,688 non-timing JSON leaves at `PYTHONHASHSEED=0` vs. `777` in Round-2 audit). *(Conditioning caveat, `N-1`: because the 256-mode spectral truncation and 64-mode PCA chart have small adjacent eigen-gaps, 1-ULP input perturbations to $K$ can shift individual Experiment B Top-10 cells by up to `~0.84 pp` on B1 and `~1.48 pp` on B2, though all 16 Holm-20 significant primary contrasts remained significant across independent perturbation trials.)* `pytest -v -p no:cacheprovider tests/test_living_manifold.py tests/test_zero_nn_invariants.py` passes **`17/17`** (`< 2 s`) with zero `<home>/` path leaks in `platonic-manifolds`.

---

## 2. Experiment A — Real-Time Novel-Domain / Novel-Class Surprise Detection

### Protocol & Zero-Leakage Isolation
- **A1 (5-LLM CounterFact World Graph, 4-fold Leave-One-Domain-Out):** On each fold (`D2_countries`, `D3_cities`, `D4_languages`, `D5_products`), the anchor atlas $Z_0$ (`dim = 128`, `active_rank = 128/128`, `tikhonov_resolvent`, `delta = 0.5`, `eta = 0.05`) is constructed strictly from `train` entities outside the held-out domain using the hash-seed-deterministic coupling builder (`0` subject overlap between anchors and held-out streams). The raw kernel $K_{\text{raw}} = \frac{1}{2}(K_{\text{wk}}^{\text{raw}} + K_{\text{wd}}^{\text{raw}})$ is the exact same anchor-only TF-IDF similarity matrix prior to k-NN truncation and degree normalization.
- **A2 (Real 2D ChEMBL FDA Drugs, `N = 408`, 4-fold Leave-One-Superclass-Out):** On each fold (`CNS`, `anti_infective`, `immune_inflam`, `cardio_renal_hema`), $Z_0$ (`dim = 64`) is fit strictly on `train` drugs outside the held-out superclass, with RDKit physicochemical standardization (`mu_d, sd_d`) fit on anchors only and `0` InChIKey-14 connectivity-block twins crossing anchor vs. held-out splits. Because the zero-diagonal molecular k-NN coupling matrices have fewer than 64 strictly positive non-trivial eigenvalues, the true positive `active_rank` is `42` (`CNS`), `43` (`anti_infective`), `59` (`immune_inflam`), and `61` (`cardio_renal_hema`) out of `64` (`LivingPlatonicManifold` emits an explicit rank-deficiency warning and records `active_rank`).
- **Statistical Inference:** Stratified cluster bootstrap (`B = 2,000` replicates; object clusters on A1, generic Murcko scaffold clusters with unique `ik14` for acyclic molecules on A2) with two-sided centered-bootstrap p-values adjusted per domain family via `Holm-12` (`4 folds × 3 static baseline contrasts`; Monte Carlo floor `p_2s ≥ 0.0005`, `p_holm12 ≥ 0.0060`). Note two explicit caveats: (i) `D5_products` has only `C_ood = 8` OOD clusters (`< 15`), where cluster bootstrap is anti-conservative; (ii) a small number of clusters span both ID and OOD strata (`D3_cities: 2`, `CNS: 6`, `anti_infective: 2`, `immune_inflam: 7`, `cardio_renal_hema: 2`) and are resampled independently per stratum. Online static-vs-online AUROC differences and stream-position-matched `DiD_pm` are evaluated across `150` random stream permutations (`mean ± SE`). Macro AUROCs are averaged from unrounded fold AUROCs.

### Table A1: 5-LLM CounterFact World Graph (4-Fold Leave-One-Domain-Out AUROC & Signal-Loss Ablation)

| Held-Out Domain (`n_anc/n_id/n_ood`; `rk`; `iso id,ood`) | `SM_st (0.1)` | `SM_st (1.0)` | `SM_st (10)` | `SM_on (150-perm)` | `1-NN Cos` | `10-NN Cos` | `Raw Kernel` | `Raw kNN Deg` | `PreNorm Rad` | FP64 `logdet` err |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `D2_countries` (`616/427/202`; `128/128`; `2,3`) | `0.5867` | `0.5892` | `0.5996` | `0.4997 ± 0.0180` | `0.6907` | **`0.6999`** | `0.6172` | `0.6428` | `0.6293` | `5.684e-14` |
| `D3_cities` (`806/566/63`; `128/128`; `5,0`) | `0.7197` | `0.7220` | **`0.7348`** | `0.5593 ± 0.0244` | `0.5048` | `0.6242` | `0.4171` | `0.5953` | `0.4099` | `5.684e-14` |
| `D4_languages` (`514/363/266`; `128/128`; `4,1`) | `0.5157` | `0.5150` | `0.5097` | `0.2942 ± 0.0145` | **`0.6290`** | `0.5496` | `0.5430` | `0.4464` | `0.5550` | `0.000e+00` |
| `D5_products` (`777/539/90`; `128/128`; `4,1`) | `0.6493` | `0.6461` | `0.6402` | `0.4254 ± 0.0174` | `0.5688` | `0.5752` | `0.5787` | **`0.6676`** | `0.6228` | `2.842e-13` |
| **4-Fold Macro Mean** | `0.6178` | `0.6181` | **`0.6211`** | `0.4446` | `0.5983` | `0.6122` | `0.5390` | `0.5880` | `0.5543` | `≤ 2.842e-13` |

### Table A2: Real 2D ChEMBL FDA Drugs (4-Fold Leave-One-Superclass-Out AUROC & Signal-Loss Ablation)

| Held-Out Superclass (`n_anc/n_id/n_ood`; `rk`; `iso`) | `SM_st (0.1)` | `SM_st (1.0)` | `SM_st (10)` | `SM_on (150-perm)` | `1-NN Cos` | `10-NN Cos` | `Raw Kernel` | `Raw kNN Deg` | `PreNorm Rad` | FP64 `logdet` err |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `CNS` (`128/132/73`; `42/64`; `0,0`) | `0.6262` | `0.6227` | `0.6080` | `0.4514 ± 0.0334` | `0.8102` | `0.7059` | **`0.8595`** | `0.7457` | `0.5319` | `1.421e-14` |
| `anti_infective` (`131/132/73`; `43/64`; `0,0`) | `0.6076` | `0.6099` | `0.6115` | `0.4121 ± 0.0319` | `0.6566` | `0.6158` | **`0.9231`** | `0.8836` | `0.6644` | `4.263e-14` |
| `immune_inflam` (`170/170/35`; `59/64`; `0,0`) | `0.5850` | `0.5793` | `0.5644` | `0.4712 ± 0.0433` | `0.6916` | `0.5936` | **`0.7635`** | `0.5976` | `0.5652` | `2.842e-14` |
| `cardio_renal_hema` (`180/181/24`; `61/64`; `0,0`) | `0.6888` | `0.6892` | `0.6964` | `0.5545 ± 0.0497` | `0.8697` | `0.8101` | **`0.9045`** | `0.8154` | `0.4742` | `2.842e-14` |
| **4-Fold Macro Mean** | `0.6269` | `0.6253` | `0.6201` | `0.4723` | `0.7570` | `0.6814` | **`0.8626`** | `0.7606` | `0.5589` | `≤ 4.263e-14` |

### Table A-Stats: Stratified Cluster Paired Contrasts (`SM_static (eps0=1.0)` minus Baseline, `Holm-12` per Domain)

| Domain / Fold (`C_ood / C_id`; `shared`) | vs. `1-NN Cos` `Δ` [95% CI] (`p_holm12`) | vs. `10-NN Cos` `Δ` [95% CI] (`p_holm12`) | vs. `Raw Kernel` `Δ` [95% CI] (`p_holm12`) | Per-Perm `SM_st − SM_on` (`150` perms) |
|---|---|---|---|---:|
| A1 `D2_countries` (`50 / 68`; `0`) | `-0.1015 [-0.1903, -0.0224]` (`0.1484`) | **`-0.1107 [-0.1916, -0.0470]` (`0.0400`)** | `-0.0280 [-0.1168, +0.0444]` (`1.0000`) | `+0.0895 ± 0.0015` (`100%`) |
| A1 `D3_cities` (`37 / 83`; `2`) | **`+0.2172 [+0.0885, +0.3270]` (`≤0.0060`)** | `+0.0978 [+0.0022, +0.1923]` (`0.3113`) | **`+0.3049 [+0.1909, +0.4039]` (`≤0.0060`)** | `+0.1627 ± 0.0020` (`100%`) |
| A1 `D4_languages` (`18 / 100`; `0`) | `-0.1140 [-0.1981, -0.0062]` (`0.1959`) | `-0.0346 [-0.1115, +0.0773]` (`1.0000`) | `-0.0280 [-0.1205, +0.1135]` (`1.0000`) | `+0.2208 ± 0.0012` (`100%`) |
| A1 `D5_products`† (`8 / 110`; `0`) | `+0.0773 [-0.0535, +0.1647]` (`0.8071`) | `+0.0709 [-0.0217, +0.1437]` (`0.5307`) | `+0.0674 [-0.0638, +0.1466]` (`0.8071`) | `+0.2208 ± 0.0014` (`100%`) |
| A2 `CNS` (`51 / 91`; `6`) | **`-0.1875 [-0.2762, -0.0967]` (`≤0.0060`)** | **`-0.0832 [-0.1341, -0.0314]` (`0.0150`)** | **`-0.2368 [-0.3210, -0.1543]` (`≤0.0060`)** | `+0.1713 ± 0.0027` (`100%`) |
| A2 `anti_infective` (`50 / 88`; `2`) | `-0.0467 [-0.1361, +0.0455]` (`0.9145`) | `-0.0059 [-0.0722, +0.0603]` (`1.0000`) | **`-0.3132 [-0.4017, -0.2276]` (`≤0.0060`)** | `+0.1978 ± 0.0026` (`100%`) |
| A2 `immune_inflam` (`26 / 117`; `7`) | `-0.1123 [-0.2196, -0.0020]` (`0.1699`) | `-0.0143 [-0.0683, +0.0359]` (`1.0000`) | **`-0.1842 [-0.2722, -0.0994]` (`0.0080`)** | `+0.1081 ± 0.0035` (`100%`) |
| A2 `cardio_renal_hema` (`19 / 119`; `2`) | **`-0.1805 [-0.2906, -0.0905]` (`0.0080`)** | **`-0.1209 [-0.1955, -0.0575]` (`0.0080`)** | **`-0.2152 [-0.3185, -0.1298]` (`≤0.0060`)** | `+0.1348 ± 0.0041` (`100%`) |

*(† `D5_products` has `C_ood = 8 < 15`; cluster bootstrap is anti-conservative on this fold and none of its static contrasts reach significance.)*

### Table A-Online: True Stream-Position-Matched Online Adaptation Control (`150` Permutations, Mean ± SE)

| Fold (`k_head / k_tail`) | Mean Head Pos (`OOD / ID`) | Mean Tail Pos (`OOD / ID`) | OOD Head → Tail (`ratio`) | Pos-Matched ID Head → Tail (`ratio`) | `DiD_pm` (OOD − ID Decay, Mean ± SE) |
|---|---:|---:|---:|---:|---:|
| A1 `D2_countries` (`10/20`) | `16.0 / 16.2` | `596.7 / 596.4` | `0.1559 → 0.0868` (`1.796×`) | `0.1527 → 0.0890` (`1.716×`) | **`+0.0054 ± 0.0008`** |
| A1 `D3_cities` (`10/20`) | `54.3 / 53.6` | `525.1 / 525.4` | `0.1277 → 0.0824` (`1.549×`) | `0.1171 → 0.0813` (`1.441×`) | **`+0.0094 ± 0.0005`** |
| A1 `D4_languages` (`10/20`) | `12.1 / 12.4` | `604.3 / 604.1` | `0.1709 → 0.0707` (`2.419×`) | `0.1740 → 0.1011` (`1.720×`) | **`+0.0274 ± 0.0016`** |
| A1 `D5_products` (`10/20`) | `37.2 / 37.9` | `556.8 / 555.6` | `0.1306 → 0.0700` (`1.866×`) | `0.1235 → 0.0820` (`1.507×`) | **`+0.0191 ± 0.0009`** |
| A2 `CNS` (`10/20`) | `13.9 / 13.8` | `175.5 / 175.5` | `0.2086 → 0.1008` (`2.069×`) | `0.2078 → 0.1097` (`1.893×`) | **`+0.0097 ± 0.0006`** |
| A2 `anti_infective` (`10/20`) | `13.9 / 13.8` | `175.5 / 175.5` | `0.2117 → 0.0997` (`2.123×`) | `0.2121 → 0.1143` (`1.856×`) | **`+0.0142 ± 0.0006`** |
| A2 `immune_inflam` (`10/17`) | `30.4 / 30.3` | `153.1 / 153.4` | `0.2068 → 0.1326` (`1.560×`) | `0.2055 → 0.1375` (`1.494×`) | **`+0.0063 ± 0.0007`** |
| A2 `cardio_renal_hema` (`8/12`) | `35.5 / 35.6` | `150.7 / 150.7` | `0.2069 → 0.1447` (`1.430×`) | `0.1999 → 0.1385` (`1.443×`) | `+0.0008 ± 0.0006` |

**Honest Synthesis of Experiment A:**
1. On 2D drugs (`A2`), `raw_kernel_novelty` (`0.8626`) decisively outperforms projected-manifold `sm_static_eps1` (`0.6253`). The stage-by-stage ablation shows the sharpest AUROC drop occurs when the degree-normalized query row passes through the resolvent-weighted operator (`raw_knn_degree_novelty = 0.7606` → `prenorm_resolvent_radius_novelty = 0.5589`, combining degree scaling and resolvent spectral weighting), rather than during final spherical L2 normalization.
2. Conversely, on `D3_cities` (`A1`), where held-out cities share high raw TF-IDF overlap with seen countries (`raw_kernel = 0.4171`), Mahalanobis precision $P_0$ detects the under-populated spectral directions of $Z_0$ (`0.7220`, `Δ = +0.3049`, `p_holm12 ≤ 0.0060`).
3. With true stream-position matching (`Mean Head Pos` and `Mean Tail Pos` aligned within `≤ 1.2` stream steps across 150 permutations), online Sherman–Morrison exhibits consistent positive excess OOD adaptation (`DiD_pm > 6 SE`) on **7 of 8 folds**, while lowering global static OOD AUROC on 100% of permutations because it assimilates repeat OOD arrivals into $P_t$.

**A3 (`ratio_margin_score` Diagnostic):** Across all `628` seen-domain held-out 5-LLM items (`5` domains), nearest-centroid domain accuracy is `75.16%`, cosine `ratio_margin_score` achieves **`0.7780` AUROC** for correctness prediction, and maximum scale-invariance error (`7.3 * z`, `0.19 * centroids`) across all 628 items is **`4.441e-16`**.

---

## 3. Experiment B — Zero-NN Active Anchor Selection for 5-LLM Procrustes Alignment

### Protocol
- **Dataset:** Real 5-LLM CounterFact World Graph (`n_tr = 900` anchor pool, `n_ho = 629` held-out entities, `C = 118` held-out object clusters, 5 real LLMs: `Llama-3-8B L7`, `Qwen2.5-7B L8`, `Gemma-2-9B L12`, `Mistral-7B L9`, `Falcon3-7B L6`).
- **Zero-LLM Selection Discipline:** Every selector operates strictly on the pure-physics anchor atlas $Z_0 \in (S^{255})^{900}$ or its pure-physics top-64 PCA chart $Z_{p,0} \in (S^{63})^{900}$. **Zero LLM activations or labels are touched during selection.**
- **Two Evaluation Protocols:**
  - **Protocol B1 (E7b-exact Unpaired PCA `d_proj = 64` + `N` labeled pairs):** Unpaired SVD of all 900 `Z_tr` and all 900 `H_tr` (zero correspondence), then rigid `orthogonal_procrustes` fit strictly on the `N` selected pairs. Full `N = 900` reference: `Top-1 = 9.76%`, `Top-10 = 48.68%`, `MRR = 0.2202`. **Ill-posedness note (`P2-2`):** At `N = 16` and `N = 32` (`N < d_proj = 64`), the $64 \times 64$ Procrustes fit is underdetermined on the `64 - N` unseen directions (resolved arbitrarily by LAPACK SVD convention); primary conclusions therefore focus on the well-posed regime `N ∈ {64, 128, 256}` alongside Protocol B2.
  - **Protocol B2 (Pure Labeled-Only `LivingPlatonicManifold.attach_compass`, zero unlabeled `H_tr`):** Fits both PCA charts and $R_0$ strictly from the `N` labeled pairs, clamping effective rank to **`d_eff = min(64, N - 1) = 15` (`N=16`), `31` (`N=32`), `63` (`N=64`), `64` (`N=128`), and `64` (`N=256`)** equally across all methods. Full `N = 900` reference: `Top-1 = 9.76%`, `Top-10 = 48.68%`, `MRR = 0.2202`.
- **Fair Chart-Matched 10-Seed Controls (`P1-3`):** Across 10 paired seeds (`20260..20269`), we evaluate four strong randomized/start-paired baselines directly on `Zp64`: `random_uniform`, `leverage_sampling_zp64` (standard sampling without replacement proportional to exact chart leverage $\|U_{z,64}[i]\|_2^2$), `kmeanspp_zp64` ($D^2$ diversity sampling on $S^{63}$), and `farthest_point_cosine` (greedy k-center on $S^{63}$). Deterministic top-$k$ leverage variants (`leverage_zp64_topk_det`, `leverage_spectral_topk_det`, `leverage_ridge_topk_det`) are retained separately as known-weak non-sampling controls.

### Table B1: Protocol B1 (Unpaired PCA `d_proj = 64` + `N` Labeled Anchors, 5-LLM Mean ± SD over 10 Seeds)

| Budget `N` (B1 status; $\rho_{\text{ld,T10}}$) | Method (Selection Space) | Top-1 (%) | Top-10 (%) | MRR | $\log\det(I_{64} + Z_{p,S}^\top Z_{p,S})$ | Domains / Objects |
|---:|---|---:|---:|---:|---:|---:|
| `16` *(underdet.; `0.8662`)* | `random_uniform` | `1.29 ± 0.16` | `9.25 ± 1.13` | `0.0437 ± 0.0040` | `10.63` | `4.00 / 12.60` |
| `16` | `leverage_sampling_zp64` (`Zp64`) | `1.31 ± 0.35` | `9.41 ± 1.47` | `0.0440 ± 0.0066` | `10.62` | `3.90 / 12.60` |
| `16` | `kmeanspp_zp64` (`Zp64`) | `1.37 ± 0.31` | `9.50 ± 1.96` | `0.0450 ± 0.0076` | `10.69` | `3.80 / 11.80` |
| `16` | `max_surprise_sm_eps01` (`Zp64`) | `1.51 ± 0.25` | `10.03 ± 0.96` | `0.0473 ± 0.0040` | `11.07` | `3.90 / 12.10` |
| `16` | `max_surprise_sm_eps1` (`Zp64`) | `1.50 ± 0.25` | `9.85 ± 1.06` | `0.0468 ± 0.0044` | `11.07` | `4.00 / 12.10` |
| `16` | `max_surprise_sm_eps10` (`Zp64`) | `1.53 ± 0.27` | `9.86 ± 1.05` | `0.0471 ± 0.0044` | `11.07` | `4.00 / 12.20` |
| `16` | `farthest_point_cosine` (`Zp64`) | `1.52 ± 0.35` | **`11.04 ± 1.20`** | **`0.0507 ± 0.0057`** | `10.93` | `4.00 / 12.50` |
| `16` | `leverage_zp64_topk_det` (`Zp64`, det) | **`1.59`** | `8.68` | `0.0425` | `9.50` | `4.00 / 10.00` |
| `16` | `leverage_spectral_topk_det` (`K_tt`, det) | `1.11` | `6.93` | `0.0361` | `9.02` | `4.00 / 11.00` |
| `16` | `leverage_ridge_topk_det` (`K_+`, det) | `1.14` | `7.00` | `0.0352` | `8.90` | `3.00 / 10.00` |
| `16` | `ablation_sm_eps1_Z256` (`Z256`) | `1.26 ± 0.22` | `8.67 ± 1.20` | `0.0418 ± 0.0049` | `10.54` | `3.90 / 13.60` |
| `16` | `ablation_fps_Z256` (`Z256`) | `1.53 ± 0.26` | `10.19 ± 0.93` | `0.0483 ± 0.0035` | `10.83` | `4.10 / 12.50` |
| `32` *(underdet.; `0.9072`)* | `random_uniform` | `2.33 ± 0.36` | `15.66 ± 1.96` | `0.0703 ± 0.0066` | `20.15` | `4.60 / 21.80` |
| `32` | `leverage_sampling_zp64` (`Zp64`) | `2.34 ± 0.37` | `14.90 ± 1.39` | `0.0678 ± 0.0061` | `20.21` | `3.90 / 19.70` |
| `32` | `kmeanspp_zp64` (`Zp64`) | `2.31 ± 0.29` | `14.68 ± 1.23` | `0.0681 ± 0.0049` | `20.44` | `4.40 / 21.10` |
| `32` | `max_surprise_sm_eps01` (`Zp64`) | `2.98 ± 0.40` | **`19.20 ± 1.60`** | **`0.0850 ± 0.0061`** | `22.00` | `4.20 / 21.30` |
| `32` | `max_surprise_sm_eps1` (`Zp64`) | **`3.00 ± 0.35`** | `18.64 ± 1.06` | `0.0839 ± 0.0048` | **`22.01`** | `4.10 / 21.20` |
| `32` | `max_surprise_sm_eps10` (`Zp64`) | `2.96 ± 0.18` | `19.03 ± 0.99` | `0.0847 ± 0.0032` | `22.00` | `4.00 / 20.80` |
| `32` | `farthest_point_cosine` (`Zp64`) | `2.73 ± 0.35` | `18.26 ± 0.63` | `0.0813 ± 0.0037` | `21.74` | `4.10 / 22.20` |
| `32` | `leverage_zp64_topk_det` (`Zp64`, det) | `2.13` | `12.40` | `0.0596` | `17.70` | `4.00 / 20.00` |
| `32` | `leverage_spectral_topk_det` (`K_tt`, det) | `1.75` | `11.54` | `0.0542` | `16.48` | `4.00 / 19.00` |
| `32` | `leverage_ridge_topk_det` (`K_+`, det) | `1.56` | `9.25` | `0.0449` | `16.77` | `4.00 / 23.00` |
| `32` | `ablation_sm_eps1_Z256` (`Z256`) | `2.41 ± 0.23` | `14.91 ± 1.21` | `0.0698 ± 0.0043` | `19.79` | `4.00 / 23.00` |
| `32` | `ablation_fps_Z256` (`Z256`) | `2.67 ± 0.26` | `16.94 ± 1.73` | `0.0771 ± 0.0064` | `20.67` | `4.10 / 21.00` |
| `64` *(well-posed; `0.9597`)* | `random_uniform` | `3.87 ± 0.46` | `23.49 ± 2.00` | `0.1037 ± 0.0071` | `36.65` | `4.80 / 35.10` |
| `64` | `leverage_sampling_zp64` (`Zp64`) | `4.31 ± 0.43` | `25.28 ± 1.13` | `0.1122 ± 0.0060` | `37.39` | `4.30 / 31.80` |
| `64` | `kmeanspp_zp64` (`Zp64`) | `3.97 ± 0.63` | `24.17 ± 2.35` | `0.1070 ± 0.0107` | `37.35` | `4.70 / 33.10` |
| `64` | `max_surprise_sm_eps01` (`Zp64`) | `4.79 ± 0.41` | `28.86 ± 1.50` | `0.1269 ± 0.0073` | `41.76` | `4.50 / 35.10` |
| `64` | `max_surprise_sm_eps1` (`Zp64`) | `4.88 ± 0.45` | `28.82 ± 1.66` | `0.1276 ± 0.0072` | **`41.80`** | `4.60 / 35.10` |
| `64` | `max_surprise_sm_eps10` (`Zp64`) | **`5.09 ± 0.56`** | **`29.18 ± 1.38`** | **`0.1297 ± 0.0078`** | **`41.80`** | `4.60 / 34.80` |
| `64` | `farthest_point_cosine` (`Zp64`) | `4.50 ± 0.49` | `26.73 ± 1.13` | `0.1184 ± 0.0065` | `40.57` | `4.40 / 36.20` |
| `64` | `leverage_zp64_topk_det` (`Zp64`, det) | `3.47` | `20.13` | `0.0938` | `34.40` | `4.00 / 29.00` |
| `64` | `leverage_spectral_topk_det` (`K_tt`, det) | `3.08` | `16.92` | `0.0809` | `30.42` | `4.00 / 36.00` |
| `64` | `leverage_ridge_topk_det` (`K_+`, det) | `2.61` | `17.74` | `0.0756` | `30.51` | `4.00 / 41.00` |
| `64` | `ablation_sm_eps1_Z256` (`Z256`) | `4.35 ± 0.33` | `24.32 ± 1.22` | `0.1109 ± 0.0039` | `36.30` | `4.40 / 38.70` |
| `64` | `ablation_fps_Z256` (`Z256`) | `4.23 ± 0.37` | `25.27 ± 1.23` | `0.1121 ± 0.0058` | `37.46` | `4.20 / 35.50` |
| `128` *(well-posed; `0.8881`)* | `random_uniform` | `5.59 ± 0.47` | `31.99 ± 1.20` | `0.1405 ± 0.0057` | `61.81` | `4.80 / 56.30` |
| `128` | `leverage_sampling_zp64` (`Zp64`) | `6.26 ± 0.30` | `33.65 ± 1.13` | `0.1503 ± 0.0031` | `63.98` | `4.80 / 49.90` |
| `128` | `kmeanspp_zp64` (`Zp64`) | `6.02 ± 0.56` | `33.06 ± 0.92` | `0.1463 ± 0.0063` | `63.74` | `4.90 / 52.50` |
| `128` | `max_surprise_sm_eps01` (`Zp64`) | `6.59 ± 0.48` | `36.13 ± 1.18` | `0.1609 ± 0.0058` | `68.58` | `5.00 / 51.40` |
| `128` | `max_surprise_sm_eps1` (`Zp64`) | `6.78 ± 0.37` | `36.34 ± 0.70` | `0.1618 ± 0.0048` | **`68.64`** | `5.00 / 52.70` |
| `128` | `max_surprise_sm_eps10` (`Zp64`) | **`6.84 ± 0.33`** | **`36.79 ± 0.88`** | **`0.1642 ± 0.0039`** | `68.63` | `5.00 / 54.20` |
| `128` | `farthest_point_cosine` (`Zp64`) | `5.99 ± 0.43` | `33.15 ± 1.12` | `0.1473 ± 0.0050` | `65.46` | `5.00 / 52.70` |
| `128` | `leverage_zp64_topk_det` (`Zp64`, det) | `5.44` | `27.95` | `0.1287` | `58.86` | `5.00 / 40.00` |
| `128` | `leverage_spectral_topk_det` (`K_tt`, det) | `4.96` | `25.60` | `0.1155` | `53.72` | `4.00 / 60.00` |
| `128` | `leverage_ridge_topk_det` (`K_+`, det) | `4.96` | `26.87` | `0.1218` | `55.01` | `5.00 / 61.00` |
| `128` | `ablation_sm_eps1_Z256` (`Z256`) | `5.88 ± 0.36` | `34.11 ± 0.93` | `0.1486 ± 0.0039` | `62.07` | `4.90 / 54.60` |
| `128` | `ablation_fps_Z256` (`Z256`) | `6.00 ± 0.35` | `33.53 ± 1.12` | `0.1476 ± 0.0044` | `62.15` | `4.50 / 57.20` |
| `256` *(well-posed; `0.6923`)* | `random_uniform` | `7.54 ± 0.55` | `39.17 ± 1.32` | `0.1755 ± 0.0068` | `95.98` | `5.00 / 81.20` |
| `256` | `leverage_sampling_zp64` (`Zp64`) | `7.81 ± 0.31` | `40.26 ± 0.86` | `0.1815 ± 0.0042` | `98.97` | `4.90 / 76.50` |
| `256` | `kmeanspp_zp64` (`Zp64`) | `7.44 ± 0.18` | `40.08 ± 0.85` | `0.1771 ± 0.0036` | `96.28` | `5.00 / 81.00` |
| `256` | `max_surprise_sm_eps01` (`Zp64`) | **`8.49 ± 0.33`** | **`41.74 ± 0.68`** | **`0.1901 ± 0.0034`** | `101.96` | `5.00 / 75.30` |
| `256` | `max_surprise_sm_eps1` (`Zp64`) | `8.26 ± 0.52` | `41.49 ± 0.54` | `0.1888 ± 0.0053` | `101.97` | `5.00 / 76.40` |
| `256` | `max_surprise_sm_eps10` (`Zp64`) | `8.22 ± 0.43` | `41.63 ± 0.92` | `0.1880 ± 0.0047` | **`102.00`** | `5.00 / 79.90` |
| `256` | `farthest_point_cosine` (`Zp64`) | `7.73 ± 0.53` | `39.57 ± 0.90` | `0.1779 ± 0.0058` | `96.26` | `5.00 / 80.20` |
| `256` | `leverage_zp64_topk_det` (`Zp64`, det) | `6.71` | `35.68` | `0.1586` | `97.52` | `5.00 / 71.00` |
| `256` | `leverage_spectral_topk_det` (`K_tt`, det) | `5.91` | `34.88` | `0.1516` | `91.05` | `5.00 / 85.00` |
| `256` | `leverage_ridge_topk_det` (`K_+`, det) | `5.98` | `33.04` | `0.1496` | `88.37` | `5.00 / 84.00` |
| `256` | `ablation_sm_eps1_Z256` (`Z256`) | `7.78 ± 0.34` | `40.84 ± 1.04` | `0.1818 ± 0.0037` | `95.70` | `5.00 / 84.00` |
| `256` | `ablation_fps_Z256` (`Z256`) | `7.62 ± 0.58` | `40.31 ± 1.05` | `0.1787 ± 0.0077` | `94.70` | `5.00 / 87.80` |

### Table B1-PerLLM: 5/5 Individual LLM Consistency at `N = 64` and `N = 128` (Protocol B1 Top-10 %)

| Budget `N` | Method | `Llama-3-8B` | `Qwen2.5-7B` | `Gemma-2-9B` | `Mistral-7B` | `Falcon3-7B` |
|---:|---|---:|---:|---:|---:|---:|
| `64` | `random_uniform` | `25.93` | `21.43` | `25.47` | `24.98` | `19.63` |
| `64` | `leverage_sampling_zp64` | `28.50` | `21.88` | `27.46` | `26.29` | `22.26` |
| `64` | `kmeanspp_zp64` | `27.44` | `21.37` | `26.04` | `26.33` | `19.68` |
| `64` | `farthest_point_cosine` | `30.10` | `23.85` | `28.90` | `27.69` | `23.11` |
| `64` | `max_surprise_sm_eps1` | **`32.47`** | **`25.71`** | **`31.34`** | **`29.65`** | **`24.95`** |
| `128` | `random_uniform` | `35.77` | `28.62` | `34.55` | `34.02` | `27.01` |
| `128` | `leverage_sampling_zp64` | `37.93` | `29.19` | `36.28` | `35.38` | `29.47` |
| `128` | `kmeanspp_zp64` | `37.95` | `28.74` | `35.93` | `35.28` | `27.41` |
| `128` | `farthest_point_cosine` | `37.15` | `28.31` | `36.49` | `35.99` | `27.79` |
| `128` | `max_surprise_sm_eps1` | **`41.13`** | **`31.11`** | **`39.29`** | **`38.33`** | **`31.86`** |

### Table B2: Protocol B2 (Pure Labeled-Only `LivingPlatonicManifold.attach_compass`, Zero Unlabeled `H_tr`, Top-10 %)

| Budget `N` (`d_eff`) | `random_uniform` | `LevSamp (Zp64)` | `KM++ (Zp64)` | `SM (0.1)` | `SM (1.0)` | `SM (10)` | `FPS (Zp64)` | `LevZp TopK` | `SM (Z256)` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `16` (`15`) | `9.00 ± 1.19` | `9.47 ± 1.06` | `8.33 ± 1.94` | `10.92 ± 0.94` | `10.76 ± 1.04` | `10.65 ± 1.07` | **`11.11 ± 1.32`** | `8.52` | `8.04 ± 0.88` |
| `32` (`31`) | `15.29 ± 1.66` | `14.88 ± 1.26` | `14.39 ± 1.29` | **`19.17 ± 1.54`** | `19.11 ± 1.22` | `19.04 ± 1.30` | `17.71 ± 1.67` | `13.77` | `13.65 ± 1.18` |
| `64` (`63`) | `23.55 ± 1.70` | `24.87 ± 1.41` | `23.30 ± 2.55` | **`28.77 ± 1.88`** | `28.19 ± 1.94` | `28.41 ± 2.06` | `27.59 ± 2.24` | `19.08` | `23.76 ± 1.26` |
| `128` (`64`) | `27.73 ± 1.71` | `30.60 ± 1.29` | `28.61 ± 1.28` | `31.65 ± 1.55` | `31.83 ± 1.37` | **`31.97 ± 1.31`** | `26.98 ± 1.18` | `25.28` | `27.48 ± 1.26` |
| `256` (`64`) | `32.07 ± 1.32` | `33.65 ± 1.17` | `31.89 ± 1.24` | `34.52 ± 0.93` | `34.23 ± 1.38` | **`34.63 ± 0.97`** | `27.80 ± 1.91` | `32.05` | `30.22 ± 1.18` |

### Table B-Stats: Primary Fair 10-Seed Object-Cluster Paired Tests (`C = 118`, `n_perm = 10,000`, Unified `Holm-20` per Protocol)

*(Monte Carlo floor: `p_2s ≥ 1/10001 ≈ 0.0001`, `p_holm20 ≥ 0.0020`.)*

| Contrast (`SM(eps0=1.0)` minus Fair Control) | Protocol B1 `Δ` (pp) [95% CI] | B1 `p_2s` / `p_holm20` | Protocol B2 `Δ` (pp) [95% CI] | B2 `p_2s` / `p_holm20` |
|---|---:|---:|---:|---:|
| `N=16` vs. `random_uniform` | `+0.61 [-1.27, +2.77]` | `0.5898 / 1.0000` | `+1.76 [-0.23, +3.85]` | `0.1358 / 0.9505` |
| `N=16` vs. `leverage_sampling_zp64` | `+0.44 [-1.16, +2.15]` | `0.6785 / 1.0000` | `+1.29 [-0.48, +3.05]` | `0.2081 / 1.0000` |
| `N=16` vs. `kmeanspp_zp64` | `+0.36 [-1.16, +2.02]` | `0.6607 / 1.0000` | **`+2.43 [+1.05, +3.85]`** | `0.0022 / 0.0286` |
| `N=16` vs. `farthest_point_cosine` | `-1.19 [-2.62, +0.34]` | `0.2054 / 1.0000` | `-0.35 [-1.43, +0.80]` | `0.5690 / 1.0000` |
| `N=32` vs. `random_uniform` | `+2.98 [+0.11, +5.95]` | `0.0689 / 0.4823` | `+3.82 [+1.16, +6.72]` | `0.0099 / 0.1188` |
| `N=32` vs. `leverage_sampling_zp64` | `+3.74 [+0.72, +7.12]` | `0.0310 / 0.2646` | **`+4.23 [+1.61, +7.23]`** | `0.0012 / 0.0180` |
| `N=32` vs. `kmeanspp_zp64` | `+3.96 [+0.96, +7.43]` | `0.0219 / 0.2190` | `+4.72 [+1.56, +7.71]` | `0.0136 / 0.1496` |
| `N=32` vs. `farthest_point_cosine` | `+0.38 [-1.69, +2.76]` | `0.7812 / 1.0000` | `+1.40 [-0.75, +3.35]` | `0.2351 / 1.0000` |
| `N=64` vs. `random_uniform` | **`+5.33 [+3.50, +7.50]`** | `≤0.0001 / ≤0.0020` | **`+4.65 [+2.62, +6.88]`** | `0.0003 / 0.0057` |
| `N=64` vs. `leverage_sampling_zp64` | **`+3.54 [+1.74, +5.69]`** | `0.0002 / 0.0032` | **`+3.32 [+1.38, +5.48]`** | `0.0008 / 0.0136` |
| `N=64` vs. `kmeanspp_zp64` | **`+4.65 [+2.75, +7.10]`** | `≤0.0001 / ≤0.0020` | **`+4.89 [+2.47, +7.72]`** | `≤0.0001 / ≤0.0020` |
| `N=64` vs. `farthest_point_cosine` | `+2.09 [+0.65, +3.85]` | `0.0105 / 0.1155` | `+0.60 [-1.04, +2.24]` | `0.4833 / 1.0000` |
| `N=128` vs. `random_uniform` | **`+4.35 [+2.80, +6.00]`** | `≤0.0001 / ≤0.0020` | **`+4.10 [+2.07, +6.11]`** | `0.0008 / 0.0136` |
| `N=128` vs. `leverage_sampling_zp64` | **`+2.69 [+1.29, +4.15]`** | `0.0002 / 0.0032` | `+1.23 [-0.36, +2.99]` | `0.1520 / 0.9505` |
| `N=128` vs. `kmeanspp_zp64` | **`+3.28 [+1.82, +5.08]`** | `≤0.0001 / ≤0.0020` | `+3.21 [+0.72, +5.80]` | `0.0162 / 0.1620` |
| `N=128` vs. `farthest_point_cosine` | **`+3.20 [+1.61, +5.22]`** | `0.0002 / 0.0032` | **`+4.85 [+2.49, +7.43]`** | `0.0003 / 0.0057` |
| `N=256` vs. `random_uniform` | **`+2.32 [+0.90, +3.91]`** | `0.0014 / 0.0182` | `+2.15 [-0.27, +4.71]` | `0.1182 / 0.9455` |
| `N=256` vs. `leverage_sampling_zp64` | `+1.23 [+0.32, +2.33]` | `0.0080 / 0.0960` | `+0.58 [-1.19, +2.37]` | `0.5393 / 1.0000` |
| `N=256` vs. `kmeanspp_zp64` | `+1.41 [+0.28, +2.55]` | `0.0294 / 0.2646` | `+2.34 [+0.03, +4.56]` | `0.0678 / 0.6101` |
| `N=256` vs. `farthest_point_cosine` | `+1.92 [-0.17, +4.08]` | `0.0835 / 0.5010` | **`+6.43 [+2.90, +10.27]`** | `0.0020 / 0.0280` |

- **Hash-Seed-Deterministic Index-0 Check (`select_max_surprise_subset(Zp_tr, N, eps0=1.0)` directly):** On Protocol B1, index-0 `sm_eps1` scores `11.29%` (`N=16`), `18.41%` (`N=32`), `28.93%` (`N=64`), `34.94%` (`N=128`), and `40.83%` (`N=256`) vs. index-0 `fps` `10.49% / 19.55% / 26.26% / 34.21% / 38.38%`.

---

## 4. Hard Boundaries & Formal Lean 4 Scope

1. **Formal vs. Empirical Scope:** The Lean 4 modules cited in `zero_nn/living_manifold.py` (`CausalBurgShermanMorrison.lean`, `IsotropySNRTradeoffLaws.lean`, `ScaleInvariantActiveProbingLaws.lean`, `SpectralLoheNystromDuality.lean`, `PlatonicProcrustes.lean`, `ZeroNNFrontierTheorems.lean`) formalize exact finite-dimensional algebraic, spectral, and determinant-telescoping identities (`root := .mathematics`, plus the spine-rooted `SU(2)` static gradient bridge). Specifically:
   - `PlatonicProcrustes.lean` formalizes `orthogonal_procrustes_optimal` and `exists_orthogonal_procrustes_minimizer`.
   - `ScaleInvariantActiveProbingLaws.lean` (Module 17) directly formalizes `scale_invariant_sep_ratio` and the Apollonius ball-separation rule; top-1/top-2 cosine-affinity and $d_2/d_1$ ratios in `ratio_margin_score` are heuristics motivated by the same positive-scale invariance principle.
   - `SpectralLoheNystromDuality.lean` formalizes full-spectrum mass-constrained resolvent optimality; `solve_tikhonov_resolvent` uses top-$D$ positive truncation with $\tau = \lambda_{\text{top}} + \delta$.
   - None of these Lean modules formalizes empirical OOD AUROC, downstream LLM retrieval accuracy, or specific numerical warning thresholds.
2. **When to Use vs. Not Use Each Mechanism:**
   - **Use `LivingPlatonicManifold` + `frozen_resolvent`** when you want exact `0.0`-anchor-drift, `0.0`-batch-inter-query-drift, sub-millisecond (`~0.16–0.21 ms/item`) online embedding into a frozen spectral atlas behind a frozen orthogonal Procrustes compass $R_0$.
   - **Use `select_max_surprise_subset` on the target Procrustes chart (`Zp_d`)** when selecting minimal labeled anchor budgets (`N ≈ d` to `2d`) to break $O(d)$ Procrustes symmetry across external representation spaces—delivering **`+4.10` to `+5.33 pp`** over uniform random sampling (Holm-20 significant on both B1 and B2 at `N = 64, 128`), **`+1.23` to `+3.54 pp`** over randomized leverage sampling (Holm-20 significant on B1 at `N = 64, 128` and B2 at `N = 64`), **`+3.21` to `+4.89 pp`** over k-means++ (Holm-20 significant on B1 at `N = 64, 128` and B2 at `N = 64`), and **`+0.60` to `+4.85 pp`** over farthest-point sampling (Holm-20 significant at `N = 128` on both protocols: `+3.20 pp` B1, `+4.85 pp` B2; plus `+6.43 pp` on B2 at `N = 256 = 4d`), with zero neural networks and zero target labels during selection.
   - **Do NOT replace raw kernel distance (`1 - max_j K_raw`) with projected-sphere Sherman–Morrison surprise for static OOD detection** on domains (like 2D ChEMBL drug scaffolds) where degree-normalized resolvent projection removes raw-similarity magnitude; if static OOD detection is the goal, retain the raw kernel similarity / degree alongside $I_0$.
3. **Exploratory Scope:** All 5-LLM results are on one world-knowledge corpus (`CounterFact`, `N = 1,529`) and 5 open-weights 7B–9B models; all molecular results are on one 408-drug ChEMBL cohort. Generalization to other corpora, modalities, or larger scales remains to be tested.
