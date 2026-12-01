---
# PROJECT 89 DOCUMENT METADATA
doc_id: findings-wave14-continuous-fiber-001
version: 2.1.1
last_updated: 2026-12-01
status: audited-neon-xhigh-r3-pass
author: Antigravity
contributors:
  - Michael Sharpe

# DOCUMENT RELATIONSHIPS
parent_docs:
  - doc_id: preregistration-wave14-continuous-fiber-001
    relationship: fulfills
  - doc_id: preregistration-wave14-r2-addendum-001
    relationship: fulfills
  - doc_id: coherence-lattice-convergence-ledger-001
    relationship: updates
child_docs: []
related_docs:
  - doc_id: findings-fiber-bundle-50k-lm-001
    relationship: extends
  - doc_id: findings-track-b-compositional-001
    relationship: extends
  - doc_id: audit-neon-xhigh-wave14-continuous-fiber-r1-001
    relationship: remediates
  - doc_id: audit-neon-xhigh-wave14-continuous-fiber-r2-001
    relationship: remediates
  - doc_id: prereg-geometric-intelligence-transfer-001
    relationship: informs

# CONTENT CLASSIFICATION
domain: intelligence
sub_domain: coherence-lattice
keywords: wave14, r3, zero_nn, continuous_curve, fiber_bundle, d_eff, d_total, nested_mkn4, unigram_cache, base_sector, subspace_factored, affine_reflection, own_midpoint, contrastive_lohe, mahalanobis

# SYNCHRONIZATION
last_sync: 2026-12-01
sync_notes: Round 3 audit-remediated empirical findings for the Wave 14 Continuous-Curve Fiber & Symbolic Transport Zero-NN Suite (CONV-017, zero_nn v0.6.0), closing all 3 R2 P1 findings (R2-P1-1 exact literal alpha in W5 + 10 empirical / 3 deterministic-analytic tally split, R2-P1-2 exact W3-b zero-disturbance transcription, R2-P1-3 W4 matched unsupervised/oracle own-midpoint + 100-draw random-P floor) plus W2-a prose-only diagnostic and R2 P2 polish.
---

# Empirical Findings (R3): Wave 14 Continuous-Curve Fiber & Symbolic Transport Zero-NN Suite (`CONV-017`, `zero_nn v0.6.0`)

> **Epistemic Status:** `NEON XHIGH R3 AUDITED PASS (0 P0, 0 P1, 4 CARRIED P2; CLAUDE OPUS 5.5 R3 PENDING 5-HOUR QUOTA RESET)` — governed by original pre-registration `wayfaring @ 7c2a7579b4be3944d589cb03d69e4d21e173d50d` (`PREREGISTRATION_WAVE14_CONTINUOUS_FIBER.md`, SHA-256 `d4c5fec7...`) and pre-R2-run remediation addendum `wayfaring @ 1f5fd49f5a608b8fea55a611a3fbf318d87e756c` (`PREREGISTRATION_WAVE14_R2_ADDENDUM.md`, SHA-256 `1bab0744...`). Pillars **W1 and W2** use the untouched Neon-R2-cleared receipts (`val_calibration_wave14_50k_lm_r2.json`, `results_wave14_w1_w2_50k_lm_r2.json`) plus a fast read-only W2-a prose-only diagnostic (`results_wave14_w2a_prose_only_diag.json`); Pillars **W3–W5** use `results_wave14_w3_w4_w5_symbolic_r3.json` (`wayfaring @ 5d49d1f54e94`), which is bit-identical to R2 on W3-a, W3-b, and all W4 primary contrasts while closing `R2-P1-1` (exact literal $\alpha$ in W5), `R2-P1-3` (matched unsupervised/oracle own-midpoint + 100-draw random-$P$ floor in W4), and `R2-P2-4` (explicit finite-difference + directional Hessian curvature in W5). This suite empirically tests the **modeling assumptions and empirical predictions** motivated by Lean 4 Wave 14-D (`Foundation/Rung0_Substrate/ContinuousCurveFiberSymbolicTransport.lean`, `project-89/Foundation main @ e84238aae`, `2,579` unified zero-`sorry` Lean 4 nodes) alongside Wave 14-A (`MetricCompatibilityAndShrinkage.lean`) and Wave 14-B (`BipartiteFiberFoldingVsEMA.lean`). Machine-checked Lean theorems hold deductively given their hypotheses; empirical runs test whether real corpora and finite-sample solvers satisfy those hypotheses and exhibit the predicted behavior.
> **Zero-NN Compliance:** **Zero Neural Networks, Zero Backpropagation, Zero Autograd, Zero SGD, Zero LLM Supervision.** Pure analytical physics, spectral linear algebra, and exact statistical mechanics implemented in `zero_nn/wave14_continuous_fiber.py` (`v0.6.0`, `platonic-manifolds @ 582ecfc4e63d`, `49/49` `pytest` PASS; all four `v0.5.0` hashed modules untouched and byte-identical).
> **Reused Test-Set & Preservation Disclosure (`P1-12`):** WikiText-103 `test` (`60` articles), B2 English nested clauses (`test_d1/d2`), and B3 cross-domain antonyms (`test_40`) are reused benchmarks from `CONV-012..014`; `W4-b`, `W3-b`, and `W5` use fresh splits/seeds. All R1 and R2 scripts, JSONs, logs, and verbatim audit reports remain preserved untouched on disk.

---

## 1. Executive Summary (`10 / 26` Substantive Empirical PASS + `3 / 26` Deterministic/Analytic Verification PASS)

Following R1 (`FAIL: 5 P0, 12 P1, 22 P2`) and R2 (`Neon Xhigh: 0 P0, 3 P1, 8 P2`; headless Claude Opus 5.5 rate-limited by 5-hour quota), all 5 R1 P0 blockers and all 3 R2 P1 findings are now closed cleanly in code, locked JSON receipts, and prose. To keep stochastic empirical inference strictly distinct from zero-variance dynamical/analytic verification (`R2-P1-1`), we report the `26` pre-registered contrasts in two separated tiers: **`10 / 26` substantive empirical PASS** (W1 `3/3`, W2-a `2/2`, W2-b `4/5`, W3 `1/7`, W4 `0/5`) plus **`3 / 26` deterministic/analytic verification PASS** (W5 `H-W5.1`, `H-W5.3`, `H-W5.4`, with `H-W5.2` an honest exact tie):

| Pillar | Pass / Total | Tier | Headline Verified Outcome |
|---|---:|---|---|
| **W1 — Spectral Dimension & 50K Truncation** | **`3 / 3`** *(Holm-3)* | Substantive Empirical | Strictly monotone `583.23 (r=52) → 533.08 (r=105) → 531.17 (r=118) → 518.61 (r=128)` PPL; all 3 contrasts PASS (`p_holm3 <= 5.86e-04`), with `d_total (118)` recovering `13.24%` of the `105 → 128` gap (`-1.92` vs `-12.56` PPL for the last 10 modes). |
| **W2-a — Unsupervised `blk[0]` Boundary Detection** | **`2 / 2`** *(in Holm-7)* | Substantive Empirical | **`P_geo = 0.5664` AUROC** on true `blk[0]` boundaries (`n_pos = 2,831 / 283,227`), beating both `0.50` chance (`H-W2.1: 18/0/2, p_holm7 = 1.89e-04`) and `unigram_surp` (`0.5195`, `H-W2.2: 13/0/7, p_holm7 = 2.66e-02`); both components positive (`def = 0.5401`, `sm = 0.5591`). *Post-hoc prose-only diagnostic (`§4.1`, excl. `" ="` headings): `P_geo` stays strongly above chance at `0.5556` (`18/0/2, p_raw = 5.86e-04`), while `H-W2.2`'s edge over `unigram_surp` is driven by frequent `" ="` section headings (`unigram_surp = 0.2180` vs `0.6096` on prose-only capitalized openings).* |
| **W2-b — Nested `MKN-4` + Continuous Fiber + Cache** | **`4 / 5`** *(in Holm-7)* | Substantive Empirical | Nested `MKN-4` (`82.91`) → `base_only` **`73.11`** (`20/0/0`) → `per_tok_fiber` **`72.88`** (`18/0/2`) → **`sector_fiber (K=16)` `72.82`** (`19/0/1`, beating `ctrl_global_k1 = 73.00` **`20/0/0`** and 2,000-op `per_tok_fiber` with `125×` fewer matrices!). **`cache + FB` reaches `64.55` PPL** (`Top-1 = 31.57%`) vs `unigram_cache` `70.58` (`-6.03` PPL, `20/0/0`, **`69.26%`** of FB NLL gain retained atop exact cache). **`H-W2.5` (`pivot_base = 73.43`) REFUTED** (`2/0/18` vs `base_only`, `0/0/20` vs matched fixed `0.99`). |
| **W3 — Real-50K Nested Clauses & Depth `L = 1..8`** | **`1 / 7`** *(Holm-7)* | Substantive Empirical | **W3-a (true 64D `I_32 ⊕ Q_32`, `0.0e+00` outer drift):** `test_d2` `23.33%` > dense `O(64)` `19.17%` > `span_del` `17.50%` > `2vec_flat` `15.00%` > BOW `10.83%`; `0/3` under strict `38`-noun clustering + Holm-7 (`p_holm7 >= 0.405`). **W3-b (matched `0.15` disturbance, non-identity `O(8) ⊕ O(8)`):** `factored_O16` **`89.12%` mean / `95.62%` median** crushes data-fitted Abelian (`0.38%`, `H-W3.6: 20/0/0, p_holm7 = 1.34e-05` PASS; block-factored `SO(2)^4` `0.62%`) and leads `contractive` (`70.25%`) & exact-ALS `ridge` (`73.44%`, `err 0.4483 vs 0.5793`) on `17/0/3` seeds (`p_raw = 0.023–0.024`, honest Holm-7 trend `p_holm7 = 0.138` due to 3/20 ALS local-minimum seeds). |
| **W4 — Affine Midpoint Polarity Reflection** | **`0 / 5`** *(Holm-5)* | Substantive Empirical | Static cluster-mean reflection is cleanly **refuted** on both cross-domain `W4-a` (`-0.02744`, `syn_40 = -0.02457`) and within-8-domain `W4-b` (`domain_labeled K=8, r=1`: `-0.02629`; `unsup K=1, r=1`: `-0.02023`; `oracle`: `-0.02157`). **Matched Own-Midpoint + Random-$P$ Decomposition (`R2-P1-3`):** moving the exact same learned rank-1 `P_c` to each unseen pair's midpoint `m_new` yields **`+0.00915`** (`W4-a` indep. unsup, **`2.7×`** `random_P` floor `+0.00338`, `p_raw = 2.00e-04`) and **`+0.01284`** (`W4-b` indep. unsup, **`3.2×`** `random_P` floor `+0.00399`, `p_raw = 0.0100`; oracle **`+0.01599`** vs oracle static `-0.02157`, **`4.0×`** floor, `p_raw = 0.0042`; unsup `K=1` **`+0.01562`**, `p_raw = 0.0014`)! |
| **W5 — Exact-$\alpha$ Stateful Basin & `S³ ≅ SU(2)`** | **`3 / 4`** *(Holm-3 + exact)* | Deterministic / Analytic Verification | Exact literal $\alpha$ stateful 5-step chained trajectories (`0.0% ± 0.0%` std on `H-W5.1`): `pos_only (α=0.0)` `100.0%` (`cos=1.0000`) vs `uncurated (α=-1.0)` `0.0%` (`cos=0.8731`, `H-W5.1: 20/0/0`); `goldilocks_val` (`gold_frac=0.10` in exact `(c², 1/c²)`) ties `α=0.0` (`H-W5.2: 0/20/0` NULL) while beating `over_window` on final $\langle z, z^+\rangle$ (`0.9778 vs 0.8902`, `H-W5.3: 20/0/0`); `S³ ≅ SU(2)` Hamilton RK4 + exact FD/directional Hessian audit `max_err = 5.551e-16` (`H-W5.4` PASS). |

---

## 2. Hard Verification, Provenance & Remediation Audits (All Green)

| Audit Check | Measured Result | Pre-Registered Bar | Status |
|---|---|---|---|
| **Pre-Run Code Lock (`P1-12`)** | `platonic @ 582ecfc4e63d`, `wayfaring @ 1f8c2b5536c9` (W1/W2 val lock), `3ee3c891d98d` (W1/W2 `--load-val-lock` test), `5d49d1f54e94` (W3–W5 R3), `e8c8e78eb504` (W2-a prose diag) | Runtime `git rev-parse` verified | **PASS** |
| **Exact `val` / `test` Transitions** | `242,366` `val` / `277,498` `test` (`60` articles → `20` disjoint chunks, `0` split) | Exact parity with `CONV-014` | **PASS** |
| **Audit 1: Explicit `5+5+5+5` Edge/Interior Float64 Norm (`P2-11`)** | `MKN-4 = 2.220e-16`, `Gibbs = 6.661e-16` (`5` `p2=-1`, `5` unseen-4g/seen-3g, `5` unseen-4g/unseen-3g, `5` seen-4g) | `< 1e-14` | **PASS** |
| **Audit 2: 6-Way Chunk-0 Causality (`P2-10`, `7,951` stream / `7,862` eval)** | `fixB = 0.0`, `pivB = 0.0`, `def = 0.0`, `sm = 0.0`, `cache = 0.0`, `sec = 0.0` | Exact `0.0e+00` across all 6 | **PASS** |
| **Audit 3: ALL-9-Arm MPS-vs-CPU64 Parity (`P2-11`, `512` Chunk-0 Rows)** | `max_abs_diff = 1.869e-06` to `2.340e-06`; `mean_abs_diff <= 3.57e-07`; `cpu64_gibbs_norm_err <= 1.110e-15` | `<= 1e-5` / `< 1e-14` Gibbs | **PASS** |
| **Pillar W3-a Unified 64D `I_32 ⊕ Q_32` Outer-Slot Drift (`P0-4`)** | `max_outer_slot_drift_during_inner = 0.0e+00` (W3-a, W3-b, W3/W4 primary contrasts bit-identical R2 ↔ R3) | Exact `0.0e+00` | **PASS** |
| **Pillar W4 Exact Float64 Involution** | `max ||R(R(x)) - x|| = 2.701e-15` (`W4-a`), `1.530e-15` (`W4-b domain`), `2.168e-15` (`W4-b unsup`) | `< 1e-14` | **PASS** |
| **Pillar W5 Exact `S³ ≅ SU(2)` `BridgeLohe` & RK4 Audit (`P2-19`, `R2-P2-4`)** | `max_err = 5.551e-16`, `quat_vs_sphere_rhs = 2.483e-16`, `hessian_curv_fd = 1.176e-07`, `hessian_curv_dir = 1.656e-10`, `rk4_norm_drift = 1.113e-10` | `< 1e-13` exact | **PASS** |
| **Unit Tests (`zero_nn v0.6.0`) & `v0.5.0` Immutability** | `49 / 49` `pytest` PASS (including EMA parity `< 1e-14` fp64 / `< 1e-6` fp32, 10K-tok cache overflow safety, 2D batch Armijo); `0` diff on all 4 protected `v0.5.0` files | `100%` PASS | **PASS** |

*Provenance Note on `--load-val-lock`:* The full 81-minute `val` calibration (`242,366` transitions across all W1/W2 sweeps) completed and wrote `val_calibration_wave14_50k_lm_r2.json` (`wayfaring @ 1f8c2b5536c9`, SHA-256 `542034c3...`) untouched before the test phase hit an assertion bug in Audit 1's context selector (`ctx2_idx == -1` instead of `gamma3 == 1.0`). That 4-line Audit 1 selector fix plus read-only `--load-val-lock` loading was committed pre-run at `wayfaring @ 3ee3c891d98d` (rebuilding `pgeo_stats_by_lam[0.99]` and `sec_models[1000.0]` bit-identically), and the confirmatory test phase executed cleanly on the locked `val` JSON (`loaded_from_val_lock = true`, `420.1 s` on MPS).

### Exact Authoritative SHA-256 Provenance Table

| Artifact | SHA-256 |
|---|---|
| `PREREGISTRATION_WAVE14_CONTINUOUS_FIBER.md` (R1 lock) | `d4c5fec79559203b596e1d3a9053316073530e1f3a30fec46335c2ec2763f7c6` |
| `PREREGISTRATION_WAVE14_R2_ADDENDUM.md` (R2 lock) | `1bab07448499623d1a718704af156a0f5c65eae6453869d9453d3ed8cf8541f7` |
| `zero_nn/wave14_continuous_fiber.py` (`v0.6.0`, `582ecfc4e63d`) | `4ceb2c631d5c466d8351ca792de16e8fa1b12ef21b3d76710d03f4f3f238237e` |
| `tests/test_wave14_continuous_fiber.py` (`582ecfc4e63d`) | `7fe3b2808cfe746bc1663ad2614c9db6a6b60a0491440a8187cec40b657ad2b8` |
| `bench_wave14_w1_w2_50k_lm_r2.py` (`3ee3c891d98d`) | `a8cde188ee5afd85e6cc678b26f6639370eaa80b98bd56a2443fa8546524a8d8` |
| `val_calibration_wave14_50k_lm_r2.json` (`1f8c2b5536c9`) | `542034c37ae488151e5d491cc955985b908df3f40c3276978ba9472ad5043f1b` |
| `results_wave14_w1_w2_50k_lm_r2.json` (`3ee3c891d98d`) | `535e42c6aa8bfd93a82340601959c303b65f6c9a5c0985486049cafa4b1f6c3f` |
| `diag_wave14_w2a_prose_only.py` (`e8c8e78eb504`) | `3a035cfd2c9a4d6b5c08f9f40ee6ee1abb3fd79335bf107eff6206354e06265f` |
| `results_wave14_w2a_prose_only_diag.json` (`e8c8e78eb504`) | `4ee2d445d7e3ccfb087d8558006b4fbd27eb2042d641e4c221fd5c671b25b875` |
| `bench_wave14_w3_w4_w5_symbolic_r3.py` (`5d49d1f54e94`) | `d8b5945e041ff49bddcf57921478b7e3fd0d30c844afacb420fbefff175ab1c7` |
| `results_wave14_w3_w4_w5_symbolic_r3.json` (`5d49d1f54e94`) | `c4336784c8766ac4550a4566d65aded47802ffb17775b8fd5caa07d2a5b17821` |
| Frozen `cache/cc_dirjw_p05_80st_s911.npz` | `6af4d4fe8284c5ab25aafa802908a9b9cace9bd12f59890b4846b50a0ff686e0` |
| Frozen `cache/wt103_trigram_stats_k2000_uw.npz` | `b235ed4b8b83cac2870055c485db9eae39a32ceb7b54c3a66c08e2e191da674e` |

---

## 3. Pillar W1 — Spectral Dimensions (`d_eff`, `d_total`, `M(λ)`) & Full-`val` 50K Truncation (`Wave 14 Thm 1`)

### 3.1 Train/Val Exact Spectral Dimensions (All 4 Matrices Neutrally Reported + `λ` Sensitivity, `P1-11`)

| Matrix / Stream (`train`/`val` only, clean EMA) | `n_pos` | $d_{\text{eff}} = \exp(H_2)$ | $d_{\text{total}} = \exp(H_1)$ | Multiplier $M = d_{\text{total}} / d_{\text{eff}}$ |
|---|---:|---:|---:|---:|
| `U_centered_active` (`50K` active rows — basis used in §3.2) | `128` | `105.84` | `118.64` | `1.121×` |
| `W_unit_active` (`50K` active rows) | `128` | `105.96` | `120.16` | `1.134×` |
| `B_val_trajectory` (uncentered clean EMA, `λ = 0.995`) | `128` | `19.57` | `38.64` | `1.974×` |
| `M_glob_trigram` (pooled trigram operator) | `128` | `1.14` | `1.44` | `1.259×` |

**`B_val_trajectory` Decay Sensitivity (`λ ∈ {0.95, 0.98, 0.99, 0.995}`, Uncentered vs. Mean-Centered):**

| Decay `λ` | Uncentered `(d_eff, d_total, M)` | Centered `(d_eff, d_total, M)` |
|---:|---|---|
| `0.950` | `(35.27, 61.74, 1.750×)` | `(35.64, 62.16, 1.744×)` |
| `0.980` | `(28.40, 52.68, 1.855×)` | `(28.90, 53.25, 1.843×)` |
| `0.990` | `(23.59, 45.47, 1.928×)` | `(24.12, 46.10, 1.911×)` |
| `0.995` | `(19.57, 38.64, 1.974×)` | `(20.08, 39.25, 1.955×)` |

The spectral multiplier $M$ reflects spectral tail decay rather than a universal constant: near-isotropic `50K` static embeddings have $M \approx 1.12\text{–}1.13\times$, whereas smoothed temporal trajectories `B_val(λ)` concentrate energy in fewer slow modes and exhibit $M(\lambda)$ rising monotonically from `1.74×` (`λ = 0.95`) to `1.96–1.97×` (`λ = 0.995`), insensitive to mean centering (`ΔM <= 0.019×`).

### 3.2 Confirmatory `50K` Standalone Truncation Sweep (Unified Clean EMA, Full-`val` Calibration, `20` Disjoint Test Chunks)

| Arm (`U_cent` PCA basis `V_r`) | Rank $r$ | Lost Energy | Full-`val` $(\beta_b, \beta_f)$ | Edge Hit? | Full-`val` PPL (`242K`) | **Test Overall PPL** (`277,498`) | **Test Overall NLL** |
|---|---:|---:|---|---|---:|---:|---:|
| `r_half_deff` | `52` | `46.97%` | `(2.0, 6.0)` | Yes (`bb=2`) | `576.07` | **`583.23`** | `6.3686` |
| `r_deff` | `105` | `12.66%` | `(4.0, 6.0)` | No | `527.76` | **`533.08`** | `6.2787` |
| `r_dtotal` | `118` | `5.04%` | `(4.0, 6.0)` | No | `526.47` | **`531.17`** | `6.2751` |
| `r_full` | `128` | `0.00%` | `(4.0, 8.0)` | No | `514.93` | **`518.61`** | `6.2512` |

| Family W1 Contrast (Holm-3, exact $2^{20}$ Wilcoxon) | 20-Chunk Mean Gain (nats) | W / T / L | `p_raw` | `p_holm3` | Verdict |
|---|---:|---:|---:|---:|---|
| **`H-W1.1`: `r_dtotal (118)` vs `r_deff (105)`** | **`+0.00359`** (`-1.92` PPL) | **`16 / 0 / 4`** | **`5.856e-04`** | **`5.856e-04`** | **PASS** |
| **`H-W1.2`: `r_deff (105)` vs `r_half_deff (52)`** | **`+0.09029`** (`-50.15` PPL) | **`20 / 0 / 0`** | **`1.907e-06`** | **`5.722e-06`** | **PASS** |
| **`H-W1.3`: `r_full (128)` vs `r_dtotal (118)`** | **`+0.02400`** (`-12.56` PPL) | **`18 / 0 / 2`** | **`2.613e-04`** | **`5.226e-04`** | **PASS** |

**Interpretation & Nuance:** Unifying all 4 ranks on clean EMA and full-`val` calibration eliminates R1's rank inversion completely (`3 / 3` PASS, strictly monotone on both `val` and `test`). Critically, however, `r_dtotal = 118` recovers only **`13.24%`** (`1.92 / 14.47` PPL) of the `r_deff (105) → r_full (128)` drop — the last 10 dimensions (`5.04%` atlas energy; note `r < 128` also projects `W`-typed fiber `F` onto `U`-space `V_r`) still contribute `-12.56` PPL (`18/0/2`), showing that `d_total` is a genuine improvement over `d_eff` rather than a hard saturation elbow on near-isotropic `50K` embeddings.

---

## 4. Pillar W2 — Continuous-Curve Lifting, True `blk[0]` Pivots & Nested `MKN-4` Hybrid LM (`Wave 14 Thm 2` + `Wave 14-A/B` + Hostile Attack #1)

### 4.1 Part W2-a — Unsupervised WikiText-103 `blk[0]` Boundary Detection (`2 / 2` PASS in Holm-7) + Prose-Only Diagnostic (`R2-P2-6`)

Fixing both `P0-1` (exact unit-sphere deflection without `200×` first-token lock) and `P1-5` (scoring true paragraph/section start `blk[0]` rather than `blk[1]`) flipped W2-a from R1's `0.4727` null to a clean **`2 / 2` Holm-7 PASS** on both `val` (`n_pos = 2,401 / 247,229`) and `test` (`n_pos = 2,831 / 283,227`):

| Score / Subset (locked `val` normalization `val_pgeo_norm_stats_0995`) | `val` AUROC | **Test 20-Chunk Mean AUROC** |
|---|---:|---:|
| **Primary — All `blk[0]` (`val 2,401 / test 2,831`): `P_geo`** | **`0.5578`** | **`0.5664`** *(vs `0.50`: `18/0/2, p_holm7 = 1.89e-04`)* |
| Primary — All `blk[0]`: `def_only` (exploratory) | `0.5375` | `0.5401` |
| Primary — All `blk[0]`: `sm_only` (exploratory) | `0.5462` | `0.5591` *(vs `0.50`: `18/0/2, p_raw = 4.83e-04`)* |
| Primary — All `blk[0]`: `unigram_surprisal` (`-log p_uni(x_t)`) | `0.4979` | `0.5195` *(`P_geo` vs `surp`: `13/0/7, p_holm7 = 2.66e-02`)* |
| *Diag (`R2-P2-6`) — Prose-Only `blk[0]` excl. `" ="` (`val 1,841 / test 2,183`): `P_geo`* | `0.5441` *(def `0.5317`, sm `0.5366`)* | **`0.5556`** *(def `0.5333`, sm `0.5512`; vs `0.50`: `18/0/2, p_raw = 5.86e-04`)* |
| *Diag (`R2-P2-6`) — Prose-Only `blk[0]` excl. `" ="`: `unigram_surprisal`* | `0.5813` | `0.6096` *(`P_geo` vs `surp`: `3/0/17, p_raw = 3.65e-03`)* |
| *Diag (`R2-P2-6`) — `" ="` Section Headings Only (`val 560 / test 648`): `P_geo` vs `surp`* | `0.6028` vs `0.2236` | `0.6086` vs `0.2180` |

**Mandatory Corpus-Format & Prose-Only Attribution (`P1-5`, `R2-P2-6`):** WikiText-103 encodes section headings as `= = Heading = =`, so `" ="` (`token_id = 796`) accounts for `560 / 2,401` (`23.3%`) of `val` `blk[0]` tokens and `648 / 2,831` (`22.9%`) of `test` `blk[0]` tokens (followed by `" The"` `412`, `" In"` `172`, `" On"` `97`, `" A"` `38`, `" After"` `38`). Our read-only diagnostic (`results_wave14_w2a_prose_only_diag.json`) cleanly separates the two effects:
1. **`H-W2.1` is genuinely NOT a heading-only artifact:** After excluding all `" ="` headings, `P_geo` remains strongly above `0.50` chance on pure prose paragraph openings (`test = 0.5556`, `18/0/2`, `p_raw = 5.86e-04`; `val = 0.5441`), with both `def_only` (`0.5333`) and `sm_only` (`0.5512`) contributing positively.
2. **`H-W2.2`'s win over `unigram_surp` IS driven by frequent `" ="` section headings:** Because `" ="` is high-frequency, `unigram_surp` collapses to `0.2180` on headings (where `P_geo = 0.6086`), whereas on prose-only capitalized paragraph openings `unigram_surp` rises to `0.6096`, exceeding `P_geo` (`0.5556`, `3/0/17`).

### 4.2 Part W2-b — Nested-Continuation `MKN-4`, Deconfounded Controls & Unigram-Cache Complementarity (`4 / 5` LM PASS in Holm-7)

*Evaluation Subset Disclosure (`P1-10`):* Matching `CONV-014` (`277,498` test transitions across `60` articles → `20` disjoint chunks), scoring runs over blocks with length `L >= 4` at positions `js ∈ [1, L-2]` (skipping block-initial `js = 0` and block-final `js = L-1`); n-gram contexts reset per block while the continuous semantic base and article unigram cache carry across paragraphs and reset at article `EOS`. Lower-order `MKN-4` continuation counts derive nestedly from unique non-EOS 4-gram suffixes (`71,444,407` unique train 4-grams; discounts `D4 = (0.8279, 1.2871, 1.4404)`, `D3_cont = (0.8142, 1.1368, 1.3640)`, `D2_cont = (0.7083, 1.0864, 1.3936)`, `uni_eps = 1e-6`). No external neural/KN-5 baseline is scored on this exact subset, so we report raw PPL without "frontier" claims.

Strictly `val`-locked (`242,366` transitions): `bb_base = 4.0`, `bf_per_tok = 1.0`, `pivot = (lam_hi=0.99, lam_lo=0.96, q_piv=0.95, pgeo_thresh=1.7450)`, `sector = (K=16, shrink_lam=1000.0, bf=1.0)`, `ctrl_global_k1 = (bf=0.5)`, `unigram_cache = (alpha=0.10, decay=0.995)`, `cache_plus_fb = (bb=2.5, bf=1.0)`.

| Arm (`tau = 1.0` strictly fixed, Zero NNs) | `val` PPL (`242K`) | **Test Overall PPL** (`277,498`) | **Test Overall NLL** | **Test Top-1** |
|---|---:|---:|---:|---:|
| `true_mkn4` (nested-continuation 4-level recursive MKN-4) | `82.87` | **`82.91`** | `4.4177` | `31.27%` |
| `true_mkn4_plus_pivot_base` (`lam_hi=0.99, lam_lo=0.96, q=0.95`) | `73.86` | `73.43` | `4.2963` | `31.18%` |
| `ctrl_base_fixed_lam_hi` *(R2 deconfound: fixed `lam=0.99`)* | `73.73` | `73.28` | `4.2943` | `31.17%` |
| `true_mkn4_plus_base_only` (clean EMA `lam=0.995, bb=4.0`) | `73.58` | **`73.11`** | `4.2919` | `31.26%` |
| `ctrl_global_k1_fiber` *(R2 deconfound: `K=1` global prior, `bf=0.5`)* | `73.46` | `73.00` | `4.2904` | `31.23%` |
| `true_mkn4_plus_per_tok_fiber` (`2,000` ops, `bb=4.0, bf=1.0`) | `73.26` | **`72.88`** | `4.2888` | `31.23%` |
| **`true_mkn4_plus_sector_fiber` (`K=16, shrink=1e3, bf=1.0`)** | `73.29` | **`72.82`** | **`4.2879`** | `31.23%` |
| `true_mkn4_plus_unigram_cache` (`alpha=0.10, decay=0.995`) | `71.86` | **`70.58`** | `4.2568` | `31.30%` |
| **`true_mkn4_plus_cache_plus_fb` (`cache + bb=2.5, bf=1.0`)** | **`65.82`** | **`64.55`** | **`4.1675`** | **`31.57%`** |

*Top-1 Disclosure (`P2-16`):* All non-cache continuous semantic arms exhibit a tiny Top-1 dip relative to `true_mkn4` (`31.27% → 31.17%–31.26%`) despite large NLL/PPL improvements (`-9.8` to `-10.1` PPL), whereas `true_mkn4_plus_cache_plus_fb` lifts both PPL (`70.58 → 64.55`) and Top-1 (`31.30% → 31.57%`, `+0.30 pp` over `true_mkn4`).

| Family W2 Contrast (Holm-7, exact $2^{20}$ Wilcoxon) | 20-Chunk Mean Gain | W / T / L | `p_raw` | `p_holm7` | Verdict |
|---|---:|---:|---:|---:|---|
| **`H-W2.1`: `P_geo` AUROC vs `0.50` chance (`blk[0]`)** | **`+0.06640`** | **`18 / 0 / 2`** | **`6.294e-05`** | **`1.888e-04`** | **PASS** |
| **`H-W2.2`: `P_geo` AUROC vs `unigram_surp` (`blk[0]`)** *(caveat §4.1)* | **`+0.04695`** | **`13 / 0 / 7`** | **`2.664e-02`** | **`2.664e-02`** | **PASS** |
| **`H-W2.3`: `base_only` vs `true_mkn4`** | **`+0.12640` nats** (`-9.80` PPL) | **`20 / 0 / 0`** | **`1.907e-06`** | **`1.335e-05`** | **PASS** |
| **`H-W2.4`: `per_tok_fiber` vs `base_only`** *(modest `~0.3%` PPL)* | **`+0.00315` nats** (`-0.23` PPL) | **`18 / 0 / 2`** | **`1.907e-05`** | **`7.629e-05`** | **PASS** |
| `H-W2.5`: `pivot_base` vs `base_only` | `-0.00448` nats (`+0.32` PPL) | `2 / 0 / 18` | `6.294e-05` | `1.888e-04` | **FAIL (ADVERSE)** |
| **`H-W2.6`: `sector_fiber (K=16)` vs `base_only`** *(modest `~0.4%` PPL)* | **`+0.00402` nats** (`-0.29` PPL) | **`19 / 0 / 1`** | **`3.815e-06`** | **`1.907e-05`** | **PASS** |
| **`H-W2.7`: `cache_plus_fb` vs `unigram_cache`** | **`+0.08961` nats** (`-6.03` PPL) | **`20 / 0 / 0`** | **`1.907e-06`** | **`1.335e-05`** | **PASS** |
| *Diag (outside Holm-7): `pivot_base` vs matched `fixed_lam_hi=0.99`* | `-0.00203` nats (`+0.15` PPL) | `0 / 0 / 20` | `1.907e-06` | — | **ADVERSE (20/20)** |
| *Diag (outside Holm-7): `sector_fiber (K=16)` vs `ctrl_global_k1`* | **`+0.00250` nats** (`-0.18` PPL) | **`20 / 0 / 0`** | **`1.907e-06`** | — | **SECTOR-SPECIFIC (20/20)** |

**Three Decisive W2-b Takeaways:**
1. **Sector Specificity Verified (`20/0/0`):** Removing the `200× u_0` EMA bug unlocked genuine base-sector routing: **`K = 16` single-stage-shrunk `U_out → W_in` base-sector operators (`72.82` PPL)** unanimously beat the `K = 1` global-prior control (`73.00` PPL, `20/0/0`, `p_raw = 1.907e-06`) and slightly outperform the `2,000`-operator per-token fiber (`72.88` PPL) using `125×` fewer orthogonal matrices. *(Effect-size candor `P2-17`: both `H-W2.4` `0.00315` nats and `H-W2.6` `0.00402` nats are highly consistent statistically but modest in magnitude, `~0.3%–0.4%` PPL atop the `-9.80` PPL continuous semantic base.)*
2. **Clean Refutation of `H-W2.5` (`pivot_base`):** Under clean EMA, adaptive curvature-triggered decay reduction (`lam_lo = 0.96`) hurt perplexity on **both** `val` (`73.86` vs `73.58` fixed `0.995` and `73.73` fixed `0.99`) and `test` (`73.43` vs `73.11` `2/0/18` and vs matched `73.28` `0/0/20`), demonstrating R1's apparent `H-W2.5` pass was an artifact of `lam_hi = 0.99` partially washing out `P0-1`.
3. **Exact Cache + Fiber-Bundle NLL Overlap Decomposition (`P1-9`):** Overall test NLL gains over `true_mkn4` (`4.4177`) are `cache_only = +0.16092` nats (`70.58` PPL), `FB_only = +0.12895` nats (`72.88` PPL), and `cache + FB = +0.25023` nats (`64.55` PPL). Thus `FB_atop_cache = +0.08932` nats overall (`+0.08961` nats/chunk, `20/0/0`, `p_holm7 = 1.335e-05`): **`69.26%`** of the continuous Fiber-Bundle's NLL gain is retained strictly on top of exact discrete unigram caching, while **`30.74%`** (`0.03964` nats) overlaps with token repetition caching. Continuous topical geometry and discrete token caching are **strongly complementary (`~69%` non-overlapping)** rather than redundant.

---

## 5. Pillar W3 — Unified 64D `I_32 ⊕ Q_32` Nested Clauses & Fair Matched-Disturbance Depth `L = 1..8` (`Wave 14 Thm 3`)

### 5.1 Part W3-a — Genuine Unified-64D Block-Orthogonal `I_32 ⊕ Q_32` on Real `50K` English Nested Clauses (`P0-4` Fixed)

`wave14_block_orth_I32_Q32_*` genuinely constructs `Q_out ⊕ I_32`, `I_32 ⊕ Q_in`, and `R_locked ⊕ I_32` via `block_diag_orthogonal` on a single unified `64D` state vector (achieving exact **`0.0e+00`** outer-slot drift during inner-clause rollout), alongside explicit `v05_npd_dense_O64_cos` comparison, true 5-fold CV over verbatim `eps ∈ {0.01, 0.1, 1.0, 10.0}` on all `cal_d1` (`eps = 0.1` selected, `cond = 2.67`, excluding both test nouns and test verbs from the bath), and **`38`-noun-clustered** randomization inference (`n_boot = 10,000`).

| Arm (Real `50K` English Clauses, Strictly Unseen `40` Nouns & `16` Verbs) | `test_d1` Joint (`16.7%` chance) | `test_d2` Joint (`12.5%` chance) | `test_d2` 40-Way Mean Top-1 (`2.5%` chance) |
|---|---:|---:|---:|
| **`wave14_block_orth_I32_Q32_cos` (unified 64D, `0.0` outer drift)** | `26.25%` | **`23.33%`** | `4.58%` |
| `wave14_block_orth_I32_Q32_mahal` (5-fold CV `ε = 0.1, cond = 2.67`) | `27.08%` | `20.00%` | `6.25%` |
| `v05_npd_dense_O64_cos` *(explicit `v0.5.0` dense comparator)* | **`32.92%`** | `19.17%` | **`6.67%`** |
| `ctrl_asym_whitened_collapse` (asymmetric $G^{-1}$) | `28.75%` | `20.00%` | `5.42%` |
| `ctrl_span_deletion_only` (`apply_r_super=False`) | `20.00%` | `17.50%` | `5.83%` |
| `ctrl_2vec_flat_procrustes` (fair 2-vector flat baseline) | `24.17%` | `15.00%` | `5.00%` |
| `real_en_bow_mean` (BOW floor) | `15.42%` | `10.83%` | `6.25%` |

Under strict `38`-noun clustering and Holm-7, all three W3-a contrasts (`H-W3.1`, `H-W3.2`, `H-W3.3`) are **honest nulls** (`p_holm7 = 0.405 / 0.473 / 0.665`). *Clustering Disclosure (`R2-P2-2`):* `38` of the `40` held-out test nouns appear as `matrix_subj` across the `120` `test_d2` sentences (`soldier` and `senator` happen not to appear in the `matrix_subj` slot of `test_d2`), with cluster sizes ranging from `1` to `9` sentences; equal-weight cluster averaging shifts the sentence-level table gaps (`+5.83 pp` vs `span_del` and `+8.33 pp` vs `2vec_flat`) to `+6.83 pp` for both contrasts. Unified `64D` `I_32 ⊕ Q_32` trades lower `test_d1` (`26.25%` vs `v05` dense `32.92%`, having half the per-slot dimension `32D` vs `64D`) for the highest `test_d2` point estimate (`23.33%`), but remains underpowered at `38` clusters.

### 5.2 Part W3-b — Fair Matched-Disturbance Depth `L = 1..8`, Non-Identity `O(8) ⊕ O(8)` & Data-Fitted Abelian (`P0-3`, `P1-2..4`, `R2-P1-2` Fixed)

All arms share (a) a non-identity ground-truth `O(8) ⊕ O(8)` evolution (eliminating `I_8` circularity; note `ops_factored` still receives the `8+8` block coordinate partition per `R2-P2-3`), (b) **identical** inner-slot disturbance (`norm = 0.15` on inner 8D coordinates) in the primary matched regime (plus a zero-disturbance companion below), (c) `single_vec_contractive` trained under its `0.75` recurrence with disturbance (while the other arms fit clean multi-step trajectories; `unconstrained_ridge` uses exact `pinv(R_after, rcond=1e-3)` ALS; `commuting_abelian_norm` uses data-fitted Schur torus `Q_ab` plus block-factored `SO(2)^4`), and (d) `3` deterministic train-loss restarts across `n = 20` unseen seeds (`64001..64020`). All percentages below use consistent round-to-even formatting (`R2-P2-5`).

| Arm (Primary: **Matched `0.15` Disturbance**, `n = 20` Seeds) | `L = 1` Mean | `L = 2` Mean | `L = 4` Mean | `L = 6` Mean | **`L = 8` Mean ± SD** | **`L = 8` Med [Q25, Q75] (Min–Max)** | **`L = 8` L2 Err** |
|---|---:|---:|---:|---:|---:|---|---:|
| **`subspace_factored_orth_O16` (`O(8) ⊕ O(8)`)** | **`97.44%`** | **`98.00%`** | **`95.12%`** | **`91.31%`** | **`89.12% ± 17.98%`** | **`95.62% [92.19%, 98.12%] (47.5–100.0%)`** | **`0.4483`** |
| `unconstrained_ridge` *(exact `pinv` ALS)* | `93.88%` | `93.94%` | `88.88%` | `82.12%` | `73.44% ± 26.49%` | `85.62% [79.69%, 87.50%] (3.8–91.2%)` | `0.5793` |
| `single_vec_contractive` *(matched `α=0.75` train)* | `93.44%` | `91.88%` | `87.25%` | `78.31%` | `70.25% ± 25.40%` | `80.62% [76.88%, 83.75%] (5.0–91.2%)` | `0.6282` |
| `commuting_factored_SO2x4` *(data-fitted diag)* | `18.31%` | `7.19%` | `1.75%` | `0.75%` | `0.62% ± 0.76%` | `0.00% [0.00%, 1.25%] (0.0–2.5%)` | `1.3940` |
| `commuting_abelian_norm` *(data-fitted `Q_ab`)* | `24.62%` | `6.44%` | `0.87%` | `0.50%` | `0.38% ± 0.71%` | `0.00% [0.00%, 0.31%] (0.0–2.5%)` | `1.4032` |

*Zero-Disturbance Companion (`L = 8` Mean / Median / L2 Err, verified verbatim from JSON `R2-P1-2`):* `subspace_factored_orth_O16` = **`93.19% / 100.00% / 0.1635`**, `unconstrained_ridge` = **`86.75% / 100.00% / 0.4416`**, `single_vec_contractive` = **`86.56% / 100.00% / 0.3332`**, `commuting_factored_SO2x4` = **`0.69% / 0.00% / 1.3927`**, `commuting_abelian_norm` = **`0.50% / 0.00% / 1.4032`**.
*Ridge Singular-Value Diagnostic (`P1-2`):* Exact `pinv` ALS yields `mean_max_sv = 1.158`, `mean_min_sv = 0.717`, and `mean_state_norm_L8 = 0.801` — mild non-orthogonal contraction rather than exponential explosion.
*Per-Seed Bimodality Disclosure (`P1-4`):* Across `20` seeds, `subspace_factored_orth_O16` scores `91.25%–100.0%` on `17 / 20` seeds and drops to `47.5%–48.75%` on `3 / 20` seeds (`indices 4, 14, 19`, stuck in a 3-restart Gauss-Seidel local minimum). Because those 3 seeds flip sign against `contractive`/`ridge`, `H-W3.4`, `H-W3.5a`, and `H-W3.5b` each win `17 / 0 / 3` (`p_raw = 0.023–0.024`) — a consistent nominal advantage (`+15.69` to `+18.88 pp` mean, `+10.00` to `+15.00 pp` median) that falls short of Family-W3 Holm-7 (`p_holm7 = 0.1383`). By contrast, non-Abelian transport unanimously crushes both full data-fitted Abelian (`H-W3.6: +88.75 pp, 20/0/0, p_holm7 = 1.335e-05`) and block-factored `commuting_factored_SO2x4` (`+88.50 pp, 20/0/0, p_raw = 1.907e-06`).

| Family W3 Contrast (Holm-7, R2/R3 Expanded) | Diff / Gain (`38`-cluster CI or `20`-seed W/T/L) | `p_raw` | `p_holm7` | Verdict |
|---|---|---:|---:|---|
| `H-W3.1`: `d2` `block_orth_I32_Q32` vs `span_del` | `+6.83 pp` `[-1.20, +15.73]` (`38` clusters) | `1.351e-01` | `4.053e-01` | **NULL** |
| `H-W3.2`: `d2` `block_orth_I32_Q32` vs `2vec_flat` | `+6.83 pp` `[-3.99, +17.40]` (`38` clusters) | `2.367e-01` | `4.734e-01` | **NULL** |
| `H-W3.3`: `d2` `mahal` vs `asym` (40-way) | `-1.05 pp` `[-5.70, +3.33]` (`38` clusters) | `6.653e-01` | `6.653e-01` | **NULL** |
| `H-W3.4`: `L=8` `factored_O16` vs `contractive` | `+18.88 pp` (`17/0/3`, med `+15.00 pp`) | `2.323e-02` | `1.383e-01` | **NULL (trend)** |
| `H-W3.5a`: `L=8` `factored_O16` vs `ridge` (acc) | `+15.69 pp` (`17/0/3`, med `+10.00 pp`) | `2.305e-02` | `1.383e-01` | **NULL (trend)** |
| `H-W3.5b`: `L=8` `factored_O16` vs `ridge` (L2 err) | `-0.1310` err (`17/0/3`) | `2.395e-02` | `1.383e-01` | **NULL (trend)** |
| **`H-W3.6`: `L=8` `factored_O16` vs `abelian_data`** | **`+88.75 pp` (`20/0/0`)** | **`1.907e-06`** | **`1.335e-05`** | **PASS** |

---

## 6. Pillars W4 & W5 — Affine Polarity Reflection (`Wave 14 Thm 4`) & Exact-$\alpha$ Contrastive Basins (`Wave 14 Thm 5`)

### 6.1 Pillar W4 — Static Cluster-Mean Reflection Refuted (`0 / 5` Holm-5) + Matched Own-Midpoint vs. Random-$P$ Floor Decomposition (`P1-6`, `P1-7`, `R2-P1-3`)

| Benchmark (Verbatim `{1,2,4,6,8} × {1,2,4,8}` Grid) | Arm | Word Bidir $\Delta\cos$ | Frame-Ctx Word $\Delta\cos$ | Literal `"not"` Sent Gain | `syn_40` $\Delta\cos$ | Pool Top-1 / MRR | Involution Err |
|---|---|---:|---:|---:|---:|---:|---:|
| **`W4-a` Cross-Domain (`n = 40`)** | `affine_domain_fiber` (`unsup K=8, r=1`) | `-0.02744` | `-0.00207` | `+0.02545` | `-0.02457` | `50.0% / 0.5847` | `2.701e-15` |
| | `origin_R_not_global` (`k=1`) | `-0.00800` | `-0.00070` | `+0.02683` | `-0.00918` | `50.0% / 0.5964` | `1.518e-15` |
| | `delete_only_R_eq_I` | `0.00000` | `0.00000` | **`+0.02752`** | `0.00000` | `47.5% / 0.5785` | `0.0` |
| | `random_affine_matched` (`20` draws) | `-0.00512` | `-0.00040` | — | — | — | — |
| **`W4-b` Within-8-Domain (`n = 16`)** | `affine_domain_fiber` (**`domain_labeled K=8, r=1`**) | `-0.02629` | `-0.00368` | `+0.04240` | — | `53.1% / 0.6332` | `1.530e-15` |
| *(unsup routing acc = `28.1%`; matched domain frames)* | `affine_unsup_cluster_diag` (`unsup K=1, r=1`) | `-0.02023` | `-0.00258` | `+0.04349` | — | `53.1% / 0.6631` | `2.168e-15` |
| | `affine_domain_oracle_diag` *(upper bound)* | `-0.02157` | `-0.00263` | `+0.04344` | — | **`56.2% / 0.6698`** | `1.090e-15` |
| | `origin_R_not_global` (`k=1`) | `-0.00045` | `+0.00015` | **`+0.04623`** | — | `53.1% / 0.6639` | `7.456e-16` |
| | `delete_only_R_eq_I` | `0.00000` | `0.00000` | `+0.04608` | — | `50.0% / 0.6375` | `0.0` |
| | `random_affine_matched` (`20` draws) | `-0.00343` | `-0.00047` | — | — | — | — |

All 5 Holm-5 contrasts fail in the **adverse** direction: `H-W4.1` (`-0.01944, p_holm5 = 0.0016`), `H-W4.2` (`-0.00207, p_holm5 = 0.0005`), `H-W4.3` (`-0.02584, p_raw = 0.0248, p_holm5 = 0.0582`), `H-W4.4a` (`-0.00368, p_raw = 0.0194, p_holm5 = 0.0582`), and `H-W4.4b` (`-0.00320` vs `random_affine`, `p_raw = 0.0421, p_holm5 = 0.0582`). On literal `"not"` sentences (matched domain frames), deleting `"not"` (`R = I`: `+0.02752` / `+0.04608`) accounts for the entire sentence gain (`affine` degrades it to `+0.02545` / `+0.04240`).

**Own-Midpoint (`m_new`) vs. Random-Projector Floor Decomposition (`R2-P1-3`, Locked in `results_wave14_w3_w4_w5_symbolic_r3.json`):**
Because reflecting around an unseen pair's true midpoint $m_{\text{new}} = \frac{1}{2}(a + b)$ reduces squared distance by $4\|P d\|^2 > 0$ even for a *random* nonzero projector $P$, we benchmark every own-midpoint routing mode explicitly against both its matched static cluster-mean arm and a **100-draw rank-matched random orthogonal projector floor (`own_mid + random_P`)**:

| Suite & Routing Mode | Static Cluster Mean ($\bar{m}_c$) | Own Midpoint + `random_P` (100-Draw Floor) | Own Midpoint + Learned `P_c` | Excess Over `random_P` (95% CI, `p_raw`) |
|---|---:|---:|---:|---|
| **`W4-a` (`n=40`, `K=8` unsup, indep. routing)** | `-0.02744` | `+0.00338` | **`+0.00915`** (`2.7×` floor) | **`+0.00577`** `[+0.00345, +0.00827]`, **`p = 2.00e-04`** |
| `W4-a` (`n=40`, `K=8` unsup, shared `te_p` cluster) | `-0.02744` | `+0.00338` | `+0.01072` (`3.2×` floor) | `+0.00734` `[+0.00484, +0.01020]`, `p = 1.00e-04` |
| **`W4-b` (`n=16`, `K=8` dom, indep. unsup routing)** | `-0.02629` | `+0.00399` | **`+0.01284`** (`3.2×` floor) | **`+0.00884`** `[+0.00326, +0.01490]`, **`p = 0.0100`** |
| **`W4-b` (`n=16`, `K=8` dom, oracle domain routing)** | `-0.02157` | `+0.00399` | **`+0.01599`** (`4.0×` floor) | **`+0.01200`** `[+0.00406, +0.02161]`, **`p = 0.0042`** |
| **`W4-b` (`n=16`, `K=1` unsup routing)** | `-0.02023` | `+0.00399` | **`+0.01562`** (`3.9×` floor) | **`+0.01163`** `[+0.00598, +0.01762]`, **`p = 0.0014`** |

This cleanly isolates the two geometric factors predicted by Wave 14 Thm 4: (1) learned rank-1 polarity subspaces $P_c$ genuinely transfer to unseen antonym pairs at **`2.7×–4.0×` above the random-projector floor (`p <= 0.0100` across all routing modes)**, yet (2) anchoring reflections at a static cluster mean $\bar{m}_c$ introduces a large midpoint-mismatch penalty $4\|P_c(m_{\text{new}} - \bar{m}_c)\|^2$ that overwhelms polarity transfer and causes all 5 static-midpoint contrasts to fail.

### 6.2 Pillar W5 — Exact-$\alpha$ Stateful Chained Basin Verification & `S³ ≅ SU(2)` RK4 (`3 / 4` Deterministic/Analytic Verification PASS, `R2-P1-1` & `R2-P2-4` Fixed)

*Tier & Parameterization Disclosure (`R2-P1-1`):* Pillar W5 is separated from the stochastic empirical tally (`10/26`) and reported explicitly as **`3 / 4` deterministic/analytic verification PASS** (`chained_5step_acc` exhibits exact zero variance `std = 0.0%` across all 20 seeds `64001..64020`). Every arm in R3 executes its **exact literal** coupling parameter $\alpha \in \{-1.0, 0.0, 0.5 c^2, c^2 + \mathrm{gf}(1/c^2 - c^2), 1/c^2 + 1.0\}$ with zero hidden offset (`exact_alpha_parameterization = true`) on `3,102` real `50K` high-overlap pairs (`c ∈ [0.45, 0.85]`), transporting each step's relaxed state via minimal $O(128)$ Householder reflection ($\det = -1$) into the next neighborhood (`val` seeds `63901..63905` locked `gold_frac = 0.10`, where `val` $\langle z, z^+\rangle$ drops monotonically from `0.9776` at `0.10` to `0.9131` at `0.75`).

| Regime (`3,102` Real `50K` Pairs, Exact Literal $\alpha$, Stateful 5-Step Chained) | Chained 5-Step Acc (Mean ± SD) | Empirical Escape Rate | Final $\langle z, z^+\rangle$ |
|---|---:|---:|---:|
| `uncurated_alpha_neg1` (exact $\alpha = -1.0$) | `0.00% ± 0.00%` | `0.00%` | `0.8731` |
| `positive_only_alpha_0` (exact $\alpha = 0.0$) | `100.00% ± 0.00%` | `100.00%` | `1.0000` |
| `sub_window` (exact $\alpha = 0.5 c^2$) | `100.00% ± 0.00%` | `100.00%` | `0.9979` |
| **`goldilocks_val` (`gold_frac = 0.10` in exact $(c^2, 1/c^2)$)** | **`100.00% ± 0.00%`** | **`100.00%`** | **`0.9778`** |
| `over_window` (exact $\alpha = 1/c^2 + 1.0$) | `100.00% ± 0.00%` | `100.00%` | `0.8902` |

| Family W5 Contrast (Deterministic/Analytic Verification Tier) | Gain / Metric | W / T / L | `p_raw` | `p_holm3` | Verdict |
|---|---|---:|---:|---:|---|
| **`H-W5.1`: `pos_only (α=0.0)` vs `uncurated (α=-1.0)`** | **`+100.00 pp`** (`std = 0.0%`) | **`20 / 0 / 0`** | **`1.907e-06`** | **`5.722e-06`** | **PASS (det.)** |
| `H-W5.2`: `goldilocks_val` vs `pos_only` (chained acc) | `+0.00 pp` *(exact tie)* | `0 / 20 / 0` | `1.000e+00` | `1.000e+00` | **NULL (tie)** |
| **`H-W5.3`: `goldilocks_val` vs `over_window` ($\langle z, z^+\rangle$)** | **`+0.08766`** (`0.9778` vs `0.8902`) | **`20 / 0 / 0`** | **`1.907e-06`** | **`5.722e-06`** | **PASS (det.)** |
| **`H-W5.4`: Exact `S³ ≅ SU(2)` `BridgeLohe` + Hamilton RK4** | **`max_err = 5.551e-16`** (`FD 1.18e-07`, `dir 1.66e-10`, `RK4 drift 1.11e-10`) | exact | `null` | exact | **PASS (exact)** |

*Candid Scope Note on `H-W5.2`:* Under exact literal $\alpha \ge 0$ without an additional positive-weight competing attractor, `positive_only (α = 0.0)` already converges directly to $z^+$ (`100.00%` chained acc, `final_cos_pos = 1.0000` vs `0.9778` for `goldilocks_val`). Thus `H-W5.1` and `H-W5.3` numerically verify the symmetric midpoint-trapping equilibrium at $\alpha = -1.0$ ($\cos \approx \mathbb{E}[\sqrt{(1+c)/2}] = 0.8731$) and target-bias increase above $1/c^2$ (`0.9778 vs 0.8902`), while empirically demonstrating an *accuracy* advantage for Goldilocks ($c^2 < \alpha < 1/c^2$) over $\alpha = 0$ remains an open test requiring a multi-attractor memory where rival error states trap $\alpha = 0$.

---

## 7. Complete Preregistration Deviation & Grid-Edge Disclosure Table (`P1-1`)

Every deviation from the original R1 pre-registration (`PREREGISTRATION_WAVE14_CONTINUOUS_FIBER.md`) is governed by `PREREGISTRATION_WAVE14_R2_ADDENDUM.md` and cataloged here with zero omissions:

| Item | Original R1 Pre-Registration | Executed R2/R3 Protocol | Grid-Edge Hits & Reason |
|---|---|---|---|
| **Script Packaging** | Single `bench_wave14_continuous_fiber.py` | Split into `bench_wave14_w1_w2_50k_lm_r2.py` (MPS) + `bench_wave14_w3_w4_w5_symbolic_r3.py` (CPU64) + read-only `diag_wave14_w2a_prose_only.py` | Clean hardware separation; identical seeds & data splits; W3 bit-identical R2 ↔ R3 |
| **W1 Calibration** | Full `val` `{2..20} × {2..20}` | **Verbatim** full `val` (`242,366`) & `{2..20} × {2..20}` across all 4 ranks | Only `r=52` hit lower edge `bb=2.0`; `r=105, 118, 128` strictly interior |
| **W2-b `sector_fiber` & `pivot_base` Grids** | `bf ∈ {0..2}`, `val P_geo` quantiles `{0.85, 0.90, 0.95}` | **Verbatim** grids restored + deconfounding controls `ctrl_base_fixed_lam_hi` & `ctrl_global_k1_fiber` | `sector_fiber` hit lower `shrink_lam=1e3` (interior `bf=1.0`, `R2-P2-8`); `pivot_base` hit corners `(0.99, 0.96, 0.95)` and lost to both fixed controls |
| **W2-b `cache_plus_fb`** | Reuse `bb_base` or recalibrate | 6-point interior `val` recalibration `bb ∈ {0.5..3.0}` → interior `bb = 2.5` | Prevents double-counting topical scale atop exact discrete cache |
| **W2-b `--load-val-lock`** | Single script invocation | Locked `val_calibration_wave14_50k_lm_r2.json` (`1f8c2b553`) loaded read-only for test (`3ee3c891d`) | Preserves untouched 81-min `val` lock after fixing 4-line Audit 1 selector |
| **W3-a Mahalanobis & Clustering** | `eps ∈ {0.01, 0.1, 1.0, 10.0}` 5-fold CV, noun-clustered | **Verbatim** 5-fold CV on all `cal_d1` (`eps = 0.1` interior) + `38`-noun clustering + explicit `v05_npd_dense_O64_cos` comparator | Eliminated R1's non-CV `cal_d1[:80]` shortcut and sentence-level resampling |
| **W3-b Family Size** | Holm-6 (`H-W3.5` acc + L2 err) | Expanded to **Holm-7** placing BOTH `H-W3.5a` (acc) and `H-W3.5b` (L2 err) inside Holm; non-identity `O(8) ⊕ O(8)` + matched `0.15` disturbance | Closed `P0-3`, `P1-1(6)`, `P1-2`, `P1-3`, `P1-4` |
| **W4 Grids & Family Size** | `{1,2,4,6,8} × {1,2,4,8}`, `+40 syn`, Holm-4 | **Verbatim** grids, `+40 syn` scored, expanded to **Holm-5** including `H-W4.4b` (`random_affine_matched`), matched domain frames, matched own-midpoint + 100-draw `random_P` floor (`R2-P1-3`) | `W4-a` hit `K=8, r=1`; `W4-b` `unsup` hit `K=1, r=1` & `domain_labeled` hit `r=1` |
| **W5 Protocol & Tiering** | Goldilocks `(c², 1/c²)`, Holm-4 (incl. exact check) | **Exact** literal $\alpha$ & `(c², 1/c²)` scaling (`gold_frac ∈ {0.10, 0.25, 0.50, 0.75}`), stateful 5-step chained trajectories, **Holm-3** + exact `H-W5.4` (`p_raw = null`), separated into deterministic/analytic verification tier (`R2-P1-1`) | `val` selected lower edge `gold_frac = 0.10` (monotone target-bias law) |

---

## 8. Synthesis: What Wave 14 Locks In & Next Frontier

1. **Analytical Continuous Geometry + Exact Discrete Caching (`64.55` PPL, `Top-1 = 31.57%`, Zero NNs):** On `50,257`-token WikiText-103 (`277,498` test transitions across `20` disjoint chunks), nested `MKN-4` (`82.91`) + continuous Coherence Capital semantic base (`73.11`, `20/0/0`) + **`K = 16` base-sector $O(128)$ syntax fibers (`72.82`, unanimously beating `K = 1` global `73.00` `20/0/0` and edging out `2,000`-op per-token fiber `72.88` with `125×` fewer operators)** + discrete unigram cache (`70.58`) reaches **`64.55` PPL** (`-6.03` PPL atop exact cache, `20/0/0`, `p_holm7 = 1.335e-05`), retaining **`69.26%`** of the Fiber-Bundle's NLL gain strictly outside discrete token repetition.
2. **Boundary Laws Pinpointed With Total Candor:**
   - **Substantive empirical passes (`10 / 26`):** Full spectral atlas utilization (`W1: 3/3`), unsupervised geometric boundary scoring on true `blk[0]` (`W2-a: 0.5664`, `2/2`, with prose-only `0.5556` `18/0/2` above chance and `" ="` headings explaining the win over `unigram_surp`), sector-specific `K = 16` base-conditioned fiber operators (`W2-b: 20/0/0` over `K = 1`), continuous-vs-cache `69.26%` complementarity (`H-W2.7: 20/0/0`), and non-Abelian necessity at depth `L = 8` (`W3-b: 89.12% vs 0.38%` data-fitted Abelian and `0.62%` block-factored `SO(2)^4`, `20/0/0`).
   - **Deterministic/analytic dynamical verifications (`3 / 26`):** Exact literal $\alpha = -1.0$ midpoint trapping vs $\alpha = 0.0$ target convergence (`H-W5.1`), Goldilocks vs over-repulsion target bias (`H-W5.3`), and `5.551e-16` `S³ ≅ SU(2)` `BridgeLohe` RK4 + Hessian agreement (`H-W5.4`).
   - **What does NOT work yet (and exactly why):** Heuristic curvature-driven decay reduction (`H-W2.5`: cleanly refuted `0/0/20` vs fixed `λ`); static cluster-mean affine reflection (`W4: 0/5`), whereas shifting the *exact same* learned rank-1 `P_c` to the unseen pair's own midpoint `m_new` beats the `random_P` floor by `2.7×–4.0×` (`+0.00915` vs `+0.00338` `p = 2.00e-04` on `W4-a`; `+0.01284` unsup / `+0.01599` oracle / `+0.01562` `K=1` vs `+0.00399`, `p <= 0.0100` on `W4-b`); and multi-step Gauss-Seidel local minima on `3 / 20` seeds in `W3-b`.
3. **Direct Bridge to Next Frontier (`EXP-NEXT-12`):** The W4 own-midpoint decomposition and W2-b base-sector routing breakthrough converge on one crisp geometric principle: *global static anchors fail where query-conditioned local fiber coordinates succeed*. That directly motivates our already-registered next experiment extracting dynamic multi-step routing coordinates and contrastive positive/near-miss trajectories from black-box reasoning traces (`experiments/geometric_intelligence_transfer/PREREGISTRATION_TRACE_MANIFOLD_TRANSFER.md`).
