---
doc_id: findings-r3d-v3-001
version: 3.1.1
date: 2026-11-28
status: PRELIMINARY / EXPLORATORY — Fable 5.2 R1/R2 NEEDS REVISION (R2 0 P0 / 2 P1 / 7 P2), no R3 closure; AI model audits, not human peer review
author: Michael Sharpe
audit_basis: FABLE_ADVERSARIAL_AUDIT_R3D_v3_2026-11-28.md & FABLE_VERIFICATION_AUDIT_R3D_v3_1_2026-11-28.md
data_attribution: Data from the ChEMBL Database (https://chembl.gitbook.io/chembl-interface-documentation/about)
---

# `R3D v3` (`v3.1.1` draft after R1/R2 corrections; no R3 closure) — Darboux-Frame 3D Molecular Fields, Boltzmann Ensembles, Parameter-Free Schur Fusion & ChEMBL Single-Protein Bioisostere Benchmark

> **Audit & Status Notice:** This `v3.1.1` report is `PRELIMINARY / EXPLORATORY`. Two Claude Fable 5.2 empirical AI model-audit rounds returned `NEEDS REVISION`: R1 (`1 P0 / 6 P1 / 14 P2`) and R2 (`0 P0 / 2 P1 / 7 P2`, narrow). The listed corrections were applied in this draft, but no post-remediation R3 closure audit exists; do not cite as zero-P0 audited. These are AI-assisted model audits, not human peer review.
>
> **Data Attribution:** Data from the ChEMBL Database (https://chembl.gitbook.io/chembl-interface-documentation/about).
> **Zero-NN Contract & Provenance:** Zero neural networks anywhere; zero learned parameters on all pre-registered confirmatory and pure-Schur arms (exploratory `FUSE_INNER_CV_*` selects two scalar weights inside outer training folds only). Every metric below is programmatically generated from raw JSON artifacts (`finalize_r3d_v3_report.py`), with all `15` cryptographic SHA-256 digests verified (`all_hashes_match = True`).

## 1. Executive Summary & Unified `m = 7` Confirmatory Holm–Bonferroni Verdict

**Scientific Bottom Line (post-R1/R2 corrections; PRELIMINARY / EXPLORATORY):** `R3D v3` is a **rigorous negative result on standalone 3D molecular fields beating 2D chemical graphs or scale-calibrated 2D topological pharmacophores** (`2/7` confirmatory Holm-7 PASS, `5/7` FAIL), paired with **two clean methodological discoveries**: (1) a sharp **Aggregation × Pose-Family Interaction (PSD–Localization Trade-off)** on single-protein targets — adding local Darboux triangles helps under best-pose `max` (`+2.80 pp` vs matched inertial-only `max`, `p = 0.0121`) and best-pose `max` beats Haussler sum-convolution `PSD` within the identical frame set by `+10.32 pp` (`p_holm_exp ≤ 0.00320`), whereas the **exact same** local Darboux frames *hurt* under PSD sum-convolution (`-5.26 pp` vs inertial-only `PSD`, CI `[-9.95, -0.97] pp`); and (2) **regularized `diag = 0.0` Diffusion Nyström (`D = 192`) decisively outperforming train-converged, effective-rank-saturated Nematic Lohe (`PR_train ≈ 28.8 / 192`) by `+7.08` to `+7.99 pp` (`p ≤ 1.0e-4`) across tested floor settings on both indefinite and strictly PSD kernels**.

- **Confirmatory Outcome:** **`2/7` PASS** under the pre-registered unified `m = 7` Holm–Bonferroni family (`α = 0.05`, exact frequentist 1-sided donor-cluster sign-flip permutation `p` with `10,000` draws on a separate RNG stream from two-level cluster-paired bootstrap 95% CIs).
- **CI Gates (`V3-T1 .. V3-T8`) & Post-Audit Permutation Diagnostic (`V3-T9`):** Pre-run probe suite `8/8 ALL PASS` (note: `V3-T4` inside `verify_r3d_v3_gates.py` is a `6 × 6` smoke probe; full cohort-wide `V3-T4` is audited in §2 directly on the deposited `.npz` files and CV training folds). Post-audit atom-renumbering diagnostic `V3-T9` (`exact_perm_invariant_1e11 = False`, §6) verifies machine-precision atom-permutation invariance across all new `v3` components (`3.33e-16`–`8.53e-14`) while flagging inherited `v2` `n_f > 28` 3-point `P3` sensitivity on giant drugs. Deposited `.npz` strict-PSD kernels PASS the exact preregistered `min_eig ≥ -1e-9` criterion on `11/11` (Cohort A) and `11/11` (Cohort B), with pre-serialization MPS FP32 roundoff disclosed transparently in §2.
- **Leakage Verification:** Zero cluster overlap and `max OOF ECFP4 < 0.40` asserted across **ALL `20/20` repeats** on all four cohorts/tiers: Cohort B = `0.3951`, Cohort A Tier 1 = `0.3980`, Tier 2 = `0.3980`, Tier 3 = `0.3951`.

| ID | Cohort / Tier | Contrast (`A` vs `B`) | `A` Bal. Acc. | `B` Bal. Acc. | Δ (pp) | 95% Cluster CI (pp) | 1-Sided Sign-Flip `p` | `p_holm7` | Verdict |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| **V3-H1** | `cohort_a_tier1_atc2` | `K_Darboux_Field_Max_rawknn` vs `K_ROCS_Combo_v2_rawknn` | 18.74% | 14.67% | +4.07 | [+1.87, +6.48] | 0.000200 | 0.001200 | **PASS** *(composite; see §4.5)* |
| **V3-H2** | `cohort_a_tier1_atc2` | `P3D_3D_ens_matched_rawknn` vs `P3D_3D_v2_matched_rawknn` | 19.88% | 19.91% | -0.03 | [-0.99, +0.98] | 0.522448 | 1.000000 | FAIL |
| **V3-H3** | `cohort_b_single_protein` | `P3D_3D_ens_matched_rawknn` vs `P3D_2D_topo_cal_rawknn` | 22.29% | 22.48% | -0.20 | [-2.17, +1.73] | 0.592041 | 1.000000 | FAIL |
| **V3-H4** | `cohort_a_tier1_atc2` | `R3D_v3_full_rawknn` vs `R3D_v2_full_rawknn` | 24.32% | 24.02% | +0.30 | [-1.46, +2.07] | 0.361664 | 1.000000 | FAIL |
| **V3-H5** | `cohort_b_single_protein` | `FUSE_PURE_SCHUR_2D_x_R3D_v3_full` vs `2D_E7c_rawknn` | 43.05% | 40.60% | +2.44 | [-0.86, +5.61] | 0.066693 | 0.333465 | FAIL |
| **V3-H6** | `cohort_b_single_protein` | `FUSE_PURE_SCHUR_2D_x_R3D_v3_full` vs `FUSE_PURE_SCHUR_2D_x_SIZE_CHARGE` | 43.05% | 41.23% | +1.82 | [-2.32, +5.98] | 0.196380 | 0.785520 | FAIL |
| **V3-H7** | `cohort_b_single_protein` | `FUSE_PURE_SCHUR_2D_x_R3D_v3_full_nys_D192_diag0` vs `FUSE_PURE_SCHUR_2D_x_R3D_v3_full_lohe_D192_diag0` | 43.02% | 35.94% | +7.08 | [+4.39, +10.09] | ≤ 1.0e-4 (0/10,000) | ≤ 0.000700 | **PASS** |

> **Standalone Pure-3D vs. 2D Graph Adverse-Contrast Disclosure:** On Cohort A Tier 1 ATC-2, `2D_E7c` beats `R3D_v3_full` by `+4.55 pp` (95% CI `[+0.03, +9.14] pp`, sign-flip `p = 0.027297`). On Cohort B `SINGLE PROTEIN`, `2D_E7c` beats `R3D_v3_full` by `+11.19 pp` (95% CI `[+5.11, +18.01] pp`, sign-flip `p = ≤ 1.0e-4 (0/10,000)`, `p_holm_exp ≤ 0.00320`).

## 2. Reproducible Production Mercer PSD Audit (`V3-T4`) & Ensemble Diagnostics

- **Cohort A (`N = 1,011`):** Boltzmann ensembles (`K ≤ 8` for `P3D_3D_ens`/`P3D_3D_flex`) retain mean `5.165` conformers ($N_{\text{eff}} = 2.777$; `33.7%` hit cap `8`, `10.8%` retain only `1` conformer); Darboux channels use the top **`max_confs_darboux = 2`** conformers (`39,318` total frames); median $d_{\text{3D}}/d_{\text{2D}} = 0.7312$; `405/1,011` non-zero chiral 4-pt drugs.
- **Cohort B (`N = 597`, `28` targets, `287` clusters, effective cluster sample size `n_eff = 72.05`):** mean `5.437` conformers ($N_{\text{eff}} = 2.768$; `36.7%` hit cap `8`, `7.4%` retain only `1` conformer); Darboux channels use top **`max_confs_darboux = 2`** conformers (`26,163` total frames); median $d_{\text{3D}}/d_{\text{2D}} = 0.7274$; `295/597` non-zero chiral 4-pt drugs.
- **P1-1 / P1-2 Transparency Disclosure (Pre-Serialization MPS FP32 vs. Deposited `.npz` Matrices):** During `compute_r3d_v3_cohorts.py`, in-memory FP64 accumulation of Apple Silicon MPS FP32 overlaps yielded slightly negative numerical roundoff eigenvalues on Cohort B's four Darboux channels (`-4.32e-9` to `-3.96e-8`), which **failed** the strict preregistered `-1e-9` threshold in memory (`strict_psd_fp64_tol_pass = False`) and were checked at `-1e-6` plus an exact FP64 CPU top-16 min-eigenvector minor audit (`+1.13e-9` to `+1.55e-9`, all strictly positive). Crucially, when audited directly on the **exact deposited `.npz` files consumed by `bench_r3d_v3.py`** (`results_r3d_v3_post_fable_audit.json`), **`11/11` (Cohort A) and `11/11` (Cohort B) strict-PSD kernels PASS the exact preregistered `≥ -1e-9` threshold**, AND actual outer-CV train-fold-fit `K_R3D_v3_strict_PSD` and `K_2D ⊙ K_R3D_v3_strict_PSD` PASS `≥ -1e-9` across all 5 folds (`Cohort A train-fold min = +8.667e-03`, `Cohort B train-fold min = -1.646e-15`). Meanwhile, `K_Darboux_Field_Max`, `K_R3D_v3_full`, and `K_2D ⊙ K_R3D_v3_full` are genuinely **indefinite** (explicitly tabulated below).

| Kernel Matrix (Reproducible Directly from Deposited `.npz`) | Cohort A (`1,011 × 1,011`) Deposited `min_eig` (`n < -1e-9`) | Cohort A Prereg `-1e-9` | Cohort B (`597 × 597`) Deposited `min_eig` (`n < -1e-9`) | Cohort B Prereg `-1e-9` | Cohort B Pre-Ser. In-Mem `min_eig` |
|---|---:|:---:|---:|:---:|---:|
| `K_Darboux_Shape_PSD` | `+2.200e-03` (`0`) | PASS | `-4.597e-11` (`0`) | PASS | `-1.164e-08` |
| `K_Darboux_ESP_PSD` | `+3.621e-04` (`0`) | PASS | `-9.306e-11` (`0`) | PASS | `-3.964e-08` |
| `K_Darboux_Color_PSD` | `+3.609e-04` (`0`) | PASS | `-1.978e-11` (`0`) | PASS | `-4.316e-09` |
| `K_Darboux_Field_PSD` | `+2.866e-03` (`0`) | PASS | `-2.919e-11` (`0`) | PASS | `-1.673e-08` |
| `K_Darboux_Field_Max` | `-2.287e+00` (`310`) | indefinite (non-PSD Max arm) | `-1.557e+00` (`161`) | indefinite (non-PSD Max arm) | `-1.557e+00` |
| `K_P3D_3D_ens` | `-2.142e-15` (`0`) | PASS | `-4.908e-16` (`0`) | PASS | `-1.975e-16` |
| `K_P3D_3D_flex` | `-1.054e-15` (`0`) | PASS | `+8.152e-16` (`0`) | PASS | `+2.745e-16` |
| `K_P3D_2D_topo` | `-3.444e-15` (`0`) | PASS | `-1.078e-15` (`0`) | PASS | `-3.492e-16` |
| `K_4pt_chiral_RBF` | `-5.856e-13` (`0`) | PASS | `-3.505e-13` (`0`) | PASS | `-2.985e-13` |
| `K_2D_E7c_full` | `-1.633e-15` (`0`) | PASS | `-6.100e-16` (`0`) | PASS | `-1.562e-16` |
| `K_R3D_v3_strict_PSD_full` | `+8.505e-03` (`0`) | PASS | `+9.579e-17` (`0`) | PASS | `-1.251e-10` |
| `K_R3D_v3_full_indefinite` | `-1.484e-01` (`21`) | indefinite (non-PSD Max arm) | `-2.028e-02` (`5`) | indefinite (non-PSD Max arm) | — |
| `K_PURE_SCHUR_2D_x_R3D_v3_strict_PSD` | `+2.935e-02` (`0`) | PASS | `+4.176e-02` (`0`) | PASS | `+4.176e-02` |
| `K_PURE_SCHUR_2D_x_R3D_v3_full_indefinite` | `+3.466e-02` (`0`) | indefinite (non-PSD Max arm) | `+3.650e-02` (`0`) | indefinite (non-PSD Max arm) | — |

**Exact Train-Fold-Fit PSD Audit (Repeat 0, all 5 outer training folds) & Exact FP64 Top-16 Min-Eigenvector Minor Audit:**
- Train-fold `K_R3D_v3_strict_PSD` worst `min_eig`: Cohort A = `+8.667e-03`, Cohort B = `-1.646e-15` (all `≥ -1e-9`).
- Train-fold `K_PURE_SCHUR_strict_PSD` worst `min_eig`: Cohort A = `+2.914e-02`, Cohort B = `+4.078e-02` (strictly positive definite!).
- Train-fold indefinite `K_R3D_v3_full` / `K_PURE_SCHUR_full` worst `min_eig`: Cohort A = `-1.118e-01` / `+3.449e-02`; Cohort B = `-1.237e-02` / `+3.643e-02`.

| Darboux PSD Channel | Cohort A FP64 Top-16 Minor `min_eig` | Cohort B FP64 Top-16 Minor `min_eig` | Exact FP64 PSD (`≥ -1e-12`)? |
|---|---:|---:|:---:|
| `K_Darboux_Shape_PSD` | `+3.051e-03` | `+1.553e-09` | PASS |
| `K_Darboux_ESP_PSD` | `+9.925e-04` | `+1.134e-09` | PASS |
| `K_Darboux_Color_PSD` | `+1.522e-03` | `+1.356e-09` | PASS |
| `K_Darboux_Field_PSD` | `+3.483e-03` | `+1.340e-09` | PASS |

## 3. Strict Novel-Scaffold Leaderboards (`20 × 5` Distinct Splits, `max OOF ECFP4 < 0.40`)

### Cohort B — Expanded ChEMBL SINGLE PROTEIN Bioisosteres (N=597, 28 targets)
- `N = 597`, `28` classes (`chance = 3.57%`), `287` clusters, `n_eff = 72.05` (max cluster wt `8.55%`, top-5 `19.03%`), fold class coverage = **`28/28` test**, **`28/28` train**, `cal_alpha_mean = 0.7265`, `max OOF ECFP4 (all 20 repeats) = 0.3951`.
- Harmonized `diag = 0.0` Nematic Lohe (`D = 192, γ = 10.0`) mean `PR_train`: `2D_E7c`: `28.92`, `R3D_v3_strict_PSD`: `25.26`, `R3D_v3_full`: `25.72`, `FUSE_PURE_SCHUR_2D_x_R3D_v3_full`: `28.81`, `FUSE_PURE_SCHUR_2D_x_R3D_v3_strict_PSD`: `28.59`.

| Rank | Arm | Bal. Acc. (%) | Split SD (%) | Micro Acc. (%) | Macro F1 (%) | STEMFREE Bal. (%) |
|---:|---|---:|---:|---:|---:|---:|
| 1 | `FUSE_PURE_SCHUR_2D_x_R3D_v1_plusQ` | **44.69** | 1.05 | 44.30 | 42.42 | — |
| 2 | `FUSE_PURE_SCHUR_2D_x_R3D_v3_full` | **43.05** | 0.65 | 42.55 | 42.30 | — |
| 3 | `FUSE_PURE_SCHUR_2D_x_R3D_v3_full_nys_D192_diag0` | **43.02** | 1.52 | 41.70 | 41.50 | — |
| 4 | `FUSE_INNER_CV_2D_x_R3D_v3_full` | **42.98** | 1.43 | 42.39 | 42.24 | — |
| 5 | `FUSE_PURE_SCHUR_2D_x_R3D_v3_strict_PSD` | **42.52** | 1.04 | 42.19 | 41.76 | — |
| 6 | `FUSE_ADD50_2D_plus_R3D_v3_full` | **42.49** | 0.88 | 42.09 | 41.08 | — |
| 7 | `FUSE_PURE_SCHUR_2D_x_Darboux_Max` | **42.16** | 1.04 | 41.78 | 41.88 | — |
| 8 | `FUSE_PURE_SCHUR_2D_x_R3D_v3_strict_PSD_nys_D192_diag0` | **41.81** | 1.40 | 40.62 | 40.34 | — |
| 9 | `FUSE_INNER_CV_2D_x_P3D_2D_topo_cal` | **41.42** | 1.44 | 41.27 | 40.98 | — |
| 10 | `FUSE_PURE_SCHUR_2D_x_Darboux_PSD` | **41.25** | 1.22 | 40.48 | 40.31 | — |
| 11 | `FUSE_PURE_SCHUR_2D_x_SIZE_CHARGE` | **41.23** | 1.29 | 41.02 | 40.39 | — |
| 12 | `2D_E7c_rawknn` | **40.60** | 0.96 | 40.28 | 39.79 | — |
| 13 | `FUSE_PURE_SCHUR_2D_x_RAND` | **39.00** | 1.60 | 38.66 | 38.73 | — |
| 14 | `2D_E7c_nys_D192_diag0` | **38.72** | 1.29 | 37.78 | 37.14 | — |
| 15 | `FUSE_PURE_SCHUR_2D_x_P3D_3D_ens` | **37.83** | 1.00 | 37.66 | 37.81 | — |
| 16 | `FUSE_PURE_SCHUR_2D_x_GEOM_v2b` | **37.81** | 1.15 | 38.42 | 36.97 | — |
| 17 | `FUSE_PURE_SCHUR_2D_x_P3D_2D_topo` | **37.76** | 1.23 | 37.98 | 37.63 | — |
| 18 | `FUSE_PURE_SCHUR_2D_x_P3D_2D_topo_cal` | **37.10** | 0.79 | 37.47 | 37.26 | — |
| 19 | `FUSE_PURE_SCHUR_2D_x_R3D_v3_full_lohe_D192_diag0` | **35.94** | 0.91 | 35.50 | 34.59 | — |
| 20 | `FUSE_PURE_SCHUR_2D_x_R3D_v3_strict_PSD_lohe_D192_diag0` | **34.68** | 1.08 | 34.40 | 33.52 | — |
| 21 | `FUSE_PURE_SCHUR_2D_x_P3D_2D_topo_cal_nys_D192_diag0` | **33.58** | 1.00 | 33.35 | 32.50 | — |
| 22 | `2D_E7c_lohe_D192_diag0` | **32.72** | 1.38 | 32.49 | 30.89 | — |
| 23 | `R3D_v1_plusQ_rawknn` | **31.31** | 1.07 | 33.63 | 29.94 | — |
| 24 | `R3D_v3_full_rawknn` | **29.42** | 0.97 | 30.86 | 27.55 | — |
| 25 | `R3D_v3_full_nys_D192_diag0` | **29.12** | 1.05 | 31.52 | 26.77 | — |
| 26 | `R3D_v3_strict_PSD_rawknn` | **28.18** | 0.78 | 29.55 | 26.29 | — |
| 27 | `K_Darboux_Field_Max_rawknn` | **26.85** | 0.90 | 27.91 | 25.92 | — |
| 28 | `R3D_v3_strict_PSD_nys_D192_diag0` | **26.62** | 1.13 | 28.46 | 24.64 | — |
| 29 | `R3D_v3_full_lohe_D192_diag0` | **26.62** | 1.11 | 27.69 | 23.22 | — |
| 30 | `P3D_3D_flex_rawknn` | **23.60** | 1.18 | 24.20 | 21.52 | — |
| 31 | `R3D_v3_strict_PSD_lohe_D192_diag0` | **22.82** | 0.94 | 24.35 | 19.83 | — |
| 32 | `P3D_2D_topo_cal_rawknn` | **22.48** | 1.20 | 23.67 | 20.92 | — |
| 33 | `P3D_2D_topo_rawknn` | **22.44** | 0.97 | 23.58 | 21.49 | — |
| 34 | `P3D_3D_ens_matched_rawknn` | **22.29** | 0.93 | 23.41 | 20.37 | — |
| 35 | `GEOM_v2b_rawknn` | **21.58** | 0.72 | 27.41 | 21.80 | — |
| 36 | `P3D_3D_single_matched_rawknn` | **21.45** | 0.91 | 22.61 | 19.31 | — |
| 37 | `SIZE_CHARGE_NULL_rawknn` | **18.90** | 1.02 | 20.23 | 18.27 | — |
| 38 | `K_Darboux_ESP_PSD_rawknn` | **17.59** | 0.68 | 19.44 | 16.57 | — |
| 39 | `K_Darboux_Field_PSD_rawknn` | **16.53** | 0.79 | 19.11 | 17.64 | — |
| 40 | `K_Darboux_Color_PSD_rawknn` | **14.99** | 0.67 | 17.43 | 17.19 | — |
| 41 | `K_Darboux_Shape_PSD_rawknn` | **12.68** | 0.67 | 15.88 | 13.23 | — |
| 42 | `P3D_4pt_chiral_rawknn` | **4.09** | 0.39 | 5.69 | 2.23 | — |
| 43 | `RANDOM_NULL_rawknn` | **2.45** | 0.57 | 3.42 | 2.33 | — |

### Cohort A — Tier1_ATC2_N1011
- `N = 1011`, `27` classes (`chance = 3.70%`), `469` clusters, `n_eff = 60.48` (max cluster wt `7.23%`, top-5 `23.14%`), fold class coverage = **`26/27` test**, **`27/27` train**, `cal_alpha_mean = 0.7314`, `max OOF ECFP4 (all 20 repeats) = 0.3980`.
- Harmonized `diag = 0.0` Nematic Lohe (`D = 192, γ = 10.0`) mean `PR_train`: `2D_E7c`: `32.69`, `R3D_v3_strict_PSD`: `29.95`, `R3D_v3_full`: `29.83`, `FUSE_PURE_SCHUR_2D_x_R3D_v3_full`: `32.82`, `FUSE_PURE_SCHUR_2D_x_R3D_v3_strict_PSD`: `32.83`.

| Rank | Arm | Bal. Acc. (%) | Split SD (%) | Micro Acc. (%) | Macro F1 (%) | STEMFREE Bal. (%) |
|---:|---|---:|---:|---:|---:|---:|
| 1 | `FUSE_PURE_SCHUR_2D_x_R3D_v1_plusQ` | **32.51** | 0.85 | 38.20 | 30.64 | 27.76 |
| 2 | `FUSE_PURE_SCHUR_2D_x_R3D_v3_full` | **32.37** | 0.62 | 38.28 | 30.77 | 27.35 |
| 3 | `FUSE_PURE_SCHUR_2D_x_R3D_v3_strict_PSD` | **31.89** | 0.60 | 38.07 | 30.43 | 27.98 |
| 4 | `FUSE_INNER_CV_2D_x_R3D_v3_full` | **31.83** | 0.59 | 37.51 | 30.42 | 26.48 |
| 5 | `FUSE_PURE_SCHUR_2D_x_R3D_v3_full_nys_D192_diag0` | **31.70** | 0.69 | 37.92 | 30.29 | 26.81 |
| 6 | `FUSE_PURE_SCHUR_2D_x_R3D_v3_strict_PSD_nys_D192_diag0` | **31.47** | 0.60 | 38.01 | 29.97 | 26.96 |
| 7 | `FUSE_PURE_SCHUR_2D_x_R3D_v2_full` | **31.45** | 0.70 | 37.63 | 29.93 | 26.46 |
| 8 | `FUSE_ADD50_2D_plus_R3D_v3_full` | **31.41** | 0.52 | 37.33 | 29.76 | 26.83 |
| 9 | `FUSE_PURE_SCHUR_2D_x_Darboux_PSD` | **30.82** | 0.66 | 37.01 | 29.72 | 25.74 |
| 10 | `FUSE_INNER_CV_2D_x_P3D_2D_topo_cal` | **30.79** | 0.68 | 37.27 | 29.50 | 27.06 |
| 11 | `FUSE_PURE_SCHUR_2D_x_P3D_2D_topo_cal` | **29.62** | 0.55 | 36.52 | 27.87 | 28.47 |
| 12 | `FUSE_PURE_SCHUR_2D_x_GEOM_v2b` | **29.44** | 1.15 | 35.62 | 28.04 | 24.70 |
| 13 | `FUSE_PURE_SCHUR_2D_x_Darboux_Max` | **29.42** | 0.61 | 35.27 | 27.54 | 24.99 |
| 14 | `FUSE_PURE_SCHUR_2D_x_P3D_2D_topo` | **29.30** | 0.58 | 35.98 | 27.78 | 28.11 |
| 15 | `2D_E7c_nys_D192_diag0` | **29.00** | 0.87 | 34.93 | 27.44 | 24.44 |
| 16 | `2D_E7c_rawknn` | **28.87** | 0.72 | 35.27 | 27.70 | 24.34 |
| 17 | `FUSE_PURE_SCHUR_2D_x_P3D_3D_ens` | **28.85** | 0.51 | 35.91 | 27.29 | 27.29 |
| 18 | `FUSE_PURE_SCHUR_2D_x_SIZE_CHARGE` | **28.76** | 0.54 | 36.09 | 26.96 | 24.35 |
| 19 | `FUSE_PURE_SCHUR_2D_x_P3D_2D_topo_cal_nys_D192_diag0` | **27.62** | 0.63 | 34.81 | 26.07 | 27.21 |
| 20 | `FUSE_PURE_SCHUR_2D_x_RAND` | **27.43** | 1.34 | 33.60 | 26.53 | 23.05 |
| 21 | `FUSE_PURE_SCHUR_2D_x_R3D_v3_full_lohe_D192_diag0` | **26.04** | 0.83 | 32.17 | 24.09 | 23.81 |
| 22 | `FUSE_PURE_SCHUR_2D_x_R3D_v3_strict_PSD_lohe_D192_diag0` | **25.67** | 0.65 | 31.83 | 23.69 | 24.04 |
| 23 | `R3D_v3_full_nys_D192_diag0` | **24.42** | 0.73 | 30.68 | 22.59 | 21.96 |
| 24 | `R3D_v3_full_rawknn` | **24.32** | 0.41 | 30.37 | 22.41 | 22.51 |
| 25 | `R3D_v3_strict_PSD_nys_D192_diag0` | **24.21** | 0.69 | 30.81 | 22.57 | 22.61 |
| 26 | `R3D_v2_full_rawknn` | **24.02** | 0.80 | 30.65 | 21.84 | 22.18 |
| 27 | `2D_E7c_lohe_D192_diag0` | **23.95** | 0.87 | 29.74 | 22.19 | 21.63 |
| 28 | `R3D_v3_strict_PSD_rawknn` | **23.11** | 0.43 | 30.01 | 21.51 | 22.39 |
| 29 | `R3D_v3_full_lohe_D192_diag0` | **22.18** | 0.80 | 28.14 | 20.32 | 20.59 |
| 30 | `R3D_v3_strict_PSD_lohe_D192_diag0` | **21.79** | 0.83 | 28.08 | 20.09 | 20.51 |
| 31 | `P3D_3D_flex_rawknn` | **21.47** | 0.59 | 28.34 | 20.06 | 20.29 |
| 32 | `P3D_2D_topo_rawknn` | **21.11** | 0.53 | 28.08 | 19.70 | 21.72 |
| 33 | `R3D_v1_plusQ_rawknn` | **20.92** | 0.90 | 26.64 | 19.72 | 19.82 |
| 34 | `P3D_2D_topo_cal_rawknn` | **20.58** | 0.50 | 27.78 | 19.29 | 19.44 |
| 35 | `P3D_3D_v2_matched_rawknn` | **19.91** | 0.58 | 27.55 | 18.21 | 19.25 |
| 36 | `P3D_3D_ens_matched_rawknn` | **19.88** | 0.65 | 27.91 | 18.46 | 18.95 |
| 37 | `P3D_3D_single_matched_rawknn` | **19.73** | 0.70 | 27.83 | 18.31 | 19.19 |
| 38 | `K_Darboux_Field_Max_rawknn` | **18.74** | 0.60 | 22.00 | 16.68 | 16.63 |
| 39 | `GEOM_v2b_rawknn` | **17.46** | 0.55 | 22.86 | 17.14 | 13.97 |
| 40 | `K_Darboux_Field_PSD_rawknn` | **17.23** | 0.53 | 22.35 | 15.28 | 17.84 |
| 41 | `K_Darboux_Color_PSD_rawknn` | **16.30** | 0.62 | 20.69 | 14.99 | 16.13 |
| 42 | `SIZE_CHARGE_NULL_rawknn` | **16.01** | 0.76 | 25.19 | 15.74 | 15.55 |
| 43 | `K_Darboux_ESP_PSD_rawknn` | **15.93** | 0.49 | 19.73 | 14.16 | 15.60 |
| 44 | `K_ROCS_Combo_v2_rawknn` | **14.67** | 0.63 | 19.29 | 12.79 | 13.31 |
| 45 | `K_Darboux_Shape_PSD_rawknn` | **11.43** | 0.40 | 16.91 | 10.07 | 11.71 |
| 46 | `P3D_4pt_chiral_rawknn` | **3.97** | 0.44 | 11.71 | 2.25 | 4.22 |
| 47 | `RANDOM_NULL_rawknn` | **3.50** | 0.47 | 8.27 | 3.05 | 4.09 |

### Cohort A — Tier2_ATC3_Mechanism
- `N = 709`, `29` classes (`chance = 3.45%`), `367` clusters, `n_eff = 53.5` (max cluster wt `8.03%`, top-5 `24.35%`), fold class coverage = **`25/29` test**, **`28/29` train**, `cal_alpha_mean = 0.728`, `max OOF ECFP4 (all 20 repeats) = 0.3980`.
- Harmonized `diag = 0.0` Nematic Lohe (`D = 192, γ = 10.0`) mean `PR_train`: `2D_E7c`: `30.32`, `R3D_v3_strict_PSD`: `26.93`, `R3D_v3_full`: `26.84`, `FUSE_PURE_SCHUR_2D_x_R3D_v3_full`: `30.02`, `FUSE_PURE_SCHUR_2D_x_R3D_v3_strict_PSD`: `30.01`.

| Rank | Arm | Bal. Acc. (%) | Split SD (%) | Micro Acc. (%) | Macro F1 (%) | STEMFREE Bal. (%) |
|---:|---|---:|---:|---:|---:|---:|
| 1 | `FUSE_PURE_SCHUR_2D_x_Darboux_PSD` | **29.88** | 0.70 | 35.99 | 29.96 | 27.46 |
| 2 | `FUSE_PURE_SCHUR_2D_x_R3D_v2_full` | **29.82** | 0.71 | 35.66 | 30.52 | 29.49 |
| 3 | `FUSE_PURE_SCHUR_2D_x_R3D_v3_full` | **29.17** | 0.95 | 35.23 | 29.62 | 28.56 |
| 4 | `FUSE_PURE_SCHUR_2D_x_R3D_v3_strict_PSD` | **29.00** | 0.92 | 35.30 | 29.08 | 28.11 |
| 5 | `FUSE_PURE_SCHUR_2D_x_R3D_v3_strict_PSD_nys_D192_diag0` | **28.96** | 0.80 | 36.27 | 28.79 | 29.52 |
| 6 | `FUSE_INNER_CV_2D_x_R3D_v3_full` | **28.92** | 1.00 | 35.18 | 29.29 | 28.60 |
| 7 | `FUSE_PURE_SCHUR_2D_x_R3D_v3_full_nys_D192_diag0` | **28.86** | 0.83 | 36.06 | 28.89 | 28.82 |
| 8 | `FUSE_PURE_SCHUR_2D_x_R3D_v1_plusQ` | **28.77** | 0.79 | 34.71 | 28.65 | 27.62 |
| 9 | `FUSE_PURE_SCHUR_2D_x_P3D_2D_topo_cal` | **27.86** | 0.78 | 34.37 | 27.31 | 28.54 |
| 10 | `FUSE_INNER_CV_2D_x_P3D_2D_topo_cal` | **27.81** | 1.23 | 34.36 | 28.02 | 26.76 |
| 11 | `FUSE_ADD50_2D_plus_R3D_v3_full` | **27.56** | 1.06 | 34.27 | 27.34 | 27.37 |
| 12 | `FUSE_PURE_SCHUR_2D_x_GEOM_v2b` | **27.48** | 0.78 | 33.68 | 27.77 | 28.87 |
| 13 | `2D_E7c_rawknn` | **27.25** | 0.56 | 33.45 | 27.37 | 27.29 |
| 14 | `FUSE_PURE_SCHUR_2D_x_Darboux_Max` | **27.00** | 0.50 | 32.78 | 26.64 | 25.79 |
| 15 | `FUSE_PURE_SCHUR_2D_x_P3D_2D_topo` | **26.83** | 0.79 | 33.22 | 26.19 | 28.56 |
| 16 | `2D_E7c_nys_D192_diag0` | **26.45** | 0.70 | 33.38 | 26.58 | 26.03 |
| 17 | `FUSE_PURE_SCHUR_2D_x_P3D_3D_ens` | **26.44** | 0.69 | 32.68 | 25.69 | 28.66 |
| 18 | `FUSE_PURE_SCHUR_2D_x_RAND` | **26.00** | 1.04 | 32.19 | 26.33 | 25.99 |
| 19 | `FUSE_PURE_SCHUR_2D_x_P3D_2D_topo_cal_nys_D192_diag0` | **25.62** | 0.71 | 33.19 | 24.80 | 28.78 |
| 20 | `FUSE_PURE_SCHUR_2D_x_R3D_v3_strict_PSD_lohe_D192_diag0` | **24.53** | 1.13 | 31.61 | 23.80 | 25.50 |
| 21 | `FUSE_PURE_SCHUR_2D_x_R3D_v3_full_lohe_D192_diag0` | **24.05** | 0.84 | 31.19 | 23.26 | 24.13 |
| 22 | `FUSE_PURE_SCHUR_2D_x_SIZE_CHARGE` | **24.03** | 0.80 | 31.26 | 23.76 | 25.56 |
| 23 | `R3D_v3_full_nys_D192_diag0` | **23.45** | 0.91 | 29.90 | 21.86 | 22.17 |
| 24 | `R3D_v3_full_rawknn` | **22.99** | 0.70 | 29.34 | 20.96 | 23.05 |
| 25 | `R3D_v3_strict_PSD_nys_D192_diag0` | **22.65** | 0.71 | 29.62 | 21.17 | 23.09 |
| 26 | `R3D_v2_full_rawknn` | **22.64** | 0.74 | 29.15 | 20.65 | 23.71 |
| 27 | `R3D_v3_strict_PSD_rawknn` | **22.38** | 0.63 | 29.04 | 20.50 | 23.80 |
| 28 | `2D_E7c_lohe_D192_diag0` | **21.89** | 0.84 | 28.29 | 21.72 | 19.48 |
| 29 | `P3D_3D_flex_rawknn` | **21.76** | 0.70 | 28.24 | 20.69 | 21.65 |
| 30 | `P3D_3D_ens_matched_rawknn` | **21.59** | 0.77 | 28.03 | 20.28 | 21.99 |
| 31 | `R3D_v3_full_lohe_D192_diag0` | **21.06** | 0.73 | 27.67 | 19.45 | 20.94 |
| 32 | `P3D_2D_topo_cal_rawknn` | **20.83** | 0.79 | 27.03 | 19.77 | 20.56 |
| 33 | `R3D_v3_strict_PSD_lohe_D192_diag0` | **20.69** | 0.82 | 27.36 | 19.18 | 21.65 |
| 34 | `P3D_3D_v2_matched_rawknn` | **20.59** | 0.62 | 27.76 | 19.12 | 21.25 |
| 35 | `P3D_3D_single_matched_rawknn` | **20.41** | 0.77 | 27.05 | 19.17 | 20.49 |
| 36 | `P3D_2D_topo_rawknn` | **20.14** | 0.52 | 26.16 | 18.81 | 21.99 |
| 37 | `R3D_v1_plusQ_rawknn` | **19.01** | 0.65 | 25.03 | 18.09 | 22.20 |
| 38 | `K_Darboux_Color_PSD_rawknn` | **18.47** | 0.61 | 23.45 | 15.38 | 18.04 |
| 39 | `K_Darboux_Field_PSD_rawknn` | **17.96** | 0.69 | 23.49 | 14.74 | 17.13 |
| 40 | `K_Darboux_Field_Max_rawknn` | **17.56** | 0.71 | 21.75 | 16.42 | 13.79 |
| 41 | `K_Darboux_ESP_PSD_rawknn` | **16.85** | 0.62 | 20.48 | 14.20 | 16.51 |
| 42 | `GEOM_v2b_rawknn` | **15.72** | 0.50 | 21.38 | 13.99 | 16.23 |
| 43 | `K_ROCS_Combo_v2_rawknn` | **15.59** | 0.50 | 19.50 | 14.49 | 14.51 |
| 44 | `SIZE_CHARGE_NULL_rawknn` | **14.10** | 0.51 | 22.11 | 12.68 | 14.74 |
| 45 | `K_Darboux_Shape_PSD_rawknn` | **12.87** | 0.65 | 16.80 | 10.74 | 11.64 |
| 46 | `P3D_4pt_chiral_rawknn` | **3.14** | 0.46 | 5.46 | 1.84 | 3.62 |
| 47 | `RANDOM_NULL_rawknn` | **2.91** | 0.51 | 5.11 | 2.61 | 3.01 |

### Cohort A — Tier3_ChEMBL_SingleTarget
- `N = 352`, `20` classes (`chance = 5.00%`), `117` clusters, `n_eff = 34.71` (max cluster wt `8.04%`, top-5 `27.83%`), fold class coverage = **`12/20` test**, **`18/20` train**, `cal_alpha_mean = 0.7213`, `max OOF ECFP4 (all 20 repeats) = 0.3951`.
- Harmonized `diag = 0.0` Nematic Lohe (`D = 192, γ = 10.0`) mean `PR_train`: `2D_E7c`: `21.81`, `R3D_v3_strict_PSD`: `21.33`, `R3D_v3_full`: `21.65`, `FUSE_PURE_SCHUR_2D_x_R3D_v3_full`: `21.80`, `FUSE_PURE_SCHUR_2D_x_R3D_v3_strict_PSD`: `21.79`.

| Rank | Arm | Bal. Acc. (%) | Split SD (%) | Micro Acc. (%) | Macro F1 (%) | STEMFREE Bal. (%) |
|---:|---|---:|---:|---:|---:|---:|
| 1 | `FUSE_PURE_SCHUR_2D_x_R3D_v3_full_nys_D192_diag0` | **28.58** | 0.86 | 34.09 | 28.61 | 32.56 |
| 2 | `FUSE_PURE_SCHUR_2D_x_R3D_v3_strict_PSD_nys_D192_diag0` | **28.34** | 0.91 | 33.82 | 28.00 | 35.28 |
| 3 | `FUSE_PURE_SCHUR_2D_x_R3D_v1_plusQ` | **28.11** | 1.09 | 33.40 | 28.37 | 35.29 |
| 4 | `FUSE_PURE_SCHUR_2D_x_Darboux_PSD` | **27.40** | 0.95 | 31.75 | 25.94 | 27.35 |
| 5 | `FUSE_PURE_SCHUR_2D_x_P3D_2D_topo_cal_nys_D192_diag0` | **27.34** | 1.25 | 33.12 | 25.73 | 31.55 |
| 6 | `FUSE_PURE_SCHUR_2D_x_R3D_v3_strict_PSD` | **27.27** | 1.00 | 32.68 | 26.82 | 33.32 |
| 7 | `FUSE_PURE_SCHUR_2D_x_R3D_v3_full` | **27.26** | 0.83 | 32.77 | 26.86 | 35.34 |
| 8 | `FUSE_PURE_SCHUR_2D_x_R3D_v2_full` | **27.11** | 0.89 | 32.66 | 27.22 | 35.69 |
| 9 | `FUSE_PURE_SCHUR_2D_x_P3D_2D_topo` | **26.77** | 1.20 | 33.66 | 27.57 | 28.93 |
| 10 | `FUSE_PURE_SCHUR_2D_x_P3D_2D_topo_cal` | **26.61** | 1.26 | 32.56 | 26.79 | 33.03 |
| 11 | `FUSE_INNER_CV_2D_x_R3D_v3_full` | **26.36** | 1.09 | 32.17 | 25.99 | 32.61 |
| 12 | `FUSE_PURE_SCHUR_2D_x_SIZE_CHARGE` | **26.05** | 0.83 | 31.46 | 26.56 | 32.73 |
| 13 | `FUSE_PURE_SCHUR_2D_x_Darboux_Max` | **25.86** | 0.62 | 31.75 | 25.60 | 30.11 |
| 14 | `FUSE_PURE_SCHUR_2D_x_P3D_3D_ens` | **25.82** | 0.96 | 31.78 | 25.72 | 32.21 |
| 15 | `FUSE_PURE_SCHUR_2D_x_R3D_v3_strict_PSD_lohe_D192_diag0` | **25.60** | 1.43 | 31.09 | 25.31 | 30.16 |
| 16 | `FUSE_ADD50_2D_plus_R3D_v3_full` | **25.40** | 0.54 | 31.82 | 24.33 | 33.33 |
| 17 | `FUSE_PURE_SCHUR_2D_x_R3D_v3_full_lohe_D192_diag0` | **25.12** | 0.95 | 30.85 | 24.87 | 29.24 |
| 18 | `R3D_v3_full_nys_D192_diag0` | **24.64** | 0.83 | 31.52 | 23.79 | 33.53 |
| 19 | `FUSE_INNER_CV_2D_x_P3D_2D_topo_cal` | **24.16** | 1.52 | 30.23 | 23.96 | 28.92 |
| 20 | `2D_E7c_nys_D192_diag0` | **23.99** | 1.27 | 30.06 | 23.19 | 27.52 |
| 21 | `FUSE_PURE_SCHUR_2D_x_GEOM_v2b` | **23.93** | 0.93 | 29.39 | 24.18 | 33.76 |
| 22 | `R3D_v1_plusQ_rawknn` | **23.55** | 1.08 | 28.10 | 21.43 | 33.75 |
| 23 | `R3D_v3_full_rawknn` | **23.03** | 0.55 | 31.42 | 21.56 | 27.36 |
| 24 | `R3D_v3_full_lohe_D192_diag0` | **23.01** | 1.16 | 29.47 | 21.99 | 32.34 |
| 25 | `FUSE_PURE_SCHUR_2D_x_RAND` | **22.59** | 1.46 | 28.54 | 22.47 | 26.17 |
| 26 | `R3D_v3_strict_PSD_rawknn` | **22.25** | 0.92 | 30.09 | 20.69 | 27.01 |
| 27 | `R3D_v3_strict_PSD_nys_D192_diag0` | **21.80** | 1.00 | 28.07 | 21.27 | 28.48 |
| 28 | `2D_E7c_lohe_D192_diag0` | **21.45** | 0.88 | 26.78 | 20.65 | 27.58 |
| 29 | `2D_E7c_rawknn` | **21.44** | 0.97 | 27.56 | 21.80 | 26.33 |
| 30 | `R3D_v3_strict_PSD_lohe_D192_diag0` | **20.82** | 0.98 | 26.61 | 20.21 | 27.81 |
| 31 | `R3D_v2_full_rawknn` | **20.66** | 0.61 | 28.67 | 19.26 | 27.25 |
| 32 | `P3D_3D_flex_rawknn` | **18.72** | 0.97 | 26.75 | 18.64 | 22.81 |
| 33 | `K_Darboux_ESP_PSD_rawknn` | **18.67** | 0.73 | 25.62 | 17.47 | 17.23 |
| 34 | `P3D_3D_ens_matched_rawknn` | **18.58** | 0.98 | 25.30 | 18.30 | 20.47 |
| 35 | `K_Darboux_Field_Max_rawknn` | **18.55** | 0.99 | 26.80 | 16.48 | 17.66 |
| 36 | `P3D_3D_v2_matched_rawknn` | **17.98** | 0.98 | 24.42 | 17.23 | 19.65 |
| 37 | `P3D_3D_single_matched_rawknn` | **17.32** | 1.06 | 24.67 | 16.90 | 18.26 |
| 38 | `P3D_2D_topo_rawknn` | **17.20** | 0.96 | 23.88 | 17.05 | 20.06 |
| 39 | `P3D_2D_topo_cal_rawknn` | **17.01** | 0.83 | 23.25 | 17.13 | 17.46 |
| 40 | `GEOM_v2b_rawknn` | **16.90** | 1.06 | 19.46 | 15.43 | 24.07 |
| 41 | `K_Darboux_Shape_PSD_rawknn` | **15.74** | 0.80 | 21.16 | 14.93 | 13.65 |
| 42 | `SIZE_CHARGE_NULL_rawknn` | **15.70** | 1.40 | 20.38 | 15.44 | 17.28 |
| 43 | `K_Darboux_Field_PSD_rawknn` | **15.56** | 0.64 | 21.24 | 14.39 | 16.22 |
| 44 | `K_Darboux_Color_PSD_rawknn` | **14.97** | 0.80 | 20.04 | 13.64 | 14.07 |
| 45 | `K_ROCS_Combo_v2_rawknn` | **12.27** | 0.69 | 19.59 | 10.64 | 15.58 |
| 46 | `P3D_4pt_chiral_rawknn` | **5.28** | 0.27 | 10.16 | 2.76 | 7.50 |
| 47 | `RANDOM_NULL_rawknn` | **3.13** | 0.79 | 5.38 | 2.73 | 4.24 |

## 4. Exploratory Contrasts (`m_exp = 32`, Holm–Bonferroni Adjusted)

| Exploratory Contrast | Cohort | `A` (%) | `B` (%) | Δ (pp) | 95% CI (pp) | 1-Sided Sign-Flip `p` | `p_holm_exp` | Exploratory Sig? |
|---|---|---:|---:|---:|---:|---:|---:|:---:|
| `EXP_darboux_psd_gt_rocs_v2_atc2` | `cohort_a_tier1_atc2` | 17.23 | 14.67 | +2.56 | [+0.40, +4.82] | 0.008299 | 0.174279 | no |
| `EXP_darboux_max_gt_darboux_psd_atc2` | `cohort_a_tier1_atc2` | 18.74 | 17.23 | +1.51 | [-0.95, +4.04] | 0.114489 | 1.000000 | no |
| `EXP_darboux_max_gt_darboux_psd_cohort_b` | `cohort_b_single_protein` | 26.85 | 16.53 | +10.32 | [+6.55, +14.56] | ≤ 1.0e-4 (0/10,000) | ≤ 0.003200 | YES |
| `EXP_r3d_v3_psd_gt_r3d_v2_full_atc2` | `cohort_a_tier1_atc2` | 23.11 | 24.02 | -0.91 | [-2.66, +0.65] | 0.860414 | 1.000000 | no |
| `EXP_r3d_v3_full_gt_size_charge_atc2` | `cohort_a_tier1_atc2` | 24.32 | 16.01 | +8.31 | [+3.71, +12.74] | 0.000600 | 0.015000 | YES |
| `EXP_r3d_v3_full_gt_size_charge_cohort_b` | `cohort_b_single_protein` | 29.42 | 18.90 | +10.51 | [+6.17, +15.12] | ≤ 1.0e-4 (0/10,000) | ≤ 0.003200 | YES |
| `EXP_r3d_v3_full_vs_2d_e7c_atc2` | `cohort_a_tier1_atc2` | 24.32 | 28.87 | -4.55 | [-9.12, +0.05] | 0.970803 | 1.000000 | no |
| `EXP_r3d_v3_full_vs_2d_e7c_cohort_b` | `cohort_b_single_protein` | 29.42 | 40.60 | -11.19 | [-17.87, -5.26] | 1.000000 | 1.000000 | no |
| `EXP_ADVERSE_2d_e7c_gt_r3d_v3_full_atc2` | `cohort_a_tier1_atc2` | 28.87 | 24.32 | +4.55 | [+0.03, +9.14] | 0.027297 | 0.436752 | no |
| `EXP_ADVERSE_2d_e7c_gt_r3d_v3_full_cohort_b` | `cohort_b_single_protein` | 40.60 | 29.42 | +11.19 | [+5.11, +18.01] | ≤ 1.0e-4 (0/10,000) | ≤ 0.003200 | YES |
| `EXP_p3d_ens_gt_p3d_2d_raw_cohort_b` | `cohort_b_single_protein` | 22.29 | 22.44 | -0.15 | [-2.67, +2.57] | 0.541046 | 1.000000 | no |
| `EXP_p3d_ens_gt_p3d_2d_cal_cohort_b` | `cohort_b_single_protein` | 22.29 | 22.48 | -0.20 | [-2.12, +1.74] | 0.585441 | 1.000000 | no |
| `EXP_p3d_ens_gt_p3d_2d_cal_atc2` | `cohort_a_tier1_atc2` | 19.88 | 20.58 | -0.69 | [-2.27, +0.80] | 0.815318 | 1.000000 | no |
| `EXP_p3d_ens_gt_p3d_single_v3_cohort_b` | `cohort_b_single_protein` | 22.29 | 21.45 | +0.84 | [-0.53, +2.29] | 0.103290 | 1.000000 | no |
| `EXP_pure_schur_psd_gt_2d_e7c_cohort_b` | `cohort_b_single_protein` | 42.52 | 40.60 | +1.91 | [-1.59, +5.25] | 0.137986 | 1.000000 | no |
| `EXP_pure_schur_psd_gt_p2cal_placebo_cohort_b` | `cohort_b_single_protein` | 42.52 | 37.10 | +5.41 | [+2.87, +8.16] | ≤ 1.0e-4 (0/10,000) | ≤ 0.003200 | YES |
| `EXP_pure_schur_full_gt_2d_e7c_atc2` | `cohort_a_tier1_atc2` | 32.37 | 28.87 | +3.50 | [+0.33, +6.70] | 0.017998 | 0.323964 | no |
| `EXP_pure_schur_full_gt_p2cal_placebo_atc2` | `cohort_a_tier1_atc2` | 32.37 | 29.62 | +2.75 | [+0.43, +5.21] | 0.012199 | 0.231781 | no |
| `EXP_pure_schur_full_gt_2d_e7c_atc3` | `cohort_a_tier2_atc3` | 29.17 | 27.25 | +1.92 | [-0.18, +4.39] | 0.032297 | 0.484455 | no |
| `EXP_pure_schur_full_gt_p2cal_placebo_atc3` | `cohort_a_tier2_atc3` | 29.17 | 27.86 | +1.30 | [-1.57, +3.95] | 0.178682 | 1.000000 | no |
| `EXP_pure_schur_full_gt_2d_e7c_fda_tgt` | `cohort_a_tier3_target` | 27.26 | 21.44 | +5.82 | [+2.12, +10.17] | 0.002500 | 0.060000 | no |
| `EXP_pure_schur_full_gt_p2cal_placebo_fda_tgt` | `cohort_a_tier3_target` | 27.26 | 26.61 | +0.65 | [-3.26, +4.58] | 0.367463 | 1.000000 | no |
| `EXP_pure_schur_gt_inner_cv_cohort_b` | `cohort_b_single_protein` | 43.05 | 42.98 | +0.07 | [-1.66, +1.72] | 0.465653 | 1.000000 | no |
| `EXP_pure_schur_gt_inner_cv_atc2` | `cohort_a_tier1_atc2` | 32.37 | 31.83 | +0.54 | [-0.55, +1.52] | 0.143886 | 1.000000 | no |
| `EXP_nys_pure_schur_gt_rawknn_cohort_b` | `cohort_b_single_protein` | 43.02 | 43.05 | -0.03 | [-2.62, +2.75] | 0.518048 | 1.000000 | no |
| `EXP_nys_pure_schur_gt_2d_nys_cohort_b` | `cohort_b_single_protein` | 43.02 | 38.72 | +4.29 | [+1.28, +7.38] | 0.002700 | 0.062100 | no |
| `EXP_nys_pure_schur_gt_p2cal_nys_cohort_b` | `cohort_b_single_protein` | 43.02 | 33.58 | +9.44 | [+5.60, +13.77] | ≤ 1.0e-4 (0/10,000) | ≤ 0.003200 | YES |
| `EXP_nys_pure_schur_gt_lohe_atc2` | `cohort_a_tier1_atc2` | 31.70 | 26.04 | +5.66 | [+3.73, +7.79] | ≤ 1.0e-4 (0/10,000) | ≤ 0.003200 | YES |
| `EXP_nys_pure_schur_gt_2d_nys_atc2` | `cohort_a_tier1_atc2` | 31.70 | 29.00 | +2.69 | [+0.22, +5.01] | 0.018598 | 0.323964 | no |
| `EXP_nys_pure_schur_gt_p2cal_nys_atc2` | `cohort_a_tier1_atc2` | 31.70 | 27.62 | +4.07 | [+1.67, +6.83] | 0.000400 | 0.010400 | YES |
| `EXP_nys_pure_schur_gt_2d_nys_atc3` | `cohort_a_tier2_atc3` | 28.86 | 26.45 | +2.40 | [+0.27, +4.73] | 0.008699 | 0.174279 | no |
| `EXP_nys_pure_schur_gt_2d_nys_fda_tgt` | `cohort_a_tier3_target` | 28.58 | 23.99 | +4.60 | [+1.08, +8.41] | 0.005899 | 0.129778 | no |

## 4.5. Physical & Mechanistic Synthesis (Incorporating Post-Fable-5.2 Ablations)

1. **De-Confounded `V3-H1` Decomposition & Aggregation × Pose-Family Interaction (`P1-3` & `P1-R2-1` Resolved):** Pre-registered `V3-H1` (`K_Darboux_Field_Max` `18.74%` vs `K_ROCS_Combo_v2` `14.67%`, `+4.07 pp`, `p_holm7 = 0.001200`) is a **composite** v3-vs-v2 upgrade bundling pose family (`local triangles ∪ 4 inertial flips`), channel weights (`0.25/0.30/0.45` vs `0.30/0.30/0.40`), conformers (top-2 aqueous Boltzmann vs single vacuum), and charges. Isolating pose family with conformers, charges, and `0.25/0.30/0.45` weights 100% fixed (`results_r3d_v3_post_fable_audit.json`) reveals a **genuine Aggregation × Pose-Family interaction**:

| De-Confounded Contrast (Conformers / Charges / Weights Fixed) | Cohort A ATC-2 (`A` vs `B`, Δ, 95% CI, `p`) | Cohort B `SINGLE PROTEIN` (`A` vs `B`, Δ, 95% CI, `p`) |
|---|---|---|
| `Darboux_Max` vs `Inertial_Only_Max_v3` *(adds local triangles under best-pose max)* | `18.74%` vs `17.39%` (`+1.35 pp`, CI `[-0.53, +3.47]`, `p=0.0802`) | `26.85%` vs `24.05%` (**`+2.80 pp`**, CI `[+0.42, +5.12]`, `p=0.0121`) |
| `Darboux_PSD` vs `Inertial_Only_PSD_v3` *(adverse: adds local triangles under Haussler PSD sum)* | `17.23%` vs `18.22%` (**`-0.99 pp`**, CI `[-4.14, +2.08]`, `p=0.7291`) | `16.53%` vs `21.79%` (**`-5.26 pp`**, CI `[-9.95, -0.97]`, `p=0.9938`) |
| `Darboux_Max` vs `Darboux_PSD` *(identical frames: best-pose max vs Haussler sum)* | `18.74%` vs `17.23%` (`+1.51 pp`, CI `[-0.95, +4.04]`, `p=0.1145`) | `26.85%` vs `16.53%` (**`+10.32 pp`**, CI `[+6.55, +14.56]`, `p_holm_exp ≤ 0.00320`) |
| `Inertial_Only_Max_v3` vs `ROCS_Combo_v2` *(non-pose v3 bundle: conformers + weights + charges)* | `17.39%` vs `14.67%` (**`+2.72 pp`**, CI `[+0.71, +4.80]`, `p=0.0064`) | — *(no v2 ROCS on Cohort B)* |

   Local Darboux triangles are therefore **NOT unconditionally superior to inertial frames**: on broad ATC-2, two-thirds of `V3-H1` came from the aqueous/weight/charge bundle (`+2.72 pp`) while local triangles added a non-significant `+1.35 pp`; on single-protein targets (Cohort B), local triangles help under best-pose `max` (`+2.80 pp`, `p = 0.0121`) yet **actively harm accuracy under Haussler PSD sum-convolution (`-5.26 pp`, CI `[-9.95, -0.97] pp`)** — directly reinforcing the **PSD–Localization Trade-off** (summing over dozens of non-bioactive local triangles dilutes the single receptor-aligned pose).
2. **Conformational Accessibility Envelope (`P3D_3D_flex`) vs. Boltzmann Mean (`P3D_3D_ens`):** Boltzmann mean averaging of 3D pharmacophores fails against single-conformer 3D (`V3-H2`: `-0.03 pp`) and scale-calibrated 2D topological pharmacophores (`V3-H3`: `-0.20 pp`). Only the ensemble accessibility envelope `P3D_3D_flex` (`max_c P_{2,c}`) exceeds raw and calibrated 2D pharmacophores in point estimate on both cohorts (`21.47%` vs `20.58%` ATC-2; `23.60%` vs `22.48%` Cohort B).
3. **Parameter-Free Pure Schur Fusion (`2D ⊙ 3D`) & Why `V3-H5`/`V3-H6` Failed Confirmatory Holm-7:** Pre-registered `FUSE_PURE_SCHUR_2D_x_R3D_v3_full` exceeds `2D_E7c` and `FUSE_PURE_SCHUR_2D_x_P3D_2D_topo_cal` in point estimate on all four cohorts/tiers, yet FAILS confirmatory Holm-7 on Cohort B (`V3-H5`: `+2.44 pp`, `p = 0.0667`, `p_holm7 = 0.3335`; `V3-H6`: `p_holm7 = 0.7855`). Two empirical factors explain this: (a) Cohort B's `97`-drug steroid cluster reduces effective cluster count to `n_eff = 72.05` of `287`, widening cluster CIs; and (b) `R3D_v3_full` placed `0.50` fixed weight on weaker `K_Darboux_Field_PSD` (`16.53%`) + `P3D_3D_ens` (`22.29%`), diluting the strongest exploratory pure-3D channel `R3D_v1_plusQ` (standalone `31.31%`; non-preregistered pure Schur `FUSE_PURE_SCHUR_2D_x_R3D_v1_plusQ` = **`44.69%`** on Cohort B and **`32.51%`** on ATC-2).
4. **Nyström Regularization Audit & Lohe Convergence Check (`V3-H7` PASS, `P1-4` & `P1-5` Resolved):** Inherited `build_e6_v4_manifolds.inductive_nystrom_sym_loo` drops the leading trivial eigenvector, floors Nyström denominators at `max(λ, 0.05)`, and floors diffusion weights at `max(λ, 1e-6)^0.5` (not spelled out in `PREREGISTRATION_R3D_v3.md`). Post-audit diagnostics on Cohort B (`results_r3d_v3_post_fable_audit.json`) show: (a) `diag = 0.0` LOO + `kNN-25` sparsification produces ~`307` negative eigenvalues (`74.9/192` clamped at `0.05`) **identically** on indefinite `schur_full` (`22.4` neg in top-192) and **100% strictly PSD `schur_strict_PSD`** (`308` total neg, `23.1` neg in top-192); (b) **lowering the Nyström denominator floor `0.05 → 0.01 → 0.001` INCREASES Nyström accuracy** (`schur_full`: `43.02%` → `43.88%` → `43.93%`, tested Δ vs Lohe = **`+7.95 pp`** at `0.01` and **`+7.99 pp`** at `0.001`, both `p ≤ 1.0e-4`; strictly PSD `schur_strict_PSD`: `41.81%` → `42.61%` → `42.80%` vs Lohe `34.68%`, tested Δ = **`+7.13 pp`** at `0.05` and **`+7.93 pp`** at `0.01`, both `p ≤ 1.0e-4`), proving the `0.05` floor was conservative rather than inflating `V3-H7`; and (c) **extending Lohe's step budget from `350/200` (`train_max_step = 0.00029`, hit 350 cap) to `1000/500` on a descriptive 5-of-20 repeat subset (`r = 0..4`, 25 folds, no cluster CI/p)** converges the **training phase** to exact tolerance (`train_steps = 648.8/1000`, `train_max_step = 0.00010`, `n_isolated_zeroed = 0`; note `query_steps = 497.6/500`, `query_max_step = 0.00028` still nears the 500-step query cap) while keeping **`PR_train` pinned at `28.77`** (vs `28.81`) and shifting matched `r = 0..4` balanced accuracy by **`-0.09 pp`** (`-0.12 pp` on strict PSD) — confirming training-phase nematic effective-rank saturation.

## 5. Formal Lean 4 Companion & Cryptographic Provenance

- **Cross-Repo Lean 4 Companion (`coherence-lattice/foundation/Foundation/Rung2_Matter_3D/DarbouxEnsembleGeometry.lean`):** Merged via clean fast-forward onto `coherence-lattice/foundation` `main @ 749cb4487` (`COMMIT_MATCH: True`), verified by `lake build Foundation` (`8927` jobs, `0` errors), `./foundationctl check` (`PROGRAM CHECK PASS: 2218 Lean nodes`), and `#print axioms` on **`41/41`** public headline theorems (`all_axioms_strictly_standard_and_zero_sorry = True`, strictly `[propext, Classical.choice, Quot.sound]`, `0 sorry`, `0` custom axioms).
- **Timeline & Scope Candor (`P0-1`):** `DarbouxEnsembleGeometry.lean` resides in the companion `Foundation` repository (not inside `wayfaring/`) and was formalized in parallel with `R3D v3`, completing final merge and verification right after the offline benchmark finished. The Lean 4 module certifies the **abstract mathematical theorems** (Darboux $SO(3)$/$SE(3)$/$O(3)$ equivariance & chiral separation, Haussler $R$-convolution PSD, cosine normalization, pure Schur product PSD, Boltzmann Gibbs ensemble PSD & RKHS variance, and Kabsch $SE(3)$ alignment invariance), whereas the discrete Python/MPS numerical implementation is verified empirically by `V3-T1 .. V3-T8`, `V3-T9`, and `results_r3d_v3_post_fable_audit.json`.

- **End-to-End Computed SHA-256 Consistency (`all_hashes_match`):** `True` (`16/16` checks passed)

| File | SHA-256 |
|---|---|
| `PREREGISTRATION_R3D_v3.md` | `c095e1c28eed31685ec0c4f14e1dd021ce00ccab1b89cb7d8b1990267bfe56f4` |
| `r3d_v3_physics.py` | `8ca54216d2817d60a13f172081339d1ce047a9dade1a3d565aa733d6e6e7d8af` |
| `verify_r3d_v3_gates.py` | `3a1c90175e9bd21e1f6d6bae3d94206504635827dbf592606dffb59a90c3826d` |
| `compute_r3d_v3_cohorts.py` | `ee223098afb7a295564177247c325b72e2bdb50190b57503604881ef38a497d8` |
| `bench_r3d_v3.py` | `cf4d083c87e0800457d4ce769b0f9c0180f0733236ca9d3d54541f32d82d2155` |
| `build_r3d_v3_bioisostere_cohort.py` | `25fc3f7b041e93dceb1b448eaae1190e49c4e33519439dd1a48c5cf9df92777f` |
| `audit_r3d_v3_post_fable.py` | `426cf9aded20daf53e29efdcd2b600add5aeb1de10a8f80bf862790266b5a157` |
| `results_r3d_v3_gates_T1_T8.json` | `a81a894fda498ec6b64977020071212f412b64dde6d0c0b67ec190183f9768e3` |
| `r3d_v3_provenance.json` | `6344e3b6603d5b2ba7a46b96f5f7fd507c1794dad11d5bd97b119d193998d0c4` |
| `results_r3d_v3_benchmark.json` | `0eadf0b5ece4cdd07ba93359af5f90f72fcd69681a9f49fc7b2bf5bf3cfcc36e` |
| `results_r3d_v3_post_fable_audit.json` | `6b43fab8161f49a681be32fee751cc16039fce7ea87af5c08044f9fe14f70f14` |
| `r3d_v3_cohort_a.npz` | `900efde1c301e90f7a5e1c9418aa4b575d4bddfc67ea1859d7cc8a40cad7ca87` |
| `r3d_v3_cohort_b.npz` | `94066011a59c690bcd58b8d31e0a136c0810ad007d8728007cf4dd0eab8e37d8` |
| `lean4_darboux_ensemble_verification.txt` | `f1e926f0463f2a68e79d608a817c08242478ef7d899588cfc2f8a8384433ffc0` |
| `Foundation/Rung2_Matter_3D/DarbouxEnsembleGeometry.lean` | `ec6a009c017732b7d72f587bd0f8aa4723aa39856324c4b5923e05f099bd5eb3` |

## 6. Post-Fable-5.2 Audit Disclosures, `V3-T9` Permutation Diagnostic & Methodological Boundaries

- **Explicit Retractions of Hash-Locked Preregistration / Code-Header Phrasing (`P1-6`, `R2 P2-5`):** (1) We retract `PREREGISTRATION_R3D_v3.md`'s phrase *"strictly $C^\infty$"* — the local frame extractor is **piecewise-$C^\infty$ away from hard geometric cutoffs** (`area ≥ 0.75 Å²`, `1.0 ≤ d ≤ 16.0 Å`, `height ≥ 0.25 Å`, top-`M_tri = 8` truncation, and 4-point key-degeneracy filtering). (2) We likewise retract the hash-locked preregistration and code-header phrasing *"Strictly Lean-4-Certified Mercer PSD"* / *"100% Lean-4-certified"* insofar as it attached Lean certification directly to the discrete Python/MPS numerical kernels: `DarbouxEnsembleGeometry.lean` certifies the **abstract mathematical kernel families**, while the discrete Python/MPS implementations are verified numerically (§2).
- **Atom-Order Permutation Diagnostic (`V3-T9`, `exact_perm_invariant_1e11 = False`):** In the post-audit 20-drug atom-renumbering test (`Chem.RenumberAtoms`), **every new `R3D v3` component is atom-permutation-invariant to machine precision** (`K_Darboux_Field_PSD = 3.33e-16`, `K_Darboux_Field_Max = 4.44e-16`, `P3D_4pt_chiral = 1.42e-14`, `P3D_3D_flex = 8.53e-14`, `0/20` frame-count changes). However, overall `exact_perm_invariant_1e11` is **`False`** because inherited `r3d_v2_physics.compute_pharmacophore_spectra_from_dist` caps giant feature sets at `28` features in raw order (`n_f > 28` occurs in `69/1,011` (`6.8%`) of Cohort A and `72/597` (`12.1%`) of Cohort B, e.g., `Carbenoxolone` `d_ens = 264.69`), making 3-point `P3` atom-order-sensitive on those giant molecules (matched identically between `P3D_3D_ens` and `P3D_2D_topo`). Separately, `1` chiral-flagged Cohort A drug (`Fosfomycin`) yields a zero `P3D_4pt_chiral` spectrum due to `< 4` non-degenerate pharmacophore quartets (`0` in Cohort B).
- **Additional Minor Audit Disclosures (`P2-1 .. P2-14`):** (1) `V3-T3` tests **L-/D-tryptophan** (`L/L = 1.0000` vs `L/D = 0.7774`, `4pt_cos = -1.0`), a richer chiral aromatic+polar probe than the prereg/docstring mention of L-/D-alanine; (2) Cohort B reused `163/597` exact `ik27`-matched Cohort A `v1.1` spectra (`434/597` computed fresh); (3) `embed_boltzmann_ensemble_v3` uses one seed (`42`) with `numConfs = 16`, `GetBestRMS(maxMatches=32)` (`except -> 1.0`), and `is_achiral_or_racemate = (len(assigned_centers) == 0)` (zeroing all undefined-stereo racemates, broader than single-center-only); (4) `5` tiny Cohort A molecules have all-zero pharmacophore spectra (`0` in Cohort B), creating a matched `5 × 5` unit Ruzicka block across both 2D and 3D; (5) raw per-repeat×cluster matrices (`_cbal_by_arm`, `_cluster_bal_w`) were stripped from `results_r3d_v3_benchmark.json` for file compactness (reproducible from `bench_r3d_v3.py`); (6) frozen `r3d_v3_physics.py` retains three benign code-comment inaccuracies (`unassigned_centers` unused, stale skewness comment, `1e-12` edge-kernel skip described as exact).
