---
doc_id: findings-r3d-v2-001
version: 2.1.0
date: 2026-11-28
status: PRELIMINARY / EXPLORATORY — AI-assisted model audits (Opus 5.5 R1 1 P0/17 P1/19 P2 remediated in v2.1; Fable 5.2 v2.1 MINOR REVISION, no closure), not human peer review
author: Michael Sharpe
prereg_sha256: 95e53d45ae52385d99eaa5297c9aadc498b16e57c6665a6ec8cb8f0dec8ef4b4
lean4_companion_commit: 99783ebc09a3fb7a061a8eaafac67f85012f5063
audit_basis: OPUS_ADVERSARIAL_AUDIT_R3D_v2_2026-11-28.md & FABLE_VERIFICATION_AUDIT_R3D_v2_1_2026-11-28.md
data_attribution: Data from the ChEMBL Database (https://chembl.gitbook.io/chembl-interface-documentation/about)
---

# `R3D v2` Findings — Matched 2D-Topological Controls, Parameter-Free Schur-Product Fusion, Localized 3D Molecular Fields & Calibrated 5-LLM Steering

> **Attribution:** Data from the ChEMBL Database (https://chembl.gitbook.io/chembl-interface-documentation/about).
> **Audit & Revision Status:** Pre-registered in `PREREGISTRATION_R3D_v2.md` (SHA-256 `95e53d45ae52385d...`, locked prior to every `v2` descriptor, CV split, and GPU forward pass) and reviewed by an AI-assisted Claude Opus 5.5 (`--effort max`) model audit (not human peer review) (`OPUS_ADVERSARIAL_AUDIT_R3D_v2_2026-11-28.md`: `1 P0, 17 P1, 19 P2`, zero test-data leakage found, all 33 Holm values verified exact). This `v2.1` consolidated report applies **all mandatory P0/P1 and P2 remediations** programmatically via `finalize_r3d_v2_report.py` while archiving all pre-audit scripts and raw JSONs untouched. A subsequent AI-assisted Claude Fable 5.2 post-remediation verification (`FABLE_VERIFICATION_AUDIT_R3D_v2_1_2026-11-28.md`) returned **MINOR REVISION** (`P0 = 0, P1 = 0`, residual P2 items only); no later closure audit exists, and these are model audits, not human peer review. The empirical tier remains `PRELIMINARY / EXPLORATORY`.

---

## 1. Executive Summary & Unified Confirmatory Scorecard (`2 / 8` PASS, `6 / 8` FAIL)

**Headline Scientific Finding:** Across `N = 1,011` deduplicated FDA small-molecule drugs on strict novel-scaffold splits (`max OOF ECFP4 < 0.40` verified across all `20` distinct `5`-fold partitions), **matched 2D topological pharmacophore controls dissolve apparent 3D pharmacophore gains** (`P3D_2D_topo = 21.19%` ≥ `P3D_3D_matched = 19.91%` on ATC-2, even though the shared Euclidean binning handicaps 2D bond-path distances), and pure 3D `R3D_v2_full` (`24.02%`) **loses significantly to 2D graphs (`2D_E7c_rawknn = 28.87%`, `Δ = -4.85 pp`, 95% CI `[-9.38, -0.29] pp`, `p = 0.9835`; Tier 2 ATC-3: `-4.60 pp`, CI `[-8.09, -0.53] pp`, `p = 0.9834`)**. At the same time, two genuine methodological discoveries emerge in exploratory analysis: (1) the **parameter-free pure Schur product `K_2D ⊙ K_R3D_v2`** outperforms the pre-registered inner-CV conical fusion estimator on all three tiers (`31.45%` vs `31.05%` ATC-2; `29.82%` vs `28.72%` ATC-3; `27.11%` vs `26.30%` single protein targets, `35.69%` target STEMFREE), and (2) **regularized Diffusion Nyström (`D = 192`) beats rank-saturated Nematic Lohe (`γ = 10`) by `+2.83 to +5.02 pp` across all three manifolds under strictly harmonized `diag = 0` LOO conventions** (`+2.11 to +3.75 pp` under harmonized `diag = 1`; superseded mixed-diagonal gains of `+2.42 to +5.05 pp` are logged in Section 4.2).

Under the frozen unified **`m = 8` Holm–Bonferroni confirmatory family** (`α = 0.05`, using exact frequentist donor-cluster sign-flip permutation p-values for both offline and live tests per `PREREGISTRATION_R3D_v2.md` §4), **`R3D v2` achieves `2 / 8` PASS (`V2-H2`, `V2-H8`) and `6 / 8` FAIL (`V2-H1`, `V2-H3`, `V2-H4`, `V2-H5`, `V2-H6`, `V2-H7`)**:

| ID | Confirmatory Hypothesis (A > B) | Tier / Endpoint | Mean A | Mean B | Δ | 95% CI | Raw p (1-sided sign-flip) | `p_holm8` | Verdict |
|---|---|---|---:|---:|---:|---|---:|---:|---|
| **V2-H1** | R3D_v2_full (rawknn) > R3D_v1_plusQ (rawknn) | Tier 1 ATC-2 (N=1,011, 20x5 CV) | 24.02% | 20.92% | +3.10 pp | [-0.78, +7.18] pp | `0.068693` | `0.343465` | FAIL |
| **V2-H2** | R3D_v2_full (rawknn) > SIZE_CHARGE_NULL (rawknn) | Tier 1 ATC-2 (N=1,011, 20x5 CV) | 24.02% | 16.01% | +8.01 pp | [+3.34, +12.44] pp | `0.000300` | `0.002100` | **PASS** |
| **V2-H3** | P3D_3D_matched (658D Ruzicka) > P3D_2D_topo (658D Ruzicka) | Tier 1 ATC-2 (N=1,011, 20x5 CV) | 19.91% | 21.19% | -1.28 pp | [-3.12, +0.31] pp | `0.945305` | `1.000000` | FAIL |
| **V2-H4** | FUSE_SCHUR_2D_x_R3D_v2 > best(FUSE_SCHUR_2D_x_P3D_2D_topo) | Tier 1 ATC-2 (N=1,011, 20x5 CV) | 31.05% | 31.09% | -0.03 pp | [-1.54, +1.34] pp | `0.520148` | `1.000000` | FAIL |
| **V2-H5** | FUSE_SCHUR_2D_x_R3D_v2 > best(FUSE_SCHUR_2D_x_P3D_2D_topo) | Tier 2 ATC-3 (N=709, 29 cls, 20x5 CV) | 28.72% | 28.11% | +0.61 pp | [-0.94, +2.13] pp | `0.205979` | `0.823916` | FAIL |
| **V2-H6** | FUSE_SCHUR_2D_x_R3D_v2 > best(FUSE_SCHUR_2D_x_P3D_2D_topo) | Tier 3 ChEMBL Targets (N=352, 20 tgts, 20x5 CV) | 26.30% | 24.76% | +1.54 pp | [-0.43, +3.67] pp | `0.048695` | `0.292170` | FAIL |
| **V2-H7** | R3D_v2_full (Lohe D=192) > R3D_v2_full (Lohe D=64) | Tier 1 ATC-2 (N=1,011, 20x5 CV) | 21.79% | 21.78% | +0.01 pp | [-0.07, +0.10] pp | `0.351465` | `1.000000` | FAIL |
| **V2-H8** | Z_FUSE_PURE_SCHUR_2D_x_R3D_v2_nys [post-hoc estimator] > DONOR_CROSS_CLASS_PERM_NULL | Live 5-LLM Steering (189 matched pairs, calibrated margin) | -0.0193 | -1.0147 | +0.9954* | [+0.4411, +1.5473] | `≤ 1.0e-4 (0/10,000)` | `≤ 0.0008 (floor)` | **PASS** *(post-hoc est.)* |

*(For `V2-H8`, `*` denotes calibrated length-normalized mean per-token log-probability margin — NOT information-theoretic nats — and the 95% CI is the matched shared-cluster Bayesian bootstrap CI conditioned on these 5 fixed recipient models; donor-cluster-only CI is `[+0.6306, +1.3019]`. `V2-H3` reports the properly matched 658D `P3D_3D_matched` arm per Opus `P1-8`; the unmatched 676D arm gives `-1.31 pp, p = 0.9528`.)*

### Strict Scope Boundaries of the Two Confirmatory PASS Verdicts

1. **Confirmatory PASS #1 (`V2-H2`) — Narrowly Scoped & Paired with Adverse 2D Loss:** Pure 3D `R3D_v2_full` (`24.02%`) decisively beats the `14D` `SIZE_CHARGE_NULL` baseline (`16.01%`) by **`+8.01 pp`** (95% CI `[+3.34, +12.44] pp`, `p = 0.0003`, `p_holm8 = 0.0021`; exploratory Tier 2 ATC-3: `+8.54 pp`, `p = 0.0001`, `p_holm26 = 0.0026`). **Crucial adverse counterpart (`P1-5`):** on the exact same splits, `R3D_v2_full` **loses significantly to 2D graphs (`2D_E7c_rawknn`)** on both Tier 1 ATC-2 (**`-4.85 pp`**, CI **`[-9.38, -0.29] pp`**, `p = 0.9835`) and Tier 2 ATC-3 (**`-4.60 pp`**, CI **`[-8.09, -0.53] pp`**, `p = 0.9834`).
2. **Confirmatory PASS #2 (`V2-H8`) — Pre-Registered Contrast, Post-Hoc Estimator, Donor-Specific Steering Only (NOT 3D Superiority):** Live zero-NN cross-modal steering via centered-shell PCA + orthogonal Procrustes ($R \in O(D^*)$) beats its **exact on-manifold cross-class donor-permutation null** by **`+0.9954`** calibrated score units (`95%` shared-cluster CI `[+0.4411, +1.5473]`, frequentist sign-flip `p ≤ 1.0e-4 (0/10,000)`, `p_holm8 ≤ 0.0008`, **`5/5` LLMs positive and `5/5` individually Holm-5 significant**; stem-free v3 subset `+0.8383`, sign-flip `p = 0.0034`; uncalibrated raw margin `+0.9384`, sign-flip `p ≤ 1.0e-4`). **Three mandatory qualifications:**
   - **(a) Post-hoc estimator (`P1-7`):** The live bundle instantiated `Z_FUSE_SCHUR_2D_x_R3D_v2_nys` with the **exploratory parameter-free pure Schur product `K_2D ⊙ K_R3D_v2` + `D = 256` Diffusion Nyström** (selected after inspecting the offline 20×5 CV leaderboard computed on the full 1,011-drug cohort containing the 189 live test drugs), rather than the pre-registered inner-CV conical fusion (`w_s ≤ 0.75`). This choice was **not outcome-determinative**: every single alternative arm independently passes the exact same cross-null test at `p_holm20 ≤ 0.0020` (`lohe96`: `+1.3022`, `p_holm20 = 0.0020`; `2D_only`: `+0.9086`, `p_holm20 = 0.0020`; `R3D_v2_full`: `+0.7528`, `p_holm20 = 0.0020`; `SIZE_CHARGE_NULL`: `+0.7091`, `p_holm20 = 0.0020`).
   - **(b) Not 3D-specific (`P1-13`):** `Z_SIZE_CHARGE_NULL_nys` itself passes the cross-null test (`+0.7091`, `p_holm20 ≤ 0.0020`), and live 3D-over-2D contrasts fail or fall near/below the harness self-injection resolution floor (`mean ≈ 0.0213`): `FUSE_v2 vs 2D_only` (`+0.0459`, sign-flip `p = 0.1245`, `p_holm20 = 1.0000`), `FUSE_v1 vs 2D_only` (`+0.1104`, sign-flip `p = 0.0037`, `p_holm20 = 0.0444`, shared-cluster CI `[-0.0043, +0.2260]`), and `R3D_v2 vs SIZE_CHARGE` (`-0.0004`, **below harness resolution**).
   - **(c) Cross-null sits below chance by construction:** Because `DONOR_CROSS_CLASS_PERM_NULL` excludes the true donor class by design, functioning steering actively suppresses the true class on cross-null trials (`1.97%` PMI Bal Acc vs `3.70%` uniform chance). `V2-H8` therefore certifies **donor-specific information transmission**, not signal-above-chance taken in isolation (though absolute `16.77%` / `17.44%` PMI Bal Acc is `4.5–4.7×` chance).
3. **Why the 6 Offline Confirmatory Hypotheses Failed:**
   - **`V2-H1` (`+3.10 pp`, CI `[-0.78, +7.18] pp`, `p = 0.0687`, FAIL on ATC-2):** `R3D_v2_full` improved significantly over `R3D_v1_plusQ` on exploratory Tier 2 ATC-3 (`+3.63 pp`, CI `[+1.18, +6.53] pp`, `p = 0.0013`, **`p_holm26 = 0.0325`**), but trailed `R3D_v1_plusQ` on Tier 3 single targets (`20.66%` vs `23.55%`, `-2.90 pp`).
   - **`V2-H3` (`-1.28 pp` matched 658D, CI `[-3.12, +0.31] pp`, `p = 0.9453`, FAIL):** `P3D_2D_topo` (`21.19%`) beat single-conformer `P3D_3D_matched` (`19.91%`) on ATC-2 despite shared Euclidean-calibrated binning handicapping longer 2D bond-path lengths. Across Tiers 1→2→3, `P3D_3D_matched - P3D_2D_topo` moves `-1.28 pp → +0.10 pp → +1.08 pp` (`p = 0.945 / 0.453 / 0.225`); this 3-point pattern is an **untested exploratory hypothesis** confounded with shrinking `N` (`1,011 → 709 → 352`) and shifting chance (`3.70% → 3.45% → 5.00%`).
   - **`V2-H4 / V2-H5 / V2-H6` (FAIL against matched inner-CV `FUSE_SCHUR_2D_x_P3D_2D_topo`):** Inner-CV `FUSE_SCHUR_2D_x_R3D_v2` did not beat `FUSE_SCHUR_2D_x_P3D_2D_topo` on any tier (`-0.03 pp`, `+0.61 pp`, `+1.54 pp`, `p_holm8 = 1.0 / 1.0 / 0.292`). Against `2D_E7c_rawknn`, inner-CV `FUSE_SCHUR` had CIs covering zero on Tier 1 (`+2.18 pp`, CI `[-0.40, +5.07] pp`, `p = 0.0580`, `p_holm26 = 1.0000`) and Tier 2 (`+1.47 pp`, CI `[-0.34, +3.65] pp`, `p = 0.0449`, `p_holm26 = 0.9428`), and excluded zero ONLY on Tier 3 single protein targets (**`+4.86 pp`**, CI **`[+1.71, +8.37] pp`**, `p = 0.0017`, **`p_holm26 = 0.0408`**).
   - **`V2-H7` (`+0.01 pp`, `p = 0.3515`, FAIL — Uninformative About Rank Hypothesis):** Fixing nematic repulsion `gamma_nem = 10.0` saturates Lohe's training participation ratio well below `D = 64` at **`PR_train = 29.60`** (`D=64`) vs **`29.64`** (`D=192`) — identical effective rank regardless of ambient `D`! Sweeping `gamma_nem` (`10 → 3 → 1`) confirms repulsion sets effective rank (`PR_train`: `29.64 → 13.00 → 6.40`), whereas Diffusion Nyström genuinely tests `D = 64 → 192` and gains `+2.01 pp` on `R3D_v2` (`22.62% → 24.63%`) and `+3.51 pp` on `2D_E7c` (`25.49% → 29.00%`) (Section 4.2).

---

## 2. Formal Lean 4 Companion & Exact Scope (`MolecularFieldGeometry.lean`)

The abstract mathematical identities behind `R3D v2` are formally proved in Lean 4 in `Foundation/Rung2_Matter_3D/MolecularFieldGeometry.lean` (`1790` lines, `50` headline `theorem` declarations matched 1-to-1 with `50` `NodeMeta` records, **`0` `sorry` in code, `0` custom axioms**). **Branch & verification provenance (`P1-17` resolved):** merged cleanly (fast-forward) onto `Foundation` **`main` @ commit `99783ebc09a3fb7a061a8eaafac67f85012f5063`** (`2177` `GenViews`-verified nodes parsed directly from `lean4_molecular_field_verification.txt`, `PROGRAM CHECK PASS`, `0` inferred rung mappings); both the module build (`8,494` jobs) and full `lake build Foundation` (`8,926` jobs, `0` errors) plus live `#print axioms` across all `50/50` headline theorems (strictly `[propext, Classical.choice, Quot.sound]`, `bad = 0`) are archived in `lean4_molecular_field_verification.txt` (SHA-256 `0a630e3028b2fe13...`), following a 3-round Claude Opus adversarial audit (`VERDICT: PASS, 0 P0, 0 P1`).

**Strict Application Boundary (`P1-12`):** Lean 4 Family 1 (`gaussianFieldOverlap_gram_posSemidef`) and Family 5 (`posSemidef_hadamard_schur`, `schur_neighborhood_sharpening`, `r3d_v2_fusion_kernel_psd`) prove **abstract** PSD closure for **fixed-pose Gaussian Gram matrices** and **PSD input kernels**. They do **NOT** certify PSD for: (a) the 4-flip-maximized `K_ROCS_*` matrices (max of kernels is non-PSD, and aromatic cosine reweighting breaks per-flip PSD; empirical `min_eig = -0.462 .. -1.000` on `1,011` drugs), or (b) zero-diagonal LOO training matrices (`min_eig = -1.0`). Empirical `1,011 × 1,011` spectra are reported verbatim in Section 3 below.

---

## 3. Mandatory CI Gates & Post-Audit Real-1,011 PSD Audit (`results_r3d_v2_gates_post_audit.json`)

In the original `results_r3d_v2_gates_T1_T8.json` (preserved untouched on disk), `verify_r3d_v2_gates.py` had a **P0 defect (`V2-T5`)**: `max_type_diff = 0` was never assigned and the folding gate checked feature L1 norm (`1846.24`) instead of pairwise distance shift in Ångströms; additionally `V2-T4` tested only synthetic random matrices (`P1-12`), `V2-T2` measured post-symmetrization `0.0` (`P2-10`), `V2-T6` skipped MPS (`P2-9`), and `V2-T8` checked only `Z` (`P2-11`). **`verify_r3d_v2_gates_post_audit.py` remediates every single gate and measures the real `1,011 × 1,011` production matrices (`all_remediated_gates_pass = True`):**

| Gate | Post-Audit Verification Check | Measured Value | Status |
|---|---|---|---|
| `V2-T1` | Independent **unshifted** 3D uniform grid (`dx = 0.175 Å`, non-empty Donor + Aromatic pharmacophores) vs production `gaussian_pair_overlap_fp64` | `shape=1.11e-16`, `esp=0.00e+00`, `color=0.00e+00`, `combo=0.00e+00` | **PASS** |
| `V2-T2` | Raw **pre-symmetrization** `|K(A,B)-K(B,A)|`, raw `|K(A,A)-1|`, strict prereg $SO(3)$ (`<1e-11` CPU, `<1e-5` MPS) | `raw_sym=2.22e-16`, `raw_diag=0.0e+00`, `desc=9.09e-13`, `rocs=3.33e-16`, `mps=6.35e-07` | **PASS** |
| `V2-T3` | L/D-alanine chiral ROCS separation vs 2-point `P2` reflection blindness (archived `T1-T8`) | `ROCS(L,L)=1.0000`, `ROCS(L,D)=0.8840`, `P2 diff=0.0` | **PASS** |
| `V2-T5` | **Measured (P0-1 fixed):** Independent RDKit 2D vs 3D pharmacophore counts + exact `max |d_3D - d_topo|` in Å (`1,346` pairs) | `max_type_diff = 0`, **`max |d_3D - d_topo| = 9.9796 Å`** (`> 1.0 Å`), `L1 = 1846.24` | **PASS** |
| `V2-T6` | Repeated-call determinism on BOTH descriptors AND Apple Silicon MPS `compute_rocs_esp_color_matrices` | `desc_diff = 0.0`, `mps_rocs_diff = 0.0` | **PASS** |
| `V2-T7` | Production `D = 192, k = 25` inductive isolation (archived `T1-T8`) | `tr_drift = 0.0`, `other_test_drift = 0.0` | **PASS** |
| `V2-T8` | Full `1,011/1,011` `Z`, RDKit covalent bond geometry in `coords`, AND exact `v1.1` MMFF94s+enolate `charges` | `Z=1011/1011`, `bonds=1011/1011` (`[0.9671, 2.1001] Å`), `charges=1011/1011` (`max_err=0.0`) | **PASS** |

### Real `1,011 × 1,011` Production Kernel Eigenvalue Audit (`V2-T4` Post-Audit, `P1-12`)

| `1,011 × 1,011` Production Matrix | Diagonal Convention | Empirical `min_eig` | PSD? |
|---|---|---:|---|
| `K_P3D_3D` (Ruzicka), `K_P3D_2D_topo` (Ruzicka), `K_2D_E7c`, `K_TDA_USRCAT` (RBF) | Unit (`1.0`) | `0.000000` (all `≥ -1e-9`) | **Yes (Mercer PSD)** |
| `K_R3D_v1_plusQ` (RBF) | Unit (`1.0`) | `+0.000028` | **Yes (Strict PD)** |
| `K_ROCS_Shape` / `ESP` / `Color` / `Combo` (4-flip max) | Unit (`1.0`) | `-0.7127` / `-1.0005` / `-0.8947` / `-0.4622` | **NO (Indefinite — 4-flip max)** |
| `K_R3D_v2_full` (`0.30 ROCS + 0.30 P3D + 0.15 TDA/USR + 0.25 v1`) | Unit (`1.0`) | `-0.024554` | **NO (Weakly indefinite)** |
| `K_PURE_SCHUR_2D_x_P3D_3D` / `K_PURE_SCHUR_2D_x_R3D_v1` | Unit (`1.0`) | `0.000000` / `+0.002223` | **Yes (Lean-4 certified PSD)** |
| `K_PURE_SCHUR_2D_x_R3D_v2` & all 8 conical grid points (`w_a, w_s`) | Unit (`1.0`) | **`+0.000581`** (8-pt grid: `+0.000147 .. +0.000437`) | **Empirically Strict PD** *(not Lean-certified due to ROCS)* |
| `K_2D_E7c` LOO / `K_R3D_v2_full` mixed-diag (production train blocks) | Zero / Mixed (`0.0` / `0.6`) | `-1.0000` / `-0.4246` | **NO (Zero-trace LOO)** |

---

## 4. Offline Multi-Tier `20 × 5` Strict Novel-Scaffold Benchmark (`results_r3d_v2_benchmark.json`)

Verified `max OOF ECFP4 = 0.3980 < 0.40` across **all `20/20` repeats** (`P2-7`), zero shared clusters, zero shared `ik14`, and zero shared multi-ring Bemis–Murcko scaffolds.

### 4.1 Complete Leaderboard Across All Three Tiers (Sorted Descending by Tier 1 Balanced Accuracy, Mean ± Split SD)

| Arm | Tier 1: ATC-2 (`N=1,011`, `27` cls, chance `3.70%`) | Tier 2: ATC-3 (`N=709`, `29` cls, chance `3.45%`) | Tier 3: ChEMBL Targets (`N=352`, `20` tgts, chance `5.00%`) | Tier 3 STEMFREE |
|---|---:|---:|---:|---:|
| **`FUSE_PURE_SCHUR_2D_x_R3D_v2`** *(exploratory #1)* | 31.45% ± 0.70 | 29.82% ± 0.71 | 27.11% ± 0.89 | 35.69% |
| `FUSE_SCHUR_2D_x_R3D_v1_plusQ` | 31.29% ± 1.18 | 28.79% ± 0.91 | 26.51% ± 1.03 | 33.39% |
| `FUSE_SCHUR_2D_x_P3D_2D_topo` | 31.09% ± 0.85 | 28.11% ± 1.10 | 24.76% ± 1.52 | 27.21% |
| `FUSE_SCHUR_2D_x_R3D_v2` | 31.05% ± 0.87 | 28.72% ± 0.84 | 26.30% ± 0.87 | 32.94% |
| `FUSE_GEOM_MEAN_2D_x_R3D_v2` | 30.95% ± 0.68 | 28.99% ± 0.69 | 25.23% ± 0.95 | 31.55% |
| `FUSE_SCHUR_2D_x_P3D_3D` | 30.42% ± 0.65 | 28.82% ± 0.76 | 24.12% ± 1.35 | 27.85% |
| `FUSE_ADD50_2D_plus_R3D_v2` | 30.27% ± 0.79 | 28.20% ± 0.82 | 25.69% ± 0.60 | 33.11% |
| `FUSE_SCHUR_2D_x_ROCS_Combo` | 29.41% ± 0.77 | 28.35% ± 0.76 | 26.30% ± 1.04 | 30.61% |
| `FUSE_SCHUR_2D_x_GEOM_v2b` | 29.38% ± 1.08 | 27.87% ± 0.76 | 23.94% ± 1.21 | 33.96% |
| `FUSE_SCHUR_2D_x_SIZE_CHARGE` | 29.06% ± 0.87 | 26.12% ± 0.96 | 23.87% ± 0.96 | 30.02% |
| `2D_E7c_rawknn` | 28.87% ± 0.72 | 27.25% ± 0.56 | 21.44% ± 0.97 | 26.33% |
| `FUSE_SCHUR_2D_x_RAND` | 28.79% ± 0.70 | 26.69% ± 0.99 | 24.28% ± 0.98 | 27.30% |
| `R3D_v2_full_rawknn` | 24.02% ± 0.80 | 22.64% ± 0.74 | 20.66% ± 0.61 | 27.25% |
| `P3D_2D_topo_rawknn` | 21.19% ± 0.54 | 20.48% ± 0.65 | 16.90% ± 1.13 | 19.44% |
| `R3D_v1_plusQ_rawknn` | 20.92% ± 0.90 | 19.01% ± 0.65 | 23.55% ± 1.08 | 33.75% |
| `P3D_3D_matched_rawknn` | 19.91% ± 0.58 | 20.59% ± 0.62 | 17.98% ± 0.98 | 19.65% |
| `P3D_3D_rawknn` | 19.88% ± 0.64 | 20.46% ± 0.66 | 18.01% ± 0.98 | 19.62% |
| `GEOM_v2b_rawknn` | 17.46% ± 0.55 | 15.72% ± 0.50 | 16.90% ± 1.06 | 24.07% |
| `SIZE_CHARGE_NULL_rawknn` | 16.01% ± 0.76 | 14.10% ± 0.51 | 15.70% ± 1.40 | 17.28% |
| `USRCAT_ES_3D_rawknn` | 15.16% ± 0.54 | 14.74% ± 0.72 | 13.87% ± 0.80 | 16.83% |
| `TDA_3D_rawknn` | 14.78% ± 0.58 | 14.17% ± 0.56 | 14.46% ± 1.24 | 18.66% |
| `K_ROCS_Combo_rawknn` | 14.67% ± 0.63 | 15.59% ± 0.50 | 12.27% ± 0.69 | 15.58% |
| `K_ROCS_ESP_rawknn` | 13.88% ± 0.70 | 13.26% ± 0.54 | 14.97% ± 0.73 | 16.49% |
| `K_ROCS_Color_rawknn` | 12.87% ± 0.53 | 12.26% ± 0.73 | 10.34% ± 0.53 | 15.08% |
| `K_ROCS_Shape_rawknn` | 7.61% ± 0.34 | 8.31% ± 0.63 | 7.98% ± 0.53 | 9.26% |
| `RANDOM_NULL_rawknn` | 3.57% ± 0.36 | 2.81% ± 0.46 | 2.44% ± 0.46 | 3.04% |

*(Multi-seed random placebo audit `P1-14`: drawing an independent `64D` `X_RAND` per repeat across all 20 repeats yields `RAND_multiseed_rawknn = 3.54% ± 0.44`, matching the single-draw `RANDOM_NULL_rawknn = 3.57% ± 0.36`.)*

### 4.2 Diagonal-Harmonized Spectral Ablation & Lohe Participation Ratio Audit (`P1-9`, `P1-10`, `P1-11`, `P2-1`, `P2-13`)

In `results_r3d_v2_benchmark.json`, spectral fusion arms used fixed weights `(w_a=0.25, w_s=0.50)` (`FUSE_FIXED_W25_W50`, NOT inner-CV — `P1-10`), and `2D_E7c` had `diag = 0.0` while precomputed `K_ROCS`/`K_P3D` had `diag = 1.0` (`P1-11`). Re-running `20 × 5` CV under **strictly harmonized `diag = 0.0` (LOO) AND `diag = 1.0` (self-loop)** in `results_r3d_v2_spectral_harmonized_audit.json` confirms **Diffusion Nyström (`D = 192`, regularized with `safe_lam = max(lam, 0.05)` and `max(lam, 1e-6)^0.5`, `P2-13`) decisively beats Nematic Lohe across every manifold under BOTH conventions:**

| Manifold Kernel | `rawknn` | Harmonized `diag=0`: Lohe `D=64` | Lohe `D=192` (`γ=10`) | Nyström `D=64` | Nyström `D=192` | Gain (`Nys192 - Lohe192`) | Harmonized `diag=1`: Lohe `D=64` → Nys `D=192` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `FUSE_FIXED_W25_W50` (`0.25 K_2D + 0.25 K_3D + 0.50 K_2D⊙K_3D`) | `31.05%` *(inner-CV)* | `25.50%` | `25.49%` | — | **`29.98%`** | **`+4.49 pp`** | `25.60%` → **`29.06%`** |
| `FUSE_PURE_SCHUR` (`K_2D ⊙ K_R3D_v2`) | **`31.45%`** | — | — | — | **`31.54%`** | — | — |
| `2D_E7c` | `28.87%` | `23.97%` | `23.98%` | `25.49%` | **`29.00%`** | **`+5.02 pp`** | `23.97%` → **`27.72%`** |
| `R3D_v2_full` | `24.02%` | `21.80%` | `21.80%` | `22.62%` | **`24.63%`** | **`+2.83 pp`** | `21.85%` → **`23.96%`** |

*(Note `P2-E`: em-dashes in the `FUSE_PURE_SCHUR` and `FUSE_FIXED_W25_W50` rows indicate spectral arms not executed in the harmonized audit script; only `rawknn` and harmonized `diag = 0` `Nyström D = 192` were run for `FUSE_PURE_SCHUR`.)*

**Lohe Rank-Saturation Mechanism Verified (`P1-9`):** At fixed nematic repulsion `gamma_nem = 10.0`, `R3D_v2` `PR_train` is `29.60` (`D=64`) vs `29.64` (`D=192`) (and `2D_E7c` is `32.56` vs `32.69`): because equilibrium effective rank `≈ 29.6` is already strictly below `D = 64`, raising ambient `D` to `192` leaves the embedding unchanged, rendering `V2-H7` uninformative about rank. Lowering nematic repulsion `gamma_nem` (`10 → 3 → 1`) collapses `PR_train` monotonically from **`29.64` (`γ=10`, Bal Acc `21.80%`) → `13.00` (`γ=3`, Bal Acc `20.16%`) → `6.40` (`γ=1`, Bal Acc `18.38%`)**, whereas regularized Diffusion Nyström scales genuinely from `D = 64 → 192` (`R3D_v2`: `22.62% → 24.63%`, `+2.01 pp`; `2D_E7c`: `25.49% → 29.00%`, `+3.51 pp`), and `FUSE_PURE_SCHUR_nys_D192` reaches **`31.54% ± 0.87%`** (the highest Tier 1 accuracy in the entire study). Original mixed-diag `bench_r3d_v2.py` Nyström-vs-Lohe gains were `+2.42 pp` (`R3D_v2_full`), `+4.39 pp` (`FUSE`), `+5.05 pp` (`2D_E7c`) (`P2-1` corrected).

### 4.3 Holm-Adjusted Offline Exploratory Contrast Battery (`m_off = 26`, `P1-3`)

| Tier : Exploratory Contrast | Mean A | Mean B | Δ | 95% CI | Raw p (1-sided) | `p_holm26` |
|---|---:|---:|---:|---|---:|---:|
| `tier2_atc3:R3D_v2_vs_SIZE_CHARGE` | `22.64%` | `14.10%` | `+8.54 pp` | `[+4.70, +12.87] pp` | `0.000100` | **`0.002600`** |
| `tier2_atc3:R3D_v2_vs_R3D_v1_plusQ` | `22.64%` | `19.01%` | `+3.63 pp` | `[+1.18, +6.53] pp` | `0.001300` | **`0.032500`** |
| `tier3_target:FUSE_SCHUR_vs_2D_E7c` | `26.30%` | `21.44%` | `+4.86 pp` | `[+1.71, +8.37] pp` | `0.001700` | **`0.040800`** |
| `tier1_atc2:FUSE_SCHUR_vs_FUSE_RAND` | `31.05%` | `28.79%` | `+2.27 pp` | `[+0.16, +4.57] pp` | `0.016498` | **`0.379454`** |
| `tier2_atc3:FUSE_SCHUR_vs_FUSE_RAND` | `28.72%` | `26.69%` | `+2.03 pp` | `[-0.01, +4.49] pp` | `0.021598` | **`0.475156`** |
| `tier2_atc3:FUSE_SCHUR_vs_2D_E7c` | `28.72%` | `27.25%` | `+1.47 pp` | `[-0.34, +3.65] pp` | `0.044896` | **`0.942816`** |
| `tier1_atc2:FUSE_SCHUR_vs_2D_E7c` | `31.05%` | `28.87%` | `+2.18 pp` | `[-0.40, +5.07] pp` | `0.057994` | **`1.000000`** |
| `tier3_target:R3D_v2_vs_SIZE_CHARGE` | `20.66%` | `15.70%` | `+4.95 pp` | `[-1.12, +11.00] pp` | `0.062194` | **`1.000000`** |
| `tier1_atc2:FUSE_SCHUR_vs_FUSE_ADD50` | `31.05%` | `30.27%` | `+0.78 pp` | `[-0.48, +2.14] pp` | `0.106289` | **`1.000000`** |
| `tier3_target:FUSE_SCHUR_vs_FUSE_RAND` | `26.30%` | `24.28%` | `+2.02 pp` | `[-1.35, +5.30] pp` | `0.109089` | **`1.000000`** |
| `tier1_atc2:FUSE_Lohe_D192_vs_2D_Lohe_D192` | `25.50%` | `23.95%` | `+1.55 pp` | `[-1.27, +4.18] pp` | `0.143186` | **`1.000000`** |
| `tier2_atc3:ROCS_Combo_vs_SIZE_CHARGE` | `15.59%` | `14.10%` | `+1.49 pp` | `[-1.76, +4.69] pp` | `0.186281` | **`1.000000`** |
| `tier2_atc3:FUSE_SCHUR_vs_FUSE_ADD50` | `28.72%` | `28.20%` | `+0.52 pp` | `[-0.93, +1.92] pp` | `0.208079` | **`1.000000`** |
| `tier3_target:P3D_3D_vs_P3D_2D_topo` | `18.01%` | `16.90%` | `+1.11 pp` | `[-1.54, +4.23] pp` | `0.219678` | **`1.000000`** |
| `tier3_target:P3D_3D_matched_vs_P3D_2D_topo` | `17.98%` | `16.90%` | `+1.08 pp` | `[-1.58, +4.20] pp` | `0.225077` | **`1.000000`** |
| `tier1_atc2:2D_E7c_Lohe_D192_vs_D64` | `23.95%` | `23.93%` | `+0.03 pp` | `[-0.12, +0.18] pp` | `0.279672` | **`1.000000`** |
| `tier3_target:FUSE_SCHUR_vs_FUSE_ADD50` | `26.30%` | `25.69%` | `+0.60 pp` | `[-1.62, +2.95] pp` | `0.292471` | **`1.000000`** |
| `tier2_atc3:P3D_3D_matched_vs_P3D_2D_topo` | `20.59%` | `20.48%` | `+0.10 pp` | `[-1.80, +2.12] pp` | `0.453355` | **`1.000000`** |
| `tier2_atc3:P3D_3D_vs_P3D_2D_topo` | `20.46%` | `20.48%` | `-0.02 pp` | `[-1.87, +1.87] pp` | `0.510449` | **`1.000000`** |
| `tier3_target:R3D_v2_vs_2D_E7c` | `20.66%` | `21.44%` | `-0.78 pp` | `[-6.82, +4.08] pp` | `0.612839` | **`1.000000`** |
| `tier1_atc2:ROCS_Combo_vs_SIZE_CHARGE` | `14.67%` | `16.01%` | `-1.33 pp` | `[-5.21, +2.45] pp` | `0.751725` | **`1.000000`** |
| `tier3_target:R3D_v2_vs_R3D_v1_plusQ` | `20.66%` | `23.55%` | `-2.90 pp` | `[-7.83, +1.74] pp` | `0.873713` | **`1.000000`** |
| `tier3_target:ROCS_Combo_vs_SIZE_CHARGE` | `12.27%` | `15.70%` | `-3.43 pp` | `[-8.71, +1.18] pp` | `0.911209` | **`1.000000`** |
| `tier1_atc2:P3D_3D_vs_P3D_2D_topo` | `19.88%` | `21.19%` | `-1.31 pp` | `[-3.14, +0.29] pp` | `0.952805` | **`1.000000`** |
| `tier2_atc3:R3D_v2_vs_2D_E7c` | `22.64%` | `27.25%` | `-4.60 pp` | `[-8.09, -0.53] pp` | `0.983402` | **`1.000000`** |
| `tier1_atc2:R3D_v2_vs_2D_E7c` | `24.02%` | `28.87%` | `-4.85 pp` | `[-9.38, -0.29] pp` | `0.983502` | **`1.000000`** |

*(Matched-apples takeaway (`P2-2`): on Tier 1 ATC-2, exploratory `FUSE_PURE_SCHUR_2D_x_R3D_v2` = `31.45%` beats matched `2D_E7c_rawknn = 28.87%` by **`+2.58 pp`**, and beats `FUSE_SCHUR` inner-CV `31.05%` across all three tiers (`31.45` vs `31.05`; `29.82` vs `28.72`; `27.11` vs `26.30`, with `35.69%` Tier 3 STEMFREE).)*

---

## 5. Live 5-LLM Calibrated High-Rank Steering (`V2-H8`, `results_e7c_3d_v2_gpu.json`)

Executed on `NVIDIA A100-SXM4-40GB` (`torch 2.14.1+cu130`, `transformers 5.22.1`, `bfloat16`) over the exact same split as `H8 v1.1` (`train = 623`, `val = 199`, `test = 189`, `max test→train ECFP4 = 0.3934`), with `189/189` distinct test bases (`max_reuse = 1`, a 1:1 matching with aliased donor/base cluster factors, `P1-2`), val-only null-calibrated length-normalized per-token log-probability margins (`P2-4`), exact on-manifold cross-class donor-permutation nulls, `D ≤ 256` Diffusion Nyström + `Lohe D = 96` ablation, and a 29-class ATC-3 mechanism readout (`141` held-out pairs). **Harness self-injection resolution floor (`P1-13`):** mean val-hook round-trip error across the 5 LLMs is **`0.0213`** (range `0.0125–0.0269`, max `0.0657–0.1416`); secondary contrasts with `|Δ| < 0.0213` are explicitly flagged **below harness resolution** (not evidence of equivalence), while `V2-H8` (`+0.9954`) sits `~47×` above the floor.

### 5.1 Pooled 5-LLM Steering Table (`189` Matched Pairs × `5` LLMs = `945` Evaluations)

*(Note on `P1-7` naming: JSON key `Z_FUSE_SCHUR_2D_x_R3D_v2_nys` uses the parameter-free pure Schur product `K_2D ⊙ K_R3D_v2` + Nyström `D=256`; likewise `Z_FUSE_SCHUR_2D_x_R3D_v1_nys` and `..._lohe96` use pure Schur. Note on `P2-5`: length normalization can favor multi-token low-surprisal verbalizers for absolute `pmi_bal_acc`, while `b_cal` cancels this symmetrically for `V2-H8`.)*

| Arm (JSON key) | Raw Bal Acc | PMI Bal Acc | PMI Top-3 | PMI STEMFREE Bal | Calibrated Margin (`pmi_log_odds`) | Zero-Recall Cls (/27, mean) |
|---|---:|---:|---:|---:|---:|---:|
| `ORACLE_CLASS_CENTROID` | `55.13%` | **`68.39%`** | `92.49%` | `69.64%` | `+2.8067` | `4.8` |
| `ORACLE_DONOR_HIDDEN` | `32.28%` | **`40.90%`** | `63.70%` | `35.70%` | `+1.3939` | `7.8` |
| `Z_FUSE_SCHUR_2D_x_R3D_v1_nys` | `15.63%` | **`17.44%`** | `32.17%` | `13.49%` | `+0.0451` | `14.6` |
| `Z_FUSE_SCHUR_2D_x_R3D_v2_lohe96` | `18.02%` | **`16.98%`** | `33.33%` | `15.95%` | `-0.0356` | `16.2` |
| `Z_FUSE_SCHUR_2D_x_R3D_v2_nys` | `14.23%` | **`16.77%`** | `29.84%` | `13.89%` | `-0.0193` | `15.8` |
| `Z_2D_only_nys` | `14.56%` | **`15.94%`** | `26.77%` | `11.11%` | `-0.0653` | `17.2` |
| `Z_R3D_v1_plusQ_nys` | `11.39%` | **`14.67%`** | `27.19%` | `11.11%` | `-0.0879` | `—` |
| `Z_R3D_v2_full_nys` | `8.79%` | **`14.08%`** | `26.14%` | `13.26%` | `-0.1347` | `15.8` |
| `Z_FUSE_SCHUR_2D_x_P3D_2D_topo_nys` | `9.65%` | **`12.42%`** | `29.10%` | `11.56%` | `-0.1047` | `—` |
| `Z_SIZE_CHARGE_NULL_nys` | `9.64%` | **`12.27%`** | `27.41%` | `15.21%` | `-0.1343` | `16.2` |
| `Z_FUSE_SCHUR_2D_x_R3D_v2_nys__CROSS_NULL` | `1.70%` | **`1.97%`** | `8.04%` | `1.59%` | `-1.0147` | `—` |
| `SHAM_ZERO` | `2.96%` | **`0.48%`** | `6.88%` | `0.32%` | `-1.4315` | `26.2` |

### 5.2 Per-Model Confirmatory `V2-H8` Breakdown (Frequentist Sign-Flip `p` + Shared-Cluster CI, `P1-1`, `P1-2`, `P2-14`)

| Model (`repo_id`, Layer) | HF Commit SHA | Attn / Script SHA | Val Hook Err (mean / max) | `D*` | PMI Bal (Real / Null) | Δ Margin | 95% Shared-Cluster CI | Sign-Flip `p` | `p_holm5` (Sign-Flip) | Boot Tail |
|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|
| `llama3_8b` (`unsloth/Meta-Llama-3.1-8B`, L7) | `e9a141a2091e…` | `sdpa*` / `362cc7df` | `0.0210` / `0.0884` | `192` | `14.75%` / `2.84%` | **`+0.8530`** | `[+0.3691, +1.4154]` | `≤ 1.0e-4 (0/10,000)` | **`≤ 0.0005`** | `0.0009` |
| `qwen25_7b` (`Qwen/Qwen2.5-7B`, L8) | `d14972939875…` | `sdpa*` / `362cc7df` | `0.0199` / `0.0922` | `192` | `5.68%` / `2.19%` | **`+0.2566`** | `[+0.0427, +0.4843]` | `0.000700` | **`0.00070`** | `0.0127` |
| `gemma2_9b` (`unsloth/gemma-2-9b`, L12) | `9145841c83ad…` | `eager` / `b6e1f477` | `0.0269` / `0.1416` | `192` | `20.84%` / `1.60%` | **`+1.4636`** | `[+0.5527, +2.3943]` | `≤ 1.0e-4 (0/10,000)` | **`≤ 0.0005`** | `0.0009` |
| `mistral_7b` (`mistralai/Mistral-7B-v0.1`, L9) | `27d67f1b5f57…` | `sdpa` / `b6e1f477` | `0.0125` / `0.0657` | `64` | `17.54%` / `1.39%` | **`+0.6522`** | `[+0.3260, +0.9431]` | `≤ 1.0e-4 (0/10,000)` | **`≤ 0.0005`** | `0.0011` |
| `falcon3_7b` (`tiiuae/Falcon3-7B-Base`, L6) | `bf3d7ed586cb…` | `sdpa` / `b6e1f477` | `0.0263` / `0.1283` | `192` | `25.04%` / `1.85%` | **`+1.7516`** | `[+0.7201, +2.7370]` | `≤ 1.0e-4 (0/10,000)` | **`≤ 0.0005`** | `0.0017` |

*(Pooled `V2-H8` conditioned on these 5 fixed models (`P2-14`): `Δ = +0.9954`, shared-cluster 95% CI `[+0.4411, +1.5473]`, donor-cluster CI `[+0.6306, +1.3019]`, sign-flip `p ≤ 1.0e-4 (0/10,000)`, `p_holm8 ≤ 0.0008 (floor)`, `5/5` positive, `5/5` Holm-5 sig. Notation: `≤ 1.0e-4 (0/10,000)` marks the Monte Carlo permutation floor `(0+1)/10,001` and `≤ 0.0005` marks the corresponding Holm-5 floor bound `5/10,001`; `qwen25_7b` had `6/10,000` exceedances (`p = 7/10,001 = 0.000700`). Per-model Δ spans `+0.2566` to `+1.7516`.)*

### 5.3 Validation Rank Curves (`val_curve`, `P2-15`)

Confirms that the `H8 v1.1` `D = 96` rank ceiling is resolved by Diffusion Nyström (primary arm peaks and turns over at `D* = 192` in `4/5` models and `D* = 64` in `mistral_7b`, NEVER pinning at `256`), whereas `lohe96` still pins at its maximum `D = 96` in `5/5` models:

| Model | `Z_FUSE_PURE_SCHUR_2D_x_R3D_v2_nys` (`D = 32 / 64 / 128 / 192 / 256`) | `D*` | `Z_FUSE_..._lohe96` (`D = 32 / 64 / 96`) | `D*` |
|---|---|---:|---|---:|
| `llama3_8b` | `-0.624 / -0.350 / -0.273 / -0.271 / -0.322` | **`192`** | `-0.627 / -0.439 / -0.401` | `96` |
| `qwen25_7b` | `-1.482 / -1.434 / -1.448 / -1.424 / -1.440` | **`192`** | `-1.491 / -1.424 / -1.412` | `96` |
| `gemma2_9b` | `-1.581 / -0.953 / -0.771 / -0.703 / -0.725` | **`192`** | `-1.476 / -1.038 / -0.991` | `96` |
| `mistral_7b` | `-0.060 / +0.149 / +0.103 / +0.067 / +0.095` | **`64`** | `-0.001 / +0.112 / +0.137` | `96` |
| `falcon3_7b` | `-2.036 / -1.550 / -1.307 / -1.260 / -1.273` | **`192`** | `-1.912 / -1.755 / -1.749` | `96` |

### 5.4 Exploratory Secondary Live 5-LLM Contrasts (Frequentist Sign-Flip `p`, Holm-Adjusted Over `m_sec = 20`, `P1-1`, `P1-2`, `P1-13`)

| Contrast (A > B) | Mean A | Mean B | Δ | 95% Shared-Cluster CI | Sign-Flip `p` | `p_holm20` (Sign-Flip) | Boot Tail | Resolution Note |
|---|---:|---:|---:|---|---:|---:|---:|---|
| `FUSE_v2_vs_CROSS_NULL_RAW` | `-0.9227` | `-1.8611` | `+0.9384` | `[+0.4658, +1.4033]` | `≤ 1.0e-4 (0/10,000)` | **`≤ 0.0020`** | `0.0003` | `44.0×` floor |
| `FUSE_v2_vs_2D_only_PMI` | `-0.0193` | `-0.0653` | `+0.0459` | `[-0.0599, +0.1504]` | `0.124488` | **`1.00000`** | `0.1734` | `2.2×` floor |
| `FUSE_v2_vs_FUSE_P3D_2D_topo_PMI` | `-0.0193` | `-0.1047` | `+0.0853` | `[-0.2133, +0.3457]` | `0.257774` | **`1.00000`** | `0.2469` | `4.0×` floor |
| `FUSE_v2_vs_FUSE_v1_PMI` | `-0.0193` | `+0.0451` | `-0.0644` | `[-0.1840, +0.0687]` | `0.907809` | **`1.00000`** | `0.8420` | `3.0×` floor |
| `FUSE_v2_nys256_vs_lohe96_PMI` | `-0.0193` | `-0.0356` | `+0.0162` | `[-0.1421, +0.1568]` | `0.372463` | **`1.00000`** | `0.4258` | **Below harness resolution (`< 0.021`)** |
| `FUSE_v2_vs_SIZE_CHARGE_PMI` | `-0.0193` | `-0.1343` | `+0.1150` | `[-0.1857, +0.4874]` | `0.138386` | **`1.00000`** | `0.2459` | `5.4×` floor |
| `2D_only_vs_CROSS_NULL_PMI` | `-0.0653` | `-0.9739` | `+0.9086` | `[+0.2209, +1.4748]` | `≤ 1.0e-4 (0/10,000)` | **`≤ 0.0020`** | `0.0071` | `42.6×` floor |
| `R3D_v2_vs_CROSS_NULL_PMI` | `-0.1347` | `-0.8875` | `+0.7528` | `[+0.3615, +1.1533]` | `≤ 1.0e-4 (0/10,000)` | **`≤ 0.0020`** | `0.0009` | `35.3×` floor |
| `R3D_v2_vs_R3D_v1_PMI` | `-0.1347` | `-0.0879` | `-0.0468` | `[-0.2557, +0.1993]` | `0.718428` | **`1.00000`** | `0.6794` | `2.2×` floor |
| `R3D_v2_vs_SIZE_CHARGE_PMI` | `-0.1347` | `-0.1343` | `-0.0004` | `[-0.2315, +0.2722]` | `0.498450` | **`1.00000`** | `0.5075` | **Below harness resolution (`< 0.021`)** |
| `SIZE_CHARGE_vs_CROSS_NULL_PMI` | `-0.1343` | `-0.8434` | `+0.7090` | `[+0.3892, +1.0215]` | `≤ 1.0e-4 (0/10,000)` | **`≤ 0.0020`** | `0.0001` | `33.3×` floor |
| `ORACLE_CLASS_vs_SHAM_PMI` | `+2.8067` | `-1.4315` | `+4.2382` | `[+3.8161, +4.7718]` | `≤ 1.0e-4 (0/10,000)` | **`≤ 0.0020`** | `0.0001` | `198.8×` floor |
| `FUSE_v1_vs_2D_only_PMI` | `+0.0451` | `-0.0653` | `+0.1104` | `[-0.0043, +0.2260]` | `0.003700` | **`0.04440`** | `0.0294` | `5.2×` floor |
| `FUSE_v1_vs_FUSE_P3D_2D_topo_PMI` | `+0.0451` | `-0.1047` | `+0.1498` | `[-0.2443, +0.4330]` | `0.186481` | **`1.00000`** | `0.1683` | `7.0×` floor |
| `FUSE_v1_vs_SIZE_CHARGE_PMI` | `+0.0451` | `-0.1343` | `+0.1794` | `[-0.1309, +0.5447]` | `0.048495` | **`0.53344`** | `0.1319` | `8.4×` floor |
| `FUSE_v1_vs_CROSS_NULL_PMI` | `+0.0451` | `-1.0679` | `+1.1130` | `[+0.4684, +1.6523]` | `≤ 1.0e-4 (0/10,000)` | **`≤ 0.0020`** | `0.0011` | `52.2×` floor |
| `FUSE_v2_lohe96_vs_CROSS_NULL_PMI` | `-0.0356` | `-1.3377` | `+1.3021` | `[+0.5768, +1.9952]` | `≤ 1.0e-4 (0/10,000)` | **`≤ 0.0020`** | `0.0010` | `61.1×` floor |
| `ATC3_FUSE_v2_vs_CROSS_NULL_PMI` | `+0.2737` | `-0.2399` | `+0.5135` | `[+0.3149, +0.7234]` | `≤ 1.0e-4 (0/10,000)` | **`≤ 0.0020`** | `0.0001` | `24.1×` floor |
| `ATC3_FUSE_v2_vs_2D_only_PMI` | `+0.2737` | `+0.2699` | `+0.0037` | `[-0.0456, +0.0641]` | `0.421158` | **`1.00000`** | `0.4057` | **Below harness resolution (`< 0.021`)** |
| `ATC3_FUSE_v2_vs_SIZE_CHARGE_PMI` | `+0.2737` | `+0.2075` | `+0.0662` | `[-0.0606, +0.1840]` | `0.078292` | **`0.78292`** | `0.1514` | `3.1×` floor |

### 5.5 Fine-Grained 29-Class ATC-3 Mechanism Live Steering (`141` Held-Out Pairs × `5` LLMs)

Reference baselines (raw uncalibrated balanced accuracy): `ORACLE_ATC3_CENTROID = 36.39%`, `SHAM_ZERO = 3.55%` (chance `3.45%`). Zero-NN arms below use val-only cross-null PMI calibration (`b_cal_m`). Note that ATC-3 cross-null disjointness follows tautologically from ATC-2 cross-null disjointness (`P2-16`).

| Arm | PMI Bal Acc | Cross-Null PMI Bal | PMI Top-3 | Δ vs. Cross-Null | 95% Shared-Cluster CI | Sign-Flip `p` |
|---|---:|---:|---:|---:|---|---:|
| `Z_FUSE_SCHUR_2D_x_R3D_v2_nys` | **`17.74%`** | `1.99%` | `34.18%` | **`+0.5135`** | `[+0.3101, +0.7226]` | `≤ 1.0e-4 (0/10,000)` |
| `Z_2D_only_nys` | **`14.80%`** | `3.44%` | `32.20%` | **`+0.4993`** | `[+0.2637, +0.7195]` | `≤ 1.0e-4 (0/10,000)` |
| `Z_R3D_v2_full_nys` | **`12.37%`** | `1.77%` | `28.23%` | **`+0.4042`** | `[+0.1605, +0.6225]` | `≤ 1.0e-4 (0/10,000)` |
| `Z_SIZE_CHARGE_NULL_nys` | **`11.29%`** | `2.91%` | `28.65%` | **`+0.4411`** | `[+0.2369, +0.6407]` | `≤ 1.0e-4 (0/10,000)` |

---

## 6. Provenance, Cryptographic Verification & Disclosed Limitations

1. **Cryptographically Verified Gemma-2 `eager` Patch (`P1-15`, `P1-16`, `P2-C`):** `llama3_8b` and `qwen25_7b` ran under script SHA `362cc7df4372ac59...`, recovered and archived verbatim in-repo as `eval_e7c_3d_v2_gpu_pre_gemma_eager_patch.py` (disk SHA-256 verified exact match `362cc7df4372ac59...`). `gemma2_9b`, `mistral_7b`, and `falcon3_7b` ran under `eval_e7c_3d_v2_gpu.py` (`b6e1f4776bc0d28b...`). The archived unified diff (`eval_e7c_3d_v2_gpu_patch.diff`) consists strictly of **3 modified lines + 2 added lines** (`attn_impl = 'eager' if m_key == 'gemma2_9b' else 'sdpa'` + logging `attn_implementation`), verified at archival time to leave the `sdpa` execution path for `llama3_8b` and `qwen25_7b` identical. `eval_e7c_3d_v2_gpu.py` is preserved unmodified so its SHA-256 lock `b6e1f477...` remains intact (its resume block checks `bundle_sha256` only; future `R3D v3` harnesses will additionally enforce `eval_script_sha256` on resume). In `results_r3d_v2_unified_m8_summary.json`, `core_artifact_hashes_match = True` and `per_model_eval_script_sha_uniform = False` are computed dynamically (zero hardcoded literals). Top-level `elapsed_s = 2083.4s` reflects only the resumed invocation; summed wall-clock across all 5 LLMs is **`3446.5s` (`57.4 min`)**.
2. **Missing Live Random-Embedding Control (`P1-14`):** The live 5-LLM run did not include a `Z_RAND_nys` arm. Given that `Z_SIZE_CHARGE_NULL_nys` passes the cross-null test (`+0.7091`, `p_holm20 ≤ 0.0020`), future live follow-ups should include a random-embedding arm alongside on-manifold cross-class donor permutations.
3. **Unsloth Mirrors:** `llama3_8b` (`unsloth/Meta-Llama-3.1-8B`) and `gemma2_9b` (`unsloth/gemma-2-9b`) use open Unsloth base-weight mirrors (weight equivalence to official upstream repos was not independently verified; exact 40-char HF commit SHAs and full sorted-vocab SHA-256s are recorded in `results_e7c_3d_v2_gpu.json`).
4. **Calibration Asymmetry Disclosure:** On ATC-2, `SHAM_ZERO` and both `ORACLE` baselines subtracted `b_cal_sham` (mean unsteered val scores), whereas each Zero-NN arm and its paired `__CROSS_NULL` subtracted the same arm-matched `b_cal` (mean val cross-null steered scores). `V2-H8` passes identically without calibration (`FUSE_v2_vs_CROSS_NULL_RAW = +0.9384`, sign-flip `p ≤ 1.0e-4`). On ATC-3, `ORACLE` (`36.39%`) and `SHAM` (`3.55%`) are raw uncalibrated balanced accuracies, while Zero-NN arms use val-only `b_cal_m` calibration.
5. **Zero-NN Alignment Honesty:** All molecular features, kernels, Schur products, Diffusion Nyström eigenmaps, and Lohe charts are 100% zero-neural-network deterministic physics/geometry. Cross-modal transfer to LLMs uses linear centered-shell PCA + orthogonal Procrustes ($R \in O(D^*)$) fit strictly on training drugs (`n = 623`), plus a 1-scalar val selection of `D*` and a `C`-vector val calibration offset `b_cal`.
6. **Artifact Retention:** All prior `R3D v0`, `v1.0`, `v1.1`, `H8 v1.0/v1.1`, pre-audit `R3D v2` gate JSONs, and archived pre-patch GPU eval scripts remain untouched on disk. Large `.npz` caches (`cache/r3d_v2_features_and_kernels.npz`, `cache/e7c_3d_v2_gpu_bundle.npz`) remain locally on disk (excluded from git via `.gitignore`) with exact SHA-256 digests locked below.

### Programmatically Verified On-Disk SHA-256 Digests

| File | SHA-256 (prefix 24 chars) |
|---|---|
| `PREREGISTRATION_R3D_v2.md` | `95e53d45ae52385d99eaa529…` |
| `r3d_v2_physics.py` | `39675c9411cd0733335e4f10…` |
| `verify_r3d_v2_gates.py` | `11ee422bd02cd41138467735…` |
| `verify_r3d_v2_gates_post_audit.py` | `a7d4a02936b010862d8ac2a6…` |
| `bench_r3d_v2.py` | `e8b1ca4f3b2d76d9e4e643aa…` |
| `prepare_e7c_3d_v2_gpu_bundle.py` | `86338881981cfd1cc72b28e8…` |
| `eval_e7c_3d_v2_gpu.py` | `b6e1f4776bc0d28bb533b9dc…` |
| `eval_e7c_3d_v2_gpu_pre_gemma_eager_patch.py` | `362cc7df4372ac59874f3f61…` |
| `results_r3d_v2_gates_T1_T8.json` | `045690dbee8c131b7b917199…` |
| `results_r3d_v2_gates_post_audit.json` | `1051883a5cd5cf9ecdb15f90…` |
| `results_r3d_v2_spectral_harmonized_audit.json` | `b405894994a21a3918e787f4…` |
| `results_r3d_v2_benchmark.json` | `a2f616cd3a849353c8b96d9e…` |
| `results_e7c_3d_v2_gpu.json` | `74e765052e5b49daa8ee0254…` |
| `cache/r3d_v2_features_and_kernels.npz` | `247394747e31e0e90df4da75…` |
| `cache/e7c_3d_v2_gpu_bundle.npz` | `15f8010bbf16fe5f17494019…` |
| `cache/e7c_3d_v2_gpu_meta.json` | `d4a1fbf435fb3a002ba7c7f2…` |
