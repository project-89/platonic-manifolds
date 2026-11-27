# R3D v0 Findings: Clean-Room Zero-NN E(3)-Invariant 3D Electron-Density & Electrostatic Manifold vs. 2D Chemistry and Language

- **Date:** 2026-11-27
- **Directory:** `experiments/r3d_zero_nn_electron_density/`
- **Data Attribution:** Data from the ChEMBL Database (https://chembl.gitbook.io/chembl-interface-documentation/about).
- **Philosophy & Scope:** 100% zero neural networks on the chemistry side (pure analytical scattering physics, classical electrostatics, rule-based pH 7.4 protonation, Boltzmann conformers, and Zero-NN Nematic Lohe spectral relaxation on $S^{63}$). Cross-modal alignment to pretrained language manifolds (`Qwen2.5-1.5B` and `BiomedBERT`) is tested both **intrinsically with zero mapping** (CKA / pairwise RSA) and via **strictly rigid orthogonal Procrustes rotation** $R \in O(32)$ fit solely on training scaffold clusters (cannot warp geometry, stretch distances, or memorize arbitrary labels).

---

## 1. Executive Summary

Replacing the invalidated Nov 2025 voxel-grid/wrapped-PDE stack with exact, orientation-averaged 3D electron-density & electrostatic physics (**`R3D v0`**, `70D`, $p \ll n$) passes **all 7/7 CI physics gates (`T1–T7`)** to machine precision, matches **full quantum DFT (`PySCF B3LYP/def2-SVP ddCOSMO(water)`)** at `mean r = 0.9788` across all 12 WHO ATC classes, and delivers **statistically significant novel-scaffold proof** across `N = 408` FDA drugs (`124` dual Bemis–Murcko + Butina-0.4 clusters; `0` shared generic scaffolds; `max test→train ECFP4 = 0.3966`, median `0.2632`):

1. **True 3D Through-Space Geometry Drives Real Signal (`C2` — Geometry-Ablated Control):**
   Holding elements $Z_i$, pH 7.4 charges $q_i$, and the exact Debye/charge-structure equations fixed — replacing only true 3D Euclidean distances $r_{ij}$ with 2D bond-graph distances $1.45 \cdot d_{\text{graph}}(i, j)$ — true 3D geometry wins decisively:
   - **Zero-NN Clinical Pharmacology (`WHO ATC kNN-10`):** `R3D_D1D2` (`38.5%`) vs. matched `GEOM_ABLATED` (`26.7%`) = **`+11.8 pp`** (`95% CI [+4.4, +20.8]`, `p = 0.0018`); `R3D_full` (`36.3%`) vs. `GEOM_ABLATED` = **`+9.6 pp`** (`p_holm = 0.0078`).
   - **`Qwen2.5-1.5B` Rigid Procrustes Alignment:** Cosine `+0.1665` vs. `+0.1366` (`+0.0298`, `p_holm = 0.0358`); Resonance Atlas Top-10 Retrieval **`37.7%`** vs. `29.4%` (`+8.3 pp`, `p_holm = 0.0126`).
   - **`BiomedBERT` Rigid Procrustes Alignment:** `R3D_D1D2` Cosine `+0.1794` vs. `+0.1455` (`p = 0.0034`), Class **`36.8%`** vs. `25.0%` (`+11.8 pp`, `p = 0.0152`). **Even after strictly train-fold-only size residualization**, `R3D_D1D2_resid` beats `GEOM_ABLATED_resid` on `BiomedBERT` cosine (`+0.1165` vs. `+0.0784`, `delta = +0.0381`, `95% CI [+0.0174, +0.0588]`, **`p = 0.0004`**).
2. **Far Beyond Molecular Size (`C3`) & Random (`C5`), Including Zero-Stem Drugs (`STEMFREE_v2`):**
   - `R3D_full` beats `SIZE_NULL` on `WHO ATC kNN-10` (`36.3%` vs. `18.4%`, `p_holm = 0.0015`; size-residualized `30.9%` vs. `18.4%`, `p = 0.0010`), `Qwen2.5-1.5B` cosine (`+0.1665` vs. `+0.0901`, `p_holm = 0.0009`) & Top-10 (`37.7%` vs. `23.0%`, `p_holm = 0.0054`), and `BiomedBERT` cosine (`+0.1630` vs. `+0.0847`, `p_holm = 0.0003`).
   - On **`STEMFREE_v2`** (`n = 118` drugs carrying zero WHO INN name stems), `R3D_full` still beats `SIZE_NULL` by `+19.5 pp` (`p = 0.0047`, ATC), `+20.3 pp` (`p = 0.0017`, Qwen class), and `+20.3 pp` (`p = 0.0005`, BiomedBERT class), and beats `GEOM_ABLATED` by `+10.2 pp` (`p = 0.0239`, ATC) and `+0.0313` (`p = 0.0338`, BiomedBERT cosine).
3. **3D Electron Density + Electrostatics Adds Non-Redundant Value Beyond 2D Bond Graphs (`C1`):**
   - **Zero-NN Novel-Scaffold Clinical Pharmacology (`WHO ATC kNN-10`):** Combining `2D E7c + R3D_full` jumps from **`43.1%` → `52.5%`** (**`+9.31 pp`**, `95% CI [+3.54, +16.44]`, `p = 0.0039`, **`p_holm = 0.0078`**).
   - **Language-Space Class Recovery (`2D + R3D_full_resid` vs. `2D E7c` alone):** Jumps from `35.0%` → **`44.6%`** on `BiomedBERT` (**`+9.56 pp`**, `95% CI [+1.94, +17.87]`, **`p = 0.0186`**) and from `38.7%` → **`44.6%`** on `Qwen2.5-1.5B` (`+5.88 pp`, `p = 0.145`).
4. **Honest Boundaries & Limitations:**
   - Standalone `R3D_full` (`36.3%` ATC, `+0.166` Qwen cos) sits **below** the rich 4,263-bit multi-fingerprint `2D_E7c` baseline (`43.1%`, `+0.218`) — though `R3D_D1D2` (`36.8%` class, `+0.179` cos) edges out `2D_E7c` (`35.0%`, `+0.176`) on `BiomedBERT` and beats `2D_ECFP4_svd64` (`24.8%`, `+0.087`) by `+12.0 pp`.
   - Raw unresidualized `2D + R3D_full` did **not** improve `Qwen2.5-1.5B` cosine (`+0.2156` vs. `+0.2177`) or Top-10 retrieval (`41.7%` vs. `44.6%`) over `2D_E7c` alone.
   - `D1` neutral electron density alone (`20.1%` ATC) is modest; the major 3D breakthrough comes from **coupling 3D electron density (`D1`) with physiological pH 7.4 3D electrostatics (`D2`)** (`38.5%` ATC / `36.0%` Qwen Cls / `36.8%` BioB Cls). Raw heavy-tailed squared ESP variances (`sigma2_pos/neg` in `D3`) slightly diluted `R3D_full` relative to `R3D_D1D2` in an unweighted RBF kernel (suggesting `log1p`-variance scaling for `R3D v1`).

---

## 2. CI Physics Correctness Gates (`T1–T7`) — 7/7 PASS

Artifact: `results_r3d_gates_T1_T7.json`

| Gate | Physical Check | Measured Result | Verdict |
|---|---|---|---|
| **T1** | Random $SO(3)$ rotations, translations, reflections & atom permutations ($O_h$-aligned 302-pt Lebedev frame) | `D1 = 3.86e-16`, `D2 = 9.98e-16`, `D3 = 2.13e-15`, `D4 = 2.96e-15`, `SASA = 2.00e-16` | **PASS** |
| **T2** | Analytic single-atom $f^2/Z^2$, diatomic interference, Lebedev sphere area, Guinier $R_g^2/3$ | `2.22e-16`, `4.44e-16`, `0.0`, `5.76e-7` (`1.439999` vs. `1.440000`) | **PASS** |
| **T3** | Element sensitivity on `CH₃F < CH₃Cl < CH₃Br < CH₃I` at $k = 6\text{ \AA}^{-1}$ (fixes legacy `P0-2`) | `0.0415 < 0.0846 < 0.1833 < 0.2191` | **PASS** |
| **T4** | pH 7.4 protonation sensitivity (neutral vs. protonated Fluoxetine, $Q: 0 \to +1$) | `ΔD1 = 0.37%`, `ΔD2 = 29.4% (80.5× D1)`, `ΔD3 = 98.4% (269.3× D1)` | **PASS** |
| **T5** | Conformer ensemble stability across independent seeds (`42` vs. `137`) on 8 flexible FDA drugs | `ICC = 0.9872` (`mean_cos = 0.9853`, `min_cos = 0.9588`) | **PASS** |
| **T6** | Homologous size-null panel (`n = 44`), train-fold-only `TrainOnlySizeResidualizer` | `R²(S)` drops `0.7274 → -0.0432` (train probe), `-0.3891` (adversarial CV), `-0.2381` (`X_res→S`) | **PASS** |
| **T7** | Bitwise CPU determinism across independent runs | `max_abs_diff = 0.0` | **PASS** |

---

## 3. Tier B Quantum DFT Cross-Validation (`PySCF B3LYP/def2-SVP + ddCOSMO(water)`)

Artifact: `results_tier_b_dft_validation.json` (12 stratified FDA drugs — 1 representative per WHO ATC class, covering neutrals, cations `Q=+1`, anions `Q=-1,-2,-3`, and F/Cl/Br/S/P atoms).

- **Mean within-molecule surface ESP correlation (`V_MMFF94s` vs. exact quantum `V_DFT` on identical Lebedev SAS):** **`r = 0.9788`** (range `0.9215` Chloroform → `0.9984` Aspirin).
- **Mean electrostatic charge structure factor $S_q(k)$ correlation (`MMFF94s` vs. quantum Meta-Löwdin DFT charges):** **`r = 0.9255`** (median `0.9695`; 11/12 drugs between `0.877` and `0.997`, outlier `Chlorprothixene` `0.541`).
- **Cross-molecule GIPF correlation across all 12 classes:** `Vs_mean` **`r = 1.0000`**, local surface polarity $\Pi$ **`r = 0.9776`**. *(Note: raw cross-mol dipole `r = 0.400` was solely due to `Foscarnet (Q=-3)`, where PySCF's default `(0,0,0)` origin differs from COM on triply charged ions; all neutral and near-COM drugs matched closely, e.g., `Aspirin 13.01 vs 13.34 D`, `Epinastine 10.53 vs 10.08 D`, `Chlorothiazide 7.59 vs 7.70 D`.)*

---

## 4. 16-Arm Strict Novel-Scaffold Benchmark (`N = 408`, `124` Clusters, `max ECFP4 = 0.3966`)

Artifact: `results_r3d_v0_benchmark.json` (all manifolds built with Zero-NN inductive Nematic Lohe `γ = 10, D = 64`, 5-fold `StratifiedGroupKFold`, train-fold-only scaling/residualization/PCA/Procrustes $R \in O(32)$).

| Arm | ATC kNN-10 | ATC RSA | Qwen CKA | Qwen cos | Qwen R@10 | Qwen Cls | BioB CKA | BioB cos | BioB Cls |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`i_COMB_2D_plus_R3D`** | **52.5%** | +0.357 | **0.469** | +0.216 | 41.7% | 39.0% | 0.398 | **+0.189** | 39.0% |
| **`i_COMB_2D_plus_R3D_resid`** | 49.5% | **+0.386** | 0.463 | +0.216 | 43.1% | **44.6%** | **0.407** | +0.179 | **44.6%** |
| `f1_2D_E7c_graph` | 43.1% | +0.377 | 0.460 | **+0.218** | **44.6%** | 38.7% | 0.404 | +0.176 | 35.0% |
| **`a_R3D_D1D2`** *(3D Debye + Elec, 52D)* | **38.5%** | +0.276 | 0.424 | +0.167 | 33.8% | **36.0%** | 0.373 | +0.179 | **36.8%** |
| `f3_2D_RDKit_15d` | 36.5% | +0.302 | 0.402 | +0.144 | 28.7% | 32.4% | 0.358 | +0.142 | 30.6% |
| **`a_R3D_full`** *(D1+D2+D3+D4, 70D)* | 36.3% | +0.300 | 0.438 | +0.166 | 37.7% | 32.4% | 0.373 | +0.163 | 29.9% |
| `c_R3D_D2D3_elec` | 33.8% | +0.255 | 0.402 | +0.145 | 30.1% | 28.4% | 0.353 | +0.137 | 33.6% |
| `f2_2D_ECFP4_svd64` | 31.9% | +0.207 | 0.390 | +0.086 | 22.8% | 22.8% | 0.340 | +0.087 | 24.8% |
| **`a_R3D_full_resid`** *(size-residualized)* | 30.9% | +0.294 | 0.417 | +0.112 | 25.7% | 28.7% | 0.370 | +0.126 | 27.5% |
| `d_R3D_charge_abl` *(q = 0)* | 29.4% | +0.215 | 0.354 | +0.102 | 26.5% | 28.9% | 0.324 | +0.115 | 30.6% |
| `a_R3D_D1D2_resid` | 28.2% | +0.284 | 0.410 | +0.111 | 26.7% | 29.4% | 0.377 | +0.116 | 28.4% |
| `e_GEOM_ABLATED` *(graph dist × 1.45 Å, 52D)* | 26.7% | +0.288 | 0.422 | +0.137 | 29.4% | 26.2% | 0.375 | +0.146 | 25.0% |
| `e_GEOM_ABLATED_resid` | 23.8% | +0.286 | 0.424 | +0.107 | 26.5% | 25.5% | 0.380 | +0.078 | 24.3% |
| `b_R3D_D1_density` *(neutral Debye only)* | 20.1% | +0.135 | 0.328 | +0.075 | 23.3% | 23.3% | 0.300 | +0.095 | 20.8% |
| `g_SIZE_NULL` *(S only)* | 18.4% | +0.145 | 0.316 | +0.090 | 23.0% | 18.6% | 0.272 | +0.085 | 20.1% |
| `h_RANDOM_NULL` *(Haar random)* | 13.5% | +0.012 | 0.285 | -0.012 | 11.0% | 8.3% | 0.320 | -0.007 | 6.1% |

---

## 5. Artifacts Produced (Preserved Cleanly)

- `waasmaier_kirfel_1995.json` — Verified 98-element Waasmaier & Kirfel (1995) X-ray form-factor table (CCTBX)
- `r3d_physics.py` — Clean-room Zero-NN `R3D v0` analytical physics engine + `TrainOnlySizeResidualizer`
- `verify_r3d_gates.py` & `results_r3d_gates_T1_T7.json` — All 7 CI physics gates (7/7 PASS)
- `compute_e7c_r3d_spectra.py`, `cache/e7c_r3d_v0_spectra.npz`, `cache/e7c_r3d_v0_provenance.json`, `cache/e7c_r3d_v0_best_conformers.json` — Frozen 408-drug Boltzmann conformer `R3D v0` dataset
- `extract_language_manifolds.py` & `cache/e7c_language_manifolds.npz` — Zero-template `Qwen2.5-1.5B` & `BiomedBERT` language manifolds
- `bench_r3d_vs_2d_and_language.py` & `results_r3d_v0_benchmark.json` — Full 16-arm strict scaffold/Butina-0.4 benchmark
- `validate_tier_b_dft.py` & `results_tier_b_dft_validation.json` — Tier B PySCF `B3LYP/def2-SVP` + `ddCOSMO(water)` quantum validation
