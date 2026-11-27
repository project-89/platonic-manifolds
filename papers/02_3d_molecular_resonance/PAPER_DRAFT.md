---
doc_id: paper-zero-nn-3d-molecular-resonance-001
version: 0.1.0
last_updated: 2026-11-27
status: standalone_paper_b_draft_r3d_v0_complete_awaiting_opus_audit_and_v1_scaleup
author: Michael Sharpe
affiliation: Project 89 / Green Loom Association
canonical_repo: project-89/platonic-manifolds
companion_paper: 01_zero_nn_platonic_manifold
---

# From 3D Electron Clouds to Human Language: E(3)-Invariant Molecular Field Spectra Align Rigidly with Pretrained Language Models on Novel Scaffolds

> **Data Attribution:** Data from the ChEMBL Database (https://chembl.gitbook.io/chembl-interface-documentation/about).
>
> **Status & Epistemic Hygiene:** Part I (`E7c` live 5-LLM 2D causal steering) is `MEASURED (Opus-Audited)`. Part II (`R3D v0` 3D electron-density & electrostatic manifold, 7/7 CI gates, Tier B PySCF DFT validation, and 16-arm novel-scaffold benchmark) is `PRELIMINARY / VERIFIED LOCALLY` pending independent Claude Opus adversarial audit and `R3D v1` scale-up (`1,000+` FDA/ChEMBL drugs + live 5-LLM `E7c-3D` steering).

---

## Abstract

Can the pure physical geometry of molecules—computed with **zero neural networks, zero text, and zero biological labels**—align rigidly with the internal conceptual manifolds of pretrained language models? We investigate this question across two progressive levels of physical description on `408` ChEMBL FDA-approved small-molecule drugs spanning `12` WHO ATC pharmacological classes:

1. **Part I — Pure 2D Chemical Bond Graphs Causally Steer 5 Live 7B–9B LLMs (`E7c`, Opus-Audited):** Constructing a zero-NN Nematic Lohe / Nyström manifold solely from 2D RDKit topology (`ECFP4`, `ECFP6`, `MACCS`, 15D physicochemical descriptors; InChIKey-14 grouped splits) and aligning it via a single closed-form orthogonal Procrustes map per recipient LLM yields **`34.68%` vs. `2.03%` same-domain null** causal pharmacological steering across `5` live LLMs (`+32.66 pp`, CI `[+25.82, +39.24]`, `p ≤ 0.0002`, `4/5` LLMs `p < 0.0006`; `Z_mol_nystrom_t05 = 34.43%`; `Z_NULL_haar = 4.05%` vs. `4.05%`). However, on strictly novel scaffolds (`n = 17`) and INN stem-free drugs (`n = 18`), 2D bond graphs hit an empirical ceiling (`H-E7c.2` inconclusive)—exactly where 2D topology fails to recognize 3D **bioisosteres**.
2. **Part II — Clean-Room $E(3)$-Invariant 3D Electron-Density & Electrostatic Spectra (`R3D v0`):** Replacing legacy grid/PDE pipelines with exact orientation-averaged 3D scattering and electrostatic invariants—Waasmaier–Kirfel Debye electron-density power spectra $P_\rho(k)$, pH 7.4 electrostatic charge structure factors $S_q(k)$ with physiological Debye screening ($\kappa^{-1} = 7.85\text{ \AA}$), Murray–Politzer surface electrostatic potentials on an $O_h$-aligned 302-point Lebedev solvent-accessible surface, and Boltzmann-weighted `MMFF94s(eps=78.4)` conformer ensembles—passes **all 7/7 CI physics gates (`T1–T7`)** to `~1e-15` rotational/permutation invariance and matches full quantum DFT (**PySCF `B3LYP/def2-SVP` + `ddCOSMO(water)`**) across all 12 drug classes at **`mean surface ESP r = 0.9788`** (`S_q(k)` `r = 0.9255`, `Vs_mean` `r = 1.0000`, surface polarity $\Pi$ `r = 0.9776`).
3. **Strict Dual Scaffold + Butina-0.4 Novel-Scaffold Proof (`124` Clusters, `0` Shared Scaffolds, `max ECFP4 = 0.3966`):** On zero-NN clinical pharmacology (`WHO ATC kNN-10`) and two zero-template language models (`Qwen2.5-1.5B` bare prompt; `BiomedBERT` bare drug name) aligned via strictly rigid orthogonal Procrustes $R \in O(32)$:
   - **True 3D Through-Space Geometry (`C2` vs. Geometry-Ablated Control):** Replacing only 3D Euclidean $r_{ij}$ with 2D bond-graph distance $1.45 \cdot d_{\text{graph}}$ (keeping identical atoms, pH 7.4 charges, and equations) drops performance by **`-11.8 pp`** on WHO ATC (`38.5%` vs. `26.7%`, `p = 0.0018`), **`-8.3 pp`** on `Qwen2.5-1.5B` Top-10 retrieval (`37.7%` vs. `29.4%`, `p_holm = 0.0126`), and **`-11.8 pp`** on `BiomedBERT` class (`36.8%` vs. `25.0%`, `p = 0.0152`). Even after strictly train-fold-only size residualization, true 3D geometry beats 2D graph distance on `BiomedBERT` cosine at **`p = 0.0004`** (`delta = +0.0381`, CI `[+0.0174, +0.0588]`).
   - **Beyond Molecular Size (`C3`) & Stem-Free Drugs (`n = 118`):** `R3D_full` beats `SIZE_NULL` across WHO ATC (`+17.9 pp`, `p_holm = 0.0015`; size-residualized `+12.5 pp`, `p = 0.0010`), `Qwen2.5-1.5B` (`p_holm = 0.0009`), and `BiomedBERT` (`p_holm = 0.0003`), holding on `STEMFREE_v2` drugs (`+19.5 pp` ATC `p = 0.0047`; `+20.3 pp` Qwen/BioB class `p ≤ 0.0017`).
   - **Non-Redundant Lift Beyond 2D Chemistry (`C1`):** Fusing `2D + R3D` lifts novel-scaffold WHO ATC kNN-10 from **`43.1% → 52.5%`** (**`+9.31 pp`**, CI `[+3.54, +16.44]`, **`p_holm = 0.0078`**) and `BiomedBERT` class recovery from `35.0% → 44.6%` (**`+9.56 pp`**, `p = 0.0186`).

---

## 1. Why 3D Electromagnetic Fields Bridge Chemistry and Language

Biological receptors do not read SMILES strings, drug names, or 2D bond graphs; they recognize **3D clouds of electron density and electrostatic potential moving through pH 7.4 salty water**. Two structurally distinct 2D scaffolds (bioisosteres) that project similar 3D electromagnetic fields trigger the same biological receptor, produce the same clinical effect, and therefore occupy the same neighborhood of human medical language.

Notice our ablation directly confirms this biophysical mechanism: neutral 3D electron density alone (`D1`) achieves only `20.1%` ATC kNN-10, whereas coupling 3D electron density with physiological pH 7.4 3D electrostatics (`D1 + D2`) jumps to **`38.5%`** ATC / **`36.0%`** Qwen class / **`36.8%`** BiomedBERT class.

---

## 2. Clean-Room `R3D v0` Representation (100% Zero-NN, Exact $E(3)$ Invariance)

- **Standardization & pH 7.4 Protonation:** RDKit `MolStandardize` (`Cleanup → LargestFragment → Stereo-preserving Canonical Tautomer`) + OpenBabel deterministic rule-based SMARTS/pKa (`-p 7.4`; `226/408` FDA drugs carry nonzero physiological charge).
- **Boltzmann Conformer Ensemble:** Seeded `ETKDGv3` + `MMFF94s` in implicit water dielectric ($\varepsilon = 78.4$) + `0.5 Å` heavy-atom RMSD pruning + Boltzmann weights at `298.15 K` (`3 kcal/mol` window; `mean = 7.44` distinct conformers kept).
- **Four Analytically $E(3)$-Invariant Blocks (`70D`, $p \ll n$):**
  - **D1 (`24D`):** Exact Waasmaier–Kirfel (1995) Debye electron-density power spectrum $P_\rho(k) = \sum_{ij} f_i(k) f_j(k) \operatorname{sinc}(k r_{ij}) / (\sum_i f_i(0))^2$ across `24` log-spaced $k \in [0.3, 6.0]\text{ \AA}^{-1}$.
  - **D2 (`28D`):** Electrostatic charge structure factor $S_q(k) = \sum_{ij} q_i q_j \operatorname{sinc}(k r_{ij}) / \sum_i q_i^2$, formal $Q_{\text{tot}}$, $q_{\text{rms}}$, $q_{\text{span}}$, and physiological Debye-screened self-energy ($\kappa^{-1} = 7.85\text{ \AA}$).
  - **D3 (`10D`):** Murray–Politzer GIPF surface ESP on an **$O_h$-aligned 302-point Lebedev SAS** (Bondi vdW + `1.4 Å` probe), yielding exact `~2e-15` rotational invariance!
  - **D4 (`8D`):** Center-of-mass dipole, normalized traceless quadrupole eigenvalues, dimensionless electron-weighted 3D shape anisotropy, and intensive molar refractivity.
- **Zero-NN Manifold Construction:** All 16 arms pass through the identical Zero-NN inductive Nematic Lohe (`γ = 10`, $D = 64$) solver from `zero_nn` (Paper A), with strictly train-fold-only `TrainOnlySizeResidualizer` against $S = [\text{MW}, n_{\text{heavy}}, n_{\text{atoms}}, R_g, \text{SASA}, n_{\text{rot}}]$.

---

## 3. Summary of Verified Results & Honest Caveats

- **7/7 CI Physics Gates (`T1–T7`):** Exact `~1e-15` $E(3)$ + permutation invariance across all blocks, exact analytic identities (`≤5.8e-7`), monotone halogen ordering (`CH₃F < CH₃Cl < CH₃Br < CH₃I`), `80×/269×` protonation contrast, `ICC = 0.987` conformer stability, held-out size-null `R² ≤ 0.00`, and `0.0` bitwise determinism.
- **Tier B Quantum DFT (`PySCF B3LYP/def2-SVP ddCOSMO`, 12 classes):** `mean SAS ESP r = 0.9788`, `mean S_q(k) r = 0.9255`, cross-molecule `Vs_mean r = 1.0000`, surface polarity $\Pi$ `r = 0.9776`.
- **Honest Limitations in `R3D v0`:**
  1. Standalone `R3D_full` (`36.3%` ATC, `+0.166` Qwen cos) trails rich 4,263-bit `2D_E7c` (`43.1%`, `+0.218`), though `R3D_D1D2` (`36.8%`, `+0.179`) edges out `2D_E7c` (`35.0%`, `+0.176`) on `BiomedBERT` and beats `2D_ECFP4_svd64` (`24.8%`) by `+12.0 pp`.
  2. Raw squared ESP variances (`sigma2_pos/neg` in `D3`) span 4 orders of magnitude across neutral vs. polycationic drugs, slightly diluting `R3D_full` relative to `R3D_D1D2` in an unweighted RBF kernel.
  3. 2-point radial spectra $P_\rho(k), S_q(k)$ are rotation-averaged projections that compress away 3-body angular phases and chirality.

---

## 4. Planned `R3D v1` Scale-Up (Before Final Preprint Submission)

1. **Independent Claude Opus Adversarial Audit of `R3D v0`.**
2. **Lift from 2-Point Shadow to Complete 3D Invariants (`R3D v1`):** `log1p`-scaled ESP variances, **$SO(3)$ 3-point spherical-harmonic bispectrum**, and signed **$SE(3)$ chirality (`D5`)**.
3. **Embodied Structural Realism Causal Control:** Evaluate `R3D` at physiological **`pH 7.4`** vs. **`pH 1.0`** vs. **vacuum neutral** to directly test whether language tracks *specifically* biological body-pH electrostatics.
4. **Scale Cohort (`408 → 1,000+` ChEMBL FDA Drugs) + Live 5-LLM `E7c-3D` Causal Steering:** Pre-registered GPU confirmation comparing `2D + R3D v1` vs. `2D` vs. `GEOM_ABLATED` on high-power `NOVEL_SCAF` (`n ≥ 100`) and `STEMFREE_v2` (`n ≥ 100`) subsets.
