---
doc_id: preregistration-r3d-v3-001
version: 3.0.0
date_locked: 2026-11-28
status: FROZEN_BEFORE_V3_RUNS
author: Michael Sharpe
audit_basis: OPUS_ADVERSARIAL_AUDIT_R3D_v2_2026-11-28.md & FABLE_VERIFICATION_AUDIT_R3D_v2_1_2026-11-28.md
formal_lean_companion: Foundation/Rung2_Matter_3D/DarbouxEnsembleGeometry.lean
data_attribution: Data from the ChEMBL Database (https://chembl.gitbook.io/chembl-interface-documentation/about)
---

# Pre-Registration: `R3D v3` — Exact $SE(3)$-Invariant Darboux-Frame 3D Molecular Field Convolution, Boltzmann Conformer Ensembles, Parameter-Free Schur Fusion & ChEMBL Single-Protein Bioisostere Benchmark

> **Governance Contract:** This document is hash-locked BEFORE generating any `R3D v3` Boltzmann conformer ensembles, Darboux-frame 3D field overlap matrices, descriptors, or `20 × 5` CV splits. Every confirmatory hypothesis below (`m = 7`, unified Holm–Bonferroni family, `α = 0.05`, exact frequentist 1-sided donor-cluster sign-flip permutation `p` + cluster-paired bootstrap 95% CIs) will be reported verbatim (PASS or FAIL) via programmatic consolidation from raw JSON artifacts. Every contrast outside `V3-H1 .. V3-H7` is explicitly labelled **exploratory** with Holm adjustment over the exploratory battery. All prior `R3D v0`, `v1.0`, `v1.1`, `v2`, and `H8` scripts, JSONs, and audits remain untouched on disk.

---

## 1. Scientific Diagnosis from `R3D v2` & Pure-Physics Upgrades

`R3D v2` (audited to 0 P0 / 0 P1 across Claude Opus 5.5 and Claude Fable 5.2) pinpointed three exact physical and experimental bottlenecks preventing 3D molecular fields from beating matched 2D topological pharmacophores:
1. **Inertial-Axis Superposition Failure (`K_ROCS_Combo = 14.67%`):** Aligning molecules by global center-of-mass inertial axes aligns pendant/solubilizing groups instead of the receptor-binding pharmacophore core, and taking the element-wise max over 4 flips breaks Mercer PSD (`min_eig = -0.462`).
2. **Single-Conformer Vacuum Noise (`P3D_3D_matched = 19.91%` vs. `P3D_2D_topo = 21.19%`):** Evaluating 3D pharmacophore triangles on a single vacuum-minimized conformer injects torsional noise on flexible drugs, while Euclidean-calibrated binning also handicapped longer 2D bond-path lengths.
3. **Underpowered Single-Target Cohort (`N = 352`, `117` clusters in `v2` Tier 3):** Intersecting ChEMBL mechanisms only with the 27-class ATC-2 set discarded ~75% of single-protein drugs; meanwhile, exploratory **parameter-free pure Schur fusion (`K_2D ⊙ K_3D`)** and **harmonized `diag = 0` Diffusion Nyström (`D = 192`)** emerged as the top estimators across every tier (`31.54%` ATC-2, `29.82%` ATC-3, `27.11%` / `35.69%` STEMFREE single targets).

`R3D v3` solves all three analytically (zero neural networks, paired with Lean 4 `Foundation/Rung2_Matter_3D/DarbouxEnsembleGeometry.lean`):

1. **Boltzmann Multi-Conformer Ensembles (`K ≤ 8` Conformers at `T = 310 K`, Aqueous `MMFF94s(ε = 78.4)`):**
   - Every molecule is protonated at pH 7.4 via `protonation_engine_v1_1` with `v1.1` enolate charge symmetrization, embedded with `16` uniform `ETKDGv3` seeds, minimized under `MMFF94s(ε = 78.4)`, heavy-atom RMSD-pruned at `0.75 Å`, retaining up to `K = 8` distinct conformers within `ΔE ≤ 5.0 kcal/mol`, weighted by physiological Boltzmann weights $w_c \propto \exp(-(E_c - E_0) / (k_B \cdot 310\text{ K}))$ ($\sum_c w_c = 1$).
2. **Boltzmann Ensemble Pharmacophore Spectra (`P3D_3D_ens`), Accessibility Envelope (`P3D_3D_flex`), Chiral 4-Point Tetrahedra (`P3D_4pt_chiral`), & Calibrated 2D Control (`P3D_2D_topo_cal`):**
   - `P3D_3D_ens` (`658D` matched): $\bar{P}_{\text{ens}} = \sum_c w_c P_c$ over the identical 6-family RDKit `BaseFeatures` typing and `210D + 448D` smooth binning as `P3D_2D_topo`, scored by exact Mercer Ruzicka kernel.
   - `P3D_2D_topo_cal` (`658D` — toughest unconfounded 2D control!): identical 2D shortest-path bond-length graph matrix multiplied by the strictly train-fold-fit scalar contraction factor $\hat{\alpha}_{\text{tr}} = \mathrm{median}(d_{\text{3D}} / d_{\text{2D}})$ over training pharmacophore pairs, eliminating any Euclidean-binning disadvantage against 2D!
   - `P3D_3D_flex` (`210D`): Ensemble-maximum accessible pair-distance envelope $\max_c P_{2,c}$ (`Ruzicka` kernel), capturing whether a flexible ligand can fold into a binding pocket's required 3D geometry.
   - `P3D_4pt_chiral` (`24D`): Boltzmann-weighted $SE(3)$-invariant, $O(3)$-parity-odd signed tetrahedral volume spectra over typed 4-point pharmacophore quartets (exact zero on achiral & mirror-averaged single-center racemates).
3. **Exact $SE(3)$-Invariant Local Darboux-Frame 3D Molecular Field Superposition (`K_Darboux_Field_PSD` & `K_Darboux_Field_Max`):**
   - For each molecule's top `≤ 2` Boltzmann conformers (renormalized weights $\tilde{w}_c$), extract up to `M_tri = 8` non-collinear typed 3-point anchor triangles $(a_0, a_1, a_2)$ ordered strictly by $SE(3)$- and atom-permutation-invariant priority (polar/ionizable/aromatic count, sorted type triple, triangle area), emitting all type-preserving vertex permutations (`1`, `2`, or `6`, weighted by `1/n_perms`) so the local frame multiset is strictly $C^\infty$, $SE(3)$-invariant, and atom-order-invariant.
   - Construct the exact right-handed orthonormal **Darboux / Gram–Schmidt frame** $F(a_0, a_1, a_2) = [e_1, e_2, e_1 \times e_2] \in SO(3)$ centered at triangle centroid $\bar{a}$, and transform all heavy atoms (vdW Shape), all atoms + charges (ESP, $\gamma = 0.50\text{ \AA}^{-2}$), and typed pharmacophore centers + aromatic plane normals (Color, $\sigma_c = 1.40\text{ \AA}$) into canonical $SE(3)$-invariant local coordinates $\tilde{x}^{(m)} = F_m^\top(x - \bar{a}_m)$.
   - **`K_Darboux_Field_PSD` (Strictly Lean-4-Certified Mercer PSD, Scale-Free!):** Exact Haussler $R$-convolution kernel computed separately on each strictly PSD channel $\chi \in \{\text{shape}, \text{esp}, \text{color}\}$ by summing over ALL same-type triangle pairs $(m, n)$ across molecules $(A, B)$ plus a `w_inert = 0.25` equal-weight 4-flip inertial convolution bucket (`tau = -1`, ensuring strict positivity `S_χ(A, A) > 0` even for tiny molecules with `< 3` pharmacophores):
     $$S_\chi(A, B) = \sum_{m \in \mathcal{M}(A)} \sum_{n \in \mathcal{M}(B)} \tilde{w}_m \tilde{w}_n \, \mathbf{1}[\tau_m = \tau_n] \, K_{\text{edge}}(e_m, e_n) \, I_\chi(\tilde{C}_m, \tilde{C}_n)$$
     with $\sigma_e = 1.20\text{ \AA}$. Each channel is independently cosine-normalized $K_\chi^{\text{cos}}(A, B) = S_\chi(A, B) / \sqrt{S_\chi(A, A) S_\chi(B, B)}$ (strictly PSD, unit diagonal), with signed ESP mapped to $[0, 1]$ via $\tilde{K}_{\text{esp}} = \frac{1}{2}(1 + K_{\text{esp}}^{\text{cos}})$ (preserving strict PSD since $\mathbf{1}\mathbf{1}^\top \succeq 0$), yielding the scale-free strictly PSD combination:
     $$K_{\text{Darboux-PSD}} = 0.25\,K_{\text{shape}}^{\text{cos}} + 0.30\,\tilde{K}_{\text{esp}} + 0.45\,K_{\text{color}}^{\text{cos}} \in [0, 1]$$
   - **`K_Darboux_Field_Max` (Best-Pose Local Triangle Superposition):** Symmetric maximum over all compatible same-type triangle alignments ($\max |e_m - e_n| \le 2.0\text{ \AA}$, plus 4 proper inertial flips fallback) of the joint single-pose score $0.25\,T_{\text{shape}} + 0.30\,\tilde{S}_{\text{ESP}} + 0.45\,T_{\text{color}}$.
4. **Pure-3D `R3D_v3` Kernels & Pre-Registered Parameter-Free Pure Schur Fusion (`K_2D ⊙ K_3D`) + Harmonized `diag = 0` Diffusion Nyström (`D = 192`):**
   - Fixed a priori pure-3D kernels (zero test tuning):
     - `R3D_v3_strict_PSD`: $0.35\,K_{\text{Darboux-PSD}} + 0.35\,K_{\text{P3D-ens}} + 0.10\,K_{\text{P3D-flex-chiral}} + 0.20\,K_{\text{R3D-v1-plusQ}}$ *(100% Lean-4-certified strictly PSD on unit diagonals!)*
     - `R3D_v3_full`: $0.25\,K_{\text{Darboux-PSD}} + 0.20\,K_{\text{Darboux-Max}} + 0.25\,K_{\text{P3D-ens}} + 0.10\,K_{\text{P3D-flex-chiral}} + 0.20\,K_{\text{R3D-v1-plusQ}}$ *(note: on Cohort B where `R3D_v1_plusQ` is computed freshly by the exact same `r3d_v1_1_physics` engine or replaced cleanly if needed — we will compute exact `r3d_v1_1_physics` spectra on ALL `597` Cohort B drugs too so Cohort A and Cohort B have 100% identical feature definitions!)*
   - **Pre-Registered Parameter-Free Pure Schur Fusion (zero hyperparameters!):** $K_{\text{PURE-SCHUR}} = K_{\text{2D}} \odot K_{\text{3D}}$, evaluated against identical pure-Schur placebos (`2D ⊙ P3D_2D_topo_cal`, `2D ⊙ P3D_2D_topo`, `2D ⊙ SIZE_CHARGE`, `2D ⊙ RAND` with fresh `X_RAND` drawn independently on every repeat!).
   - **Harmonized `diag = 0.0` Spectral Embedding:** Every spectral arm (`2D`, `3D`, `FUSE`) strictly zeroes its train diagonal (`diag = 0.0`) before `build_sym_loo_blocks(knn_k=25)`, comparing regularized Diffusion Nyström (`D = 192`, `t = 0.5`) vs. Nematic Lohe (`D = 192`, `γ = 10.0`).

---

## 2. Two Frozen Strict Novel-Scaffold Benchmark Cohorts (`20 × 5` Distinct Splits)

1. **Cohort A — Canonical FDA Multi-Tier Cohort (`N = 1,011`, `469` clusters, `max OOF ECFP4 = 0.3980`):**
   - Exact apples-to-apples continuity with `R3D v1.1` & `R3D v2`: Tier A1 ATC-2 (`N = 1,011`, `27` classes), Tier A2 ATC-3 (`N = 709`, `29` classes), Tier A3 FDA Targets (`N = 352`, `20` targets).
2. **Cohort B — Expanded ChEMBL `SINGLE PROTEIN` Bioisostere Cohort (`cache/r3d_v3_single_protein_cohort.json`):**
   - `N = 597` deduplicated small-molecule drugs across `28` verified `SINGLE PROTEIN` targets (`molecular_mechanism == 1`, `target_type == "SINGLE PROTEIN"`, `≥ 12` drugs and `≥ 5` scaffold clusters per target), `287` non-chaining clusters, `max cross-cluster ECFP4 = 0.3951 < 0.40`, chance = `3.57%`, verified `20/20` distinct `5`-fold partitions with all `28/28` targets present in every train and test fold.

---

## 3. Mandatory CI Verification Preconditions (`verify_r3d_v3_gates.py`, `8/8` ALL PASS Required)

- `V3-T1`: Darboux frame $SO(3)$ orthonormality (`‖FᵀF - I‖ < 1e-13`, `|det F - 1| < 1e-13`), $SE(3)$ local-coordinate invariance (`< 1e-12`), and improper $O(3)$ mirror parity flip (`coord 0,1` err `< 1e-12`, `coord 2` sign flip `< 1e-12`).
- `V3-T2`: Raw pre-symmetrization symmetry (`< 1e-12`), raw unit self-overlap (`< 1e-12`), strict $SE(3)$ invariance (`< 1e-11` FP64), and MPS vs. FP64 error (`< 1e-5`) of `K_Darboux_Field_PSD` and `K_Darboux_Field_Max`.
- `V3-T3`: L- vs. D-alanine chiral separation on BOTH `K_Darboux_Field_PSD` (`K(L,L) = 1.0 > K(L,D)`) and `P3D_4pt_chiral` (`cos = -1.0`), while 2-point `P2` diff `== 0.0`.
- `V3-T4`: **Real Cohort-Wide Production PSD Gate** on BOTH Cohort A (`1,011 × 1,011`) and Cohort B (`597 × 597`): `K_Darboux_Field_PSD`, `K_P3D_3D_ens`, `K_R3D_v3_strict_PSD`, and `K_2D ⊙ K_R3D_v3_strict_PSD` ALL satisfy `min_eig ≥ -1e-9` (with `K_Darboux_Field_Max` `min_eig` also reported transparently).
- `V3-T5`: Measured atom-type count identity (`max_type_count_diff == 0`), exact `max |d_3D - d_topo| > 1.0 Å`, Boltzmann weights summing to `1.0`, and non-zero multi-conformer flexibility spread on flexible drugs.
- `V3-T6`: Bitwise determinism (`0.0`) across repeated calls of descriptors AND MPS Darboux kernels.
- `V3-T7`: Strictly harmonized `diag = 0` inductive isolation (`D = 192, k = 25`: `tr_drift = 0.0`, `other_test_drift = 0.0`).
- `V3-T8`: Explicit 11-element whitelist (`0` unknown elements across all `1,011 + 597` molecules), covalent bond geometry (`[0.70, 2.60] Å`), and exact MMFF94s+enolate charge conservation (`< 1e-4`).

---

## 4. ONE Unified Confirmatory Holm–Bonferroni Family (`α = 0.05`, `m = 7`)

Primary endpoint = **Balanced Accuracy (Macro-Recall)** across `20` genuinely distinct `5`-fold `StratifiedGroupKFold` splits (`max OOF ECFP4 < 0.40` asserted on ALL `20/20` repeats!). Inference uses exact frequentist 1-sided donor-cluster sign-flip permutation `p` (`10,000` draws, separate RNG stream from bootstrap) + two-level cluster-paired bootstrap 95% CI. PASS requires `Δ > 0`, 95% CI lower bound `> 0`, and `p_holm7 < 0.05`.

| ID | Confirmatory Hypothesis | Contrast (A > B) | Cohort / Tier | Kill Rule |
|---|---|---|---|---|
| **V3-H1** | Local Darboux Alignment > Inertial 4-Flip ROCS | `K_Darboux_Field_Max (rawknn)` > `K_ROCS_Combo_v2 (rawknn)` | Cohort A Tier 1 ATC-2 (`N=1,011`) | Drop "Darboux beats inertial ROCS" claim |
| **V3-H2** | Boltzmann Ensemble > Single Vacuum Conformer | `P3D_3D_ens_matched (658D)` > `P3D_3D_v2_matched (658D)` | Cohort A Tier 1 ATC-2 (`N=1,011`) | Drop "Boltzmann ensemble beats single conformer" claim |
| **V3-H3** | Boltzmann 3D Pharmacophores > Calibrated Matched 2D Topo | `P3D_3D_ens_matched (658D)` > `best(P3D_2D_topo, P3D_2D_topo_cal)` | Cohort B `SINGLE PROTEIN` (`N=597`, `28` tgts) | Drop "3D pharmacophores beat matched 2D on targets" claim |
| **V3-H4** | `R3D v3` Pure-3D Upgrade over `R3D v2` | `R3D_v3_full (rawknn)` > `R3D_v2_full (rawknn)` | Cohort A Tier 1 ATC-2 (`N=1,011`) | Drop "v3 pure-3D beats v2" claim |
| **V3-H5** | Pre-Registered Pure Schur `2D ⊙ 3D` > `2D_E7c` (Targets) | `FUSE_PURE_SCHUR_2D_x_R3D_v3 (rawknn)` > `2D_E7c (rawknn)` | Cohort B `SINGLE PROTEIN` (`N=597`, `28` tgts) | Drop "pure Schur fusion beats 2D on single targets" claim |
| **V3-H6** | Pre-Registered Pure Schur `2D ⊙ 3D` > Best Matched 2D Placebo (Targets) | `FUSE_PURE_SCHUR_2D_x_R3D_v3 (rawknn)` > `best(2D_E7c, pure-Schur placebos incl. P3D_2D_topo_cal)` | Cohort B `SINGLE PROTEIN` (`N=597`, `28` tgts) | Drop "3D adds beyond matched 2D pharmacophore fusion" claim |
| **V3-H7** | Harmonized `diag=0` Diffusion Nyström > Nematic Lohe (Targets) | `FUSE_PURE_SCHUR_2D_x_R3D_v3 (Nyström D=192, diag=0)` > `FUSE_PURE_SCHUR_2D_x_R3D_v3 (Lohe D=192, γ=10, diag=0)` | Cohort B `SINGLE PROTEIN` (`N=597`, `28` tgts) | Drop "Nyström beats Lohe on single targets" claim |
