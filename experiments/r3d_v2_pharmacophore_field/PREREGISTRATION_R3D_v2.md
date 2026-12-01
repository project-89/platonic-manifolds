---
doc_id: preregistration-r3d-v2-001
version: 2.0.0
date_locked: 2026-11-28
status: FROZEN_BEFORE_V2_RUNS
author: Michael Sharpe
audit_basis: OPUS_ADVERSARIAL_AUDIT_R3D_v1_1_2026-11-27.md & OPUS_ADVERSARIAL_AUDIT_H8_v1_1_2026-11-28.md
formal_lean_companion: Foundation/Rung2_Matter_3D/MolecularFieldGeometry.lean
data_attribution: Data from the ChEMBL Database (https://chembl.gitbook.io/chembl-interface-documentation/about)
---

# Pre-Registration: `R3D v2` — Localized 3D Gaussian Molecular Field Overlap, Typed 3D Pharmacophore Geometry, Persistent Homology, Schur-Product Fusion & Calibrated 5-LLM Steering

> **Governance Contract:** This document is hash-locked BEFORE computing any `R3D v2` descriptors, 3D field overlap matrices, `20 × 5` CV benchmarks, or live 5-LLM steering runs. Every confirmatory hypothesis below (`m = 8`, unified Holm–Bonferroni family, `α = 0.05`) will be reported verbatim (PASS or FAIL) via programmatic consolidation from raw result JSONs. All contrasts outside the `m = 8` confirmatory family are explicitly labelled **exploratory**. All archived `R3D v0`, `R3D v1.0`, and `R3D v1.1` scripts and JSONs remain untouched.

---

## 1. Motivation & Mathematical Foundation (Paired with Lean 4 `MolecularFieldGeometry.lean`)

`R3D v1.1` (`N = 1,011` deduplicated FDA drugs, `20` distinct `5`-fold splits) established that:
1. Global isotropic 2-point Debye electron-density averages (`D1_only = 0.0854`) discard localized chemical receptor-recognition motifs (`SIZE_2D_NULL = 0.0717`, `2D_E7c_graph = 0.2392`),
2. Equal-weight `50/50` additive kernel fusion (`0.5 K_2D + 0.5 K_3D`) blurred sharp 2D Tanimoto neighborhoods and failed both offline (`H6`, `0.2278` vs. `0.2392`) and live in 5 LLMs (`H8 v1.1`, `Δ = -0.0131`, `p = 0.534`),
3. Low spectral rank (`D = 64` offline; `D = 96` live ceiling) truncated discriminative modes across `27` classes and `469` clusters (`rawknn = 0.2057` beat `D = 64` Lohe `0.1948`; live validation curves were still rising at `D = 96`),
4. Broad WHO ATC-2 labels mix unrelated protein targets while uncalibrated raw argmax collapsed `10/27` classes to `0%` recall into 4 sink classes.

`R3D v2` introduces **four pure-physics / pure-geometry zero-NN upgrades**, mathematically backed by Lean 4 theorems in `Foundation/Rung2_Matter_3D/MolecularFieldGeometry.lean`:

1. **`K_ROCS_ESP_Color` (Exact Analytical 3D Gaussian Shape + ESP + Typed Pharmacophore Color Overlap Kernel):**
   Directly implements the exact 3D Gaussian product identity (`gaussian_product_factorization_R3`): for molecules aligned in their mass-weighted proper principal-axes inertial frames across the 4 proper $SO(3)$ involution flips $D_r \in \{\text{diag}(+1,+1,+1), \text{diag}(+1,-1,-1), \text{diag}(-1,+1,-1), \text{diag}(-1,-1,+1)\}$ ($\det D_r = +1$, $D_r^2 = I$, guaranteeing exact symmetry $K(A,B) = K(B,A)$):
   - `K_ROCS_Shape`: Grant–Pickup vdW Gaussian heavy-atom volume Tanimoto $T_{\text{shape}} \in [0, 1]$ ($\alpha_i = 2.41798793 / r_{\text{vdW},i}^2$).
   - `K_ROCS_ESP`: Gaussian-smoothed MMFF94s charge field Hodgkin index mapped to $[0, 1]$ via $(1 + S_{\text{ESP}}) / 2$ ($\gamma = 0.50\text{ \AA}^{-2}$, all atoms incl. polar H).
   - `K_ROCS_Color`: Typed 6-family (`Donor, Acceptor, PosIonizable, NegIonizable, Aromatic, Hydrophobe` via RDKit `BaseFeatures.fdef`) Gaussian pharmacophore Tanimoto ($\sigma_c = 1.4\text{ \AA}$), weighting aromatic–aromatic overlaps by $\frac{1}{2}(1 + (\hat{n}_i \cdot D_r \hat{n}_j)^2)$.
   - `K_ROCS_Combo`: Joint single-pose optimum $r^* = \arg\max_r (0.30\,T_{\text{shape}}(r) + 0.30\,\tilde{S}_{\text{ESP}}(r) + 0.40\,T_{\text{color}}(r))$.
2. **`P3D_3D` (Exact $SE(3)$-Invariant Typed 3D 2-Point + 3-Point Pharmacophore Triangles + Aromatic $\pi$-Orientation Spectra) + Exact Matched 2D Topological Control (`P3D_2D_topo`):**
   - `P2_3D` (`210D`): Smooth Gaussian distance spectra (`10` pocket bins `[2.0..14.0] Å`, $\sigma = 0.75\text{ \AA}$) across all `21` unordered pharmacophore type pairs.
   - `P3_3D` (`448D`): All `56` unordered typed pharmacophore triplets × `8` canonical 3D triangle-scale bins (`(S,S,S)..(L,L,L)` with smooth soft assignment around `4.5 Å` and `8.5 Å`).
   - `P_aro_3D` (`18D`): 3D aromatic pair distances weighted by parallel $|\hat{n}_i \cdot \hat{n}_j|$ vs. T-shaped $1 - |\hat{n}_i \cdot \hat{n}_j|$ orientation.
   - **Similarity Kernel:** Exact Mercer **Ruzicka (continuous Tanimoto)** kernel $K_{\text{Ruz}}(u, v) = \frac{\sum \min(u_d, v_d)}{\sum \max(u_d, v_d)} \in [0, 1]$.
   - **Pre-Emptive Unconfounded Control (`P3D_2D_topo`):** Identical pharmacophore atom types, identical `210D + 448D` binning, identical Ruzicka kernel—replacing ONLY 3D Euclidean distances with 2D shortest-path bond-length distances! Any lift of `P3D_3D` over `P3D_2D_topo` isolates pure 3D through-space folding beyond 2D pharmacophore atom typing.
3. **`TDA_3D` (Typed 3D Persistent Homology via `ripser`) + `USRCAT_ES_3D` (`60D` USRCAT + `15D` 4D Electroshape Moments):**
   - Exact Vietoris–Rips `H_0` and `H_1` persistence statistics + Betti curves (`[1.5..9.0] Å`) on three 3D subclouds: (a) all heavy atoms, (b) polar/ionizable atoms, (c) hydrophobic/aromatic atoms (`72D`).
   - `USRCAT` (`60D`) + exact 4D Electroshape distance moments (`15D`, 4th coordinate $5.0\,q_i$).
4. **Pure-3D `R3D_v2_full` Kernel & Lean-4-Certified Schur-Product Conical Fusion (`FUSE_SCHUR_2D_x_R3D_v2`):**
   - Fixed a priori `R3D_v2_full` pure-3D kernel (zero test tuning):
     $$K_{\text{R3D-v2}} = 0.30\,K_{\text{ROCS-Combo}} + 0.30\,K_{\text{P3D-Ruzicka}} + 0.15\,K_{\text{TDA-USRCAT}} + 0.25\,K_{\text{R3D-v1-plusQ}}$$
   - **Schur-Product Conical Fusion (`posSemidef_hadamard_schur` & `schur_neighborhood_sharpening`):**
     $$K_{\text{fuse}}(w_a, w_s) = (1 - w_a - w_s)\,K_{\text{2D}} + w_a\,K_{\text{3D}} + w_s\,(K_{\text{2D}} \odot K_{\text{3D}})$$
     with `(w_a, w_s)` tuned **strictly via inner 3-fold cluster-disjoint CV inside each training fold** over the frozen 8-point grid `{(0.0,0.25), (0.0,0.50), (0.0,0.75), (0.15,0.35), (0.25,0.25), (0.25,0.50), (0.35,0.15), (0.50,0.00)}`. The **EXACT SAME** inner-CV grid tuning is applied to every fusion placebo (`FUSE_SCHUR_2D_x_RAND`, `FUSE_SCHUR_2D_x_SIZE_CHARGE`, `FUSE_SCHUR_2D_x_GEOM_v2b`, `FUSE_SCHUR_2D_x_P3D_2D_topo`)!

---

## 2. Three Frozen Strict Novel-Scaffold Benchmark Tiers (Zero Shared `ik14` / Multi-Ring BM / `ECFP4 ≥ 0.40`)

All three tiers reuse the exact deduplicated `R3D v1.1` cohort (`N = 1,011`, `469` non-chaining clusters, `max OOF ECFP4 < 0.40`), exact `r3d_v1_1_best_conformers.json` pH 7.4 geometries, and `20` genuinely distinct `5`-fold `StratifiedGroupKFold(shuffle=True, random_state=100+r)` partitions:
1. **Tier 1 — WHO ATC-2 (`N = 1,011`, `27` classes, `chance = 0.0370`):** Exact apples-to-apples comparison vs. `R3D v1.1` (`0.1948` / `0.2057`) and `2D_E7c_graph` (`0.2392`).
2. **Tier 2 — WHO ATC-3 Mechanism Level (`N = 709`, `29` unambiguous single-ATC3 classes with `≥ 10` drugs/class, `chance = 0.0345`).**
3. **Tier 3 — ChEMBL Single-Protein-Target Bioisosteres (`N = 352`, `20` unambiguous single-`target_chembl_id` classes with `molecular_mechanism == 1`, `"Unknown"` excluded, `≥ 8` drugs/target, `chance = 0.0500`).**

---

## 3. Mandatory CI Verification Preconditions (`verify_r3d_v2_gates.py`, `8/8` ALL PASS Required)

- `V2-T1`: Exact 3D Gaussian product identity error `< 1e-13` (numerical 3D quadrature vs. closed-form overlap on random Gaussian pairs).
- `V2-T2`: Exact $SO(3)$ rotation & translation invariance of `K_ROCS_Shape`, `K_ROCS_ESP`, `K_ROCS_Color`, `K_ROCS_Combo`, `P3D_3D`, `TDA_3D`, and `USRCAT_ES_3D` on non-degenerate chiral drugs (`max diff < 1e-5` on FP32 MPS, `< 1e-11` on FP64 CPU) AND exact diagonal `= 1.0` & symmetry `|K - K^T| < 1e-6`.
- `V2-T3`: Exact chiral sensitivity vs. 2-point invariance check on L- vs. D-alanine (`K_ROCS_Shape(L, L) = 1.0 > K_ROCS_Shape(L, D)` under proper `SO(3)` flips, while `P2_3D(L) == P2_3D(D)` to `< 1e-12`).
- `V2-T4`: Exact PSD verification (`min eig ≥ -1e-10`) of `K_P3D_Ruzicka` and Schur-product conical fusion `K_fuse` on PSD inputs.
- `V2-T5`: Exact `P3D_3D` vs. `P3D_2D_topo` control verification: identical atom-type counts (`0` discrepancy) while 3D conformer folding shifts inter-feature distances on flexible drugs (`max |d_3D - d_topo| > 1.0 Å`).
- `V2-T6`: Bitwise determinism across repeated runs (`diff == 0.0`).
- `V2-T7`: Production inductive isolation (`D = 192`, `k = 25`): mutating a single held-out test molecule changes training/other-test embeddings by `0.0`.
- `V2-T8`: Exact `1,011/1,011` atom-order verification between RDKit pH 7.4 `Mol` and `r3d_v1_1_best_conformers.json` coordinates & charges.

---

## 4. ONE Unified Confirmatory Holm–Bonferroni Family (`α = 0.05`, `m = 8`)

Primary offline endpoint = **Balanced Accuracy (Macro-Recall)** across `20` distinct `5`-fold splits (two-level cluster-paired bootstrap + `10,000`-draw sign-flip cluster permutation test, one-sided directional). PASS requires `p_holm8 < 0.05`, `Δ > 0`, and `95%` CI lower bound `> 0`.

| ID | Confirmatory Hypothesis | Contrast (A > B) | Tier / Endpoint | Kill Rule |
|---|---|---|---|---|
| **V2-H1** | Localized 3D Field Upgrade over `R3D v1.1` | `R3D_v2_full (rawknn)` > `R3D_v1_plusQ (rawknn)` | Tier 1 ATC-2 (`N=1,011`, `20×5` CV) | Drop "v2 beats v1.1" claim |
| **V2-H2** | Pure 3D `R3D v2` Beyond Size + Charge | `R3D_v2_full (rawknn)` > `SIZE_CHARGE_NULL (rawknn)` | Tier 1 ATC-2 (`N=1,011`, `20×5` CV) | Drop "beyond size+charge" claim |
| **V2-H3** | True 3D Pharmacophore Geometry > Matched 2D Topo | `P3D_3D (Ruzicka)` > `P3D_2D_topo (Ruzicka)` | Tier 1 ATC-2 (`N=1,011`, `20×5` CV) | Drop "3D pharmacophore folding" claim |
| **V2-H4** | Schur-Product 2D⊙3D Fusion Lift (ATC-2) | `FUSE_SCHUR_2D_x_R3D_v2` > `best(2D_E7c, matched nested placebos)` | Tier 1 ATC-2 (`N=1,011`, `20×5` CV) | Drop "ATC-2 fusion lift" claim |
| **V2-H5** | Schur-Product 2D⊙3D Fusion Lift (ATC-3 Mechanisms) | `FUSE_SCHUR_2D_x_R3D_v2` > `best(2D_E7c, matched nested placebos)` | Tier 2 ATC-3 (`N=709`, `29` cls, `20×5` CV) | Drop "ATC-3 fusion lift" claim |
| **V2-H6** | Schur-Product 2D⊙3D Fusion Lift (Single-Target Bioisosteres) | `FUSE_SCHUR_2D_x_R3D_v2` > `best(2D_E7c, matched nested placebos)` | Tier 3 ChEMBL Targets (`N=352`, `20` targets, `20×5` CV) | Drop "target fusion lift" claim |
| **V2-H7** | High-Rank Spectral Recovery (`D = 192` vs. `D = 64`) | `R3D_v2_full (Lohe D=192)` > `R3D_v2_full (Lohe D=64)` | Tier 1 ATC-2 (`N=1,011`, `20×5` CV) | Drop "rank bottleneck" claim |
| **V2-H8** | Live 5-LLM Calibrated Steering Beyond On-Manifold Cross-Class Donor-Permutation Null | `Z_FUSE_SCHUR_2D_x_R3D_v2` > `DONOR_CROSS_CLASS_PERM_NULL` (`5/5` pos, `≥4/5` Holm-sig, two-way donor×base cluster CI `> 0`) | Live 5-LLM Null-Calibrated PMI Log-Odds (`D* ≤ 256`, natural verbalizers) | Report calibrated steering as not supported |

*(Secondary live 5-LLM contrasts—including `Z_FUSE_SCHUR_2D_x_R3D_v2` vs. `Z_2D_only`, `Z_R3D_v2_full` vs. `Z_SIZE_CHARGE_NULL`, `Z_R3D_v2_full` vs. `Z_R3D_v1_plusQ`, and ATC-3 mechanism-level sub-class readout—will be reported transparently with Holm adjustment over the secondary battery and two-way donor×base cluster CIs.)*
