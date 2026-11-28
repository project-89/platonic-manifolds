---
doc_id: preregistration-r3d-v1-001
version: 1.0.1
date_locked: 2026-11-27
status: FROZEN_BEFORE_V1_RUNS
author: Michael Sharpe
audit_basis: OPUS_ADVERSARIAL_AUDIT_R3D_v0_2026-11-27.md
data_attribution: Data from the ChEMBL Database (https://chembl.gitbook.io/chembl-interface-documentation/about)
---

# Pre-Registration: `R3D v1` — Clean-Room Zero-NN $E(3)/SE(3)$-Invariant 3D Molecular Resonance, Causal Physiological Electrostatics, and Live 5-LLM Steering

> **Governance Contract (`Opus G0`):** This document is hash-committed BEFORE executing any `R3D v1` cohort spectrum computation, benchmark evaluation, Tier B v2 DFT run, or live 5-LLM GPU steering run. All headline claims in `FINDINGS_R3D_v1.md` will be generated programmatically from raw result JSONs and MUST report **every** confirmatory contrast below (PASS or FAIL). Any contrast outside the registered Holm family is explicitly labelled **exploratory**.

---

## 1. Frozen Physics Engine & Verification Preconditions

All runs require **9/9 PASS** on `verify_r3d_v1_gates.py` (`results_r3d_v1_gates_T1_T9.json`) on the exact frozen SHA-256 of `r3d_v1_physics.py`, `protonation_engine_v1.py`, and `waasmaier_kirfel_1995.json`:

1. **Zero-NN Literature-pKa SMARTS Protonation (`protonation_engine_v1.py`):** No RDKit `TautomerEnumerator().Canonicalize()` prior to ionization; 65/65 (100%) exact dominant charge states at `pH 7.4` AND `pH 1.0` (including all 19 Opus P1-1 flagged drugs); zero silent fallbacks; per-atom `rules_fired` provenance log.
2. **Explicit Stereochemistry (`P1-12`):** 0 unassigned centers → declared stereoisomer; 1 unassigned center (racemate) → exact 50/50 mirror average (`D5b == 0.0` identically); ≥2 unassigned non-bridgehead carbon centers → deterministic balanced mirror enumeration (up to 4 isomers).
3. **Uniform Conformer Protocol (`P1-11`):** Identical `ETKDGv3` (`useSmallRingTorsions=True, useMacrocycleTorsions=True, maxIterations=120, timeout=15`) + `MMFF94s(eps=78.4)` across all molecules (uniform `n_confs = 24`, `max_kept = 8`, `rmsd_prune = 0.5 Å`; Boltzmann `298.15 K`, `3 kcal/mol` window); logs `eff_n_confs = 1 / sum(w_c^2)` and `embed_path`.
4. **Six Clean Physical Blocks + Separate Charge-State Block:**
   - `D1` (`24D`): Physical arithmetic ensemble Debye IAM power spectrum $\log(\sum_c w_c P_{\rho,c}(k))$ with exact free-atom H 1s form factor.
   - `D2` (`25D`): Pure spatial electrostatics — ensemble $S_q(k)$ (`24D`) + MMFF-consistent screened intramolecular pair energy (`1-2`/`1-3` excluded, `1-4` scaled `0.75`, `/ 78.4`).
   - `C_charge` (`5D`, **separate**): `[Q_tot, n_pos_formal, n_neg_formal, q_rms, q_span]`.
   - `D3` (`14D`): Monopole-subtracted (`8D`) + variance-stabilized total (`6D`) molecular surface ESP on a $C^\infty$ Grant–Pickup Gaussian promolecule surface (`Bondi vdW + 0.35 Å`, smooth lab-frame Lebedev `deg = 41`, finite-Gaussian valence Coulomb `σ = 0.45 Å`, smooth $L^4$ extremal envelopes; `≤ 2.5e-4` rotation variation across 64 random rotations on `Fluoxetine`, `CHCl3`, `Adamantane`, `Methenamine`, `Benzene`).
   - `D4` (`7D`): Pure 3D COM dipole, dipole/$R_g$, normalized traceless quadrupole eigenvalues, electron-weighted 3D shape (`mr_per_heavy` **removed**).
   - `D5a` (`36D`): Exact $O(3)$-invariant 3-channel soft-charge Debye cross-spectra ($P_{++}, P_{--}, P_{+-}$) + spherical-harmonic angular power spectra ($\ell = 1..4$).
   - `D5b` (`8D`): Exact 4-body $SE(3)$-invariant, parity-odd signed chirality (`D5b(-x) = -D5b(x)` to `≤ 1e-12`; `0` on achiral/meso/racemates to `≤ 1e-12`).
5. **Pure 2D-Only Size Nuisance Vector (`P1-8`):** `S_2D = [MW, n_heavy, n_atoms, n_rings]` (never includes 3D `R_g`, `SASA`, or `n_rot`); Ridge-stabilized `TrainOnly2DSizeResidualizer(ridge_alpha=1e-2, include_log=True)` fit strictly inside each training fold.

---

## 2. Frozen `N ≈ 1,045` FDA Drug Cohort & Non-Chaining Cluster Split

- **Source:** All `3,475` ChEMBL `max_phase=4` approved small-molecule drugs (`chembl_drugs_p0..p3.json`).
- **Deterministic Inclusion Criteria (every exclusion logged):**
  1. Single-word alphabetic `pref_name` (`4 ≤ len ≤ 22`), valid canonical SMILES, non-empty WHO ATC classifications.
  2. Exclude `N01AH` opioid anesthetics (opioid/anesthetic class ambiguity).
  3. Unambiguous single pharmacological class membership across the **`24` clean WHO ATC classes having `≥ 15` eligible drugs** (`antineoplastic`, `antibiotic`, `antiviral`, `antidepressant`, `cardiac-agent`, `antihistamine`, `antipsychotic`, `sedative`, `anticonvulsant`, `anti-inflammatory`, `antidiabetic`, `steroid-hormone`, `antifungal`, `anticoagulant`, `diuretic`, `antiprotozoal`, `immunosuppressant`, `anesthetic`, `corticosteroid`, `antiparkinson`, `beta-blocker`, `antihypertensive-ras`, `lipid-lowering`, `opioid`, `muscle-relaxant`, `anxiolytic`, `acid-suppressant` — exact threshold `≥ 15` drugs/class locked before seeing any labels/results!).
  4. `4 ≤ n_heavy ≤ 50` (clean small-molecule domain `MW ≤ ~750 Da`, guaranteeing 100% uniform conformer protocol with zero giant-macrocycle timeout branching), elements `⊆ {H, C, N, O, F, P, S, Cl, Br, I}`, valid MMFF94s parameters.
- **Non-Chaining Strict Novel-Scaffold Clusters (`P1-9`):**
  Connected components linking any pair sharing:
  - identical `InChIKey-14` connectivity block, OR
  - identical **multi-ring Bemis–Murcko scaffold** (`n_rings ≥ 2`), OR
  - `ECFP4 Tanimoto ≥ 0.40`.
  *(Explicitly avoids generic monocyclic `C1CCCCC1` chaining, keeping `max_cluster_frac < 0.08` across `~475` independent clusters!)*
  Hard `assert` per fold: `0` shared `InChIKey-14`, `0` shared multi-ring Bemis–Murcko scaffolds, and `max test→train ECFP4 < 0.40` for **100%** of held-out drugs.
- **Repeated Grouped CV (`G4`):** **`20` independent repeats** of 5-fold `StratifiedGroupKFold` (`seeds 100..119`, shuffling cluster order per repeat AND using a distinct Nematic Lohe seed `42 + 17*r` per repeat!). Also report cluster-size histogram, per-fold class balance, and leave-largest-cluster-out sensitivity.

---

## 3. Primary Endpoint & ONE Unified Confirmatory Holm–Bonferroni Family (`α = 0.05`, `m = 10`)

- **Primary Endpoint:** **Balanced Accuracy (Macro-Recall)** of Zero-NN kNN-10 on cluster-held-out drugs, averaged across the `20` repeated 5-fold splits.
- **Inference:** Two-level cluster-paired bootstrap (`10,000` cluster resamples across the `20`-repeat cluster-level score matrix) + exact sign-flip cluster permutation test (one-sided directional tests in the pre-registered direction, `α = 0.05` after unified Holm–Bonferroni correction across ALL `m = 10` confirmatory hypotheses!).

| ID | Confirmatory Hypothesis | Contrast (A > B) | Endpoint | Kill Rule (if Holm $p \ge 0.05$ or 95% CI $\le 0$) |
|---|---|---|---|---|
| **H1** | Beyond 2D Size + Charge State (`P1-2`) | `R3D_v1_plusQ` > `SIZE_CHARGE_NULL` | Primary Balanced Acc (20×5 CV) | Drop "beyond size+charge" claim |
| **H2a** | 3D Euclidean > Bond-Length Graph (`P0-1`) | `R3D_D1D2_2dresid` > `GEOM_v2a_2dresid` | Primary Balanced Acc (20×5 CV) | Drop Euclidean-vs-bondlen claim |
| **H2b** | True ≥1-4 3D Folding > Exact 1-2/1-3 (`P0-1`) | `R3D_D1D2_2dresid` > `GEOM_v2b_2dresid` | Primary Balanced Acc (20×5 CV) | Drop "≥1-4 through-space folding" claim |
| **H2c** | 3D Conformers > 2D DG Bounds Midpoint (`P0-1`) | `R3D_D1D2_2dresid` > `GEOM_v2c_2dresid` | Primary Balanced Acc (20×5 CV) | Drop "beyond 2D bounds" claim |
| **H3** | Spatial Charge Placement Matters (`G3`) | `R3D_v1_O3` > `CHARGE_SHUFFLED` | Primary Balanced Acc (20×5 CV) | Drop "charge placement" claim |
| **H4** | Causal Physiological pH vs Vacuum Neutral (`G3`) | `R3D_v1_pH74` > `R3D_v1_neutral` | Primary Balanced Acc (20×5 CV) | Drop causal pH 7.4 vs neutral claim |
| **H5** | Causal Physiological pH 7.4 vs Gastric pH 1.0 (`G3`) | `R3D_v1_pH74` > `R3D_v1_pH10` | Primary Balanced Acc (20×5 CV) | Drop blood-vs-gastric pH specificity claim |
| **H6** | Non-Redundant Lift Beyond 2D & Best Placebo (`P0-2`) | `2D_E7c + R3D_v1_full` > `BEST_PLACEBO ∈ {2D+f3, 2D+GEOM_v2b, 2D+SIZE_CHARGE, 2D+RAND}` | Primary Balanced Acc (20×5 CV) | Drop "non-redundant 3D lift beyond 2D" claim |
| **H7** | Language Geometry Beyond Class Prior (`P1-6`) | `R3D_v1_full` Procrustes cosine > `WITHIN_CLASS_PERM_NULL` (1,000 perms) on `BiomedBERT` & `Qwen2.5-1.5B` (mean) | Out-of-fold Procrustes Cosine | Conclude class-level alignment only |
| **H8** | Live 5-LLM `E7c-3D` Causal Steering (`G6`) | `2D + R3D_v1` > best control (`2D_only`, `2D + GEOM_v2b`, `SIZE_CHARGE`, `within-class shuffled`, `random`, `sham`) in `≥ 4/5` 7B–9B LLMs with matching sign | Full-Sequence Class Log-Odds Δ (held-out clusters + `STEMFREE_v2`) | Report live 3D steering delta as null/inconclusive |

### Mandatory Pipeline Sanity & Secondary Diagnostics (Non-Confirmatory unless in Table Above)
- **Debiased (Unbiased-HSIC) CKA (`P1-7`):** Must yield `RANDOM_NULL CKA ≈ 0.00` (within `±0.02`).
- **Pipeline Sanity (`G3`):** Label-permuted arm ≈ chance (`1 / n_classes`); pipeline-flag-only arm (`embed_path`, `n_confs`, `eff_n_confs`) ≈ chance; raw-kernel kNN without Lohe & Nyström variant reported alongside Nematic Lohe.
- **Chiral Enantiomer Audit (`D5b`):** Evaluate all exact stereoisomer pairs (`ik14` twins) in the cohort to verify `D5b` separation vs `D1–D4` invariance.
- **Leave-Largest-Cluster-Out Sensitivity (`G4`):** Recompute primary endpoint dropping the single largest cluster (`max_cluster_frac ≈ 6.5%`).

---

## 4. Tier B v2 Quantum DFT Cross-Validation Acceptance Criteria (`G5`)

- **Sample:** Stratified random sample of **`36` FDA drugs** (`3` per class across `12` diverse classes, explicitly including **neutrals, cations, anions, zwitterions, and fluorinated drugs**; NOT smallest-per-class!).
- **Method:** `PySCF B3LYP/def2-SVP` (`def2-SVPD` diffuse basis for **all anions** `Q < 0`) + `ddCOSMO(water)` on the **exact production `R3D v1` `deg = 41` Gaussian surface**.
- **Fixes Applied:** COM-shifted dipoles (`mol.set_common_orig(com_bohr)`), ESP-fitted CHELPG charges, monopole-subtracted ion ESP correlation, and direct validation of `D1` against the exact DFT electron density's orientation-averaged form factor!
- **Pre-Registered Acceptance Thresholds:**
  - Neutral-only surface ESP `r ≥ 0.95`
  - Monopole-subtracted ion surface ESP `r ≥ 0.90`
  - Neutral-only COM dipole `r ≥ 0.90` and `MAE ≤ 0.80 D`
  - Exact DFT-density vs IAM `D1` `r ≥ 0.99` for $k \ge 1\text{ \AA}^{-1}$
  - `Vs_mean` correlation explicitly **dropped** as validation evidence.
