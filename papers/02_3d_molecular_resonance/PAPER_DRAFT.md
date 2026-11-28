---
doc_id: paper-zero-nn-3d-molecular-resonance-001
version: 1.1.0
last_updated: 2026-11-27
status: opus_audited_v1_1_scoped_to_supported_and_negative_findings
author: Michael Sharpe
affiliation: Project 89 / Green Loom Association
canonical_repo: project-89/platonic-manifolds
companion_paper: 01_zero_nn_platonic_manifold
---

# Do $E(3)$-Invariant 3D Electron-Density and Electrostatic Spectra Beat 2D Molecular Graphs on Novel Scaffolds? A Pre-Registered Zero-NN Audit Across 1,011 FDA Drugs

> **Data Attribution:** Data from the ChEMBL Database (https://chembl.gitbook.io/chembl-interface-documentation/about).
>
> **Audit & Epistemic Hygiene:** Part I (`E7c`, live 5-LLM 2D causal steering on `408` drugs / `12` classes) is `MEASURED (Opus-Audited)`. Part II (`R3D v1.1`, scaled to `N = 1,011` unique FDA drugs across `27` WHO ATC classes and `469` non-chaining chemical clusters across `20` genuinely distinct `5`-fold `StratifiedGroupKFold` partitions) is **independently audited by Claude Opus** across three progressive review cycles (`R3D v0` → `v1.0` → `v1.1`). We report **all `10/10` pre-registered confirmatory hypotheses (`4/10` PASS, `6/10` FAIL)** and **lead with the primary negative results (`H6` refutation and `H1` non-replication)** alongside the narrowly confirmed 3D-geometry and within-class language findings.

---

## Abstract

A natural biophysical hypothesis is that because biological receptors recognize 3D electron clouds and aqueous electrostatic potentials rather than 2D bond graphs, analytically $E(3)$-invariant 3D molecular field spectra—constructed with **zero neural networks, zero text, and zero biological labels**—should outperform or add non-redundant signal beyond 2D molecular fingerprints on strictly novel scaffolds (`max OOF ECFP4 = 0.398`, `0` shared `InChIKey-14`, `0` shared multi-ring Bemis–Murcko scaffolds). We test this hypothesis rigorously on `N = 1,011` deduplicated ChEMBL FDA-approved small-molecule drugs spanning `27` WHO ATC pharmacological classes (`469` non-chaining clusters, `max_cluster_frac = 0.0544`, `354` INN stem-free drugs) across `20` genuinely distinct `5`-fold `StratifiedGroupKFold` partitions (`100` folds total; primary endpoint = Balanced Accuracy, chance = `0.0370`) under a single unified `m = 10` Holm–Bonferroni family (`α = 0.05`), paired with quantum DFT cross-validation (`N = 36` drugs, `RI-JK B3LYP/def2-SVP` with diffuse `def2-SVPD` for anions + `ddCOSMO(water)`) and live 5-LLM steering (`Llama-3.1-8B`, `Qwen2.5-7B`, `Gemma-2-9B`, `Mistral-7B`, `Falcon3-7B`).

**Primary Negative Findings (Refuting Overbroad 3D Claims):**
1. **Equal-Weight 2D+3D Fusion Fails (`H6` — FAIL, `p_holm10 = 0.925`):** Fusing our 3D spectral kernel `50/50` with the 2D graph kernel (`2D_E7c_graph`, Balanced Acc `0.2392 ± 0.0085`) yields `0.2278 ± 0.0073`—statistically indistinguishable from fusing `2D` with `64D` Gaussian noise (`PLACEBO_2D_plus_RAND = 0.2234 ± 0.0082`, `Δ = +0.44 pp`, `p = 0.412`) and `-1.15 pp` below `2D_E7c_graph` alone (`p = 0.747`). Our preliminary `v0` (`N = 408`, single split) fusion lift does **not** replicate at scale.
2. **Beyond Size + Charge Fails Multi-Split Replication (`H1` — FAIL, `p_holm10 = 0.0635`):** While `R3D_v1_plusQ` (`0.1949 ± 0.0102`) exceeds the `9D` `SIZE_CHARGE_NULL` (`0.1417 ± 0.0077`) by `+5.33 pp` (95% CI `[+0.65, +10.04] pp`, raw `p = 0.0127`), it does **not** survive the unified `m = 10` Holm threshold once split variance across `20` distinct partitions is properly accounted for (and residualizing `R3D` on size+charge drops it to `0.1355`, below `SIZE_CHARGE_NULL`).
3. **Charge Placement (`H3`), Physiological pH (`H4`, `H5`), Nematic Lohe, and Live 5-LLM 3D Steering (`H8`) Do Not Confirm:** `H3` (`+3.86 pp`, raw `p = 0.0095`, MC `SE ≈ 0.001`, `p_holm10 = 0.0570`) and `H4` (pH 7.4 vs. neutral `+3.71 pp`, raw `p = 0.0194`, `p_holm10 = 0.0776`) point in the predicted direction but fail Holm correction; pH 7.4 vs. pH 1.0 (`H5`, `+1.42 pp`, `p = 0.309`) is null. Raw-kernel kNN (`0.2057 ± 0.0077`) outperforms both Nematic Lohe (`0.1948 ± 0.0098`) and Nyström (`0.1924 ± 0.0094`). Live single-token 5-LLM steering (`H8`) is **inconclusive** because the positive control (`ORACLE_CLASS_CENTROID`) barely moved over `SHAM_ZERO` (`+0.053` nats, Balanced Acc `0.0170` vs. `0.0157`).

**Confirmed Scoped Findings (`4 / 10` Unified `m = 10` Holm PASS):**
1. **Residualized 3D vs. 2D-Distance Geometry (`C1` = `H2a`, `H2b`, `H2c` — reported as one unified finding):** After strictly train-fold linear 2D-size residualization (`S_2D = [MW, n_heavy, n_atoms, n_rings]`), 3D conformer-ensemble Debye density+electrostatic spectra (`R3D_D1D2_2dresid = 0.1352 ± 0.0076`) outperform the identical equations evaluated on three 2D-derivable distance matrices: bond-length shortest-path graphs (`GEOM_v2a_2dresid = 0.1101`, `Δ = +2.51 pp`, `p_holm10 = 0.0196`), exact 3D `1-2`/`1-3` + topological `≥1-4` distances (`GEOM_v2b_2dresid = 0.1074`, `Δ = +2.78 pp`, `p_holm10 = 0.0184`), and RDKit 2D distance-geometry bounds midpoints (`GEOM_v2c_2dresid = 0.1096`, `Δ = +2.55 pp`, `p_holm10 = 0.0108`). Crucially, this gain holds **only** after linear 2D-size residualization (unresidualized exploratory gains are `+1.3 / +1.7 / +1.8 pp`, `p = 0.109 / 0.020 / 0.038`), and absolute accuracy (`0.1352`) remains well below `2D_E7c_graph` (`0.2392`).
2. **Item-Level Language Alignment Beyond Class Prior (`C2` = `H7` — PASS, `p_holm10 = 0.0100`):** Out-of-fold rigid orthogonal Procrustes ($R \in O(32)$) alignment of `R3D_v1_full` to `BiomedBERT` (bare drug names) and `Qwen2.5-1.5B` (bare prompt) exceeds a 1,000-permutation within-class within-fold null (`0.1140` vs. `0.0807`, `Δ = +0.0332`, cluster-bootstrap 95% CI `[+0.0267, +0.0413]`, `p = 0.0010`). Diagnostic controls show this item-level signal is **not 3D-unique**: `SIZE_CHARGE_NULL` achieves `+0.0299` (`p = 0.0010`) and `2D_E7c_graph` achieves `+0.0499` (`p = 0.0010`), with debiased HSIC CKA level between `R3D_v1_full` (`0.120` BioB / `0.198` Qwen) and `SIZE_CHARGE_NULL` (`0.119` / `0.189`).
3. **Analytical Invariances & Quantum DFT Fidelity (`4/5` Tier B v2.1 Gates):** All `O(3)` blocks (`D1`, `D2`, `D4`, `D5a`) satisfy rotation/translation/permutation invariance to `≤ 1e-13` (`D3` smooth Gaussian surface variation `1.16e-4`). On `36` single-conformer drugs capped at `n_atoms ≤ 42` (`max n_heavy = 25`), our analytical fields match `RI-JK B3LYP/def2-SVP(D)+ddCOSMO(water)` at true-neutral (`N = 12`, excluding zwitterion `Enoxacin`) surface ESP `r = 0.9664` (PASS), monopole-subtracted ion ESP `r = 0.9897` (PASS; monopole+dipole-subtracted `r = 0.9871`), true-neutral COM dipole `r = 0.9145` (PASS), and IAM vs. DFT-density `D1` `r = 0.9987` for $k \ge 1.0\text{ \AA}^{-1}$ (PASS; adaptive Lebedev capped at `deg = 77`), while failing the pre-registered `≤ 0.80 D` true-neutral dipole MAE threshold (`0.9572 D`, driven by push-pull nitrofuran and sulfonamide polarization).

Together with Part I (`E7c`: `34.68%` vs. `2.03%` live 5-LLM 2D steering on `408` drugs), these results establish an honest empirical boundary for zero-NN molecular physics representations: analytical 3D Debye/electrostatic invariants faithfully approximate quantum DFT fields and retain measurable conformational signal beyond 2D distance matrices after size residualization, but equal-weight 3D spectral kernels do not yet match or improve upon rich 2D topological fingerprints (`ECFP4/6 + MACCS + RDKit15`) on novel-scaffold pharmacology.

---

## 1. Context: Part I (`E7c` 2D Steering) vs. Part II (`R3D v1.1` 3D Physics Audit)

In companion Paper A (`01_zero_nn_platonic_manifold`), we showed that zero-NN Nematic Lohe and Nyström manifolds built from non-neural domain kernels align rigidly across modalities via orthogonal Procrustes $R \in O(d)$. In **Part I (`E7c`, Opus-audited)** on `408` FDA drugs (`12` WHO ATC classes, InChIKey-14 grouped splits), a pure 2D chemical bond-graph manifold (`0.45 T4 + 0.25 T6 + 0.20 MACCS + 0.10 RBF_RDKit15`) causally steered `5` live 7B–9B LLMs at **`34.68%` vs. `2.03%`** same-domain null (`+32.66 pp`, CI `[+25.82, +39.24]`, `p ≤ 0.0002`, `4/5` LLMs `p < 0.0006`; `Z_mol_nystrom_t05 = 34.43%`; `Z_NULL_haar = 4.05%` vs. `4.05%`). However, on strictly novel scaffolds (`n = 17`) and stem-free drugs (`n = 18`), `E7c` was underpowered (`H-E7c.2` inconclusive).

**Part II (`R3D`)** asked whether replacing 2D bond graphs with first-principles 3D electron-density and aqueous electrostatic field spectra overcomes the novel-scaffold ceiling. After an initial `R3D v0` prototype (`N = 408`, single split) suggested large 3D gains, an independent Claude Opus adversarial audit (`OPUS_ADVERSARIAL_AUDIT_R3D_v0_2026-11-27.md`) identified critical confounders (fixed `1.45 Å` bond hops, missing 50/50 placebo fusions, `obabel`/tautomer protonation errors, missing charge-state null, non-unified p-value families, and single-split variance). We therefore pre-registered **`R3D v1`** (`PREREGISTRATION_R3D_v1.md`, SHA-256 `bcdca9989bd96517...`), scaled to `N = 1,011` drugs / `27` classes / `469` non-chaining clusters, and—following a second Opus audit (`OPUS_ADVERSARIAL_AUDIT_R3D_v1_2026-11-27.md`) that caught a critical `StratifiedGroupKFold(shuffle=False)` repeated-split bug (`N-P0-1`)—executed **`R3D v1.1`** across `20` genuinely distinct `5`-fold partitions.

---

## 2. Clean-Room `R3D v1.1` Representation & Verification (`9/9` CI Gates)

- **Cohort & Strict Novel-Scaffold Clustering (`N = 1,011`, `27` Classes, `469` Clusters):** Filtered from all `3,475` ChEMBL `max_phase = 4` small molecules (`4 ≤ n_heavy ≤ 50`, `MMFF94s`-valid, unambiguous single WHO ATC class with `≥ 15` drugs, unified largest-heavy-atom fragment chooser, exact `ik27` deduplication removing `Barbexaclone` and `Dimenhydrinate`). Connected components link any pair sharing `InChIKey-14`, multi-ring Bemis–Murcko scaffold (`n_rings ≥ 2`), or `ECFP4 ≥ 0.40`, yielding `469` clusters (`max_cluster_frac = 0.0544`, `max OOF ECFP4 = 0.3980`, median `0.2778`, `STEMFREE_v3 = 354`).
- **Analytical Physics Blocks (`114D` `R3D_v1_full` + separate `5D` `C_charge`):**
  - `D1` (`24D`): Ensemble Waasmaier–Kirfel Debye IAM power spectrum $\log(\sum_c w_c P_{\rho,c}(k))$ with exact free-atom H 1s form factor across `24` log-spaced $k \in [0.3, 6.0]\text{ \AA}^{-1}$.
  - `D2` (`25D`): Ensemble charge structure factor $S_q(k)$ (`24D`) + MMFF-consistent screened intramolecular pair energy (`1-2`/`1-3` excluded, `1-4` scaled `0.75`, `/ 78.4`).
  - `C_charge` (`5D`, separate nuisance block): `[Q_tot, n_pos_formal, n_neg_formal, q_rms, q_span]`.
  - `D3` (`14D`): Monopole-subtracted (`8D`) + variance-stabilized total (`6D`) molecular surface ESP on a $C^\infty$ Grant–Pickup Gaussian promolecule surface (`Bondi vdW + 0.35 Å`, lab-frame Lebedev `deg = 41`, finite-Gaussian valence Coulomb `σ = 0.45 Å`, smooth $L^4$ envelopes).
  - `D4` (`7D`): Pure 3D COM dipole, dipole/$R_g$, traceless quadrupole eigenvalues, electron-weighted 3D shape (`2D` `mr_per_heavy` removed).
  - `D5a` (`36D`): Exact $O(3)$-invariant 3-channel soft-charge Debye cross-spectra ($P_{++}, P_{--}, P_{+-}$) + spherical-harmonic angular spectra ($\ell = 1..4$).
  - `D5b` (`8D`): Exact 4-body $SE(3)$-invariant parity-odd signed chirality (exact on fixed geometries, single-center racemates, achiral & InChIKey-`meso` molecules; **known limitation:** `23` multi-center racemates embed mirror pairs independently so `D5b` does not cancel to zero, e.g., `Labetalol ||D5b|| = 0.258`, and `T5` stability is `r = 0.863/0.873`; we make no cohort-wide chirality claim).
- **9/9 CI Gates (`verify_r3d_v1_1_gates.py`):** `T1` (`D1_log = 7.99e-15`, `D2 = 6.66e-15`, `D4 = 9.59e-14`, `D5a = 5.77e-15`, `D5b = 6.17e-15`, `D3` max rel var `1.16e-4`), `T2` (`0.0` free H, `2.22e-16` diatomic), `T3` (monotone halogen `CH3F < CH3Cl < CH3Br < CH3I`), `T4` (`73/73` in-sample literature-pKa panel; full-cohort OpenBabel 3.1.0 raw agreement `856/1,011 = 84.67%`, adjudicated `~98.8%` with `12` disclosed engine errors and unaudited pH 1.0), `T5` (`O(3) ≥ 0.9997`, `D5b = 0.863/0.873`), `T6` (2D size residualizer `0.9857 → 0.2593`), `T7` (`0.0` bitwise determinism), `T8` (`0.0 / 0.0` production `k=25, D=64` inductive isolation), `T9` (`0.0` on benzene/aspirin/diphenhydramine/`meso`-tartaric/racemic bupivacaine, `0.2194` on protonated `Levobupivacaine`, `-1.000` on L- vs. D-alanine).

---

## 3. Unified `m = 10` Confirmatory Results (`20` Distinct `5`-Fold Splits)

All confirmatory tests use two-level cluster-paired inference (`10,000` cluster×repeat bootstraps + `10,000`-draw Monte Carlo sign-flip permutation test) under ONE unified `m = 10` Holm–Bonferroni family (`α = 0.05`; PASS requires `p_holm10 < 0.05`, `Δ > 0`, and 95% CI lower bound `> 0`):

| ID | Pre-Registered Contrast | Mean A | Mean B | Δ | 95% CI | Raw 1-Sided p | Holm p (m=10) | Verdict |
|---|---|---:|---:|---:|---|---:|---:|---|
| `H1` | `R3D_v1_plusQ` > `SIZE_CHARGE_NULL` | `0.1949` | `0.1417` | `+0.0533` | `[+0.0065, +0.1004]` | `0.0127` | `0.0635` | **FAIL** |
| `H2a` | `R3D_D1D2_2dresid` > `GEOM_v2a_2dresid` (bond-len) | `0.1352` | `0.1101` | `+0.0251` | `[+0.0072, +0.0429]` | `0.0028` | `0.0196` | **PASS** |
| `H2b` | `R3D_D1D2_2dresid` > `GEOM_v2b_2dresid` (exact 1-2/1-3) | `0.1352` | `0.1074` | `+0.0278` | `[+0.0087, +0.0461]` | `0.0023` | `0.0184` | **PASS** |
| `H2c` | `R3D_D1D2_2dresid` > `GEOM_v2c_2dresid` (2D DG bounds) | `0.1352` | `0.1096` | `+0.0255` | `[+0.0086, +0.0437]` | `0.0012` | `0.0108` | **PASS** |
| `H3` | `R3D_v1_O3` > `CHARGE_SHUFFLED` | `0.1881` | `0.1494` | `+0.0386` | `[+0.0065, +0.0681]` | `0.0095` | `0.0570` | **FAIL** |
| `H4` | `R3D_v1_full` (pH 7.4) > `R3D_v1_neutral_full` | `0.1948` | `0.1577` | `+0.0371` | `[+0.0029, +0.0728]` | `0.0194` | `0.0776` | **FAIL** |
| `H5` | `R3D_v1_full` (pH 7.4) > `R3D_v1_pH10_full` | `0.1948` | `0.1806` | `+0.0142` | `[-0.0202, +0.0565]` | `0.3085` | `0.9254` | **FAIL** |
| `H6` | `COMB_2D_plus_R3D_v1` > `PLACEBO_2D_plus_RAND` | `0.2278` | `0.2234` | `+0.0044` | `[-0.0319, +0.0391]` | `0.4124` | `0.9254` | **FAIL** |
| `H7` | `R3D_v1_full` Procrustes > 1,000-perm within-class null | `0.1140` | `0.0807` | `+0.0332` | `[+0.0267, +0.0413]` | `0.0010` | `0.0100` | **PASS** |
| `H8` | Live 5-LLM `COMB_2D+R3D` > `Z_R3D_within_class_shuf` | `-2.2319` | `-2.2282` | `-0.0038` | `[-0.0166, +0.0080]` | `0.7169` | `0.9254` | **FAIL (INC.)** |

### Key Diagnostic Context (Preventing Misinterpretation)
1. **Why `H6` and `H1` matter most:** `2D_E7c_graph` achieves `0.2392 ± 0.0085` (`STEMFREE = 0.2163`, re-trained cluster-dropped CV = `0.2244`), outperforming `COMB_2D_plus_R3D_v1` (`0.2278 ± 0.0073`) and `R3D_v1_plusQ` (`0.1949 ± 0.0102`). Between `v1.0` (single partition) and `v1.1` (`20` distinct partitions), `H1` flipped from PASS (`p_holm10 = 0.026`) to FAIL (`0.0635`), while `H2a` flipped from FAIL (`0.087`) to PASS (`0.0196`)—underscoring why repeated grouped splits and effect-size CIs must anchor conclusions.
2. **Residualization dependence of `H2a/b/c` (`C1`):** Linear 2D-size residualization reduces `R3D_D1D2` by `1.7 pp` (`0.1523 → 0.1352`) while reducing the 2D distance controls by `2.4–2.9 pp` (`0.1392 → 0.1101`, `0.1357 → 0.1074`, `0.1339 → 0.1096`). Unresidualized exploratory contrasts are `+1.31 / +1.66 / +1.84 pp` (`p = 0.109 / 0.020 / 0.038`). We cannot rule out non-linear size cues surviving linear residualization, and `H2c` (RDKit 2D DG bounds midpoints) is the cleanest comparator since `GEOM_v2b` (`0.1074`) scores slightly below `GEOM_v2a` (`0.1101`).
3. **Non-3D-uniqueness of `H7` (`C2`):** While `R3D_v1_full` beats its within-class permutation null (`+0.0332`, `p = 0.0010`), `SIZE_CHARGE_NULL` (`+0.0299`, `p = 0.0010`, debiased CKA `0.119/0.189` vs. `R3D` `0.120/0.198`) and `2D_E7c_graph` (`+0.0499`, `p = 0.0010`, CKA `0.157/0.257`) beat theirs equally or more strongly. `RANDOM_NULL` debiased CKA is exact zero (`-0.0011` BioB / `-0.0027` Qwen).
4. **Solver & pipeline ablations:** Raw-kernel kNN (`R3D_v1_full_rawknn = 0.2057 ± 0.0077`) outperforms Nematic Lohe (`0.1948 ± 0.0098`) and Nyström (`0.1924 ± 0.0094`): the spectral embedding does not improve kNN accuracy over the raw RBF kernel. `PIPELINE_FLAGS_NULL` (`0.0460 ± 0.0033`) sits slightly above `RANDOM_NULL` (`0.0362 ± 0.0040`, `p = 0.0336`, CI `[-0.0008, +0.0213]`), reflecting residual flexibility/fallback-path variation (`22/1,011` non-standard embeddings).
5. **Live 5-LLM steering (`H8` — inconclusive):** On the archived `v1.0` A100 evaluation (`189` held-out pairs, `5` ungated 7B–9B LLMs), single-token late-prompt overwriting had an oracle ceiling of only `+0.053` nats (`Bal Acc = 0.0170` vs. `0.0157` sham), hook self-injection error reached `0.05–0.12` nats max, `Z_NORM_MATCHED_RANDOM` beat sham by `+0.019` nats, and `Z_COMB_2D_plus_R3D` (`-2.2319`) did not beat `Z_R3D_within_class_shuf` (`-2.2282`).

---

## 4. Tier B v2.1 Quantum DFT Cross-Validation (`4/5` Gates, `N = 36`, `n_atoms ≤ 42`)

Evaluated on `36` stratified random drugs (`12` true neutrals, `1` true zwitterion `Enoxacin`, `23` ions including `7` anions with diffuse `def2-SVPD`, `5` fluorinated; single lowest-energy conformer; explicitly capped at `n_atoms ≤ 42`, `max n_heavy = 25`) using `RI-JK B3LYP/def2-SVP(D) + ddCOSMO(water)` and exact `int1e_grids` ESP on the production `deg = 41` smooth surface:

| Metric | Observed | Pre-Reg Threshold | Verdict |
|---|---:|---:|---|
| True-neutral surface ESP `r` (`N = 12`, excl. zwitterion) | `0.9664` | `≥ 0.95` | **PASS** |
| Ion monopole-subtracted surface ESP `r` (`N = 23`) | `0.9897` | `≥ 0.90` | **PASS** |
| Ion monopole+dipole-subtracted surface ESP `r` (`N = 23`) | `0.9871` | diagnostic | — |
| True-neutral COM dipole `r` (`N = 12`, excl. `Enoxacin`) | `0.9145` | `≥ 0.90` | **PASS** |
| True-neutral COM dipole MAE (`N = 12`, excl. `Enoxacin`) | `0.9572 D` | `≤ 0.80 D` | **FAIL** |
| Exact DFT-density vs. IAM `D1` `r` ($k \ge 1.0\text{ \AA}^{-1}$, adaptive Lebedev `≤ deg 77`) | `0.9987` (rel err `6.01%`) | `≥ 0.99` | **PASS** |
| MMFF94s vs. production-surface smoothed-Coulomb ESP-fit $S_q(k)$ `r` | `0.9732` | diagnostic | — |

The `0.9572 D` true-neutral dipole MAE miss reflects fixed-charge MMFF94s under-polarizing conjugated push-pull and sulfonamide systems (`Nitrofurantoin` `1.10 vs. 4.49 D`, `Trichlormethiazide` `8.80 vs. 11.61 D`). Adaptive Lebedev quadrature capped at `deg = 77` (`2,030` directions) falls below the formal $2kR+8$ bandlimit on the top `2–4` high-$k$ points for the largest molecules, so residual `1.3–9.5%` relative errors combine finite angular quadrature with independent-atom-model bonding distortion.

---

## 5. Full Reproducibility & Disclosed Limitations

All code, pre-registration locks, raw JSONs, full 155-drug OpenBabel adjudication, and all three independent Claude Opus adversarial audits (`v0`, `v1.0`, `v1.1`) are archived verbatim under `experiments/r3d_v1_molecular_resonance/` (`FINDINGS_R3D_v1_1.md` lists every deviation, known protonation/enolate/`D5b` bug, and on-disk SHA-256 lock). Future work wishing to unlock genuine 3D bioisosteric lift over 2D fingerprints must move beyond global isotropic 2-point radial averages and unweighted kernel fusion toward localized 3D pharmacophore/field-alignment kernels and verified multi-token steering interventions.
