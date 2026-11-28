# R3D v1.1 Master Auto-Generated Findings Report (Opus v1.1 Minor-Revisions Remediated)

- **Data Attribution:** Data from the ChEMBL Database (https://chembl.gitbook.io/chembl-interface-documentation/about).
- **Pre-Registration SHA-256:** `bcdca9989bd965170e2d20d81abef15f03cab7e8f880eabe5126fedc93207700`
- **On-Disk Code & Artifact Locks (Verified by Assert):** `r3d_v1_1_physics=cc72770ac29de7f2`, `protonation_v1_1=c5e6ebd084c1ba07`, `cohort_v1_1=5dd16c202cb9d2df`, `bench_v1_1=29a2210f09a7ce1b`; imported helper locks: `r3d_v1_physics=e383ed69995a0263`, `bench_r3d_v1=31e163141735e192`, `build_e6_v4_manifolds=03c20853610f6dd8` (`scikit-learn 1.9.1`, `rdkit 2025.09.1`, `Open Babel 3.1.0 -- May  8 2020 -- 15:48:11`).
- **CI Verification Gates (`T1–T9`):** **9/9 PASS** (note: `T5` `D5b` threshold `0.80` was introduced in `v1.1` post-prereg; `T9` zero cases verify branching logic via exact achiral/meso/single-center-racemate zeroing; multi-center racemates remain non-zero, disclosed in §2).
- **Cohort:** `N = 1011` unique deduplicated FDA small-molecule drugs across `27` WHO ATC classes (chance Balanced Acc = `0.0370`), `469` non-chaining clusters (`max_cluster_frac = 0.0544`, `top-10 = [55, 49, 47, 38, 24, 22, 22, 19, 19, 15]`, `max OOF ECFP4 = 0.398`, median `0.2778`), `STEMFREE_v3 = 354`.
- **Protocol (Fixes Opus N-P0-1):** **`20` genuinely distinct `5`-fold `StratifiedGroupKFold(shuffle=True)` partitions (`100` folds total, `min_classes_per_fold = 26`, `mean = 26.4`)**, primary endpoint = **Balanced Accuracy (Macro-Recall)**, unified Holm–Bonferroni family `m = 10` (`α = 0.05`; raw sign-flip p-values are `10,000`-draw Monte Carlo estimates, NOT exact enumeration; `H3` MC `SE ≈ 0.001` sits `1.2 SE` from rank-5 threshold `0.0083`).
- **Programmatic Confirmatory Scorecard:** **`4 / 10` PASS** (PASS: `H2a_3D_vs_BondLengthGraph`, `H2b_3D_vs_Exact1213`, `H2c_3D_vs_BoundsMidpoint`, `H7_Lang_WithinClassGeom`; FAIL: `H1_BeyondSizeCharge`, `H3_ChargePlacement`, `H4_pH74_vs_Neutral`, `H5_pH74_vs_pH10`, `H6_Comb_vs_BestPlacebo`, `H8_Live_5LLM_Steering`).

## 1. Complete Unified `m = 10` Confirmatory Hypothesis Table (Every Pre-Registered Contrast — PASS or FAIL)

| ID | Pre-Registered Contrast | Mean A | Mean B | Δ | 95% CI | Raw 1-Sided p | Holm p (m=10) | Verdict |
|---|---|---:|---:|---:|---|---:|---:|---|
| `H1_BeyondSizeCharge` | R3D_v1_plusQ > SIZE_CHARGE_NULL | `0.1949` | `0.1417` | `+0.0533` | `[+0.0065, +0.1004]` | `0.0127` | `0.0635` | **FAIL (NOT SUPPORTED)** |
| `H2a_3D_vs_BondLengthGraph` | R3D_D1D2_2dresid > GEOM_v2a_2dresid | `0.1352` | `0.1101` | `+0.0251` | `[+0.0072, +0.0429]` | `0.0028` | `0.0196` | **PASS** |
| `H2b_3D_vs_Exact1213` | R3D_D1D2_2dresid > GEOM_v2b_2dresid | `0.1352` | `0.1074` | `+0.0278` | `[+0.0087, +0.0461]` | `0.0023` | `0.0184` | **PASS** |
| `H2c_3D_vs_BoundsMidpoint` | R3D_D1D2_2dresid > GEOM_v2c_2dresid | `0.1352` | `0.1096` | `+0.0255` | `[+0.0086, +0.0437]` | `0.0012` | `0.0108` | **PASS** |
| `H3_ChargePlacement` | R3D_v1_O3 > CHARGE_SHUFFLED | `0.1881` | `0.1494` | `+0.0386` | `[+0.0065, +0.0681]` | `0.0095` | `0.0570` | **FAIL (NOT SUPPORTED)** |
| `H4_pH74_vs_Neutral` | R3D_v1_full (pH 7.4) > R3D_v1_neutral_full | `0.1948` | `0.1577` | `+0.0371` | `[+0.0029, +0.0728]` | `0.0194` | `0.0776` | **FAIL (NOT SUPPORTED)** |
| `H5_pH74_vs_pH10` | R3D_v1_full (pH 7.4) > R3D_v1_pH10_full | `0.1948` | `0.1806` | `+0.0142` | `[-0.0202, +0.0565]` | `0.3085` | `0.9254` | **FAIL (NOT SUPPORTED)** |
| `H6_Comb_vs_BestPlacebo` | COMB_2D_plus_R3D_v1 > PLACEBO_2D_plus_RAND (strict 4-placebo set) | `0.2278` | `0.2234` | `+0.0044` | `[-0.0319, +0.0391]` | `0.4124` | `0.9254` | **FAIL (NOT SUPPORTED)** |
| `H7_Lang_WithinClassGeom` | R3D_v1_full Procrustes cos > 1,000-perm WITHIN-CLASS null (mean BioB+Qwen, cluster-boot CI) | `0.1140` | `0.0807` | `+0.0332` | `[+0.0267, +0.0413]` | `0.0010` | `0.0100` | **PASS** |
| `H8_Live_5LLM_Steering` | COMB_2D_plus_R3D > Z_R3D_within_class_shuf (5-LLM pooled + >=4/5 Holm-sig & 5/5 pos; archived v1.0 GPU bundle — INCONCLUSIVE) | `-2.2319` | `-2.2282` | `-0.0038` | `[-0.0166, +0.0080]` | `0.7169` | `0.9254` | **FAIL (INCONCLUSIVE)** |

## 2. Complete Pre-Registration Deviations, Known Defects & Provenance Audit Trail (Opus §6.1–§6.3)

| Item | Pre-Registration (`PREREGISTRATION_R3D_v1.md`) | Exact `R3D v1.1` State & Known Caveats |
|---|---|---|
| Audit-driven re-analysis | Frozen at commit `2c98b0a41` (`v1.0`) | `R3D v1.1` is an audit-driven re-analysis of `v1.0` hypotheses after Opus caught `N-P0-1` (1 partition repeated 20×). `v1.1`'s `4/10` is frozen as the final confirmatory record (no further confirmatory re-runs). |
| Post-freeze `v1.0` edits | Frozen scripts unmodified | `3` `v1.0` scripts were modified after `2c98b0a41` (`compute_r3d_v1_cohort.py`, `validate_tier_b_v2_dft.py`, `eval_e7c_3d_gpu.py`; diff stat: `.../compute_r3d_v1_cohort.py                       |  48 ++++-- ;  .../r3d_v1_molecular_resonance/eval_e7c_3d_gpu.py  | 173 ++++++++++++++------- ;  .../validate_tier_b_v2_dft.py                      |  58 +++---- ;  3 files changed, 185 insertions(+), 94 deletions(-)`). `v1.1` imports `CLASS_MAP_V1` / `INN_STEMS_V3` from `compute_r3d_v1_cohort.py` and `fit_chelpg_esp_charges` from `validate_tier_b_v2_dft.py` (all 13 module hashes locked in unified JSON). |
| Cohort accounting (`N = 1011`) | Text stated `24` classes (listed `27`), `N ≈ 1,045`, `~475` clusters | `27` classes (`≥15`/class), `N = 1011`, `469` clusters (`max_frac = 0.0544`). Accounting vs `v1.0` (`N = 1,012`): dropped `2` exact-`ik27` salt duplicates (`Barbexaclone`→`Phenobarbital`, `Dimenhydrinate`→`Diphenhydramine`), AND **re-included `Molsidomine`** (`id=789`) after the `v1.1` morpholine rule + RDKit `Cleanup/Uncharger` converted mesoionic Molsidomine (`C9H14N4O4`) to a non-aromatic dihydro structure (`C9H16N4O4`, consistently in both 2D & 3D). Sort order prefers single-fragment parent SMILES over salt co-drugs. |
| Cache-key provenance (`per_mol_v1_1`) | Cohort script hashed in checkpoint | The `1,011` per-molecule checkpoints carry `compute_r3d_v1_1_cohort_sha256 = 012ef0fe...` (pre-edit), whereas the final script (`5dd16c20...`) removed the 7-line `v1.0` language slicing block that failed on `Molsidomine`; `r3d_v1_1_physics_sha256` (`cc72770a...`) and `protonation_engine_v1_1_sha256` (`c5e6ebd0...`) are bit-identical across gates, checkpoints, and provenance. |
| Conformer fallback chain | Stated `n_heavy <= 50` yields zero branching | `v1.1` has **`22` non-standard fallback embeddings** (`{'dg_basic_fallback': 19, 'etkdgv3_standard': 989, 'etkdgv3_random_coords': 1, 'obabel_gen3d_fallback': 2}`, down from `35` in `v1.0` because skipping protonated `[NH+]` cut failed stereo embeds). Not a uniform zero-branching protocol; `PIPELINE_FLAGS_NULL` (`0.0460`) vs `RANDOM_NULL` (`0.0362`) gives `p = 0.0336`, CI `[-0.0008, +0.0213]`. |
| Protonation & OpenBabel adjudication | `65/65` in-sample panel | `v1.1` (`73/73` in-sample incl. 8 Opus probe drugs) cross-checked against `Open Babel 3.1.0 -- May  8 2020 -- 15:48:11` across all `1,011` drugs: raw agreement `856/1011 = 84.67%`. Full adjudication of all `155` divergences (`cache/protonation_v1_1_adjudication_155.json`): `{'obabel_error_weak_base': 30, 'obabel_error_overprotonation': 33, 'obabel_error_acid_or_zwit': 53, 'obabel_error_alpha_aminoamide': 19, 'engine_error': 9, 'borderline_or_other': 1, 'obabel_error_hydrazine': 1, 'engine_error_regression': 3, 'obabel_parse_failure': 6}` (`142` OpenBabel errors/parse failures, `1` borderline triphosphate `Cangrelor`, `12` engine errors incl. `3` regressions `Reboxetine`/`Viloxazine`/`Scopolamine` from blanket morpholine rule + `9` unmapped/wrong rules). **pH 1.0 states are unaudited** (`Valacyclovir`/`Valganciclovir` miss α-amino-ester NH2 protonation at pH 1.0). Estimated adjudicated pH 7.4 accuracy `~98.8%`; we make NO claim of a general-purpose pKa engine. |
| `D5b` chirality & coumarin enolates | `D5b = 0` on racemates; enolate symmetrization | Fixed single-center racemates, `[NH+]` amines (`Levobupivacaine`), achiral & `meso` compounds. **Remaining disclosed defects:** (a) `23` multi-center racemates embed mirror pairs independently so `D5b` does not cancel (e.g., `Labetalol ||D5b|| = 0.258`); (b) `T5` `D5b` stability `r = 0.863/0.873` vs post-hoc `0.80` threshold; (c) in `SMARTS-2` for 4-hydroxycoumarins (`Warfarin`, `Acenocoumarol`, `Phenprocoumon`, `Dicumarol`), `m[-1]` indexed ring-fusion `C4a` instead of carbonyl oxygen, whereas `SMARTS-1` (`Phenindione`, pyrazolidinediones, oxicams) averaged the two oxygens correctly. Neither defect affects `H2a/b/c` (`D1+D2` only, shared charges) or `H7`. We drop cohort-wide `D5b` chirality claims. |
| `H7` repeats & `H2` residualization | `20` repeats; 2D-size residualized `H2` | `H7` is evaluated over the first `5/20` distinct partitions (`25` folds, true cluster-bootstrap 95% CI). `H2a/b/c` PASS only after train-fold linear 2D-size residualization (`R3D` loses `1.7 pp`, graph controls lose `2.4–2.9 pp`; unresidualized exploratory `Δ = +1.3 / +1.7 / +1.8 pp`, `p = 0.11 / 0.020 / 0.038`). |
| Tier B v2.1 DFT & `H8` GPU steering | `B3LYP/def2-SVP(D)+ddCOSMO`; 5-LLM `H8` | DFT uses RI-JK (checked vs 4-center on acetaminophen: `dE=6.25e-5 Ha`, `dDip=2.14e-4 D`), `int1e_grids`, `n_atoms <= 42` cap (`max n_heavy=25`), single lowest-E conformer, and adaptive Lebedev **capped at `deg=77` (`2,030` dirs — below formal $2kR+8$ bandlimit on top `2–4` high-$k$ points; no convergence sweep)**. `H8` retains archived `v1.0` A100 run (`commit_hash = unknown`, two `unsloth` mirrors, reported as **FAIL / INCONCLUSIVE**). `R3D v1.1` cohort overlaps `v0` (same ChEMBL source; not an external replication set). |

## 3. Tier B v2.1 Quantum DFT Cross-Validation (`N = 36` Drugs, `n_atoms <= 42` Disclosed; `36/36` Converged)

- **Method:** RI-JK B3LYP/def2-SVP (def2-SVPD anions) + ddCOSMO(water, eps=78.4); exact int1e_grids ESP on deg=41 surface; adaptive Lebedev quadrature capped at deg=77 (2,030 dirs; below formal bandlimit on top 2-4 k-points); single lowest-E conformer; n_atoms <= 42 cap (max n_heavy=25).
- **True Strata (Fixed Zwitterion Detection):** `12` true neutrals (excluding zwitterions), `1` true separated-charge zwitterion (`Enoxacin`), `23` ions (`7` anions with diffuse `def2-SVPD`), `5` fluorinated drugs.
- **Overall Pre-Registered `G5` Verdict (Strict True-Neutral Criteria):** **4/5 PASS**

| Tier B v2.1 Metric | Observed | Pre-Reg Threshold | Verdict |
|---|---:|---:|---|
| **True-neutral** surface ESP `r` (`N = 12`, excl. zwitterion) | `0.96639` | `>= 0.95` | **PASS** |
| Monopole-subtracted ion surface ESP `r` (`N = 23`, anions `def2-SVPD`) | `0.98971` | `>= 0.90` | **PASS** |
| Monopole+dipole-subtracted ion surface ESP `r` (`N = 23`, diagnostic) | `0.98709` | diagnostic | — |
| **True-neutral** COM dipole `r` (`N = 12`, excl. `Enoxacin`) | `0.91448` | `>= 0.90` | **PASS** |
| **True-neutral** COM dipole MAE (`N = 12`, excl. `Enoxacin`) | `0.9572 D` | `<= 0.80 D` | **FAIL** |
| Exact DFT-density vs IAM `D1` `r` ($k \ge 1.0\text{ \AA}^{-1}$, adaptive Lebedev `<= deg 77`) | `0.998671` (rel err `0.0601`) | `>= 0.99` | **PASS** |
| MMFF94s vs production-surface smoothed-Coulomb ESP-fit $S_q(k)$ `r` (diagnostic) | `0.97322` | diagnostic | — |

## 4. Full 38-Arm Leaderboard (`20` Genuinely Distinct `5`-Fold Splits — Split-Level SD Reported)

| Arm | Bal Acc (±Split SD) | Micro Acc | Macro F1 | STEMFREE Bal | BioB cos | BioB CKA* | Qwen cos | Qwen CKA* | Scram BioB cos |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `2D_E7c_graph` | `0.2392 ± 0.0085` | `0.2966` | `0.2215` | `0.2163` | `0.1493` | `0.1571` | `0.1952` | `0.2572` | `0.0545` |
| `COMB_2D_plus_R3D_plusQ` | `0.2307 ± 0.0079` | `0.2911` | `0.2129` | `0.2031` | — | — | — | — | — |
| `COMB_2D_plus_R3D_v1` | `0.2278 ± 0.0073` | `0.2870` | `0.2104` | `0.2027` | `0.1324` | `0.1404` | `0.1647` | `0.2369` | `0.0465` |
| `PLACEBO_2D_plus_RAND` | `0.2234 ± 0.0082` | `0.2892` | `0.2111` | `0.2130` | — | — | — | — | — |
| `R3D_v1_full_rawknn` | `0.2057 ± 0.0077` | `0.2626` | `0.1939` | `0.1957` | — | — | — | — | — |
| `R3D_v1_plusQ` | `0.1949 ± 0.0102` | `0.2474` | `0.1879` | `0.1634` | `0.1015` | `0.1222` | `0.1314` | `0.2005` | `0.0353` |
| `R3D_v1_full` | `0.1948 ± 0.0098` | `0.2460` | `0.1881` | `0.1633` | `0.0995` | `0.1201` | `0.1287` | `0.1982` | `0.0361` |
| `R3D_v1_full_nystrom` | `0.1924 ± 0.0094` | `0.2450` | `0.1871` | `0.1581` | — | — | — | — | — |
| `R3D_v1_pH10_plusQ` | `0.1908 ± 0.0084` | `0.2452` | `0.1815` | `0.1982` | — | — | — | — | — |
| `PLACEBO_2D_plus_GEOM_v2b` | `0.1899 ± 0.0078` | `0.2498` | `0.1784` | `0.1568` | — | — | — | — | — |
| `R3D_v1_O3` | `0.1881 ± 0.0105` | `0.2459` | `0.1836` | `0.1596` | — | — | — | — | — |
| `PLACEBO_2D_plus_SIZE_CHARGE` | `0.1874 ± 0.0091` | `0.2767` | `0.1762` | `0.1685` | — | — | — | — | — |
| `R3D_v1_pH10_full` | `0.1806 ± 0.0057` | `0.2380` | `0.1712` | `0.1903` | — | — | — | — | — |
| `PLACEBO_2D_plus_f3` | `0.1806 ± 0.0093` | `0.2565` | `0.1714` | `0.2066` | `0.1308` | `0.1397` | `0.1736` | `0.2309` | `0.0516` |
| `R3D_v1_full_2dresid` | `0.1717 ± 0.0108` | `0.2289` | `0.1613` | `0.1516` | — | — | — | — | — |
| `R3D_v1_neutral_plusQ` | `0.1593 ± 0.0076` | `0.2203` | `0.1579` | `0.1327` | — | — | — | — | — |
| `R3D_v1_neutral_full` | `0.1577 ± 0.0054` | `0.2162` | `0.1557` | `0.1450` | — | — | — | — | — |
| `R3D_D2D3_elec` | `0.1552 ± 0.0071` | `0.2246` | `0.1516` | `0.1404` | — | — | — | — | — |
| `R3D_D1D2` | `0.1523 ± 0.0055` | `0.2102` | `0.1500` | `0.1260` | — | — | — | — | — |
| `CHARGE_SHUFFLED` | `0.1494 ± 0.0064` | `0.2160` | `0.1485` | `0.1303` | — | — | — | — | — |
| `R3D_D5a_only` | `0.1420 ± 0.0058` | `0.1883` | `0.1384` | `0.1211` | — | — | — | — | — |
| `SIZE_CHARGE_NULL` | `0.1417 ± 0.0077` | `0.2263` | `0.1384` | `0.1286` | `0.0860` | `0.1193` | `0.1309` | `0.1893` | `0.0178` |
| `GEOM_v2a_bondlen` | `0.1392 ± 0.0068` | `0.1911` | `0.1352` | `0.1121` | — | — | — | — | — |
| `2D_f3_RDKit15` | `0.1391 ± 0.0067` | `0.2291` | `0.1315` | `0.1646` | — | — | — | — | — |
| `GEOM_v2b_exact1213` | `0.1357 ± 0.0053` | `0.1838` | `0.1335` | `0.1125` | — | — | — | — | — |
| `R3D_v1_full_sc_resid` | `0.1355 ± 0.0068` | `0.1840` | `0.1279` | `0.1043` | — | — | — | — | — |
| `R3D_D1D2_2dresid` | `0.1352 ± 0.0076` | `0.1958` | `0.1316` | `0.1226` | `0.0868` | `0.1014` | `0.0972` | `0.1500` | `0.0301` |
| `GEOM_v2c_bounds` | `0.1339 ± 0.0072` | `0.1877` | `0.1354` | `0.1122` | — | — | — | — | — |
| `CHARGE_UNIFORM` | `0.1339 ± 0.0070` | `0.1779` | `0.1246` | `0.1419` | — | — | — | — | — |
| `GEOM_v2a_2dresid` | `0.1101 ± 0.0067` | `0.1613` | `0.1087` | `0.0902` | — | — | — | — | — |
| `GEOM_v2c_2dresid` | `0.1096 ± 0.0066` | `0.1684` | `0.1079` | `0.0985` | — | — | — | — | — |
| `GEOM_v2b_2dresid` | `0.1074 ± 0.0059` | `0.1510` | `0.1053` | `0.0892` | `0.0695` | `0.0953` | `0.0772` | `0.1373` | `0.0239` |
| `2D_ECFP4_rbf` | `0.1061 ± 0.0078` | `0.1377` | `0.1016` | `0.0907` | — | — | — | — | — |
| `R3D_D1_only` | `0.0854 ± 0.0056` | `0.1340` | `0.0807` | `0.0745` | — | — | — | — | — |
| `SIZE_2D_NULL` | `0.0717 ± 0.0050` | `0.1271` | `0.0673` | `0.0786` | — | — | — | — | — |
| `PIPELINE_FLAGS_NULL` | `0.0460 ± 0.0033` | `0.1001` | `0.0419` | `0.0462` | — | — | — | — | — |
| `LABEL_PERMUTED_NULL` | `0.0375 ± 0.0054` | `0.0907` | `0.0335` | `0.0385` | — | — | — | — | — |
| `RANDOM_NULL` | `0.0362 ± 0.0040` | `0.0875` | `0.0324` | `0.0357` | `0.0052` | `-0.0011` | `0.0044` | `-0.0027` | `0.0050` |

*CKA is Song/Kornblith debiased (unbiased-HSIC) linear CKA; `RANDOM_NULL` floor ≈ `0.00`.*

## 5. Exploratory Secondary Contrasts, `H7` Specificity Audit & `PIPELINE_FLAGS` Test

| Exploratory Contrast | Mean A | Mean B | Δ | 95% CI | Raw 1-Sided p |
|---|---:|---:|---:|---|---:|
| `H1_full_noQ_vs_SizeCharge` | `0.1948` | `0.1417` | `+0.0532` | `[+0.0067, +0.0966]` | `0.0147` |
| `H2a_unresid_D1D2_vs_GEOM_v2a` | `0.1523` | `0.1392` | `+0.0131` | `[-0.0060, +0.0342]` | `0.1089` |
| `H2b_unresid_D1D2_vs_GEOM_v2b` | `0.1523` | `0.1357` | `+0.0166` | `[+0.0002, +0.0351]` | `0.0202` |
| `H2c_unresid_D1D2_vs_GEOM_v2c` | `0.1523` | `0.1339` | `+0.0184` | `[-0.0016, +0.0399]` | `0.0381` |
| `H3b_O3_vs_CHARGE_UNIFORM` | `0.1881` | `0.1339` | `+0.0542` | `[+0.0166, +0.0938]` | `0.0017` |
| `H4b_plusQ_pH74_vs_neutral` | `0.1949` | `0.1593` | `+0.0356` | `[+0.0007, +0.0707]` | `0.0238` |
| `H5b_plusQ_pH74_vs_pH10` | `0.1949` | `0.1908` | `+0.0042` | `[-0.0310, +0.0465]` | `0.4585` |
| `H6b_COMB_vs_2D_E7c_graph` | `0.2278` | `0.2392` | `-0.0115` | `[-0.0445, +0.0204]` | `0.7465` |
| `H6c_COMB_plusQ_vs_BestPlacebo` | `0.2307` | `0.2234` | `+0.0073` | `[-0.0289, +0.0417]` | `0.3565` |
| `D1_vs_SIZE_2D_NULL` | `0.0854` | `0.0717` | `+0.0137` | `[-0.0050, +0.0341]` | `0.0740` |
| `R3D_full_sc_resid_vs_SIZE_CHARGE` | `0.1355` | `0.1417` | `-0.0062` | `[-0.0444, +0.0284]` | `0.6344` |
| `PIPELINE_FLAGS_vs_RANDOM_NULL` | `0.0460` | `0.0362` | `+0.0098` | `[-0.0008, +0.0213]` | `0.0336` |
| `H7_SIZE_CHARGE_within_class_diag` | `0.1085` | `0.0786` | `+0.0299` | `[+0.0221, +0.0386]` | `0.0010` |
| `H7_2D_E7c_within_class_diag` | `0.1720` | `0.1221` | `+0.0499` | `[+0.0414, +0.0602]` | `0.0010` |

## 6. Re-Trained Largest-Cluster-Dropped CV Sensitivity (`5` Distinct Splits, `N = 956`)

- `2D_E7c_graph`: `0.2244`
- `COMB_2D_plus_R3D_v1`: `0.2160`
- `R3D_v1_plusQ`: `0.1836`
- `R3D_v1_full`: `0.1800`
- `R3D_D1D2_2dresid`: `0.1201`
- `GEOM_v2b_2dresid`: `0.0886`
- `GEOM_v2c_2dresid`: `0.0966`
- `SIZE_CHARGE_NULL`: `0.1406`

## 7. Real-Drug Exact Stereoisomer Twin `D5b` Audit (`16` True Distinct-`ik27` Pairs — Descriptive Only)

| Stereoisomer Pair | Classes | `||D5b||` Norms | `cos(D5b)` | `||ΔD5b||` | `||ΔD1||` |
|---|---|---|---:|---:|---:|
| `Doxorubicin` vs `Epirubicin` | `antineoplastic` / `antineoplastic` | `0.9651` / `0.2087` | `+0.3491` | `0.9135` | `0.1047` |
| `Dexketoprofen` vs `Ketoprofen` | `anti-inflammatory` / `anti-inflammatory` | `0.1280` / `0.0000` | `+0.0000` | `0.1280` | `0.0691` |
| `Eszopiclone` vs `Zopiclone` | `sedative` / `sedative` | `0.7285` / `0.0000` | `+0.0000` | `0.7285` | `0.0000` |
| `Levomilnacipran` vs `Milnacipran` | `antidepressant` / `antidepressant` | `0.4374` / `0.0304` | `+0.5901` | `0.4202` | `0.0375` |
| `Levofloxacin` vs `Ofloxacin` | `antibiotic` / `antibiotic` | `0.1478` / `0.0000` | `+0.0000` | `0.1478` | `0.0000` |
| `Bupivacaine` vs `Levobupivacaine` | `anesthetic` / `anesthetic` | `0.0000` / `0.2194` | `+0.0000` | `0.2194` | `0.0000` |
| `Quinine` vs `Quinidine` | `antiprotozoal` / `cardiac-agent` | `0.1664` / `0.4350` | `+0.4416` | `0.3912` | `0.1479` |
| `Dexlansoprazole` vs `Lansoprazole` | `acid-suppressant` / `acid-suppressant` | `0.2529` / `0.0000` | `+0.0000` | `0.2529` | `0.0000` |
| `Vidarabine` vs `Adenosine` | `antiviral` / `cardiac-agent` | `0.1852` / `0.2854` | `-0.5521` | `0.4173` | `0.1186` |
| `Alitretinoin` vs `Tretinoin` | `antineoplastic` / `antineoplastic` | `0.0000` / `0.0000` | `+0.0000` | `0.0000` | `0.2272` |
| `Chlorpheniramine` vs `Dexchlorpheniramine` | `antihistamine` / `antihistamine` | `0.0000` / `0.2190` | `+0.0000` | `0.2190` | `0.0000` |
| `Esomeprazole` vs `Omeprazole` | `acid-suppressant` / `acid-suppressant` | `0.3946` / `0.0000` | `+0.0000` | `0.3946` | `0.0000` |
| `Betamethasone` vs `Dexamethasone` | `corticosteroid` / `corticosteroid` | `0.8344` / `0.8157` | `+0.9429` | `0.2795` | `0.1600` |
| `Citalopram` vs `Escitalopram` | `antidepressant` / `antidepressant` | `0.0000` / `0.1085` | `+0.0000` | `0.1085` | `0.0000` |
| `Brompheniramine` vs `Dexbrompheniramine` | `antihistamine` / `antihistamine` | `0.0000` / `0.6791` | `+0.0000` | `0.6791` | `0.0000` |
| `Cetirizine` vs `Levocetirizine` | `antihistamine` / `antihistamine` | `0.0000` / `0.4848` | `+0.0000` | `0.4848` | `0.0966` |

## 8. Live 5-LLM `E7c-3D` Causal Steering Summary (Archived `v1.0` A100 Run — **FAIL / INCONCLUSIVE**)

- **Verdict:** **FAIL / INCONCLUSIVE** — the positive control (`ORACLE_CLASS_CENTROID = -2.21013`, `bal_acc = 0.0170`) barely moved over `SHAM_ZERO` (`-2.26296`, `bal_acc = 0.0157`), hook self-injection error reached `0.05–0.12` nats max, `Z_NORM_MATCHED_RANDOM` (`-2.24385`) already beat `SHAM_ZERO` by `+0.019` nats, and `Z_COMB_2D_plus_R3D` (`-2.23195`) did not beat `Z_R3D_within_class_shuf` (`-2.22816`, `Δ = -0.00379`, `p = 0.7169`).
- **Provenance Caveat Disclosed:** `transformers` `AutoConfig._commit_hash` returned `unknown` across all 5 runs, and `llama3_8b`/`gemma2_9b` used `unsloth` weight mirrors.
