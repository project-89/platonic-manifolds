# M3D-19 Results — Full-Field Living Coherence Capital & Out-of-Sample Confirmation of Pure 3D Electron-Density Shape

**Evidence Tier:** `MEASURED (Audited)` / prospectively locked **HONEST NULL (`0/4`)** on the four Part B primary decisions (`G1–G4`, fresh connectivity-disjoint internal cross-validation cohorts); `PRELIMINARY / EXPLORATORY` on Part A (`1,011`-drug mechanistic bridge), all secondary contrasts, and proposed causal explanations; `PROVEN (Lean 4)` strictly for the six mathematical companion theorem exports in [`lean/FullFieldLattice.lean`](lean/FullFieldLattice.lean) under their stated premises.

---

## Story Emerging from the Data

**What we were testing:** After M3D-16, M3D-17, and M3D-18 returned twelve honest nulls on the familiar thousand-drug benchmark, three sharp leads motivated a clean prospective test: (1) whether letting every molecule interact with every other molecule across the full centered chemical field would unlock stronger pharmacology and living bond adaptation than the historical top-25 sparse cutoff; (2) whether rigid geometric alignment on the living dense bath would outperform classical supervised ridge regression on fine-grained language retrieval; and (3) whether pure three-dimensional electron-density shape would keep its earlier advantage over flat bond-length graphs on a fresh named-drug cohort and a larger language model. In **M3D-19**, we locked one single protocol and implementation covering both the archived benchmark and two prospectively locked, connectivity-disjoint cohorts (`Part B1` clinical pharmacology and `Part B2` named drugs paired with a larger language model and ZeroNN).

**How it came back:** **All four preregistered Part-B primary tests returned clean honest nulls (`0/4` passed)**, while revealing a clear, reproducible pattern across all three cohorts: **how molecular information is read out mattered much more than changing the molecular bond dynamics.**

1. **Removing the sparse neighbor cutoff did NOT help centered coherence geometry—and the gap against full-map ridge regression stays wide open.** Moving from the sparse top-25 graph to the dense centered diagonal-one bath lowered fresh pharmacology sharply and pulled down both language and ZeroNN retrieval. Meanwhile, isolating top-25 removal alone via dense degree normalization gave a mixed picture (down on fresh pharmacology and ZeroNN, slightly up on fresh language), and raw full-map affinity averaging collapsed by predicting one dominant drug class on almost every fresh drug. Full-map kernel ridge remained far ahead on pharmacology by combining regularized matrix inversion with supervised target centering; isolating whether spectral whitening alone drives that gap remains an open next test. Interestingly, on the historical benchmark, the diagonal-zero centered equilibrium outperformed the diagonal-one centered equilibrium on both language and ZeroNN retrieval—an exploratory advantage whose exact spectral mechanism remains unresolved.
2. **Dense living bond dynamics satisfied every formal ascent law cleanly, yet aggregate performance stayed closely locked to frozen-rank controls.** Across all 45 locked splits, free coherence capital climbed smoothly with zero step rejections, zero clipping, and substantial bond motion. Even so, the living bond ordering stayed **99.997% correlated** with the non-fed-back frozen-bond shadow ordering. Although exact individual rankings shifted on many queries, threshold Top-10 and class decisions barely moved relative to the matched frozen-rank control (which shares the live bond-strength distribution along the trajectory). On fresh clinical drugs, M3D-18's sparse autonomous pharmacology hint was small and crossed zero.
3. **Readout choice produced the largest language-retrieval separation—even though G3 missed its full-kernel ridge gate.** On the exact same dense living bath coordinates, rigid orthogonal alignment outperformed supervised coordinate ridge regression by six to twelve percentage points across every regularization level on the fresh larger language model. Against full-map kernel ridge, dense living coherence stayed positive across all four regularization levels, but three intervals crossed zero (failing G3 before multiplicity adjustment). Note that both the rigid map and ridge use supervised reference correspondences while differing in normalization and readout; in secondary comparisons, the sparser coherence and graph-scattering baths sat several points above every full-map ridge arm on both the larger language model and ZeroNN.
4. **The earlier single-conformer 3D electron-density advantage reversed on the fresh language benchmark.** On the familiar thousand-drug cohort, pure 3D electron-density scattering outperformed its matched flat bond-length graph mirror. On over a thousand fresh drugs and the larger language model, both real-shape and graph-path scattering beat scrambled shams, yet **the flat bond-length graph beat single-conformer 3D coordinates** on the larger language model (with a smaller, interval-crossing deficit on ZeroNN). Torsional jitter from using a single conformer is a plausible explanation, though cohort and language target changed together and no conformer-ensemble intervention isolated that cause. Separately, character-level spelling alone recovered nearly all Top-10 matches on these surface-layer drug-name states; applying full privileged spelling subtraction pushed every chemical arm near or below chance while turning the spelling predictor's own adjusted-target cosine strongly negative across every strict query (a clear sign of probable oversubtraction), so this diagnostic confirms strong spelling sensitivity without quantifying exact semantic vs orthographic fractions.

**What this tells us to do next:** These four honest nulls cleanly close the tested claims—dense centered full-field coherence superiority, large adaptive bond-reordering gains on these static baths, dense-bath dominance over full-kernel ridge, and single-conformer 3D Debye spatial specificity—under these locked cohorts and constructions. Looking ahead, the clearest next tests are: (a) directly testing spectral/resolvent whitening vs noise filtering in static chemical readouts, (b) testing multi-conformer ensembles or stereoisomer/pocket tasks where 3D geometry cannot be mimicked by a flat bond graph, and (c) testing living coupling plasticity (`dK/dt ≠ 0`) in genuinely sequential, changing interactive environments rather than one-shot static drug tables.

---

## Technical Details & Receipts

### 1. Provenance, Formal Proofs & Reproducibility

| Item | Receipt |
|---|---|
| Preregistration commit (`FULLFIELD_PROTOCOL.md`, `fullfield_inputs.sha256`) | `4cb8f3afa4a06a0656a0fcc4165ccb6f75422c92` |
| Locked pre-run implementation & Lean commit | `8e47bc254f6c01ac374415b842b4795bfbb78141` |
| Pre-run bundle SHA-256 (`70` unique inputs across `6` manifests, `21` deps, `10` study files; `83/83` tracked paths clean) | `b0ba1102020a31e56e304212aa45f67e83ead505119b0e7d08de54e1ce2d7b92` |
| Lean 4 companion (`lean/FullFieldLattice.lean`, `0 sorry`, `-DwarningAsError=true`, `6/6` allowlisted `[propext, Classical.choice, Quot.sound]`) | `fce55c6f98434d49eebf4dda85aa9d87efa288a9a78439b2477bf0dcac2b4683` |
| Primary run (`results/molecular_3d_reconstructed/fullfield01/summary.json`, `298,685 B`) | `7ae2b0a8e4466ad87c329f73975f5df3a297febf004f7d66d26462210c2a20d3` (`3,578.7s`, `49` receipts sealed) |
| Standalone static HTML/SVG report (`comparison.html`, `31,091 B`) | `c1392cc4ca0ed78bc13d5dacc0480e4ecd09d47363d08081e5bfeb2000210281` |
| Sealed receipts manifest (`receipts.sha256`, `49/49` verified) | `10706a22b86c822b92b73cc16dfd1a39d818154eaef259f63fc0fb1fe143b594` |
| Part B1 cohort (`n = 359`, `19` ATC-2 classes, `243` groups, `0` historical/B2 `ik14` overlap, `0` protonation fallbacks) | Split digest `a0f464e5b2dfbb74ea6b184fd58432f024c0a43dd4c09310d4b70bfd6175628c` |
| Part B2 cohort (`n = 1,148`, `813` groups, `321` strict-stem, `206` generic-scaffold+stem, `0` historical/B1 `ik14` overlap, `0` protonation fallbacks, `14` pre-outcome exclusions: `7` element, `3` `ik14` shift, `3` MMFF charge, `1` embed fail `CHEMBL511099`) | Split digest `9767e761403e0c372ade4f0eb027881727f4c08ca24cc3731333666bcf6ca752` |
| Part-A exact historical parity (`14/14` arms × `15` splits vs archived M3D-17 & M3D-18) | **PASS** — max aggregate error `5.55e-17`; exact per-split class, rank, swap, and cosine parity |
| `-B -O` reverse-order replay (`A → B2 → B1`, `draw 2 → 0`, `fold 4 → 0`, `2,102s`) | **45/45 split JSONs byte-identical**, `12/12` B1 & `12/12` B2 deterministic SMILES re-embedding `max_d1_err = 0.0`, `max_nuis_err = 0.0`. Unrelated geometry-of-number commits landed on `platonic-manifolds/main` during execution (`c1c5475` and `eb32061` during the primary run; `f52f128` during reverse replay), producing a single-line `"git_head"` metadata difference in raw replay; `git diff 8e47bc2..HEAD` across all `83` tracked study, dependency, and input paths is empty, and restoring the locked study revision `8e47bc254f...` reproduces `summary.json`, `comparison.html`, and `receipts.sha256` byte-for-byte. |

**Cohort provenance disclosures (restored from `FULLFIELD_PROTOCOL.md` §§2.2–2.3):**
- Both **B1** and **B2** are prospectively locked, connectivity-disjoint internal 5-fold cross-validation cohorts (`0` `ik14` overlap with the 1,011-drug cohort or with each other, `0/15` train/test group intersections in every cohort), **not** wholly independent external databases or completely unprecedented chemical scaffold families:
  - In **B1**, `224/359` ChEMBL IDs previously appeared in M2D-01's supplementary unlabeled structure inventory; `39` B1 rows share `27` multi-ring scaffolds with the historical 1,011 cohort, and `57` B1 rows share `37` multi-ring scaffolds with B2.
  - **B2** (`molecular_2d_orientation`) previously participated in the paired-anchor orientation experiment (`I5E`), here re-evaluated under newly locked internal cross-validation with freshly rebuilt target charts (`0..767` historical rows excluded).

---

### 2. Four Preregistered Part-B Primary Decisions (Holm–Bonferroni `m = 4`, `α = 0.05`)

*Statistical inference qualification:* All 95% group-bootstrap intervals (`4,000` draws) and one-sided paired group sign-flip `p`-values (`10,000` flips) are **conditional on the fitted reference baths and shared folds**. Win/Loss/Tie (`W/L/T`) counts reflect molecule-draw outcomes across the `3` draws; repeated draws do not triple independent sample size.

| Gate | Cohort & Endpoint | Primary Arm | Min Δ (pp) | Min 95% CI Low (pp) | Raw `p` | Holm-4 `p` | Verdict |
|---|---|---|---:|---:|---:|---:|---|
| **G1** | **Part B1** Macro Recall (`n=359`, `243` groups) | `full_centered_equilibrium` | `-7.068` | `-10.933` | `0.99970` | `1.0000` | **HONEST NULL** |
| **G2** | **Part B1** Macro Recall (`n=359`, `243` groups) | `full_coherence_live` | `-0.340` | `-1.184` | `0.92651` | `1.0000` | **HONEST NULL** |
| **G3** | **Part B2** Qwen2.5-7B Top-10 (`n=1,148`, `813` groups) | `full_coherence_live` | `+1.510` | `-0.609` | `0.08659` | `0.3464` | **HONEST NULL** |
| **G4** | **Part B2** Qwen2.5-7B Top-10 (`n=1,148`, `813` groups) | `sparse_d1_3d` | `-1.220` | `-2.361` | `0.98780` | `1.0000` | **HONEST NULL** |

#### Component Breakdown of G1–G4

| Gate | Comparator | Δ (pp) | 95% Group Bootstrap CI (pp) | 1-Sided Sign-Flip `p` | W / L / T (mol-draws) |
|---|---|---:|---:|---:|---:|
| **G1** | `full_degree_fixed` | `-4.513` | `[-8.875, -0.602]` | `0.98150` | `38 / 90 / 949` |
| **G1** | `sparse_fixed_2d` | `-7.068` | `[-10.933, -3.347]` | `0.99970` | `35 / 117 / 925` |
| **G2** | `full_coherence_frozen` | `+1.002` | `[-0.973, +3.062]` | `0.17508` | `46 / 36 / 995` |
| **G2** | `full_coherence_gain` | `+0.738` | `[-1.184, +2.653]` | `0.23628` | `47 / 40 / 990` |
| **G2** | `full_coherence_rank0` | `+0.071` | `[-1.036, +1.106]` | `0.45295` | `19 / 19 / 1039` |
| **G2** | `full_coherence_frozrank` | `-0.340` | `[-0.849, +0.078]` | `0.92651` | `2 / 6 / 1069` |
| **G3** | `static_kridge_full_g001` | `+1.742` | `[-0.418, +3.813]` | `0.06019` | `401 / 341 / 2702` |
| **G3** | `static_kridge_full_g01` | `+1.510` | `[-0.609, +3.527]` | `0.08659` | `386 / 334 / 2724` |
| **G3** | `static_kridge_full_g1` | `+1.655` | `[-0.438, +3.541]` | `0.05729` | `341 / 284 / 2819` |
| **G3** | `static_kridge_full_g10` | `+8.130` | `[+5.737, +10.370]` | `0.00010` | `499 / 219 / 2726` |
| **G3** | `static_ridge_bath_g001` | `+12.398` | `[+10.613, +14.290]` | `0.00010` | `582 / 155 / 2707` |
| **G3** | `static_ridge_bath_g01` | `+10.046` | `[+8.306, +11.862]` | `0.00010` | `509 / 163 / 2772` |
| **G3** | `static_ridge_bath_g1` | `+6.185` | `[+4.663, +7.656]` | `0.00010` | `375 / 162 / 2907` |
| **G3** | `static_ridge_bath_g10` | `+7.549` | `[+5.444, +9.489]` | `0.00010` | `440 / 180 / 2824` |
| **G4** | `sparse_live_2d` | `+0.929` | `[-0.158, +1.992]` | `0.04900` | `164 / 132 / 3148` |
| **G4** | `sparse_d1_graph` | `-1.220` | `[-2.361, -0.134]` | `0.98780` | `123 / 165 / 3156` |
| **G4** | `sparse_d1_sham` | `+2.265` | `[+0.983, +3.601]` | `0.00070` | `253 / 175 / 3016` |

*Power & exact-rank qualifications:* On B1 (`n = 359`, `n_eff_indep = 316.5`, `n_eff_group = 117.6`), G2 cannot exclude sub-2 pp adaptive reordering effects. Across B2 (`n = 1,148`) and Part A (`n = 1,011`), `full_coherence_live − full_coherence_frozrank` produced near-identical aggregate and threshold decisions (`+0.20 pp` on B2 Qwen with `15/3,444` Top-10 changes despite `1,258/3,444` exact rank shifts; `0.00 pp` on B2 strict Qwen and B2 ZeroNN; `+0.05 pp` on Part A R768; `+0.10 pp` on Part A Qwen; `39/1,077` B1 class flips). Note that `full_coherence_frozrank` inherits the live bond-strength multiset along the trajectory.

---

### 3. Complete Arm Scoreboard Across Part B1, Part B2, and Part A Bridge

*(Note: `B2 Strict` evaluates the `321`-query stem-disjoint subset of B2; `A Strict` evaluates the `166`-query historical strict subset of Part A.)*

| Arm | B1 Recall (%) | B2 Q10 (%) | B2 Strict (`321`, %) | B2 SpellSub (%) | B2 ZeroNN (%) | A R768 (%) | A Q10 (%) | A Strict (`166`, %) | A ZeroNN (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `sparse_live_2d` | 16.01 | 27.90 | 18.80 | 2.91 | 23.11 | 24.26 | 31.26 | 23.90 | 21.56 |
| `sparse_fixed_2d` | 15.16 | 27.50 | 17.86 | 2.60 | 22.62 | 24.35 | 30.83 | 24.30 | 21.69 |
| `sparse_autonomous` | 15.78 | 27.41 | 17.76 | 2.91 | 22.88 | 25.25 | 30.86 | 24.10 | 21.73 |
| `sparse_autonomous_frozen_k` | 15.16 | 27.47 | 17.86 | 2.60 | 22.65 | 24.35 | 30.86 | 24.30 | 21.66 |
| `full_degree_fixed` | 12.61 | 28.11 | 21.60 | 1.87 | 19.13 | 24.43 | 29.54 | 21.29 | 22.49 |
| `full_centered_equilibrium` | 8.09 | 25.99 | 18.07 | 2.18 | 19.28 | 23.34 | 28.85 | 21.69 | 20.21 |
| `full_centered_diag0_eq` *(Part A only)* | — | — | — | — | — | 23.58 | **31.68** | 24.50 | 22.49 |
| `full_coherence_live` | 9.14 | 25.44 | 18.17 | 2.18 | 18.90 | 22.17 | 27.60 | 20.88 | 20.38 |
| `full_coherence_frozen` | 8.14 | 25.93 | 18.07 | 2.18 | 19.31 | 23.26 | 28.82 | 21.69 | 20.15 |
| `full_coherence_gain` | 8.40 | 26.07 | 18.28 | 2.08 | 19.28 | 21.18 | 28.82 | 22.09 | 20.67 |
| `full_coherence_rank0` | 9.07 | 25.35 | 18.69 | 2.18 | 18.61 | 21.13 | 27.43 | 20.48 | 20.51 |
| `full_coherence_frozrank` | 9.48 | 25.23 | 18.17 | 2.18 | 18.90 | 22.13 | 27.50 | 20.48 | 20.41 |
| `full_coherence_frozrank_tieavg` | 9.48 | 25.23 | 18.17 | 2.18 | 18.90 | 22.08 | 27.50 | 20.48 | 20.41 |
| `sparse_d1_3d` | 14.74 | 28.83 | 18.69 | 3.74 | 23.37 | 24.77 | **33.60** | **28.92** | 22.26 |
| `sparse_d1_graph` | 14.82 | **30.05** | 19.94 | 3.12 | **24.16** | 25.83 | 31.85 | 25.90 | 21.86 |
| `sparse_d1_sham` | 13.93 | 26.57 | 18.17 | 3.32 | 20.73 | 21.77 | 29.84 | 24.50 | 20.28 |
| `full_d1_3d` | 10.39 | 27.50 | 19.63 | 3.01 | 20.70 | 21.62 | 30.46 | 22.49 | 22.06 |
| `full_d1_graph` | 9.77 | 27.73 | 19.31 | 3.63 | 21.11 | 23.04 | 29.90 | 21.29 | 21.86 |
| `full_d1_sham` | 7.97 | 25.09 | 18.38 | 3.22 | 17.33 | 19.69 | 26.74 | 21.49 | 19.98 |
| `static_nw_full` | 5.97 | 6.85 | 5.30 | 3.22 | 7.43 | 3.43 | 15.46 | 7.63 | 10.85 |
| `static_profile_full` | 12.01 | 22.42 | 17.03 | 2.28 | 14.95 | 18.53 | 26.48 | 22.29 | 18.33 |
| `static_kridge_full_g001` | **21.48** | 23.69 | 16.82 | 2.49 | 20.62 | **33.09** | 26.97 | 23.69 | 24.50 |
| `static_kridge_full_g01` | 20.54 | 23.93 | 16.51 | 2.39 | 20.85 | 32.22 | 27.60 | 24.10 | **24.56** |
| `static_kridge_full_g1` | 19.30 | 23.78 | 15.58 | 2.18 | 20.47 | 26.32 | 27.27 | 23.69 | 23.87 |
| `static_kridge_full_g10` | 10.14 | 17.31 | 11.84 | 2.08 | 15.77 | 11.51 | 22.78 | 19.08 | 18.23 |
| `static_ridge_bath_g001` | 6.06 | 13.04 | 9.87 | 2.60 | 9.58 | 18.87 | 15.40 | 11.85 | 12.56 |
| `static_ridge_bath_g01` | 9.85 | 15.39 | 12.25 | 2.28 | 11.18 | 21.18 | 17.54 | 15.06 | 14.61 |
| `static_ridge_bath_g1` | 10.04 | 19.25 | 15.06 | 2.70 | 14.87 | 21.80 | 20.74 | 17.67 | 17.14 |
| `static_ridge_bath_g10` | 7.91 | 17.89 | 13.81 | 2.70 | 14.69 | 14.25 | 21.30 | 16.87 | 17.74 |
| `static_kridge_b_g001` *(Part A only)* | — | — | — | — | — | 17.19 | 11.90 | 11.24 | 9.40 |
| `static_kridge_b_g01` *(Part A only)* | — | — | — | — | — | 22.77 | 17.77 | 14.46 | 13.19 |
| `static_kridge_b_g1` *(Part A only)* | — | — | — | — | — | 21.96 | 22.68 | 17.87 | 16.82 |
| `static_kridge_b_g10` *(Part A only)* | — | — | — | — | — | 15.86 | 23.01 | 18.88 | 17.71 |
| `spelling` *(privileged orthographic control)* | — | 98.61 | 96.68 | 0.00 | 94.95 | — | 50.81 | 50.40 | 59.12 |

---

### 4. Dense Full-Field Living Physics & Certification Diagnostics

| Cohort | Certified (`L/F/spA`) | Bisections (`L/F`) | `min x(T)` (floor `0.1642`) | Pos-Spec PR | Centered PR (`0 → T`) | `max ‖ū‖²` | Median `ΔF` | Eff Deg (`0 → T`) | Top-25 Share (`0 → T`) | Tail 101+ Share (`0 → T`) | Post-Gain Disp | Live–Shadow `ρ` | Pilot `f0d0` `32v64` `dU` / `dx` / `dF` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Part B1** | `15/15/15` | `0 / 0` | `0.9556` | `135.7` | `126.5 → 130.3` | `1.16e-5` | `+113.98` | `258.9 → 236.6` | `14.6% → 17.9%` | `53.3% → 49.6%` | `22.6%` | `0.99997` | `2.19e-6` / `3.87e-5` / `0.00261` |
| **Part B2** | `15/15/15` | `0 / 0` | `0.8330` | `236.9` | `101.7 → 97.0` | `3.49e-5` | `+366.47` | `714.6 → 645.0` | `5.6% → 8.3%` | `80.7% → 75.9%` | `21.5%` | `0.99997` | `2.02e-6` / `4.68e-5` / `0.00968` |
| **Part A** | `15/15/15` | `0 / 0` | `0.8480` | `189.5` | `94.9 → 89.2` | `9.27e-5` | `+347.68` | `701.2 → 598.0` | `6.4% → 10.2%` | `79.7% → 74.0%` | `29.5%` | `0.99996` | `2.04e-6` / `5.77e-5` / `0.00748` |

*Discretization & finite-budget qualifications:* Across all `45` splits, the 400-step `solve_coherence_capital_lohe` equilibrium initialization reached the locked iteration budget without declaring gradient convergence (`eq_conv = 0/15` per cohort) and is therefore a finite-budget approximation. The `32v64` refinement check applies specifically to the live `f0d0` pilot split in each cohort (`max |ΔU| ≤ 2.19e-6`, `max |Δx| ≤ 5.77e-5`, `|ΔF| ≤ 0.00968`).

---

### 5. Notable Locked Secondary Contrasts (`PRELIMINARY / EXPLORATORY`)

- **Isolated top-25 removal (`full_degree_fixed − sparse_fixed_2d`):** Mixed across endpoints — `-2.56 pp` (`[-6.08, +0.82]`, `p = 0.916`) on B1 Recall, `+0.61 pp` on B2 Qwen (`+3.74 pp` B2 strict Qwen), and `-3.48 pp` on B2 ZeroNN. Separately, `static_nw_full` predicted the dominant `S01` class on `996/1,077` B1 molecule-draws (severe class-frequency concentration).
- **Diagonal-zero exploratory contrast (`Part A`):** `full_centered_equilibrium − full_centered_diag0_eq` = `-2.84 pp` (`[-4.33, -1.37]`, `p = 0.9998`) on Qwen Top-10 and `-2.27 pp` (`[-4.07, -0.61]`, `p = 0.9964`) on ZeroNN. Removing the diagonal shifts centered eigenvalues downward by one (`634–639` negative eigenvalues across splits, median `637`), yielding an indefinite operator retained directly by the solver (not eigenvalue truncation); the mechanism behind its exploratory retrieval lift remains unresolved.
- **Sparse autonomous replication (`Part B1`):** `sparse_autonomous − sparse_autonomous_frozen_k` = `+0.62 pp` (`[-0.63, +2.05]`, `p = 0.227`, `12/6/1059`), trailing `sparse_live_2d` by `-0.23 pp`.
- **B2 ZeroNN spatial contrast:** `sparse_d1_3d − sparse_d1_graph` = `-0.784 pp` (`[-1.855, +0.191]`, `p = 0.943`; interval crosses zero); `sparse_d1_3d − sparse_d1_sham` = `+2.64 pp` (`[+1.29, +4.01]`, `p = 0.0001`).
- **B2 spelling subtraction diagnostic:** Under full privileged spelling subtraction (`strict_spell_qwen`), the spelling predictor's own adjusted-target cosine turned negative on all `963/963` strict molecule-draw observations (mean `-0.6323`), indicating probable oversubtraction.
- **Dense × 3D interaction `(full_d1_3d − full_d1_graph) − (sparse_d1_3d − sparse_d1_graph)`:** `+0.70 pp` (`p = 0.328`) on B1, `+0.99 pp` (`p = 0.113`) on B2 Qwen, `+1.56 pp` (`p = 0.125`) on B2 strict Qwen, `+0.38 pp` (`p = 0.318`) on B2 ZeroNN — no confirmed synergy.
- **B1 secondary pharmacology note:** Same-class swaps require continuous identity targets and are non-estimable on pharmacology-only B1; macro true-class 10-NN vote fractions and per-class recalls are archived in `results/molecular_3d_reconstructed/fullfield01/summary.json`.

---

### 6. Artifacts & Reports

- Standalone zero-CDN static HTML/SVG report: [`../../results/molecular_3d_reconstructed/fullfield01/comparison.html`](../../results/molecular_3d_reconstructed/fullfield01/comparison.html)
- Complete summary JSON: [`../../results/molecular_3d_reconstructed/fullfield01/summary.json`](../../results/molecular_3d_reconstructed/fullfield01/summary.json)
- Sealed SHA-256 receipts (`49` files): [`../../results/molecular_3d_reconstructed/fullfield01/receipts.sha256`](../../results/molecular_3d_reconstructed/fullfield01/receipts.sha256)
- Pre-run reviews: [`FULLFIELD_REVIEW_R1.md`](FULLFIELD_REVIEW_R1.md), [`FULLFIELD_REVIEW_R2.md`](FULLFIELD_REVIEW_R2.md)
- Independent post-run audit: [`FULLFIELD_REVIEW_POST.md`](FULLFIELD_REVIEW_POST.md)
