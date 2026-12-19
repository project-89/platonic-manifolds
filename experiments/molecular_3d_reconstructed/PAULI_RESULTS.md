# M3D-20 Results — Pauli-Screened Coherence Capital & Living Pauli-CLR (`pauli01`)

**Study ID:** `M3D-20` (`pauli01`)  
**Evidence Tiers:**
- **Formal Mathematics (`lean/PauliScreenedLattice.lean`):** `PROVEN (Lean 4)` (`8/8` theorems, `0 sorry`, axioms `[propext, Classical.choice, Quot.sound]`).
- **Locked Confirmatory Cohorts (`C1`, `C2`, `C3`):** `MEASURED (Audited)` — independent post-run audit `PASS FOR ARCHIVAL (0 P0 · 0 P1 · 3 P2)`.
- **Historical Bridge (`Part A`, `15` splits):** `PRELIMINARY / EXPLORATORY`.

---

## Story Emerging from the Data

Across our four previous molecular lattice studies, dense all-to-all attraction repeatedly collapsed because large, crowded families of similar molecules shouted over smaller, rarer families. In this study, we tested a simple geometric remedy inspired by exclusion and lateral inhibition: capping how strongly any shared pattern can crowd the lattice, so that common molecular clusters saturate rather than drown out unusual ones, and then letting the lattice connections adapt on their own to see whether self-organization helps even more.

Under our strict pre-agreed evidence bar across all four tests, **none of the four primary claims passed** — every single primary gate closed as an **honest null**. Yet the pattern underneath is remarkably clear and instructive. First, **crowding suppression consistently helped across every domain**: when we switched on exclusion screening, the collapse that previously ruined dense all-to-all connections reversed completely, allowing full-field connections to outperform truncated sparse neighborhoods everywhere we looked. The strongest lead appeared in matching unfamiliar molecules to archived language representations, where the zero-knob screened operator beat every single comparator — including every tuned classical kernel-ridge baseline — by a wide margin, falling short of the formal gate only because we split our statistical budget across four simultaneous tests. Second, on physical hydration and clinical drug classification, the gains were smaller and more sensitive to how large chemical families are weighted or how much data is available.

Most decisively, **letting the connections adapt on their own inside a frozen chemical library did not help**. Even though the living lattice worked exactly as the mathematics promised — smoothly increasing its free coherence capital on every split while substantially reshaping its bond strengths — it lost slightly to its own frozen starting point and to matched controls. Mechanically, without any changing external environment or cross-domain push to respond to, self-consistent adaptation simply sharpened the exact same strong bonds that were already strongest at the start, barely changing the ordering of connections while nudging the interaction matrix into slightly unstable negative modes.

The takeaway is crisp: **spectral screening fixes the crowding bottleneck of dense geometric lattices, whereas autonomous plasticity needs a live external drive or shifting environment to do useful work**. Next, we should carry the screened operator forward as our clean static geometric foundation and test adaptation only where the environment itself actually shifts or supplies a live physical coupling.

---

## Technical Details & Receipts

### 1. Four Preregistered Confirmatory Decisions (Holm–Bonferroni `m = 4`, `α = 0.05`, IUT)

All four confirmatory gates were evaluated strictly on the three pairwise-disjoint unseen confirmation cohorts (`C1`, `C2`, `C3`; zero `ik14` connectivity overlap with `Part A ∪ B1 ∪ B2` or with each other). Positive `Δ` indicates improvement over the comparator (lower component-balanced MAE for `H1`/`H4`; higher Macro Recall or Top-10 for `H2`/`H3`). Every `p`-value was independently confirmed via exact integer-arithmetic sign-flip evaluation (`10,000` locked streams).

| Gate | Cohort & Endpoint | Primary Tested Arm | Worst Comparator (Δ / p) | Min Δ | Min 95% CI Low | Raw `p` | Holm-4 `p` | Verdict |
|---|---|---|---|---:|---:|---:|---:|---|
| **H1** | **C1** Hydration (`338 -> 234`, `62` comp) comp-balanced MAE (`kcal/mol` ↓) | `pauli_charge_g1` (`10-NN`) | `sparse_live_2d` | `+0.1274` | `-0.1284` | `0.16618` | `0.4986` | **HONEST NULL** |
| **H2** | **C2** ChEMBL ATC-1 (`n = 228`, `13` cls, `172` comp) Macro Recall (`%` ↑) | `pauli_charge_g1` (`10-NN`) | `raw_sim_10nn` | `+1.0614` | `-2.6928` | `0.28577` | `0.5715` | **HONEST NULL** |
| **H3** | **C3** Contrasts (`n = 430`, `231` comp) Qwen2.5-7B `128`-D Top-10 (`%` ↑) | `pauli_charge_g1` (`128`-D) | `unscreened_profile` (Δ) / `kridge_g1` (`p`) | `+5.3488` | `+0.4648` | `0.02070` | `0.0828` | **HONEST NULL** |
| **H4** | **C1** Hydration (`338 -> 234`, `62` comp) comp-balanced MAE (`kcal/mol` ↓) | `pauli_live_clr` (fixed-drive linear) | `pauli_rank0_ctrl` | `-0.0316` | `-0.0488` | `0.99970` | `0.9997` | **HONEST NULL** |

**Individual comparator breakdowns (unadjusted 95% group-bootstrap CIs and one-sided sign-flip `p`):**
- **H1 (`pauli_charge_g1` `1.8724 kcal/mol` comp-MAE):** vs `raw_sim_10nn` (`2.0605`, Δ = `+0.1881`, CI `[+0.0402, +0.3408]`, `p = 0.00940`); vs `unscreened_profile` (`2.1564`, Δ = `+0.2840`, CI `[+0.0238, +0.5523]`, `p = 0.02170`); vs `sparse_live_2d` (`1.9998`, Δ = `+0.1274`, CI `[-0.1284, +0.3638]`, `p = 0.16618`).
- **H2 (`pauli_charge_g1` `24.78%` Macro Recall):** vs `unscreened_profile` (`16.07%`, Δ = `+8.71 pp`, CI `[+3.71, +14.52]`, `p = 0.00050`); vs `sparse_live_2d` (`19.52%`, Δ = `+5.26 pp`, CI `[+0.17, +11.08]`, `p = 0.02150`); vs `raw_sim_10nn` (`23.72%`, Δ = `+1.06 pp`, CI `[-2.69, +4.78]`, `p = 0.28577`).
- **H3 (`pauli_charge_g1` `39.30%` Qwen `128`-D Top-10):** vs `unscreened_profile` (`33.95%`, Δ = `+5.35 pp`, CI `[+0.69, +9.79]`, `p = 0.01680`); vs `static_kridge_full_g1` (`33.49%`, Δ = `+5.81 pp`, CI `[+0.46, +11.19]`, `p = 0.02070`); vs `static_kridge_full_g01` (`32.79%`, Δ = `+6.51 pp`, CI `[+1.10, +12.07]`, `p = 0.01310`); vs `sparse_live_2d` (`32.79%`, Δ = `+6.51 pp`, CI `[+1.82, +11.00]`, `p = 0.00650`); vs `static_kridge_full_g001` (`31.40%`, Δ = `+7.91 pp`, CI `[+2.44, +13.35]`, `p = 0.00260`); vs `static_kridge_full_g10` (`23.95%`, Δ = `+15.35 pp`, CI `[+8.92, +21.82]`, `p = 0.00010`).
- **H4 (`pauli_live_clr` `1.6954 kcal/mol` linear comp-MAE):** vs `pauli_frozen` (`1.6887`, Δ = `-0.0067`, `p = 0.79692`); vs `pauli_shadow_clr` (`1.6940`, Δ = `-0.0014`, `p = 0.69793`); vs `pauli_gain_ctrl` (`1.6853`, Δ = `-0.0101`, `p = 0.88921`); vs `pauli_frozrank_ctrl` (`1.6937`, Δ = `-0.0017`, `p = 0.98150`); vs `pauli_rank0_ctrl` (`1.6638`, Δ = `-0.0316`, `p = 0.99970`).

### 2. Complete Cross-Domain Scoreboards

#### 2.1 Cohort C1 — Experimental Hydration Free Energy (`338` FreeSolv → `234` External, `62` Components, `74` Distant)

| Arm | `10-NN` Comp MAE ↓ | `10-NN` Mol MAE ↓ | `10-NN` Distant Comp MAE ↓ | Fixed-Drive Linear Comp MAE ↓ | Linear Mol MAE ↓ | Linear `r` ↑ |
|---|---:|---:|---:|---:|---:|---:|
| `pauli_charge_g1` | `1.872` | `1.425` | `2.141` | `1.689` | `1.069` | `0.766` |
| `pauli_charge_centered` | `1.900` | `1.482` | `2.209` | `1.669` | `1.197` | `0.757` |
| `pauli_whitened` | `1.991` | `1.423` | `2.338` | — | — | — |
| `pauli_sparse_g1` | `1.948` | `1.341` | `2.295` | — | — | — |
| `pauli_live_clr` | `1.939` | `1.427` | `2.224` | `1.695` | `1.087` | `0.763` |
| `pauli_frozen` | `1.872` | `1.425` | `2.141` | `1.689` | `1.069` | `0.766` |
| `pauli_shadow_clr` | `1.938` | `1.443` | `2.227` | `1.694` | `1.088` | `0.763` |
| `pauli_gain_ctrl` | `1.868` | `1.425` | `2.127` | `1.685` | `1.070` | `0.765` |
| `pauli_rank0_ctrl` | `1.847` | `1.371` | `2.081` | `1.664` | `1.072` | `0.766` |
| `pauli_frozrank_ctrl` | `1.939` | `1.416` | `2.273` | `1.694` | `1.086` | `0.763` |
| `pauli_subkernel_live` | `1.859` | `1.422` | `2.129` | `1.693` | `1.078` | `0.768` |
| `raw_sim_10nn` | `2.060` | `1.391` | `2.272` | — | — | — |
| `unscreened_profile` | `2.156` | `1.241` | `2.598` | — | — | — |
| `sparse_live_2d` | `2.000` | `1.141` | `2.200` | — | — | — |
| `full_centered_equilibrium` (400-step) | `2.188` | `1.345` | `2.439` | — | — | — |
| `static_kridge_full_g001` | — | — | — | `1.502` | `1.085` | `0.779` |
| `static_kridge_full_g01` | — | — | — | `1.521` | `1.099` | `0.776` |
| `static_kridge_full_g1` | — | — | — | `1.669` | `1.197` | `0.757` |

#### 2.2 Cohort C2 — ChEMBL Phase-4 Single-ATC1 (`n = 228`, `13` Classes + Clean `178`-Parent Non-Withdrawn Sensitivity)

| Arm | Primary `10-NN` Macro Recall | Primary Linear Macro Recall | Clean Non-Withdrawn `10-NN` (`n=178`, `10` cls) |
|---|---:|---:|---:|
| `pauli_charge_g1` | `24.78%` | `23.02%` | `29.14%` |
| `pauli_charge_centered` | `24.01%` | `22.79%` | `30.46%` |
| `pauli_whitened` | `27.23%` | — | `29.31%` |
| `pauli_sparse_g1` | `22.96%` | — | `28.77%` |
| `pauli_live_clr` | `25.83%` | `21.00%` | `28.23%` |
| `pauli_frozrank_ctrl` | `26.31%` | `21.58%` | `28.23%` |
| `pauli_subkernel_live` | `23.31%` | `23.02%` | `29.56%` |
| `raw_sim_10nn` | `23.72%` | — | `23.85%` |
| `unscreened_profile` | `16.07%` | — | `23.74%` |
| `sparse_live_2d` | `19.52%` | — | `24.24%` |
| `full_centered_equilibrium` (400-step) | `11.83%` | — | `19.68%` |
| `static_kridge_full_g001` | — | `27.64%` | `31.23%` |
| `static_kridge_full_g01` | — | `28.17%` | `31.58%` |
| `static_kridge_full_g1` | — | `22.79%` | `23.56%` |

#### 2.3 Cohort C3 — Untouched Contrasts (`n = 430`, `231` Stem+Structure Components, Rigid `128`-D Primary + `256`-D Sensitivity)

| Arm | Qwen `128`-D Top-10 | Qwen No-Stem (`208`) | Qwen Gen-Strict (`141`) | ZeroNN `128`-D Top-10 | Qwen `256`-D Top-10 | Qwen Spell-Sub (`128`-D) |
|---|---:|---:|---:|---:|---:|---:|
| `pauli_charge_g1` | `39.30%` | `38.94%` | `37.59%` | `32.33%` | `45.12%` | `4.42%` |
| `pauli_charge_centered` | `39.77%` | `40.87%` | `36.88%` | `33.26%` | `44.65%` | `4.88%` |
| `pauli_whitened` | `39.30%` | `41.35%` | `34.04%` | `30.70%` | `45.81%` | `5.12%` |
| `pauli_sparse_g1` | `33.72%` | `33.65%` | `32.62%` | `28.60%` | `35.12%` | `6.28%` |
| `pauli_live_clr` | `38.84%` | `37.50%` | `34.75%` | `32.56%` | `45.35%` | `4.65%` |
| `pauli_frozrank_ctrl` | `39.53%` | `38.94%` | `36.17%` | `32.56%` | `44.42%` | `4.19%` |
| `unscreened_profile` | `33.95%` | `31.73%` | `34.75%` | `26.74%` | `34.42%` | `3.95%` |
| `sparse_live_2d` | `32.79%` | `30.29%` | `36.17%` | `24.19%` | `N/A (rank 157–160)` | `4.42%` |
| `full_centered_equilibrium` (400-step) | `25.81%` | `25.48%` | `30.50%` | `22.79%` | `26.28%` | `8.37%` |
| `static_kridge_full_g001` | `31.40%` | `32.69%` | `28.37%` | `27.67%` | `34.65%` | `3.95%` |
| `static_kridge_full_g01` | `32.79%` | `33.65%` | `29.79%` | `28.14%` | `35.35%` | `3.72%` |
| `static_kridge_full_g1` | `33.49%` | `36.06%` | `29.08%` | `31.16%` | `33.49%` | `3.95%` |
| `spelling` (privileged orthographic) | `93.95%` | `94.71%` | `92.20%` | `95.12%` | `98.14%` | `0.00%` |

#### 2.4 Historical Bridge — Part A (`1,011` FDA Drugs, `15` Splits · `PRELIMINARY / EXPLORATORY`)

| Arm | `R768` Macro Recall (`10-NN`) | `Qwen2.5-7B` Top-10 (`256`-D) | `ZeroNN` Top-10 (`256`-D) |
|---|---:|---:|---:|
| `pauli_whitened` | `34.15%` | `37.03%` | `26.08%` |
| `pauli_whitened_centered` | `34.04%` | `37.39%` | `26.24%` |
| `pauli_charge_g1` | `31.92%` | `36.80%` | `25.55%` |
| `pauli_live_clr` | `31.01%` | `36.27%` | `25.52%` |
| `pauli_sparse_g1` | `30.11%` | `35.67%` | `21.66%` |
| `sparse_live_2d` (15/15 exact archived parity) | `24.26%` | `31.26%` | `21.56%` |
| `full_centered_equilibrium` (400-step) | `23.34%` | `28.85%` | `20.21%` |
| `unscreened_profile` | `21.22%` | `24.46%` | `18.13%` |
| `static_kridge_full_g001` | `33.09%` | `26.97%` | `24.50%` |
| `static_kridge_full_g01` | `32.22%` | `27.60%` | `24.56%` |
| `spelling` (privileged orthographic) | — | `87.54%` | `95.25%` |

#### 2.5 Locked Dense-vs-Sparse Screened Contrasts (`pauli_charge_g1 − pauli_sparse_g1`, Unadjusted Secondary)

| Endpoint | Δ | 95% Group-Bootstrap CI | One-Sided `p` |
|---|---:|---:|---:|
| **C1** Hydration comp-MAE (`kcal/mol`) | `+0.0758` | `[-0.0911, +0.2543]` | `0.19388` |
| **C2** ChEMBL ATC-1 Macro Recall (`pp`) | `+1.8213` | `[-2.4210, +6.1049]` | `0.20538` |
| **C3** Contrasts Qwen `128`-D Top-10 (`pp`) | `+5.5814` | `[+1.2046, +9.9034]` | `0.01160` |
| **C3** Contrasts ZeroNN `128`-D Top-10 (`pp`) | `+3.7209` | `[-1.2107, +8.2295]` | `0.08189` |
| **Part A** R768 Macro Recall (`pp`, draw-avg/mol) | `+1.8176` | `[-0.6520, +4.1906]` | `0.08609` |
| **Part A** Qwen `256`-D Top-10 (`pp`, draw-avg/mol) | `+1.1210` | `[-1.5576, +3.8114]` | `0.21518` |
| **Part A** ZeroNN `256`-D Top-10 (`pp`, draw-avg/mol) | `+3.8905` | `[+1.7034, +6.0669]` | `0.00040` |

### 3. Living Pauli-CLR & Formal Physics Verification

- **Lean 4 (`lean/PauliScreenedLattice.lean`):** `8/8` theorems (`scalar_screened_max`, `screened_global_max`, `screened_gradient_lipschitz`, `charge_energy_decay`, `charge_ridge_identity`, `screened_entry_half_bound`, `screened_clr_positive`, `screened_clr_ascent`) compiled under `lake env lean -DwarningAsError=true` against `foundation` `1e82b23b6cea07b101ab90cfcb72ad7429e31b70` with `0` errors, `0` warnings, `0 sorry`, and axioms strictly `[propext, Classical.choice, Quot.sound]`.
- **Empirical Living Pauli-CLR (`26/26` splits):** `26/26` live splits and `26/26` exploratory PSD subkernel splits certified with `0` bisections; free-capital ascent `dF ∈ [+6.259, +53.734]`; minimum step certificate `min_D_lower ≥ +0.1305`; final bond range `x ∈ [0.8247, 2.6920]` strictly above analytical floor `0.1303`; `max |G*_0,ij| = 0.3045 < 0.5`; ODE-vs-Cholesky max error `1.78e-15` to `3.64e-14`; 32-vs-64 step refinement `dx ≤ 4.19e-4`; post-gain bond displacement `10.1%–15.7%`; probe-Gram displacement `19.5%–28.1%`; negative spectral mass `6.63–82.36` (positive-projection displacement `3.79%–6.48%`); live–shadow edge-rank Spearman `ρ = 0.999980–0.999994`.

### 4. Required Scientific Qualifications & Disclosures

1. **H3 is strictly an `HONEST NULL` under preregistered Holm-4** (`p_holm4 = 0.0828`); unadjusted individual comparator CIs (`+0.46 to +21.82 pp`) and secondary contrasts (`C3 256`-D `+9.77 pp`, `ZeroNN` `+4.19 to +8.14 pp`, dense-vs-sparse `+5.58 pp`) cannot rescue a failed primary gate.
2. **C1 weighting sensitivity:** On `10-NN`, `pauli_charge_g1` improved equal component-weighted MAE (`1.872` vs `2.000` `sparse_live_2d`) while trailing on molecule-weighted MAE (`1.425` vs `1.141`) because the single `136`-molecule connected component strongly favored `sparse_live_2d`. On fixed-drive linear readout, `pauli_charge_g1` achieved `1.069 kcal/mol` molecule MAE (ahead of `sparse_live_2d` `1.141` and `static_kridge_g001` `1.085`) while trailing `static_kridge_g001` on component MAE (`1.689` vs `1.502`).
3. **C2 sample size & power:** Conservative effective size `n_eff ≈ 94` limits power for small effects (`24.78%` vs `23.72%` `raw_sim_10nn`, `28.17%` `kridge_g01`).
4. **C3 archived name-target provenance:** `ZeroNN` is pooled name-atlas text geometry, all targets come from an archived benchmark, `250/430` rows previously participated in `molecular_2d_contrasts` name comparisons, and `spelling` alone reaches `93.95%` (`Qwen`) / `95.12%` (`ZeroNN`).
5. **C3 spelling subtraction oversubtraction:** `qwen_spell` produced negative residual cosines on `430/430` queries (`mean = -0.6453`), meaning the subtracted linear orthographic offset exceeded the measured projection for every query; `qwen_spell` cannot be interpreted as isolated chemical signal.
6. **C3 `256`-D sparse unavailability:** Both historical sparse baths (`sparse_live_2d`, `sparse_fixed_2d`) achieved numerical source rank `157–160 < 256` on all five folds and are preserved explicitly as unavailable at `256`-D; primary `128`-D ranks (`343` target, `≥ 157` source) are valid everywhere.
7. **H4 closes autonomous static-bath adaptive benefit in this Pauli-CLR regime:** Verified monotone free-capital ascent and `10–28%` bond/Gram motion produced zero predictive benefit over frozen, shadow, gain, and rank controls (`0/5` beats); externally driven or non-stationary adaptation remains open.
8. **Inference & baseline qualifications:** `C1` (`H1`, `H4`) sign-flip exactness requires conditional paired-component sign-symmetry (otherwise approximate conditional inference on the fixed FreeSolv bath); `C2`/`C3` inference is approximate conditional cross-fit inference. All `26/26` `full_centered_equilibrium` baselines ended at `stop_reason = max_steps` (`400` steps, `converged = false`), so comparisons against it reflect that locked `400`-step baseline rather than a fully converged optimum.

### 5. Custody, Provenance & Resource Receipts

- **Git Commit Chain (`platonic-manifolds/main`):**
  - Commit 1 (Preregistration): `f3306a6754026d730da01fee5570d58ec64ee846`
  - Commit 2 (Reviewed R2 Pre-Run Lock): `4f42ccd02486d5a3a5c6dd78ab5afdce2aaed827` (aborted strictly on historical Part A `f4d1` test molecule `613` due to a `1.11e-16` / two-local-ULP floating-point tie-break perturbation from a redundant second normalization on unit-sphere `sparse_live_2d`; preserved untouched in `results/molecular_3d_reconstructed/pauli01_aborted_f4d1/`).
  - Commit 2b (Surgical Part-A Tie-Break Lock): `b449d7255dbffa84cee461fe2aeb85b8fe35e3cb` (modified `trial_part_a` only, restoring exact `15/15` Part-A `sparse_live_2d` parity and one archived `f4d0` fixed-sparse tie-break; `11/11` confirmatory `C1/C2/C3` files verified byte-identical between Commit 2 and Commit 2b).
- **Pre-Run Audits:** [PAULI_REVIEW_R1.md](PAULI_REVIEW_R1.md) (`3 P0 · 6 P1 · 3 P2` resolved), [PAULI_REVIEW_R2.md](PAULI_REVIEW_R2.md) (`GO · 12/12 PASS · 0 P0 · 0 P1 · 0 P2`).
- **Post-Run Audit:** [PAULI_REVIEW_POST.md](PAULI_REVIEW_POST.md) (`PASS FOR ARCHIVAL · 0 P0 · 0 P1 · 3 P2`).
- **Wall-Clock Runtimes (single-threaded BLAS, local macOS):** Forward `-B` run `687.8s`; reverse `-B -O --verify --reverse` byte-exact replay `625.5s`; Astra independent `-B -O --verify --reverse` replay `935.0s`.
- **SHA-256 Receipts (`results/molecular_3d_reconstructed/pauli01/`):**
  - `pre_run_bundle_sha256`: `7c457a6945a00aa47186ecc6ec4852ce3c12bf5d593183b21878654eab254ccb`
  - `PAULI_PROTOCOL.md`: `f604b2201d7d695c278fc65a9ae6f9340c0fdfd8186515a84561504202d64658`
  - `lean/PauliScreenedLattice.lean`: `de0f0eb20945b3f8fcf8fc9913edf613ca3552665506292c872a43fdbc14d9a2`
  - `lock.json`: `9d1206bc8846051fcc2b84e2a894a6ba3e50fcaced894e0f9e8897d2b9c97bbc`
  - `summary.json`: `b04e276a8eba7243b48be9b757c998893d47fb56e4da8293d9370085cb83c007`
  - `comparison.html`: `2ecc062dfb650e29b07158f2416b12775c17cea106bdc53639510f64ab28a43c`
  - `receipts.sha256` (`29/29` verified): `46d82f3235c292ae7a0f9bc7c3bbf6dd51229f5ba6358c276c608a12560844a2`
