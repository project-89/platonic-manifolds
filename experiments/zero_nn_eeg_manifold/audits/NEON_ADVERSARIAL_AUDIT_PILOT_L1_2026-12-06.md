# Independent Cold Adversarial Referee Audit — Pilot L1 (`Zero-NN Brain-Field Reconstruction`)

- **Date:** 2026-12-06
- **Audited Files (Read Directly From Disk):**
  - `platonic-manifolds/experiments/zero_nn_eeg_manifold/run_pilot_l1_zero_nn_brain_field_reconstruction.py`
  - `platonic-manifolds/experiments/zero_nn_eeg_manifold/results_pilot_l1_zero_nn_brain_field_reconstruction.json`
  - `foundation/Foundation/Rung0_Substrate/ZeroNNBrainFieldReconstructionLaws.lean`
- **Companion Lean 4 Audit:** `platonic-manifolds/experiments/zero_nn_eeg_manifold/audits/NEON_ADVERSARIAL_AUDIT_LEAN_BRAIN_FIELD_2026-12-06.md` (`APPROVE: 0 P0 · 0 P1 · 0 P2`)
- **Final Round-2 Verdict:** **`APPROVE` (`0 P0 · 0 P1 · 0 blocking P2`)**

---

## Round 1 — Forensic Audit (Verbatim)

**Verdict:** **`REJECT`** *(1 targeted P0 Blocker in Part 3A only; Parts 1, 1B, 2A, 2B, 3B, 3C, and the 18-theorem Lean 4 module pass zero-NN & zero-leakage verification subject to 4 P1 caveats below. Fixing P0-1 is a ~20-line refactor inside Part 3A.)*

### Executive Summary of Findings
- **P0 Blockers: `1`** (`P0-1`: Part 3A cross-fold `(W, U)` test-subject leakage + 4-fold eigenmode column swaps)
- **P1 Major Caveats: `4`** (`P1-1`: offline test-median threshold in `zero_shot_balanced_acc`; `P1-2`: 4-word Holm `0.0435` vs non-significant paired McNemar & session-blocked null; `P1-3`: `earcup_plus_arch_16ch` `S004` outlier + Part 2A/2B single-human overfitting/mismatch bounds; `P1-4`: `sigma_min_obs` reporting `σ_m` instead of true `σ_K = 0` for `m < K = 16`)
- **P2 Minor Polish / Nuances: `5`** (`Fpz.` physical reference in `muse_4ch_fpz_ref`; `PHYS64_REGIONS` omitting the 4 Muse channels; `true_64ch_modes_oracle` missing Log-SPD/dipole features; full-run `detrend`/`sosfiltfilt` before temporal splits; minor docstring/comment discrepancies)

### 1. P0 Blocker (Must Fix Before Approving Part 3A / `"zero_test_leak": true`)

#### **P0-1 — Cross-Fold `(W, U)` Test-Subject Leakage & Training-Subject Eigenmode Swaps in Part 3A (`lines 1279–1388`, `1189–1231`)**
- **Mechanism:** `run_part3_downstream_dpi_and_live_muse2` pre-extracts `feats_by_task[tname][a][s]` ONCE per subject `s` using `(loso_W_inst[s], loso_W_caus[s], loso_U64[s])`, which exclude `s` **but include all 19 other subjects**. Then `eval_20human_loso_binary` evaluates held-out subject `s_te` by training `(w, mu_g, sd_g)` on `feats_by_task[tname][a][s]` for `s != s_te`.
- **Two simultaneous defects for the 3 lifted/oracle arms (`virtual64_inst_wiener_plus_phys4dip`, `virtual64_causal_wave_plus_phys4dip`, `true_64ch_modes_oracle`):**
  1. **Direct test-subject leak into training operators:** Every training subject `s != s_te` had its virtual-64ch and cortical-mode features computed using operators `(loso_W[s], loso_U64[s])` that **included `s_te`'s EO/EC covariance (`1/19` weight)** — directly violating the `"zero_test_leak": true` JSON claim and docstring (`lines 1244–1245, 1279`). *(Note: `raw_4ch_b5_dip` and `raw_4ch_plus_wavelags` do NOT use `W` or `U` and are clean.)*
  2. **Eigenmode column misalignment across training subjects:** Because each training subject `s` was projected onto its own `loso_U64[s]` instead of a shared fold basis `loso_U64[s_te]`, I verified directly on disk that **4/20 subjects have permuted top-16 eigenmode indices relative to `S001`**: `S003` (**6 modes swapped**, `min |<u_k,u_k>| = 0.060`), `S004` (**11/16 modes swapped**, `min |<u_k,u_k>| = 0.026`), `S012` (2 swapped, `0.417`), `S017` (2 swapped, `0.605`). Column `k` of `X_tr` was not the same spatial mode across all 19 training humans.
- **Direct empirical impact (independently verified on disk):** Re-running `eo_vs_ec` with **strictly nested LOSO** (extracting ALL 19 training subjects AND `s_te` inside fold `s_te` using the single fold-`s_te` tuple `(loso_W[s_te], loso_U64[s_te])`, zero `s_te` anywhere):
  - `virtual64_causal_wave_plus_phys4dip` mean within-subject AUC drops from **`0.9596` → `0.9536`** (`-0.0060`)
  - `true_64ch_modes_oracle` mean within-subject AUC rises from **`0.9914` → `0.9926`** (`+0.0012`, fixed mode swaps)
- **Required fix:** Inside each outer LOSO fold `s_te` of Part 3A, compute the lifted/mode features for BOTH `tr_subs` and `s_te` using `(loso_W_inst[s_te], loso_W_caus[s_te], loso_U64[s_te])` (can cache filtered `X4` and `X64_true` once per subject so runtime stays fast). *(Qualitatively, this will reinforce Edge 16a DPI even more cleanly.)*

### 2. P1 Major Caveats (Must Fix or Prominently Bound)

#### **P1-1 — Part 3B `zero_shot_balanced_acc` Uses Offline Test-Set Median (`line 1519`)**
- `zs_off_acc = float(np.mean(((sc_zs - float(np.median(sc_zs))) >= 0.0).astype(int) == y_m))` uses `np.median(sc_zs)` over the entire Muse 2 test set (58 windows: 29 EO, 29 EC).
- Meanwhile, true zero-test-peeking **`zero_shot_online_acc` (`sc_zs >= 0.0`) is pure chance across ALL 8 Muse 2 arms (`0.4828–0.5172`)** due to hardware gain/baseline shift between clinical PhysioNet EDF and dry Muse 2, even while rank-based `zero_shot_auc` reaches `0.6564–0.7693`.
- **Action:** Rename key to `zero_shot_offline_median_threshold_acc` (or tag explicitly as transductive/offline) and never report `0.6897 / 0.7241` as online zero-shot accuracy.

#### **P1-2 — Part 3C Muse 2 4-Word (`combined_240`): Non-Significant Paired Lift Over Raw 4ch & Session-Blocked Null**
- Under trial-shuffled 5-fold CV, `native|virtual64_inst` and `native|virtual64_causal_wave` both score `78/240 = 0.3250` (`binom_p = 0.00544`, `Holm p = 0.043486` vs 25% chance; verified predictions genuinely differ on `24/240` trials — `78` is genuine coincidence, not a copy bug).
- **However, virtual lifting does NOT significantly beat `raw_4ch_b5_dip` (`69/240 = 0.2875`):**
  - Native paired McNemar vs raw 4ch: `n10 = 30, n01 = 21`, `p = 0.13122` (NS).
  - `subset_car` paired McNemar (`virtual64_causal_wave` `72/240` vs raw 4ch `60/240`): raw `p = 0.04035`, but **Holm-adjusted across the 6 paired McNemar tests = `0.242071`** (NS; script did not Holm-correct McNemar p-values).
  - Furthermore, `combined_240` pools 3 distinct sessions (`canonical`: 80, `halo_closed`: 80, `halo_open`: 80). Independently running **Leave-One-Session-Out CV** yields **all null**: `raw4 = 60/240 (25.00%)`, `virt64_inst = 66/240 (27.50%)`, `virt64_caus = 70/240 (29.17%, raw p = 0.080)`.
- **Action:** Bound prominently as consistent with Edge 16a DPI (zero significant paired gain over raw 4ch; null cross-session). Avoid the Gelman–Stern "significant vs non-significant" fallacy.

#### **P1-3 — Prominent Outlier & Single-Human Transfer Bounds (Part 1 `earcup_plus_arch_16ch` `S004`, Part 2A `sub-001 -> sub-002`, Part 2B `+3 dB`)**
- **Part 1 `earcup_plus_arch_16ch`:** LOSO mean `R²` is **`+0.0369` (Inst), `-0.0395` (Causal), `-0.0463` (Sym)** (`std = 1.545–2.046`, negative `mean_diff = -0.0764 / -0.0832`) despite positive medians (`+0.4352 → +0.4517 → +0.4544`) and `17/20` (`p = 0.000605`) / `18/20` (`p = 0.000508`) Wilcoxon wins. Independently verified per-subject cause: **`S004` alone** has `Unobs/Obs_RMS = 0.362` (vs `1.005–1.727` across all other 19 subjects — ~3.5× inflated observed earcup/arch amplitude!), yielding `Inst R² = -6.6660`, `Causal R² = -8.6340`. Excluding `S004` (19 subjects), mean `R²` is `+0.3897 → +0.4129`. Meanwhile `Graph_Harmonic` (`+0.1720` mean, `+0.1870` median) stayed blowup-free on `S004` per Edge 15a! Must report both mean and median with explicit `S004` disclosure.
- **Part 2A `cross_subject_sub001_to_sub002`:** Single-human Wiener (`rel_ridge = 0.001–0.01` selected by within-`sub-001` run CV) collapses cross-subject (`Inst R² = -0.3480 → -1.8755`, `Wave R² = -0.4346 → -1.9292`), whereas zero-data `Graph_Harmonic` (`+0.0387 → +0.2785`) and `Spherical_Harmonic_Ridge` (`+0.0054 → +0.2854`) stay strictly positive at every channel count. Must bound clearly: Wiener requires multi-human population training (Part 1), not single-human transfer.
- **Part 2B Edge 13c scope boundary (`+3 dB, r = 32, 64`):** Single-human `sub-001` eigenvalues fail to beat hard projection on `sub-002` at `+3 dB` for `r = 32` (`Wiener 63.118` vs `Hard 57.050`) and `r = 64` (`59.179` vs `55.560`) because `ev1` mismatches `sub-002`'s true `λ_k` (Edge 13c's premise), whereas 19-human LOSO (Part 1B) wins `20/20` in 19/20 cells and `19/20` at `+3 dB r = 32`.

#### **P1-4 — `spherical_harmonic_lmax3_sigma_min_obs` Reports `σ_m` Instead of True `σ_K = 0` When `m < K = 16` (`line 253`)**
- `np.linalg.svd(Phi_obs, compute_uv=False)[-1]` returns the smallest of `min(m, K)` singular values. For `m < 16` (`muse_4ch_fpz_ref` `m=5`, `muse_4ch_car` `m=4`, BioSemi `4ch` `m=4`, `8ch` `m=8`), the reported `0.26865 / 0.49052 / 0.35648 / 0.28013` is `σ_m`, whereas the true `K`-th singular value on `ℝ^16` is **exact `0.0`** with an `11D / 12D / 12D / 8D` nullspace (Lean Edge 15b Part 1).
- For `earcup_plus_arch_16ch` (`m = 16`), verified `s_min = 0.0` is genuine: all 16 coordinates satisfy `y * z = 0` (union of `{y=0}` arch and `{z=0}` equator), giving `rank = 12`, `nullspace_dim = 4`.
- All reported `op_gain` values (`1.688–2.231`) strictly satisfy Edge 15b's uniform ridge cap `1 / (2√0.05) = 2.2361`.
- **Action:** Report true `sigma_min_K` (`0.0` whenever `m < K`) plus `nullspace_dim` and `sigma_min_nonzero`.

### 3. P2 Minor Polish & Reporting Nuances
1. **P2-1 (`Fpz.` is a physical reference in `muse_4ch_fpz_ref`, not "nonexistent"):** `Fpz.` is physically subtracted in `ref_mode="fpz"` (matching Muse 2 hardware, zero CAR leak) and ranks `#1` in `top5_electrodes` (`r = 0.883–0.884`, `R² = 0.773–0.778`). Independently checked **59 truly unattached electrodes** (excluding `Fpz.`): LOSO `Inst R² = 0.2282` (vs `0.2373` with `Fpz.`), `Sym R² = 0.2510` (vs `0.2598`). Frame explicitly as `59 unattached + 1 physical reference (Fpz)`.
2. **P2-2 (`PHYS64_REGIONS` omits the 4 Muse electrodes `Af7., Af8., T9.., T10.`):** Regional `n_ch` sum for `earcup_plus_arch_16ch` is `7 + 23 + 7 + 9 = 46 ≠ 48` (unobserved `Af7.` and `Af8.` appear in `overall` and `bottom5` but are omitted from `regions`), and Part 3 `reg_idx_64` covers 60/64 channels (though `U_modes` uses all 64).
3. **P2-3 (`true_64ch_modes_oracle` lacks Log-SPD & dipole-invariant features):** `true_64ch_modes_oracle` is 100D regional+mode bandpower only, whereas `raw_4ch_b5_dip` (134D) includes Log-SPD and dipole-invariant phase features (`PLV/wPLI/|iPLV|`). That explains why `raw_4ch_b5_dip` (`0.5546`) exceeds `"oracle"` (`0.5137`) on `imagined_left_vs_right_hand` — qualify the label as `true_64ch_mode_bandpower_oracle`.
4. **P2-4 (Whole-run `detrend` + `sosfiltfilt` prior to temporal splits):** Applies to Part 1 within-subject `48%/4%/48%` ceiling and Part 3B Muse 2 few-shot (`k=2,4,8`, 1-window = 2.0s guard gap). The 2.0–2.2s gap covers 4th-order `1.5–44 Hz` Butterworth decay, though full-run linear detrend shares a single slope across halves. Zero impact on cross-subject LOSO or Part 3C per-trial 4-word CV. Also note `few_shot_edge16c`'s `prior_shrunk` changes both the scaling denominator (`sd_c → sd_p`) and weight blend (`0.5*w_sub + 0.5*w_gen`) — both strictly test-free.
5. **P2-5 (Minor docstring/comment slips):** Line 1122 mentions `"+ cross-band mode ratios"` (not computed; `20 + 80 = 100D` is already exact). Line 1048 cites `"28,900x"` single-run electrode pop ratio; verified directly on disk that `sub-002` variance ratio across runs is `93,700x` raw (`1.74e10` vs `5.68e7` RMS) and `274.1x` post-8-MAD-clip (`9.24e8` vs `5.58e7` RMS; `sub-001` is `18.6x` post-clip), confirming per-run unit-RMS normalization in Part 2B is genuinely justified and leak-free.

### 4. Clean Vectors Verified Directly From Disk (Round 1)
- **Zero NN / Zero Backprop / Zero ML Imports:** AST + `sys.modules` audit across `run_pilot_l1` and all 5 imported helpers confirms `[]` ML/NN imports (`numpy`/`scipy`/`zero_nn.*` linear algebra only).
- **Zero Spatial CAR Leakage:** `apply_subset_strict_reference_and_filter` slices `ch_idx` FIRST before local `subset_car` / `fpz` / `native`; `resample_dc_removed_unreferenced_to_128hz` removes per-channel temporal mean (`axis=0` only). Zero unobserved channel mean ever leaks.
- **Part 1 & 1B LOSO Integrity:** Strict 20-fold LOSO (`s_hold` excluded from `W_pop`, inner-CV ridge, `U_t`, `ev_t`); EO & EC delay-embedded separately (zero seam); `obs_rms_sub` observed-only; Part 3A `_extract_mi` slice alignment (`i0 >= 32`, `dr["_n_valid"] == len(all_sl)`, `dr[a][n0:]`) and causal sample-by-sample voltage transfer (zero test run RMS division) verified exact.
- **Part 3B & 3C Priors / Story / wPLI Compliance:** Zero Muse peeking in `W64_full20`, `U64_full`, `w_gen`, `mu_p`, `sd_p`; Muse channel order `[TP9, AF7, AF8, TP10]` matches PhysioNet `[T9.., Af7., Af8., T10.]`; 17-page story uses true BLE `uniq_idx` interp + LOO unsupervised `GoldilocksWhitener` + 1000 exact label perms (all 8 arms null, `Holm p = 1.0`); **ZERO `wPLI`** computed on virtual channels in any downstream arm.
- **Lean 4 Module (`ZeroNNBrainFieldReconstructionLaws.lean`):** 18 theorems, `0 sorry` (1 text match is header comment `` `0 sorry` ``), `0 admit`, `0` custom axioms, `#print axioms` on all 18 theorems.
- **Numerical Hygiene, Paths & Repo Scope:** `0` NaNs, `0` Infs, `0` duplicate JSON keys, `0` `/Users` or `/home` path leaks in `.py` or `.json`; Holm-Bonferroni tables independently verified exact; startup self-checks re-executed and match JSON bit-for-bit; `foundation/Foundation.lean` and `living-mind/` were **NOT modified by Pilot L1**.

---

## Round 2 — Closure Verification Audit (Verbatim)

**Verdict:** **`APPROVE`** (`0 P0 · 0 P1 · 0 blocking P2`)
**Audited Directly From Disk:** `run_pilot_l1_zero_nn_brain_field_reconstruction.py` (1,953 lines), `results_pilot_l1_zero_nn_brain_field_reconstruction.json` (3,983 lines, `total_runtime_s = 193.09`)

### 1. Closure Verification Ledger

| Item | Status | Direct Disk Verification |
|---|---|---|
| **P0-1 (`Part 3A` Strictly Nested LOSO)** | **CLOSED (PASS)** | Verified `compute_band_window_grams`, `project_grams_to_cortical_mode_features`, and `eval_20human_strict_nested_loso_binary`: inside every outer fold `s_te`, ALL 19 training subjects `s != s_te` AND `s_te` project operator-free band Gram matrices through the single fold-`s_te` tuple `(loso_W_inst[s_te], loso_W_caus[s_te], loso_U64[s_te])`. Zero `s_te` leakage into training operators; zero cross-subject eigenmode index swaps. Independently verified Gram-vs-direct parity across **all 3 paths** on `S001`: `G4 = 6.306e-14`, `GZ = 8.882e-14`, `G64 = 5.107e-14` (`<< 1e-11` runtime guard). `strict_nested_loso_verified = true`. |
| **P1-1 (`zero_shot_offline_median_threshold_acc`)** | **CLOSED (PASS)** | Old key `zero_shot_balanced_acc` completely absent from both `.py` and `.json` (`False`); new key `zero_shot_offline_median_threshold_acc` present in all `8/8` Muse 2 arms alongside `zero_shot_online_acc`. |
| **P1-2 (4-Word McNemar Holm + Leave-One-Session-Out)** | **CLOSED (PASS)** | Added `holm_bonferroni_paired_mcnemar_vs_raw4ch` (min `p_Holm = 0.242071`, all NS), `leave_one_session_out_3sessions` (all 8 arms across `canonical / halo_closed / halo_open`), and `holm_bonferroni_leave_one_session_out_p` (min `p_Holm = 0.191257`, all NS). All 3 Holm tables independently recomputed from exact binomial/McNemar counts: **100% exact match (`True`)**. |
| **P1-3 (`earcup_plus_arch_16ch` `S004` Transparency)** | **CLOSED (PASS)** | `s004_outlier_diagnostic_transparency` added while preserving all 20 humans in headline stats (`Inst 0.0369 / med 0.4352`, `Caus -0.0395 / med 0.4517`, `Sym -0.0463 / med 0.4544`; `S004`: `-6.6660 / -8.6340 / -8.9385`; 19-human excl `S004`: `+0.3897 / +0.4129 / +0.4217`; Harm on `S004`: `-0.1283`). |
| **P1-4 (`sigma_min_K`, `sigma_min_nonzero`, `nullspace_dim`)** | **CLOSED (PASS)** | Verified all 7 geometries: PhysioNet `muse_4ch_fpz_ref` (`smin_K=0.0, smin_nz=0.26865, null=11`), `muse_4ch_car` (`0.0, 0.49052, 12`), `earcup_plus_arch_16ch` (`0.0, 0.01623, 4`); BioSemi-128 `4ch` (`0.0, 0.35648, 12`), `8ch` (`0.0, 0.28013, 8`), `16ch` (`0.0402, 0.0402, 0`), `32ch` (`0.32753, 0.32753, 0`). All `op_gain <= 2.231 < 1/(2√0.05) = 2.2361`. |
| **P2-1 (`59ch` excl. physical `Fpz.`)** | **CLOSED (PASS)** | `loso_59ch_excl_fpz_physical_ref` added to `muse_4ch_fpz_ref`: Harm `r=0.4313, R²=0.1166`, SH `r=0.0112, R²=-0.1446`, Inst `r=0.4584, R²=0.2282`, Caus `r=0.4788, R²=0.2388`, Sym `r=0.4974, R²=0.2510`. |
| **P2-2 (Full `64/64` `PHYS64_REGIONS` Partition)** | **CLOSED (PASS)** | Verified exact disjoint partition `17 + 24 + 14 + 9 = 64` unique electrodes; `earcup_plus_arch_16ch` regional `n_ch` sum now equals `48/48` (`9 + 23 + 7 + 9`); `muse_4ch_*` stays `60/60`. |
| **P2-3 (`true_64ch_mode_bandpower_oracle` Rename)** | **CLOSED (PASS)** | Old key `true_64ch_modes_oracle` completely absent from `.py` and `.json` (`False`); new key present across all `4/4` Part 3A tasks. |
| **P2-5 (Docstring & Part 2B Comment Fixes)** | **CLOSED (PASS)** | Line 1159 (`100D` exact, removed phantom mode ratios) and line 1084 (`93,700x raw / 274x post-8-MAD-clip on sub-002`) verified exact. |
| **Hygiene & Regression Check** | **PASS (CLEAN)** | `0` NaN/Inf, `0` duplicate JSON keys, `0` local-path leaks in `.py`/`.json`; Lean self-checks identical (`1e-14, 0.0, 1.0, 0.0, 0.0, 1.0`); Part 1, 1B, 2A, 2B numbers preserved without regression (`Edge 13b` max rel err `0.092%` / `0.069%`). *(Note: `epistemic_tier` in JSON still reads `"MEASURED (Pending Cold Referee L1 Audit)"` and can now be promoted in reporting; P2-4 full-run detrend/filtfilt before temporal splits remains a non-blocking minor note on within-subject/few-shot arms only.)* |

### 2. Updated Verified Part 3A / 3B / 3C Numbers (Directly From Round-2 JSON)

#### Part 3A — 20-Human Downstream Tasks (Strictly Nested LOSO, Zero Leak, Zero Mode Swaps)
| Task | `raw_4ch_b5_dip` (134D) | `raw_4ch_plus_wavelags` (278D) | `virt64_inst+dip4` (184D) | `virt64_caus_wave+dip4` (184D) | `true_64ch_mode_bp_oracle` (100D) | Min Holm `p` vs `raw4` |
|---|---:|---:|---:|---:|---:|---:|
| **`eo_vs_ec`** | `0.9665` *(on `0.8406`)* | `0.9664` *(p=`0.50708`)* | `0.9502` *(p=`0.91882`)* | `0.9550` *(p=`0.86230`)* | **`0.9929`** *(on `0.8789`)* | `1.0` |
| **`rest_vs_imagery_all4runs`** | `0.7330` *(on `0.7053`)* | `0.7482` *(p=`0.04865`)* | `0.7402` *(p=`0.08248`)* | `0.7421` *(p=`0.05843`)* | **`0.7597`** *(on `0.6614`)* | `0.583843` |
| **`imagined_left_vs_right_hand`** | **`0.5546`** *(on `0.5435`)* | `0.5086` *(p=`0.99896`)* | `0.5410` *(p=`0.89494`)* | `0.5393` *(p=`0.89791`)* | `0.4976` *(on `0.4960`)* | `1.0` |
| **`imagined_fists_vs_feet`** | `0.5464` *(on `0.5273`)* | `0.5525` *(p=`0.42814`)* | `0.5371` *(p=`0.78897`)* | `0.5404` *(p=`0.65248`)* | **`0.6647`** *(on `0.6198`)* | `1.0` |

#### Part 3B — Live Muse 2 EO/EC Transfer & Edge 16c Few-Shot Crossover
| Ref Mode | Arm | ZS AUC | ZS Online Acc | ZS Offline-Med Acc | `k=2` Own → Prior (`ΔAUC`) | `k=4` Own → Prior (`ΔAUC`) | `k=8` Own → Prior (`ΔAUC`) |
|---|---|---:|---:|---:|---:|---:|---:|
| **`native`** | `raw_4ch_b5_dip` | `0.7408` | `0.5172` | `0.6897` | `0.4822 → 0.4985 (+0.0163)` | `0.7812 → 0.8524 (+0.0712)` | `0.8625 → 0.8550 (-0.0075)` |
| **`native`** | `raw_4ch_plus_wavelags` | `0.7693` | `0.5172` | `0.7241` | `0.5858 → 0.6065 (+0.0207)` | `0.8576 → 0.9375 (+0.0799)` | `0.8900 → 0.8850 (-0.0050)` |
| **`native`** | `virt64_inst+dip4` | `0.5624` | `0.5000` | `0.5517` | `0.4571 → 0.5133 (+0.0562)` | `0.8785 → 0.8507 (-0.0278)` | `0.9425 → 0.8850 (-0.0575)` |
| **`native`** | `virt64_caus_wave+dip4` | `0.6385` | `0.5172` | `0.6552` | `0.6509 → 0.5636 (-0.0873)` | `0.8854 → 0.8750 (-0.0104)` | `0.9425 → 0.8975 (-0.0450)` |
| **`subset_car`** | `raw_4ch_b5_dip` | `0.6968` | `0.4828` | `0.6207` | `0.5044 → 0.6805 (+0.1760)` | `0.8385 → 0.8958 (+0.0573)` | `0.8925 → 0.8000 (-0.0925)` |
| **`subset_car`** | `raw_4ch_plus_wavelags` | `0.7229` | `0.5000` | `0.6552` | `0.4334 → 0.6109 (+0.1775)` | `0.7465 → 0.8438 (+0.0972)` | `0.8700 → 0.8875 (+0.0175)` |
| **`subset_car`** | `virt64_inst+dip4` | `0.6683` | `0.5000` | `0.5862` | `0.4024 → 0.6139 (+0.2115)` | `0.9097 → 0.8611 (-0.0486)` | `0.9500 → 0.8200 (-0.1300)` |
| **`subset_car`** | `virt64_caus_wave+dip4` | `0.6599` | `0.5172` | `0.6207` | `0.6065 → 0.6834 (+0.0769)` | `0.8906 → 0.8993 (+0.0087)` | `0.9500 → 0.8275 (-0.1225)` |

#### Part 3C — Muse 2 4-Word (`combined_240`, `n=240`) & 17-Page Story (`n=17`)
| Benchmark / Ref | `raw_4ch_b5_dip` | `raw_4ch_plus_wavelags` | `virt64_inst+dip4` | `virt64_caus_wave+dip4` | Multiplicity Bound |
|---|---:|---:|---:|---:|---|
| **4-Word 5fCV `native`** | `0.2875` (69, Holm `0.3201`) | `0.3083` (74, Holm `0.1434`) | `0.3250` (78, Holm `0.0435`) | `0.3250` (78, Holm `0.0435`) | Paired McNemar vs raw4: raw `0.13122`, **Holm `0.524875`** (NS) |
| **4-Word 5fCV `subset_car`** | `0.2500` (60, Holm `0.5248`) | `0.2750` (66, Holm `0.4100`) | `0.2917` (70, Holm `0.3201`) | `0.3000` (72, Holm `0.2262`) | Paired McNemar vs raw4: raw `0.04035`, **Holm `0.242071`** (NS) |
| **4-Word LOSO-3Sess `native`** | `0.2500` (60, Holm `1.0`) | `0.3000` (72, Holm `0.3167`) | `0.2750` (66, Holm `0.8199`) | `0.2917` (70, Holm `0.4801`) | **All null** (min Holm `0.191257` across 8 arms) |
| **4-Word LOSO-3Sess `subset_car`** | `0.2042` (49, Holm `1.0`) | `0.3083` (74, Holm `0.1913`) | `0.2917` (70, Holm `0.4801`) | `0.2667` (64, Holm `0.8935`) | **All null** |
| **17-Page Story `native`** | `0.5798` (`p=0.2028`) | `0.4622` (`p=0.5994`) | `0.4454` (`p=0.56743`) | `0.4286` (`p=0.62837`) | **All 8 arms Holm `p = 1.0`** |
| **17-Page Story `subset_car`** | `0.4622` (`p=0.59041`) | `0.3361` (`p=0.91808`) | `0.4874` (`p=0.42458`) | `0.4706` (`p=0.48551`) | **All 8 arms Holm `p = 1.0`** |
