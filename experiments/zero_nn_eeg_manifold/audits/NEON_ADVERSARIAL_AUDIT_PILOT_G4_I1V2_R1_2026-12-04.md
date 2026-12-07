# Cold Adversarial Scientific Referee Audit (Round 1): `Pilot G4 / I1-v2`

**Date:** `2026-12-04`  
**Audited Script:** `run_pilot_g4_i1v2_dipole_invariant_eeg.py`  
**Audited Receipt:** `results_pilot_g4_i1v2_dipole_invariant_eeg.json`  
**Referee:** Independent Cold-Start Research Referee (`58623983-9ce8-440e-bd01-f0c8d71aa250`)  
**Verdict:** **`FAIL` (`3` P0s, `5` P1s, `5` P2s)** — preserved permanently in public audit custody; all P0/P1/P2 findings remediated in `run_pilot_g4_v2_audited_final.py`.

---

## P0 — BLOCKING MATHEMATICAL / ALGORITHMIC DEFECTS

### P0-1: `GoldilocksWhitener.transform()` Silently Nullifies the `global_homothety` Ablation (Lean Theorems 1a–1b Untested in Parts A2 & A3)
- **Locations:** `eeg_zero_nn_physics.py:548-553`, `run_pilot_g4_i1v2_dipole_invariant_eeg.py:474-475, 576-579`.
- **Root cause:** `GoldilocksWhitener.transform(X)` already applies per-window radial unit-sphere projection (`Xw / (||Xw||_2 + EPS)`). Passing its output into `_apply_norm_mode(..., "global_homothety")` computes `rms = 1.0`, making `global_homothety` a 100% no-op identical to `per_window_unit`.
- **Receipt proof:** `48/48` Part A2 pairs and `12/12` Part A3 pairs were bit-identical between `per_window_unit` and `global_homothety`.
- **Verified impact when fixed (raw whitened `((X - mean)/std) @ W_` passed to `_apply_norm_mode`):**
  - Part A2 (`canonical_80_5fold`, `native`): `band5` `unit = 0.4250 (34/80)` vs `homothety = 0.3875 (31/80)`; `band5+dip` `0.3625` vs `0.3500`.
  - Part A3 (`story`, `native`): `dipole_phase_only` shifts from `Bag=0.6218(5/17), MF=0.7899(5/17)` to `Bag=0.5966(3/17), MF=0.8067(6/17, p_2000=0.00200)`.

### P0-2: Dual-GCV `den = max(1 - df/N, 1e-5)` Clamp Bug Triggers Catastrophic `alpha = 0.10` Collapse on `lab_cap_64ch` and Fabricates a Holm-Significant Loss
- **Locations:** `run_pilot_h2_v3_audited_final.py:137` called at `run_pilot_g4_i1v2_dipole_invariant_eeg.py:270`.
- **Root cause:** In `D >> N` (`lab_cap_64ch` `band5_plus_dip` `D = 24,734`), active Gram eigenvalues are `6,306..942,136`. At `alpha = 0.10`, exact `1 - df/N ~ 6.36e-6 < 1e-5`. Hard-clamping `den` at `1e-5` freezes `den^2 = 1e-10` while `RSS` shrinks to `6.39e-9`, artificially crashing `GCV(0.10)` from `157.85` to `63.93`.
- **Corrupted receipts:** `lab_cap_64ch | rest_vs_imagery_all4runs | band5_plus_dip` collapsed to `alpha = 0.10` across all 5 folds (`int = False`), crushing `wAUC` to `0.7217` (`p_holm = 0.046805`). Replacing the clamp with `1e-15` restores interior `alpha = 21,544.3` and lifts `wAUC` to `0.7523` (`delta = -0.0127, p_raw = 0.1327, p_holm = 1.0000`).
- **Grid-scale bug:** Unscaled `grid = np.geomspace(1e-1, 1e6, 22)` also hits lower bound `0.10` after dividing `X` by `rms_tr ~ sqrt(D)` (including 7/24 Part A1 arms).

### P0-3: Permutation-Count Misrepresentation + Multiple-Testing Failure on Muse 2 Story (`0.790, p = 0.005`)
- **Locations:** `lines 25, 519, 520` claimed `1,000-permutation nulls`, while `line 611` ran only `200` permutations (`p_min = 1/201 = 0.005`).
- **Multiplicity:** 48 (24 unique) unadjusted story tests. Independent 2,000-permutation audit on `native | dipole_phase_only | MF = 0.7899`: `p_raw = 0.00300`, `p_holm24 = 0.072 > 0.05`; 16 cyclic shifts: `cyc_mean = 0.5000`, `cyc_p = 1/17 = 0.0588`.

---

## P1 — CRITICAL METHODOLOGICAL CAVEATS & CONFOUNDS

1. **P1-1 (Dimensionality Confound in `dipole_only_vs_r1_only`):** `r1_only` is 10D global scalars vs `dipole_only` `84D..18,174D` pairwise matrices; largest win occurred on `muse_4ch_fpz_ref` where `R1` did NOT collapse. Must add matched-dimension **10D `r2_nematic_only`**.
2. **P1-2 (Signed `iPLV` Not $\pi$-Flip Invariant):** `sin((phi_j + pi) - phi_k) = -sin(phi_j - phi_k)` is $Z_2$-equivariant, not invariant. Replace with `|iPLV|` for strict $\pi$-flip invariance (verified numerically).
3. **P1-3 (Part C Motor Imagery Isotropic Concatenation Penalty):** `0/56` significant upgrades; `B5+Dip` significantly hurt `16ch/17ch/64ch` L/R & F/F motor imagery because stacking `1,110–18,174` low-SNR phase pairs onto `band5` under one isotropic scalar `alpha * I` over-shrinks `band5` ERD weights.
4. **P1-4 (Muse 2 Story BLE Timestamp Skew & Fragility):** `np.linspace` over bursty BLE `raw_timestamps` had `max|skew| = 0.273s`; true interpolated timestamps drop `native | dipole_phase_only | MF` from `0.7899 -> 0.7563 (4/17)` and `band5+dip | MF` from `0.7563 -> 0.6975`. Tiny `n = 1` support on 14/17 folds; collapses under `subset_car` (`0.5630, p = 0.239`).
5. **P1-5 (Part B Live Transfer):** `matched_fpz` zero-shot online accuracy stays at chance (`0.483–0.517`) despite AUC lift (`0.739 -> 0.798`); only `matched_4ch_car | dipole_only` achieves non-trivial uncalibrated online accuracy (`0.650, AUC = 0.738, N_eff = 60.0`). `sd_p` vs `sd_m` confounds variance stabilization with directional prior transfer in few-shot `k = 2`.

---

## VERIFIED PASSING ITEMS & P2 POLISH

- Exact `R1`, `R2_nematic`, `PLV`, `wPLI` parity with `eeg_neural_v05.py` (`2.22e-16`), exact CAR `R1` collapse (`0.12–0.21`) vs `R2` recovery (`0.30–0.57`, `2.5x–3.6x`), subset-strict referencing, clean Muse EO/EC block-5 guard-1 CV (`<0.04%` tail leakage; per-window filter confirms `AUC = 0.871`), exact Pilot I1 / H2 v3 baseline parity, and `0` local path leaks.
- **P2:** Remove unused `muse_engine` import/false hum-safe comment; fix `r2_over_r1_ratio` Jensen aggregation; log Part A1 GCV alphas/interior; note filter-order difference vs `eeg_neural_v05.py`; correct multiplicity across Part A2/A3/C.
