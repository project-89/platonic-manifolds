# Cold Adversarial Scientific Referee Audit (Round 2): `Pilot G4 v2 / I1-v2`

**Date:** `2026-12-04`  
**Audited Script:** `run_pilot_g4_v2_audited_final.py`  
**Audited Receipt:** `results_pilot_g4_v2_audited_final.json`  
**Referee:** Independent Cold-Start Round-2 Research Referee (`154c407c-a4d1-4e34-bc6e-8e66b989074b`)  
**Verdict:** **`PASS WITH MINOR CAVEATS`** (`0` P0 blockers, `0` blocking P1s, `5` P2 caveats; `0` NaNs/Infs, `0` local path leaks, `0` Holm-Bonferroni calculation mismatches, `0` unused imports).

---

## 1. Point-by-Point Verification of Round-1 Closures

1. **R1 P0-1 Closure (True Global Homothety vs Per-Window Unit-Sphere) — CLOSED:**
   - `_raw_goldilocks_transform` genuinely bypasses `GoldilocksWhitener.transform()`'s hidden per-row L2 projection.
   - Distinctness verified across all four parts: Part A1 `14/14`, Part A2 `47/56` (remaining 9 integer-hit ties), Part A3 `14/14`, Part C `28/28` (and `global_homothety` matches `norm_mode="none"` `28/28` to 4 decimals).
   - Whole-trajectory Frobenius normalization (`||pt||_F = 1`) eliminates unequal-N shrinkage bias: independent 500-perm null on `native | dipole_inv_only` gives `homothety` means `0.5068` (Bag) / `0.4940` (MF) vs `unit` `0.5038` / `0.4950`.
2. **R1 P0-2 Closure (Clamp-Free Scale-Invariant Dual-GCV `v4`) — CLOSED:**
   - Denominator floor lowered to `1e-15` with scale-invariant `rel_grid * mean_ev`.
   - `lab_cap_64ch | rest_vs_imagery_all4runs | band5_plus_dip` restored from corrupted `alpha = 0.10, wAUC = 0.7217` to interior **`alpha = 24,941.43, int = True, wAUC = 0.7468`** (not Holm-sig).
   - All remaining `int = False` arms (`0/18` Part B, `8/28` Part A1, `53/252` Part C) forensically verified as either proper upper-bound zero-SNR shrinkage (`48` Part C MI/Rest-MI, `3` Part A1 folds) or genuine benign `D >> N` ridgeless interpolation (`5` Part C `lab_cap_64ch` EO/EC `wAUC = 0.9874`, `7` Part A1 folds; `den >> 1e-15`).
3. **R1 P0-3 & P1-4 Closure (2,000 Permutations + BLE Interp + Holm) — CLOSED:**
   - `n_perms == 2000` matches docstrings, banners, code, and JSON; zero label leakage in `_precompute_story_lopo_fold_vecs` (`0.000e+00` diff vs naive per-permutation re-whitening).
   - Exact Holm-Bonferroni across all 6 families (`0` mismatches): Part A2 `0/112` (`min p_holm = 0.0519`), Part A3 `0/56` (`min p_holm = 1.0000`).
4. **R1 P1-1, P1-2, P1-3, P1-5, P2 Closures — CLOSED:**
   - Exact chunked `C > 20` `wPLI` matches naive `C <= 20` to `2.22e-16..5.00e-16` (`4.44e-16` at `C = 64`).
   - Strict $\pi$-flip invariance verified at **`0.00e+00`** on both `C = 8` (startup self-test) and `C = 64` (independent audit), while legacy `R1` shifts by `0.1799`.
   - Matched-10D `r2_10d` vs `r1_10d` yields `1/28` Holm-sig win (`headband_arch_only_5ch | rest_vs_imagery`: `+0.0604, 16/4/0, p_holm = 0.007308`), while exposing that `r1_10d` nominally leads `r2_10d` on CAR EO/EC — proving full `dipole_inv` EO/EC gains come from **pairwise `PLV/wPLI/|iPLV|`** rather than scalar `R2` alone.
   - 2-Block Separate-Alpha Fusion (`eval_cross_subject_2block_fusion`, verified zero outer-test leakage) cures concatenation's `2/56` Holm-sig losses (`0` wins / `0` losses across `56` tests).
   - Part B `muse_only_phys_sd_acc` control isolates `sd_p` variance scaling from `w_gen_u` directional transfer cleanly.

---

## 2. Minor Caveats Disclosed (P2 — Non-Blocking)

- **P2-1:** `line 758` anchors BLE timestamps at packet-start indices (`median 79 ms` earlier than packet-end, with 23 flat tail samples `157.3s` past the last page). Independent check with packet-end shifts `native | dipole_inv_only` from `0.6387 (4/17)` to `0.7227 (6/17)` (`0/56` Holm-sig either way — confirms both v2's conservatism and the single-session 17-page fragility).
- **P2-2:** Docstring lines 16/97 mention `geomspace(1e-5, 1e5, 31)` while line 101 runs wider/finer `geomspace(1e-6, 1e6, 37)`.
- **P2-3:** 2-block inner GCV flags are not logged; startup self-test checks `C = 8` (`C = 64` verified `0.000e+00` independently).
- **P2-4:** Explicitly report remaining `int = False` counts (`8/28` Part A1, `53/252` Part C, `0/18` Part B) as non-clamp zero-SNR upper-bound or benign `D >> N` ridgeless interpolation.
- **P2-5:** Part B evaluates `N = 1` human (`60` windows) with fixed ridge `50.0` across `10D..256D`; keep all honest nulls (`A2`, `A3`, `C` 2-block, `C` homothety) visible alongside wins.

---

## 3. Verified Headline Numbers (`results_pilot_g4_v2_audited_final.json`)

- **CAR Dipole Collapse & Nematic Recovery (Lean Thm 2a–2c, Jensen-free `mean(R2)/mean(R1)`):**
  - Muse 2 EO/EC `subset_car`: `R1 = 0.1963 / 0.1658` -> `R2 = 0.5294 / 0.5558` (**`2.698x / 3.352x`**).
  - 20-Human PhysioNet across all 6 CAR montages (`4ch..64ch`): `R1 = 0.1204..0.2121` -> `R2 = 0.3024..0.5658` (**`2.422x..3.147x`**).
- **Part A1 (Muse 2 EO/EC Block-5 Guard-1):** `subset_car | dipole_inv_only` `Acc = 0.8667, AUC = 0.9211 (unit, int=True)` / `0.8333, 0.9167 (hom, int=True)`; `subset_car | bf_plus_dipole_inv` `Acc = 0.8667, AUC = 0.9256 (hom, int=False)`; `native | band5_plus_dipole_inv` `Acc = 0.8167, AUC = 0.8578 (unit, int=True)`.
- **Part A2 (Muse 2 4-Word):** `0/112` Holm-sig (`min p_holm = 0.051914`).
- **Part A3 (Muse 2 17-Page Story, 2,000 perms):** `0/56` Holm-sig (`min p_holm = 1.0000`; `native | dipole_inv_only` `MF = 0.6387, p = 0.11294`).
- **Part B (20-Human -> Real Muse 2 Live Transfer, `18/18` GCV interior):**
  - `matched_fpz_hardware_ref | band5_plus_dip`: Zero-shot **`AUC = 0.8022`** (`on = 0.5167, off = 0.7667, N_eff = 46.7`); `k=2`: `Muse = 0.6481` / `PhysSD = 0.6389` -> `Full Prior = 0.7685` (**`+0.1296` pure directional lift**).
  - `matched_4ch_car | dipole_inv`: Zero-shot **`AUC = 0.7622`**, **`online_acc = 0.7000`** (`off = 0.6667, N_eff = 60.0`); `k=2`: `Muse = 0.5833` / `PhysSD = 0.6204` -> `Full Prior = 0.6944` (**`+0.0741` directional lift**).
- **Part C (20-Human Commercial Headphones):** `r2_10d vs r1_10d` `1/28` Holm-sig (`5ch arch Rest/MI +0.0604, p_holm = 0.0073`); `concat` `0` wins / `2` Holm-sig losses; `2-block` `0` wins / `0` losses (`16ch L/R = 0.675`, `17ch F/F = 0.724`, `17ch EO/EC = 0.927`); `homothety vs unit` `0/28` Holm-sig (`20/28` positive, mean `+0.0026`).
