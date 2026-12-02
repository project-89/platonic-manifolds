# EXP-NEXT-20 (CONV-026, v1.0.2) — Independent Cold Pre-Run Adversarial Audit Trail

- **Date:** 2026-12-02
- **Experiment:** `EXP-NEXT-20` (`CONV-026`, `zero_nn v0.15.0`)
- **Auditor:** Independent Cold Read-Only Adversarial Auditor (`self`, conversation `bcaf12ae`)
- **Final Pre-Run Verdict:** **`PASS (0 P0 / 0 P1 / 0 P2)`** (Round 1 `0 P0 / 3 P1 / 2 P2` -> Round 2 `0 P0 / 0 P1 / 0 P2`)
- **Locked Pre-Run SHA-256 Hashes (`v1.0.2`):**
  - `../foundation/.../d435_body.py`: `26f57a19118b8d6a23fabe0e6c702fff22b656f90348dd2bafcc8c58b6101f10`
  - `zero_nn/hierarchical_npd_10k.py`: `a9edd69a783572df696394484dd009f67e9ee6a55583b3fdf388b9e9816c2844`
  - `zero_nn/spontaneous_organogenesis.py`: `abe4d76d69b80f963dd4ecb726f9d721cfe934fcf73d55534629fb6fa9509b0a`
  - `experiments/exp_next_20_10k_oscillators_and_sparse_npd/PREREGISTRATION_EXP_NEXT_20_EXEC.md`: `c713fa39a9b2df59f772ac7898a2de963a8dc3098b7e775ce2c2cf624c44ba6a`
  - `receipts/exp_next_20_v102_dry_run.json`: `1e2369dd51d76fd7811aaed0dd10046e28906dcdb7dad1032911761e7feeed4e`

---

## Round 1 Verdict & Findings (`v1.0.1`)

**VERDICT: `FAIL (0 P0 / 3 P1 / 2 P2)`**

### P0 Findings (0)
None. Core scientific methodology, non-circularity (`H2b`), strict zero-leakage `cue0` (`H2c`), matched/fair baselines across all 9 hypotheses, Scaling Laws #1 & #2 physics, AST zero-`argmax` (`2,169` lines of `d435_body.py` + `12` physical functions across `spontaneous_organogenesis.py` and `hierarchical_npd_10k.py`), zero ML imports, read-only `Foundation`, cryptographic seed disjointness (`0` overlap across `conf`, `dry`, `EXP-NEXT-17`, `EXP-NEXT-18`, `EXP-NEXT-19`; `0` rogue seeds), PII hygiene, and receipt arithmetic all passed independently.

### P1 Findings (3)
1. **P1-1 (`PREREGISTRATION_EXP_NEXT_20_EXEC.md:47`):** Wrong `H1c` shocked/unshocked energy fractions stated as `30/64` and `34/64` instead of exact `(10 + 10 + 8)/64 = 28/64` (`43.75%`) for Organs `0..2` and `(8 + 8 + 8 + 6 + 6)/64 = 36/64` (`56.25%`) for Organs `3..7`.
2. **P1-2 (`PREREGISTRATION_EXP_NEXT_20_EXEC.md:33`, `bench_exp_next_20_10k_oscillators.py:37-41`):** Unarchived `--workers 6` vs `--workers 1` parity claim; required adding `MKL_NUM_THREADS=1` & `NUMBA_NUM_THREADS=1` before `import numpy`, archiving a `--dry-run --workers 2` vs `--workers 1` bit-exact parity receipt inside `receipts/`, and aligning preregistration wording.
3. **P1-3 (`PREREGISTRATION_EXP_NEXT_20_EXEC.md:19,68-73`):** `H3b` mechanism candor gap — independent live Fold-0 diagnostic confirmed `auto_adaptive` cures `fixed90` (`0.000 -> 1.000`, `100% 1-lit`) specifically by extending integration to unmodified `d435_body.py`'s `adaptive_t_max = 180` (`T = 9.00`, `mean_t_stop == 180.0`) rather than early halting at `t < 180`, because equilibrium `lit_p ≈ 0.43–0.53 < adaptive_theta_settle (1.0)` and `d435_body.py`'s optional early-halting `dom_frac` sensor sums `p` over all `10,240` oscillators (`dom_frac ≈ 0.91 < 0.98`, independently corroborating Scaling Law #1 while `d435_body.py`'s ODE itself remains strictly lit-only). Required an explicit candid *Physical Mechanism Note* in `PREREGISTRATION_EXP_NEXT_20_EXEC.md`.

### P2 Findings (2)
1. **P2-1 (`zero_nn/hierarchical_npd_10k.py:257-266`, `PREREGISTRATION_EXP_NEXT_20_EXEC.md:16,57`):** Explicitly distinguish transient $O(M K_2) = 20.97\text{ MB}$ (`40×` smaller than `838.86 MB` dense $J$) recruitment buffer from steady-state compressed `~0.55 MB` (`> 1,500×` smaller) live SciPy CSC runtime RAM footprint.
2. **P2-2 (`bench_exp_next_20_10k_oscillators.py:488-496`, `PREREGISTRATION_EXP_NEXT_20_EXEC.md:18,65`):** Upgrade `bank_is_shocked` read-only audit mapping to 1-to-1 Hungarian matching (`linear_sum_assignment`) with symmetric `calls_shocked`/`n_1lit_shocked` in `h1c_open_audit`, and refine `H3a` occupancy wording to `62.5% nominal 10K write load (~58.6% / ~6,000 live active slots)`.

---

## Round 2 Verdict & Closure Verification (`v1.0.2`)

**VERDICT: `PASS (0 P0 / 0 P1 / 0 P2)`**

| Round 1 ID | Verified `v1.0.2` State | Status |
|---|---|---|
| **P1-1** | `PREREGISTRATION_EXP_NEXT_20_EXEC.md:47` corrected to `28/64` (`43.75%`) / `36/64` (`56.25%`) | CLOSED |
| **P1-2** | `MKL_NUM_THREADS=1` & `NUMBA_NUM_THREADS=1` added before `import numpy`; `receipts/exp_next_20_v102_parity_check.json` verified (`workers=[2,1]`, `1,245` fields compared, `max_abs_diff = 0.0`, `0` diffs `> 1e-12`, `parity_pass = true`); preregistration aligned | CLOSED |
| **P1-3** | Explicit candid `H3b` *Physical Mechanism Note* added at `PREREGISTRATION_EXP_NEXT_20_EXEC.md:19,70` disclosing `mean_t_stop = 180.0` (`adaptive_t_max = 180`), `lit_p < 1.0`, `O(M)` noise in `d435_body.py`'s `dom_frac` sensor, and symmetric `adaptive_settle=True` horizon on `melted_055` & `frozen_098` | CLOSED |
| **P2-1** | Transient `20.97 MB` (`40×`) recruitment buffer vs `~0.55 MB` (`> 1,500×`) live CSC steady-state runtime RAM explicitly documented in `zero_nn/hierarchical_npd_10k.py:257-262` and `PREREGISTRATION_EXP_NEXT_20_EXEC.md:16,57` | CLOSED |
| **P2-2** | `bank_is_shocked` upgraded to `linear_sum_assignment` with symmetric `h1c_open_audit` (`72/120` exact across all non-flat arms, `0.0` numerical drift vs `v1.0.1`); `H3a` wording refined to `62.5% nominal 10K write load (~58.6% / ~6,000 live active slots)` | CLOSED |

### Round 2 Independent Verification Summary
- **3-Way SHA-256 Lock Alignment (Disk == `v102_dry_run` == `v102_parity_check`):** `100% PASS`
- **AST Zero-`argmax` & Zero-ML Re-Audit:** `2,169` lines (`d435_body.py`) + `12` physical functions (`0` violations); `0` banned ML imports
- **PII / Local-Path Scan (All 10 Files & 4 Receipts):** `0` hits
- **Preserved Prior Receipts & Zero Regressions:** `v10` & `v101` untouched; `0` diff on all `19` earlier `zero_nn` modules; `../foundation` read-only `HEAD = 77922a3ddee6a12ce9dc0f84d1853a28c83b7835` unchanged; unit tests PASS

**Clearance:** Cleared for clean pre-confirmatory lock commit (`git_dirty_pre == False`) and blind 20-fold `--confirmatory --workers 6` execution.
