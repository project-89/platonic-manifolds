# Cold Adversarial Referee Audit — Pilot J1 (Multi-Human 3-Stage Brain-to-Brain-to-Language Manifold Alignment)
Date: 2026-12-04
Auditor: Fresh Cold Adversarial Referee (`80993122-2395-4dde-99c1-1c4acef1b9b5`)
Files Audited:
- `run_pilot_j1_cross_human_manifold_alignment.py`
- `results_pilot_j1_cross_human_manifold_alignment.json`

## Verdict: **PASS WITH MINOR CAVEATS (`0` P0s, `5` P1 caveats)**

Zero leakage, zero `TEST_STORIES` contamination, zero language-label leakage into Person B (`UTS02`) or Person C (`UTS03`), exact `O(d)` orthogonality (`max|R^T R - I| <= 2.8e-15`), zero NN/ML imports, and zero local-machine path leaks.

### Forensic Shifted-Calibration Null Verification (`N_cal = 8`)
- Confirmed `UTS03`'s single `T//2` draw (`z = +1.585, p = 0.0525`) is pure 1-draw sampling variance: across 10 independent random within-story calibration shifts, **`UTS02` mean `circ_z = -0.233 ± 0.862` (`20s 2w = 0.491, 80s 2w = 0.489`)** and **`UTS03` mean `circ_z = -0.060 ± 0.973` (`20s 2w = 0.501, 80s 2w = 0.504`)** — exact textbook `N(0, 1)` zero null.

### Non-Blocking P1 Caveats (Preserved Strictly in Claims)
- **P1-1 (Major scoping note & future unlock):** Because `ds003020` `.hf5` files are pre-z-scored (`var = 1.0 +/- 6e-7`), `argsort(-v_var)[:6000]` selected ~6.3% random cortex for Person B/C. That makes J1's cross-human Stage-1 sync (`z = 7.57 / 8.43`, `20s 2w = 82%`, `80s 2w = 93-98%`, ZERO language labels!) conservative—and simultaneously handicaps `J1-Nat` relative to a full supervised-voxel native decoder (`SupVox-Nat`: `z = 9.93 / 11.92`, `20s = 86%`, `80s = 98.5-100%`). Do NOT claim J1 beat a full supervised-voxel native decoder; frame accurately against same-basis native (`+22-26%` raw `tr_ccos` with zero language labels) and note full-cortex Dual-Gram SVD / brain-to-brain ISC voxel selection as an immediate zero-label Stage-1 upgrade.
- **P1-2:** At `K = 40` (80s) across 4 test stories, `N_b = 12` trajectories (`132` ordered pairs); always pair 80s with `20s` (`N_b = 58`) and `40s` (`N_b = 27`).
- **P1-3:** `Thm 2` monotone curvature-pivot is NULL across all rigid Procrustes arms (`z in [-0.48, +0.07]`) and low-`N_cal` `UTS03` (`z = -0.08 .. +1.29`; weakly positive at `cal_8`: `z = +1.77, p = 0.034`).
- **P1-4:** 2-human consensus (`UTS01+UTS02 -> UTS03`) gives a modest directional nudge in raw `tr_ccos` (`+1.5%..+2.8%`) and `20s 2w` at `cal_8` (`0.820 -> 0.826`), with slight/mixed `circ_z` differences (`8.43 -> 8.40`).
- **P1-5:** Minor logging notes (`DoubleRigidO(d)` composition through subspace projection; `M_nat`/`M_null` verified `interior=True`).
