# Cold Adversarial Referee Round-2 Verification Audit — Pilot H1 v2 (`H1-3 v2`)
Date: 2026-12-04
Auditor: Fresh Cold Adversarial Referee (`b11f03eb-8856-4c20-b198-cf144beb62fa`)
Files Audited:
- `run_pilot_h1_v2_constellation_clean.py`
- `results_pilot_h1_v2_constellation_clean.json`

## Verdict: **PASS WITH MINOR CAVEATS (`0` P0s)**

All three Round-1 P0 findings (`P0-1`, `P0-2`, `P0-3`) are **100% CLOSED** with **ZERO remaining leakage or P0 bugs**, and both Zero-NN and zero local-path-leak requirements **PASS**.

### Verified Closure & Forensic Checks
1. **P0-1 CLOSED:** `tr_offset = -LOCKED_TRIM_TR` (`-5`) extracts true `+4..+6s` BOLD HRF peak; lag sweep peaks sharply at `+5.0s` (`rho = +0.09173`) vs `-15s (+0.01243)` and `+25s (+0.01117)`.
2. **P0-2 CLOSED:**
   - All-28 within-story circular-shift null (`200` draws): `obs = +0.09173`, `null = +0.00971 +/- 0.00466 -> circ_z = 17.59, circ_p = 0.00498`.
   - Zero-same-story Cross-Half Gram RSA (`G(Half A 0..13, Half B 14..27)` vs `G_lang`, `N = 392`): `obs = +0.04872`, `null = +0.00180 +/- 0.00606 -> z = 7.75, p = 0.00498` (own-mean centered `obs = +0.04925, null = +0.00015, z = 7.57`).
   - Strictly disjoint Half A (`pool_idx`, `N=196`) -> Half B (`te_idx`, `N=196`) held-out unanchored words: `N_anc=140` Direct `2way = 0.5687, cos = +0.0539` (verified against 200-draw Half-B circular shifts: `circ_z_cos = +3.57, circ_p = 0.0050`), vs `T/2` shifted Half-B null `0.5127 (cos = +0.0001)` and shuffled anchors `0.4794 (cos = -0.0129)`.
3. **P0-3 CLOSED:** `TrueAnnealed-ICP` (`d = 8 -> 16 -> 24`) propagates `R_cur` cleanly with exact `O(24)` orthogonality (`||R^T R - I||_F = 9.41e-15`).
4. **Compliance:** 0 NN/ML imports (runtime `sys.modules` verified), 0 local-machine path leaks.

### Minor P1 Caveats (Non-Blocking)
- **P1-1:** Single-seed `N_anc=5 -> 6` ICP jump is split variance; across 10 random splits the anchor curve rises smoothly (`N_anc=5: 0.517`, `6: 0.519`, `12: 0.521`, `24: 0.537`, `50: 0.558`, `140: 0.572 +/- 0.016`).
- **P1-2:** `_eval_R` uses word-label permutation `p` alongside `T/2` shift control; verified independently against 200 Half-B circular shifts (`circ_p = 0.0050` at `N_anc=50, 140` and `N_anc=12` ICP).
- **P1-3..P1-6:** Minor in-pool subspace norm asymmetry at `d=8,16`; unused `Za_24` variable at L222; minor L3 docstring text; frequency-matched (`>=3`/half) transcript filter uses zero BOLD data.
