# Cold Adversarial Referee Audit — Pilot H1 (Round 1)
Date: 2026-12-04
Auditor: Fresh Cold Adversarial Referee (`4c6516d8-38a1-40c2-8ff9-5687ab563d1d`)
Status: **FAIL (P0 on `H1-3`)**; **`H1-1`, `H1-2`, and `H1-4` (`spectral_ridge` curvature pivot) VERIFIED CLEAN** — `H1-3` superseded by `run_pilot_h1_v2_constellation_clean.py`.

---

## Overall Verdict: **FAIL (P0)** — Fatal `H1-3` Sign Bug (+20s HRF Misalignment) + Anti-Conservative Permutation Null; `H1-1`, `H1-2`, and `H1-4` Verified Clean with P1 Caveats

### P0 Findings
1. **P0-1 (`run_pilot_h1_tang_28story_zeronn_manifold.py:322-326`):** Sign error `+ LOCKED_TRIM_TR` instead of `- LOCKED_TRIM_TR`, shifting all `H1-3` word prototypes by `+20s` (extracting `+24..+26s` post-word instead of true `+4..+6s` BOLD HRF peak). Forensic lag sweep: true `-5` (`+5.0s`) yields `rho = +0.08668 (circ_z = 16.27)` vs buggy `+5` (`+25s`) `rho = +0.01332 (circ_z = 0.64, p = 0.2927)`.
2. **P0-2 (`run_pilot_h1_tang_28story_zeronn_manifold.py:362-368, 389-412`):** Word-label permutation null breaks shared temporal proximity and creates spurious `z ~ 3.7-4.1` on zero-signal data; pooling anchor & test word prototypes from the same 28 stories adds a `+4.1 pp` same-story temporal-proximity leak (`T/2` shifted null `2way = 0.5411`). Disjoint story split (`0..13` vs `14..27`) eliminates the leak cleanly while preserving genuine alignment (`2way = 0.6028, cos = +0.0998`).
3. **P0-3 (`run_pilot_h1_tang_28story_zeronn_manifold.py:506-521`):** `anchor_plus_csls_icp` overwrote `R_s` at every `d_step`, discarding earlier coarse annealing stages.

### P1 Findings
- `H1-2` L260 used `replace=True` (`+0.33 pp` bias at `K=40`: `0.8603 -> 0.8570` exact `replace=False`).
- `H1-4` L584-629: `sin(theta)` orthogonal deflection folds when `<u, b_u> < 0` (`13.95%` of TRs); monotone `1 - <u, b_u>` lifts `r = 0.0737 (z = 5.08)` -> `0.0927 (z = 6.59)`, and controlling for silence gaps, word count, speech rate, norms, and drift strengthens BOTH to `r = 0.0882 (z = 6.29)` and `0.0982 (z = 7.22)`.
- `H1-1`: Fold 0 is highest-scoring (`2way = 0.7586` vs All-28 pooled `0.6862`); cite All-28 pooled as headline.

### Verified Strong Claims (Zero Cross-Fold Artifact)
- `H1-1`: `spectral_ridge` `TR_ccos = 0.11978 (z = 39.08, p = 0.0005)`, All-28 `2way = 0.6862` (within-story `0.7057`, half-shift null `0.5033`); `svd_procrustes` `TR_ccos = 0.03294 (z = 33.57)`, `2way = 0.6570` (within-story `0.6676`, half-shift null `0.4994`).
- `H1-2`: `spectral_ridge` Theorem 5a matched-filter sum `K=1 (0.6568) -> K=40 (2way = 0.9805, within-story = 0.9776, exact 20-way = 0.8570, half-shift null = 0.4909)`; `svd_procrustes` `K=1 (0.6223) -> K=40 (2way = 0.9403, within-story = 0.9407)`.
- `H1-4`: `spectral_ridge` curvature pivot genuinely detects unseen narrative shifts (`r = 0.0737, z = 5.08`, strengthening to `r = 0.0882 / 0.0982` after confound residualization).
- Zero-NN & zero local path leak compliance: **PASS**.
