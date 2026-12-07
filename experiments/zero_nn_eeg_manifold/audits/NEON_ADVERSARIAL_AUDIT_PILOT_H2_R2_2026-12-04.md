# Cold Adversarial Referee Audit — Pilot H2 v2 (Round 2)
Date: 2026-12-04
Auditor: Fresh Cold Adversarial Referee (`e96ec9ff-9058-446a-bb7c-28eddf2f1b08`)
Status: **FAIL (P0)** — Round-1 `P0-1` (whole-cap CAR) CLOSED; uncovered **NEW P0-2** (BioSemi DC-offset + zero-pad lag boundary artifact in H2-C speech tracking) and **NEW P0-3** (Dual-GCV nullspace collapse on subject-centered balanced `D > N` regimes in H2-A). Superseded by `Pilot H2 v3`.

---

## Summary of Round-2 Findings
- **Round-1 `P0-1` CLOSED:** Verified zero spatial leakage in `resample_raw_unreferenced_to_128hz` + `apply_subset_strict_reference_and_filter`, and verified `C17 = Fpz` in `biosemi128.txt` and `ds004408` empirical correlations.
- **Zero-NN & Zero Local Path Leaks:** **PASS.**
- **NEW `P0-2` (FATAL, H2-C):** `resample_poly` zero-padded raw `~3.85e10` BioSemi DC offsets at `t=0`, and `_lag_feats` zero-padded `X_pow` (`+34.65`) with `0.0` (`-30.4 sigma` cliff on last 3 bins). Dropping `[4:-3]` (7 boundary bins) collapsed `128ch` 4 Hz speech tracking from `+0.08687` -> `-0.00119`; clean interior `[20:-20]` is null at 4 Hz across all scales.
- **NEW `P0-3` (FATAL, H2-A):** Subject-centering `K = 16` training subjects created 16 exact zero eigenvalues in $G = X X^\top$ with $\|U_{\text{null}}^\top y\| \approx 10^{-14}$ on balanced tasks; omitting `n_consumed_df = K` in dual GCV drove `alpha -> 0.1`, crashing `32ch/64ch` by `4-10 pp` (`32ch` Band5 Rest/MI `wAUC 0.649 -> 0.739` once fixed).
- **P1-A:** `within_run_halfshift_null_2way = 0.454..0.467` dips below `0.50` due to positive small-lag autocorrelation; all-nonzero-shift mean is `0.498`.
- **P1-B:** Bartlett `N_eff` weighting under 83/17 imbalance; single-subject few-shot variance.
- **P1-C:** Remove dead `surp_4hz` / `row_l2_normalize` and docstring claim of unimplemented incremental TRF.
