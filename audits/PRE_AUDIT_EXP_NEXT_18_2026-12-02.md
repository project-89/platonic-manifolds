# Pre-Run Adversarial Audit — `EXP-NEXT-18` (`CONV-024`)

- **Experiment:** `EXP-NEXT-18` (`CONV-024`) — *Causal Emergence of `C5` Self-Access via Reflexive `SO(12)` Self-Monitoring, Pure-Physics `O(256)` Autoregressive Multi-Token `50,257`-Word Speech, and Curvature-Preserving Homothety `C3'` Calibration*
- **Repository:** `project-89/platonic-manifolds` (`zero_nn v0.13.0`)
- **Auditor:** Cold Read-Only Adversarial Referee Subagent (strictly read-only; zero file edits; independent code & numerical verification)
- **Date:** `2026-12-02`

---

## Round 1 Audit (`v1.0.0`, Pre-Run Dry-Run Review) — Verdict: **`REVISE`**

- **Finding Counts:** `5 P0` (Blocking) / `6 P1` (Major) / `6 P2` (Minor)
- **Strict Read-Only Verification Completed:** `0` files modified; `9/9` unit tests pass (`pytest tests/test_reflexive_self_monitoring.py`); `0` edits to all 17 earlier `zero_nn` modules; `0` writes to `foundation/`; `0` PII/local-path leaks across all 5 audited files.

### `P0` — Blocking Findings (5)

1. **`P0-1` (Float64 ULP Tie Bug in `compute_auroc_exact`):** On dry-run Fold 0, `Passive_Open_Loop` `conf_vec` is algebraically constant `0.62` (`std = 1.59e-15`), yet exact float64 equality (`s_sorted[j] == s_sorted[i]`) ranks `1e-16` monotone ULP drift against time-correlated `raw_surp`, yielding spurious `auroc_high_err = [0.2572, 0.4196]` (mean `0.3384`) instead of exact `0.50`.
   - **Required Fix:** Add explicit tie tolerance (`tol = 1e-12`: return `0.5` if `np.ptp(s) <= tol` and group ties within `tol`) + unit test with constant + `1e-15` jitter.
2. **`P0-2` (Asymmetric Shrinkage on Primary `H1c` Comparison):** `fit_autoregressive_o256_mouth` uses Wave-14 `shrink_lambda = 0.15`, whereas `fit_autoregressive_abelian_mouth` lacked `shrink_lambda` (`0.0`). Independent Fold-0 check confirmed `shrink_lambda = 0.15` improves `o256_ab` `live_seen` by `+6.6%` (`0.630 -> 0.696`) and `comp_LIVE` (`0.200 -> 0.218`).
   - **Required Fix:** Add `shrink_lambda: float = 0.15` to `fit_autoregressive_abelian_mouth` and pass identical `O256_SHRINK_LAMBDA` to both arms.
3. **`P0-3` (Additive Seed Offset `int(seed_cleanup_base) + t`):** Bypassed `SeedLedger` collision tracking for `1,059` dry-run / `~10,000+` confirmatory `C0` cleanup calls and contradicted Prereg Section 2's zero-additive-offset guarantee.
   - **Required Fix:** Derive every per-step cleanup seed via `ledger.get(...)` (zero additive integer offsets).
4. **`P0-4` (Broken `verify_seed_disjointness()` Mode Tag & `< 4%` Runtime Coverage):** Checked non-existent `"confirmatory_20fold_v21"` instead of `EXP-NEXT-17`'s actual `"confirmatory_v21"` (3-arg `derive_seed` schema) and enumerated only `42` dry-run / `366` confirmatory seeds (`< 4%` of actual runtime draws), omitting most runtime keys and including dead key `"ruler_c3a"`.
   - **Required Fix:** Enumerate the full exact runtime seed key set and actual `EXP-NEXT-17` `confirmatory_v21` / `dry_run_v21` sets, and assert at end-of-run that `set(ledger.used.keys())` is a subset of the enumerated mode seeds and disjoint from all other modes.
5. **`P0-5` (`C1'` Pre-Flight Ruler Prereg ↔ Code Contradiction + `7.5%` Abort Hazard):** Prereg specified Gaussian negative `0/3`, whereas `calibrate_c1_ruler` checks `< 2/3` (`not neg["pass"]`; dry-run already had `n_exceeds = 1`). Across `40` random seeds at `(n_rep=3, n_null=10, min_pass=2)`, positive false-failure rate was `3/40 (7.5%)`.
   - **Required Fix:** Align Prereg with `not neg["pass"]` (`< min_pass`) and increase Monte Carlo precision so positive false-failure rate is `< 1%`.

### `P1` — Major Findings (6)

1. **`P1-1` (`H2c` Offline 1D Sigmoid Readout Along `e_diff_self` + Tail Saturation & Standardization Asymmetry):** Zero leakage confirmed (`w_s` never saw `e_clear/e_strain`), but `_motor_activation_mean` evaluated `sigmoid(-6.0 * (S_arr @ e_diff_self))` offline in-sample without running `LivingMindS2Body`, suffered sigmoid tail saturation on `Abelian`/`Random_Haar`, and produced systematic negative excess (`-0.097`) on `Sham_Feedback` due to standardized Ridge vs `N(0, Cov)` direction mismatch.
   - **Recommendation:** Upgrade `H2c` to genuine out-of-fold closed-loop `SELF`-only behavioral steering triggering real live `LivingMindS2Body` `physical_c0_internal_cleanup` and measuring downstream `50,257`-word surprisal shift (and/or live `O(256)` Mouth speech shift) against distribution-matched null directions (zero hardcoded `e_diff_self` in evaluation metric).
2. **`P1-2` (`H1c` Held-Out Compositional Set Was 100% Synthetic While Live States Were Discarded):** `X_tr` and `comp_items` were synthetic draws around `Z_f`, while `55/240` (Fold 0) and `42/240` (Fold 1) real live `LivingMindS2Body` held-out states were skipped via `continue`.
   - **Required Fix:** Evaluate compositional generalization directly on real live `LivingMindS2Body` held-out states (and fit on real live episodes or disclose clearly).
3. **`P1-3` (Systematic `SO(32)` vs `SO(12)` Naming Contradiction):** Title, docstrings, and `*_so32_self_*` identifiers stated `SO(32)` while `SELF_DIM = 12` (`SO(12)`).
4. **`P1-4` (`H3c` IUT Included Algebraically-Zero `cogated_vs_abelian`):** Inconsistent with `H3a`/`H2c` exclusion of algebraically-zero controls.
5. **`P1-5` (Auxiliary `LivingMindS2Body` Calls Excluded From Oscillator Single-Lit Audit):** `train_mouth` and `C4` perturbation episodes ran live `query_recall` races not included in `rec_aud`.
6. **`P1-6` (Missing Edge-Case Unit Tests):** Needed tests for `compute_auroc_exact` with `1e-15` jitter, negative hyperbolic saddle curvature (`K < 0`), `self_dim = 12` (`SO(12)`), and matched `shrink_lambda` on `fit_autoregressive_abelian_mouth`.

### `P2` — Minor Findings (6)

1. **`P2-1`:** Prereg stated `p_holm <= 0.05` vs `exp15.apply_holm_directional` strict `< 0.05`.
2. **`P2-2`:** `H2a` keys named `c5_full64_dr2` / `H2a_canonical_full64_...` despite `OWN_ACTIVE` being `44D`.
3. **`P2-3`:** Stale comments stating `n_pool=540` / `N=540` (actual `360`) and `first 3 eps` (actual `2`).
4. **`P2-4`:** `audit_zero_argmax_ast()` omitted helper callees (`polar_hemisphere_lift`, `read_so32_metacognitive_angle`, `read_so32_confidence_signal`, `build_so32_self_rotation`).
5. **`P2-5`:** Library/local additive & unregistered seeds (`calibrate_c3_prime_intrinsic_ruler` `seed + 100 + idx_k`, `rng.integers(1, 10**8)`).
6. **`P2-6`:** Tight `C3'_intrinsic` `clifford_T2` margin at `n_pts = 360` (`max |K| = 0.334` vs `0.35` gate across `30/30` seeds).

---

## Round 2 Re-Audit (`v1.1.0`, Post-Remediation Review) — Verdict: **`PASS`**

- **Finding Counts:** **`0 P0` (Blocking) / `0 P1` (Major) / `0 P2` (Minor)**
- **Strict Read-Only Independent Verification Completed:** `0` files modified; `94/94` full `platonic-manifolds` `pytest` suite passed (`8.26s`); `0` edits to all 17 earlier `zero_nn` modules; `0` writes to `foundation/`; `0` PII/local-path hits across all 5 files; `5/5` exact SHA-256 parity between disk files and `receipts/exp_next_18_v11_dry_run.json`; `21/21` exact ordered mandatory audit key parity across Prereg ↔ Bench ↔ Receipt; `37/37` exact `WILCOXON_KEYS` parity; `0` stale `so32_self`/`full64`/`seed_cleanup_base`/`confirmatory_20fold_v21`/`540`/`first 3 eps` hits.

### Verification Summary (`17 / 17` Round 1 Findings Closed)
- **`P0-1..P0-5` (`5/5` Closed):**
  - `compute_auroc_exact` float64 ULP tie tolerance (`tie_tol=1e-12`) returns exact `[0.5, 0.5]` on `Passive_Open_Loop` (with unit regression guard on `±2e-15` monotone drift).
  - `fit_autoregressive_abelian_mouth` matches `shrink_lambda = 0.15` identically (`Mw_T = (H_in.T @ H_out)/N + lam * M_glob_T`, `max_comm_err < 1e-12`).
  - Zero additive integer seed offsets across both `bench.py` (`cleanup_seed_fn` backed by `ledger.get(...)`) and `calibrate_c3_prime_intrinsic_ruler`.
  - `verify_seed_disjointness()` loads exact `EXP-NEXT-17` seed sets (`confirmatory_v21` + `dry_run_v21` = `8,636` seeds), enumerates `100%` of `EXP-NEXT-18` keys (`49,628` conf / `5,006` dry), and confirms `runtime_unenumerated_count = 0` (`3,640` unique dry-run draws) with `0` cross-mode and `0` cross-experiment overlap.
  - `C1'` Prereg ↔ code aligned (`< min_pass`) and hardened to `n_sub=52, n_rep=5, n_null=15, min_pass=3` (independently verified `20/20 PASS` with `0` pos fails and `0` neg FPs; dry-run ruler `pos=5/5, neg=0/5`).
- **`P1-1..P1-6` (`6/6` Closed):**
  - `H2c` upgraded to genuine 3-fold episode-grouped out-of-fold closed-loop `C5(b)` behavioral steering triggering live `LivingMindS2Body` `physical_c0_internal_cleanup` (`1,440/1,440` single-lit, `0` abstains) and measuring downstream `50,257`-word ground-truth surprisal shift vs. `16` episode-circular-shifted `Y_perm` null Ridge directions (exact zero-mean exchangeability: `Reflexive = +0.0365` vs. `Sham = -0.0003`, `Abelian = +0.00002`, `Random_Haar = -0.00004`, `Passive = 0.0` nats).
  - `H1c` upgraded to 100%-live `LivingMindS2Body` end-to-end (`O256_TRAIN_EPS = 6` live train episodes/fold excluding `COMP_HELDOUT_TUPLES`, evaluated on all `240` unseen live Family 1 states/fold with zero discarded states: `live_exact = 86.2% vs 44.0%`, `comp_exact = 32.1% vs 14.9%`).
  - Unified `SO(12)`/`SO(d)` (`*_so_self_*`) naming across code, tests, and Prereg; consistent exclusion of algebraically-zero `Abelian` (`G_hol = 0.0`) from `H3c` IUT; 100% auxiliary oscillator auditing (`12,890/12,890` single-lit, `0` abstains); all 4 new edge-case unit tests passing.
- **`P2-1..P2-6` (`6/6` Closed) + `--workers` Multiprocessing Audit:**
  - All 6 minor items verified closed (`p_holm < 0.05`, `c5_active44_dr2`, comments updated, 7-helper + `d433_body.py` AST audit, zero additive seeds, `C3P_K_NN = 18` verified `29/30` across 30 random seeds).
  - Deterministic `--workers` `spawn` `ProcessPoolExecutor` verified safe (`OPENBLAS/OMP/VECLIB=1`, isolated per-fold `SeedLedger` merged in strict `0..n_folds-1` order with cross-fold collision guard; `0` diffs at `tol=1e-12` vs. `--workers 1`).

**Final Pre-Run Certification:** **`PASS` (`0 P0 / 0 P1 / 0 P2`)** — Cleared for clean pre-run git lock commit and single blind 20-fold confirmatory execution (`--confirmatory --workers 6`).
