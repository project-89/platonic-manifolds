# M3D-26 (`tare3d01`) · Pre-Run Amendment V1 (Addressing R1 Independent Audit)

- **Status:** Pre-Run Amendment V1 — locked BEFORE executing the dual-7B Colab GPU evaluation, with ZERO access to held-out GPU outcomes and ZERO changes to the sealed 600-pair molecular cohorts, screen eligibility ledger, or frozen calibration parameters (`tare_screen_receipt.json` SHA `bbf7607886...`).
- **Trigger:** Independent Read-Only Pre-Run R1 Audit (`gpt-6.3-astra`, `xhigh`, verdict `FIX BEFORE GPU RUN` on `ab331707a9d146fd21b2b56df972dd378fceb4e4`).

---

## Summary of Pre-Run Amendments

1. **P0 — Fixed Replication Lookup Key (`tare3d_analyze.py`):**
   - Mapped `rep2_arms["tared_chiral_live"]` to seed-1 transcript arm `"tared_live"` (while keeping `"chiral_live"` for dose lookup), preventing a deterministic `KeyError` during adjudication, and added separate molecule-level exact text and exact token-ID reproducibility reporting plus an explicit `blind_mirror_identity_exact_100` flag.
2. **P1-1 — Strict 100% Reassignment Correspondence Hygiene (`tare3d_analyze.py`):**
   - Tightened `T1` deterministic correspondence hygiene from `>= 0.99` text match to **exact `100.0%` match on BOTH generated text AND generated token-ID sequences** across all 4 GPU reassignment replicates (`1,440` rows per recipient). Any discrepancy fails the confirmatory gate cleanly (`p = 1.0`).
3. **P1-2 — Valid Finite-Sample `T5b` CPU MSE Inference (`tare3d_physics.py`, `tare3d_analyze.py`):**
   - Replaced the sign-flip test on per-pair MSE differences (which required an unestablished sign-symmetry premise) with the **exact finite-sample one-sided componentwise paired MSE win-rate binomial test** (`exact_paired_mse_win_pvalue`, testing `H0: P(MSE_live < MSE_ctrl | non-tied) <= 0.50` across independent structural components, requiring ZERO symmetry or randomization-assignment assumptions), paired with the deterministic requirement `mean(MSE_live) < mean(MSE_ctrl)` and 95% component bootstrap CIs on raw mean MSE reduction and integrated transient regret over `[0, 128]`.
   - **Scope of claim:** Establishes componentwise per-pair MSE superiority with positive observed mean MSE reduction (rather than a sign-symmetric mean shift).
4. **P1-3 — Reconciled Confirmatory `T5b` Comparator Contract (`TARE3D_SCREEN_PROTOCOL.md` ↔ `TARE3D_PROTOCOL.md` ↔ `tare3d_gpu.py` ↔ `tare3d_analyze.py`):**
   - Added `t5_p2_direct_single` and `t5_p3_direct_single` (`direct_single_channel`) to `doses_bundle.npz`, `tare3d_gpu.py`, and `tare3d_analyze.py` so ALL 10 living/static/oracle/ablation arms are evaluated on BOTH CPU and downstream GPU speech.
   - Reconciled the confirmatory `T5b` baseline set identically across BOTH CPU and downstream tared speech to the **4 mandatory baselines to beat**:
     1. `prev_env_frozen` (cost of retaining the wrong prior-environment attractor),
     2. `static_uniform` (value beyond equal channel allocation),
     3. `static_live_lambda_matched` (value beyond realized regularization shrinkage),
     4. `shuffled_cal` (dependence on meaningful environmental correspondence).
   - The remaining 5 diagnostic/oracle comparators (`availability_matched_static`, `kta_static`, `direct_single_channel`, `restarted_living_clr`, `shadow_initial_gradient`) are evaluated and reported in full on BOTH CPU and downstream GPU speech without inflating or hiding comparator scope; any `T5b` pass is explicitly scoped to superiority over the 4 mandatory frozen/static/shuffled baselines above.
5. **P1-4 — Exact Stereo-Addressed Ring Cremer–Pople Puckering (`tare3d_cohort.py`):**
   - Fixed `_extract_ring_puckering_avg` to extract Cremer–Pople `(Q, |cos theta|)` on the **unique stereo-addressed ring** (`extract_stereo_blind_cores(g2)["tuples"][0]["core"]`) rather than the first qualifying ring of matching size.
   - Recomputed ONLY `B_test__cremer_pople_Q` and `B_test__cremer_pople_abs_cos_theta` on the already-sealed 600-pair cohort (correcting the 4 affected pairs `4, 14, 88, 118`), archived the superseded pre-R1 bundle & lock under `results/molecular_3d_reconstructed/tare3d01/v1_puckering_pre_r1/`, and verified bit-for-bit identity of ALL molecular feature arrays and ALL 45 original dose arrays!
6. **P2 Non-Blocking Polish Included:**
   - Clarified `Tare3DClosure.lean` Theorem 12 (`switched_clr_positive_floor`) documentation as a conditional quantitative lower bound (recompiled with `-DwarningAsError=true`, `0 sorry`, standard axioms only).
   - Made `T4` descriptive 5-way sign contingency categories strictly mutually exclusive (`partition_sum == 1.0`).
   - Added full partner-difference quantiles (`p05, p25, p50, p75, p95, max`) to pre-run orientation-blind and post-run signed dose audits, and explicitly marked `T2` shuffled-prompt-tare as `UNAVAILABLE (0/4 T2 prompts qualified)`.
