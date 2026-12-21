# M3D-24 (`multisite01`) — Independent Pre-Run Audit Round 1 (`MULTISITE_REVIEW_R1.md`)

- **Reviewer:** Codex / `gpt-6.3-astra` (`reasoningEffort: xhigh`, read-only, strictly outcome-blind)
- **Thread:** `[Astra Pre-Run Independent Audit R1 for M3D-24 (multisite01)](t3-thread://v2/ca1e0d6c-caa5-40a8-bc9c-c907a214af4f/thread:delegated-task:command%3Amcp%3A896004dc-e68d-4bcd-aaa3-a0f3649351ee%3Adelegate-task%3Am3d24-astra-prerun-audit-r1-001)`
- **Verdict:** `REVISE BEFORE COMMIT 2` (`3 P0`, `5 P1`, `4 P2` — zero outcome evaluation performed)

## Summary of R1 Findings & Exact Resolutions (Verified in R2)

1. **`P0-1` (Guaranteed evaluator startup failure — `sealed_m3d23_dual7b_pins` vs `sealed_dual7b_pins`):**
   - **Fix:** Updated `multisite_analyze.py` to consume Commit-1 `sources["sealed_dual7b_pins"]` keyed by repo-relative paths and verify all `4/4` SHA-256 pins directly.
2. **`P0-2` (`G6` `Blind_2D` tie-handling contradiction — `pair_acc == 0.0` vs `0.5`):**
   - **Fix:** Preserved established M3D-22/23 tie convention (`0.5` on paired ties -> `I = 0.5`, `P = 0.5`, `R = 0.0`, `F = 0.0`), updated `multisite_analyze.py`'s `Blind_2D` verification guard, and documented it in `MULTISITE_AMENDMENT_V1.md`.
3. **`P0-3` (Non-terminating `frozen_total` shadow integration near `x_0 = 1e-10` & missing checkpoint guard):**
   - **Fix:** Added non-advancing step rejection (`t_cur + h <= t_cur` or `h <= 1e-12`), cumulative microstep/bisection caps, clean `boundary_exit` handling returning the last strictly interior well-conditioned state, and incomplete-checkpoint guards in `_eval_switch_curve`. Added regression test in `test_multisite.py` (`test_4`).
4. **`P1-1` (Required sham trajectories bypassed refinement certification; shadow condition/tolerance relaxations):**
   - **Fix:** Enabled full `256/512` refinement certification on ALL `16` `cav_sham` (`G1`) and ALL `16` `switch_sham` (`G2`, including `dIntLoss <= 1e-5`) trajectories; enforced `certified=False` whenever `run_refinement=False`; restored strict uniform `CERT_MIN_AMP = 1e-10`, `CERT_BUDGET_TOL = 1e-11`, and full `max(cond(M), max_g cond(P_{gg})) < 1e12` checks across ALL live and shadow paths.
5. **`P1-2` (Sham randomization used sign flips instead of registered component permutation):**
   - **Fix:** Replaced with exact component-block permutation + independent within-pair row-order randomization (`_component_permute_Y`), preserving exact marginal distributions, active-flip counts, spectator balance, and equal-component variances while breaking active-axis identity and row-packing orientation (`E[Y_sham | K] = 0`).
6. **`P1-3` (`RC_test_chiral` contains `11/119` mirror-equivalent enantiomers; `RC_cal_chiral` `7/60`):**
   - **Fix:** Preserved the preregistered `119`-pair aggregate and added programmatic RDKit tetrahedral-inversion classification reporting `108` genuine diastereomers and `11` enantiomers separately across all `G5` arms and parity controls (verified to reproduce Astra's exact `11/119` and `7/60` indices).
7. **`P1-4` (`G6` RMS scaling terminology — conditional readout LOOCV vs nested fold re-integration):**
   - **Fix:** Clarified as calibration conditional leave-one-component-out readout RMS (`c_rms_live_cond_loocv`, `c_rms_wrong_env_cond_loocv`) in code, disclosures, and `MULTISITE_AMENDMENT_V1.md`.
8. **`P1-5` (Sign-flip finite-sample exactness assumptions):**
   - **Fix:** Narrowed phrasing in `multisite_physics.py`, `multisite_analyze.py`, and `MULTISITE_AMENDMENT_V1.md` to state exactness holds under symmetry/exchangeability of shifted component contrasts around `threshold_delta`, complemented by intact-component bootstrap 95% CIs.
9. **`P2` Notes:** Documented pair-only reflection coverage in `MULTISITE_AMENDMENT_V1.md`, fixed `multisite_view.py` G5 table calibration-source labeling (`AC` vs `RC`), and explicitly force-tracked `cohort_bundle.npz` in Commit 2.

## Verified Independent Checks From R1 (All Passed)
- Commit-1 manifest: `15/15` exact SHA-256 matches; `39/39` cached shards matched.
- Lean 4 (`ScaleInvariantMultiSite.lean`): `13/13` theorems, `-DwarningAsError=true`, `0 sorry`, standard axioms only (`propext`, `Classical.choice`, `Quot.sound`).
- Exclusions: `4,302,593` `ik14`, `1,487,515` multiring scaffolds, `26,349` ECFP4 fingerprints; `0` historical violations (`max 0.397959`), `0` cross-split violations (`max 0.397849`), `1,565` records / `1,268` components, `2,106` molecular records verified zero CIP/parity discrepancies.
- Exact `0.0` `Blind_2D` diffs, stored mirror residuals, and `AC` `Chiral_Ring`; `MM_homo` invariance residual `3.33e-16` across `200` conformers / `150` renumberings; synthetic Schur deletion residual `4.44e-16`; analytical gradient residual `2.19e-11`; zero workstation path leaks.
