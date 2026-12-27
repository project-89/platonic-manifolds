# Pre-Run Adversarial Scientific Review — Experiment `R-J10` (`prefreeze_scale_wave_sieve`)

- **Final Disposition:** **`APPROVED FOR PIN`** (`0 P0 / 0 P1 / 0 P2` open after Round 2)
- **Independent Cold-Start Reviewer:** `gemini-4-neon` (`thought_level: "xhigh"`, strictly read-only, zero parent context)
- **Locked `pre_run_bundle_sha256` (`12` files):** `97ec76b204d5973127784839d85cd26a5c9e777033026f7caa84d0bb5f6de647`
- **Pinned `Foundation` Commit:** `18f6765b378fb3f6eda61cf53f9e10a4984bac7b` (`22` verified declarations in [`PrefreezeScaleWaveSieve.lean`](../prefreeze_scale_wave_sieve_proof/PrefreezeScaleWaveSieve.lean), `0 sorry`, standard axioms `[propext, Classical.choice, Quot.sound]` only)
- **Sealed Confirmatory Namespace (`>= 1700000`):** `127` unique seeds across `71` top-level confirmatory worlds — `100%` unopened prior to `PIN`.

---

## Round 1 Audit (`REVISIONS REQUIRED` — `0 P0 / 1 P1 / 3 P2`, pre-fix bundle `8cba902dd70dac8a...`)

- **Verified Clean in Round 1:**
  1. **Formal Lean 4 Proof Packet (`22/22` declarations):** Verified under both `python3 -B` and `python3 -B -O` (`0 sorry`, standard axioms only), including `prefreeze_fluid_vs_postfreeze_glass_lorentz_gradient`, `courant_optical_stability_and_rouse_unfolding_scale_invariance`, `prefreeze_channel_weighted_stiff_damped_autonomous_ascent` (term-by-term verified against `rhs_and_diss`, covering both $\eta_{u_w}(K_w)$ and $\eta_{\lambda,o}(\lambda_o, \bar{K}_w)$), `airy_half_angle_denominator_identity`, and `three_rung_horizon_ladder_53_67_83_witnesses` (`3599, 5041, 5183, 7921`).
  2. **Multi-Scale Post-Ignition Energy Balance (`W = 56, 68, 84` on `DEV_SEEDS`):** `work_auto = 0.0`, quarter-step Simpson balance `1.71e-8..1.81e-8 <= 1e-4`, production-step (`dt = 0.004`) balance `1.10e-6..1.15e-6 <= 5e-3`, `min_dF >= +6.41e-4`, `refine_ratio <= 0.2498`; Log-Dirichlet ODE `max|Ψ| = 0.5800 <= 0.85`, `bal = 2.11e-6`.
  3. **Causal Fairness, Anti-Leakage & Split Hygiene:** Verified 100% matched `r_batch` (`24` at `W=56`, `48` at `W=68`, `36` at `W=84`), `ode_seed`, `lam_cap(W)`, `g_sw(W)`, `g_flat`, `cap_power`, and `eta_lam_stiff` between `prefreeze_rouse_warp_clr` and `rj9_postfreeze_unscaled_clr`; verified `W = 84` `rj9_postfreeze_unscaled_clr` trajectories remain finite (`no NaN/inf`); verified zero oracle training pulses, zero label leakage, zero trial division in logarithmic/Euler sieving, zero bare `assert` statements, zero ML imports, and exact reconciliation of all `53` primary checks and `17` Holm–Bonferroni tests.
- **Round 1 Findings & Resolutions:**
  - **`[P1-1]` (Vacuous legacy-Courant blowup check inside `verify_first_laws`):** `physics.py` initially set `k_eff_opt = 8.0` (`W_crit = 244.8 > 112.0`), so `if w_test > (2.0 * w0 / c_opt_ref)` was never entered on `(56, 68, 84, 112)` (whereas the measured Stage-1 end-of-run conformal Hessian on `W = 56` has `eig_max ≈ 5045`, `k_eff_opt ≈ 28.4`, `W_crit ≈ 69.1 < 84`). **Fixed** by updating `k_eff_opt = 28.0` (`c_opt_ref = 1.601 < 2.0`, `W_crit = 69.94 < 84.0`, entering the blowup check at both `84.0` and `112.0`), enforcing `saw_legacy_blowup = True`, and adding an explicit `-O`-safe check in `test_prefreeze_scale_wave_sieve.py`.
  - **`[P2-1]` (Premise documentation for `cap_power = 0.85`):** Documented explicitly in `PROTOCOL.md` §1 (`cap_power = 1.0` exact equalization in Theorem 1 vs `cap_power = 0.85` damped production weighting covered directly by Theorem 12 `w_e >= 0`).
  - **`[P2-2]` & `[P2-3]` (Interior-bond positivity scope & pre-PIN clean tree):** Already scoped in `PROTOCOL.md`; all 4 DEV scout scripts in `prefreeze_scale_wave_sieve_dev/` verified `0` local-path leaks and `0` confirmatory seeds `>= 1700000` and committed cleanly in `PIN`.

---

## Round 2 Verification (`APPROVED FOR PIN` — `0 P0 / 0 P1 / 0 P2`, locked bundle `97ec76b204d59731...`)

- Re-verified `PrefreezeScaleWaveSieve.lean` (`22` declarations, `0 sorry`, standard axioms only under `-B` and `-B -O`), unit tests (`7/7 OK` under `-B` and `-B -O`), `0` local-path leaks across all `17` files, `pre_run_bundle_sha256 == 97ec76b204d5973127784839d85cd26a5c9e777033026f7caa84d0bb5f6de647`, and `4/4` in-memory mutation probes confirming `courant_legacy_blowup_ok` now catches any missing or non-destabilizing legacy Courant branch.
