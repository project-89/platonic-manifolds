# Experiment R-X17 Pre-Run Adversarial Review Ledger

Fresh cold-start cross-model adversarial audits conducted on **Codex (`gpt-6.3-astra`, `reasoningEffort: high`)** prior to locking the clean Git `PIN` commit.

---

## Round 1 — `HOLD PIN — REVISIONS REQUIRED` (`0 P0 | 3 P1 | 3 P2`)

Audited uncommitted `13`-file bundle `2a30e57fcb45483f2c1d308fb9d6cb3f468997780b689cb3ccab487ba07e6b3a` on parent `HEAD = d1108d2dcc7283027ebc246755faddb08bbe3cab` (Foundation `18f6765b378fb3f6eda61cf53f9e10a4984bac7b`):

- **P1.1 (Held-site isolation during active window widening):** `eval_total_F`, `derivs` chain-rule gradient, and active-window carrier mobility used `np.std(x_)` across all `W` sites rather than training-only sites (`train_idx`), producing a direct first-order held-`x` directional derivative (`0.01587` main, `0.00548` shams) at `t = 66.0`.
  - **Resolution:** Restricted `mu_tr`, `sx_raw = np.std(x_[:, train_idx])`, the centered chain-rule gradient (`(x_ - mu_tr) * sm / (2 * n_tr * sx^2)`), and active-window carrier mobility `sx_vec` exclusively to `train_idx`. Added active-window (`t = 66.0`) and autonomous (`t = 82.0`) held-`x`, held-`Q`, and `Omega` isolation tests across all three wave modes in `test_adiabatic_one_wave.py`, and clarified in `PROTOCOL.md` that the holdout concerns cross-place correspondence (while within-place `F_ar`/`F_fi` include all `W` vertices).
- **P1.2 (Overstated Holm certificate wording):** `AdiabaticOneWave.lean` wording stated `11/12` wins necessarily fails Holm-6 at `0.01` and called the certificate a statistical power theorem, overlooking rank-dependent Holm step-down multipliers (e.g., `11/12` at lower rank in `R-X16` gave `p_holm = 0.006348 < 0.01`).
  - **Resolution:** Renamed and strengthened the theorem to `sign_test_holm_rank1_bounds_n24_vs_n12` certifying exact `Nat.choose` conservative rank-1 (first-step multiplier `m`, no-ties) null binomial tail bounds across `0.001` (`21/24`), `0.01` (`20/24`), and `0.05` (`19/24`) under Holm-4 vs. `11/12 > 0.01` and `12/12 > 0.001` under Holm-6 at rank 1. Updated `check.py`, `receipt.json`, `adiabatic_one_wave_proof/README.md`, `PROTOCOL.md`, and `test_adiabatic_one_wave.py`; re-verified Lean 4 (`10/10` declarations, `0 sorry`, standard axioms only) under `-B` and `-B -O`.
- **P1.3 (Undisclosed spring-floor intervention):** `K_ar = np.maximum(K_ar, 0.35)` at `t = 34.0` (matched across arms) contradicted unrestricted zero-clamp wording.
  - **Resolution:** Explicitly registered `t = T_reaw = 34.0`, `K_ar <- max(K_ar, 0.35)` in `PROTOCOL.md`, `physics.py`, `README.md`, and `raw["params_ref"]["k_reaw_floor"]` as a matched pre-autonomous external-work intervention, scoping strictly continuous-time, zero-clamp, zero-work claims to the autonomous window `[82.0, 102.0]`.
- **P2.1–P2.3 (Bundle coverage, terminology, diagnostics):** Added `experiments/geometry_of_number/prime_ladder_phase/__init__.py` to `BUNDLE_FILES` (`14` files) with ancestor `__init__.py` AST enforcement, switched `test_02` to DEV-only world instantiation (`0` pre-run production worlds instantiated, `10/10` pytest passing with `0` deselections), qualified `Z_42`'s shared `×5` operator and contamination denominator (`n_lies = round(frac_lie * n_truth)`), included both `x2q` and `q2x` in Gate 1 `refine_pred_agree`, and documented spectroscopy locations and descriptive non-inferiority margins.

---

## Round 2 — `APPROVED FOR PIN` (`0 P0 | 0 P1 | 2 P2`)

Fresh cold-start Codex (`gpt-6.3-astra`, `reasoningEffort: high`) verification against the revised `14`-file bundle:

- **Approved `pre_run_bundle_sha256`:** `3fd31f9a88e1f8ff9ba4d4b53fbb0bd083b87e7bbc3438f77b45ab2378f4f024`
- **Active-window (`t = 66`, DEV seed `1090001`) independent reproduction:** `0.0` held-`x` directional derivative, `0.0` `ΔF_wave` on held `x` and held `Q`, `0.0` direct first-stage held `x`/`Q`/`Omega` dependence across all three wave modes (`one_wave_reaw`, `shuffled_reaw`, `frozen_kw_sham`), `~10×` contraction of indirect midpoint rates from `dt = 1e-4` to `dt = 1e-5`, and `3.3e-11` agreement on training-only centered wave gradients.
- **Lean 4 formal packet (`PROVEN (Lean 4)`):** `10/10` declarations verified under both `python3 -B` and `python3 -B -O`, `0 sorry`, standard axioms `[propext, Classical.choice, Quot.sound]` only, exact receipt match.
- **Regression suite & custody:** `10 passed, 0 deselected` (`33` DEV worlds constructed, `0` production worlds), `0` path leaks, `0` `__pycache__`, `0` changes to locked `R-X16` files.
- **Recorded non-blocking P2 documentation residuals (preserved outside further bundle edits so `PIN` matches the exact approved SHA):**
  1. Introductory comment block at `AdiabaticOneWave.lean:47` / section heading at line `318` and `score.py:3` retain older introductory phrasing ("power" / retired theorem name), whereas the actual theorem `sign_test_holm_rank1_bounds_n24_vs_n12`, its docstring, `receipt.json`, `PROTOCOL.md`, and evaluator are exact.
  2. `worlds.py:74` retains the generic comment "Zero shared operators", whereas `make_disjoint_z42_world` and `PROTOCOL.md` accurately qualify `Z_42`'s shared `×5` multiplier under distinct open-line vs. modular-wrapping semantics with strict zero shared undirected pairs `{s, d}`.
