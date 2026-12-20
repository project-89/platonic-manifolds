# Experiment R-X16 Pre-Run Independent Adversarial Review Log

**Reviewer:** Independent cold-start adversarial referee (`codex / gpt-6.3-astra`, `reasoningEffort: high`, read-only)  
**Review Policy:** Bounded scientific pre-run review (reachable physics, Lean 4 formal soundness, causal controls, split custody, zero cross-place clue/held-site leakage, and protocol-to-evaluator parity; 3-round hard ceiling used solely because Round 2 uncovered two genuinely new reachable defects in Round 1's fixes).  
**Final Approved `pre_run_bundle_sha256` (14 files):** `cbd637815fb9722a31ef4aeab0788625673ca425ed717f5764578dea79d8696d`  
**Final Pre-Run Disposition:** **`APPROVED FOR PIN`** (`0 P0 / 0 P1 / 0 P2`)

---

## Round 1 Cold Pre-Run Review (`1 P0 / 6 P1 / 4 P2` — Revisions Required)

- **Reviewed bundle SHA-256 (12 files):** `26fcf3ede971bdac50f191dce0c95e1c965971e8de95593bee08179dbaa56c4`
- **Lean 4 (`-B` and `-B -O`):** PASS — `13` declarations verified, `0 sorry`, standard axioms `[propext, Classical.choice, Quot.sound]` only (pinned to Foundation `18f6765b378fb3f6eda61cf53f9e10a4984bac7b`).
- **Verified without defect:** Exact spectral Fréchet gradient (`max_err = 9.11e-10`), 4-symmetry invariance (`5.39e-15`), autonomous CLR signs and geometric dissipation (`< 8e-10`), upper-triangle symmetric spring updates, autonomous constants and `30/W` mobility scaling, disjointness of all 58 production seeds + 10 DEV seeds + 110 derived init/shuffle seeds, legacy Gate 5 generator parity, and `85/85` protocol-to-evaluator parity.

### Round 1 Findings & Resolutions
1. **P0-1 — Zero-shared-clues premise failed due to identical non-wrapping addition triples:**
   - *Fix:* Replaced shared `(+1, +2, +3)` clues on the compact clock in Gates 1–4 (`worlds.py`) with non-inverse coprime leaps `(+7, +11, +13, *7, *11) mod 30` (`Z_30`) and `(+11, +13, +17, *5, *11) mod 42` (`Z_42`), enforcing disjoint undirected vertex pairs `{s, d}` between open line and compact clock.
2. **P1-1 — Missing state-dependent `d(std(x))/dx` chain-rule term in the Gaussian window gradient:**
   - *Fix:* Added the exact analytic chain-rule force term in `physics.py` (`step_one_wave`) when `win_alpha > 0` and `std(x) > 1e-3`, verified against finite differences to `1.87e-10` in `test_one_wave_bridge.py`.
3. **P1-2 — Translation leave-one-out applied only at readout time, not during dynamics:**
   - *Fix:* Reserved `4` dedicated held-out correspondence sites (`wave_held_sites` / `wave_train_mask`) per world in `worlds.py`, masking all held sites strictly out of `F_wave`, `W_pair`, `dKw`, and replicate selection (`argmax F_tot`) throughout dynamics so held-site translation (`x2q_held`, `q2x_held`) is genuinely out-of-sample.
4. **P1-3 — Gate 5 schedule mismatch (`T=85` vs legacy `T=60`) and legacy `0.0` wave placeholders:**
   - *Fix:* Added matched-schedule `decoupled_rx16` (`T=85`) alongside historical legacy `decoupled_rx14` and `hand_wired` (`T=60`), setting unsupported wave/spectral fields on legacy arms to `None` with explicit evaluator checks (`score.py`, `PROTOCOL.md`).
5. **P1-4 — Lean `MonotoneOn` docstring / protocol wording overstated single-variable monotonicity:**
   - *Fix:* Tightened theorem docstrings in `OneWaveBridge.lean`, `one_wave_bridge_proof/README.md`, and `PROTOCOL.md`, and re-verified `receipt.json` under both `-B` and `-B -O`.
6. **P1-5 — Imported legacy `prime_ladder_phase` modules omitted from `BUNDLE_FILES`:**
   - *Fix:* Added `experiments/geometry_of_number/prime_ladder_phase/physics.py` and `experiments/geometry_of_number/prime_ladder_phase/worlds.py` to `BUNDLE_FILES` (`14` files total).
7. **P1-6 — Gate 4 needed an explicit absolute carrier-eigenangle recovery check and narrower spectral wording:**
   - *Fix:* Added `z42_one_wave_lam_err_le_0.15` to Gate 4 (`score.py`, `PROTOCOL.md`) and marked Fourier spectral readouts explicitly exploratory.
8. **P2-1..4 — Non-blocking clarity & accounting notes:**
   - *Fix:* Resolved alongside the P0/P1 changes, expanding the literal protocol checklist to `96` checks across `5` gates (`24/21/16/17/18`) and `26` Holm-adjusted primary paired sign tests (`8/6/6/6`).

---

## Round 2 Cold Verification Review (`0 P0 / 2 P1 / 2 P2` — Revisions Required)

- **Closed Round 1 findings:** `P0-1` (on truthful edges), `P1-1` through `P1-6`, and all Round 1 `P2` items verified closed.
- **Two genuinely new reachable defects discovered in Round 1 fixes:**
  1. **P1-A — Shuffled controls violated matched held-site isolation:** `perm_wave` permuted all `W` indices before applying the unpermuted `wave_site_mask`, moving `177/208` held clock sites into active training pairs across `52/52` shuffled production worlds.
     - *Fix:* Restricted `perm_wave` strictly to `tr_idx = np.flatnonzero(wave_site_mask)` in both `shuffled_reaw` and `frozen_kw_sham` (`physics.py`), keeping held indices fixed and isolated, and expanded `test_one_wave_bridge.py` to test isolation across `one_wave_reaw`, `shuffled_reaw`, and `frozen_kw_sham`.
  2. **P1-B — Unconditional zero-overlap claim failed after lie contamination:** `_plant_lies` could choose false destinations that accidentally recreated undirected vertex pairs `{s, d}` present in the opposite graph (`632` shared observed pairs and `104` held-vs-opposite-observed hits across `46/46` worlds).
     - *Fix:* Added `_plant_lies_disjoint` in `worlds.py` excluding opposite-graph pairs from false-destination candidates and enforced full post-contamination verification in `assert_strictly_disjoint_clues`.
  3. **P2-1 & P2-2:** Extended `g5_legacy_wave_unavailable` (`score.py`) to verify `None` across all `10` unavailable wave/spectral fields on both legacy arms; corrected `OneWaveBridge.lean` and `one_wave_bridge_proof/README.md` theorem wording and re-verified `receipt.json` under both `-B` and `-B -O`.

---

## Round 3 Final Verification Review (`0 P0 / 0 P1 / 0 P2` — **`APPROVED FOR PIN`**)

- **Verified 14-file bundle SHA-256:** `cbd637815fb9722a31ef4aeab0788625673ca425ed717f5764578dea79d8696d`
- **All remaining findings independently verified PASS:**
  - `P1-A`: `52` shuffled worlds and `16` frozen controls — `0` held-site ingress or displacement across `272` held-site checks; exact `0` wave-energy sensitivity and 5-step isolated trajectory drift (`max |Δv_held| = 2.039e-7 < 1e-6`).
  - `P1-B`: `46` production worlds and `30` DEV configurations — `0` undirected pair overlap (observed or held, truthful or contaminated), `0` cross-place held-answer exposure, and `0` lie-count errors.
  - `P2-1`: All `10` unavailable wave/spectral fields verified `None` on both legacy Gate 5 arms.
  - `P2-2`: Proof documentation matches exact Lean theorem premises and conclusions.
- **Independent receipts:** `9/9` unit tests PASS (`5.554s`), Lean 4 `check.py` PASS under both `-B` and `-B -O` (`13` declarations, `0 sorry`, standard axioms only, pinned to Foundation `18f6765b378fb3f6eda61cf53f9e10a4984bac7b`), reference stack `Python 3.11.2, NumPy 2.3.5, SciPy 1.17.0`.
- **Disposition:** **`APPROVED FOR PIN`** — cleared for clean Git `PIN` lock and confirmatory production execution.
