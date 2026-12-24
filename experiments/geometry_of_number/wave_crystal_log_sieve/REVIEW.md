# Pre-Run Adversarial Scientific Review — Experiment `R-J7` (`wave_crystal_log_sieve`)

**Experiment:** `R-J7` — *Closed-Loop Wave-Crystal Co-Evolution & Logarithmic Dirichlet Scale-Wave Interference*  
**Independent Cold-Start Referee:** Gemini Neon (`thought_level = xhigh`, zero parent history)  
**Final Disposition:** **`APPROVED FOR PIN`** (`0 P0 / 0 P1 / 0 P2`)  
**Locked `pre_run_bundle_sha256`:** `4965585a14be7461f68f41287798757c57129f208c5fd2240d1bd6fdc1c0b3b3`  
**Sealed Confirmatory Worlds (`>= 1400000`):** Verified unopened prior to `PIN`.

---

## Round 1 Summary (`REVISIONS REQUIRED` — `0 P0 / 2 P1 / 4 P2`)

Independent cold-start verification confirmed:
- All `15/15` Lean 4 declarations in [`WaveCrystalLogSieve.lean`](../wave_crystal_log_sieve_proof/WaveCrystalLogSieve.lean) compile with `0 sorry` and standard axioms `[propext, Classical.choice, Quot.sound]` only against pinned `Foundation` `18f6765b378fb3f6eda61cf53f9e10a4984bac7b`.
- All 8 variational sectors `(x, y, lam, bt, K, Kw, kw, uw)` match `eval_wave_crystal_free_capital` (`1.3e-9..1.4e-7` relative central FD agreement), Stage 1 and Stage-2 handoff states are bit-identical between `closed_loop_wave_clr` and `open_loop_no_backaction_clr`, AST audit shows zero label access inside `physics.py`, tubes are randomly shuffled at world construction, train/test integers are strictly disjoint, and `44/44` literal checks in [`score.py`](score.py) match [`PROTOCOL.md`](PROTOCOL.md).

Round 1 identified two reachable baseline-fairness items (`2 P1`) and four optional polish notes (`4 P2`):
1. **`P1-1` (Gate 4 matched physical evolution durations on `shuffled_spatial_shift_clr`):** `evolve_spatial_cascade_baseline` ran at `dt = 0.16` for `(650, 125)` steps ($T_{\mathrm{ep1}} = 104.0, T_{\mathrm{ep2}} = 20.0$) instead of matching `log_dirichlet_clr`'s `dt = 0.12` and `(760, 250)` steps ($T_{\mathrm{ep1}} = 91.2, T_{\mathrm{ep2}} = 30.0$).
2. **`P1-2` (Gate 2 `repelled_irls_aff` exact `0.0` grid inclusion + continuous 1D refinement):** `gl_grid = np.linspace(-0.15, 1.25, 61)` skipped exact `0.0` (`-0.01` and `+0.0133`) without continuous refinement.
3. **`P2-1`–`P2-4`:** Update autonomous-window comments in [`physics.py`](physics.py) to `[19.0, 27.0]` / `[19.0, 20.6]` (`4750` warm steps); align Stage-2 `bond_mode_s2` variable naming; extend [`test_wave_crystal_log_sieve.py`](test_wave_crystal_log_sieve.py) central FD tests to all 8 sectors; document pre-ramp origin-pinning scope (`t in [0, 13.0]`) and Airy carrier defect suppression (`gamma_car = 0.965`) in [`PROTOCOL.md`](PROTOCOL.md).

---

## Round 2 Final Verification (`APPROVED FOR PIN` — `0 P0 / 0 P1 / 0 P2`)

All six Round-1 items were independently re-audited and verified **CLOSED**:

| ID | Finding | Resolution Verified in Round 2 | Status |
|---|---|---|---|
| `P1-1` | Gate 4 matched physical evolution durations | `evolve_spatial_cascade_baseline` accepts `dt_override`; [`run.py`](run.py) passes `dt_override=params.dt_cav` (`0.12`) and `steps_override=760 / 250` ($T_{\mathrm{ep1}} = 91.2, T_{\mathrm{ep2}} = 30.0$). | **CLOSED** |
| `P1-2` | Gate 2 `repelled_irls_aff` `0.0` grid + 1D continuous refinement | `gl_grid = np.linspace(-0.15, 1.25, 141)` (`gl_grid[15] == 0.0` exact) + 18-step golden-section continuous refinement (bracket $\le 3.5 \times 10^{-6}$). | **CLOSED** |
| `P2-1` | Autonomous-window comments in `physics.py` | Comments match `[19.0, 27.0]`, `[19.0, 20.6]`, and `4750` warm steps. | **CLOSED** |
| `P2-2` | Stage-2 `bond_mode_s2` branch naming | Stage 1 uses `bond_mode`; Stage 2 uses `bond_mode_s2` across every branch. | **CLOSED** |
| `P2-3` | Full 8-sector FD unit-test coverage | [`test_wave_crystal_log_sieve.py`](test_wave_crystal_log_sieve.py) verifies central FD across all 8 sectors under both `python3 -B` and `python3 -B -O`. | **CLOSED** |
| `P2-4` | Premise-to-code scope clarity & clean workspace | [`PROTOCOL.md`](PROTOCOL.md) documents pre-ramp Tomlinson origin-pinning and Airy carrier defect suppression; zero `results/`, zero `>= 1400000` worlds opened. | **CLOSED** |

### Locked 12-File Pre-Run Bundle Digests (`4965585a14be7461f68f41287798757c57129f208c5fd2240d1bd6fdc1c0b3b3`)

- `experiments/geometry_of_number/wave_crystal_log_sieve/PROTOCOL.md`: `1bb36ebac41477443ebea65833a072c240d933149f82c7e2f7285c4fede43dbc`
- `experiments/geometry_of_number/wave_crystal_log_sieve/REPLAY.md`: `5e19fe6c2282be7f986967deed80e49c5533190de747a2cb60191a2fba3cdd6f`
- `experiments/geometry_of_number/wave_crystal_log_sieve/__init__.py`: `a6fe31736e2d24a840e600b8c0c02039a51ae9855ae918b79080b5face7fe7ad`
- `experiments/geometry_of_number/wave_crystal_log_sieve/worlds.py`: `cd7505fc7def72fee6cea1674c263b95e23245e7599e233fa2ff5364720df90f`
- `experiments/geometry_of_number/wave_crystal_log_sieve/physics.py`: `9575cc7dee70906ef3e0a3065b5b987ac6e1dc1c6025d5f7c275ce28031cb7d0`
- `experiments/geometry_of_number/wave_crystal_log_sieve/score.py`: `ffa72a5e99db8114be586caf075989b787cf1906ef6578d2ab9069472f842174`
- `experiments/geometry_of_number/wave_crystal_log_sieve/run.py`: `0636ca3235e495fe4400d2aaea94fcf9f0245bea2d27e44315cebadb464dfcb1`
- `experiments/geometry_of_number/wave_crystal_log_sieve/test_wave_crystal_log_sieve.py`: `2523e2853a84e63da1af43afe75025ec6ab9fa31f86ede17c1a0b12f67a801d9`
- `experiments/geometry_of_number/wave_crystal_log_sieve_proof/WaveCrystalLogSieve.lean`: `d9e8a2ec83d72d9fdf2532c0af6040b2b52e2e29b06a84eb23bb2090b2c9130b`
- `experiments/geometry_of_number/wave_crystal_log_sieve_proof/README.md`: `0f78005558cf36811e8e2078132807a1d209959fe9d7c46ef73f068fa113a245`
- `experiments/geometry_of_number/wave_crystal_log_sieve_proof/check.py`: `616fbe2b205f2df3cf60e1abba7d2e09b3159f2523e848c66b116d7ac1c681a5`
- `experiments/geometry_of_number/wave_crystal_log_sieve_proof/receipt.json`: `c472fdf1ffe8275d46bc51e2feafd007fac0f93e8865cc897b3e1a6630d8a2f2`
