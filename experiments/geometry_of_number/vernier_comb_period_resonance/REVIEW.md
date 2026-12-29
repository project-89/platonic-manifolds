# Pre-Run Adversarial Review Log — Experiment `R-J12` (`vernier_comb_period_resonance`)

- **Disposition:** **`APPROVED FOR PIN`** (`P0: 0 · P1: 0 · P2: 0`)
- **Locked Pre-Run Bundle SHA-256 (`12/12` files):** `5276b4fea2821d819d13b133dd9aacdfd128663a9a0cb3e27c6fcbd540ec79ef`
- **Foundation Pin:** `1917d80260ef642eff53836c3453ae515a116980` (`12` Lean 4 declarations verified, `0 sorry`, `-DwarningAsError=true`, standard axioms `[propext, Classical.choice, Quot.sound]` only)
- **Confirmatory Seal:** Untouched prior to `PIN` (`0` seeds `>= 1900000` generated or inspected; all pre-PIN development and stress testing restricted strictly to `DEV` seeds `< 1900000`)

---

## Independent Cold-Start Pre-Run Reviews

### Round 1 — `REVISIONS REQUIRED` (`P0: 1 · P1: 2 · P2: 2`)
- **Reviewer:** Cold-start `antigravity / gemini-4-carbon` (`thought_level: "high"`, strictly read-only) — [R-J12 Pre-Run Adversarial Review (Round 1, Carbon High)](t3-thread://v2/ca1e0d6c-caa5-40a8-bc9c-c907a214af4f/thread:delegated-task:command%3Amcp%3A17260505-5c1b-4a18-88e9-8ec5b05db773%3Adelegate-task%3Arj12-prerun-review-r1-carbon)
- **Audited Bundle SHA-256:** `5ab9def6fc069fc309003c6db225e9438f4e32d9eb9ef77bd1ca01381c5b2859`
- **Findings Raised & Resolved Before Round 2:**
  1. **`[P0-1]` Missing `MILLION_HORIZON` Domain Gate in Byzantine CRT Consensus:** `solve_vernier_byzantine_consensus` did not reject out-of-horizon aliases `n_hat >= 1_000_000`, violating Lean Theorem 7's `|N - N*| < X` premise on `2/24` `DEV` worlds (`1400108`, `1400123`). **Fixed** in `physics.py` by enforcing `0 <= n_hat < MILLION_HORIZON` (`cand_score[idx] = 0.0` outside horizon) and adding an explicit regression test in `test_vernier_comb_period_resonance.py`.
  2. **`[P1-1]` Gate 4A Blind Closed-Loop Pilot Timing Controller:** Replaced world-generator residual pre-subtraction with a genuine blind sub-horizon pilot timing estimator `estimate_pilot_timing_error(y_pilot, f_pilot_ref)` (zero access to `n_super` or arm identity), actuating strobe timing identically on both `active_rescue` (shared common-mode clock jitter + residual, total variance `sigma_t^2`) and `white_jitter_control` (uncorrelated white jitter of identical marginal signal and pilot variance), while `super_horizon` runs open-loop (`dt_actuation = 0`) on the exact same common-mode timing realization.
  3. **`[P1-2]` Levelled Rivals Across Gates 2, 3, and 4 + Disclosed Gate-4 Endpoint:**
     - **Gate 2:** Removed the `cand_n[0]` handicap from `frozen_k` consensus (now uses fair `argmax(cand_score)`), matched `simple_leaky`'s `if step > 0:` guard, and upgraded glitch bursts to coherent decoy-tooth pulses so living frame-trust `clrDrift` separates cleanly from frozen/leaky controls without artificial handicaps.
     - **Gate 3:** Unified all four oscillator-bank arms (`living_multibounce_airy_clr`, `no_overtone_inhibition_clr`, `simple_leaky_multirhythm`, `frozen_k_multirhythm`) onto the exact same multi-mode peeling + joint weighted `lstsq` + alternating Airy polish + `H_inh` (`beta_eff = 0.72`, zero `+0.4` floor) architecture, isolating plasticity cleanly.
     - **Gate 4:** Computed `frozen_k_active_rescue` `k_selectivity` from the data-dependent linear demodulation response `coh[best_q] / sum(coh)` and explicitly declared `k_selectivity` in `PROTOCOL.md` Holm test 4.
  4. **`[P2-1]` & `[P2-2]` Polish:** Aligned the top-of-file module summary for Theorem 9 in `VernierCombPeriodResonance.lean` (`2 <= T`, `1 <= T, 0 <= Δf <= 1/(6T)`, overlap `>= 1/2`) and regenerated `receipt.json`; enforced `min_sep >= 0.055` between fundamentals and overtones in `worlds.py`; centered `t_bar` with `w_eff` in `_polish_single_frequency_airy`; aligned `run.py` comments.

### Round 2 — `APPROVED FOR PIN` (`P0: 0 · P1: 0 · P2: 0`)
- **Reviewer:** Cold-start `antigravity / gemini-4-carbon` (`thought_level: "high"`, strictly read-only) — [R-J12 Pre-Run Final Verification (Round 2, Carbon High)](t3-thread://v2/ca1e0d6c-caa5-40a8-bc9c-c907a214af4f/thread:delegated-task:command%3Amcp%3A6a3ab4c3-7c12-44d2-9ef8-f2a21013232e%3Adelegate-task%3Arj12-prerun-review-r2-carbon-final)
- **Verified Bundle SHA-256:** `5276b4fea2821d819d13b133dd9aacdfd128663a9a0cb3e27c6fcbd540ec79ef` (`12/12` files exact match)
- **Verification Summary:**
  - All 5 Round 1 items (`P0-1`, `P1-1`, `P1-2`, `P2-1`, `P2-2`) verified **CLOSED** with live `DEV`-seed receipts (`24/24` Gate 2 exact recovery, `24/24` Gate 3 wins, `16/16` Gate 4 wins).
  - Lean 4 proof checker (`check.py` under `-B` and `-B -O`): `VERIFIED 12 declarations, 0 sorry, standard axioms only.`, matching `receipt.json` byte-for-byte.
  - Unit tests (`-B` and `-B -O`): `7/7 OK`.
  - Smoke suite (`--smoke --workers 4`, `-B` and `-B -O`): `verdict=PASS checks=45/45 gates=4/4`, bit-identical across `workers ∈ {1, 4, 8}` and `-B` vs `-B -O`.
  - Zero local-path leaks, zero bytecode/temporary artifacts, confirmatory seeds strictly sealed.
