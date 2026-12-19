# Experiment R-X15 Pre-Run Independent Adversarial Review Log

**Reviewer:** Independent cold-start adversarial referee (`codex / gpt-6.3-astra`, `reasoningEffort: xhigh`, read-only)  
**Review Policy:** Bounded 2-round scientific pre-run review (reachable physics, Lean 4 formal soundness, causal controls, split custody, and protocol-to-evaluator parity).  
**Final Locked `pre_run_bundle_sha256`:** `cb0c0785a38d946c62946c8d6e8fb4e01ca1a9a2fa27a97fa490cc69c3304301`

---

## Round 1 Cold Pre-Run Review (`0 P0 / 3 P1 / 3 P2` — Revisions Required)

- **Reviewed bundle SHA-256:** `569d234822c26fe15e6a0cc475cdabb1dcdca16f556113d5d36d64d3f4e8bbef`
- **Lean 4 (`-B` and `-B -O`):** PASS — `14` declarations verified, `0 sorry`, standard axioms `[propext, Classical.choice, Quot.sound]` only.
- **Verified without defect:** Autonomous zero-work degree-scaled equilibrium ODE (`alpha = 0.25, beta = 12, r = 5`), strictly positive unclamped living CLR, `682` disjoint seeds across R-X11–R-X15, observed/held disjointness, R-X13/R-X14 bit-exact solver parity, deterministic NPZ writer, dirty-HEAD guards, and zero workstation path leaks.

### Round 1 Findings & Resolutions
1. **P1.1 — Gate 3 growth is not zero-work isometric and lacked a matched same-dimension perturbation control:**
   - *Fix:* Explicitly classified Gate 3's step-1200 intervention in `PROTOCOL.md` as a non-zero-work discontinuous intervention (distinct from Gate 1's exact zero-work zero-padded lift `eps = 0, Delta F = 0`); added `seed_same_dim_tangent_kick` (`physics.py`) and matched same-dimension `SO(12)` control arm `stay_kick_reaw` (`run.py`); promoted `spawn_reaw_mean_comp_vs_stay_kick_reaw` (`p_holm < 0.001, >= 0.10, ci95_lo > 0`) into Gate 3's confirmatory Holm-6 family (`score.py`, `PROTOCOL.md`); logged instantaneous discontinuous `Delta F` and `Delta G` jumps per world; pre-computed un-triggered replicates once so all five arms remain bit-identical on un-triggered replicates.
2. **P1.2 — Gate 3 bond reset weakened healthy bonds (`K > 0.80`) alongside depleted bonds:**
   - *Fix:* Replaced `K = k0` with strictly non-weakening `K_reaw[b, m] = np.maximum(K_reaw[b, m], p1.k0)` on `a* = argmin c_bar_a` only (`run.py`), logged `reaw_min_dK` and `reaw_depleted_frac`, and added mechanical Gate 3 check `reaw_monotone_non_weakening` (`min_dK >= 0.0`, bringing total literal checks to `83 = 29/16/14/11/13`).
3. **P1.3 — Galois obstruction and direct-sum causal interpretation exceeded implemented evidence:**
   - *Fix:* Narrowed confirmatory causal wording in `PROTOCOL.md` to ambient-dimension and multiplier-subgroup interventions (`SO(32)`/`SO(24)` vs `SO(12)`, `(x29, x11)` vs `(x3, x11)` on `Z_70`; unrestricted `SO(48)` vs unrestricted direct-sum-dimension `SO(14)` on `Z_105`/`Z_210`); explicitly noted that `galois_orbit_closure_lower_bound` constrains supports containing `24D`-orbit modes (`48/68 = 24` primitive order-`70` + `24` order-`35`) and does not exclude lower-order faithful realizations (such as `order-10 + order-14` in `10D subset 12D`); distinguished formal analytic witnesses from unrestricted ODE trajectories and kept Fourier divisor-spectrum metrics explicitly exploratory.
4. **P2.1, P2.2, P2.3 — Non-blocking precision notes:**
   - *Fix:* Scoped Gate 2 held-cosine wording to `SO(32)` and aligned fixed-baseline superiority wording (`PROTOCOL.md`); corrected composite `Z_30 + Z_70` limiting `alpha_crit` to `0.4854` (`0.48541817`); added distinct-prime (`List.Nodup`), positive exponent (`B_1, B_2 > 0`), and `24 + 24` orbit qualifications (`prime_cyclotomic_horizon_proof/README.md`); documented exact runtime environment (`Python 3.11.2`, `NumPy 2.3.5`, `SciPy 1.17.0`, single-threaded BLAS) in `REPLAY.md`.

---

## Round 2 Cold Verification Review (`0 P0 / 1 P1 / 0 P2` — Narrow Accounting Closure)

- **Reviewed bundle SHA-256:** `62166d2ac290f10d5f87755206c54a8a362b378c9c58fbeadb9f3be0064e5ff8`
- **Closed findings:** `P1.2`, `P1.3`, `P2.1`, `P2.2`, `P2.3` all **CLOSED**.
- **Verified receipts:** `6 passed` (`pytest`), `83/83` protocol-to-evaluator parity (`29/16/14/11/13`), Holm families `7/6/6/7`, `337/337` healthy selected bonds preserved (`min_dK = 0.0`), `4/4` un-triggered replicates bit-identical across all five arms on DEV `890002`, angular kick match within `6.67e-16`, `0` path leaks, Lean 4 `14/14` verified in `-B` and `-B -O` with unchanged proof/receipt hashes.
- **Single remaining narrow P1.1 closure requested (no further broad review required):**
  - `run.py` logged `jump_dF_kick` (with pre-intervention `K`) but omitted `jump_dF_kick_reaw` (the actual `stay_kick_reaw` arm's combined jump with `K_reaw`), and `PROTOCOL.md` line 6 described the control as matching instantaneous `Delta F` rather than angular displacement and bond intervention.
- **Exact minimal closure applied before lock (`cb0c0785a38d946c62946c8d6e8fb4e01ca1a9a2fa27a97fa490cc69c3304301`):**
  - Added `jump_dF_kick_reaw` using `eval_compact_F(Q_kick_all, R_pre, K_reaw, ...)` in `run.py` and summarized it in `score.py` (reproducing `-161.651033` on DEV `890001`, exact match to referee's recomputation `-161.651033`, alongside `jump_dF_spawn_reaw = -160.687442`).
  - Narrowed `PROTOCOL.md` line 6 to state that `stay_kick_reaw` is matched in per-vertex angular displacement (`<Q_kick, Q> = 1/sqrt(2)`) and identical depleted-bond re-awakening, with both combined `Delta F` jumps logged separately.
  - Preserved all dynamics, controls, thresholds, and `83` checks unchanged; verified `pytest` `6 passed` and `0` path leaks before locking clean `PIN`.
