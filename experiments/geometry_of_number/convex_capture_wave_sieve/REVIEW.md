# Pre-Run Adversarial Scientific Review — Experiment `R-J11` (`convex_capture_wave_sieve`)

- **Reviewer:** Cold-Start Independent Adversarial Referee (`Gemini Neon`, `thought_level = xhigh`)
- **Review Thread:** `[R-J11 Pre-Run Adversarial Review (Round 1, Gemini Neon XHigh)](t3-thread://v2/ca1e0d6c-caa5-40a8-bc9c-c907a214af4f/thread:delegated-task:command%3Amcp%3A68bc345e-f5a4-419b-9fdf-fd8f224568ed%3Adelegate-task%3Arj11-prerun-review-r1-neon-xhigh)`
- **Locked `pre_run_bundle_sha256` (`12` files):** `829875847ead60af88bdcbb5372fd45e1686ed1ca665ce562058a4bd394e07da`
- **Disposition:** **`APPROVED FOR PIN`** (Round 1 — **`P0: 0` · `P1: 0` · `P2: 4`**)
- **Confirmatory Seal Integrity:** `0` confirmatory seeds (`>= 1800000`) opened or instantiated prior to `PIN`.

---

## 1. Plain-English Summary of Audit Outcome

Before locking the pre-run commit and opening the sealed confirmatory worlds (`>= 1800000`), a cold-start referee independently audited the `25`-declaration Lean 4 companion (`ConvexCaptureWaveSieve.lean`), the two-organ wave/crystal simulator (`physics.py`), all causal controls and common-random-numbers forks (`run.py`), split disjointness and zero-oracle boundaries (`worlds.py`), and the 56-check / 18-Holm-test statistical evaluator (`score.py`).

The candidate passed Round 1 outright (`APPROVED FOR PIN`, `0 P0 / 0 P1 / 4 P2`) with every benchmark bar from `R-J10` preserved or strictly tightened (`cloud_airy_carrier_rel_err <= 5e-5` [`10x` stricter], `zeta_rel_err <= 0.005` [`2x` stricter], `cloud83_airy_carrier_rel_err <= 1e-5`, `[5041..6889]` `band_71_83_auroc >= 0.94`, `W = 84` `tail_detach_frac <= 0.1875`).

---

## 2. Independent Verification Receipts

1. **Bundle Digest (`12` files):** Exact match `pre_run_bundle_sha256 = 829875847ead60af88bdcbb5372fd45e1686ed1ca665ce562058a4bd394e07da`.
2. **Formal Lean 4 Kernel (`-B` & `-B -O`):** `VERIFIED 25 declarations, 0 sorry, standard axioms only.` (`[propext, Classical.choice, Quot.sound]`) against clean `Foundation` `18f6765b378fb3f6eda61cf53f9e10a4984bac7b` (`ConvexCaptureWaveSieve.lean` SHA-256 `367a8ad66eae9a0712fb8c5fa0a9618e08d7f504a4f74eab4666608c4436daaf`). All 3 new R-J11 theorems (`defect_healing_reanneal_convex_unfolding_and_renucleation`, `airy_zero_dc_phase_lock_derivative_and_defect_extinction`, `sum_frequency_carrier_wobble_phase_coherence_bound`) verified non-vacuous and 1-to-1 aligned with `physics.py` and `verify_first_laws`.
3. **Unit Tests (`-B` & `-B -O`) & Zero-Leak Hygiene:** `7/7 OK` under both `python3 -B` and `python3 -B -O`; `0` `assert` statements; `0` workstation path leaks; `0` ML/NN imports; `0` oracle training pulse arrays; `0` hidden label accesses inside dynamics; `0` pairwise trial division in logarithmic/Euler readouts.
4. **Split Seals (`>= 1800000`):** `127/127` unique production seeds (`1800000..1820316`) and `75/75` unique derived cloud/shift seeds (`1857004..1880316`), `100%` disjoint from `DEV_SEEDS` (`< 1300000`) and all prior `R-J6`–`R-J10` confirmatory seeds (`<= 1780316`).
5. **Independent `DEV_SEEDS` Stress Tests:**
   - Gate-1 production-parameter ODE audit across `{56, 68, 84}` + Multi-Bounce Log-Dirichlet: `23/23 PASS` (`work_auto = 0.0`, `bal_q <= 1.82e-8`, `bal_p <= 1.17e-6`, `min_dF >= +6.07e-4`, `refine_ratio = 0.2498`).
   - Autonomous Cycle-2 cold settle `[t_bell, t_bell + t_settle]`: `max_wh = 0.0`, `bal = 1.09e-6`, `min_dF = +0.123`.
   - Airy blind carrier polishing (`24` `DEV_SEEDS`): `D = 53` `1.05e-5 -> 5.49e-7`; `D = 83` `1.36e-5 -> 7.02e-7` (`24/24` wins); `mode="simple"` degrades to `1.87e-1` (confirming CLR defect-extinction necessity).
   - Counterfactual `simple_leaky_ac` stress test granting full channel balancing (`cap_power = 0.85`) + Cycle-2 re-annealing (`DEV_SEEDS[:8]`): still `0/8` dual-multiplier locks and `mean log_prime_auroc = 0.5312` vs `1.0000` for `reannealed_rouse_warp_clr`.

---

## 3. Non-Blocking `P2` Reporting Guardrails (Preserved for Post-Run Interpretation)

1. **`P2-1` — Upper-Prime Scope of Diagnostic `prime_detach`:** `prime_detach` in `eval_log_dirichlet_chi2_sieve` tracks `p >= n_start` (`p >= 25` at `W = 56`, `p >= 35` at `W = 68`, `p >= 43` at `W = 84`), while large lower-prime detachments (`> 1.50`) appear in `any_detach` and in end-to-end `basis_f1` / `euler_4d_hard_auroc`. Post-run reporting will explicitly label pooled `48`-world `prime_detach_frac` as upper-prime (`p >= 25`) detachment and inspect full `2 <= p <= W` coordinates directly from archived `raw_arrays.npz`.
2. **`P2-2` — `simple_leaky_ac` Non-CLR Settings Disclosure:** In `physics.py`, `bond_mode != "clr"` uses unweighted channels and single-cycle Stage 1; post-run reporting will disclose this alongside the verified counterfactual confirming `simple_leaky_ac` collapses (`0.5312`) even when granted matched channel balancing and Cycle-2 re-annealing.
3. **`P2-3` — `E2EMediumShiftWorld` Defect Clearance Against `lam2`:** Random defects enforce `|cand / lam2 - round(cand / lam2)| >= 0.08` against Epoch-2 `lam2` (giving sub-ppm Epoch-2 carrier error) while leaving Epoch-1 `lam1` unscreened against near-integer random defect landings (`max_err ~ 2.3e-4`, well inside Gate 4B's `<= 5e-4` floor).
4. **`P2-4` — Companion Cycle-2 Exclusion-Amplitude Lift & `ungated_washboard_clr` Tie Rate:** Post-run documentation will explicitly note `tau(t) = tau_c_w * (1 + 1.5 * w_heal(t))` (`tau_heal_boost = 1.5`, vanishing identically on `[t_bell, t_bell + t_settle]`) alongside the other Cycle-2 schedules, and report the exact `W / L / T` tie count on Gate 2's `vs_ungated_washboard_holm` test.
