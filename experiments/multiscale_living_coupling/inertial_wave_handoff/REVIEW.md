# Pre-Run Adversarial Review Record — Experiment MS-2 (`inertial_wave_handoff`)

Independent cold-start pre-run scientific audit conducted by **Astra (`codex / gpt-6.3-astra`, `reasoningEffort: high`)** prior to locking the clean `PIN` commit and opening the unseen `SEALED_CONFIRM` split.

- **Final Pre-Run Disposition:** **`APPROVED FOR PIN`** (`0 P0 / 0 P1 / 1 P2` non-blocking shorthand note in code comments; protocol fully qualified)
- **Locked Pre-Run Bundle SHA-256:** `1767c5874bc8b15eee7f8d98abae460a400b0bce3c8b35c0d77c2cc7b847885d`
- **Verified Lean 4 Companion (`PROVEN (Lean 4)`):** `experiments/multiscale_living_coupling/inertial_wave_handoff_proof/InertialWaveHandoff.lean` (`8375178dd4f4cb4a95508243b10527e413745fd21cb20a635f0befb9330b38f5`), receipt `0a5c28ae9f024139fe0e2d4b7d142b31ad55562a414f3a65c229b46017d152f7`, `12/12` declarations, `0 sorry`, standard axioms `[propext, Classical.choice, Quot.sound]`, `leanprover/lean4:v4.31.0-rc1 -DwarningAsError=true` on Foundation `e62d4f1b58e6bcb5eed017b36a42bb85d20dd6e8`.
- **Pre-PIN Sealed Integrity:** Zero sealed worlds constructed or sampled prior to `PIN`. Eight Gate 2 sealed seeds (`4200101..4200108`) exposed to a derived DEV stream collision in Round 2 were permanently retired (`RETIRED_SEALED_SEEDS`) and replaced with 16 fresh untouched sealed Gate 2 worlds (`4200109..4200124`).

---

## Round 1 — Initial Full Scientific Audit (`REVISE BEFORE PIN`, `0 P0 / 4 P1 / 5 P2`)
- **Audit Thread:** [MS-2 Pre-Run Adversarial Review (Round 1, Astra)](t3-thread://v2/ca1e0d6c-caa5-40a8-bc9c-c907a214af4f/thread:delegated-task:command%3Amcp%3Afa9483ae-f59c-4af2-9ccf-1e14c9e5d96e%3Adelegate-task%3Ams2-prerun-review-r1-astra)
- **Bundle Reviewed:** `6e3d06cced2a495012d787365b7aa20567103bf4f32de1b7dbac412810ff5e85`
- **All Findings Repaired Prior to Round 2:**
  1. **`P1-1` (Closed):** Renamed `kirchhoff_passive` → `kirchhoff_kinetic_neutral`; added exact force-consistent mixed-interface mechanical energy jump accounting (`_mixed_mechanical_energy()` reporting `max_split_kin_jump`, `mean_split_kin_jump`, and `mean_split_pot_jump` separately from relative fine-patch XY savings vs. rigid); added equal-DOF `kirchhoff_full_matched_mask` counterfactual to Gate 4 so the kinetic-injection Holm test (`kneutral_erad_kn_lt_kf_mm`) has zero schedule-drift confounding.
  2. **`P1-2` (Closed):** Updated `ever_coarse[by, bx] = True` on every merge so `F → C → F → C` lifecycles match trace reconstruction identically; initialized `last_switch_step = -1` so `min_dwell_steps = 8` is enforced on the very first transition as well; added independent trace-reconstruction regression unit test `test_cfc_and_dwell_exact_trace_accounting`.
  3. **`P1-3` (Closed):** Separated Gate 2A (4 driven fluxon operating regimes `g0p05..g4p00`) from new Gate 2B (strictly isolated single-parameter pure-damping intervention holding `(th0, v0, kx0, ky0)`, `h1 = 0`, `tau = 0`, `dt = 0.05`, `n_steps = 160`, and shared split mask identical while varying ONLY $\gamma \in \{0.02, 0.25, 2.00, 14.00\}$ past the homogeneous linearized reference-lattice upper spectral bound $2\sqrt{8 J_{\text{eq}}} \approx 12.4384$).
  4. **`P1-4` (Closed):** Upgraded Lean Theorem 3 (`linear_wave_ramp_exact_kirchhoff_recovery_and_rigid_excess`) to prove full 1D discrete harmonic BVP uniqueness and ramp recovery from exterior boundary data (`Nat.strong_induction_on`), aligned Theorem 10 docstring/scope, and upgraded Gate 1 Law 3 spot witness to solve the actual 2D `_LIFT_OP_B4` / `_LIFT_ZERO_B4` operator (`law3_rec_max_err = 2.22e-16`, `law3_e_kirch_full = 3.32e-31`).
  5. **`P2-1..P2-5` (Closed):** Lightweight manifest-only `verify_split_disjointness()`, non-tautological RK4 vs. Strang dynamical integration in Law 5, and full `PROTOCOL.md` / `REPLAY.md` precision updates.

---

## Round 2 — Verification & Catch of Newly Introduced Stream Collision & Final-Merge Readout (`REVISE BEFORE PIN`, `0 P0 / 2 P1 / 2 P2`)
- **Audit Thread:** [MS-2 Pre-Run Adversarial Review (Round 2, Astra)](t3-thread://v2/ca1e0d6c-caa5-40a8-bc9c-c907a214af4f/thread:delegated-task:command%3Amcp%3A7c048a51-6e49-4798-89af-611723ec2848%3Adelegate-task%3Ams2-prerun-review-r2-astra)
- **Bundle Reviewed:** `04d4491508054370e97d593a18b1ae762644d267dad9de72190c1f9719eaabbc`
- **Newly Introduced Findings Caught & Repaired Prior to Round 3:**
  1. **`P1-1` (Closed — Derived Random-Stream Collision):** Gate 2B DEV had used `world["seed"] + 100000` (`4200101..4200108`), colliding with the first 8 reserved Gate 2 SEALED manifest seeds (`4200101..4200116`). **Repair:** Replaced every world-builder and simulator RNG with explicit domain-separated `rng_stream(seed, domain)` (`SeedSequence([seed, domain])`, domains `1 = WORLD_PARAMS`, `2 = SIM_INIT`, `3 = GATE2B_ISO`); permanently retired `4200101..4200108` (`RETIRED_SEALED_SEEDS`) and replaced Gate 2 SEALED with fresh untouched `4200109..4200124`; expanded RNG-free `verify_split_disjointness()` and unit tests to verify all `59` DEV and `135` SEALED derived `(seed, domain)` stream identities and retired-seed exclusion.
  2. **`P1-2` (Closed — Stale Terminal Bond Readout & `final_active_dof` After Final-Step Merges):** Coarse-to-fine bond projection previously ran prior to final-step merges. **Repair:** Extracted `_project_coarse_state_to_fine()` (projecting coarse phase, velocity, interior bonds, and horizontal/vertical coarse-coarse seam bonds) and invoked it after the final step's topology changes; computed `final_active_dof` directly from the returned post-transition `is_fine` mask (while preserving integration-time `mean_active_dof`); added regression test `test_final_step_merge_bond_projection_and_dof` (`8/8` tests).
  3. **`P2-1` & `P2-2` (Closed in Protocol):** Qualified $\gamma = 14.0 > 2\sqrt{8 J_{\text{eq}}} \approx 12.4384$ in `PROTOCOL.md` as the homogeneous linearized reference-lattice upper spectral bound for nonzero wavevector ($q \neq 0$) modes (noting the neutral $q = 0$ mode and evolving heterogeneous living spectrum), and documented per-split batch-average energy jump weighting (excluding on-site pinning) and `8/8` unit tests.

---

## Round 3 — Targeted Final Pre-PIN Verification (`APPROVED FOR PIN`, `0 P0 / 0 P1 / 1 P2`)
- **Audit Thread:** [MS-2 Pre-Run Adversarial Review (Round 3, Astra)](t3-thread://v2/ca1e0d6c-caa5-40a8-bc9c-c907a214af4f/thread:delegated-task:command%3Amcp%3A7378ed80-6966-49a4-b54f-9f0700d0e64c%3Adelegate-task%3Ams2-prerun-review-r3-astra)
- **Bundle Approved:** `1767c5874bc8b15eee7f8d98abae460a400b0bce3c8b35c0d77c2cc7b847885d`
- **Verified Closures:**
  - `P1-1`: `CLOSED` (`59` DEV and `135` SEALED derived stream identities, zero overlap, all 8 retired seeds excluded, verified RNG-free with RNG constructors disabled).
  - `P1-2`: `CLOSED` (`8/8` unit tests pass under both `-B -O` and `-B`, plus independent periodic-boundary live-bond final-merge probe yielding zero bond/velocity error).
  - `P2-1` & `P2-2`: `CLOSED` in `PROTOCOL.md` and `REPLAY.md` (`1` non-blocking residual `P2` shorthand note in `worlds.py:26` comment / `score.py:252` key name; does not affect physics, calculations, or verdict).
  - **Independent DEV Execution:** `PASS 4/4` gates, `46/46` checks, `14/14` independently recomputed Holm–Bonferroni sign tests (`0.015625` in Gate 2; `0.01953125` in Gates 3 & 4), `248/248` finite NPZ arrays, `3/3` SHA-256 checksums, `0` workstation path leaks, `0` `__pycache__` directories.
