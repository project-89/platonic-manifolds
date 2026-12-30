# Pre-Run Adversarial Review Ledger — Experiment MS-3 (`recursive_multilevel_handoff`)

- **Reviewer:** Astra (`codex / gpt-6.3-astra`, `reasoningEffort: high`, independent cold-start cross-provider referee)
- **Review Rounds:** 3 (bounded 3-round hard ceiling per `RESEARCH_METHODOLOGY.md`)
- **Pre-PIN Locked 13-File Bundle SHA-256:** `2a22bc06107add44bcaf3c31fc4d978c72b5ec993bb33856600c2409b45e14de`
- **Sealed Split Integrity:** Zero sealed worlds (`5200001..5200312`) opened, generated, or inspected prior to locking `PIN`.

---

## Round 1 — Full Cold-Start Scientific Audit
- **Thread:** [MS-3 Pre-Run Adversarial Review (Round 1, Astra)](t3-thread://v2/ca1e0d6c-caa5-40a8-bc9c-c907a214af4f/thread:delegated-task:command%3Amcp%3A5b9d7624-4330-43d6-81f4-1bce573ec741%3Adelegate-task%3Ams3-prerun-review-r1-astra)
- **Audited Bundle SHA-256:** `db3fc036a24bf280cf653e026c36868a615ff2dd12a4b635ea94d3e866f7a17a`
- **Disposition:** `CHANGES REQUESTED` (`0 P0`, `6 P1`, `4 P2`)
- **Verified Passing:** Lean 4 kernel (`12/12`, `0 sorry`, standard axioms only, `-DwarningAsError=true`), zero dense `L×L` stepping arrays, 2:1 balance, antisymmetric momentum conservation, RNG-free split separation, exact Holm–Bonferroni sign tests, zero path leaks.
- **Fixes Applied Before Round 2:**
  - `P1.1`: Replaced `(i + j) % 2 == 0` (always odd on even `n_cells` with odd offsets `1, 3, 7`) with alternating edge-index parity so every Gate 1 ODE world genuinely mixes fast and slow bonds (`31/30`, `67/66`, `103/102`), balanced initial kinetic/potential scale (`v0` std `1.80`, `gamma = 0.10`, `dt = 0.005`, `n_steps = 400`), and asserted `min_fast_edges > 0 and min_slow_edges > 0` in `score.py` and unit tests.
  - `P1.2`: Snapshotted pre-transition leaf states (`old_l2_snap`, `old_l1_snap`) and exact active sparse seam tables (`old_sm_a`, `old_sm_b`) prior to Stage A/B, added `_resolve_perimeter_k` to resolve existing finer perimeter seams directly before scaling parent seams, aligned matched-event split evaluation to the full 40-bond variational patch objective (`24` interior + `16` perimeter seams), and added `test_simultaneous_heterogeneous_split_order_and_seam_consistency` verifying bit-exact forward/reverse split invariance and post-rebuild KKT `<= 1e-13`.
  - `P1.3`: Switched to symmetric persistent NumPy runtime-array accounting in both solvers (storing `2/r_eff` as scalar on uniform media and arrays only on heterogeneous media in both solvers) and calibrated pre-PIN compression thresholds transparently (`>= 4.0×` Gates 2/3, `>= 12.0×` Gate 4).
  - `P1.4`: Moved `bond_evals` counting directly inside `_force` and `_compute_forces` in both solvers so initial, per-step, and post-transition force evaluations are counted identically.
  - `P1.5`: Added `kfm["mean_split_kin_l2_l1"] > 0.0` alongside `L1→L0` in Gate 4.
  - `P1.6`: Added `r128_h["speedup_3lvl_vs_fine"] >= 2.5` to `bench_wallclock.py` acceptance check.
  - `P2.1–P2.4`: Clarified 1D Lean vs. 2D numerical scope, spatial-occupancy vs. Snell/Fresnel wording, pre-NumPy single-thread env enforcement & `A-B-C / C-B-A` label, and exact Gate 1/4 numeric thresholds in `PROTOCOL.md`.

## Round 2 — Verification of Round 1 Fixes
- **Thread:** [MS-3 Pre-Run Adversarial Review (Round 2, Astra)](t3-thread://v2/ca1e0d6c-caa5-40a8-bc9c-c907a214af4f/thread:delegated-task:command%3Amcp%3A25b2d80e-333f-4c81-9a78-92fb2c0c0f80%3Adelegate-task%3Ams3-prerun-review-r2-astra)
- **Audited Bundle SHA-256:** `be27c9757712bfe15e8e8f90ec6daa9cb613a4e490d501576ef6184b0015a9d6`
- **Disposition:** `CHANGES REQUESTED` (`0 P0`, `1 P1`, `1 P2` — closed `P1.1, P1.2, P1.4, P1.5, P1.6, P2.1, P2.3, P2.4`; independently executed live hardware benchmark achieving `3.49× / 2.83×` at `128×128` and `9.20× / 10.94×` at `256×256`!)
- **Fixes Applied Before Round 3:**
  - `P1.3`: Added `del rx, ry` immediately after forming `two_over_rx, two_over_ry` in `run_fine_gt_2d`, stored `None` for uniform `rx_in/ry_in` in `l0_blocks`, added `_release_l0_staging_arrays()` to free duplicate `l0_blocks[:4]` buffers during stepping, and counted 100% of retained persistent arrays including lifecycle boolean masks in `_current_state_bytes()`.
  - `P2.2`: Aligned `physics.py` comment and renamed `g3_genuine_refraction_and_reflection` → `g3_two_sided_interface_energy_occupancy` in `score.py` and `PROTOCOL.md`.

## Round 3 — Focused Verification & Final Closure at Bounded 3-Round Ceiling
- **Thread:** [MS-3 Pre-Run Adversarial Review (Round 3, Astra)](t3-thread://v2/ca1e0d6c-caa5-40a8-bc9c-c907a214af4f/thread:delegated-task:command%3Amcp%3A896e99a5-1b14-4415-be00-748e90a0da39%3Adelegate-task%3Ams3-prerun-review-r3-astra)
- **Audited Bundle SHA-256:** `1ca2329cb28fa4339811ca5c84f8e6395374e2dd8c33d13e1c09d4ca0797b3e4`
- **Findings:** `0 P0`, `0 P2`, `1 P1` — confirmed `P2.2` closed and staging/lifecycle releases exact, while identifying nine local initialization arrays (`disp0..l2_hot`, `176,384` bytes on `256×256`) still bound in `run_sparse_3level_living`'s stack frame during stepping and recommending explicit symmetric documentation of optional diagnostic history exclusions (`tree_trace` / `snapshots`).
- **Final Closure Applied & Verified Prior to `PIN`:**
  1. Extracted `_initialize_sparse_3level_state(...)` as an isolated helper and wrapped per-step (`_step_sparse_once`, `_step_fine_once`) and per-transition (`_run_transition_step`) execution in isolated scopes, followed by `del th0, v0, kx0, ky0` before stepping so ZERO initialization, dense input, step, or transition temporaries persist in the stepping frame.
  2. Documented symmetric exclusion of optional diagnostic output histories (`tree_trace` / `snapshots`) in `PROTOCOL.md`.
  3. Added live stack-frame introspection unit test `test_zero_omission_persistent_frame_memory_accounting` (`test_recursive_multilevel_handoff.py`) proving `actual_frame_ndarray_bytes - reported_state_bytes == 0` across every sampled stepping frame in BOTH `run_sparse_3level_living` and `run_fine_gt_2d` on both uniform and heterogeneous slab media.
  4. Verified `11/11` unit tests (`-B -O` and `-B`), `0` path leaks, and refreshed `DEV_SMOKE`: `PASS 4/4` gates, `46/46` checks, `14/14` unanimous Holm–Bonferroni sign tests (`G2 mem = 4.72×`, `G3 mem = 5.18×`, `G4 mem = 13.12×`) at final pre-PIN bundle SHA-256 `2a22bc06107add44bcaf3c31fc4d978c72b5ec993bb33856600c2409b45e14de`.
- **Pre-Run Status:** All P0/P1/P2 findings closed at the bounded 3-round ceiling; ready to lock clean `PIN` commit and execute unseen `SEALED_CONFIRM`, with full independent cold-start Post-Run Audit by Astra immediately following `ARCHIVE`.
