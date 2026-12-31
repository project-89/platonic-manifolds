# Experiment MS-4 Pre-Run Adversarial Audit Record (`REVIEW.md`)

Independent, cold-start cross-provider pre-run scientific and formal audit of **Experiment MS-4** (`multiscale_3d_living_waves`) conducted prior to committing the clean `PIN` and opening `SEALED_CONFIRM` (`6,200,000 .. 6,299,999`).

- **Independent Referee:** Codex `gpt-6.3-astra` (`reasoningEffort: xhigh` on R1 & R2; `high` on tightly scoped R3 verification)
- **Final Pre-Run Disposition:** **`APPROVED FOR PIN` (`0 P0 · 0 P1 · 0 P2`)**
- **Locked 13-File `pre_run_bundle_sha256`:** `98f7abcc92d52130aa7484408e6f8c173d4a7fa9cb6e77d48cf9b0c1cc33e59d`
- **Lean 4 Proof SHA-256 (`Multiscale3DWaveHandoff.lean`):** `9511809a8cb270e494ab6256423138f6107215e2d4d544c0dfd525e76f3ea37d` (`10/10` declarations, `0 sorry`, `-DwarningAsError=true`, standard axioms `[propext, Classical.choice, Quot.sound]` only)
- **Lean 4 Receipt SHA-256 (`receipt.json`):** `0e10d66a3fd579af9634705ad20d5b04d8f16ab8d9d9f33580c85281de938c74` (verified on `Foundation @ 36afff400ce929cda658c86b19389b1cd113ab7e`, strict descendant of `9e20029718ac767e61c6493925d8ace924d93462`, `11/11` upstream hashes unchanged)

---

## Round 1 Audit (`CHANGES REQUESTED` — `2 P0 · 8 P1 · 5 P2`)

Pre-revision bundle SHA-256: `bbd3777bc24496e12bffbe555839b13d79d43de83f78764ff5a3575257a601a5`.

1. **`P0-1` (Closed in R2):** The initial spherical lens endpoint searched `[lens_cx + 0.3R, lens_cx + 2.2R]` at `n_steps = 156, r_slow = 10.5`, capturing an internal hotspot (`x = 34` inside `cx = 32, R ≈ 7.2`) while exterior-only gain on `6100350` was `0.268×` (preserved as an honest pre-audit negative in `PROTOCOL.md`), and the no-lens control omitted matched 3% initial bond noise.
   - **Fix:** Restricted `measure_3d_lens_focus` and `_measure_3d_lens_focus_sparse_box` strictly to exterior fast-medium voxels (`x >= floor(cx + R) + 1` AND `(x-cx)²+(y-cy)²+(z-cz)² > R²`), applied identical fractional bond noise `(nx_f, ny_f, nz_f)` to both media, introduced pre-registered exit window `focus_window_steps = [204, 212, 220, 228, 236, 244]` (`r_slow = 12.5, n = 1.465, lens_cx = 29, x0 = 16, R ∈ [8.8, 9.6]`), and normalized against the global full-volume peak of the no-lens control.
2. **`P0-2` (Closed in R2):** Solver-local scratch arrays, caller dense initial arrays, Gate 4 dense gauge arrays, and `record_schedule=True` schedule copies lingered in `run_sparse_3level_living_3d`'s stack frame outside `SparseOctreeState3D.persistent_nbytes()`.
   - **Fix:** Isolated live stepping inside `_evolve_sparse_3d` (holding only `state`; zero caller dense arrays) with short-lived `_sparse_step_3d` / `_sparse_adapt_3d`, replaced Gate 4's dense gauge array with compact scalar `FaultSpec3D`, isolated dense GT symmetrically in `_evolve_fine_gt_3d` + `_fine_step_3d`, separated free-running primary runs (`record_schedule=False`) from matched-schedule extraction, and upgraded `test_03` to verify `0`-byte discrepancy across BOTH `SparseOctreeState3D` AND `inspect.currentframe().f_back.f_locals` (distinct backing pointers).
3. **`P1-1` (Partial in R2 → Closed in R3 as `P1-A`):** Surviving `L0` patches and initial `L0` patches fell back to `medium.k_eq_fast` when forming new mixed seams in `legacy_scalar`.
   - **Fix:** Vectorized `np.bincount` surviving/merging patch averages in `_apply_topology_update_3d` (R2) AND exact initial `init_l0_alpha` / `init_l0_kscalar` from `4×4×4` interior `kx0, ky0, kz0` in `_build_initial_sparse_state_3d` (R3, regression `test_11`).
4. **`P1-2` (Closed in R2):** Merging the final active `L0` patch (`n_p -> 0`) crashed indexing empty `l0_init_alpha`/`l0_init_kscalar`.
   - **Fix:** Explicit `if n_p == 0:` guards in `_cell_alpha` / `_cell_kscal` + regression `test_09` reproducing Astra's exact `32³` single-site velocity decay & re-split.
5. **`P1-3` (Closed in R2):** Lean Theorem 5 assumed zero interior Kirchhoff residual rather than constant Lagrange multiplier `λ` for the implemented `65×65` mean-constrained KKT lift.
   - **Fix:** Generalized `weighted_3d_dirichlet_kirchhoff_variational_optimality` to arbitrary constant `lam : ℝ` and zero-sum admissible perturbations `∑_{v ∈ I} u v = ∑_{v ∈ I} u* v`.
6. **`P1-4` (Closed in R2):** Theorem 4 commentary overstated coupling-ratio invariance as refractive-index invariance under nonlinear `√(log I_0(K))`.
   - **Fix:** Restricted formal claim cleanly to coupling-ratio scale invariance (exact wave-speed ratio at rest `α_c = 1`).
7. **`P1-5` (Closed in R2):** Coupled living-bond integrator was 1st-order (`0.498`) due to post-drift phase evaluation and forward-Euler coarse modulation.
   - **Fix:** Time-symmetric Strang Velocity-Verlet + midpoint-phase RK2 CLR (`th += 0.5*dt*v` → RK2 on `k_edge`, `alpha_coarse`, `k_scalar_coarse` → `th += 0.5*dt*v`) across dense, sparse, and Gate 4B solvers; verified `0.2497–0.2500` `O(dt²)` convergence jointly in `θ, v, K` (`test_10`).
8. **`P1-6` (Partial in R2 → Closed in R3 as `P1-B`):** Constant twist decoy had nonzero torus holonomy and equilibrium init tested retention rather than healing; on block-boundary fault `g4_seam3d_6100403` (`fx = 15`), sparse init missed `bx = 4` and lost the `0.50 K*` pre-bruise.
   - **Fix:** True periodic zero-holonomy pure-gauge decoy `A_x = χ(x+1) - χ(x)` (`decoy_holonomy_err == 0.0`) + matched pre-bruised `K_0 = 0.50 K*` on both fault & decoy + Lean Theorem 8 pure-gauge healing drift (R2), plus symmetric incident-bond gradient/bruising init in `_build_initial_sparse_state_3d` refining BOTH bordering blocks `bx = 3, 4` at `t = 0` (R3, regression `test_12`).
9. **`P1-7` (Closed in R2):** Work counter omitted initial and post-rebuild force evaluations.
   - **Fix:** Counted every force call (init + steps + rebuilds) on both solvers and labeled explicitly as force-edge evaluation compression (`>= 20.0×`), with `bench_wallclock.py` for full wall-clock cost.
10. **`P1-8` (Closed in R2):** Gate 3B unanimous requirement and Gate 4A sparse rigid pairing mismatched `PROTOCOL.md`.
    - **Fix:** Explicitly required `losses == 0` on both Gate 3B legacy tests; serialized `rigid_drop_sp` and used it for both Gate 4A effect size and Holm sign test.
11. **`P2-1..P2-5` (All Closed in R2/R3):** Explicit `L0-L1` mixed-seam reconstruction in `_reconstruct_fine_field_3d` AND `_measure_3d_lens_focus_sparse_box`; corrected grading terminology to one-level (`4:1`); explicitly registered the 4 gate-level Holm families (`5, 2, 3, 3`); tightened directional Fresnel and endpoint-damping descriptions.

---

## Round 2 Audit (`CHANGES REQUESTED` — `0 P0 · 2 P1 · 2 P2`)

Bundle SHA-256: `309f0f4ec6f96fac31df2d816a3647a24257408989dd383c4b780d89ed5e41f1`.
Closed `P0-1`, `P0-2`, `P1-2`, `P1-3`, `P1-4`, `P1-5`, `P1-7`, `P1-8`, `P2-1..P2-5`; identified two remaining reachable initialization defects (`P1-A` initial `L0-L1` fallback in `legacy_scalar`; `P1-B` block-boundary `fx = 15` pre-bruise loss in `g4_seam3d_6100403`) plus minor local focal callback note (`P2-2`). Both `P1-A` and `P1-B` plus `P2-2` were fixed and guarded with regression tests `test_11` and `test_12`.

---

## Round 3 Final Verification (`APPROVED FOR PIN` — `0 P0 · 0 P1 · 0 P2`)

Bundle SHA-256: `98f7abcc92d52130aa7484408e6f8c173d4a7fa9cb6e77d48cf9b0c1cc33e59d`.

| Check | Status | Independent Verification |
|---|---|---|
| `P1-A` (initial mixed-seam symmetry) | **CLOSED** | All `4,640` initial mixed seams in `g3_lens3d_6100353` matched interior averages in both projection modes (max error `3.55e-15`). |
| `P1-B` (block-boundary fault pre-bruise) | **CLOSED** | Both `bx = 3` and `bx = 4` refined to `L0`; all `64` fault bonds started at exact `0.500000 K*` and monotonically tore (`0.500000 → 0.456237 → 0.415801 → 0.378542 → 0.344298 → 0.233965`) with zero reset. |
| `P2-2` (local focal callback & docstring) | **CLOSED** | Sparse and full focal dictionaries matched identically at all six sampled steps; docstring updated to `lens_r^2`. |
| Locked 13-file bundle | **PASS** | `13/13` matched (`98f7abcc92d52130aa7484408e6f8c173d4a7fa9cb6e77d48cf9b0c1cc33e59d`), `0` path leaks. |
| Lean 4 formal spine (`check.py`) | **PASS** | `10/10` declarations, `0 sorry`, standard axioms only, `11/11` upstream files matched. |
| Unit & regression tests (`12/12`) | **PASS** | `12/12` pass under author `-B -O` and `-B`; `11/11` live + split aggregate verified read-only by referee without opening sealed worlds. |
| Refreshed `DEV` suite (`32` worlds + `1` spot panel) | **PASS** | **`4/4` gates, `36/36` checks, `13/13` Holm tests (`0` losses)** reproduced verbatim from raw rows. |
| Standalone `32³–128³` wall-clock receipt | **PASS** | `8/8` thresholds (`89.51×` uniform & `66.66×` het slab at `128³ = 2,097,152` living oscillators, `114.6×` / `113.0×` memory). |
