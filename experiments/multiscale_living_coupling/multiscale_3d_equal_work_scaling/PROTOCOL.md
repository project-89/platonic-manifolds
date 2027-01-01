# Experiment MS-6 Preregistered Scientific Protocol (`PROTOCOL.md`)

**Experiment:** `MS-6` (`multiscale_3d_equal_work_scaling`) — Equal-Work Runtime, Persistent Memory, & Cubic Volume-Scaling Efficiency for 3D Living Dynamic Remeshing  
**Formal Companion:** `experiments/multiscale_living_coupling/multiscale_3d_equal_work_proof/MultiscaleEqualWorkHandoff.lean` (`8/8` public theorems, `0 sorry`, `-DwarningAsError=true`, strictly `[propext, Classical.choice, Quot.sound]`, tier `PROVEN (Lean 4)`).  
**Core Substrate Philosophy:** 100% pure physics, mathematics, and geometry (zero neural networks, zero backpropagation, zero trained weights). Living coupled-oscillator dynamics (`dK/dt != 0`) across `L0`/`L1`/`L2` cells under unified alignment-coupled `U(1)` CliffordCLR and exact 3D Kirchhoff series conductances.

---

## 1. Motivation & Epistemic Scope

Experiment `MS-5` demonstrated that unpinned 3D dynamic four-way octree remeshing (`L2 <-> L1 <-> L0`) reduced terminal phase RMS by `2.93×` and final active DOF by `31.18×` vs. a matched-initial-mesh static control, while `MS-5` Post-Run Audit Guardrail #3 noted that average active DOF rose slightly (`+2.36%`) and that runtime, memory, and equal-work efficiency remained untested.

`MS-6` tests those claims directly on unseen 3D volumes up to `64³` (`262,144` living oscillators) by:
1. Replacing Python dict-of-patches loops with a **packed contiguous Struct-of-Arrays (SoA)** 3-level dynamic octree using a **zero-`L³`-allocation analytical sparse initializer** (`build_soa_analytic_packets`).
2. Benchmarking against a **fair, fully optimized FSAL dense baseline** (`run_dense_fsal`, zero-gauge overhead removed, ownership transfer `copy_inputs=False` in timed/traced runs so Dense avoids redundant `5 L³` allocation copies, exact equivalence to MS-5's dense integrator verified to `<= 1e-13`) and against **budget-dominant equal-work static controls** (`Static-EqualWork-Halo` and velocity-informed `Static-Corridor-EqualWork`, each allocated `>=` Adaptive on **all five** deterministic resource metrics: `force_edge_work`, `clr_edge_work`, `total_edge_work = force + clr`, mean persistent packed-state payload bytes, AND mean active DOF) plus the honest multiscale trajectory envelope **`Static-FullCover`** (`union_l0 U union_l2_open`).
3. Auditing **persistent packed-state payload** (`st`) to the **exact single byte** via both Lean Theorem 4 (`packedSparseBytes`) and a recursive Python/NumPy object-graph backing-buffer walker (`recursive_nbytes(st)`), while explicitly noting that external step-local caches (`idx_l1`, `idx_l2`, cached force buffers, and shared lift matrices) reside outside `st` and are captured in the separate **`tracemalloc` peak heap** measurements.

---

## 2. Work Accounting, Disjoint Seed Custody, & Live Hardware Timing

- **Explicit Invocation-Accurate Work Accounting:** Every force evaluation (`init` + every step-end + every non-terminal post-remesh refresh!) charges the active mesh edge count `step_edge_work(st)` to `force_edge_work`; every living CLR update charges `step_edge_work(st)` to `clr_edge_work`; `edge_work = force_edge_work + clr_edge_work`. Dense FSAL is charged consistently: `dense_force_work = 3 * L^3 * (n_steps + 1)`, `dense_clr_work = 3 * L^3 * n_steps`, `dense_work = dense_force_work + dense_clr_work`.
- **Disjoint Seed Spaces:**
  - `DEV` split: `[6,800,000, 6,900,000)` (`28` worlds + `1` deterministic `8`-theorem spot panel).
  - `SEALED` split: `[6,900,000, 7,000,000)` (`28` unseen worlds + `1` deterministic `8`-theorem spot panel), strictly untouched until after clean `PIN`.
  - `verify_split_disjointness()` validates schedule bounds and ID/seed disjointness strictly from deterministic metadata without drawing random parameters for unseen `SEALED` worlds.
- **Clean Sealed Custody (Deterministic + Timing Staged Together):** `run.py --split sealed --with-timing` verifies clean Git `HEAD` (`git status --porcelain == ""`) BEFORE world generation, stages both the parallel deterministic suite AND the serial single-threaded timing suite in an external scratch directory while keeping the repository strictly clean, verifies exact deterministic-vs-timing provenance, and exports all `7` archive receipts (`receipts.sha256` covering the `3` bit-exact deterministic files; `timing_receipts.sha256` covering the `2` hardware timing files).
- **Single-Threaded Hardware Timing & `tracemalloc` Design:**
  - Executed strictly serially with `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, and `VECLIB_MAXIMUM_THREADS=1` (constraining Apple Accelerate as well as OpenMP/BLAS backends).
  - **Gate 3 Timing Panel (`4` worlds × `L in {32, 48, 64}`):** Cross-world alternating `AB/BA` ordering (`1` full-length `128`-step run per arm per world, `tracemalloc` OFF), followed by a separate `tracemalloc`-ON peak-heap pass (using ownership transfer `copy_inputs=False` for Dense over `4` full steps to capture the constant dense heap peak without tracing slowdown, while Sparse runs all `128` dynamic steps across every split/merge — conservative against Sparse).
  - **Gate 2 Timing Panel (`4` worlds on `48³`):** Three-arm alternating forward/reverse ordering (`Adaptive-SoA`, `Static-EqualWork-Halo`, `Static-FullCover`) across `3` repeats per arm, taking median wall-clock time while checking exact deterministic `force_edge_work`, `clr_edge_work`, `edge_work`, and `pbytes_peak` across **all `36` timed executions** (`4 worlds × 3 arms × 3 repeats`).

---

## 3. Preregistered Acceptance Gates & Statistical Families

All paired hypothesis tests use **exact one-sided directional sign tests** against a symmetric null (`P(win) = 0.5`) over matched worlds (`n = 8`), with step-down **Holm-Bonferroni** family-wise adjustment strictly within each prespecified gate family (`alpha = 0.05`, requiring `p_holm <= 0.05`, `losses == 0`, `wins >= 6`).

### Deterministic Suite (`4` Gates · `17` Checks · `12` Holm Tests in `3` Families of `4, 4, 4`)

- **Gate 1 — Packed SoA Equivalence, FSAL Invariance, & 8-Theorem Spot Panel (`4` `32³` worlds + spot panel, `5` checks):**
  1. `g1_spot_8_lean_theorems`: all `8` MS-6 Lean theorem spot witnesses PASS (`thm1 <= 1e-14`, `thm4 <= 1e-15`, `thm7 <= 1e-14`, boolean witnesses True).
  2. `g1_fsal_dense_exact_invariance`: `max |th_fsal - th_ref| <= 1e-13`, `max |kx_fsal - kx_ref| <= 1e-13`.
  3. `g1_soa_vs_ms5_dict_equivalence`: `max |th_soa - th_ms5_dict| <= 1e-12`, `max |kx_soa - kx_ms5_dict| <= 1e-12`, exact 4-way split/merge transition counts identical.
  4. `g1_reflection_symmetry_and_scatter_momentum`: `max x-reflection error <= 1e-12`, `max |sum(F)| <= 1e-11` audited across **every** force evaluation (init, step-end, and post-remesh refresh).
  5. `g1_zero_byte_audit_ledger_and_merge_invariants`: `l0_ledger_err == 0`, `l2_ledger_err == 0`, `max_byte_audit_err == 0`, `max_merge_mom_err <= 1e-13`, `max_merge_ke_id_err <= 1e-13`, `max_merge_delta_ke <= 1e-13`.

- **Gate 2 — Equal-Work Five-Arm Battleground (`8` `48³` worlds, `110,592` oscillators each, `4` checks, Holm Family 1 of `4` tests):**
  1. `g2_exact_ledger_byte_audit_and_four_way_activity`: `l0/l2_ledger_err == 0`, `byte_audit_err == 0`, live 4-way activity (`s21 >= 4, s10 >= 25, m01 >= 50, m12 >= 2`), exact merge momentum/KE identities (`<= 1e-13`).
  2. `g2_strict_equal_work_budget_verification`: EVERY world verifies `Static-EqualWork-Halo` and `Static-Corridor-EqualWork` have `>=` Adaptive on **all five** metrics (`force_edge_work`, `clr_edge_work`, `edge_work`, mean persistent packed-state bytes, AND mean active DOF), while `Static-FullCover` (`union_l0 U union_l2_open`) strictly exceeds Adaptive on `force_edge_work`, `clr_edge_work`, `edge_work`, AND peak persistent packed-state bytes.
  3. `g2_accuracy_and_persistent_memory_compression`: `max_rms_adaptive <= 0.012`, `min_peak_mem_comp >= 10.0×`, `min_final_mem_comp >= 45.0×`, `min_work_comp >= 15.0×`.
  4. `g2_holm_all_significant` (`4` paired sign tests): `g2_adapt_beats_halo_eq_rms`, `g2_adapt_beats_corr_eq_rms`, `g2_adapt_beats_fullcover_work`, `g2_adapt_beats_halo_eq_final_mem`.

- **Gate 3 — Cubic Volume Scaling (`8` matched world triples across `L in {32, 48, 64}` up to `262,144` oscillators, `4` checks, Holm Family 2 of `4` tests):**
  1. `g3_exact_soa_byte_accounting_and_ledger`: `max_byte_audit_err == 0`, `max_ledger_err == 0` across all `24` runs.
  2. `g3_uniform_accuracy_across_volumes`: `max_rms_32 <= 0.018`, `max_rms_48 <= 0.015`, `max_rms_64 <= 0.012`.
  3. `g3_cubic_memory_and_work_thresholds_64cube`: at `L = 64` (`262,144` oscillators), `min_peak_mem_comp_64 >= 20.0×`, `min_mean_mem_comp_64 >= 22.0×`, `min_work_comp_64 >= 25.0×`.
  4. `g3_holm_all_significant` (`4` paired sign tests): `peak_mem_comp 48 > 32`, `64 > 48`; `work_comp 48 > 32`, `64 > 48`.

- **Gate 4 — Honest Multi-Packet Filling Boundary (`8` `48³` worlds across `K in {1, 2, 4, 8}` packets, `4` checks, Holm Family 3 of `4` tests):**
  1. `g4_exact_ledger_and_byte_accounting`: `0` ledger error and `0` recursive byte discrepancy across all `32` runs.
  2. `g4_uniform_accuracy_across_filling`: `max_rms_all_k <= 0.025`.
  3. `g4_monotone_filling_taper_and_crossover_map`: strict monotone decrease of peak persistent memory compression and work compression (`K = 1 > 2 > 4 > 8`) on `8/8` worlds, `min_k1_peak_mem_comp >= 10.0×`, and `min_peak_l0_ratio(K=8 / K=1) >= 4.0×`.
  4. `g4_holm_all_significant` (`4` paired sign tests): `peak_mem_comp K1 > K2`, `K2 > K4`, `K4 > K8`, and `work_comp K1 > K8`.

### Live Single-Threaded Hardware Timing & `tracemalloc` Suite (`4` Checks in `timing_summary.json`)

- `t1_wall_speedup_monotone_and_64cube_gain`: real single-threaded wall-clock speedup vs `Dense-FSAL` strictly increases `32 < 48 < 64` on `4/4` timed worlds and achieves `>= 10.0×` at `L = 64`.
- `t2_tracemalloc_heap_monotone_and_64cube_gain`: real `tracemalloc` peak heap reduction strictly increases `32 < 48 < 64` on `4/4` timed worlds and achieves `>= 20.0×` at `L = 64`.
- `t3_adaptive_beats_fullcover_real_wall_clock`: `Adaptive-SoA` median wall-clock time is strictly lower than `Static-FullCover` on `4/4` timed `48³` Gate 2 worlds (while noting honestly whether `Static-EqualWork-Halo` is faster or slower in wall-clock due to zero adaptation overhead).
- `t4_timing_runs_match_deterministic_work_and_memory`: requires deterministic `per_world.jsonl` and verifies exact equality of `force_edge_work`, `clr_edge_work`, `edge_work`, and `pbytes_peak` across **all `12` Gate 3 `(world, size)` pairs AND all `36` Gate 2 `(world, arm, repetition)` runs**.
