# Experiment MS-6 Pre-Run Independent Adversarial Review Ledger (`REVIEW.md`)

**Experiment:** `MS-6` (`multiscale_3d_equal_work_scaling`) & Formal Companion (`multiscale_3d_equal_work_proof`)  
**Branch:** `research/ms6-equal-work-scaling`  
**Base Commit (`MS-5 DOCS`):** `0a79d635bf474f96e29fd50e2dcee2cdcbc4a7ce`  
**Pre-Run Disposition:** **`APPROVED FOR PIN`** (`0 P0 / 0 P1 / 1 P2 non-blocking`)  
**Locked 12-File Pre-Run Bundle SHA-256:** `33a8767bd1416246bf517dbf974aa9614a43579de678bd0c4e4df62d6ddbe56f`  
**Evidence Tiers at Pin:**
- Formal companion (`multiscale_3d_equal_work_proof/`): **`PROVEN (Lean 4)`** (`8/8` public theorems, `0 sorry`, `0 admit`, `-DwarningAsError=true`, axioms strictly `[propext, Classical.choice, Quot.sound]`, Lean `v4.31.0-rc1`).
- DEV deterministic & hardware timing calibration: **`PRELIMINARY / EXPLORATORY`** (`PASS · 4/4 gates · 17/17 checks · 12/12 Holm 96W/0L/0T` + `4/4` live hardware timing checks); unseen `SEALED` worlds (`[6,900,000, 7,000,000)`) untouched prior to `PIN`.

---

## 1. Round 1 Pre-Run Adversarial Review — `CHANGES REQUESTED` (`0 P0 / 3 P1 / 5 P2`)

- **Reviewed Bundle SHA-256:** `c63e8fd5e0db5db08b591b91d7048f9a9a92bcbbdc1f84e5c8332d87fb8a24c4`
- **Verified PASS in Round 1:** `8/8` Lean 4 theorems dual-mode (`-B -O` & `-B`, exact receipt); `12/12` unit tests dual-mode; dense FSAL invariance (`<= 2.66e-15` across all 5 evolved fields); zero `(L, L, L)` allocation in sparse init/stepping; exact `0`-byte packed-state payload agreement between Lean Theorem 4 and recursive backing-buffer traversal; zero future-oracle leakage in Halo/Corridor controls; exact Holm statistics (`p_raw = 0.00390625`, `p_holm = 0.015625`, `96W/0L/0T`); zero workstation path leaks.
- **Findings Raised & Resolved Before Round 2:**
  - **`P1-1` (Invocation-accurate force & CLR work accounting):** `run_soa_fsal` previously counted one mesh-edge evaluation per step, omitting initialization and non-terminal post-remesh force refreshes (`268–270` Adaptive force evaluations vs `241` Static). Fixed `physics.py` and `score.py` to count `force_edge_work` (every force call: init + step-ends + remesh refreshes), `clr_edge_work` (every CLR update), and `edge_work = force_edge_work + clr_edge_work` consistently for both Dense and Sparse, and resized `Static-EqualWork-Halo` and `Static-Corridor-EqualWork` to dominate Adaptive on all five resource budgets (`force_edge_work`, `clr_edge_work`, `edge_work`, `pbytes_mean`, `mean_dof`).
  - **`P1-2` (Clean-tree sealed timing custody):** Enforced Git cleanliness before world generation in `execute_timing_suite`, added deterministic archive provenance validation (`split`, `pre_run_bundle_sha256`, `git_head_at_run`), and updated `run.py --split sealed --with-timing` and `REPLAY.md` to stage both phases externally from a clean `PIN` before exporting all `7` archive receipts.
  - **`P1-3` (Complete `t4` deterministic-vs-timing concordance):** Expanded `run_timing_panel` and `score_timing_panel` to require deterministic archive rows and verify exact equality across all four resource counters (`force_edge_work`, `clr_edge_work`, `edge_work`, `pbytes_peak`) for all `12` Gate 3 `(world, size)` pairs and all `36` Gate 2 `(world, arm, repetition)` runs.
  - **`P2-1` (Packed-state payload terminology):** Distinguished persistent packed-state payload (`st`) from step-local caches captured by `tracemalloc` (one minor clarification on import-time shared lift matrices preserved below).
  - **`P2-2` (Dense ownership transfer):** Added `copy_inputs=False` to `run_dense_fsal` for timed/traced runs to eliminate redundant `5 L³` allocation copies.
  - **`P2-3` (Thread environment & timing ordering terminology):** Added `VECLIB_MAXIMUM_THREADS=1` (Apple Accelerate) to `timing_summary.json` and `REPLAY.md`, and documented exact cross-world alternating `AB/BA` (`1` rep) vs 3-arm forward/reverse (`3` rep median) schemes.
  - **`P2-4` (Full force-momentum audit):** Audited `max_force_mom_err` across every force invocation (`init`, every step-end, and every post-remesh refresh).
  - **`P2-5` (Theorem 8 formal scope):** Tightened Theorem 8 docstring in `MultiscaleEqualWorkHandoff.lean` (re-verified `8/8` dual-mode & refreshed `receipt.json`) and documented explicit premises for all 8 theorems in `multiscale_3d_equal_work_proof/README.md`.

---

## 2. Round 2 Pre-Run Verification — `APPROVED FOR PIN` (`0 P0 / 0 P1 / 1 P2 non-blocking`)

- **Reviewed Bundle SHA-256:** `33a8767bd1416246bf517dbf974aa9614a43579de678bd0c4e4df62d6ddbe56f`

| Check | Status | Independent Referee Verification |
|---|---|---|
| `P1-1` Invocation-accurate work & 5-budget dominance | **CLOSED** | Both Halo & Corridor strictly dominate Adaptive on all 5 metrics in `16/16` DEV comparisons (min surplus: `9,885` force edges, `402,936` CLR edges, `412,821` total edges, `33,850.93` B mean packed payload, `0.004842` mean DOF); live runtime observer on `g2_eqwork_6800200` matched exact counts (`268` force / `240` CLR) |
| `P1-2` Clean-tree timing custody & external staging | **CLOSED** | Cleanliness precedes world construction; combined `--with-timing` stages externally |
| `P1-3` Complete `t4` concordance | **CLOSED** | Exact match across `12/12` Gate 3 pairs and `36/36` Gate 2 repetitions; missing deterministic rows fail acceptance |
| `P2-2..P2-5` Ownership transfer, threads, momentum, Lean scope | **CLOSED** | All four verified independently (`copy_inputs=False`, all 4 thread vars `= 1`, max G1 force momentum `1.137e-13`, Theorem 8 docstring/README aligned) |
| `P2-1` Packed-state vs import-time shared lift matrices | **NON-BLOCKING P2** | Preserved verbatim below |
| Lean 4 companion (`-B -O` & `-B`) | **PASS** | `8/8` theorems, `0 sorry`, `-DwarningAsError=true`, `[propext, Classical.choice, Quot.sound]`, exact receipt match |
| Unit tests (`-B -O` & `-B`) | **PASS** | `12/12` PASS in both modes |
| Independent DEV deterministic rescore | **PASS** | `4/4` gates, `17/17` checks, `12/12` Holm (`96W/0L/0T`, `p_holm = 0.015625`), `24/24` finite NPZ arrays |
| Independent DEV timing rescore | **PASS** | `4/4` checks (min `64³` speedup `17.659×`, min `64³` heap ratio `30.336×`, Adaptive faster than FullCover and Halo in `4/4` worlds) |
| Bundle, checksums, & hygiene | **PASS** | `12/12` locked hashes, `3/3` det & `2/2` timing sidecars, `0` path leaks, `0` `__pycache__` |

- **Preserved Non-Blocking `P2-1` Memory Accounting Qualification:**
  - The shared 3D harmonic lift matrices (`_LIFT_OP_3D_B4` and `_LIFT_ZERO_3D_B4`, combined NumPy payload **`49,664` bytes**) are initialized at module import (`experiments/multiscale_living_coupling/multiscale_3d_dynamic_remesh/physics.py:379`) prior to `tracemalloc.start()` in `run_timing_panel`, so they are not included in the per-run `tracemalloc` delta. Conservatively charging all `49,664` bytes to every sparse measurement preserves strict monotonicity in `4/4` worlds and leaves minimum `64³` heap reduction at `28.950×` (well above the `20×` gate). This qualification is carried forward into post-run reporting.

---

## 3. Locked 12-File Pre-Run Bundle Manifest

Aggregate `pre_run_bundle_sha256`: `33a8767bd1416246bf517dbf974aa9614a43579de678bd0c4e4df62d6ddbe56f`

| File (repository-relative) | SHA-256 |
|---|---|
| `experiments/multiscale_living_coupling/multiscale_3d_equal_work_proof/MultiscaleEqualWorkHandoff.lean` | `98985d6ddad2343c993d04bbe53d2bbd93f5ac8b5e2d88bb162fd3e652badc68` |
| `experiments/multiscale_living_coupling/multiscale_3d_equal_work_proof/README.md` | `15900b37c706b3d58ae96adadc704e060272813725e73b3713ca0fd69220cae7` |
| `experiments/multiscale_living_coupling/multiscale_3d_equal_work_proof/check.py` | `59cac68ec0fc85863f26916687b30d3db0c33d49b4600343bb4d27141b0d2740` |
| `experiments/multiscale_living_coupling/multiscale_3d_equal_work_proof/receipt.json` | `b7df04defe1b77bd052558918e1bbc78e445654f4d1944d33c5975c791ea9918` |
| `experiments/multiscale_living_coupling/multiscale_3d_equal_work_scaling/PROTOCOL.md` | `8c08aa8d25aee8a0f22f105bef4f4c97b81473a54df1bc1b787904ca4c7d9ad9` |
| `experiments/multiscale_living_coupling/multiscale_3d_equal_work_scaling/REPLAY.md` | `f312cb11fde6252d9ffdbc4e5cd5432d2ca72780434fb738feb92c7737d98e76` |
| `experiments/multiscale_living_coupling/multiscale_3d_equal_work_scaling/__init__.py` | `289c8ef277e96ee58b85f3f0f43bfd327235bab631868be66296dbfb2f71a5b0` |
| `experiments/multiscale_living_coupling/multiscale_3d_equal_work_scaling/physics.py` | `6a44a8d263e4e761d42ddf9a37b87f084f302ddfcb7c0efeac7cfd95a23b5f80` |
| `experiments/multiscale_living_coupling/multiscale_3d_equal_work_scaling/run.py` | `17ac0cdf7004eeb43707f7ac7ab256d53c3e2f0466d26b4ab311bc2487acf23f` |
| `experiments/multiscale_living_coupling/multiscale_3d_equal_work_scaling/score.py` | `25e040e5725d0f81b97560d838e4b2d066d2ebcfd1f012fc5c24c7fef1c58ef0` |
| `experiments/multiscale_living_coupling/multiscale_3d_equal_work_scaling/test_multiscale_3d_equal_work_scaling.py` | `cfd04a5efd849e01d2dac0746f289f930f09a0921d403510c61a70a23a098e31` |
| `experiments/multiscale_living_coupling/multiscale_3d_equal_work_scaling/worlds.py` | `f8de991eb1e2b5b698277f0ccbcdd9daef888a2312c7f5d65fe36f334d9c35f9` |

### Verified Round 2 DEV Calibration Digests (Scratch Non-Archive)
- `summary.json`: `6f47a40f389685071147ea5cf38a9b4d7a1d2be75378771c7a69a9c26bc3f4c0`
- `timing_summary.json`: `edf04cf0f3191415642d22c5c997ebdb4f15c42dc783582e1c7345e948c83330`
- `receipts.sha256`: `85751f05a93cff03f3b111674349cac7f66d2779b822ccdd8dd896928d4d183d`
- `timing_receipts.sha256`: `c4a26142acd82d4b7e604371b645e9b87e526b253524c42b8b86bc1261201e71`
