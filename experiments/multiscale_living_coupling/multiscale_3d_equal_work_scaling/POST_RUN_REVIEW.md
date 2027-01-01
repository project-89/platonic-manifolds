# Experiment MS-6 Post-Run Independent Audit Ledger (`POST_RUN_REVIEW.md`)

**Experiment:** `MS-6` (`multiscale_3d_equal_work_scaling`) & Formal Companion (`multiscale_3d_equal_work_proof`)  
**Branch:** `research/ms6-equal-work-scaling`  
**Clean `PIN` Commit:** `0846bf650638313b1e56d5a1cd379b42c7fce428`  
**Immutable `ARCHIVE` Commit:** `a29ab9612d08722cac54f8263959cc91e45afafa` (`ARCHIVE^ == PIN`)  
**Locked 12-File Pre-Run Bundle SHA-256:** `33a8767bd1416246bf517dbf974aa9614a43579de678bd0c4e4df62d6ddbe56f`  
**Independent Post-Run Disposition:** **`AUDIT PASSED WITH GUARDRAILS`** (`0 P0 / 0 P1 / 2 P2` non-blocking)

---

## Certified Evidence Tiers & Split Verdict

| Component | Certified Evidence Tier | Archived Outcome |
|---|---|---|
| Formal Companion (`multiscale_3d_equal_work_proof/`) | **`PROVEN (Lean 4)`** | **`8/8` theorems verified** (`0 sorry`, `0 admit`, `-DwarningAsError=true`, dual-mode `-B -O` & `-B`) |
| Sealed Deterministic Suite (`summary.json`) | **`MEASURED (Audited)`** | **`PASS` — `4/4` gates, `17/17` checks, `12/12` Holm (`96W/0L/0T`, `p_holm = 0.015625`), `4/4 BIT-EXACT OK` dual-mode** |
| Sealed Hardware Timing & Heap Suite (`timing_summary.json`) | **`MEASURED (Audited)`** | **`FAIL` — `3/4` checks (`t1 PASS`, `t2 PASS`, `t4 PASS`, `t3 FAIL` `3/4` worlds)** |
| Independent Exploratory Diagnostics (auditor Gate 2 cross-check & remesh profile) | **`PRELIMINARY / EXPLORATORY`** | Supportive (`4/4` Gate 2 wins, `1.3519×` mean, `7.37%` median remesh CPU); does **not** replace the archived `FAIL — 3/4` verdict |

---

## 1. Independent Custody & Verification Matrix

| Verification | Independent Result |
|---|---|
| Branch & ancestry | **PASS** — `research/ms6-equal-work-scaling`, `ARCHIVE^ == PIN` |
| Worktree cleanliness | **PASS** — empty `git status --porcelain` before and after audit |
| `PIN` commit contents | **PASS** — exactly `13` added files (`4` Lean + `8` locked experiment + `REVIEW.md`) |
| `ARCHIVE` commit contents | **PASS** — exactly `7` archive additions under `results/multiscale_living_coupling/multiscale_3d_equal_work_scaling/`, zero source edits |
| Locked 12-file bundle manifest | **PASS** — `12/12` individual SHA-256 hashes & aggregate `33a8767b...` matched |
| Run provenance | **PASS** — both `summary.json` and `timing_summary.json` record `git_clean_at_run = true`, `git_head_at_run = 0846bf65...`, `split = sealed`, matching bundle hash |
| Deterministic summary binding | **PASS** — `matched_det_summary_sha256` equals `d223517c...` (`summary.json`) |
| SHA-256 sidecars | **PASS** — `3/3` in `receipts.sha256` and `2/2` in `timing_receipts.sha256` |
| Path hygiene | **PASS** — `0` workstation path leaks across all `20` files (`13` PIN + `7` ARCHIVE), including unpacked NPZ members |
| Lean 4 kernel (`-B -O` & `-B`) | **PASS** — `8/8` verified in both modes, exact match with `receipt.json` (Lean `v4.31.0-rc1`, Foundation `1edaddf7...`, Mathlib `d568c8c0...`, `9/9` upstream hashes; Thm 1 uses 2 allowlisted axioms, Thms 2–8 use all 3 allowlisted axioms `[propext, Classical.choice, Quot.sound]`) |
| Unit tests (`-B -O` & `-B`) | **PASS** — `12/12` PASS in both modes |
| Full-suite deterministic replay (`-B -O`) | **PASS** — `4/4 BIT-EXACT OK` (`324.33 s` in audit; `245.75 s` in author replay) |
| Full-suite deterministic replay (`-B`) | **PASS** — `4/4 BIT-EXACT OK` (`325.18 s` in audit; `261.61 s` in author replay) |
| Independent deterministic rescore | **PASS** — `17/17` checks & all archived check details independently reproduced |
| Independent Holm-Bonferroni stats | **PASS** — `12/12` directional sign tests (`3` families of `4, 4, 4`), `8W/0L/0T` each (`96W/0L/0T` total endpoints, `p_raw = 0.00390625`, `p_holm = 0.015625`) |
| Seed & split custody | **PASS** — `28/28` scheduled sealed IDs/seeds in `[6,900,000, 7,000,000)`, `0` overlap with DEV `[6,800,000, 6,900,000)` |
| Raw arrays (`raw_arrays.npz`) | **PASS** — `24/24` finite `Float64` arrays (`55,296` elements) |
| Independent physical observer | **PASS** — reconstructed edge counts & packed payload from mesh adjacency across all `68` adaptive rollouts (`10,901` force evals, `9,728` CLR updates); exact agreement |
| Extra 4-way SoA-vs-MS5 equivalence check | **PASS** — Gate 1 sealed worlds had `0` `L1→L2` merges; auditor independently tested `g2_eqwork_6900201` (`12 / 62 / 122 / 4` transitions) vs MS-5 dict reference: identical final mesh & transitions, max discrepancy `4.86e-17` phase, `6.25e-17` velocity, `1.78e-15` x-coupling |
| Independent hardware rescore | **EXACT MATCH** — reproduced archived `FAIL — 3/4` (`t1 PASS`, `t2 PASS`, `t3 FAIL`, `t4 PASS`) |
| Conservative `+49,664 B` lift-matrix charge (`P2-1`) | **PASS** — strict `32 < 48 < 64` monotonicity preserved (`4/4` worlds), minimum corrected `64³` traced-heap reduction **`28.7599×`** (mean **`29.230×`**; `>> 20×`) |
| Independent exploratory Gate 2 timing cross-check | **`PRELIMINARY / EXPLORATORY`** — fresh quiet single-threaded Gate 2 run won `4/4` worlds (mean FullCover/Adaptive `1.3519×`, disputed `g2_eqwork_6900201` `1.4173×`, `36/36` exact counter match); separate CPU profile showed median `7.37%` Adaptive thread CPU time in remeshing + post-remesh force refresh |

---

## 2. Immutable Archive Digests (`ARCHIVE = a29ab9612d08722cac54f8263959cc91e45afafa`)

| Archive File (`results/multiscale_living_coupling/multiscale_3d_equal_work_scaling/`) | Verified SHA-256 |
|---|---|
| `per_world.jsonl` | `4bd41e20cbdd96f0d1a5c09cefcec5d8bd12dd6a4218865a320173bcaf624db4` |
| `raw_arrays.npz` | `6a7cbd856da10a06cfcb6aea0e34a14390387db9d1c9d7da96a874f7cee69567` |
| `summary.json` | `d223517c955d700625743a973ce77f2df6fbad2400894a2eb1eeaaf147b93502` |
| `receipts.sha256` | `734dcf9104b9a6c6aabd524537d6a0d6c7c2abddbb1674f5479dbfdf48668243` |
| `timing_runs.jsonl` | `1176e7315de7f46c4d63de6d2520768a593f582ae8132399641a03c46742588b` |
| `timing_summary.json` | `dfef8ab22256725b97490d70e1b8804017cc513be81ba546a44a28f3640f4493` |
| `timing_receipts.sha256` | `514ae49bae44a4e72d5e149253d7d2e1eaf532c72ce5caa2e05685f290942edd` |

---

## 3. Non-Blocking `P2` Audit Findings

- **`P2-1` (Import-time shared harmonic lift matrices):** `_LIFT_OP_3D_B4` (`49,152` B) and `_LIFT_ZERO_3D_B4` (`512` B), totaling `49,664` bytes, are initialized at module import prior to `tracemalloc.start()`. Conservatively adding all `49,664` bytes to every sparse peak-heap measurement preserves `t2` strict monotonicity (`4/4` worlds: `5.072× → 15.536× → 29.230×`) and keeps the minimum `64³` reduction at `28.7599×` (`>> 20×`).
- **`P2-2` (Replay environment NPZ container metadata):** All four deterministic archive files replay byte-for-byte identically in both `-B -O` and `-B` modes under **`Python 3.11.2`, `NumPy 2.3.5`, `SciPy 1.17.0`**. Testing under `Python 3.11.7` + `NumPy 2.4.6` reproduced `per_world.jsonl` and all `24/24` `.npy` array payloads identically, differing only in `264` ZIP container metadata bytes inside `raw_arrays.npz`.

---

## 4. Verbatim Independent Audit Guardrails

All ten guardrails from the independent post-run audit are preserved verbatim below:

1. **Split verdict.** “MS-6 passed its sealed deterministic suite (4/4 gates, 17/17 checks, 12/12 Holm tests) and failed its sealed hardware timing suite (3/4 checks). Both outcomes are MEASURED (Audited). Subsequent exploratory timing runs do not replace the archived failure.”

2. **Formal scope.** “The eight Lean 4 theorems establish conditional analytical results under their stated premises. Python implementation fidelity, nonlinear wave accuracy, floating-point behavior, coupling evolution and hardware performance remain empirical claims.”

3. **Equal-work scope.** “Halo and Corridor received at least Adaptive's force work, CLR work, combined edge work, mean packed payload and mean active DOF in every sealed world. Adaptive achieved lower terminal phase RMS against both controls. Both static controls retained lower peak packed payload.”

4. **FullCover trade-off.** “Static-FullCover uses the adaptive trajectory union supplied by a prior rollout. It achieved lower terminal phase RMS in all eight sealed worlds at greater work and peak payload. Static mask discovery was excluded from timed execution.”

5. **Hardware variability.** “The archived Adaptive-versus-FullCover timing comparison failed its all-world requirement. Repeat-to-repeat variability and remeshing overhead are plausible contributors. The available timing records cannot uniquely attribute the loss to host variance.”

6. **Memory scope.** “Persistent packed-state bytes measure the NumPy backing buffers belonging to the packed state. Tracemalloc measures traced allocations during the benchmark. The shared import-time harmonic lift matrices contribute an additional 49,664 bytes. Charging them entirely to Sparse preserves the heap gate with a minimum 64³ reduction of 28.760×. Neither measurement establishes total process RSS.”

7. **Scaling scope.** “The observed scaling advantage applies to localized disturbances over the tested sizes and durations. Increasing packet occupancy progressively erodes the advantage. Whole-volume RMS can decrease through spatial dilution, so declining RMS alone does not establish improved local wave fidelity.”

8. **Statistical scope.** “Holm correction applies within each of the three preregistered four-test families. The 96 directional wins represent repeated endpoints across matched worlds, not 96 independent experimental worlds.”

9. **Reproducibility.** “Both deterministic replay modes reproduced all four archived files byte-for-byte with Python 3.11.2, NumPy 2.3.5 and SciPy 1.17.0. Other Python environments may serialize identical NPZ members with different ZIP metadata.”

10. **Custody.** “The clean PIN, archive-only child commit, locked bundle, complete sealed schedule, sidecar hashes and deterministic replay were independently verified. The archived evidence establishes consistency with the recorded clean run. It cannot independently establish the absence of any unrecorded prior execution.”
