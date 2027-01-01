# Experiment MS-6: 3D Equal-Work Scaling, Packed SoA Living Remeshing & Hardware Audit (`multiscale_3d_equal_work_scaling`)

## Story Emerging from the Data

Experiment `MS-6` tests whether a pure-physics living coupled-oscillator lattice in three dimensions can pack its dynamic fine-mesh octree into contiguous memory, beat static grids that are given at least as much computation and average memory, scale cubically as the surrounding 3D volume expands, and show honestly where those gains run out — both as multiple moving waves fill the volume and on real single-threaded hardware clocks.

The sealed confirmatory outcome came back **split, clean, and instructive**:
- **Deterministic physics, equal-work controls, cubic scaling, and filling-boundary suite:** **Full pass.** Packing the living octree into vectorized Struct-of-Arrays matched the earlier reference engine to floating-point roundoff with zero byte-accounting or ledger error. Given strictly smaller force, coupling, total-work, mean-memory, and mean-cell budgets than either an isotropic static halo or a velocity-informed static corridor, the living adaptive mesh tracked moving 3D waves far more accurately while ending with a tiny fraction of the memory once the wake calmed down. As the 3D box grew from moderate to large volumes, both persistent memory savings and computational work savings grew steeply in every world, and as more simultaneous packets filled the space, both savings tapered smoothly right along the predicted occupancy curve.
- **Live single-threaded hardware clock & peak-heap benchmark:** **Mixed (three of four checks passed; one failed honestly).** Real wall-clock speedup and real traced heap savings both grew steeply and monotonically with volume, reaching massive speedups and heap reductions at the largest tested volume, and every single resource counter matched the deterministic archive identically. However, on the medium-volume comparison against a static envelope covering the entire wave path, the living mesh won three of the four worlds cleanly on median runtime but narrowly missed the fourth world amid large run-to-run host timing swings and modest dynamic remeshing overhead — triggering an honest failure of the preregistered all-world hardware gate.

Both outcomes are preserved together on equal footing without re-running or moving thresholds. Together they show that living dynamic remeshing delivers decisive algorithmic, memory, and large-volume hardware gains for localized 3D disturbances, while revealing honestly where moderate-volume remeshing overhead and host timing noise narrow the real-clock margin against pre-computed static envelopes.

---

## Technical Details & Receipts

### Evidence Tiers, Custody & Audit Disposition
- **Audit Disposition:** **`AUDIT PASSED WITH GUARDRAILS`** (`0 P0 / 0 P1 / 2 P2` non-blocking)
- **Formal Companion (`experiments/multiscale_living_coupling/multiscale_3d_equal_work_proof/`):** **`PROVEN (Lean 4)`** — `8/8` public theorems (`0 sorry`, `0 admit`, `-DwarningAsError=true`, axioms strictly `[propext, Classical.choice, Quot.sound]`, Lean `v4.31.0-rc1`)
- **Sealed Deterministic Suite (`results/multiscale_living_coupling/multiscale_3d_equal_work_scaling/summary.json`):** **`MEASURED (Audited)`** — **`PASS` (`4/4` gates, `17/17` checks, `12/12` Holm tests `96W/0L/0T`, `p_holm = 0.015625`, `4/4 BIT-EXACT OK` dual-mode)**
- **Sealed Live Hardware Timing & `tracemalloc` Suite (`timing_summary.json`):** **`MEASURED (Audited)`** — **`FAIL` (`3/4` checks: `t1 PASS`, `t2 PASS`, `t4 PASS`, `t3 FAIL` `3/4` worlds)**
- **Clean `PIN` Commit:** `0846bf650638313b1e56d5a1cd379b42c7fce428`
- **Immutable `ARCHIVE` Commit:** `a29ab9612d08722cac54f8263959cc91e45afafa` (`ARCHIVE^ == PIN`)
- **Locked 12-File Pre-Run Bundle SHA-256:** `33a8767bd1416246bf517dbf974aa9614a43579de678bd0c4e4df62d6ddbe56f`

### Gate-by-Gate Sealed Deterministic Results (`PASS — 4/4 gates, 17/17 checks, 12/12 Holm`)

| Gate | Scope (`28` Sealed Worlds `[6,900,000, 7,000,000)` + `8`-Thm Spot Panel) | Checks | Key Sealed Measurements |
|---|---|---:|---|
| **Gate 1 — Packed SoA Equivalence & Invariants** | `4` `32³` worlds + `8`-theorem spot panel | **5/5 PASS** | SoA vs MS-5 dict max phase err `5.69e-16`, `K_x` err `2.66e-15`; FSAL dense invariance `5.41e-16`; x-reflection symmetry `5.62e-16`; max force momentum residual `1.42e-13`; byte-audit err `0`, L0/L2 ledger err `0`, merge momentum `0.0`, merge KE identity `2.78e-17` |
| **Gate 2 — 5-Budget Equal-Work Battleground (`48³`, `110,592` oscillators)** | `8` worlds, `6` arms (`Dense-FSAL`, `Adaptive-SoA`, `Static-MatchedInit`, `Static-EqualWork-Halo`, `Static-Corridor-EqualWork`, `Static-FullCover`) | **4/4 PASS** | Halo & Corridor strictly dominate Adaptive on all 5 budgets in `16/16` pairs; Adaptive RMS **`0.00648`** vs Halo **`0.01042`** (**`1.61×` better, `8W/0L`, `p_holm = 0.015625`**) and vs Corridor **`0.00990`** (**`1.53×` better, `8W/0L`, `p_holm = 0.015625`**); Adaptive final memory **`67,866 B`** vs Halo **`288,234 B`** (**`4.25×` smaller, `8W/0L`, `>= 60.53×` vs Dense**); Adaptive work **`7.51M`** vs FullCover **`12.10M`** (**`1.61×` less work, `8W/0L`**). *Trade-offs:* FullCover RMS **`0.00617`** lower in `8/8` worlds at higher work & peak bytes; Halo (`288 KB`) & Corridor (`291 KB`) had lower peak bytes than Adaptive peak (`379 KB`) in `8/8` worlds |
| **Gate 3 — Cubic Volume Scaling (`32³ → 48³ → 64³`, up to `262,144` oscillators)** | `8` matched volume triples | **4/4 PASS** | `0` byte/ledger error; max RMS `0.01344 → 0.00931 → 0.00601`; peak persistent memory compression **`4.24× → 12.38× → 24.85×`** (min `23.78×` at `64³`, `8W/0L` both steps); edge-work compression **`5.11× → 16.27× → 40.04×`** (min `37.22×` at `64³`, `8W/0L` both steps) |
| **Gate 4 — Multi-Packet Filling Boundary (`48³`, `K ∈ {1, 2, 4, 8}`)** | `8` occupancy-sweep worlds | **4/4 PASS** | `0` byte/ledger error; max RMS `0.01586`; strict monotone taper in `8/8` worlds: peak memory **`14.15× → 7.72× → 4.15× → 2.17×`**, edge work **`19.14× → 9.45× → 4.99× → 2.57×`**, mean active DOF `4.63% → 9.34% → 17.77% → 34.61%`, `4/4` Holm `8W/0L` (`p_holm = 0.015625`) |

### Sealed Live Single-Threaded Hardware Timing & `tracemalloc` Suite (`FAIL — 3/4 checks`)

Executed serially under `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1`:

| Check | Status | Sealed Hardware Measurement |
|---|---|---|
| **`t1` — Wall-Clock Cubic Speedup (`32³ → 48³ → 64³`)** | **PASS** | `4/4` strictly increasing; mean speedup **`4.30× → 12.26× → 24.56×`** (`min 16.15× >> 10×` at `64³`; `g3_scale_6900300` hit `38.81×`, `0.666s` vs `25.83s`) |
| **`t2` — `tracemalloc` Peak Heap Reduction (`32³ → 48³ → 64³`, dense `copy_inputs=False`)** | **PASS** | `4/4` strictly increasing; mean reduction **`5.42× → 16.49× → 30.64×`** (`min 30.13× >> 20×` at `64³`). Conservatively charging import-time shared lift matrices (`49,664 B`) to sparse leaves `5.07× → 15.54× → 29.23×` (`min 28.76×`) |
| **`t3` — Gate 2 `48³` Adaptive vs Static-FullCover Real Wall-Clock (`4/4` worlds required)** | **FAIL** | **`3/4` worlds won** (`1.495×`, `0.953×`, `1.292×`, `1.457×`; mean median ratio **`1.299×`**, `1.746s` vs `2.228s`; Adaptive vs Halo `1.746s` vs `1.780s`, `2/4`). Disputed world `g2_eqwork_6900201` lost median by `98.19 ms` (`2.075s` vs `1.977s`) amid `665 ms` / `551 ms` within-arm sample spread (`[2.075, 2.131, 1.466]` vs `[2.481, 1.930, 1.977]`) |
| **`t4` — Exact Deterministic Resource Concordance** | **PASS** | `100%` exact equality of `force_edge_work`, `clr_edge_work`, `edge_work`, and `pbytes_peak` across all `12/12` Gate 3 pairs and `36/36` Gate 2 repetitions |

*Exploratory Audit Cross-Check (`PRELIMINARY / EXPLORATORY` — does NOT replace archived `FAIL — 3/4`):* An independent quiet single-threaded Gate 2 timing pass run during the post-run audit recorded `4/4` Adaptive wins over FullCover (mean ratio `1.3519×`, disputed world `g2_eqwork_6900201` at `1.4173×`, `36/36` counter matches), and a separate thread CPU profile measured a median `7.37%` of Adaptive CPU time in remeshing + post-remesh force refreshes.

---

### Exact Verification & Replay Commands

> **Environment note (`P2-2`):** Byte-for-byte identical replay of all four deterministic archive files (`per_world.jsonl`, `raw_arrays.npz`, `summary.json`, `receipts.sha256`) is verified under **`Python 3.11.2`, `NumPy 2.3.5`, `SciPy 1.17.0`**. Newer NumPy versions reproduce `per_world.jsonl` and all `24` `.npy` array members identically while emitting different ZIP container metadata bytes inside `raw_arrays.npz`.

```bash
# 1. Verify immutable archive SHA-256 sidecars
(cd results/multiscale_living_coupling/multiscale_3d_equal_work_scaling && \
  shasum -a 256 -c receipts.sha256 && shasum -a 256 -c timing_receipts.sha256)

# 2. Verify all 8 Lean 4 theorems (dual-mode)
python3 -B -O experiments/multiscale_living_coupling/multiscale_3d_equal_work_proof/check.py
python3 -B    experiments/multiscale_living_coupling/multiscale_3d_equal_work_proof/check.py

# 3. Verify all 12 unit tests (dual-mode)
python3 -B -O -m unittest experiments/multiscale_living_coupling/multiscale_3d_equal_work_scaling/test_multiscale_3d_equal_work_scaling.py
python3 -B    -m unittest experiments/multiscale_living_coupling/multiscale_3d_equal_work_scaling/test_multiscale_3d_equal_work_scaling.py

# 4. Verify full-suite bit-exact deterministic replay (dual-mode)
python3 -B -O experiments/multiscale_living_coupling/multiscale_3d_equal_work_scaling/run.py \
  --verify-replay results/multiscale_living_coupling/multiscale_3d_equal_work_scaling --workers 8
python3 -B    experiments/multiscale_living_coupling/multiscale_3d_equal_work_scaling/run.py \
  --verify-replay results/multiscale_living_coupling/multiscale_3d_equal_work_scaling --workers 8
```

See [`PROTOCOL.md`](PROTOCOL.md), [`REPLAY.md`](REPLAY.md), [`REVIEW.md`](REVIEW.md), [`POST_RUN_REVIEW.md`](POST_RUN_REVIEW.md), and the zero-CDN interactive report [`results/multiscale_living_coupling/multiscale_3d_equal_work_scaling/comparison.html`](../../../results/multiscale_living_coupling/multiscale_3d_equal_work_scaling/comparison.html).

---

### Verbatim Independent Audit Guardrails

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
