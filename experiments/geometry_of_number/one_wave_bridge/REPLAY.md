# Experiment R-X16 Reproducibility & Bit-Exact Deterministic Replay Guide

## 0. Numerical Runtime Environment

Bit-exact deterministic SHA-256 replay of floating-point trajectories (`raw_results.json`, `raw_arrays.npz`) requires matching the reference numerical stack (while cross-environment statistical and gate-verdict reproducibility holds across standard Python/NumPy/SciPy installations):
- **Python:** `3.11.2`
- **NumPy:** `2.3.5`
- **SciPy:** `1.17.0`
- **Threading / BLAS:** `run.py` pins `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `VECLIB_MAXIMUM_THREADS=1`, and `NUMEXPR_NUM_THREADS=1` prior to importing NumPy (reference execution on macOS ARM64 / Accelerate).

## 1. Verify the Lean 4 Formal Proof Packet (`-B` and `-B -O`)

```bash
python3 -B experiments/geometry_of_number/one_wave_bridge_proof/check.py --foundation /path/to/foundation
python3 -B -O experiments/geometry_of_number/one_wave_bridge_proof/check.py --foundation /path/to/foundation
```

Requires Foundation pinned at `18f6765b378fb3f6eda61cf53f9e10a4984bac7b` (`Lean v4.31.0-rc1`, `13` declarations, `0 sorry`, standard axioms only).

## 2. Run Unit & Invariant Regression Suite

```bash
python3 -B -m unittest -v experiments.geometry_of_number.one_wave_bridge.test_one_wave_bridge
```

## 3. Fast Development Smoke Check (`--mode dev`, Reserved DEV Seeds `990001..990005`)

```bash
python3 -B experiments/geometry_of_number/one_wave_bridge/run.py --mode dev --workers 8 --out /tmp/rx16_dev_smoke
```

## 4. Clean Confirmatory Production Execution (From Locked `PIN` Commit)

```bash
python3 -B experiments/geometry_of_number/one_wave_bridge/run.py --mode production --workers 8
```

Refuses to run on a dirty working tree. Produces `raw_results.json`, `verdict.json`, `summary.json`, `raw_arrays.npz`, `manifest.json`, `receipts.sha256`, and `runtime_telemetry.json` under `results/geometry_of_number/one_wave_bridge/`.

## 5. Bit-Exact Deterministic Replay Verification (`python3 -B -O`)

Check out the archived revision (or verify against archived `results/geometry_of_number/one_wave_bridge/` directly from the clean `ARCHIVE` commit where `ARCHIVE^ == PIN` and all 14 `BUNDLE_FILES` — the 12 `one_wave_bridge*` files plus imported `prime_ladder_phase/physics.py` and `prime_ladder_phase/worlds.py` — match `pre_run_bundle_sha256`):

```bash
python3 -B -O experiments/geometry_of_number/one_wave_bridge/run.py --mode replay --workers 8
```

Verifies:
1. All 14 `BUNDLE_FILES` match archived `manifest.json` (`pre_run_bundle_sha256` exact match).
2. Clean Git ancestry (`HEAD == PIN` or `HEAD` contains `PIN` as an ancestor with zero diff on all 14 `BUNDLE_FILES`).
3. Full re-execution of all `58` production worlds (`900001..900058`) matches all `6` deterministic archived files (`raw_results.json`, `verdict.json`, `summary.json`, `raw_arrays.npz`, `manifest.json`, `receipts.sha256`) byte-for-byte.

## 6. Verify SHA-256 Sidecar

```bash
(cd results/geometry_of_number/one_wave_bridge && shasum -a 256 -c receipts.sha256)
```
