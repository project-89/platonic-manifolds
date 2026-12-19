# Experiment R-X15 Reproducibility & Bit-Exact Deterministic Replay Guide

## 0. Numerical Runtime Environment

Bit-exact deterministic SHA-256 replay of floating-point trajectories (`raw_results.json`, `raw_arrays.npz`) requires matching the reference numerical stack (while cross-environment statistical and gate-verdict reproducibility holds across standard Python/NumPy/SciPy installations):
- **Python:** `3.11.2`
- **NumPy:** `2.3.5`
- **SciPy:** `1.17.0`
- **Threading / BLAS:** `run.py` pins `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `VECLIB_MAXIMUM_THREADS=1`, and `NUMEXPR_NUM_THREADS=1` prior to importing NumPy (reference execution on macOS ARM64 / Accelerate).

## 1. Verify the Lean 4 Formal Proof Packet (`-B` and `-B -O`)

```bash
python3 -B experiments/geometry_of_number/prime_cyclotomic_horizon_proof/check.py --foundation /path/to/foundation
python3 -B -O experiments/geometry_of_number/prime_cyclotomic_horizon_proof/check.py --foundation /path/to/foundation
```

Requires Foundation pinned at `18f6765b378fb3f6eda61cf53f9e10a4984bac7b` (`Lean v4.31.0-rc1`).

## 2. Run Unit & Invariant Regression Suite

```bash
pytest -q experiments/geometry_of_number/prime_cyclotomic_horizon/test_prime_cyclotomic_horizon.py
```

## 3. Fast Development Smoke Check (`--mode dev`, Reserved DEV Seeds `890001..890003`)

```bash
python3 -B experiments/geometry_of_number/prime_cyclotomic_horizon/run.py --mode dev --workers 8 --out /tmp/rx15_dev_smoke
```

## 4. Clean Confirmatory Production Execution (From Locked `PIN` Commit)

```bash
python3 -B experiments/geometry_of_number/prime_cyclotomic_horizon/run.py --mode production --workers 8
```

Refuses to run on a dirty working tree. Produces `raw_results.json`, `verdict.json`, `summary.json`, `raw_arrays.npz`, `manifest.json`, `receipts.sha256`, and `runtime_telemetry.json` under `results/geometry_of_number/prime_cyclotomic_horizon/`.

## 5. Bit-Exact Deterministic Replay Verification (`python3 -B -O`)

Check out the archived revision (or verify against archived `results/geometry_of_number/prime_cyclotomic_horizon/` directly from the clean `ARCHIVE` commit where `ARCHIVE^ == PIN` and all 12 `BUNDLE_FILES` match `pre_run_bundle_sha256`):

```bash
python3 -B -O experiments/geometry_of_number/prime_cyclotomic_horizon/run.py --mode replay --workers 8
```

Verifies:
1. All 12 `BUNDLE_FILES` match archived `manifest.json` (`pre_run_bundle_sha256` exact match).
2. Clean Git ancestry (`HEAD == PIN` or `HEAD` contains `PIN` as an ancestor with zero diff on all 12 `BUNDLE_FILES`).
3. Full re-execution of all `85` production worlds (`800001..800085`) matches all `6` deterministic archived files (`raw_results.json`, `verdict.json`, `summary.json`, `raw_arrays.npz`, `manifest.json`, `receipts.sha256`) byte-for-byte.

## 6. Verify SHA-256 Sidecar

```bash
(cd results/geometry_of_number/prime_cyclotomic_horizon && shasum -a 256 -c receipts.sha256)
```
