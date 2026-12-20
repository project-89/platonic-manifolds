# Experiment R-X17 Reproducibility & Bit-Exact Deterministic Replay Guide

## 0. Numerical Runtime Environment

Bit-exact deterministic SHA-256 replay of floating-point trajectories (`raw_results.json`, `raw_arrays.npz`) requires matching the reference numerical stack (while statistical and gate-verdict reproducibility holds across standard Python/NumPy/SciPy installations):
- **Python:** `3.11.2`
- **NumPy:** `2.3.5`
- **SciPy:** `1.17.0`
- **Threading / BLAS:** `run.py` pins `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `VECLIB_MAXIMUM_THREADS=1`, and `NUMEXPR_NUM_THREADS=1` prior to importing NumPy (reference execution on macOS ARM64 / Accelerate).

## 1. Verify the Lean 4 Formal Proof Packet (`-B` and `-B -O`)

```bash
python3 -B experiments/geometry_of_number/adiabatic_one_wave_proof/check.py --foundation /path/to/foundation
python3 -B -O experiments/geometry_of_number/adiabatic_one_wave_proof/check.py --foundation /path/to/foundation
```

Requires Foundation pinned at `18f6765b378fb3f6eda61cf53f9e10a4984bac7b` (`Lean v4.31.0-rc1`, `10` declarations, `0 sorry`, standard axioms only).

## 2. Run Unit, Invariant & Import-Coverage Suite

```bash
python3 -B -m pytest -q experiments/geometry_of_number/adiabatic_one_wave/test_adiabatic_one_wave.py
```

## 3. Development Smoke Check (`--mode dev`, Reserved DEV Seeds `1090001..1090006`)

```bash
python3 -B experiments/geometry_of_number/adiabatic_one_wave/run.py --mode dev --workers 8 --out /tmp/rx17_dev_smoke
```

## 4. Clean Confirmatory Production Execution (From Locked `PIN` Commit)

```bash
python3 -B experiments/geometry_of_number/adiabatic_one_wave/run.py --mode production --workers 8
```

Refuses to run on a dirty working tree. Executes all `78` disjoint production worlds (`1000001..1000078`) and writes `raw_results.json`, `verdict.json`, `summary.json`, `raw_arrays.npz`, `manifest.json`, `receipts.sha256`, and `runtime_telemetry.json` under `results/geometry_of_number/adiabatic_one_wave/`.

## 5. Bit-Exact Deterministic Replay Verification (`python3 -B -O`)

Run from the clean `ARCHIVE` commit (`ARCHIVE^ == PIN`, `0`-byte diff on all `14` `BUNDLE_FILES`):

```bash
python3 -B -O experiments/geometry_of_number/adiabatic_one_wave/run.py --mode replay --workers 8
```

Verifies exact `pre_run_bundle_sha256`, clean Git ancestry from `PIN`, and byte-for-byte reproduction of all `6` deterministic archived artifacts (`raw_results.json`, `verdict.json`, `summary.json`, `raw_arrays.npz`, `manifest.json`, `receipts.sha256`).

## 6. Verify SHA-256 Sidecar

```bash
(cd results/geometry_of_number/adiabatic_one_wave && shasum -a 256 -c receipts.sha256)
```
