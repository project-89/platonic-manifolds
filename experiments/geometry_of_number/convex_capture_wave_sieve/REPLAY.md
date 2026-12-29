# Deterministic Replay & Verification Guide — Experiment `R-J11` (`convex_capture_wave_sieve`)

All confirmatory executions enforce single-threaded BLAS (`OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `VECLIB_MAXIMUM_THREADS=1`, `NUMEXPR_NUM_THREADS=1`), deterministic SHA-256 sub-seeds, and sorted `.npz` packing so results reproduce bit-for-bit across `python3 -B` and `python3 -B -O`.

## 1. Formal Lean 4 Companion Verification (`25` Declarations)

```bash
python3 -B experiments/geometry_of_number/convex_capture_wave_sieve_proof/check.py \
  --foundation <path-to-clean-foundation-at-18f6765b378fb3f6eda61cf53f9e10a4984bac7b>
python3 -B -O experiments/geometry_of_number/convex_capture_wave_sieve_proof/check.py \
  --foundation <path-to-clean-foundation-at-18f6765b378fb3f6eda61cf53f9e10a4984bac7b>
```

## 2. Unit Tests & Split-Seal Hygiene (`DEV_SEEDS` Only)

```bash
python3 -B -m unittest experiments/geometry_of_number/convex_capture_wave_sieve/test_convex_capture_wave_sieve.py
python3 -B -O -m unittest experiments/geometry_of_number/convex_capture_wave_sieve/test_convex_capture_wave_sieve.py
```

## 3. Pre-Run Dry-Run Smoke Check (`DEV_SEEDS` Only — Never Opens `>= 1800000`)

```bash
python3 -B experiments/geometry_of_number/convex_capture_wave_sieve/run.py --smoke --workers 8
```

## 4. Locked Confirmatory Run & Bit-Exact `-B -O` Replay

```bash
# Requires clean Git HEAD == PIN
python3 -B experiments/geometry_of_number/convex_capture_wave_sieve/run.py --confirm --workers 8

# Bit-exact SHA-256 verification across all 4 archived artifacts under -B -O
python3 -B -O experiments/geometry_of_number/convex_capture_wave_sieve/run.py --verify-replay --workers 8
(cd results/geometry_of_number/convex_capture_wave_sieve && shasum -a 256 -c receipts.sha256)
```
