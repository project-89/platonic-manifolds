# Deterministic Replay Instructions — Experiment `R-J7` (`wave_crystal_log_sieve`)

Single-threaded BLAS environment variables (`OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `VECLIB_MAXIMUM_THREADS=1`, `NUMEXPR_NUM_THREADS=1`) are pinned inside `run.py` prior to importing NumPy/SciPy for bit-exact multi-worker replay.

## 1. Verify Formal Lean 4 Companion (`15` declarations, `0 sorry`)

```bash
python3 -B experiments/geometry_of_number/wave_crystal_log_sieve_proof/check.py \
  --foundation ../wt-foundation-faithful-capital
python3 -B -O experiments/geometry_of_number/wave_crystal_log_sieve_proof/check.py \
  --foundation ../wt-foundation-faithful-capital
```

## 2. Unit & Invariant Suite + `DEV_SEEDS` Smoke Check

```bash
uv run --no-project --with numpy --with scipy python3 -B \
  experiments/geometry_of_number/wave_crystal_log_sieve/test_wave_crystal_log_sieve.py
uv run --no-project --with numpy --with scipy python3 -B -O \
  experiments/geometry_of_number/wave_crystal_log_sieve/test_wave_crystal_log_sieve.py
uv run --no-project --with numpy --with scipy python3 -B \
  experiments/geometry_of_number/wave_crystal_log_sieve/run.py --smoke --workers 8
```

## 3. Confirmatory Run (Requires Clean Locked `PIN` Commit) & Bit-Exact `-B -O` Replay

```bash
uv run --no-project --with numpy --with scipy python3 -B \
  experiments/geometry_of_number/wave_crystal_log_sieve/run.py --confirm --workers 8
uv run --no-project --with numpy --with scipy python3 -B -O \
  experiments/geometry_of_number/wave_crystal_log_sieve/run.py --verify-replay --workers 8
```
