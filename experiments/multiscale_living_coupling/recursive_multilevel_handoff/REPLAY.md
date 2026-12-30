# Deterministic Replay & Live Benchmark Guide — Experiment MS-3 (`recursive_multilevel_handoff`)

All sealed confirmatory physics receipts (`summary.json`, `per_world.jsonl`, `raw_arrays.npz`, `receipts.sha256`) are 100% deterministic and reproducible byte-for-byte from a clean Git checkout. Live wall-clock speedup is verified separately via `bench_wallclock.py` under pinned single-threaded BLAS/OpenMP settings.

## 1. Verify Formal Lean 4 Companion (`12/12` declarations, `0 sorry`, standard axioms only)
```bash
python3 -B -O experiments/multiscale_living_coupling/recursive_multilevel_handoff_proof/check.py \
  --foundation /path/to/foundation
python3 -B experiments/multiscale_living_coupling/recursive_multilevel_handoff_proof/check.py \
  --foundation /path/to/foundation
```

## 2. Run Unit Tests (`11/11` tests, identical under `-B -O` and `-B`)
```bash
python3 -B -O experiments/multiscale_living_coupling/recursive_multilevel_handoff/test_recursive_multilevel_handoff.py
python3 -B experiments/multiscale_living_coupling/recursive_multilevel_handoff/test_recursive_multilevel_handoff.py
```

## 3. Run Development Smoke (`DEV_SMOKE`, disjoint seeds `5100001..5100308`)
```bash
python3 -B -O experiments/multiscale_living_coupling/recursive_multilevel_handoff/run.py --split dev --workers 4
```

## 4. Run Sealed Confirmatory Production (from clean `PIN` commit only)
```bash
python3 -B -O experiments/multiscale_living_coupling/recursive_multilevel_handoff/run.py --split sealed --workers 4
```

## 5. Independent Bit-Exact Replay Check (verifies `4/4` SHA-256 receipts against archived output)
```bash
python3 -B -O experiments/multiscale_living_coupling/recursive_multilevel_handoff/run.py --replay-check --workers 4
python3 -B experiments/multiscale_living_coupling/recursive_multilevel_handoff/run.py --replay-check --workers 4
```

## 6. Run Live Interleaved Single-Threaded Wall-Clock Speedup Benchmark (hardware-dependent)
```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python3 -B -O experiments/multiscale_living_coupling/recursive_multilevel_handoff/bench_wallclock.py --reps 3
```
