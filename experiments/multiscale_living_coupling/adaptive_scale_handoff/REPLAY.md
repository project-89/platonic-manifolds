# Deterministic Replay — Experiment MS-1 (`adaptive_scale_handoff`)

All numerical runs use seeded PCG64 via `numpy.random.default_rng` and zero GPU nondeterminism. For bit-exact cross-run replay, set single-threaded BLAS/OMP environment variables **before** launching Python (in addition to module-level `os.environ.setdefault` guards) and run in a matching Python / NumPy / SciPy stack (author & audit environment: Python `3.11.7`, NumPy `2.4.6`, SciPy `1.17.1`, macOS arm64).

```bash
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
```

## 1. Verify Formal Lean 4 Companion (`10` Main Theorems + `2` Wrap Helpers, `0 sorry`)
```bash
python3 -B experiments/multiscale_living_coupling/adaptive_scale_handoff_proof/check.py \
  --foundation /path/to/foundation
python3 -B -O experiments/multiscale_living_coupling/adaptive_scale_handoff_proof/check.py \
  --foundation /path/to/foundation
```

## 2. Run Unit Tests (`-B` and `-B -O`)
```bash
python3 -B -m unittest \
  experiments/multiscale_living_coupling/adaptive_scale_handoff/test_adaptive_scale_handoff.py -v
python3 -B -O -m unittest \
  experiments/multiscale_living_coupling/adaptive_scale_handoff/test_adaptive_scale_handoff.py -v
```

## 3. Print Pre-Run Bundle SHA-256
```bash
python3 -B experiments/multiscale_living_coupling/adaptive_scale_handoff/run.py --print-bundle-sha
```

## 4. Run DEV Smoke Validation (Does Not Touch Sealed Worlds)
```bash
python3 -B experiments/multiscale_living_coupling/adaptive_scale_handoff/run.py --smoke --workers 8
```

## 5. Run Sealed Confirmatory Production & Bit-Exact Replay Check
```bash
python3 -B experiments/multiscale_living_coupling/adaptive_scale_handoff/run.py --confirm --workers 8
python3 -B -O experiments/multiscale_living_coupling/adaptive_scale_handoff/run.py --replay-check --workers 8
python3 -B experiments/multiscale_living_coupling/adaptive_scale_handoff/run.py --replay-check --workers 8
(cd results/multiscale_living_coupling/adaptive_scale_handoff && shasum -a 256 -c receipts.sha256)
```
