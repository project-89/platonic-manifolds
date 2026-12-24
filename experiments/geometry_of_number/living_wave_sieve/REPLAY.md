# Deterministic Replay & Verification Contract — Experiment `R-J6` (`living_wave_sieve`)

## Environment & Single-Threaded BLAS Contract

`experiments/geometry_of_number/living_wave_sieve/run.py` pins single-threaded BLAS environment variables (`OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `VECLIB_MAXIMUM_THREADS=1`, `NUMEXPR_NUM_THREADS=1`) before importing `numpy` or `scipy` so all ODE trajectories, linear solves, and random streams replay bit-for-bit deterministically across runs and under both `python3 -B` and `python3 -B -O`.

## 1. Independent Lean 4 Kernel Verification (`LivingWaveSieve.lean`)

Verify all 14 machine-checked declarations (`0 sorry`, standard axioms `[propext, Classical.choice, Quot.sound]` only) against `Foundation` commit `18f6765b378fb3f6eda61cf53f9e10a4984bac7b`:

```bash
python3 -B experiments/geometry_of_number/living_wave_sieve_proof/check.py --foundation <path-to-foundation>
python3 -B -O experiments/geometry_of_number/living_wave_sieve_proof/check.py --foundation <path-to-foundation>
```

## 2. Offline Unit & Invariant Suite (`-B` and `-B -O`)

```bash
PYTHONPATH=. uv run --no-project --with numpy --with scipy python3 -B -m unittest experiments/geometry_of_number/living_wave_sieve/test_living_wave_sieve.py
PYTHONPATH=. uv run --no-project --with numpy --with scipy python3 -B -O -m unittest experiments/geometry_of_number/living_wave_sieve/test_living_wave_sieve.py
```

## 3. Confirmatory Production Run (From Clean Locked `PIN` Commit)

```bash
PYTHONPATH=. uv run --no-project --with numpy --with scipy python3 -B experiments/geometry_of_number/living_wave_sieve/run.py --confirm --workers 8
```

This writes the immutable archive under `results/geometry_of_number/living_wave_sieve/`:
- `verdict.json` — Gate-by-gate pass/fail outcomes, exact Holm-Bonferroni sign-test $p$-values, Wilcoxon companion $p$-values, 95% bootstrap CIs, diagnostics, commit SHA, and `pre_run_bundle_sha256`.
- `gate1_audit.json` — Analytical identity residuals, Störmer–Verlet shadow-Hamiltonian drifts, autonomous Lyapunov ascent checks, and RK2 step-refinement ratios.
- `per_world.json` — Raw per-world / per-device metrics across all 72 confirmatory worlds (`24` Gate 2 + `24` Gate 3 + `24` Gate 4).
- `raw_arrays.npz` — Settled coupling arrays and emergent ruler coordinates (`git add -f` in `ARCHIVE`).
- `receipts.sha256` — Standard `shasum -a 256 -c` manifest over all result artifacts.

## 4. Bit-Exact `-B -O` Deterministic Replay & Receipt Re-Verification

```bash
PYTHONPATH=. uv run --no-project --with numpy --with scipy python3 -B -O experiments/geometry_of_number/living_wave_sieve/run.py --verify-replay --workers 8
(cd results/geometry_of_number/living_wave_sieve && shasum -a 256 -c receipts.sha256)
```
