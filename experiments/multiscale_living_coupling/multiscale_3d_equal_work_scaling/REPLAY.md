# Experiment MS-6 Deterministic Replay & Live Hardware Verification Instructions (`REPLAY.md`)

All commands execute strictly from repository root without modifying any tracked file. Verify clean repository state (`git status --porcelain`) alongside replay, since `--verify-replay` substitutes archived Git provenance metadata when comparing archive hashes.

## 1. Independent Lean 4 Kernel Verification (`8/8` public theorems, `0 sorry`)
```bash
python3 -B -O experiments/multiscale_living_coupling/multiscale_3d_equal_work_proof/check.py --foundation <path-to-foundation>
python3 -B    experiments/multiscale_living_coupling/multiscale_3d_equal_work_proof/check.py --foundation <path-to-foundation>
```

## 2. Live Unit & Regression Suite (`12/12` tests, dual-mode)
```bash
python3 -B -O -m unittest experiments/multiscale_living_coupling/multiscale_3d_equal_work_scaling/test_multiscale_3d_equal_work_scaling.py -v
python3 -B    -m unittest experiments/multiscale_living_coupling/multiscale_3d_equal_work_scaling/test_multiscale_3d_equal_work_scaling.py -v
```

## 3. DEV Calibration Run (Non-Archive Scratch Output, Deterministic + Serial Timing Staged Cleanly)
```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  python3 -B -O experiments/multiscale_living_coupling/multiscale_3d_equal_work_scaling/run.py \
  --split dev --workers 8 --with-timing --out /tmp/ms6_dev_smoke
```

## 4. Immutable `SEALED_CONFIRM` Run + Serial Single-Threaded Timing Ledger (Single Clean-Tree Command from `PIN`)
```bash
git status --porcelain  # must be empty
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  python3 -B -O experiments/multiscale_living_coupling/multiscale_3d_equal_work_scaling/run.py \
  --split sealed --workers 8 --with-timing
```
This stages both the parallel deterministic suite and the serial single-threaded hardware timing suite in an external scratch directory while keeping the repository strictly clean, verifies exact deterministic-vs-timing provenance, and exports all `7` archive receipts into `results/multiscale_living_coupling/multiscale_3d_equal_work_scaling/`.

## 5. Bit-Exact Full-Suite Replay Against `ARCHIVE` (Dual-Mode) & Live Hardware Timing Re-Verification
```bash
git status --porcelain  # verify clean checkout before replay
python3 -B -O experiments/multiscale_living_coupling/multiscale_3d_equal_work_scaling/run.py --verify-replay results/multiscale_living_coupling/multiscale_3d_equal_work_scaling --workers 8
python3 -B    experiments/multiscale_living_coupling/multiscale_3d_equal_work_scaling/run.py --verify-replay results/multiscale_living_coupling/multiscale_3d_equal_work_scaling --workers 8
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  python3 -B -O experiments/multiscale_living_coupling/multiscale_3d_equal_work_scaling/run.py \
  --verify-timing results/multiscale_living_coupling/multiscale_3d_equal_work_scaling
```
