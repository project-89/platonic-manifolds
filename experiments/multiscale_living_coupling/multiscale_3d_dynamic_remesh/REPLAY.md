# Experiment MS-5 Deterministic Replay Instructions (`REPLAY.md`)

All commands below execute strictly from repository root without modifying any tracked file. Verify clean repository state (`git status --porcelain`) alongside replay, since `--verify-replay` substitutes archived Git provenance metadata when comparing archive hashes.

## 1. Independent Lean 4 Kernel Verification (`10/10` public theorems, `0 sorry`)
```bash
python3 -B -O experiments/multiscale_living_coupling/multiscale_3d_failure_success_proof/check.py --foundation <path-to-foundation>
python3 -B    experiments/multiscale_living_coupling/multiscale_3d_failure_success_proof/check.py --foundation <path-to-foundation>
```

## 2. Live Unit & Regression Suite (`14/14` tests, dual-mode)
```bash
python3 -B -O -m unittest experiments/multiscale_living_coupling/multiscale_3d_dynamic_remesh/test_multiscale_3d_dynamic_remesh.py -v
python3 -B    -m unittest experiments/multiscale_living_coupling/multiscale_3d_dynamic_remesh/test_multiscale_3d_dynamic_remesh.py -v
```

## 3. DEV Smoke Run (Non-Archive Scratch Output)
```bash
python3 -B -O experiments/multiscale_living_coupling/multiscale_3d_dynamic_remesh/run.py --split dev --workers 8 --out /tmp/ms5_dev_smoke
```

## 4. Immutable `SEALED_CONFIRM` Run (Requires Clean Git `PIN`)
```bash
git status --porcelain  # must be empty
python3 -B -O experiments/multiscale_living_coupling/multiscale_3d_dynamic_remesh/run.py --split sealed --workers 8
```

## 5. Bit-Exact Full-Suite Replay Against `ARCHIVE` (Dual-Mode)
```bash
git status --porcelain  # verify clean checkout before replay
python3 -B -O experiments/multiscale_living_coupling/multiscale_3d_dynamic_remesh/run.py --verify-replay results/multiscale_living_coupling/multiscale_3d_dynamic_remesh --workers 8
python3 -B    experiments/multiscale_living_coupling/multiscale_3d_dynamic_remesh/run.py --verify-replay results/multiscale_living_coupling/multiscale_3d_dynamic_remesh --workers 8
```
