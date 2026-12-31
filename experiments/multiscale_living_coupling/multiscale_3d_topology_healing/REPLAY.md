# Experiment MS-4B Deterministic Replay Instructions (`REPLAY.md`)

All checks below execute strictly from repository root without modifying any tracked file. Verify clean repository state (`git status --porcelain`) alongside replay, since `--verify-replay` substitutes archived Git provenance metadata when comparing archive hashes.

## 1. Independent Lean 4 Kernel Verification (`8/8` public theorems, `0 sorry`)
```bash
python3 -B -O experiments/multiscale_living_coupling/multiscale_3d_topology_healing_proof/check.py --foundation <path-to-foundation>
python3 -B    experiments/multiscale_living_coupling/multiscale_3d_topology_healing_proof/check.py --foundation <path-to-foundation>
```

## 2. Live Unit & Regression Suite (`13/13` tests, dual-mode)
```bash
python3 -B -O -m unittest experiments/multiscale_living_coupling/multiscale_3d_topology_healing/test_multiscale_3d_topology_healing.py -v
python3 -B    -m unittest experiments/multiscale_living_coupling/multiscale_3d_topology_healing/test_multiscale_3d_topology_healing.py -v
```

## 3. DEV Smoke Run (Non-Archive Scratch Output)
```bash
python3 -B -O experiments/multiscale_living_coupling/multiscale_3d_topology_healing/run.py --split dev --workers 8
```

## 4. Immutable `SEALED_CONFIRM` Run (Requires Clean Git `PIN`)
```bash
git status --porcelain  # must be empty
python3 -B -O experiments/multiscale_living_coupling/multiscale_3d_topology_healing/run.py --split sealed --workers 8
```

## 5. Bit-Exact Full-Suite Replay Against `ARCHIVE` (Dual-Mode)
```bash
git status --porcelain  # verify clean checkout before replay
python3 -B -O experiments/multiscale_living_coupling/multiscale_3d_topology_healing/run.py --verify-replay results/multiscale_living_coupling/multiscale_3d_topology_healing --workers 8
python3 -B    experiments/multiscale_living_coupling/multiscale_3d_topology_healing/run.py --verify-replay results/multiscale_living_coupling/multiscale_3d_topology_healing --workers 8
```
