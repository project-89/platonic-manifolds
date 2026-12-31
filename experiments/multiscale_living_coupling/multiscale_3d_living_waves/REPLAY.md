# Replay & Verification Instructions (Experiment MS-4)

All commands run from the `platonic-manifolds` repository root.

## 1. Verify Lean 4 Formal Spine (10 Declarations, 0 `sorry`)

```bash
python3 -B -O experiments/multiscale_living_coupling/multiscale_3d_living_waves_proof/check.py \
  --foundation /path/to/coherence-lattice/foundation
python3 -B experiments/multiscale_living_coupling/multiscale_3d_living_waves_proof/check.py \
  --foundation /path/to/coherence-lattice/foundation
```

## 2. Run Unit & Zero-Omission Memory Tests

```bash
python3 -B -O -m unittest discover -s experiments/multiscale_living_coupling/multiscale_3d_living_waves -v
python3 -B -m unittest discover -s experiments/multiscale_living_coupling/multiscale_3d_living_waves -v
```

## 3. Verify Bit-Exact Sealed Confirmatory Archive Replay

```bash
python3 -B -O experiments/multiscale_living_coupling/multiscale_3d_living_waves/run.py --replay-check --workers 4
python3 -B experiments/multiscale_living_coupling/multiscale_3d_living_waves/run.py --replay-check --workers 4
shasum -a 256 -c results/multiscale_living_coupling/multiscale_3d_living_waves/receipts.sha256
```

## 4. Run Standalone Single-Threaded 3D Wall-Clock Scaling Benchmark (`32³` → `64³` → `128³`)

```bash
python3 -B -O experiments/multiscale_living_coupling/multiscale_3d_living_waves/bench_wallclock.py --reps 3
```
