# Reproducing Experiment R-J16 (`crt_invariant_compression_wall`)

## 1. Verify Formal Lean 4 Companion (`10` Declarations, `0 sorry`)

```bash
python3 -B experiments/geometry_of_number/crt_invariant_compression_wall_proof/check.py \
  --foundation <path/to/foundation>
python3 -B -O experiments/geometry_of_number/crt_invariant_compression_wall_proof/check.py \
  --foundation <path/to/foundation>
```

## 2. Run Unit Tests (`-B` and `-B -O`)

```bash
python3 -B -m unittest experiments/geometry_of_number/crt_invariant_compression_wall/test_crt_invariant_compression_wall.py -v
python3 -B -O -m unittest experiments/geometry_of_number/crt_invariant_compression_wall/test_crt_invariant_compression_wall.py -v
```

## 3. Print Pre-Run Bundle SHA-256 & Run `DEV` Smoke

```bash
python3 -B experiments/geometry_of_number/crt_invariant_compression_wall/run.py --print-bundle-sha
python3 -B experiments/geometry_of_number/crt_invariant_compression_wall/run.py --smoke --workers 8
```

## 4. Execute Sealed Confirmatory Run (Clean `PIN` Commit Only)

```bash
python3 -B experiments/geometry_of_number/crt_invariant_compression_wall/run.py --confirm --workers 8
(cd results/geometry_of_number/crt_invariant_compression_wall && shasum -a 256 -c receipts.sha256)
```

## 5. Bit-Exact Deterministic Replay Verification (`-B -O` and `-B`)

```bash
python3 -B -O experiments/geometry_of_number/crt_invariant_compression_wall/run.py --verify-replay --workers 8
python3 -B experiments/geometry_of_number/crt_invariant_compression_wall/run.py --verify-replay --workers 8
```
