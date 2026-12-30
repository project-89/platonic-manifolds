# Replay & Independent Verification Guide — Experiment R-J17

All commands below run from the root of `platonic-manifolds` (`research/faithful-gauge-coherence-capital`) using repository-relative paths and zero external network access.

## 1. Verify Formal Lean 4 Companion (`10` Declarations, `0 sorry`, Standard Axioms Only)

```bash
python3 -B experiments/geometry_of_number/infinite_drumhead_recovery_proof/check.py \
  --foundation /path/to/foundation
python3 -B -O experiments/geometry_of_number/infinite_drumhead_recovery_proof/check.py \
  --foundation /path/to/foundation
```

## 2. Run Unit Tests (`-B` and `-B -O`)

```bash
python3 -B -m unittest experiments/geometry_of_number/infinite_drumhead_recovery/test_infinite_drumhead_recovery.py -v
python3 -B -O -m unittest experiments/geometry_of_number/infinite_drumhead_recovery/test_infinite_drumhead_recovery.py -v
```

## 3. Run DEV Smoke Split (`--smoke`, Strictly Disjoint from Confirmatory)

```bash
python3 -B experiments/geometry_of_number/infinite_drumhead_recovery/run.py --smoke --workers 4
```

## 4. Verify Immutable Sealed Confirmatory Archive (Bit-Exact Deterministic Replay)

```bash
python3 -B -O experiments/geometry_of_number/infinite_drumhead_recovery/run.py --replay-verify --workers 8
python3 -B experiments/geometry_of_number/infinite_drumhead_recovery/run.py --replay-verify --workers 8
```

This checks `receipts.sha256`, verifies `pre_run_bundle_sha256` against the locked 12-file pre-run bundle, replays all confirmatory tasks deterministically in a temporary directory, and compares SHA-256 digests of `summary.json`, `per_world.jsonl`, `raw_arrays.npz`, and `receipts.sha256` bit-for-bit against the archived receipts.
