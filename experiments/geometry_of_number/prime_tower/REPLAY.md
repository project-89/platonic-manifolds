# Experiment R-X11 Deterministic Replay Guide

## 1. Verify the Lean 4 Proof Packet (`32` Declarations, `0 sorry`, Standard Axioms Only)

```sh
PATH="$HOME/.elan/bin:$PATH" python3 -B experiments/geometry_of_number/prime_tower_proof/check.py --foundation /path/to/foundation
PATH="$HOME/.elan/bin:$PATH" python3 -B -O experiments/geometry_of_number/prime_tower_proof/check.py --foundation /path/to/foundation
```

## 2. Run Unit, Analytical-Gradient & Invariant Self-Tests

```sh
python3 -B experiments/geometry_of_number/prime_tower/test_prime_tower.py
```

## 3. Run Full Bit-Exact Confirmatory Replay (Zero Cached Outputs Read)

From a clean checkout of `platonic-manifolds` at the locked commit (or any descendant commit with unchanged `prime_tower/` and `prime_tower_proof/`):

```sh
python3 -B -O experiments/geometry_of_number/prime_tower/run.py --mode replay --expected results/geometry_of_number/prime_tower --workers 8
```

This enforces clean Git `HEAD`, archived pin ancestry, exact bundle SHA-256 identity, re-executes all 106 production worlds across Gates 1–6 from scratch into a fresh temporary directory, and verifies byte-for-byte SHA-256 identity on `raw_results.json`, `verdict.json`, `summary.json`, `raw_arrays.npz`, `manifest.json`, and `receipts.sha256`.
