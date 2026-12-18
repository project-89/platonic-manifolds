# Experiment R-X12 Deterministic Replay Guide

## 1. Verify the Lean 4 Proof Packet (`17` Declarations, `0 sorry`, Standard Axioms Only)

```sh
PATH="$HOME/.elan/bin:$PATH" python3 -B experiments/geometry_of_number/prime_tower_anneal_proof/check.py --foundation /path/to/foundation
PATH="$HOME/.elan/bin:$PATH" python3 -B -O experiments/geometry_of_number/prime_tower_anneal_proof/check.py --foundation /path/to/foundation
```

## 2. Run Unit, Open-System Work-Balance, Handoff & Multiprocessing Self-Tests

```sh
python3 -B experiments/geometry_of_number/prime_tower_anneal/test_prime_tower_anneal.py
```

## 3. Run Full Bit-Exact Confirmatory Replay (Zero Cached Outputs Read)

From a clean checkout of `platonic-manifolds` at the archived raw commit (or any descendant commit with unchanged `prime_tower_anneal/` and `prime_tower_anneal_proof/`):

```sh
python3 -B -O experiments/geometry_of_number/prime_tower_anneal/run.py --mode replay --expected results/geometry_of_number/prime_tower_anneal --workers 8
```

This enforces clean Git `HEAD`, archived execution-pin ancestry, exact bundle SHA-256 identity, re-executes all `111` production worlds across Gates 1–6 from scratch into a fresh temporary directory, and verifies byte-for-byte SHA-256 identity across `raw_results.json`, `verdict.json`, `summary.json`, `raw_arrays.npz`, `manifest.json`, and `receipts.sha256`.
