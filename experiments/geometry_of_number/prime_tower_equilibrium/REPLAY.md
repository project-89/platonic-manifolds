# Experiment R-X13 Deterministic Replay Guide

## 1. Verify the Lean 4 Proof Packet (`15` Declarations, `0 sorry`, Standard Axioms Only)

```sh
PATH="$HOME/.elan/bin:$PATH" python3 -B experiments/geometry_of_number/prime_tower_equilibrium_proof/check.py --foundation /path/to/foundation
PATH="$HOME/.elan/bin:$PATH" python3 -B -O experiments/geometry_of_number/prime_tower_equilibrium_proof/check.py --foundation /path/to/foundation
```

## 2. Run Unit, Mathematical-Identity, Coupled First-Law & Restore Tests

```sh
python3 -B -m pytest experiments/geometry_of_number/prime_tower_equilibrium/test_prime_tower_equilibrium.py -v
```

## 3. Run Full Bit-Exact Confirmatory Replay (Zero Cached Outputs Read)

From a clean checkout of `platonic-manifolds` at the archived raw commit (or any descendant commit with unchanged `prime_tower_equilibrium/` and `prime_tower_equilibrium_proof/`):

```sh
python3 -B -O -m experiments.geometry_of_number.prime_tower_equilibrium.run --mode replay --expected results/geometry_of_number/prime_tower_equilibrium --workers 8
```

This enforces clean Git `HEAD`, archived execution-pin ancestry, exact `pre_run_bundle_sha256` identity, re-executes all `137` production worlds across Gates 1–6 from scratch into a fresh temporary directory, and verifies byte-for-byte SHA-256 identity across `raw_results.json`, `verdict.json`, `summary.json`, `raw_arrays.npz`, `manifest.json`, and `receipts.sha256`.
