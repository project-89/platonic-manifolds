# Experiment R-X14 Deterministic Replay & Verification Guide

All commands run from the `platonic-manifolds` repository root on a clean Git checkout of the archived revision (`ARCHIVE`, whose parent is the pre-run execution pin `PIN`).

## 1. Verify the Lean 4 Proof Packet (`0 sorry`, Standard Axioms Only)

```sh
PATH="$HOME/.elan/bin:$PATH" python3 -B experiments/geometry_of_number/prime_ladder_phase_proof/check.py --foundation /path/to/foundation
PATH="$HOME/.elan/bin:$PATH" python3 -B -O experiments/geometry_of_number/prime_ladder_phase_proof/check.py --foundation /path/to/foundation
```

Requires a clean checkout of `project-89/foundation` at commit `18f6765b378fb3f6eda61cf53f9e10a4984bac7b`.

## 2. Run Unit & Physics-Invariant Regression Tests

```sh
python3 -B -m pytest -q experiments/geometry_of_number/prime_ladder_phase/test_prime_ladder_phase.py
```

## 3. Fast DEV Smoke Run (Disjoint Seeds `790001..790010`)

```sh
python3 -B -m experiments.geometry_of_number.prime_ladder_phase.run --mode dev --workers 4
```

## 4. Full 193-World Bit-Exact Deterministic Replay (`-B -O`)

```sh
python3 -B -O -m experiments.geometry_of_number.prime_ladder_phase.run \
  --mode replay \
  --expected results/geometry_of_number/prime_ladder_phase \
  --workers 8
```

`--mode replay` enforces:
1. Clean Git `HEAD`,
2. `execution_pin_commit` is an ancestor of `HEAD` with zero diff across all `BUNDLE_FILES`,
3. Live `pre_run_bundle_sha256` matches `manifest.json`,
4. Full re-execution of all `193` disjoint production worlds (`700001..700193`) produces bit-identical SHA-256 digests across `raw_results.json`, `verdict.json`, `summary.json`, `raw_arrays.npz`, `manifest.json`, and `receipts.sha256`.

## 5. Independent Receipt Check

```sh
(cd results/geometry_of_number/prime_ladder_phase && shasum -a 256 -c receipts.sha256)
python3 -B scripts/check_large_blobs.py
```
