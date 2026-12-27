# Deterministic Replay & Verification — Experiment `R-J10` (`prefreeze_scale_wave_sieve`)

Run all commands from the `platonic-manifolds` repository root with single-threaded BLAS (enforced automatically at the top of `run.py` and `test_prefreeze_scale_wave_sieve.py`):

## 1. Verify Formal Lean 4 Proof Companion (`22` Declarations, `0 sorry`)

```bash
python3 -B experiments/geometry_of_number/prefreeze_scale_wave_sieve_proof/check.py \
  --foundation <path-to-clean-foundation-checkout-at-18f6765b>
python3 -B -O experiments/geometry_of_number/prefreeze_scale_wave_sieve_proof/check.py \
  --foundation <path-to-clean-foundation-checkout-at-18f6765b>
```

## 2. Run Unit Tests & Development Smoke Check (Leaves `>= 1700000` Sealed)

```bash
python3 -B -m unittest experiments/geometry_of_number/prefreeze_scale_wave_sieve/test_prefreeze_scale_wave_sieve.py
python3 -B -O -m unittest experiments/geometry_of_number/prefreeze_scale_wave_sieve/test_prefreeze_scale_wave_sieve.py
python3 -B experiments/geometry_of_number/prefreeze_scale_wave_sieve/run.py --smoke --workers 8
```

## 3. Execute Confirmatory Run (Requires Clean Git `HEAD` at Locked `PIN`)

```bash
python3 -B experiments/geometry_of_number/prefreeze_scale_wave_sieve/run.py --confirm --workers 8
```

## 4. Verify Bit-Exact SHA-256 Deterministic Replay (`-B -O`)

```bash
python3 -B -O experiments/geometry_of_number/prefreeze_scale_wave_sieve/run.py --verify-replay --workers 8
(cd results/geometry_of_number/prefreeze_scale_wave_sieve && shasum -a 256 -c receipts.sha256)
```
