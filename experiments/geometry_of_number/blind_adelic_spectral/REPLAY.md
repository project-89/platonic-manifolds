# Deterministic Replay Instructions — Experiment `R-J14` (`blind_adelic_spectral`)

## 1. Verify the Lean 4 Formal Proof (`10` Declarations, `0 sorry`)

```bash
python3 -B experiments/geometry_of_number/blind_adelic_spectral_proof/check.py --foundation /path/to/foundation
python3 -B -O experiments/geometry_of_number/blind_adelic_spectral_proof/check.py --foundation /path/to/foundation
```

Expected: `VERIFIED 10 declarations, 0 sorry, standard axioms only.`

## 2. Run Unit Tests & `DEV` Smoke Check

```bash
python3 -B -m unittest experiments/geometry_of_number/blind_adelic_spectral/test_blind_adelic_spectral.py -v
python3 -B -O -m unittest experiments/geometry_of_number/blind_adelic_spectral/test_blind_adelic_spectral.py -v
python3 -B experiments/geometry_of_number/blind_adelic_spectral/run.py --smoke --workers 4
```

## 3. Print Pre-Run Bundle Digest

```bash
python3 -B experiments/geometry_of_number/blind_adelic_spectral/run.py --print-bundle-sha
```

## 4. Execute Locked Sealed Confirmatory Run (Clean Git Tree Required)

```bash
python3 -B experiments/geometry_of_number/blind_adelic_spectral/run.py --confirm --workers 8
```

## 5. Bit-Exact Replay Verification (`-B -O`)

```bash
python3 -B -O experiments/geometry_of_number/blind_adelic_spectral/run.py --verify-replay --workers 8
```

Expected: `BIT-EXACT REPLAY VERIFIED (4/4 files match SHA-256).`
