# Deterministic Replay Instructions — Experiment `R-J13` (`adelic_metriplectic_coherence`)

## 1. Verify the Lean 4 Formal Proof (`12` Declarations, `0 sorry`)

```bash
python3 -B experiments/geometry_of_number/adelic_metriplectic_coherence_proof/check.py --foundation /path/to/foundation
python3 -B -O experiments/geometry_of_number/adelic_metriplectic_coherence_proof/check.py --foundation /path/to/foundation
```

Expected: `VERIFIED 12 declarations, 0 sorry, standard axioms only.`

## 2. Run Unit Tests & `DEV` Smoke Check

```bash
python3 -B -m unittest experiments/geometry_of_number/adelic_metriplectic_coherence/test_adelic_metriplectic_coherence.py -v
python3 -B -O -m unittest experiments/geometry_of_number/adelic_metriplectic_coherence/test_adelic_metriplectic_coherence.py -v
python3 -B experiments/geometry_of_number/adelic_metriplectic_coherence/run.py --smoke --workers 4
```

## 3. Print Pre-Run Bundle Digest

```bash
python3 -B experiments/geometry_of_number/adelic_metriplectic_coherence/run.py --print-bundle-sha
```

## 4. Execute Locked Sealed Confirmatory Run (Clean Git Tree Required)

```bash
python3 -B experiments/geometry_of_number/adelic_metriplectic_coherence/run.py --confirm --workers 8
```

## 5. Bit-Exact Replay Verification (`-B -O`)

```bash
python3 -B -O experiments/geometry_of_number/adelic_metriplectic_coherence/run.py --verify-replay --workers 8
```

Expected: `BIT-EXACT REPLAY VERIFIED (4/4 files match SHA-256).`
