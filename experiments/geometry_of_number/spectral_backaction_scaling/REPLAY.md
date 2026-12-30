# Deterministic Replay Instructions — Experiment R-J15 (`spectral_backaction_scaling`)

## 1. Verify Formal Lean 4 Companion (`-B` and `-B -O`)
```bash
python3 -B experiments/geometry_of_number/spectral_backaction_scaling_proof/check.py --foundation <path-to-foundation>
python3 -B -O experiments/geometry_of_number/spectral_backaction_scaling_proof/check.py --foundation <path-to-foundation>
```

## 2. Run Unit & Regression Tests (`-B` and `-B -O`)
```bash
python3 -B -m unittest experiments/geometry_of_number/spectral_backaction_scaling/test_spectral_backaction_scaling.py -v
python3 -B -O -m unittest experiments/geometry_of_number/spectral_backaction_scaling/test_spectral_backaction_scaling.py -v
```

## 3. Verify Pre-Run Bundle Digest & Sealed Archive Checksums
```bash
python3 -B experiments/geometry_of_number/spectral_backaction_scaling/run.py --print-bundle-sha
(cd results/geometry_of_number/spectral_backaction_scaling && shasum -a 256 -c receipts.sha256)
```

## 4. Full Bit-Exact Confirmatory Replay (`-B -O` and `-B`)
```bash
python3 -B -O experiments/geometry_of_number/spectral_backaction_scaling/run.py --verify-replay --workers 8
python3 -B experiments/geometry_of_number/spectral_backaction_scaling/run.py --verify-replay --workers 8
```
Expected output: `BIT-EXACT REPLAY VERIFIED (4/4 files match SHA-256).`
