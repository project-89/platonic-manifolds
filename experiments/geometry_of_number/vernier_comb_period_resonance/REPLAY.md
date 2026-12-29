# Deterministic Replay Guide — Experiment `R-J12` (`vernier_comb_period_resonance`)

## 1. Verify Formal Lean 4 Proof Packet

```bash
python3 -B experiments/geometry_of_number/vernier_comb_period_resonance_proof/check.py --foundation /path/to/foundation
python3 -B -O experiments/geometry_of_number/vernier_comb_period_resonance_proof/check.py --foundation /path/to/foundation
```

Expected: `VERIFIED 12 declarations, 0 sorry, standard axioms only.`

## 2. Verify Unit Tests (`-B` and `-B -O`)

```bash
python3 -B -m unittest discover -s experiments/geometry_of_number/vernier_comb_period_resonance -p "test_*.py" -v
python3 -B -O -m unittest discover -s experiments/geometry_of_number/vernier_comb_period_resonance -p "test_*.py" -v
```

## 3. Verify `pre_run_bundle_sha256` & Bit-Exact Confirmatory Replay

```bash
python3 -B experiments/geometry_of_number/vernier_comb_period_resonance/run.py --print-bundle-sha
python3 -B -O experiments/geometry_of_number/vernier_comb_period_resonance/run.py --verify-replay --workers 8
(cd results/geometry_of_number/vernier_comb_period_resonance && shasum -a 256 -c receipts.sha256)
```

Expected: `[REPLAY VERIFIED BIT-EXACT] 4/4 archive artifacts match SHA-256` and `4/4 OK`.
