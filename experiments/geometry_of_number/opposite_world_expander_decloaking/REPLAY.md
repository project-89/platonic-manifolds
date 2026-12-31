# Reproducibility & Bit-Exact Replay — Experiment `R-J20` (`opposite_world_expander_decloaking`)

All commands run from the `platonic-manifolds` repository root.

## 1. Verify the Lean 4 Formal Companion (`10/10` declarations, `0 sorry`, standard axioms only)

```bash
python3 -B -O experiments/geometry_of_number/opposite_world_expander_decloaking_proof/check.py \
  --foundation /path/to/foundation
python3 -B experiments/geometry_of_number/opposite_world_expander_decloaking_proof/check.py \
  --foundation /path/to/foundation
```

## 2. Run Unit Tests & Verify Locked Pre-Run Bundle SHA-256

```bash
python3 -B -O -m unittest discover -s experiments/geometry_of_number/opposite_world_expander_decloaking -v
python3 -B -m unittest discover -s experiments/geometry_of_number/opposite_world_expander_decloaking -v
python3 -B -O experiments/geometry_of_number/opposite_world_expander_decloaking/run.py --print-bundle-sha
```

## 3. Run DEV Smoke (`[810_000..849_999]`, zero overlap with confirm)

```bash
python3 -B -O experiments/geometry_of_number/opposite_world_expander_decloaking/run.py --smoke --workers 8
```

## 4. Bit-Exact Sealed Confirmatory Replay (`[850_000..899_999]`)

```bash
python3 -B -O experiments/geometry_of_number/opposite_world_expander_decloaking/run.py --replay-verify --workers 8
python3 -B experiments/geometry_of_number/opposite_world_expander_decloaking/run.py --replay-verify --workers 8
(cd results/geometry_of_number/opposite_world_expander_decloaking && shasum -a 256 -c receipts.sha256)
```
