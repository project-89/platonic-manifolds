# Deterministic Replay & Verification Guide — Experiment `R-J18`

All commands run from the repository root (`platonic-manifolds` worktree on branch `research/faithful-gauge-coherence-capital`):

## 1. Verify Lean 4 Companion (`10` declarations, `0 sorry`, standard axioms only)

```bash
python3 -B -O experiments/geometry_of_number/large_emergent_2d_sheet_proof/check.py \
  --foundation <path-to-foundation-at-e62d4f1b>
python3 -B experiments/geometry_of_number/large_emergent_2d_sheet_proof/check.py \
  --foundation <path-to-foundation-at-e62d4f1b>
```

## 2. Run Unit Tests (`-B -O` and `-B`)

```bash
python3 -B -O -m unittest experiments/geometry_of_number/large_emergent_2d_sheet/test_large_emergent_2d_sheet.py -v
python3 -B -m unittest experiments/geometry_of_number/large_emergent_2d_sheet/test_large_emergent_2d_sheet.py -v
```

## 3. Verify Pre-Run Bundle Digest

```bash
python3 -B experiments/geometry_of_number/large_emergent_2d_sheet/run.py --print-bundle-sha
```

## 4. Run DEV Smoke Split (writes nothing to archive)

```bash
python3 -B experiments/geometry_of_number/large_emergent_2d_sheet/run.py --smoke --workers 8
```

## 5. Run Bit-Exact Confirmatory Replay Verification (after `ARCHIVE`)

```bash
python3 -B -O experiments/geometry_of_number/large_emergent_2d_sheet/run.py --replay-verify --workers 8
python3 -B experiments/geometry_of_number/large_emergent_2d_sheet/run.py --replay-verify --workers 8
```
