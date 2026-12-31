# Deterministic Replay & Verification Guide — Experiment `R-J19`

All commands run from the `platonic-manifolds` repository root (worktree branch `research/faithful-gauge-coherence-capital`).

## 1. Verify Lean 4 Companion (`10/10` Declarations, `0 sorry`)

```bash
python3 -B -O experiments/geometry_of_number/living_shortcut_uncloaking_bridge_proof/check.py \
  --foundation <path-to-foundation-at-e62d4f1b>
python3 -B experiments/geometry_of_number/living_shortcut_uncloaking_bridge_proof/check.py \
  --foundation <path-to-foundation-at-e62d4f1b>
```

## 2. Run Unit Tests & DEV Smoke Split (`-B -O` and `-B`)

```bash
python3 -B -O experiments/geometry_of_number/living_shortcut_uncloaking_bridge/test_living_shortcut_uncloaking_bridge.py
python3 -B experiments/geometry_of_number/living_shortcut_uncloaking_bridge/test_living_shortcut_uncloaking_bridge.py
python3 -B -O experiments/geometry_of_number/living_shortcut_uncloaking_bridge/run.py --print-bundle-sha
python3 -B -O experiments/geometry_of_number/living_shortcut_uncloaking_bridge/run.py --smoke --workers 8
```

## 3. Execute Sealed Confirmatory Run (Once, Only on Clean `PIN` Git `HEAD`)

```bash
python3 -B -O experiments/geometry_of_number/living_shortcut_uncloaking_bridge/run.py --confirm --workers 8
```

Outputs `4` deterministic files in `results/geometry_of_number/living_shortcut_uncloaking_bridge/`:
`summary.json`, `per_world.jsonl`, `raw_arrays.npz`, and `receipts.sha256`.

## 4. Bit-Exact Replay Verification (`-B -O` and `-B`)

```bash
python3 -B -O experiments/geometry_of_number/living_shortcut_uncloaking_bridge/run.py --replay-verify --workers 8
python3 -B experiments/geometry_of_number/living_shortcut_uncloaking_bridge/run.py --replay-verify --workers 8
```
