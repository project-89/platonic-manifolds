# Experiment NA-1 Exact Replay Guide

All commands are run from the repository root (`platonic-manifolds` worktree on branch `research/na1-nonabelian-composition`).

## 1. Dual-Mode Lean 4 Formal Companion Verification (`8` Theorems, `0 sorry`)

Pass the path to a checkout of `project-89/foundation` at commit `>= 1edaddf749056dc3d69cccabc2cad818e8217ea9`:

```bash
python3 -B -O experiments/nonabelian_symmetry_composition/nonabelian_symmetry_composition_proof/check.py \
  --foundation <path-to-foundation>

python3 -B experiments/nonabelian_symmetry_composition/nonabelian_symmetry_composition_proof/check.py \
  --foundation <path-to-foundation>
```

Expected output in both modes:
```text
VERIFIED 8 declarations, 0 sorry, standard axioms only
```

## 2. Dual-Mode Unit & 8-Theorem Witness Tests

```bash
python3 -B -O -m unittest experiments/nonabelian_symmetry_composition/nonabelian_symmetry_composition/test_nonabelian_symmetry_composition.py -v
python3 -B    -m unittest experiments/nonabelian_symmetry_composition/nonabelian_symmetry_composition/test_nonabelian_symmetry_composition.py -v
```

## 3. Independent Archive Verification (Recomputes All Gates & Holm Tests From Raw Rows)

```bash
python3 -B -O -m experiments.nonabelian_symmetry_composition.nonabelian_symmetry_composition.run \
  --verify results/nonabelian_symmetry_composition/nonabelian_symmetry_composition
```

## 4. Full Bit-Exact Sealed Deterministic Replay (`-B -O` and `-B`)

Write into fresh temporary directories (leaving prior archives intact):

```bash
STAMP=$(date +%Y%m%d_%H%M%S)
OUT_OPT="/tmp/na1_replay_opt_${STAMP}"
OUT_DBG="/tmp/na1_replay_dbg_${STAMP}"

python3 -B -O -m experiments.nonabelian_symmetry_composition.nonabelian_symmetry_composition.run \
  --split sealed --out "$OUT_OPT" --workers 8

python3 -B    -m experiments.nonabelian_symmetry_composition.nonabelian_symmetry_composition.run \
  --split sealed --out "$OUT_DBG" --workers 8

diff -u results/nonabelian_symmetry_composition/nonabelian_symmetry_composition/per_world.jsonl "$OUT_OPT/per_world.jsonl"
diff -u results/nonabelian_symmetry_composition/nonabelian_symmetry_composition/per_world.jsonl "$OUT_DBG/per_world.jsonl"
diff -u results/nonabelian_symmetry_composition/nonabelian_symmetry_composition/summary.json    "$OUT_OPT/summary.json"
diff -u results/nonabelian_symmetry_composition/nonabelian_symmetry_composition/summary.json    "$OUT_DBG/summary.json"
diff -u results/nonabelian_symmetry_composition/nonabelian_symmetry_composition/receipts.sha256 "$OUT_OPT/receipts.sha256"
diff -u results/nonabelian_symmetry_composition/nonabelian_symmetry_composition/receipts.sha256 "$OUT_DBG/receipts.sha256"
```

All six `diff -u` checks must exit `0` with zero byte differences.
