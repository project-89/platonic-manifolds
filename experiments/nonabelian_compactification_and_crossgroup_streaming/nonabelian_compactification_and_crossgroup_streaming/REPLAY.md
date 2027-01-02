# Deterministic Replay & Independent Verification Guide — Experiment NA-3

All commands are run from the repository root (`platonic-manifolds` worktree) with single-threaded BLAS for bit-exact determinism across `-B -O` and `-B` Python modes.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
```

## 1. Verify Formal Lean 4 Companion (`6` Public Theorems, `0 sorry`, Standard Axioms Only)

```bash
python3 -B -O experiments/nonabelian_compactification_and_crossgroup_streaming/nonabelian_compactification_and_crossgroup_streaming_proof/check.py
python3 -B    experiments/nonabelian_compactification_and_crossgroup_streaming/nonabelian_compactification_and_crossgroup_streaming_proof/check.py
```

## 2. Run Unit Tests (Zero SEALED Materialization, Dual-Mode)

```bash
python3 -B -O -m unittest experiments.nonabelian_compactification_and_crossgroup_streaming.nonabelian_compactification_and_crossgroup_streaming.test_nonabelian_compactification_and_crossgroup_streaming -v
python3 -B    -m unittest experiments.nonabelian_compactification_and_crossgroup_streaming.nonabelian_compactification_and_crossgroup_streaming.test_nonabelian_compactification_and_crossgroup_streaming -v
```

## 3. Run DEV Split (`[9,100,000, 9,200,000)`) & Verify

```bash
python3 -B -O -m experiments.nonabelian_compactification_and_crossgroup_streaming.nonabelian_compactification_and_crossgroup_streaming.run \
    --split dev --out /tmp/na3_dev_opt --workers 8
python3 -B    -m experiments.nonabelian_compactification_and_crossgroup_streaming.nonabelian_compactification_and_crossgroup_streaming.run \
    --split dev --out /tmp/na3_dev_dbg --workers 8
python3 -B -O -m experiments.nonabelian_compactification_and_crossgroup_streaming.nonabelian_compactification_and_crossgroup_streaming.run \
    --verify /tmp/na3_dev_opt
diff -q /tmp/na3_dev_opt/per_world.jsonl /tmp/na3_dev_dbg/per_world.jsonl
diff -q /tmp/na3_dev_opt/raw_arrays.npz  /tmp/na3_dev_dbg/raw_arrays.npz
diff -q /tmp/na3_dev_opt/summary.json    /tmp/na3_dev_dbg/summary.json
```

## 4. Run Confirmatory SEALED Split (`[9,200,000, 9,300,000)`) from Clean `PIN` & Dual-Mode Replay

```bash
# Confirmatory run (clean Git tree required):
python3 -B -O -m experiments.nonabelian_compactification_and_crossgroup_streaming.nonabelian_compactification_and_crossgroup_streaming.run \
    --split sealed --out results/nonabelian_compactification_and_crossgroup_streaming/nonabelian_compactification_and_crossgroup_streaming --workers 8

# Independent archive verification:
python3 -B -O -m experiments.nonabelian_compactification_and_crossgroup_streaming.nonabelian_compactification_and_crossgroup_streaming.run \
    --verify results/nonabelian_compactification_and_crossgroup_streaming/nonabelian_compactification_and_crossgroup_streaming

# Independent dual-mode replay from clean checkout:
python3 -B -O -m experiments.nonabelian_compactification_and_crossgroup_streaming.nonabelian_compactification_and_crossgroup_streaming.run \
    --split sealed --out /tmp/na3_sealed_replay_opt --workers 8
python3 -B    -m experiments.nonabelian_compactification_and_crossgroup_streaming.nonabelian_compactification_and_crossgroup_streaming.run \
    --split sealed --out /tmp/na3_sealed_replay_dbg --workers 8
diff -q results/nonabelian_compactification_and_crossgroup_streaming/nonabelian_compactification_and_crossgroup_streaming/per_world.jsonl /tmp/na3_sealed_replay_opt/per_world.jsonl
diff -q results/nonabelian_compactification_and_crossgroup_streaming/nonabelian_compactification_and_crossgroup_streaming/per_world.jsonl /tmp/na3_sealed_replay_dbg/per_world.jsonl
diff -q results/nonabelian_compactification_and_crossgroup_streaming/nonabelian_compactification_and_crossgroup_streaming/raw_arrays.npz  /tmp/na3_sealed_replay_opt/raw_arrays.npz
diff -q results/nonabelian_compactification_and_crossgroup_streaming/nonabelian_compactification_and_crossgroup_streaming/raw_arrays.npz  /tmp/na3_sealed_replay_dbg/raw_arrays.npz
```
