# Deterministic Replay & Verification Guide (Experiment NA-2)

All commands run from the `platonic-manifolds` repository root with zero bytecode side-effects (`-B`) and single-threaded BLAS for deterministic bit-exactness across `-B -O` and `-B`.

## Reference Numerical Environment
- Python `3.11.x` & NumPy `2.x` (exact versions recorded verbatim in `summary.json` under `environment.python_version` and `environment.numpy_version`)
- Lean 4 toolchain `v4.31.0-rc1` against sibling `foundation` repository (`>= 1edaddf749056dc3d69cccabc2cad818e8217ea9`)
- Canonical 12-file pre-run source bundle digest recorded in `summary.json` under `environment.source_bundle_sha256`

## 1. Mandatory Preflight — Verify Formal Lean 4 Companion (Dual Mode)
```bash
python3 -B -O experiments/nonabelian_basin_escape_and_streaming/nonabelian_basin_escape_and_streaming_proof/check.py
python3 -B    experiments/nonabelian_basin_escape_and_streaming/nonabelian_basin_escape_and_streaming_proof/check.py
```
Expected: `VERIFIED 6 declarations, 0 sorry, standard axioms only` in both modes (with `-DwarningAsError=true`).

## 2. Run Unit & Invariant Tests (Dual Mode, Zero Sealed Materialization)
```bash
python3 -B -O -m unittest experiments/nonabelian_basin_escape_and_streaming/nonabelian_basin_escape_and_streaming/test_nonabelian_basin_escape_and_streaming.py -v
python3 -B    -m unittest experiments/nonabelian_basin_escape_and_streaming/nonabelian_basin_escape_and_streaming/test_nonabelian_basin_escape_and_streaming.py -v
```
Expected: `8/8` tests pass in both modes (including Phase 1 `SO(r + k)` determinant invariant, Abelian Cartan block preservation, Gate 4 cumulative-history 4-hop disjointness, and exact key/Phase-B-retention match on `C1_incoherent75`).

## 3. Verify Archived Sealed Receipts (SHA-256 + Summary Recomputation)
```bash
ARCHIVE="results/nonabelian_basin_escape_and_streaming/nonabelian_basin_escape_and_streaming"
(cd "$ARCHIVE" && shasum -a 256 -c receipts.sha256)
python3 -B -O -m experiments.nonabelian_basin_escape_and_streaming.nonabelian_basin_escape_and_streaming.run --verify "$ARCHIVE"
python3 -B    -m experiments.nonabelian_basin_escape_and_streaming.nonabelian_basin_escape_and_streaming.run --verify "$ARCHIVE"
```
Verify `environment.source_bundle_sha256` in `$ARCHIVE/summary.json` matches `compute_source_bundle_sha256()` from `run.py`.

## 4. Independent Dual-Mode Bit-Exact Replay (Fresh Timestamped Directories)
```bash
TS=$(date +%Y%m%d_%H%M%S)
OPT="/tmp/na2_replay_opt_${TS}"
DBG="/tmp/na2_replay_dbg_${TS}"
ARCHIVE="results/nonabelian_basin_escape_and_streaming/nonabelian_basin_escape_and_streaming"

OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python3 -B -O -m experiments.nonabelian_basin_escape_and_streaming.nonabelian_basin_escape_and_streaming.run \
    --split sealed --out "$OPT" --workers 8

OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python3 -B    -m experiments.nonabelian_basin_escape_and_streaming.nonabelian_basin_escape_and_streaming.run \
    --split sealed --out "$DBG" --workers 8

# Dual-mode exact identity between -B -O and -B
diff -rq "$OPT" "$DBG"

# Scientific payload bit-exactness against ARCHIVE
# Note: when replaying from ARCHIVE (or DOCS) rather than PIN, summary.json records the current
# git_head commit SHA while per_world.jsonl, raw_arrays.npz, and every non-git_head field of
# summary.json (including environment.source_bundle_sha256) match identically.
diff -u "$ARCHIVE/per_world.jsonl" "$OPT/per_world.jsonl"
cmp "$ARCHIVE/raw_arrays.npz" "$OPT/raw_arrays.npz"
```
