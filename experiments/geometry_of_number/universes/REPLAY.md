# Replay both measurements

Each panel starts from an independent copy of the same locked code and uses the same anonymous tables. Either one can be checked alone. They never read each other's results.

## Technical Details & Receipts

**PRELIMINARY / EXPLORATORY.** CPython 3.11.7, NumPy 2.4.6, SciPy 1.17.1 on Darwin arm64. Byte identity applies to this stack. From the Platonic Manifolds root use a fresh output directory. Timing and peak resident bytes are saved outside the deterministic manifests. Both original stages and both optimized replays ran concurrently.

```sh
set -eu
export PYTHONHASHSEED=0 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
repo="$PWD"
pin=8d6fb93b0f27ea994c14b20e734ee565e7a90555
work=$(mktemp -d)
study=experiments/geometry_of_number
m=experiments.geometry_of_number.universes
z="$repo/results/geometry_of_number/universes"
(cd "$z" && shasum -a 256 -c SHA256SUMS)
python3 -B -m "$m.inspect_results" "$z"
for copy in original replay; do
    mkdir "$work/$copy" "$work/$copy-src"
    git archive "$pin" "$study/universes" "$study/living" | tar -x -C "$work/$copy-src"
done
cd "$work/original-src"
python3 -B -m unittest "$m.test_tables" "$m.test_probe"
python3 -B -O -m unittest "$m.test_tables" "$m.test_probe"
for stage in joint memory; do
    python3 -B -m "$m.run" "$stage" "$z/$stage" --check
    python3 -B -m "$m.run" "$stage" "$work/original/$stage" --repo "$repo" --pin "$pin" > "$work/original_$stage.json" &
    first=$!
    (cd "$work/replay-src" && python3 -B -O -m "$m.run" "$stage" "$work/replay/$stage" --repo "$repo" --pin "$pin" > "$work/replay_$stage.json") &
    second=$!
    wait "$first"
    wait "$second"
    diff -qr "$work/original/$stage" "$work/replay/$stage"
    diff -qr "$work/original/$stage" "$z/$stage"
done
```

Both [Lean](lean/README.md) [replays](interaction/README.md) require the separate prebuilt Foundation delivery. Scientific trajectories are ordinary NPZ arrays loadable with `allow_pickle=False`. Each per-size file carries the anonymous key, six tables, and table-prefixed measurements. For joint observations the separate kicks precede all upper triangular distinct input pairs. For delayed velocities the axes are pulse (+.02, −.02, +.01, −.01), write site, read site, output site. The observer sees only the response vector for its current query. For both assays trajectories store checkpoint, trial, site or row. [Inspection](inspect_results.py) recomputes the post hoc [miss list](../../../results/geometry_of_number/universes/reverse.json) and comparison figure. Use `--write` with fresh copies of the panel folders to generate them.
