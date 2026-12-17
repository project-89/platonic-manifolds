# Replay the 600-cell experiment

The quickest check starts with saved orientations and strengths. A full rerun uses two fresh copies from the locked commit. The arithmetic clock only examines the saved fields. It never feeds a signal back to the spins.

## Technical Details & Receipts

**PRELIMINARY / EXPLORATORY.** Use the Platonic Manifolds root. Recorded on Darwin arm64 with CPython 3.11.7, NumPy 2.4.6 and SciPy 1.17.1. Those versions and native libraries matter for byte comparison. The interactive checks require Node. For the first block use Bash.

```bash
set -euo pipefail
export PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1 VECLIB_MAXIMUM_THREADS=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
p="$(command -v python3)"
g=experiments/geometry_of_number
d=$g/cell_selection
z=results/geometry_of_number/cell_selection
m=experiments.geometry_of_number.cell_selection
for flag in -B -O; do
    "$p" -B "$flag" -m unittest experiments.geometry_of_number.cell_reference.test_cell "$m.test_selection"
done
"$p" -B -O -m "$m.run" "$z/run" --check
"$p" -B -O -m "$m.width"
"$p" -B -O -m "$m.inspect_endpoints"
"$p" -B "$d/chart.py"
node "$d/test_chart.mjs"
(cd "$z" && shasum -a 256 -c SHA256SUMS)
```

For a full rerun, continue in the same shell. Use the original commit because the later explanation and endpoint diagnostics add files. The two archives have identical inputs. Timing logs live outside the deterministic folders.

```bash
work=$(mktemp -d)
echo "$work"
set -euo pipefail
repo="$PWD"; m=experiments.geometry_of_number.cell_selection
pin=b75b7c1210cf04e6769cb85514cd8f57c759c4c7
for stage in run replay; do
    mkdir "$work/$stage-src"
    git archive "$pin" "$d" "$g/cell_reference" | tar -x -C "$work/$stage-src"
    (
        cd "$work/$stage-src"
        flag=-B; if test "$stage" = replay; then flag=-O; fi
        "$p" -B "$flag" -m "$m.run" "$work/$stage" --repo "$repo" --pin "$pin" > "$work/$stage-time.json"
        "$p" -B -O -m "$m.run" "$work/$stage" --check
        (cd "$work/$stage" && shasum -a 256 -c receipts.sha256 | tail -1)
        cat "$work/$stage-time.json"
    ) &
    if test "$stage" = run; then first=$!; else second=$!; fi
done
wait "$first"; wait "$second"
diff -qr "$work/run" "$work/replay"
echo 'Byte replay passed'
diff -qr "$work/run" "$repo/$z/run"
```

### Data layout

**PRELIMINARY / EXPLORATORY.** See the [archive](../../../results/geometry_of_number/cell_selection/SHA256SUMS) and [source lock](../../../results/geometry_of_number/cell_selection/run/lock.json). In `run/inputs.npz` the order array sends the observer index to the original reference vertex. The cell and swaps arrays are the two adjacency matrices, and q holds the initial quaternion at each site for each seed.

The 18 main files use `{graph}_{interaction}_{bond rule}.npz`. Saved arrays use time and then seed as the leading axes. In x the final axes are vertex and quaternion component. In k the last axis indexes edges in row-major strict upper triangle order, or a single common bond. Capital is the free objective, with a time series for every start. The three files with suffix `_fine` repeat the first two intact live starts per interaction at half step. The [report](../../../results/geometry_of_number/cell_selection/run/report.json) stores means over seeds, raw endpoint fractions and summaries. `null` readout scores mark insufficient rank or an unresolved singular-value cutoff. The [later diagnostics](../../../results/geometry_of_number/cell_selection/endpoints.json) are outside the pre-run lock.

**PROVEN (Lean 4) under premises.** Run these from the same repository with `FOUNDATION` set to a prebuilt checkout at `e8c700f5854039655f18c672d0daee133d08f711`. The checkers use the pinned environment and do not modify that checkout.

```sh
for x in cell_wave_proof cell_bound cell_width; do
    python3 -B "experiments/geometry_of_number/$x/check.py" --foundation "$FOUNDATION"
done
```

The [exact graph](../cell_reference/README.md) and [unit-row certificate](WIDTH.md) include separate integer assertions and hand derivations. See the [clock](../cell_wave_proof/README.md), [opposition](../cell_bound/README.md) and [width](../cell_width/README.md) guides for the limits of each theorem.
