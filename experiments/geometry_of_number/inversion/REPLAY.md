# Replaying the independent panels

All three panels can be run at once. They share source files and never read one another's outcomes. The summaries and the display can also be regenerated without simulating a history again.

## Technical Details & Receipts

**PRELIMINARY / EXPLORATORY.** Use the Platonic Manifolds root, a fresh scratch directory and the saved platform for byte comparisons (Darwin arm64, CPython 3.11.7, NumPy 2.4.6, SciPy 1.17.1). Original elapsed seconds for inversion, capacity and dimensions were 12.73, 10.66 and 13.35, respectively. The timings folder holds peak RSS in bytes and elapsed time for both passes. No sampling tests or model selection.

```sh
set -eu
export PYTHONHASHSEED=0 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
repo="$PWD"
pin=bb78b83c2ef3f8923404fe8c2a4679c596f66ef5
work=$(mktemp -d)
n=experiments/geometry_of_number
m=experiments.geometry_of_number
z="$repo/results/geometry_of_number/response"
(cd "$z" && shasum -a 256 -c SHA256SUMS)
python3 -B -m "$m.inversion.inspect_results" "$z"
for copy in original replay; do
    mkdir "$work/$copy" "$work/$copy-src"
    git archive "$pin" "$n/living" "$n/universes" "$n/inversion" "$n/capacity" "$n/dimensions" | tar -x -C "$work/$copy-src"
done
cd "$work/original-src"
python3 -B -m unittest "$m.inversion.test_study" "$m.capacity.test_study" "$m.dimensions.test_study"
python3 -B -O -m unittest "$m.inversion.test_study" "$m.capacity.test_study" "$m.dimensions.test_study"
for stage in inversion capacity dimensions; do
    python3 -B -O -m "$m.inversion.run" "$stage" "$z/$stage" --check
    python3 -B -m "$m.inversion.run" "$stage" "$work/original/$stage" --repo "$repo" --pin "$pin" > "$work/original_$stage.json" &
    (cd "$work/replay-src" && python3 -B -O -m "$m.inversion.run" "$stage" "$work/replay/$stage" --repo "$repo" --pin "$pin" > "$work/replay_$stage.json") &
done
wait
for stage in inversion capacity dimensions; do
    python3 -B -m "$m.inversion.run" "$stage" "$work/original/$stage" --check
    diff -qr "$work/original/$stage" "$work/replay/$stage"
    diff -qr "$work/original/$stage" "$z/$stage"
done
cd "$repo"
python3 -B -m "$m.inversion.inspect_results" "$work/original" --write
for name in comparison.html memory_errors.json; do cmp "$z/$name" "$work/original/$name"; done
```

**PRELIMINARY / EXPLORATORY · Array guide.** Load the per-panel NPZ with `allow_pickle=False`. All counts include abstentions.

- [Inversion](PROTOCOL.md) stores namespaced keys per table. The forecast columns are written symbol, cue, product, missing input, opposite division, forecast type (both, forward, inverse, tie) and predicted answer, with −1 for a tie. Velocities index signed amplitude, writer, probe, output. The simultaneous control stores the single pulses followed by the distinct upper-triangle pulses.
- [Capacity](../capacity/PROTOCOL.md) stores prefixes, checkpoints, histories and sites or rows. Read velocities index amplitude, prefix, history, probe and output. Each history has its own solitary slot controls in the live batch. The later [error analysis](inspect_results.py) checks which sites displaced correct answers.
- [Orientation](../dimensions/PROTOCOL.md) stores gap, checkpoint, trial, site and quaternion component for states. Strengths use an ordered row index. Read velocities index gap, trial and output for the transverse component. The two consecutive trials in each pair have opposite signs.

**PROVEN (Lean 4) · Replay separately.** [Inversion](lean/README.md) and [orientation](../orientation_proof/README.md) each require the prebuilt Foundation checkout at the revision in its own receipt. The latter proof followed the numerical lock and adds no experimental criterion.
