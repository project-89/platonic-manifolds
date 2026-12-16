# Replay the quiet lattice

The evidence includes every trial, even when the clocks were still moving or no answer could be distinguished. The measurements, scoring and later illustrations are separate. You can check the measurements without generating new worlds.

## Technical Details & Receipts

**PRELIMINARY / EXPLORATORY.** Run from the Platonic Manifolds root using CPython 3.11.7, NumPy 2.4.6 and SciPy 1.17.1 on the recorded arm64 Darwin environment. The expected parity is for that stack. Use an empty destination. The run driver rejects an archive with changed files. The two timed executions generate identical scientific files. Wall times and resource maxima live outside those files. Darwin reports maximum resident size in bytes.

```sh
set -eu
export PYTHONHASHSEED=0 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
repo="$PWD"
m=experiments.geometry_of_number.living
src=experiments/geometry_of_number/living
z="$repo/results/geometry_of_number/living"
pin=0c680292c3684c0cf10a601342514d3959166d01
work=$(mktemp -d)
mkdir "$work/source"
git archive "$pin" "$src" | tar -x -C "$work/source"
(cd "$z" && shasum -a 256 -c SHA256SUMS)
python3 -B -m "$m.inspect_results" "$z"
python3 -B -m "$m.bonds" "$z"
cd "$work/source"
python3 -B -m unittest "$m.test_flow" "$m.test_worlds" "$m.test_free" "$m.test_study"
python3 -B -O -m unittest "$m.test_flow" "$m.test_worlds" "$m.test_free" "$m.test_study"
python3 -B -m "$m.run" "$z/run" --check
python3 -B -m "$m.run" "$work/one" --repo "$repo" --commit "$pin" > "$work/time.json"
python3 -B -O -m "$m.run" "$work/two" --repo "$repo" --commit "$pin" > "$work/replay_time.json"
python3 -B -O -m "$m.run" "$work/two" --check
diff -qr "$work/one" "$work/two"
diff -qr "$work/one" "$z/run"
```

The [protocol](PROTOCOL.md) and [free-start specification](FREE.md) were locked before execution. The archive uses only the commit's study files, isolating parallel work in other parts of the repository. The source digest is SHA-256 over the sorted, indented JSON map of paths to SHA-256 hashes, including its trailing newline, recorded in `run/lock.json`. Every saved NPZ can be loaded with `allow_pickle=False`.

- `sym_*.npz` contains unshifted trials followed by their exact multiplicative shifts. `plus` and `minus` are the directional capital samples at the start.
- Named fixtures and `probe_SEED_ROWS.npz` store phases `x`, strengths `k`, mean-strength integral `tau`, capital `F`, derivative `rate`, cumulative steps and times by arm. Axis order is checkpoint, trial, then site or row for vector-valued observations. The first trial is quiet, followed by four n-site blocks for +.02, −.02, +.01 and −.01. Recover each signed error as x @ B.T and each agreement as its cosine. A trial's signed capital jump at setup equals its initial F less quiet initial F in the same arm.
- `free_*.npz` keeps the randomized key, held square, initial draws, true and shuffled rows, and trajectories for all arms. Some final states approximate no exact character. Those draws still count.
- `report.json` in the run directory is rebuilt by the locked scorer. `diagnostic.json` and `comparison.html` are produced afterward by [inspect_results.py](inspect_results.py). `bonds.json` records the post hoc weakest-bond summaries produced by [bonds.py](bonds.py). These diagnostics have no effect on the decisions. To regenerate them in a fresh directory containing a copy of `run/`, add `--write` to the two diagnostic commands.
