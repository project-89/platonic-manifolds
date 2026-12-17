# Replay the two-turn assay

The locked experiment uses its own copy of the code. A second copy runs with Python optimizations enabled. The scientific files must agree byte for byte. Timing and memory use are recorded separately.

## Technical Details & Receipts

**PRELIMINARY / EXPLORATORY.** From the root of Platonic Manifolds, use CPython 3.11.2, NumPy 2.3.5, SciPy 1.17.0 on Darwin arm64 for byte comparison. The full experiment uses three local CPU workers. The [formal result](../directional_proof/README.md) has a separate Lean replay.

```sh
repo="$PWD"
g=experiments/geometry_of_number
d=$g/directional
z=results/geometry_of_number/directional
p=python3
pin=41712782512c57d955e517e171bd3fb51e5db885
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
work=$(mktemp -d)
echo "Directory $work"
m=experiments.geometry_of_number.directional
for flag in -B -O; do
  "$p" -B "$flag" -m unittest "$m.test_study" experiments.geometry_of_number.dimensions.test_study
done
for stage in run replay; do
  mkdir "$work/$stage-src"
  git archive "$pin" "$d" "$g/dimensions" "$g/living" "$g/universes" | tar -x -C "$work/$stage-src"
  (
  cd "$work/$stage-src"
  if test "$stage" = replay; then
    "$p" -B -O -m "$m.run" "$work/$stage" --repo "$repo" --pin "$pin" > "$work/$stage-time.json"
  else
    "$p" -B -m "$m.run" "$work/$stage" --repo "$repo" --pin "$pin" > "$work/$stage-time.json"
  fi
  "$p" -B -O -m "$m.run" "$work/$stage" --check
  cd "$work/$stage"
  shasum -a 256 -c receipts.sha256
  )
  echo "$stage completed"
  cat "$work/$stage-time.json"
done
diff -qr "$work/run" "$work/replay"
echo 'Byte replay passed'
diff -qr "$work/run" "$repo/$z/run"
(cd "$repo/$z" && shasum -a 256 -c SHA256SUMS)
"$p" -B "$d/figure.py"
```

**PRELIMINARY / EXPLORATORY · Reading the data.** Use `np.load(path, allow_pickle=False)`. In `design.npz`, each jobs row is early triangle index, late triangle index, early sign, late sign. The first 36 are paired, then the solitary indices used in `solo`, then silence. Sign zero suppresses all kicks in that slot. The mirror map reverses both signs. The noise bank indexes triangle, draw, site. Each writer archive holds q, K and F indexed by checkpoint and job. Strengths use row-major ordered pairs. Each read velocity is indexed by paired job, queried slot and site. Divide by sin²(.2) to get the normalized responses. Each direct entry is the corresponding signed circulation before multiplication by the truth sign. The pre/post arrays record capital on read-only clones.

**PRELIMINARY / EXPLORATORY · Summary.** Top-level keys in `report.json` give the extra wait numerator, divided by 16 for the duration. Totals list earlier, later and both. History predictions contain the selected site and sign (−1, 0 for an abstention). Limits on error are strict. The `groups` section includes an aggregate over the three sharing conditions that must not be counted twice. The sampled and guaranteed counters have different denominators. The figure uses only the recorded summary.

**PRELIMINARY / EXPLORATORY · Post hoc.** Run `python3 -B -m experiments.geometry_of_number.directional.collision` from the repository root to recompute the four-template amplitude diagnostic from the saved velocities and solitary strengths. It changes the information given to the reader. It has no effect on the locked scores.
