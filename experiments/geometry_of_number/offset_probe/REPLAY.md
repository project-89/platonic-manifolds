# Replaying the outside observer

All visits use the same rule. The instruments see movement and restoring force while a separate calculation reads the individual connections. The replay repeats the trajectories and checks the saved summaries.

## Technical Details & Receipts

**PRELIMINARY / EXPLORATORY · R-U10.** From the Platonic Manifolds root with the lock in local history. Byte comparison was tested with CPython 3.11.2, NumPy 2.3.5, SciPy 1.17.0 on Darwin arm64. Use the recorded R-U7 results for inherited development tests. The assessment reads only the archived source.

```bash
g=experiments/geometry_of_number
d=$g/offset_probe
src=$g/strength_time
z=results/geometry_of_number/offset_probe
pin=3597983804e310050a3d8bc1edd7df1f2ddc7d73
p=python3
export PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
set -euo pipefail
for flag in -B -O; do
  "$p" -B "$flag" -m unittest experiments.geometry_of_number.{offset_probe,strength_time,second_probe,turn_code,dimensions}.test_study
done
set -euo pipefail
repo="$PWD"; work=$(mktemp -d); echo "$work"; m=experiments.geometry_of_number.offset_probe
for stage in run replay; do
  mkdir "$work/$stage-src"
  git archive "$pin" "$d" "$src" "$g/second_probe" "$g/turn_code" "$g/directional" "$g/dimensions" "$g/universes" "$g/living" | tar -x -C "$work/$stage-src"
  (
    cd "$work/$stage-src"
    flag=-B; if test "$stage" = replay; then flag=-O; fi
    "$p" -B "$flag" -m "$m.run" "$work/$stage" --repo "$repo" --pin "$pin" > "$work/$stage-time.json"
    "$p" -B -O -m "$m.run" "$work/$stage" --check
    (cd "$work/$stage" && shasum -a 256 -c receipts.sha256|tail -2)
    tail -3 "$work/$stage-time.json"
  )
done
diff -qr "$work/run" "$work/replay"
echo 'Replayed identically'
diff -qr "$work/run" "$repo/$z/run"
(cd "$repo/$z" && shasum -a 256 -c SHA256SUMS)
"$p" -B "$d/figure.py"
```

**PRELIMINARY / EXPLORATORY.** In the [arrays](../../../results/geometry_of_number/offset_probe/run/) use the [R-U9 dictionary](../strength_time/REPLAY.md) for the writer and raw probes. The sole cue uses the nine patterns in design order. The input fork is the first checkpoint of the return archive. Both resolutions have 126 signed or silent rows in report.json. IDs run from 0 in start, wait and pattern order. `H0`, `idle`, `H` are privileged offsets at the first reset, end of rest and final reset. The `read` block gives nominal, corner and enclosing values by instrument and error. The `results` block separates early, late, active and retrospective targets. Each oracle pair uses IDs from the corresponding resolution. A null pair at zero error means no positive forced error. Durations and memory are separate from the deterministic manifest.
