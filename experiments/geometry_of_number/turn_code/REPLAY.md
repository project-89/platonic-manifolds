# Replaying the hidden-delay experiment

A single calibration from earlier measurements stays fixed as the waits change. Replay the measurements from a clean copy of the locked code. The separate control that knows each schedule never supplies data to the fixed reader.

## Technical Details & Receipts

**PRELIMINARY / EXPLORATORY · R-U7.** From the Platonic Manifolds root, use CPython 3.11.2, NumPy 2.3.5 and SciPy 1.17.0 on Darwin arm64 for byte parity. Run the two independent copies with at most three CPU workers each, one copy at a time. The two prior inputs are bound into the same archive. Rerun the [Lean companion](../turn_code_proof/README.md) separately.

```sh
g=experiments/geometry_of_number
d=$g/turn_code
prev=results/geometry_of_number/directional
z=results/geometry_of_number/turn_code
p=python3
pin=652241ba459890d4a00bf8b34c992d55e503dc53
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
repo="$PWD"
work=$(mktemp -d)
echo "Directory $work"
m=experiments.geometry_of_number.turn_code
for flag in -B -O; do
  "$p" -B "$flag" -m unittest "$m.test_study" experiments.geometry_of_number.dimensions.test_study
done
for stage in run replay; do
  mkdir "$work/$stage-src"
  git archive "$pin" "$d" "$g/dimensions" "$g/living" "$g/universes" "$g/directional" "$prev/run/design.npz" "$prev/run/live_0.npz" | tar -x -C "$work/$stage-src"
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
  "$p" -B -c 'import json,sys; print(json.load(open(sys.argv[1]))["seconds"])' "$work/$stage-time.json"
done
diff -qr "$work/run" "$work/replay"
echo 'Byte replay passed'
diff -qr "$work/run" "$repo/$z/run"
(cd "$repo/$z" && shasum -a 256 -c SHA256SUMS)
"$p" -B "$d/figure.py"
```

**PRELIMINARY / EXPLORATORY · Numerical stop.** The initial run (`95ebe0a517db201644ff1827cbb11a068735c5c0`) stopped on the longest-wait K check. See [STOP.md](../../../results/geometry_of_number/turn_code/aborted/STOP.md). Its source lock and all raw arrays remain under `aborted/`. Only the two longest second-slot archives should change on the amended run. Run from the same shell after the checks above.

```sh
(cd "$z/aborted" && shasum -a 256 -c SHA256SUMS)
for receipt in "$z"/aborted/*.npz; do
  case "$receipt" in
    */fine_natural_192.npz|*/live_natural_192.npz) continue ;;
  esac
  cmp "$receipt" "$z/run/$(basename "$receipt")"
done
```

**PRELIMINARY / EXPLORATORY · Data dictionary.** Load the NPZ files with `allow_pickle=False`. The design stores the shared table, three indexed triangles in their anonymous coordinates, two calibration magnitudes, waits and the sign patterns. In each prefix there are three first-slot histories per cue in order +, −, quiet. The saved waits start at that slot's reset and use numerators in units of 1/16. In each second-slot archive the same cues have nine histories each, ++, +−, −+, −−, +0, −0, 0+, 0− and 00. Here 0 denotes silence. Each slot stores q, K and F at eight checkpoints from start through the three pulse and wait pairs to reset. K has one entry per ordered pair in row-major order. Readout `v` contains the perpendicular velocity at all sites. Take the target column for the cue and divide by sin²(.2).

**PRELIMINARY / EXPLORATORY · Interpretation.** In the summary, indices 0–3 identify ++, +−, −+, −−. A guess of −1 is an abstention. The radius belongs to the selected label. Only correct labels get robustness credit. The `local` control fits templates to separate solitary events under the same timing and strength. The `summed` control tests the fixed reader on their sum. Each `cross_wait` witness contains the nearest measured pair of different labels, at one shared cue but different waits. These diagnostics access the assessment labels only after predictions.
