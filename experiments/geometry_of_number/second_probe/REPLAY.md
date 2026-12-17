# Replaying the second question

The first reader takes two copies of the same measurement. The second uses its spare copy to sense the local restoring strength. To check how far either method could go, the analysis also computes the best possible selection of fully distinguishable waits in hindsight.

## Technical Details & Receipts

**PRELIMINARY / EXPLORATORY · R-U8.** Use the Platonic Manifolds root, CPython 3.11.2, NumPy 2.3.5 and SciPy 1.17.0 on Darwin arm64 for byte parity. The [proof replay](../second_probe_proof/README.md) is separate. The source archive includes only the R-U7 calibration inputs, its receipt, the experiment code and the four inherited dynamics directories. The generated logs and HTML do not feed back into the experiment.

```sh
set -euo pipefail
g=experiments/geometry_of_number
d=$g/second_probe
z=results/geometry_of_number/second_probe
prev=results/geometry_of_number/turn_code
p=python3
export PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
pin=9cd0f8773e78cb7173ee159f7fdf126d1afc90b6
work=$(mktemp -d)
echo "$work"
for flag in -B -O; do
  "$p" -B "$flag" -m unittest experiments.geometry_of_number.second_probe.test_study experiments.geometry_of_number.turn_code.test_study experiments.geometry_of_number.dimensions.test_study
done
repo="$PWD"
m=experiments.geometry_of_number.second_probe
for stage in run replay; do
  mkdir "$work/$stage-src"
  git archive "$pin" "$d" "$g/turn_code" "$g/dimensions" "$g/living" "$g/universes" "$g/directional" "$prev/run/design.npz" "$prev/run/receipts.sha256" "$prev/run"/live_natural_*.npz | tar -x -C "$work/$stage-src"
  (
    cd "$work/$stage-src"
    if test "$stage" = replay; then
      "$p" -B -O -m "$m.run" "$work/$stage" --repo "$repo" --pin "$pin" > "$work/$stage-time.json"
    else
      "$p" -B -m "$m.run" "$work/$stage" --repo "$repo" --pin "$pin" > "$work/$stage-time.json"
    fi
    "$p" -B -O -m "$m.run" "$work/$stage" --check
    cd "$work/$stage"
    shasum -a 256 -c receipts.sha256 | tail -2
  )
  echo "$stage completed"
  tail -3 "$work/$stage-time.json"
done
diff -qr "$work/run" "$work/replay"
echo 'Byte replay passed'
diff -qr "$work/run" "$repo/$z/run"
(cd "$repo/$z" && shasum -a 256 -c SHA256SUMS)
"$p" -B "$d/figure.py"
```

### Data dictionary

**PRELIMINARY / EXPLORATORY.** Read all NPZ with `allow_pickle=False`. The design contains the anonymous table, probe sites, held-out wait numerators (divide by 16), pattern order, R-U7 reference A and B and the six development (z,T) knots. Each prefix stores plus, minus and quiet first slots per cue, including the strength and free capital at each fork. Each return archive has three consecutive cue blocks. Rows in a block are ++, +−, −+, −−, +0, −0, 0+, 0−, 00. The slot arrays q, K, F contain the start, three successive pulse and free pairs, and the final reset. K is flattened by ordered input pair.

**PRELIMINARY / EXPLORATORY.** At reset, v and repeat store each site's transverse velocity. Divide the target component by sin²(.2) to get y. The field tangent stores the returning velocity at the first cue under a single i kick. Its inward component force divided by G gives z. Probe capital changes are post minus pre and cost. Replacement archives store corresponding readings under transpose, average and mean prefixes. See the [protocol](PROTOCOL.md) for the measurement formulas. Static controls are run once because after each reset their entire idle trajectory is constant.

**PRELIMINARY / EXPLORATORY.** In report.json the live rows are indexed by id. Truth and guess use the four paired patterns in the order above, with −1 for a tie. A row's robust flag means its chosen label is stable throughout the rectangle. Robust totals require a correct label too. Each conflict lists two row IDs and a compatible midpoint. A loop excludes its own schedule. The example subset in each bound is one maximum set, with no requirement of uniqueness. The other measurements provide controls and never reach the primary reader.
