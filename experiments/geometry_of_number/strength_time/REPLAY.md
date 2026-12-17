# Replaying the strength and timing test

The first visit can leave a different record depending on how strongly the clocks were connected at the start. We hold the reader fixed and change only the initial condition and the time before the second visit. The two copies used for reading are independent snapshots. No new evolution follows the intervention that matches their average strengths.

## Technical Details & Receipts

**PRELIMINARY / EXPLORATORY · R-U9.** From the Platonic Manifolds root use a complete local history, CPython 3.11.2, NumPy 2.3.5 and SciPy 1.17.0 on Darwin arm64 for byte parity. The development parity test needs the R-U7 archives at `results/geometry_of_number/turn_code/run/`. Run tests from the checkout. Each measurement then runs in its own archived tree containing just the source modules and R-U8 design at the lock. The separate [Lean replay](../strength_time_proof/README.md) does not run a simulation.

```sh
set -euo pipefail
g=experiments/geometry_of_number
d=$g/strength_time
z=results/geometry_of_number/strength_time
p=python3
export PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
work=$(mktemp -d)
echo "$work"
for flag in -B -O; do
  "$p" -B "$flag" -m unittest experiments.geometry_of_number.strength_time.test_study experiments.geometry_of_number.second_probe.test_study experiments.geometry_of_number.turn_code.test_study experiments.geometry_of_number.dimensions.test_study
done
pin=8afac84dabb08f2dce0a3fde77116cecde031c30
m=experiments.geometry_of_number.strength_time
repo="$PWD"
for stage in run replay; do
  mkdir "$work/$stage-src"
  git archive "$pin" "$d" "$g/second_probe" "$g/turn_code" "$g/directional" "$g/dimensions" "$g/living" "$g/universes" results/geometry_of_number/second_probe/run/design.npz | tar -x -C "$work/$stage-src"
  (
    cd "$work/$stage-src"
    if test "$stage" = replay; then
      "$p" -B -O -m "$m.run" "$work/$stage" --repo "$repo" --pin "$pin" > "$work/$stage-time.json"
    else
      "$p" -B -m "$m.run" "$work/$stage" --repo "$repo" --pin "$pin" > "$work/$stage-time.json"
    fi
    "$p" -B -O -m "$m.run" "$work/$stage" --check
    (cd "$work/$stage" && shasum -a 256 -c receipts.sha256 |tail -2)
  )
  echo "$stage complete"
  tail -3 "$work/$stage-time.json"
done
diff -qr "$work/run" "$work/replay"
echo 'Byte replay passed'
diff -qr "$work/run" "$repo/$z/run"
(cd "$repo/$z" && shasum -a 256 -c SHA256SUMS)
"$p" -B "$d/quiet.py"
"$p" -B "$d/figure.py"
```

### Reading the archive

**PRELIMINARY / EXPLORATORY.** Use `np.load(..., allow_pickle=False)`. The design stores the XOR table, cue triangles and unused site under one permutation, patterns, birth strengths, offsets in sixteenths, waits and both old calibrations. Each prefix contains plus, minus and quiet first slots per cue. Each return file contains the three cue blocks in design order. Within each block use ++, +−, −+, −−, +0, −0, 0+, 0−, 00. Initial, three pulse/free pairs and final reset are checkpoints along axis zero of q, K and F. K columns enumerate all input pairs in row-major order. The idle trajectory forks at each saved wait. The two static controls need only one wait since nothing changes at identity.

**PRELIMINARY / EXPLORATORY.** The R-U8 fields are documented in the [previous data dictionary](../second_probe/REPLAY.md). An unprefixed v contains all transverse site velocities at natural readout. Divide the supplied partner's entry by sin²(.2). Divide force by Σ h sin(.2h) at the tapped site to obtain z. The field remote_force uses the nonwriting site. The matched_ and far_ fields give local and remote measurements after the uniform intervention. The file records probe and replacement work separately. The reversal, pair average and uniform replacement fields are controls on the original state.

**PRELIMINARY / EXPLORATORY.** In report.json, row IDs refer to the pooled rows throughout. Cell IDs run from 0 to 26 in birth-major order, then increasing wait. The primary panel omits the unit reference cells 9 through 17. In bounds only, the inherited key `waits` of each conflict lists two cell IDs. A loop excludes that cell. The clock uses the exact wait numerator as the second coordinate. Different wait codes never intersect. In scores, `cells` names complete combinations and `waits` names the actual numerators where all included starts are complete. A row's robust flag means its chosen label is stable under every allowed error. Totals require the label to be correct as well.

**PRELIMINARY / EXPLORATORY · Post hoc.** The [quiet diagnostic](quiet.py) reads the archived bonds without evolving new states. In quiet.json, row keys y0 and a0 describe the first reset, after_wait and after_silence give the transformed circulation at each quiet checkpoint, early and late are the final raw responses in separate solitary arms. The estimate uses the speed ratio at the early history's endpoint means. Triple offsets equal the wait numerator plus the start displacement in sixteenths. The transfer records compare the saved decision slack with the largest calibrated slope times the local to outside reading gap. The [conditional proof](../quiet_flow_proof/README.md) concerns exact scalar trajectories.
