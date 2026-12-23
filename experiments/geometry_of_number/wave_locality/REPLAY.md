# Reproduce the paired probe

Start with the archived experiment. A fast check recomputes every decision from the stored forecasts and reference traces. A full replay simulates the trial again in a different order without writing to the archive. The original confirmation command refuses to replace an existing result directory.

## Technical Details & Receipts

**HYPOTHESIS · Prespecified reproduction.** From a checkout of platonic-manifolds containing the source pin and archive, use the commands below. The reference platform is Apple arm64. Use the same libraries and single-threaded math for byte comparisons. Remove `--offline` on first install if the local cache is empty. Other architectures or libraries can differ in their last bits.

```sh
set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
probe_python() {
  uv run --offline --no-project --python 3.11.7 --with numpy==2.4.6 --with scipy==1.17.1 python -I -B "$@"
}
cd experiments/geometry_of_number/wave_locality
results=../../../results/geometry_of_number/wave_locality
shasum -a 256 -c lock.sha256
probe_python test_locality.py
probe_python -O test_locality.py
probe_python practice.py | cmp - practice.json
probe_python -O practice.py | cmp - practice.json
(cd "$results" && shasum -a 256 -c receipts.sha256)
probe_python run.py verify
probe_python -O run.py replay
```

**PROVEN (Lean 4) · Local identities.** With `FOUNDATION` set to the pinned sibling checkout and its dependencies already built, run the following commands from the same study directory. See [the log](lean.log) and the [prior balance note](../ring_response_note/README.md). Kernel checks cover analytic implications with explicit premises. The integrator and empirical decisions are separate.

```sh
here="$PWD"
(cd "$FOUNDATION" &&
 test "$(git rev-parse HEAD)" = 18f6765b378fb3f6eda61cf53f9e10a4984bac7b &&
 lake env lean -DwarningAsError=true "$here/ProbeBalance.lean" &&
 lake env lean -DwarningAsError=true "$here/../ring_response_note/WaveBalance.lean")
```

### What each check does

- `run.py bundle` prints the digest list for the protocol, physics, scoring, tests, practice and locked dependencies. The SHA-256 of that list is recorded in the manifest. To recreate confirmation from scratch use a separate clean checkout at the source commit named in the manifest, with no results directory for this study. Run `probe_python run.py confirm` once there.
- `verify` checks the manifest against the source lock at its Git pin. It checks digests and disjoint devices, reselects settings from all development losses and recomputes physics checks, errors, wins, Holm tests, gates and the step-sensitive verdict from raw arrays.
- `replay` also runs selection and both simulations again with reversed family, configuration and intervention iteration. It compares every deterministic file byte for byte. Resource measurements have a digest but are excluded from byte replay.
- The readable [protocol](PROTOCOL.md) defines the estimands. The probe interval starts just after the specified gap. The first output is one tick into the probe. The last output is four time units into that window.

### Reading the archive

The prefixes `base` and `fine` distinguish nominal and half-sized integration steps. The sampling clock and observations at each tick retain the same definition. Recomputing conditioning at finer resolution slightly changes the observed clean motion beneath the identical noise.

| File | Contents |
|---|---|
| `manifest.json`, `development.json` | Source pin, splits, budgets, development parameters, per-device selection losses and chosen indices |
| `*_rows.json`, `*_input.npz` | Device parameters and individual draw digests, then torque and observed arrays in tick × history × channel order |
| `*_forecast_*.npz`, `*_targets.npz` | Each forecast is named y. Target keys are free, rest, uniform_rest. Arrays are device × material (local, shared, instant) × conditioning side (near, far) × gap (1, 4, 12) × probe sign (+, −, absent) × time (40 ticks). |
| `*_states.npz` | At release and probe onset, predicted and true states use field × flattened histories × site. Fields are position, velocity, outgoing strength for the predictor or internal variable for the source. Gap is the fastest history axis when present. |
| `*_account.npz`, `*_physics.json` | Work and dissipation arrays, changes at resets and balance checks. Device rows are work, drag, internal dissipation, residual. Live rows are work, drag, writing, observation jump during conditioning only, change in capital less kinetic energy, residual. Live gap logs put the gap segment first. |
| `*_scores.json`, `summary.json` | One row per device for each quantity in seed order, then summary and all decisions. Gap suffixes 10, 40 and 120 count ticks. The final block includes nominal decisions and changes on refinement. |
| `transplants.npz` | Base-resolution diagnostic copies after scoring, with local material only. Shape comparisons use relative stiffness differences across sides. No selection uses these copies. |
| `runtime.json`, `receipts.sha256` | Timing, memory, environment and digest list for the original run |

### Separate response constraint

The proof in [the supplemental note](CONSTRAINT.md) was developed before confirmation. It is outside the forecast selection and scoring code. Check it against the same Foundation pin.

```sh
shasum -a 256 -c constraint.sha256
(cd "$FOUNDATION" && lake env lean -DwarningAsError=true "$here/ResponseConstraint.lean")
```

### Recompute the paired statistics independently

[check_pairs.py](check_pairs.py) reads the primary trajectories directly without importing the decision or simulation modules. It uses the SciPy binomial survival function and a vectorized Holm adjustment for both resolutions. This check is separate from the runner and cannot change a verdict.

```sh
probe_python -O check_pairs.py
```

### Descriptive analyses

These analyses were added after the primary archive. They read the base and fine forecasts or, for the crossover, reuse the original practice devices. None changes primary settings or decisions. See [the exchange report](EXCHANGE.md).

```sh
shasum -a 256 -c analysis.sha256
(cd "$results" && shasum -a 256 -c supplements.sha256)
(cd "$FOUNDATION" && lake env lean -DwarningAsError=true "$here/SensorExchange.lean")
probe_python -O response_profile.py | cmp - "$results/response_profile.json"
probe_python -O sensor_exchange.py | cmp - "$results/sensor_exchange.json"
probe_python -O comparison.py | cmp - "$results/comparison.html"
probe_python -O check_pairs.py | cmp - "$results/pairs.log"
shasum -a 256 -c crossover.sha256
(cd "$results/practice_crossover" && shasum -a 256 -c receipts.sha256)
probe_python -O practice_crossover.py replay
shasum -a 256 -c resolution.sha256
probe_python -O practice_resolution.py | cmp - "$results/practice_crossover/resolution.json"
```

The practice-only write mode was executed once at the plan commit `6f0d47dc` with the primary archive already present. The crossover directory has a separate manifest, timings, input and target arrays and an NPZ per rule. Keys are three binary digits in angle, recovery and nominal strength order, defined in [the plan](CROSSOVER.md). The additional resolution file uses the same practice input and target arrays with twice the predictor substeps. It was produced separately after observing large errors in the fast, unscaled cells. No new test configurations were run.

### Analytical note on the proposed observation rule

The [next-test sketch](NEXT.md) includes a conditional derivative for the measurement-dependent bond update. This proposal was never run on the archived devices.

```sh
shasum -a 256 -c innovation.sha256
(cd "$FOUNDATION" && lake env lean -DwarningAsError=true "$here/InnovationPort.lean")
```
