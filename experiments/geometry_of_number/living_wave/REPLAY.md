# Reproducing the pulse experiment

All paths below start in the platonic-manifolds checkout. Use the archived files for normal verification. The confirmation command requires the clean source pin with no prior result directory and refuses to overwrite anything.

## Technical Details & Receipts

The local environment used Apple arm64, Python 3.11.7, NumPy 2.4.6 and SciPy 1.17.1. Last bits can differ on other systems. Set the math libraries to one thread. The commands accept an existing uv cache. Remove `--offline` when installing the environment for the first time.

```sh
set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
wave_python() {
  uv run --offline --no-project --python 3.11.7 --with numpy==2.4.6 --with scipy==1.17.1 python -I -B "$@"
}
cd experiments/geometry_of_number/living_wave
shasum -a 256 -c lock.sha256
wave_python test_wave.py
wave_python -O test_wave.py
wave_python practice.py | cmp - practice.json
wave_python -O practice.py | cmp - practice.json
```

The [analytical companion](../ring_response_note/README.md#replay) has a separate pin. The ring balance theorem concerns continuous dynamics between observations. It does not certify software behavior or accuracy. To check it with the built dependencies of that Foundation revision, set `FOUNDATION` to its checkout, then run from this experiment directory.

```sh
note_dir="$(cd ../ring_response_note && pwd)"
(cd "$note_dir" && shasum -a 256 -c receipts.sha256)
(cd "$FOUNDATION" && test "$(git rev-parse HEAD)" = 18f6765b378fb3f6eda61cf53f9e10a4984bac7b &&
 lake env lean -DwarningAsError=true "$note_dir/WaveBalance.lean" &&
 lake env lean -DwarningAsError=true "$note_dir/RingResponse.lean")
```

### Verify a completed archive

```sh
(cd ../../../results/geometry_of_number/living_wave && shasum -a 256 -c receipts.sha256)
wave_python run.py verify
wave_python -O run.py replay
```

Verification reads the committed source pin with Git, so that commit needs to be available locally. The verifier reselects the development choices from per-history losses, then recomputes the primary errors, paired decisions and Holm correction from forecast and target arrays. Replay generates the trials again in memory with reversed family, candidate and fork order. It compares every deterministic file byte for byte. Runtime telemetry is checksum-verified separately.

### Recreating the original confirmation

In a clean checkout **at the source commit** recorded in the archive's `manifest.json`, with the same environment and working directory, run `wave_python run.py confirm`. The driver first writes the manifest, then the chosen settings and development rows, and then the complete predictions. Only afterward does it integrate the quiet reference signal. A separate refinement reruns the selected policies with half steps on the same histories. All arrays use float64. The archived evidence can be verified in place without a new checkout.

### Data layout

- `manifest.json` gives the source pin, scope, split and bundle digest. `development.json` records each configuration and its losses in seed order.
- `forecasts.npz` holds one history-by-time array per arm. `traces.npz` contains the applied torque, noisy even-site measurements, predicted release and end states, private simulator release state and clean hidden target. Pulse arrays are time by history by channel. Live states are field by history by site, with fields position, velocity and outgoing bond.
- `raw.json` holds input digests, true device settings, live work balance and per-history scores. `summary.json` contains decisions and loss summaries. In pair names `a__b`, a win favors `a`, a loss favors `b`, and `delta` is mean loss of `b` minus that of `a`.
- `refinement.json` holds half-step per-history scores, diagnostics, recomputed decisions and every change. `refined.npz` contains the finer predictions and target. The verifier recomputes both resolutions before applying the stability condition to the final verdict. `runtime.json` reports resource use.

### Independent checks of the release intervention

[Release.lean](Release.lean) and [the practice calculation](check_release.py) were added while the experiment was in pre-run review. Both are separate from scoring. The local acceleration identity uses smooth extensions of the undriven trajectories at release. In particular, the last external observer jump need not be differentiable. The check probes the first free step with frozen and live copies, using the separate reference flow to predict the initial jerk difference. The second identity decomposes the change in squared error.

```sh
here="$PWD"
(cd "$FOUNDATION" && lake env lean -DwarningAsError=true "$here/Release.lean")
wave_python check_release.py | cmp - release_check.json
wave_python -O check_release.py | cmp - release_check.json
shasum -a 256 -c release.sha256
```

### Descriptive checks separate from the verdict

```sh
results=../../../results/geometry_of_number/living_wave
(cd "$results" && shasum -a 256 -c contributions.sha256 && shasum -a 256 -c supplements.sha256)
wave_python -O decompose.py | cmp - "$results/contributions.json"
wave_python -O timing.py | cmp - "$results/timing.json"
wave_python -O development_diagnostic.py | cmp - "$results/development_diagnostic.json"
wave_python -O comparison.py | cmp - "$results/comparison.html"
```

The loss decomposition code was pinned before confirmation. It has no independent decision threshold. The timing projection, interactive plot and the development-only changes to recovery time and release-state access were added after the primary run. None of these analyses selects a policy for the audited result.
