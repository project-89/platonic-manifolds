# Replaying the spring forecasts

The quickest check starts with the saved forecasts. It rebuilds the scores and decisions for both time steps. A longer replay starts again from the random seeds, reverses the order in which the competitors and settings run and compares the results byte for byte. Neither check writes over an experiment.

## Technical Details & Receipts

**HYPOTHESIS · reproduction contract.** From the platonic-manifolds checkout containing the archive and the pinned commit in its history, use a single-threaded math environment. The reference platform is Apple arm64. Other libraries or platforms may differ at the last bit. Omit `--offline` if installing the environment for the first time.

```sh
set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
innovation_python() {
  uv run --offline --no-project --python 3.11.7 --with numpy==2.4.6 --with scipy==1.17.1 python -I -B "$@"
}
cd experiments/geometry_of_number/wave_innovation
results=../../../results/geometry_of_number/wave_innovation
shasum -a 256 -c lock.sha256
innovation_python test_innovation.py
innovation_python -O test_innovation.py
innovation_python practice.py | cmp - practice.json
innovation_python -O practice.py | cmp - practice.json
(cd "$results" && shasum -a 256 -c receipts.sha256)
innovation_python -O study.py verify
innovation_python -O check_pairs.py
innovation_python -O study.py replay
```

**PROVEN (Lean 4) · conditional balance and finite identities.** Use an already built Foundation checkout at the revision in [lean.log](lean.log). Set `FOUNDATION` to that checkout. From the study directory, compile only the two local dependencies to a temporary directory. This does not change Foundation. The numerical implementation is a separate bridge.

```sh
export study="$PWD"
build_dir=$(mktemp -d)
export build_dir
(cd "$FOUNDATION" &&
  test "$(git rev-parse HEAD)" = 18f6765b378fb3f6eda61cf53f9e10a4984bac7b &&
  lake env bash -euc '
    export LEAN_PATH="$build_dir:$LEAN_PATH"
    lean -DwarningAsError=true -R "$study/../wave_locality" -o "$build_dir/InnovationPort.olean" "$study/../wave_locality/InnovationPort.lean"
    lean -DwarningAsError=true -R "$study/../ring_response_note" -o "$build_dir/WaveBalance.olean" "$study/../ring_response_note/WaveBalance.lean"
    lean -DwarningAsError=true "$study/GuidedBalance.lean"
  ')
```

### What each check does

- `study.py bundle` produces the source digest list. The manifest records its SHA-256 and the clean Git commit. For a fresh confirmation use a separate clean checkout of that exact commit with no study result directory. Run `innovation_python study.py confirm` once. Creation is exclusive. Keep partial and failed runs.
- `verify` checks file digests and the source pin, split disjointness, selection from the per-device development records, gate reconstruction, posterior mixture, work checks, per-device results and both decision tables.
- `check_pairs.py` independently reconstructs the planned comparisons from raw forecasts and targets without importing the scoring or simulation modules. It uses SciPy binomial survival functions as a cross-check on the integer sums.
- `replay` also repeats the simulation and selection in reversed policy, grid, filter-component and fork order. Sorting the serialized records keeps byte comparisons deterministic. Only resource measurements and their enclosing digest list are excluded from deterministic replay.

### Reading the archive

**HYPOTHESIS · [protocol and thresholds](PROTOCOL.md).** Each prefix `base` or `fine` denotes a complete pass at that integration resolution. The discrete observer interval is unchanged. Arrays use double precision. Histories flatten device × material (local, shared, instant) × conditioning side (near, far) in that order.

| File pattern | Contents |
|---|---|
| manifest.json and development.json | Pin, bundle digest, splits, budgets, raw development rows and all candidate scores and selections |
| *_rows.json and *_input.npz | Device parameters and input digests, then torque and observed in tick × history × channel order |
| *_forecast_*.npz and *_targets.npz | Forecast y and target free, rest, uniform_rest. Order is device × material × side × gap (1,4,12) × sign (+,−,none) × 40 samples. |
| *_estimator.npz | Innovation residuals, bank log scores, release states and probabilities. Components use material order. |
| *_alignment.npz, *_power.npz, *_reference_strain.npz, *_q.npz | Reference records and causal gate in tick × history × edge order. Power here is the squared whitened proposed displacement. |
| *_links.npz and *_strain.npz | Guided strength and one minus the angle-difference cosine at tick start |
| *_writer.npz | Release, gap snapshots, power ledgers. Conditioning rows are applied work, drag, passive writing, signed gate work, observation jump, score change, residual. Gaps and probes omit gate work and jumps. |
| *_source.npz | Device states and ledgers, including the energy changes from resets and flattening |
| *_physics.json and *_timing.json | Numerical checks and descriptive timing and component diagnostics |
| *_scores.json and summary.json | All per-device errors, comparison tables, gates at both resolutions, changed decisions and final result |
| runtime.json and receipts.sha256 | Resource measurements and digests |

### Independent practice check of the signed evidence

**PRELIMINARY / EXPLORATORY.** On every near history of the practice devices, [practice_shadow.py](practice_shadow.py) perturbs only the driven edge's log strength by ±0.0001 times its midpoint shadow magnitude. Integrate both trajectories with the nonlinear reference state solver, using the same unperturbed gain and shadow path. Compare central differences in the pre-correction observation to the conditional tangent approximation, at both integration resolutions. This checks one driven edge at a time. The observer gain model and actual posterior interpretation remain outside that check.

The [saved check](practice_shadow.json) gives relative Euclidean discrepancies of 0.00350 in the signed projection and 0.00359 in squared shift size, with mean absolute gate change 0.000066 and maximum 0.00445 or less at either resolution. The nearly unchanged discrepancy when refining the mechanical step is consistent with holding the linearized observer tick fixed. No gate parameter is selected here.

```sh
innovation_python -O practice_shadow.py | cmp - practice_shadow.json
shasum -a 256 -c descriptive.sha256
```

### Reproduce the figures and descriptive summaries

**PRELIMINARY / EXPLORATORY.** The [attribution calculation](ATTRIBUTION.md), [probe restarts](CANCELLATION.md) and [sine observer](SINE_CONTROL.md) document their own checks. These commands use the archived arrays and the same shell variables as above. The interactive view displays primary means and descriptive medians.

```sh
shasum -a 256 -c report.sha256
innovation_python -O profiles.py | cmp - "$results/profiles.json"
innovation_python -O report_stats.py | cmp - "$results/report_stats.json"
innovation_python -O comparison.py | cmp - "$results/comparison.html"
innovation_python -O test_carry.py
innovation_python -O carry.py replay
innovation_python -O sine_control.py replay
```
