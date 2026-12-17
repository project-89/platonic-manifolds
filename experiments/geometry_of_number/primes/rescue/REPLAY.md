# Checking the product rescue study

The receipts support two separate checks. Start from the saved guesses to recount errors and abstentions. To check the measurements themselves, start the clocks again from the locked sources and compare every byte.

## Technical Details & Receipts

**PRELIMINARY / EXPLORATORY · R-P3.** Run at the leaf root with local Git history and the per-library versions recorded in the [source lock](../../../../results/geometry_of_number/primes/rescue/run/lock.json). Platform, BLAS or compression changes can affect byte parity.

```sh
set -eu
export PYTHONHASHSEED=0 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
m=experiments.geometry_of_number.primes.rescue
q=results/geometry_of_number/primes/rescue
lock=76974b885340ddcc5a99dd2355b9839c91c5858d
python3 -B -m unittest "$m.test_rescue"
python3 -B -O -m unittest "$m.test_rescue"
(cd "$q" && shasum -a 256 -c SHA256SUMS)
(cd "$q/run" && shasum -a 256 -c receipts.sha256)
python3 -B -m "$m.run" check "$lock"
python3 -B -O -m "$m.run" replay "$lock"
python3 -B -O -m "$m.independent"
python3 -B -O -m "$m.diagnostics" | cmp - "$q/diagnostics.json"
```

The original command was `python3 -B -m "$m.run" run "$lock"` on the clean lock revision. The output directory must be new. On a clean results checkout use `replay` to compare in memory with the committed receipts. Generation and the first replay have separate timing logs. Native peak RSS is in bytes on Darwin. `check` rebuilds the splits and noise, checks the saved physical diagnostics and recomputes every acceptance rule from raw proposals without integrating.

### Reading a panel

Each numbered pair in [run](../../../../results/geometry_of_number/primes/rescue/run/) contains the NPZ measurement archive and gzip JSON proposals. The development seed 316999 is excluded from the totals. The primary key, visible rows, hidden rows and signed phase traces use [R-P1 conventions](../REPLAY.md). On twins, `packed` is the second key and `other` its hidden rows. There is one set of measurements for both answers.

The post-run [diagnostics](diagnostics.py) describe the original refusal reasons and the surviving sparse proposals. They have no role in the locked decisions.

The JSON has clean path −1, then paths 0 and 1 with the noise standard deviation per sign in microradians. The `noise` archive array stores the corresponding two pairs of standard normals. The signed response is the transposed difference between the positive and negative large-kick clone phases divided by .04. Add the scaled error difference divided by .04. The projector uses the visible incidence right kernel.

Null counts mean no solve. The guard stores −1 for a rejected row. The rounding policy uses the unrounded coefficients instead, including invalid negative guesses as issued answers. `violations` counts visible triples with at least one failed integer equality. Check emits the full rounded candidate only for zero violations. Rescue fills guard blanks in that case and otherwise preserves all guard outcomes. Join the key only when scoring. The [summary](../../../../results/geometry_of_number/primes/rescue/run/report.json) retains every arm, level, stratum, row denominator and wrong acceptance.
