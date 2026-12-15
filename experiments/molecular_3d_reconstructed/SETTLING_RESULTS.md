# M3D-06 · Was 200 reference steps enough?

## Story Emerging from the Data

**PRELIMINARY / EXPLORATORY · 15 December 2026**

**The 200-step limit mattered.** At 6400 the live atlas had 10.99% lower
normalized force error and 6.05% lower energy error than at 200. The
force comparison with a one-step reset reversed. Full history went from
losing by 3.77% to winning by 0.85%, with wins in four of five families.
The old ranking was sensitive to early stopping.

**Older memory and atlas transfer · HONEST NULL on both outcomes.** The
force result survived neither shuffling the older drive nor replacing
just the query memory with its one-step value. Even predicting no change
beat the live atlas on both outcomes at every checkpoint. The longer
solve improved the method without demonstrating a useful role for
ordered coupling history.

The most telling numerical result was how little spectral capital had
to move. The median within-fold increase from 200 to 6400 was just
0.00149%, while the average query redistributed 10.36% of its vote.
By the last doubling, the neighborhoods passed the stability test.
One live fit still had not converged.

[Preregistration](SETTLING_PROTOCOL.md) · [M3D-05](TRANSITION_RESULTS.md) ·
[Source review](SETTLING_REVIEW_R1.md) · [Independent audit](SETTLING_REVIEW_POST.md) ·
[All scores and diagnostics](../../results/molecular_3d_reconstructed/settling01/summary.json)

## What changed

**PRELIMINARY / EXPLORATORY.** We changed only the maximum number of
accepted reference ascent steps. Each ceiling began at the same original
seed for that fold. Every longer solve reproduced the entire shorter
capital trace. The 200-step replay matched the original five complete
fold records including coordinates, predictions, weights and controls.
Direct predictions stayed fixed. Already stopped fits reproduced exactly.

The 16D ZeroNN reference solver maximized spectral capital. The archived
molecular K trajectories, the eight adaptive query-edge updates and the
insertion settings were fixed throughout. This gives the optimizer
longer to organize its references. No additional molecular time elapsed.

## Forecasts

**PRELIMINARY / EXPLORATORY.** Force means the change in the norm of the
nuclear force vector. Energy means the change in total energy. Both are
signed changes per mass-weighted path distance. Each held-out path's MSE
is divided by the best possible MSE of one shared answer for the two
approaches, given their true mean. Lower is better. Average paths within
each family, then families equally. Wins compare full history with the
one-interval reset. The two substitutions are always held out together.

| Limit | Force live | Force reset | Wins | Energy live | Energy reset | Wins |
|---:|---:|---:|---:|---:|---:|---:|
| 200 | 2.32237 | 2.23799 | 1/5 | 2.54468 | 2.53410 | 2/5 |
| 400 | 2.15347 | 2.14822 | 4/5 | 2.45475 | 2.51570 | 2/5 |
| 800 | 2.06990 | 2.09178 | 4/5 | 2.38349 | 2.36142 | 3/5 |
| 1600 | 2.06745 | 2.08489 | 4/5 | 2.38857 | 2.35423 | 2/5 |
| 3200 | 2.06733 | 2.08435 | 4/5 | 2.39694 | 2.36000 | 2/5 |
| 6400 | 2.06709 | 2.08474 | 4/5 | 2.39079 | 2.35349 | 2/5 |

The endpoint was fixed at 6400 before new scoring. All four original
decisions remained null across all six budgets. Independent rescoring
confirmed the decisions and the following endpoint comparisons.

- **Force.** Live beat reset in four families, losing on the amide
  segment. It beat the empty memory slot in three, short of four.
  Shuffling the older drive scored 2.06472, replacing only the query
  history scored 2.06494, and exchanging the two query K slots scored
  2.00700. All three were lower than the live error. Predicting no change
  scored 1.93593 and direct snapshot comparison scored 1.81622.
- **Energy.** Live lost to the one-step reset by 1.58%. It beat that
  control in two families. Predicting no change scored 1.05711 and
  direct comparison with previous electronic alignment scored 1.00733.
- Neither endpoint beat the shared-answer oracle in any family.
  No continuous vote reached its temperature cap.

## Convergence and effective dimension

**PRELIMINARY / EXPLORATORY.** The first two counts use the solver flag.
The third is a separate final relative gradient check for the five live
fits. The last three columns are medians across live fits. PR is the
participation ratio, a measure of how many of the available 16 dimensions
carry substantial weight. It does not estimate the intrinsic dimension
of chemistry. Some controls share identical reference graphs, so the
60 arm-by-fold results are not independent trials.

| Limit | All converged | Live converged | Live gradient ≤10⁻⁶ | Gradient | Capital | PR |
|---:|---:|---:|---:|---:|---:|---:|
| 200 | 0/60 | 0/5 | 0/5 | 2.127e-3 | 207.364270 | 2.927285 |
| 400 | 0/60 | 0/5 | 0/5 | 1.184e-3 | 207.368727 | 2.929232 |
| 800 | 1/60 | 0/5 | 0/5 | 2.026e-4 | 207.369872 | 2.933322 |
| 1600 | 4/60 | 0/5 | 1/5 | 5.075e-5 | 207.369923 | 2.933493 |
| 3200 | 19/60 | 2/5 | 2/5 | 1.917e-6 | 207.369945 | 2.933493 |
| 6400 | 35/60 | 4/5 | 4/5 | 8.919e-7 | 207.370057 | 2.933493 |

Live stops were hydrogen exchange at 1604, the amide segment at 2977,
Diels–Alder at 4263 and the paired substitutions at 5791. All four
triggered the native step-displacement test. The malonaldehyde proton
transfer holdout reached 6400 with relative gradient 4.13 × 10⁻⁵.
Across all arms 25 of 60 reached the ceiling. We cannot claim fully
converged solutions or infer behavior past 6400.

## Did the neighbors stabilize?

**PRELIMINARY / EXPLORATORY · PASS for practical stability.** Compare
each live fit with the preceding limit on the same rows. Retention is
the fraction of top-ten weight kept, sharing ties and excluding reference
self-matches. The first two percentages pool 960 reference occurrences
and 240 held-out queries respectively. Total variation (TV) measures how
much of the actual continuous query vote moved. The last column compares
with 200 throughout.

| Limit | Reference retention | Query retention | Mean TV | p95 TV | Mean TV vs 200 |
|---:|---:|---:|---:|---:|---:|
| 400 | 97.0313% | 94.8333% | 6.8571% | 19.6212% | 6.8571% |
| 800 | 97.7448% | 97.0000% | 3.7507% | 14.3620% | 9.8624% |
| 1600 | 98.9115% | 99.3125% | 0.7081% | 2.2475% | 10.2464% |
| 3200 | 99.3906% | 99.3958% | 0.3584% | 1.5741% | 10.3573% |
| 6400 | 99.5938% | 99.8750% | 0.1361% | 0.3984% | 10.3636% |

Both final retention means exceeded 99% and p95 TV was below 1%.
The largest individual final shift was 1.49%. Stopped fits repeat at
higher ceilings. Stability of the pooled neighborhoods leaves individual
exceptions and does not require every optimization to have ended.

**PROVEN (Lean 4).** [Three results](lean/Settling.lean) bound absolute
squared-loss drift for two normalized votes with fixed training labels.
The bound is label range × TV × |p + q − 2y| for forecasts p and q and
any target y. Adjacent bounds accumulate across checkpoints. This limits
the size of changes without specifying their sign. Axiom checks used
only propext, Classical.choice and Quot.sound.

## Limits and custody

**PRELIMINARY / EXPLORATORY.** These are the same six exposed, externally
driven LP096 paths and 120 paired geometries. The study isolates numerical
sensitivity. It supplies no new independent chemical observations or
language measurements. The control ranking at 200 should not be treated
as a property of the fully settled manifold.

One CPU worker used one BLAS thread. The recording took 67.82 s after
imports with peak RSS 287,735,808 bytes. There were 360 reference fits,
17,280 query insertions at the arm level, 51,840 forecasts per target
and no abstentions. All 49 tests passed in both Python modes. The
optimized reverse-arm replay reproduced every compressed checkpoint,
lock and summary byte for byte. Resource measurements are hash checked.

Use the [recorded environment](../../results/molecular_3d_reconstructed/settling01/lock.json)
from the platonic-manifolds root, plus local Foundation Lean 4.31.0-rc1.
RDKit 2025.9.1 is needed for the bridge and geometry tests only.

```sh
export PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
d=experiments/molecular_3d_reconstructed
r=results/molecular_3d_reconstructed
pkg=experiments.molecular_3d_reconstructed
shasum -a 256 -c "$d/settling_inputs.sha256"
(cd "$r/settling01" && shasum -a 256 -c receipts.sha256)
export ELAN_TOOLCHAIN="$(cat ../foundation/lean-toolchain)"
LEAN_PATH=$(printf '%s:' ../foundation/.lake/build/lib/lean ../foundation/.lake/packages/*/.lake/build/lib/lean)
export LEAN_PATH=${LEAN_PATH%:}
lean -DwarningAsError=true "$d/lean/Settling.lean"
python -B -m unittest "$pkg.test_settling" "$pkg.test_transition" "$pkg.test_native" "$pkg.test_readout" "$pkg.test_bridge" "$pkg.test_geometry"
python -B -O -m unittest "$pkg.test_settling" "$pkg.test_transition" "$pkg.test_native" "$pkg.test_readout" "$pkg.test_bridge" "$pkg.test_geometry"
python -B -m "$pkg.settling_run" summarize
python -B -O -m "$pkg.settling_run" verify
```

- Plan `247d86040989ecb8c860a7665d9619928da60d0a`, code `b3a6712342f49190c64abd9b9a8437ee2294aa19`, receipts `69070cdb1374567cbedd3c83f6a477d820641b53`.
- Pre-run bundle SHA-256 `83da736c94c71600b1e671b4db1f2141f55f42677268b2a6256c5ee097454cb6`.
- [Endpoint raw](../../results/molecular_3d_reconstructed/settling01/step_6400.json.gz) SHA-256 `34c31db5a7fb4eaa459914bb35257d894d3179f762c05017fa4f1e5ccfbf4fbb`.
- Summary SHA-256 `3f2ff78d28e537597cb54e60ab6727892f48d531bb7e31f534836b6495169481`.
- [Manifest](../../results/molecular_3d_reconstructed/settling01/receipts.sha256) SHA-256 `176fb04b9bee7f9ccae99fa69df542279b7fd3b8b8126eaf0570586cc56354d2`.
