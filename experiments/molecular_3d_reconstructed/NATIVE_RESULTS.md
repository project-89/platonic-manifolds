# M3D-03 · Does coupling history predict the next energy change?

## Story Emerging from the Data

**PRELIMINARY / EXPLORATORY · HONEST NULL · 15 December 2026**

The coupling trace remembered which way we approached a molecular
geometry. Often the prediction lost that distinction. Changing direction
changed the ten-neighbor weights at only 12 of 120 geometries. In the
hydrogen exchange example every coupling pair changed and every vote
stayed the same.

The live atlas beat all ten controls named in the primary comparison.
Its average squared error was still 5.12% above the best a predictor
given just one answer per geometry could achieve with perfect knowledge
of each pair's mean. Only one of five families beat that limit. A simple
direct comparison carrying the previous electronic alignment also had
less error overall than the live atlas. These data give no basis for
claiming that coupling history improves physical prediction in general.

[Research direction](NATIVE_ATLAS.md) · [Preregistration](NATIVE_PROTOCOL.md) ·
[Pre-score correction](NATIVE_AMENDMENT.md) · [Review R1](NATIVE_REVIEW_R1.md) ·
[Review R2](NATIVE_REVIEW_R2.md) · [Independent audit](NATIVE_REVIEW_POST.md) ·
[Raw states and forecasts](../../results/molecular_3d_reconstructed/native01/raw.json) ·
[All scores](../../results/molecular_3d_reconstructed/native01/summary.json)

## What was tested

**PRELIMINARY / EXPLORATORY.** We replayed six supplied LP096 paths
from either end. Each comparison uses two histories arriving at exactly
the same saved geometry. The outcome is the signed change of total
Born–Oppenheimer energy to the next saved point per mass-weighted
distance (Hartree per bohr √u). One complete reaction family at a
time was absent from reference construction, scaling and voting. The two
substitutions were held out together. There were 132 geometries including
endpoints, 120 interior pairs and 240 predictions per method. These
overlapping windows share paths. There are no independent-trial p-values.

Unlike the [previous readout test](GEOMETRY.md), evolving couplings enter
the similarity **before** the reference manifold settles. Each state
includes the distances, electronic overlap alignments, Wiberg indices,
instantaneous equilibrium values and a memory coordinate for two
preselected atom pairs. The affinity uses the cheaper of the two whole
channel matchings. The saved atlas includes 16D reference and query
coordinates for each held-out fold. No language or drug identity enters
the prediction. Every fold is a distinct chart. Do not compare raw
coordinate axes across folds.

**PROVEN (Lean 4).** [NativeAtlas.lean](lean/NativeAtlas.lean) shows that
a deterministic readout of a shared snapshot incurs at least one quarter
of the squared target difference, with equality at the pair mean. This
is an oracle for evaluation only. A state with momentum or direction
available is outside that restriction. [TraceSwap.lean](lean/TraceSwap.lean)
shows why exchanging both channels' memories everywhere would preserve
the affinity. R1 caught this before scoring. We retained the original
protocol, amended the control to perturb queries only, and verified exact
scale and anchor equality. Both proofs are conditional on their stated
inputs. All 12 theorem axiom checks are within the standard allowlist.

## Predictive result

**PRELIMINARY / EXPLORATORY.** Normalize each path's mean squared error
by the oracle error on that same path. Average paths within a family,
then average families equally. A loss ratio below 1 beats the oracle.
Skill is 1 minus that ratio. The decision required positive average skill,
at least four positive families and a strict win over each required control.

| Held-out family | Pairs | Live skill | Snapshot skill | Direct with previous c |
|---|---:|---:|---:|---:|
| Hydrogen exchange | 23 | -0.10495 | -0.09921 | 0.19135 |
| Malonaldehyde proton transfer | 21 | 0.09460 | -0.05598 | 0.18082 |
| Two substitutions | 38 | -0.15929 | -0.15653 | -0.48092 |
| Diels–Alder | 19 | -0.01167 | -0.01269 | -0.02181 |
| Amide surrogate, first step | 19 | -0.07492 | -0.06399 | 0.00464 |
| **Equal-family mean** | **120** | **−0.05125** | **−0.07768** | **−0.02518** |

**PRELIMINARY / EXPLORATORY.** All 33 error ratios appear below.
The first column uses eight query-edge updates. The second holds query
edges fixed after the same reference solve. The third votes directly
on physical affinities. All three use the original tie-aware ten-neighbor
vote. The ten required controls were rows 2–9 in the first results column
and the two other readouts of the live τ = 500 row.

| State supplied | Live query | Fixed query | Direct |
|---|---:|---:|---:|
| Evolving K, τ = 500 | 1.05125 | 1.13441 | 1.10046 |
| Current fields | 1.07768 | 1.08919 | 1.08232 |
| Reset to K* | 1.06605 | 1.08348 | 1.08447 |
| Fixed K = 3 | 1.07768 | 1.08919 | 1.08232 |
| Endpoint K held fixed | 1.99362 | 2.10226 | 2.22853 |
| Mean of both K values | 1.09084 | 1.07351 | 1.15382 |
| Query K exchanged | 1.47530 | 1.36454 | 1.66355 |
| Prior observations shuffled | 1.10907 | 1.29801 | 1.11578 |
| Previous c | 1.15836 | 1.10874 | 1.02518 |
| Evolving K, τ = 100 | 1.03572 | 1.08569 | 1.05622 |
| Evolving K, τ = 20 | 1.20223 | 1.77428 | 1.43924 |

The previous-c direct readout was a recorded secondary comparator.
Neither sensitivity clock rescued the primary result. Even on the
positive family, the shuffled-prefix atlas scored +0.12785 against the
primary +0.09460. We have no order-specific effect there.

## Where history stopped changing the prediction

**PRELIMINARY / EXPLORATORY · Post hoc.** We [reconstructed the original
votes](native_readout_audit.py) from the locked coordinates without new
fits, outcome selection or a new decision. [Per-image differences](../../results/molecular_3d_reconstructed/native01_readout/audit.json)
are retained. Every pair had distinct K and coordinates at machine
precision. At Euclidean distance above 10⁻⁹ the counts are 120 and 118.
Only 12 pairs changed any neighbor weight, and the same 12 changed the
prediction by more than 10⁻¹² in target units. Nine other raw predictions
differed by roundoff despite identical weights. Changed votes by path
R1–R6 were 0/23, 2/21, 4/19, 1/19, 2/19 and 3/19.

The live loss ratio splits into 0.07898 from pair-mean error and
0.97227 from directional contrast error. Directional error fell slightly
below the collapsed contrast cost of 1. The mean error more than offset
this reduction. A hard vote can discard a small coordinate difference.
The trace itself might also contain little useful information. This
diagnostic cannot establish that another readout would succeed.

## Limits and next falsifier

**PRELIMINARY / EXPLORATORY.** Five trajectories cover local segments
and only hydrogen exchange reached LP096's minimum-basin criterion. The
electronic solver selected the path before K was integrated. The clock
and a 0.02 seed above the instability threshold are supplied externally.
Opposite histories include information about direction. This test does
not measure autonomous assembly, reciprocal forces, or memory beyond a
full physical state including velocities. It does not measure language
alignment or claim the atomic export alone generated these molecules.

Primary reference fits all reached the 200-step limit. Final relative
gradients ranged from 0.000478 to 0.00353. Participation ratios were
2.11–2.29 despite 16 available directions. Relative query-edge motion
was 0.247–0.390. Maximum absolute disagreement with archived forward
K was 2.56 × 10⁻¹⁵ or less and the largest area discrepancy was below
2.67 × 10⁻¹⁵. Reproducing integration does not validate a physical clock.

**HYPOTHESIS.** A future readout check can keep these coordinates fixed
and test a continuous vote against the hard vote and the same direct
history controls. Require lower physical prediction error. These six paths are exposed. A new physical claim
needs unseen reactions, a direction or velocity control and independent
outcomes before interpreting any shared language geometry. No further
sweeps or language experiments were run.

## Offline verification and custody

From the platonic-manifolds root with local Foundation dependencies and
the [locked Python environment](../../results/molecular_3d_reconstructed/native01/lock.json),
the Lean version is 4.31.0-rc1. The pilot needs NumPy and SciPy. RDKit
is needed only for the prior bridge and geometry tests. All 25 tests
passed with and without optimization. The independent source review
preceded scoring. Full optimized replay in reverse arm order matched the
lock, raw data and summary byte for byte. Resource usage is checked by
hash. One CPU worker ran 55 fits in 16.56 s after imports with peak RSS
90,324,992 bytes. There were no abstentions.

```sh
export PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
d=experiments/molecular_3d_reconstructed
r=results/molecular_3d_reconstructed
pkg=experiments.molecular_3d_reconstructed
sh "$d/check_native_lean.sh"
export ELAN_TOOLCHAIN="$(cat ../foundation/lean-toolchain)"
LEAN_PATH=$(printf '%s:' ../foundation/.lake/build/lib/lean ../foundation/.lake/packages/*/.lake/build/lib/lean)
export LEAN_PATH=${LEAN_PATH%:}
lean -DwarningAsError=true "$d/lean/TraceSwap.lean"
shasum -a 256 -c "$d/native_inputs.sha256"
(cd "$r/native01" && shasum -a 256 -c receipts.sha256)
python -B -m unittest "$pkg.test_native"
python -B -O -m unittest "$pkg.test_native"
python -B -m "$pkg.native_run" --summarize native01
python -B -O -m "$pkg.native_run" --verify native01
shasum -a 256 -c "$r/native01_readout/receipts.sha256"
python -B -m "$pkg.native_readout_audit" | cmp - "$r/native01_readout/audit.json"
```

- The input snapshot and first proof were committed at `d491e0248cabc967c019020e52b496134cd109aa`.
- Plan `8810ecc34df98fe0fa52bf88beae5ce6eadc5a20`, correction `21b02c616869617c8555bb11df9b293e3735d3f1`.
- Code `6f6f90fbe179ce93ebf671200459db6c6ca29c6f`, scores `d93acf694c207cc7ce7ebab23caea5158a0f7def`, readout audit `1f29689ee91badcca43617475986b8a8dabdbe92`.
- [Primary manifest](../../results/molecular_3d_reconstructed/native01/receipts.sha256) SHA-256 `6ab5e6b1c711d3b5c53e985175f00e407056eec720fcf43a7a09cb0320fa4f69`.
- Raw SHA-256 `2c3b21356e2e4f337510fe0016defb543d9e67add0ca7e7957ba6129905b95f9`.
- Summary SHA-256 `d3a99f3aa048b0675008ed8c035f6c7628cbc122985bdf575ba8df17f1696766`.
- [Readout manifest](../../results/molecular_3d_reconstructed/native01_readout/receipts.sha256) SHA-256 `bb89be261686cdb2cd26d868d237edf868328a22e0d17a0905eb9940368925f7`.
