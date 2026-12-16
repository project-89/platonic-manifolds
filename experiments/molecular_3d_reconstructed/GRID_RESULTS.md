## Story Emerging from the Data

We asked whether a reaction would keep its neighbors when we changed
how often we observed it, and whether those neighbors could tell us
how the force would change. Most neighbors kept similar influence,
especially when the map looked back over the same stretch of motion.
The forecasts failed even then. For the symmetric substitution, the
map kept borrowing almost all its evidence from a different kind of
reaction that gave poor advice about the next change. The next test
should compare how bonds push back under matching disturbances and
reserve separate measurements to judge the predictions.

## Technical Details & Receipts

**M3D-10 · PRELIMINARY / EXPLORATORY · 16 December 2026.** Local
neighborhood stability **PASS**. Force benefit **HONEST NULL**.
[Preregistration](GRID_PROTOCOL.md) · [Interactive comparison](../../results/molecular_3d_reconstructed/grid01/stability.html)
· [Machine verdicts](../../results/molecular_3d_reconstructed/grid01/summary.json).

### Which changes disturbed the map?

**PRELIMINARY / EXPLORATORY.** The unit of comparison is a directed
arrival at an original LP096 geometry. For each arrival the retained
weight is the sum of the smaller votes for each matching reference ID
across the two runs, equal to 1 − total variation. Average within each
reaction, then weight the two reactions equally. Top changes count when
the largest weight moves to another ID. All table entries are percentages.

| Change | R3 retained | R6 retained | Mean retained | Top ID changed | Top ten shared |
|---|---:|---:|---:|---:|---:|
| **Primary, interval and lookback 0.60 → 1.20** | **86.54** | **85.47** | **86.01** | 57.44 | 85.51 |
| Same comparison, finer integration | 86.54 | 85.47 | 86.01 | 57.44 | 85.51 |
| Same comparison, alternate start | 86.66 | 85.45 | 86.06 | 50.26 | 85.85 |
| Change only lookback at interval 0.60 | 86.67 | 85.13 | 85.90 | 53.59 | 85.99 |
| Change only interval at lookback 1.20 | 98.83 | 97.52 | 98.17 | 9.62 | 98.04 |
| Remove only the recorded interval on the irregular grid | 32.99 | 38.28 | 35.64 | 98.08 | 37.91 |

Both paths cleared the 75% gate on both integration meshes. Halving the
integration mesh alone retained over 99.9998% in each path and cadence
against a 95% minimum. No vote was capped. Grouping the primary votes by
source reaction retained 96.79%. The nearest individual ID is less stable
than the weighted neighborhood.

The motion window accounts for much of the movement in this comparison.
At a fixed window the only input that can differ by construction is
the coupling K reintegrated along the observed history. Its mean absolute
change was 0.00381 for queries and 0.01005 for references, with maximum
query change 0.09627. The high fixed-window overlap is a sensitivity
check with many inputs held identical. It establishes no general
invariance. With a single incoming interval as the window, 0.30 → 0.60
retained 91.69% and 0.30 → 1.20 retained 81.46%. The latter retained
98.03% with a common window of 1.20.

Changing only the query while keeping the 0.60 or 1.20 map retained
91.96% or 91.70%. Changing only the fitted map for 0.60 or 1.20 queries
retained 85.17% or 86.39%. These effects need not add. The original
irregular grid shared 36.48% with the 0.60 map, rising to 89.13% after
masking its explicit interval field and rebuilding the references.
The common-grid interval is constant within each fit. Keeping it or
masking it gave identical scaled affinities.

Stability is also present in controls. Direct similarity retained
84.19%, frozen insertion 85.69%, frozen molecular K with live insertion
88.12%, and omitted K with live insertion 85.25%. These comparisons
provide no evidence that plasticity alone explains the stability.

### Did those neighbors predict a change in force?

**PRELIMINARY / EXPLORATORY.** Lower loss is better. The target is the
signed change in the Cartesian gradient norm per unit of mass-weighted
path distance over the next 0.60. For each path divide MSE by the mean
squared half-difference of the two opposing targets at each center.
Average path losses equally. The energy column uses its own corresponding
normalization. Fixed insertion holds query links constant. Frozen K holds
the molecular coupling at its starting equilibrium. They test different
parts of the calculation.

| Condition | Force R3 | Force R6 | Force mean | Fixed insertion mean | Direct mean | Energy mean |
|---|---:|---:|---:|---:|---:|---:|
| Predict no change | 1.39078 | 1.28430 | **1.33754** | — | — | **1.04515** |
| **Live 0.60** | 6.91183 | 3.35988 | **5.13585** | 5.25958 | 5.37459 | 2.67056 |
| **Live 1.20** | 6.47427 | 3.07637 | **4.77532** | 4.90472 | 5.00151 | 2.79410 |
| Live 0.60, lookback 1.20 | 6.65627 | 3.12275 | 4.88951 | 5.02403 | 5.02717 | 2.79499 |
| Omit K, 0.60 | 7.28561 | 3.85689 | 5.57125 | 5.54382 | 5.84641 | 3.20792 |
| Omit K, 1.20 | 6.83169 | 3.76375 | 5.29772 | 5.37511 | 5.61676 | 3.53648 |
| Frozen K, 0.60 | 6.13775 | 3.27757 | 4.70766 | 4.35122 | 4.31486 | 3.63783 |
| Frozen K, 1.20 | 5.11190 | 3.72375 | 4.41783 | 4.37298 | 4.26802 | 4.26696 |
| Irregular | 2.32518 | 2.08031 | 2.20274 | 2.02338 | 6.23761 | 2.87056 |
| Irregular, interval masked | 7.00076 | 3.37745 | 5.18910 | 5.30791 | 5.48690 | 2.35004 |

The gate required beating zero change, direct similarity, fixed insertion
and omitted K by more than 1e−10 on both paths at both primary intervals.
Zero change won on each path at each interval. At 0.60 direct similarity
also beat live insertion on R6 (3.15081 vs 3.35988). The original interval
field helped the forecast on this restricted sample, even as it changed
neighborhoods substantially. The [previous study](ORIGINS_RESULTS.md)
used different support, labels and references. Its losses cannot be
ranked against this table.

### Why the stable forecasts could still fail

**PRELIMINARY / EXPLORATORY · post hoc.** [Donor accounting](grid_donors.py)
uses only the [locked votes and labels](../../results/molecular_3d_reconstructed/grid01/raw.json.gz).
Across the primary intervals, matching the same center preserved
86.54% on R3 and 85.47% on R6. Matching every *other* center along the
same path in the same direction preserved just 41.59% and 31.78%.
The votes discriminate locations. The comparison reuses correlated
centers and is descriptive.

R4, a cycloaddition, supplied 96.46% and 95.36% of the weight on R3,
the symmetric substitution. It supplied 53.17% and 52.24% on R6, the
asymmetric substitution. For prediction p, target y and reference label
tⱼ, allocate the excess squared error over zero by summing wⱼ tⱼ (p − 2y)
within each source reaction. This sums to p² − 2py. Use the same path
normalization as above. On R3 the R4 shares were +5.67629 and +5.25103
against total excesses +5.52105 and +5.08348. Other sources partly
offset them. On R6 R4 contributed +1.05203 and +0.83836 out of +2.07558
and +1.79208. This signed allocation is bookkeeping. Removing a source
and refitting would change the other weights.

For each of the four path and interval combinations the mean of p·y
was negative. For any common positive scale a the mean loss above zero
is proportional to a² mean(p²) − 2a mean(py), hence positive here.
Shrinking these forecasts alone cannot beat zero. Individual arrivals
can still have the correct sign.

### Scope and next experiment

**PRELIMINARY / EXPLORATORY.** The [archive](../../results/molecular_3d_reconstructed/inputs/exp_lp096_results.json)
contains six previously inspected paths. Both directions of all centers
with support ≥1.20 bohr √u on both sides were kept. R1/R2/R4/R5 gave 84
references, R3/R6 together gave 56 test arrivals. The split excludes
whole test paths from fitting. The observations are dependent, and the
density of original centers differs by reaction. The primary intervals
both exceed the largest recorded gap of 0.54997 bohr √u.

[State reconstruction](grid_states.py) stops each past at the original
center before interpolation. [Coupling integration](grid_drive.py)
starts at the corresponding true endpoint and uses the supplied alignment
as an external drive. The native reconstruction matched within 5.43e−19.
Interpolating past observables creates no new electronic calculations or
independent geometries. Outgoing scalar interpolation supplies only
targets. The evolving K has no feedback into the archived nuclear motion.
The study measures changes in force magnitude along given routes. It
cannot identify atom-resolved forces, demonstrate spontaneous assembly
or test alignment to language.

Each [reference solve](grid_atlas.py) rebuilt scales and anchors on
references alone in 16 dimensions with p=1, q=½, 8 live insertion steps
and effective vote size 10. **16 of 17 solves reached the 6,400-step
limit**, including both primary maps. Only the alternate start with
interval 0.60 and lookback 1.20 met the stopping criterion at 5,959
steps. The findings apply to finite computations. Equilibrium behavior
remains open.

**HYPOTHESIS.** Keep the motion window fixed. Compare similarity in
measured restoring responses to matching bond displacements against
similarity in current state and approach, under equal information budgets.
Reserve independent responses for scoring before attempting language
transfer. The [response design](RESPONSE_DESIGN.md) remains prospective.
No fresh solves, broader benchmark or language run was launched.

### Verification and custody

**PROVEN (Lean 4).** The existing [pair](lean/NativeAtlas.lean),
[vote](lean/Readout.lean) and [loss](lean/Settling.lean) results were
rechecked with Lean 4.31.0-rc1 under the standard axiom allowlist.
They apply under their arithmetic premises. [Scoring](grid_summary.py)
checks the corresponding bounds on the numerical predictions.

**PRELIMINARY / EXPLORATORY.** The [pre-run review](GRID_REVIEW_R1.md)
led to reversing the entire list of solves on replay. The independent
[post-run review](GRID_REVIEW_POST.md) rebuilt histories and recomputed
votes and verdicts without refitting anchors. The [driver](grid_run.py)
replayed all fits in reverse order, reproducing lock, compressed raw
rows and summary byte for byte. All 80 tests passed in both Python modes.
The [resource record](../../results/molecular_3d_reconstructed/grid01/resources.json)
covers 17 fits, 1,064 query insertions and 3,192 votes per outcome in
8.448 seconds after imports with peak RSS 164,675,584 bytes. One CPU
worker, one BLAS thread, no accelerator and no abstentions.

Run from the leaf root with the [locked environment](../../results/molecular_3d_reconstructed/grid01/lock.json)
and RDKit 2025.9.1 for the legacy tests.

```sh
export PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
d=experiments/molecular_3d_reconstructed
r=results/molecular_3d_reconstructed/grid01
pkg=experiments.molecular_3d_reconstructed
shasum -a 256 -c "$d/grid_inputs.sha256"
(cd "$r" && shasum -a 256 -c receipts.sha256)
export ELAN_TOOLCHAIN="$(cat ../foundation/lean-toolchain)"
LEAN_PATH=$(printf '%s:' ../foundation/.lake/build/lib/lean ../foundation/.lake/packages/*/.lake/build/lib/lean)
export LEAN_PATH=${LEAN_PATH%:}
for f in NativeAtlas Readout Settling; do lean -DwarningAsError=true "$d/lean/$f.lean"; done
for opt in "" "-O"; do
  python -B $opt -m unittest "$pkg.test_grid" "$pkg.test_origins" "$pkg.test_insertion" "$pkg.test_dimension" "$pkg.test_settling" "$pkg.test_transition" "$pkg.test_native" "$pkg.test_readout" "$pkg.test_bridge" "$pkg.test_geometry"
done
python -B -m "$pkg.grid_run" summarize
python -B -O -m "$pkg.grid_run" verify
python -B -m "$pkg.grid_donors" | cmp - "$r/donors.json"
python -B -m "$pkg.grid_view"
```

- Plan `c4f4849f3e4d3cf306b7c8c5ce7613d924eeacb3`, code `a01b8e48de478cf924ae9f41494064bc2155bac8`, receipts `6559abc800741ca01b22b3182be3979f42b01612`, review and supplements `dfe9c5edce75a2e747efee6fbddf2fe800c7f179`.
- [Input manifest](grid_inputs.sha256) SHA-256 `e822b17ac50ddea05c347b63855cebb5bc8b14ddea4b668f3bb3db3a4fd64c34` for 64 inputs.
- Pre-run bundle SHA-256 `b51dbc3eac99c7893273d6ba07468133243cb6716f7c7ef94a3e9b00ccf14f3c` including 9 source digests.
- Raw SHA-256 `4785c610850449daeb8a7be3241a489fa653dc1007cb6117fcd74dda7a725915`.
- Summary SHA-256 `8607ed21581e796ef32dd9c3adbd6099c2ca0d8cd7333ea1ac08f6accd62f1c8`.
- [Receipt manifest](../../results/molecular_3d_reconstructed/grid01/receipts.sha256) SHA-256 `e8ce9e74152a70e60959f57a4013268ae96aa399631d9c60e426de5780db6ae0`.
- [Supplementary donor analysis](../../results/molecular_3d_reconstructed/grid01/donors.json) SHA-256 `de844991b997ca2859826505534abdf1e2934aebe15e850d5994a83f876ea4e3`.
- [Interactive comparison](grid_view.py) output SHA-256 `ea11b7eac437bd447149b49cc1959eea337a6ec07115590ca03b8af4dcde633f`.
