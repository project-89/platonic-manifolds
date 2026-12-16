## Story Emerging from the Data

The earlier map relied heavily on the spacing between saved observations.
We want to know if a molecule keeps its neighbors when every reaction is
sampled at the same intervals, and those intervals change. We'll hold
the point being judged and the distance to the forecast target fixed.
We'll also keep the window used to measure motion fixed in a separate
comparison, so changing the sampling rate needn't change what we ask
the map to remember.

## Technical Details & Receipts

**M3D-10 · HYPOTHESIS · 16 December 2026.** Ceiling **PRELIMINARY /
EXPLORATORY**. Local interpolation and replay on exposed LP096 records.
The [M3D-09 sampling audit](ORIGINS_RESULTS.md) informed the plan.
[Input manifest](grid_inputs.sha256) locked before any reconstructed
states are scored. No new electronic solver data, cloud, accelerator,
language comparison, independent chemistry claim or large benchmark.

### Cases and common coordinate

Use the immutable LP096 archive and the prior live states. All distances
along the path are in bohr √u, a mass-weighted coordinate. Keep every
original center with at least 1.20 support on both sides and both
directions. The s-only eligibility mask is external to feature creation.
No path thinning, extrapolation or selection by error. In R1 through R6
order the metadata gives 15, 7, 15, 11, 9 and 13 centers. As before
R3/R6 together supply 56 directed test rows. R1/R2/R4/R5 supply 84
reference rows. Check exact identities, disjoint whole-path hashes and
the same order in every comparison. The centers are actual recorded
geometries. The density of available centers still differs by path.

**Primary endpoint.** Stability of continuous live neighborhood weights
when all paths move from h=0.60 to h=1.20 with one incoming interval
as the motion window. Both exceed the largest recorded gap of 0.54997.
Also examine h=0.30 as a finer sensitivity check. On a subinterval of
a single linear segment the interpolated slope is identical by construction.
No synthetic point counts as another observation.

**Separate forecast check.** For each original center i, direction
d=±1 and v in (g_norm, E), score [v(sᵢ+d·0.60)−v(sᵢ)]/0.60 by
piecewise-linear interpolation of the outgoing scalar series only.
Use these labels for reference votes and identical held-out targets
across all arms, including the native-grid controls. They are signed
changes of force magnitude and energy per mass-weighted path distance.
No target interpolation, outcome, future coordinate, archive index,
direction flag, path ID or other query enters the feature calculation.
This comparison changes support, target horizon and training pool
from M3D-09. Do not directly rank losses between studies.

### Reconstruct the observed past

Start each directed prefix at the true endpoint with its archived
equilibrium K. Slice at the exact center **before** interpolating.
Use distance back from the center as a local coordinate. Place knots
at 0,h,2h,… up to the endpoint and append the endpoint itself to keep
the full history. The initial partial interval is the only remainder.
This defines a common cadence for each approach, not a single synthetic
trajectory shared by all centers. Save exact center fields. Linearly
interpolate the two bond distances, electronic alignment, equilibrium
K and all within-image interatomic distances as observables. Do not fit
a spline or infer new physical geometries. The interpolated observations
need not form a realizable configuration.

Use [M3D-05 slots](TRANSITION_PROTOCOL.md), including the incoming
rates and previous alignment and equilibrium K at lookback L. The
primary rule uses L=h. A separate fixed-window rule always uses L=1.20.
The explicit observation interval h is constant across each common-grid
run, so zeroing its slot must leave scaled affinity unchanged. Keep
the original 24-component distance denominator and use that zero-slot
version for all common-grid solves. Compare the original irregular grid
with its actual incoming interval and with only that slot zeroed.
Verify original selected live rows against M3D-05.

**Dynamics.** Reintegrate K along each new alignment drive from the
proper endpoint. No interpolation of carried K. Use K′ = c I₁(K)/I₀(K)
− K/3, external seed 0.02 above c=2/3, and Δt=500 Δs from M3D-03.
Use the same backward-aligned integration mesh of 0.30 for all common
cadences, 80 RK4 substeps per segment, plus a shorter initial segment.
The mesh contains every drive knot. Refine the integration mesh alone
to 0.15 at h=0.60 and 1.20 for the primary pair and the fixed lookback.
The irregular control preserves the original integration. K responds
to the supplied alignment. It does not drive the nuclei. Free capital
and external drive terms retain the [transition protocol](TRANSITION_PROTOCOL.md)
premises. No calibrated physical time or joint ascent is assumed.

### Controls, fitting and scoring

Rebuild reference-only scales, unordered channel affinities, degrees,
anchors, and eight live insertion updates per condition using the
[M3D-07 solver](dimension_atlas.py), 16D p=1, q=½, 6400-step ceiling,
tolerance 1e−6 and identical starts per seed. Report unconverged fits.
Primary seed 20261217. Repeat the primary pair and the fixed lookback
at seed 20261218 to check sensitivity to the reference start. Keep
direct and frozen-insertion votes in every condition, effective size
10. Include zero change. Compute these reference fits for the main seed.

- Native irregular, with and without h.
- One-interval h=0.30, 0.60 and 1.20. Fixed lookback L=1.20 at
  h=0.30 and 0.60. At h=1.20 both definitions are the same cell.
- Refined integration for h=0.60 with both lookbacks and h=1.20.
- At h=0.60 and 1.20, one-interval with K frozen at the appropriate
  starting equilibrium, and one-interval with K removed. Under a fixed
  L those controls must be identical across h before fitting. These
  controls never freeze the live atlas updates.

For the primary pair also insert the other cadence's queries into
each fitted bath, preserving that bath's reference rows, scaling and
geometry. Compare changing only the query versus changing only the map.
These crossed diagnostics keep the interval slot zero. Fit and vote
with no test feedback. The [pair decomposition](lean/NativeAtlas.lean),
[normalized vote bound](lean/Readout.lean) and [loss change bound](lean/Settling.lean)
are **PROVEN (Lean 4)** under their stated premises. Verify the bounds
numerically on paired predictions to 1e−10. They do not guarantee
sample-independent neighborhoods or forecast accuracy.

### Decision

For each directed arrival compute retained weight Σⱼ min(wⱼ,vⱼ) =
1 − TV on the same reference IDs. A path score averages all its
arrivals. For a family summary average the two path scores equally.
Also report the change in top reference, mean overlap by donor path,
top-ten overlap with fractional ties, and K sensitivity. For each
forecast compute path MSE divided by mean squared half-difference of
opposite-direction targets, then average path scores equally.

**HYPOTHESIS.** The live reader retains most of its neighborhood across
the primary doubling of the common interval. **PASS** only if each
substitution retains ≥75% of its weight on average at both integration
meshes under the primary seed, comparison votes are uncapped, and
switching only the integration mesh retains ≥95% on each path at
each primary cadence. Otherwise **HONEST NULL**. These are descriptive
tolerances for sensitivity, not population confidence statements.
A positive forecast benefit separately requires lower force loss than
zero, direct, frozen insertion and no-K on each path at both primary
cadences by >1e−10. Energy, alternate seed, fine intervals, crossed
insertion and fixed-window results are diagnostic only. No alternate
condition can replace the primary.

### Custody

Use one local worker and one BLAS thread. Fail on source, archive,
support or split drift, nonfinite values, failed control identities,
stationary insertion or replay mismatch. Bind the restricted clean
study sources and receipts to Git with a pre-run hash. Save raw
features, labels, predictions, weights, solver diagnostics, resources
and a SHA-256 manifest. Recalculate summaries from raw rows and replay
with fit order reversed. Preserve independent reviews, tests in both
Python modes, all failed conditions and the signed verdict. Larger
fresh-grid runs and the prospective force response design remain held.
