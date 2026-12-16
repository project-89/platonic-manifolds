## Story Emerging from the Data

A molecule under pressure sometimes resisted bending more strongly than
the map could predict from any mix of its examples. We will replace
some middle examples with stronger squeezes and stretches while keeping
the number of examples and average length unchanged. We will check
whether that lets the map predict fresh molecules more accurately,
and whether letting the connections adjust makes any difference.
We will also measure what happens when we change only one end of the range.

## Technical Details & Receipts

**M3D-13 · HYPOTHESIS · 16 December 2026.** Bounded local experiment,
evidence ceiling **PRELIMINARY / EXPLORATORY**. Motivated by the
[previous misses](TENSION_RESULTS.md). No new electronic calculations
before preregistration. [Pinned inputs](spread_inputs.sha256).

### Geometry rule and independent cases

Keep the same reference identities CO₂, N₂O, HCN, HNC and FHF⁻ and
the same 5 slots per identity in the [original order](response_force.py).
Multiply both adjacent design distances by these percentages, in
slot order. Replacement uses only geometry. No sorting after replacement.

| Library | Slot 1 | Slot 2 | Slot 3 | Slot 4 | Slot 5 |
|---|---:|---:|---:|---:|---:|
| Original | 92 | 96 | 100 | 104 | 108 |
| Compressed only | 92 | 84 | 100 | 104 | 108 |
| Stretched only | 92 | 96 | 100 | 116 | 108 |
| Wide | 92 | 84 | 100 | 116 | 108 |

The primary comparison is wide versus original. Same mean scale per
identity, twice the standard deviation. Single replacements diagnose
which side helps. Libraries share measurements for identical rows.
Each has 25 reference labels per basis, identical visible measurements
and the same settling and voting budgets. A change in the distribution
of resistance can change both labels and similarity scales.

Four new compositions, at 90%, 96%, 100% and 108% of the design lengths
below, in row order. Place the center at the origin, ends at −a and b
along x in bohr. These coordinates are imposed. No assertion about
equilibrium, stability, preferred charge or an experimental spectrum.

| ID | Ordered atomic numbers | Charge | a | b |
|---|---|---:|---:|---:|
| FCN | 9 6 7 | 0 | 2.40 | 2.19 |
| FCO | 9 6 8 | +1 | 2.40 | 2.12 |
| HCC | 1 6 6 | −1 | 2.02 | 2.35 |
| NNH | 7 7 1 | +1 | 2.10 | 1.95 |

The first pair has 22 electrons each, the second 14 each. SHA-256
check disjointness of unordered elemental compositions ignoring charge
and labeled pair distances against each library and the previous test
ions. All 16 queries share a straight triatomic scaffold, with correlated
lengths within each composition. No new query votes for another, sets
scales or supplies labels. No tuning or replacement after failures.

### Measurement and blind prediction

Reuse the [M3D-12 instrument, conventions and controls](TENSION_PROTOCOL.md).
Recover all original reference rows from pinned records. Measure the 10
new references and 16 queries with the same restricted Hartree–Fock
LP096 code, tolerance 1e−10. At 6-31G record the center and pair stretch
responses at ±0.002 and ±0.001 bohr. Supply the straight 6-31+G(d,p)
center forces for primary tension T, the sum of the inward terminal
forces divided by their respective adjacent lengths. Outcome k is the
negative derivative of force along a sideways motion of the center
relative to both ends with center of mass fixed. Positive k resists
bending. Measure at ±0.004 and ±0.002, retain the fine slope, in
Hartree/bohr². Repeat using 6-31G centers and outcomes as sensitivity
only, including the cold energy check. The larger basis remains primary
regardless of sign reversals. Compare k with T plus the independent
cold fixed-length energy curvature at 0, ±0.006 and ±0.003 for each new
query at the larger basis. Enforce exact center replay for force probes,
cold center discrepancy below 1e−7, net force and torque below 1e−6,
energy slope error below 5e−5, step and curvature errors and physical
closure below 1e−4, all in atomic units. Stop and retain failures.

Build all maps and commit the blind forecasts, raw reference and
straight query measurements, intervals, votes and controls **before**
any new query bend. Use the same 19 inputs, reference-only standardization,
duplicated channels and 1/(1+d²) affinity as M3D-12 response with T.
Static overlap replaces stretch in the static feature control and zeros
replace it in the base arm. Exclude identifiers, scale and future labels.
Keep initialization 20261223, shuffle 20261233 and identical slots.
Each reference fit uses 16-dimensional unit rows Z, spectral objective
⟨A,ZZᵀ⟩ N²/‖ZᵀZ‖²_F with normalized reference affinity A, p=1,
6,400 steps at most, tolerance 1e−6. Report all stops including exhausted
budgets. Anchors stay fixed during insertion. For q=½, 8 updates over
one dimensionless unit evolve incident strengths by
K′ = cosine I₁(K)/I₀(K) − 2K/25. Validate movement, immutable anchors
and inverse restoration of shuffled links. Compare fixed insertion,
direct similarity and shuffled insertion. This is a dimensionless
alignment and spread calculation. The probes supply external work,
the map does not drive atoms, and no equivalence to free physical
capital or coupled reaction dynamics is claimed.

### Distinguishing possible predictions from actual forecasts

Use effective vote size 10. Primary prediction is T_query + w·B with
B = k−T on references and response/live weights w. Preserve whole
response votes, mean resistance plus T, zero and T alone. For each
library compute a blind resistance interval for nonnegative normalized
votes with squared norm ≤ c = 1/(10−1e−8). For any threshold h the
upper bound is h + √c ‖max(B−h,0)‖₂ by Cauchy. Use bisection to match
this with a feasible vote proportional to max(B−h,0) within 1e−8,
or uniform votes on a sufficiently tied maximum. Negate B for the
lower bound. Allow 1e−12 outward rounding. Shift by T_query before
scoring. These are limits for a relaxed class of votes. The actual
map may do worse. Report the RMSE floor from projecting truth onto
each interval, excluded targets and excluded resolved signs.
Also report the plain convex range of B.

With aligned slots decompose the change in live forecasts into
old votes on changed B and changed votes on new B. Save the intermediate
forecast before scoring and check the squared-error identity for
each row. This is an ordered accounting convention. It does not
uniquely attribute interactions to either change.

### Descriptive decisions

Report RMSE (equal weight per composition and within each composition),
sign counts, negative detection and false alarms by composition and
scale plus overall. Signs with |k| ≤ 0.0001 are unresolved. An unresolved
forecast misses a resolved target. Both tests require zero caps for
the primary basis. Numerical failures stop the study without a verdict.

1. **Benefit of wider coverage.** PASS only if wide response/live/split
   reduces overall RMSE and the 90% subset RMSE by more than 0.0002
   each versus original response/live/split, lowers the overall interval
   RMSE floor by more than 0.0002, loses no more than 0.0002 RMSE on
   any composition, loses no correct signs on any composition and adds
   no false alarms overall. Otherwise **HONEST NULL**. Report forecast
   gains and physical coverage separately even if the joint gate fails.
2. **Additional benefit of settling.** Within wide, PASS only if
   response/live/split beats base/live, static/live, response/direct,
   response/fixed, response/shuffled and the mean (all split), T alone
   and zero by more than 0.0002 RMSE on every composition, preserves at
   least as many total signs as each and both true signs occur. Otherwise
   **HONEST NULL**. No inference from ranking the diagnostic libraries.

Recompute both decisions with the independent fixed-length path and
smaller basis for sensitivity. No p-values, language transfer, spontaneous
assembly, larger benchmark or universal claim. Preserve the local Lean
check, independent reviews, tests in both Python modes, source and input
hashes, all raw observations, timings, peak memory, stops and summary.
Replay all scientific records in reversed case and fit order. One local
CPU worker and one BLAS thread. No cloud, GPU, push or shared edits.
