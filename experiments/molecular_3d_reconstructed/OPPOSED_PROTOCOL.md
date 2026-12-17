## Story Emerging from the Data

The map predicted bending more accurately when its examples spanned
a wider range of bond lengths. Can it also tell where a squeeze occurs?
We will keep every individual bond length in the reference collection
and change how the lengths are paired. We will reverse the squeeze on
each test molecule and check whether the map follows the change after
accounting for the tension we can already measure.

## Technical Details & Receipts

**M3D-14 · HYPOTHESIS · 17 December 2026.** Local CPU preregistration.
Evidence ceiling **PRELIMINARY / EXPLORATORY**. Follow-up to the
[wide reference result](SPREAD_RESULTS.md). [Pinned inputs](opposed_inputs.sha256).
No new physical measurements before this commit.

### Design

Use 5 distinct reference identities with unlike ends (4 compositions,
since HCN and HNC share a formula). Equal and opposite shifts of
like ends would give duplicate structures under reversal. Use the
following imposed linear designs in bohr, with ordered atomic numbers
and charge. The center is at zero and ends are at −a and b on x.

| Role | ID | Z | Charge | a | b |
|---|---|---|---:|---:|---:|
| Reference | N2O | 7 7 8 | 0 | 2.13 | 2.24 |
| Reference | HCN | 1 6 7 | 0 | 2.01 | 2.19 |
| Reference | HNC | 1 7 6 | 0 | 1.88 | 2.21 |
| Reference | OCN | 8 6 7 | −1 | 2.32 | 2.22 |
| Reference | HCO | 1 6 8 | +1 | 2.07 | 2.10 |
| Test | FCN | 9 6 7 | 0 | 2.40 | 2.19 |
| Test | FCO | 9 6 8 | +1 | 2.40 | 2.12 |
| Test | HCC | 1 6 6 | −1 | 2.02 | 2.35 |
| Test | NNH | 7 7 1 | +1 | 2.10 | 1.95 |

For each reference keep the shared 92%, 100%, 108% scales of (a,b),
then 2 slots in order d = −0.26, +0.26 bohr. **Together** uses
(a+d,b+d). **Opposed** uses (a+d,b−d). This preserves each adjacent
bond's entire length distribution, its mean, and the number of rows
per identity. It changes the joint distribution, including end-to-end
distance. Only the opposed slots have constant a+b across the pair.
Reuse 13 matching archive rows, calculate the 2 missing 92% rows and
20 displaced rows. Each map sees 25 reference rows. No selection by
charge response, solver result or forecast error.

For each test identity in table order use (a+d,b−d) at d = −0.10,
+0.10, −0.20, +0.20 bohr. Positive d lengthens the first bond.
The 16 cases form 8 matched pairs within 4 correlated composition
groups. These **geometries** are new. These identities occurred in
M3D-13, which moved both bonds together. No old test outcomes enter
the study. Check SHA-256 composition and labeled pair distance seals
under rotation and reversal, disjoint from each reference library,
and geometry disjoint from all earlier common-scale cases. Do not
supply names, group, slot, d, future coordinates or hidden labels to
the map. Each test row enters alone with immutable reference anchors.

### Physical and mathematical observations

Use the [M3D-13 instrument](SPREAD_PROTOCOL.md), units, checks and
budgets. The LP096 restricted Hartree–Fock calculations use SCF tolerance
1e−10. Use 6-31G axial force slopes at ±0.002 and ±0.001 bohr for inputs.
Primary 6-31+G(d,p) measured tension T is the sum of each terminal force
toward the center divided by the corresponding distance. With center
of mass fixed, the negative slope of force for sideways displacement
of the center relative to both ends defines k. Use ±0.004 and ±0.002
bohr for new rows and retain the fine slope. Positive k opposes bending.
The fixed-length resistance B = k−T. Verify all fresh targets by cold
fixed-length energy curvature at 0, ±0.006 and ±0.003 bohr. Repeat as
a sensitivity check with 6-31G for T and k, including cold center and
energy probes. Require identical center records on repeat force solves,
net force and torque below 1e−6, energy slope error below 5e−5, cold
center disagreement below 1e−7, step and curvature discrepancies and
fixed-length closure below 1e−4 in atomic units. Stop and retain any
failure. No equilibrium or laboratory stability assumptions.

Seal and commit all forecasts and weights **before any fresh test
bend**. Forecast k as local T plus weighted reference B. For each
pair define M = (B₊+B₋)/2, D = (B₊−B₋)/2. D measures which end's
lengthening makes the molecule resist bending more at fixed lengths.
Estimate D from the forecasts after subtracting each known T. Only
the evaluation pairs test rows. A reader unable to distinguish ends
can predict zero D even while k changes from T alone. Record M and D
errors, compare to zero D and to reversing the two predicted B values,
and verify mean squared k error equals the sum of the M and D mean
squared errors. Lock the narrow local Lean identities before execution.
Report total k and D signs, group and displacement RMSE, with units
Hartree/bohr². Treat |value| ≤ 0.0001 as unresolved. Ignore unresolved
truths for signs only, count unresolved predictions as misses on resolved
truths. Save the M3D-13 concentration bounds and error floor for k.

### Map and controls

Keep the [M3D-13](spread_atlas.py) response, base and static feature
arms. The primary 19 coordinates sort each pair measurement separately,
including axial stiffness, with T appended. One diagnostic preserves
which measurements belong to the same pair by ordering all fields
by increasing pair distance (then charge sum, then the measured tuple
to break ties). It uses the same scalar observations and dimensionality.
No diagnostic can rescue the primary verdict.

Use reference-only scales, duplicated channels, affinity 1/(1+d²),
16-dimensional unit rows Z, spectral objective ⟨A,ZZᵀ⟩ N²/‖ZᵀZ‖²_F,
normalized affinity A, p=1, tolerance 1e−6 and at most 6,400 steps.
Fix starts 20261223, shuffle 20261233. For q=½ and 8 equal steps over
one dimensionless time unit update incident K by
K′ = cosine I₁(K)/I₀(K) − 2K/25. Check monotonic reference capital,
moving links, fixed anchors, inverse restoration after shuffling and
report all stops. Compare direct similarity, fixed insertion, shuffled
incident links, and initial links uniformly rescaled per query to match
the final adaptive total. Keep effective vote size 10 without retuning.
Save whole k, uniform mean B plus T, T alone and zero controls. The map
reorganizes information from externally imposed physical probes. Its
dimensionless objective does not establish free physical capital ascent.
There is no feedback on the nuclei.

### Descriptive gates

Use equal group weights, equal weights within each group, a strict
0.0002 RMSE improvement margin and zero caps across primary-basis fits.
Each claim receives PASS only under all its conditions, otherwise
HONEST NULL. Numeric or custody failure stops the run without a verdict.

1. **Joint coverage.** Opposed response/live/split must beat Together
   response/live/split on overall k RMSE and overall D RMSE, and beat
   zero D on D RMSE. Require no composition's k RMSE worse by more than
   0.0002, no loss of total correct k or D signs versus Together, and
   both signs of true D represented.
2. **Added value of settling.** Within Opposed, response/live/split
   must beat response/direct, response/fixed, response/matched,
   response/shuffled, base/live, static/live, mean B (all split),
   T alone and zero on overall k and D RMSE, with at least equal total
   correct signs on both quantities versus each. Require both signs
   of true D. Separately report whether the response/live/split
   prediction of D beats zero D in each library.

Repeat scoring with T plus independent fixed-length B and the smaller
basis. Preserve the primary verdicts. No significance or population
claim, chemical assembly or language transfer. Run one local CPU worker,
one BLAS thread, no network, GPU, publishing or broad benchmark. Log
physical solves, fits, omissions, memory and time, clean path-specific
source and input hashes, all scientific records and failures. Recompute
from raw observations and votes, replay in reversed case and fit order,
check both Python modes and local Lean and obtain independent pre-run
and post-run reviews.
