## Story Emerging from the Data

We want to predict how a new molecule bends without averaging away
the pressure it already carries. The map will keep the molecule's own
tension and borrow only the remaining resistance from its neighbors.
We'll compare the same neighbors with and without that change, and
check whether settling actually chooses better neighbors than direct
comparison. We'll also bend the molecules while keeping bond lengths
fixed to check the physical explanation.

## Technical Details & Receipts

**M3D-12 · HYPOTHESIS · 16 December 2026.** Local CPU preregistration.
Evidence ceiling **PRELIMINARY / EXPLORATORY**. The
[M3D-11 result](RESPONSE_RESULTS.md) motivated this test. Its 25
structures become the sole references. No results on the new structures
were calculated before this plan. [Pinned inputs](tension_inputs.sha256).

### Fresh transfer

Keep the original reference order, all 5 length scales of CO₂, N₂O,
HCN, HNC and FHF⁻. Use four new compositions in this order. Position
nuclei on the x axis at −a, 0, b in bohr, multiplying both lengths
by each of 0.90, 0.96, 1 and 1.08 in order. These are chosen test
coordinates. Equilibrium and thermodynamic stability are open.

| ID | Ordered atomic numbers | Charge | a | b |
|---|---|---:|---:|---:|
| N3 | 7 7 7 | −1 | 2.23 | 2.23 |
| OCN | 8 6 7 | −1 | 2.32 | 2.22 |
| NO2 | 8 7 8 | +1 | 2.18 | 2.18 |
| HCO | 1 6 8 | +1 | 2.07 | 2.10 |

The first three systems have 22 electrons, HCO⁺ has 14. The references
include both counts. All new species are ions. Split by elemental
composition, even ignoring charge, and check SHA-256 disjointness of
unordered compositions and labeled distance sets invariant under
rotation, translation and terminal reversal. All share a linear scaffold.
The sample is 4 groups with correlated geometries. No new structure
ever votes for another. No names, scale indices, group identifiers,
future coordinates or withheld responses as features. No molecule
selection by convergence, sign or predictive error. Preserve failures.

### Separate tension and resistance

Use the same [LP096 instrument](response_force.py) with restricted
closed-shell Hartree–Fock, SCF tolerance 1e−10 and the existing
[observation checks](response_observations.py). Keep the previous
6-31G distance, charge sum, electronic alignment, bond index, current
generalized forces and axial probes as the low-cost input block.
For each unordered pair, obtain signed axial stiffness at ±0.001
after checking ±0.002. Use permutation-invariant min, median, max
for each quantity. This deliberately loses the association between
different quantities at a specific pair.

Use **6-31+G(d,p) for all primary tensions and outcomes**, given the
previous sign reversals. Supply each method with the same clean
center forces. For left and right ends at distances a and b define
T = F_left,x/a − F_right,x/b. Let k be the negative slope of the
generalized force under a unit sideways displacement of the middle
atom relative to the ends, preserving center of mass. Compute k
in Hartree/bohr² by centered forces at ±0.002 bohr. Positive k
resists the bend. Define B = k−T. The [local chain rule](RESPONSE_DIAGNOSTIC.md)
identifies B with curvature at fixed adjacent lengths for a smooth
translation-invariant energy. That identification requires an empirical
check at finite steps.

Reuse the 15 sealed larger-basis reference records at 0.92, 0.96
and 1. Complete the other 10 at the same ±0.002 step with an extra
±0.004 check. For every fresh structure generate only input data and
a larger-basis straight center first. **Write all primary forecasts,
weights and bounds independent of test targets before generating the
first fresh transverse label.** Test molecules cannot affect reference
scales or votes for other molecules. Recompute the center on measurement
and require exact agreement with the input solve. Use both signs at
0.004 and 0.002 and the identical start density from that center.
Verify net force and torque below 1e−6, energy slope error below 5e−5
and curvature checks and change under step halving below 1e−4 in
atomic units. Require center-of-mass and orthogonality errors below
1e−12. Preserve SCF data, nuclear and remaining electronic forces.

**Direct check of B.** For all fresh rows calculate cold energies at
0, ±0.006 and ±0.003 bohr with the same larger basis. Keep both
adjacent lengths fixed by moving the end x coordinates to −√(a²−q²)
and √(b²−q²) while raising the center by q. Remove the common translation.
Demand center energies within 1e−7 Hartree and both the change on
halving and the difference of the fine energy curvature from k−T
below 1e−4 Hartree/bohr². Stop and preserve the failure if numerical
checks fail. Score the alternate labels T plus this directly measured
B separately. This path probes the same bending coordinate.

**Other diagnostics.** Repeat k on the fresh rows in 6-31G with the
original 2-step force and cold-energy checks. Use the original references
at this level. Recompute T and the map at this level without changing
the split, and record sign changes. Additionally test a distinct
longitudinal mode by translating the center along x relative to the ends
at ±0.002 and ±0.001 bohr. Use the 6-31G static reader only for this
mode, excluding axial measurements because they could span this mode.
Check all 41 centers and apply identical force checks. Predict this
second scalar by direct, fixed, live and shuffled votes and compare
with the reference mean and zero. No subtraction of T in this mode.
Neither diagnostic replaces the primary.

### Dynamics and forecasts

Construct a 19-coordinate representation. To the previous 15 base
features append three axial stiffnesses (response), three present
overlap values (static), or three zeros (base). Append T in all
three. Also fit the original 18-coordinate response vector without
that last coordinate (original) to isolate the neighborhood effect.
The local T remains available at readout in all arms. Same probes,
reference-only scales, duplicated channels and mean square distance
affinity 1/(1+d²) throughout. Static controls consume fewer physical
measurements. Use [the M3D-11 solver](response_atlas.py) with one
25-row map per arm and basis condition, identical starts 20261223,
permutation seed 20261233, effective vote size **10** unchanged.
No tuning of the concentration on new signs.

Use 16-dimensional unit rows Z, normalized reference affinity A,
spectral capital ⟨A,ZZᵀ⟩ N²/‖ZᵀZ‖²_F, p=1, tolerance 1e−6 and a
6,400-step ceiling. Record monotonicity and all stops. With references
fixed, use q=½, 8 adaptive insertion updates per query over one
dimensionless unit, K′ = cosine I₁(K)/I₀(K) − 2K/25. Verify nonzero
movement, fixed anchors, and matched shuffled incident strengths
with inverse restoration. Direct similarity and fixed insertion are
controls. The imposed physical displacements supply external work.
The atlas optimizes a dimensionless alignment and spread objective.
No causal feedback on the electronic or nuclear motion is assumed.

For each set of weights w freeze both predictions before measurement.

    raw   = Σ wᵢ kᵢ
    split = T_query + Σ wᵢ Bᵢ

The shift equals the difference of local and voted tension. Check
this identity and the [local Lean bounds](lean/Tension.lean) numerically.
Intersect the convex range with the Cauchy bound μ ± σ√(N/n_eff−1)
on k and B, translating B by local tension. Record targets outside
the resulting interval and signs ruled out. This necessary condition
alone cannot show a target is reachable.

### Decisions

Report group RMSE and the square root of equally weighted group MSE
in Hartree/bohr². Report prediction size and twice the mean product
with the target. Use a deadband |k| ≤ 0.0001 for unresolved signs.
Count a predicted unresolved sign as a miss on a resolved target.
Report both signs, misses, false alarms and unresolved cases. Compare
all pairs at identical positions. Require zero primary caps for
either PASS. Each verdict is descriptive.

1. **Transfer of the split.** PASS only if response/live/split beats
   response/live/raw by more than 0.0002 RMSE on each group, improves
   total correct signs without reducing correct signs in any group,
   and detects more negatives without more false alarms overall.
2. **Added value from settling.** PASS only if response/live/split
   beats base/live, static/live, response/direct, response/fixed,
   response/shuffled and reference mean (all using the split), plus
   zero and local T alone, by more than 0.0002 RMSE on every group.
   Require at least as many total correct signs as each comparator
   and both true signs observed.

Otherwise record **HONEST NULL** for the respective claim. No
replacement with a different seed, mode, basis or reader. The two
questions can have different answers. No inference about language,
new reaction paths, spontaneous chemistry or universal coupling.

### Custody

Lock clean study sources and [dependencies](tension_inputs.sha256),
save all raw measurements, map states, blind predictions, controls,
scores, timing, memory, errors and hashes. One local CPU worker and
one BLAS thread. Recompute summaries from raw records and votes.
Replay scientific receipts with reversed fit and case execution order.
Check both Python modes and the local Lean file. Require independent
pre-run and post-run review. No accelerator, network publishing,
shared edits or major run.
