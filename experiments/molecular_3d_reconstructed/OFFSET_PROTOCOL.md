## Story Emerging from the Data

Our map tended to overestimate how hard it was to bend each molecule.
We will measure resistance at the starting shape, then ask the map
only for the change under a new squeeze. We will check whether this
correction helps and whether a simple tension rule or even holding
the starting resistance fixed works just as well. Reversing the squeeze
separates the size of the starting error from the response to movement.

## Technical Details & Receipts

**M3D-15 · HYPOTHESIS · 17 December 2026.** Local CPU preregistration.
Evidence ceiling **PRELIMINARY / EXPLORATORY**. No new calculations
before this plan. [Prior result](OPPOSED_RESULTS.md) · [locked inputs](offset_inputs.sha256).

### Cases and separation

Keep the [M3D-14 protocol](OPPOSED_PROTOCOL.md) designs. Opposed is
the primary library. Together is a sensitivity check. Each has 25
reference rows in the original order for N₂O, HCN, HNC, OCN⁻ and HCO⁺.
Reuse their raw measurements only. Rebuild reference features, maps
and scales independently and require reference coordinates and scales
identical to the previous run. No test row or nominal measurement
enters any reference fit, slope or neighbor vote for another molecule.

Use FCN, FCO⁺, HCC⁻ and NNH⁺ in this order. At their straight designs
(a,b), measure one starting value of fixed-length bend resistance B₀
per molecule. These are prescribed coordinates, with no assumption
of equilibrium. For the held-out test set use (a+d,b−d) in order
d = −0.15, +0.15, −0.25, +0.25 bohr. The smaller size lies between
the earlier tests. The larger one goes beyond them and stays within
the reference displacement of 0.26. There are 4 related rows per
composition and 8 reversal pairs. Use SHA-256 composition and labeled
pair-distance seals invariant to rotation and reversal. Test and
starting shapes share composition by design. Exclude any composition
overlap with references. Test geometries must be disjoint from all
reference, starting and earlier common and opposed test geometries.
Do not import prior test bends. Never select by outcome or convergence.

### Measurement and prediction

Use the [LP096 instrument](response_force.py), restricted Hartree–Fock,
SCF tolerance 1e−10. Use 6-31+G(d,p) as primary. T is the straight
terminal inward force on each side divided by the corresponding
distance and summed. k is the negative force slope for a sideways
center displacement relative to the ends, preserving center of mass.
Positive k resists bending. B = k−T. All responses in Hartree/bohr².
Use the [cold fixed-length path](tension_paths.py) at 0, ±0.006,
±0.003 bohr for B₀, retaining the fine energy curvature. This is one
scalar per starting structure, obtained by finite differences.
For every new test structure compute only straight observations first.
Record both maps, all predictions, starting measurements and controls
in a clean local commit **before any new test bend**.

Measure test k at ±0.004, ±0.002, retaining the fine slope. Independently
check k with T plus cold fixed-length B. The separate 6-31G sensitivity
condition gets its own single B₀ from k−T using the same small-basis
force and cold energy checks as the targets. Never mix the two starting
measurements. Use the same 6-31G pair stretch inputs at ±0.002 and
±0.001 bohr in both conditions. Require exact repeated force centers,
net force and torque below 1e−6, cold center gap below 1e−7, energy
slope error below 5e−5, curvature and step errors and fixed-length
closure below 1e−4 in atomic units. Stop and preserve failures.

Keep all [M3D-14 arms and insertion rules](opposed_atlas.py) unchanged.
Start seed 20261223 and shuffle seed 20261233. Fit 16-dimensional
unit rows Z with spectral objective ⟨A,ZZᵀ⟩ N²/‖ZᵀZ‖²_F on normalized
reference affinity A, p=1, tolerance 1e−6 and 6,400 steps maximum.
Use reference-only scales and duplicated 19-coordinate channels.
Each starting and stressed input enters separately with fixed reference
coordinates. For q=½, 8 updates over one dimensionless unit adapt
incident links via K′ = cosine I₁(K)/I₀(K) − 2K/25. Verify movement,
fixed anchors, monotone capital, inverse shuffle restoration and matched
total control. Report all stops. Effective vote size stays 10.
This spectral objective organizes measurements. Imposed displacements
supply external work. There is no reciprocal driving of atoms, and
no claim of equivalence to free physical capital.

For the same weights let p(x) be voted reference B. Use x₀ for the
straight unshifted design. For each feature and voting method save

    uncalibrated k = T(x) + p(x)
    calibrated k   = T(x) + B₀ + p(x) − p(x₀)

Only the final addition uses B₀. Pairing to the correct x₀ is known.
Include three diagnostic cyclic rotations of the 4 nominal residuals
B₀−p(x₀) across identities for response/live, deliberately mismatched,
excluded from all gates. Verify the local Lean identities on the
forecast errors. The correction cannot change the signed half-difference
D of B across a reversal pair. It can change the pair mean M.

**Matched simple controls.** Hold B constant at B₀ or use
B₀ + β(T(x)−T(x₀)). From the 5 reference identities in each library
and basis use only their 2 outer displacement slots relative to their
100% designs. Fix β = Σ ΔT ΔB / Σ ΔT² over these 10 reference changes,
without an intercept or test measurements. Require nonzero denominator.
Add each query's own T for total k. Include direct similarity,
fixed links, fixed proportions with matched final strength, shuffled
links, base, static and pair-preserving feature controls, all with
the identical B₀ correction. No alteration of map by calibration.

### Decisions

Score RMSE with equal group weights and equal weights within group.
Report k, change B−B₀, M and D errors, signs, and results by composition
and magnitude. A correct k forecast and a correct B change have the
same numeric error when conditioned on T and B₀. Use |value| ≤ 0.0001
as unresolved. Exclude unresolved truths from sign counts only and
count unresolved predictions as misses for resolved truths. Score
paired direction using D = (B₊−B₋)/2, where + lengthens the first bond.
Report the previously proven MSE decomposition. Each descriptive
gate uses the primary Opposed response/live calibrated prediction,
a strict 0.0002 improvement margin and zero vote caps in that library.
Otherwise return HONEST NULL for that gate.

1. **One-point correction.** PASS if k RMSE beats uncalibrated response/live
   overall and at each magnitude, no composition worsens by more than
   0.0002 and total correct k signs do not decrease.
2. **Predictive value beyond the starting measurement.** PASS if k and
   D RMSE each beat both constant B and the reference tension rule
   overall, without losing total correct k or D signs against either.
3. **Specific benefit from settling.** PASS if k and D RMSE each beat
   calibrated response/direct, response/fixed, response/matched,
   response/shuffled, static/live and base/live overall by the margin,
   without losing total k or D signs against any. The pair-preserving
   arm is exploratory. Gates 2 and 3 also require both true D signs.

Recompute all gates for the independent fixed-length outcome, smaller
basis and Together. No substitution for the primary. No p-values,
novel-composition claim, molecular assembly or language transfer.
One local CPU worker, single BLAS thread, no accelerator or network.
Log raw observations, votes, timing, memory, failures and hashes.
Check locked path-specific sources, exact recomputation, reverse case
and fit order replay, Python with and without optimization, Lean and
independent pre-run and post-run reviews. Larger runs remain held.
