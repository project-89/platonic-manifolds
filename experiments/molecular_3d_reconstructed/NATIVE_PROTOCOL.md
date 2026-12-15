# M3D-03 · Does a finite-rate coupling trace transfer between reaction paths?

**HYPOTHESIS · 15 December 2026 · preregistration before new scores**

**PRELIMINARY / EXPLORATORY** is the ceiling. The LP096 study, hydrogen
saddle and earlier order-of-magnitude results are known. Use all six
archived paths once for development. No reserved confirmation set, tuning,
replacement, family-level independence assumption or p-values. This is
the first instrument in the [native atlas program](NATIVE_ATLAS.md).

## Independent outcome and split

For each interior image i of each path, observe it once from each end.
Predict the next signed electronic energy increment per distance

    y(i,d) = (E[i+d] − E[i]) / |s[i+d] − s[i]|,  d ∈ {+1,−1}.

E is the archived total Born–Oppenheimer energy (Hartree), s is the
reported mass-weighted coordinate (bohr √u). This is a one-step secant
on the existing grid. It varies with step size. No energy, derivative,
saddle, index, coordinate s, path length, direction flag, name or label
enters the similarity. Only past spacings drive integration. Next-step
energies are independent of the diagnostic K integration, yet computed
along the same selected paths. Reverse histories retrace the same data.
This is a direction-sensitive interpolation task on supplied traversals,
not an independent molecular dynamics forecast.

Use 25, 23, 21, 21, 21, 21 images respectively for hydrogen exchange,
malonaldehyde, symmetric substitution, cycloaddition, amide TS1 and
asymmetric substitution channel A. Exclude just endpoints as queries
(no shared two-sided target). All **120 pairs, 240 directional rows**
are scored. Hold out R1, R2, {R3,R6}, R4 and R5 as five whole folds,
including both directions, all coordinates and all history. The two
substitutions always travel together. Ordered folds use seeds 20261215
through 20261219, shared across methods. No reference folds borrow
target energies from the query family. Inputs include two chemistry
channels chosen by the original investigators. Access to those channels
limits transfer to preselected reactions. No local element solver,
language, fingerprints, connectivity fingerprint or supplied channel
name determines neighbors.

## Driven law and state

For each channel use the archived r (bohr), dimensionless overlap
alignment c, Wiberg index and equilibrium K*. Start with K* at the
appropriate endpoint. Evolve forward and backward independently as in
LP096, with η=1, coordination 6, R(K)=I₁(K)/I₀(K) and

    dK/dt = c(t) R(K) − K/3,    Δt = τ |Δs|.

Use linear c over each interval and 80 RK4 substeps. Preserve the source
seed floor 0.02 above c=2/3 because K=0 is invariant. Primary τ=500.
Repeat the live arm at 20 and 100 as sensitivities. Verify primary
forward K to 10⁻⁹ and forward/reverse integrated absolute differences
to 10⁻⁸ against the archived traces and areas. Abort on failed parity.
K is a diagnostic. The clock and seed are externally imposed. On positive
smooth intervals F=cK−U(K), U′(K)=K/(3R(K)), gives
dF/dt=R(K)(c−U′(K))²+K dc/dt. The drive term has no fixed sign. The seed
is a separate intervention. No assertion of joint monotonicity, physical
time calibration, thermal work balance, or feedback onto nuclei.

## Reference atlas before readout

Each state consists of its two unordered channel rows with the four
current fields above plus one extra scalar per channel. Use the following
preregistered variants, all with identical splits and query budget.

- **live** uses the finite-rate K. **tau20** and **tau100** change only τ.
- **snapshot** supplies constant zero memory. **reset** uses K* at the
  current image. **frozen** holds K* from the starting endpoint, retaining
  knowledge of that endpoint. **uniform** holds K=3 for both channels
  as a fixed high-coupling control. A constant extra coordinate vanishes
  in distances, so uniform must reproduce snapshot exactly.
- **mean** replaces both live values by their mean. **swap** exchanges
  the two live K values without moving the current channel fields.
  Undoing the swap must recover the original. Neither method uses the
  other traversal. **shuffle** reintegrates at τ=500 after permuting
  only the interior c rows of each already observed prefix. Keep the two
  channels together and endpoints and spacings fixed. Use NumPy default_rng
  with [20261215, reaction number, direction index (0 forward), prefix
  length]. No future donor. **previous** carries the previous c, a
  simple direction-bearing measurement.
- For each variant check one direct predictor using the same features
  and one static query-edge control using the same reference solve.
  The primary uses live edges. Report all arms without optimization.

Scale each field by its pooled population SD over reference rows and
channels only (unit scale below 10⁻¹²). Define D as the smaller mean
squared standardized difference across ten entries under the two possible
channel matchings. Use (1+D)⁻¹ as the dense affinity. No orientation
label, hand alignment or path-specific fitted parameter. Remove reference
self-edges, normalize symmetrically by reference degrees. Normalize query
edges by query-to-reference degree and reference degrees. Keep the
direct affinity for the direct estimator.

Fit the existing ZeroNN unit-sphere spectral capital
C = ⟨A, ZZᵀ⟩ PR(ZZᵀ)^(1/2) at width 16, seed as above, 200 accepted
steps maximum, uncentered, tolerance 10⁻⁶. Record monotonicity, stop,
gradient, participation and capital. Score references at their settled
Z. Insert each independent held-out query against that fixed bath with
the standard online solver. Compare initial edges with eight Euler
updates over one dimensionless unit, recomputing c from inserted query
cosines and applying dK/dt=cR(K)−2K/25 as in M2D-01. Here 25 is a
fixed coordination parameter inherited from M2D-01 on a dense graph.
This second scale is an estimator. No equality of its objective with
molecular free capital is assumed. Log edge motion. No held-out row
updates another. Reuse no mutable state across arms. Repeat in reverse
arm order at verification.

Use the mean training outcome among ten closest references by cosine
(or raw affinity for direct). Fractional weight at a cutoff tie within
10⁻¹². Equal row weights in training. Abort on missing, nonfinite,
invalid or stationary live-query calculations. Score the two queries
independently. Never use the paired reverse query to form a prediction.

## Primary decision

For each path r take MSE over its own rows. Divide by the average
((y+−y−)/2)² over its pairs, the [proved](lean/NativeAtlas.lean)
optimal collapsed-input MSE with oracle access to pair means. Require a
positive denominator. Average normalized losses within family and then
equally across the five families. Report **skill = 1 − this mean**,
per-path and per-family results, mean and contrast error components,
and fraction of pairs with distinct live inputs. The pair means are
available only to the evaluation. Zero skill matches the oracle floor.
A static predictor may do worse. No rounding for decisions.

**PASS** for this narrow transfer pilot requires positive live skill,
positive live skill in at least four families, and strictly higher
aggregate live skill than snapshot, reset, frozen, uniform, mean, swap,
shuffle and previous using the same atlas, plus both direct and
fixed-query controls on the same live input. Otherwise **HONEST NULL**.
Report useful distinctions even on failure. Additional clocks cannot
rescue the gate. No claim about chemistry follows from direction recovery
alone. No expansion or downstream language run on these results.

## Inputs and custody

[Manifest](native_inputs.sha256) includes unmodified LP096 results and
sidecar from Foundation commit 76e72d8a6d0d240e688a1642cf198a71c2f2f4cf,
`experiments/lattice_physics/results/exp_lp096_results.json`.
The source reuses T2 calculated at 0a9167e814c3577f2082e5734222973612ae669d,
archived at b9887db7b5a35c330b7b4bb7f9135468d58c9a56. All six IRC records
match. The R4 literature comparison changed outside the paths. Only R1
is marked connected to minimum basins, the other five are local segments.
Preserve path-scoped clean Git locks on shared main, full input hashes,
unrounded physical states, folds, predictions, diagnostics, compute,
independent reviews and deterministic replay. No writing to another track.
