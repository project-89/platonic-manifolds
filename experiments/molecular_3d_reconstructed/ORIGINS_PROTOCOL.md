## Story Emerging from the Data

We want to know what draws a substitution toward particular examples
and whether those examples tell us how the molecule will respond. The
previous test found misleading neighbors and a surprising improvement
when we shuffled the changes in connection strength. That leaves open
whether the connections carry useful information or just change the
size of the forecast. We'll separate the sources of motion in the map,
remove specific kinds of input, and test the forecasts at equal size.

## Technical Details & Receipts

**M3D-09 · HYPOTHESIS · 16 December 2026.** Local instrument and
retrospective diagnostic. Ceiling **PRELIMINARY / EXPLORATORY**. Prior
endpoints and one gain shuffle are exposed in [M3D-08](INSERTION_RESULTS.md).
No tuning, significance test, new chemical trajectory, reference solve,
new language comparison, benchmark or publication. [Inputs](origins_inputs.sha256)
locked before scoring. Keep the 16D p=1 anchors fixed, q=½ primary
(the previously less damaging placement), q=1 descriptive. Use p=½
as a sensitivity map for mechanics and shuffle checks only.

### What can move?

Use all 76 arrivals in the same substitution fold. R3 and R6 remain
out together. R1/R2/R4/R5 supply 164 reference rows. Check row IDs,
feature hashes and disjointness, anchor and endpoint parity, recorded
labels, reference-only scaling and slots from [M3D-05](TRANSITION_PROTOCOL.md).
The atlas sees only prefix features. The retained molecular K was
driven by electronic alignment along an archived path. Here its values
are inputs. Only an arriving point and its incident links evolve. This
tests the predictive consequences of existing dynamics. The archived
gradient norms came from the same electronic solver as the paths and
are independent of atlas fitting. No force vectors drive insertion.

**ALGEBRAIC IDENTITY.** Let Z be the anchors, C=ZᵀZ, a=E Z the pull,
b=γq/N the local crowding coefficient with γq as in M3D-08. At unit
position x the descent field for U=−a·x+b xCxᵀ/2 is the tangent
projection of a−b xC. Placement starts at a/‖a‖. Tangential attraction
there is zero. Split each accepted or repeated transition x→y into
signed contributions to the drop in U

    a·(y−x)   and   −b ((x+y) C)·(y−x)/2.

The first sums to a nonpositive number by initialization. Verify the
split per step, cumulative link growth (cosine × I₁/I₀ divided by 8),
maintenance (−E/100), and that the inner moves plus reset jumps give
the final displacement. Tolerance 1e−10. Report mean per-placement
work, chord lengths, and the final norms of cumulative growth and
maintenance projected through Z. Norms need not add. These are
dimensionless. A change in links or a reset changes the boundary
conditions. No common monotone energy across resets is presumed.

Compare losses at the start and end of each placement, before and after
each restart, and in an attraction-only control q=0 that still updates
links 8 times. Its unit point stays at the normalized pull for each
placement. Include direct, fixed initial links, scale-only final links
and zero change. Preserve native per-row concentration 10. The [pair
split](lean/NativeAtlas.lean), [vote change](lean/Readout.lean) and
[loss bound](lean/Settling.lean) are **PROVEN (Lean 4)** for the
stated premises. Local descent alone cannot certify a better vote.

### What builds the initial pull?

For the primary map trace all 64 subsets of 6 disjoint blocks on the
query-to-reference comparison only. In bit order starting at bit 0 use
current geometry (0,4), current electronics (1,2,3), incoming geometric
changes (5,6,7), path spacing (8), previous electronic observations
(9,10), and carried K (11). Omitted slots contribute zero distance.
Use the better of the 2 whole-channel assignments for each subset, the
original denominator 24, original training scales and full reference
degrees. Recompute raw affinity and query degree for every mask.
The empty mask therefore retains the reference degree prior. Run
identical fresh placements and adaptations for every subset and both q.

Compute exact Shapley differences over orders of the 6 blocks for
initial pull vectors, direct, fixed and live endpoint losses. Report
the mean norm of the vector contribution, and benefit as the decline
in normalized loss. Require signed sums recover full minus empty
(reverse sign for benefits) to 1e−10. These are conditional on the
archived atlas, correlated inputs and the masking convention. They
do not identify independent chemical causes. For every individual
slot and every whole block, also remove it and rescale the new
initial links to the unmasked row mean before fresh insertion, keeping
the original scalar strength on purpose. Report mean shift of the
initial pull, final vote total variation and omission loss minus
full loss. No feature selection. A masked field may still be represented
by correlated fields or by the reference map.

### Do the specific links help after matching forecast size?

**HYPOTHESIS.** At the primary map and rule the native pattern of
adaptation helps forecast the next change in force magnitude beyond
frozen links and randomized assignments of gains at equal output size.

For each map and q, permute archived E₈/E₀ across reference columns,
using one common permutation for all queries per seed, rematch each
row's E₈ mean, and repeat only the terminal placement. Reproduce seed
20261217 separately, excluded from the new panel. Use 32 consecutive
NumPy default_rng seeds 20261218…20261249. Check the inverse permutation
and untouched original readout. This tests the assignment of gains at
the endpoint, leaving the earlier history in the gains themselves.

For each path and outcome, rescale each alternative's vector of 38
forecasts by RMS(native)/RMS(alternative) before computing the
matched comparison. This diagnostic uses forecast values only and is
unavailable prospectively on isolated queries. Retain all unscaled
scores. Do not rescale zero. With equal prediction norm, lower squared
loss is exactly greater signed agreement with targets. Keep M3D-08
path floors, approach signs, equal path weights and secondary energy.
These are scalar secants. Agreement is across cases and carries no
Cartesian force direction.

**PASS** only if on each path separately native force loss beats
matched fixed-link loss by >1e−10 and beats at least 24 of the 32
matched shuffles by >1e−10, with no capped votes for the primary
comparison. Otherwise **HONEST NULL**. This is a consistency criterion,
not a p-value. No other contrast rescues it. Report the median of
paired family losses, path medians and win counts. Also report whether
the unscaled native forecasts beat zero. Independent physical transfer
and language alignment remain open in either case.

### Custody

Single local CPU worker and BLAS thread, no GPU. Lock clean study sources,
SHA-256 input manifest and parent receipts. Fail on split or endpoint
drift, failed identities, nonfinite values, zero RMS for a matched arm
or stalled live links. Retain all trials. Rebuild scores from raw rows,
reverse traversal of conditions for bit-exact replay, run synthetic tests
in both Python modes and preserve independent pre/post reviews. Archive
the physics inventory and a prospective comparison separately. No
further measurement authorized by that design.
