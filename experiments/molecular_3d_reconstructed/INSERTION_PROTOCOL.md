## Story Emerging from the Data

The earlier map struggled most with substitutions when we pushed incoming
molecules harder away from crowded directions. We want to know whether
that push already sends a molecule to misleading neighbors on arrival,
or whether adjusting its connections creates the problem later. This is
an open question about an existing failure. We'll hold the map still,
follow each arrival, and compare what the neighbors predict with what
happened along the archived path.

## Technical Details & Receipts

**M3D-08 · HYPOTHESIS · 16 December 2026 · Local preregistration.**
Ceiling **PRELIMINARY / EXPLORATORY**. The endpoint losses, the standard
fixed-edge controls and the concentration of the failure in this family
are exposed in [M3D-07](DIMENSION_RESULTS.md). No fresh confirmation,
general chemistry, convergence or language inference. No new reference
solve, benchmark, chemistry generation or external data. Lock this
[manifest](insertion_inputs.sha256) before inspecting intermediate scores.

### Boundary and observable

Use only the live substitution fold. Read each archived 16D reference
matrix Z unchanged, primary p=1, sensitivity p=½, after at most 6400
steps (inherited seed 20261217). Hold R3 and R6 out together. Reference
order R1, R2, R4, R5. Assert exact split, count, path hashes disjoint,
scale and archived endpoint parity. Use the [M3D-05](TRANSITION_PROTOCOL.md)
unordered channel features and directed signed changes per mass-weighted
path distance without alteration. The primary endpoint is the change in
Cartesian gradient norm, secondary is energy. Each of 19 interior images
per path contributes the increasing-index traversal then the decreasing
one. Index 0 is the first endpoint. No targets, path identity, partner
or other query influence the placement. No cross-path independence,
sampling or p-values. Freeze all 164 references and evaluate all 76
arrivals separately in the same batch. No abstention or tuning.

For each target divide path MSE by the path mean squared half-difference
between the directional targets. Report the mean and directional
components of prediction error and average the two normalized path
losses equally. Include zero-change and direct live-input similarity
controls. Use the same independent continuous vote at effective size 10
throughout. No optimization of the reader against labels.

### Dynamics and frozen controls

Reconstruct C=ZᵀZ, alignment I and γ=2pNI/‖C‖² from the stored points
and the original reference affinity using the original numerical order.
Z was optimized for I × PRᵖ. Insertion coefficient γq=γ q/p, q in
{½,1}. Both start with the same degree-normalized incident links E₀.
At fixed links the query z starts along E Z. The solver descends

    U(z) = −〈E Z,z〉 + γq/(2N) zᵀCz

on the unit sphere. Trace all inner budgets 0…40 by deterministic prefix
replay with the original early stop. These are budgets, not counts of
accepted moves. Check U never increases beyond 1e−12 per row within a
placement. From the budget-40 result at each outer stage t=0…7, evolve

    E ← E + ((z Zᵀ) I₁(E)/I₀(E) − 2E/25)/8.

Record each new placement from scratch, including t=8. Stage 0 is the
fixed-link control after local descent and before adaptation. Only
incident links evolve here. The separate driven molecular K in the
incoming states is inherited unchanged. The update includes maintenance.
Resets and changing links alter U externally. No joint ascent, physical
clock or causal improvement follows from local descent.

At t=8 also read each final link array with the opposite q, without
another update. Average the q contrast on each of the two common arrays
to isolate the terminal placement effect. Average the difference between
arrays at each fixed q to isolate link history. These sum to the final
gap. Compare to scaling initial links to the final row mean alone and
to permuting the final / initial gains across reference columns (one
common permutation, NumPy default_rng seed 20261217), rescaling each
row to its final mean. Check inverse permutation and original readout
restoration. These are diagnostic interventions on the last placement.

### Decision and explanatory accounting

**HYPOTHESIS.** Most of the extra force error is present before link
adaptation. Put G(t) = loss(q=1) − loss(q=½) at budget 40. **PASS** on
the primary reference matrix only if G(8)>1e−10, G(0)−G(8)/2>1e−10,
both paths have G(0)>1e−10 and G(8)>1e−10, and neither trajectory has
capped votes. Otherwise **HONEST NULL**. Report signed G(8)−G(0) even
if it offsets the initial error. Report the first inner budget on
initial links at which the aggregate gap exceeds half the final one
and stays above it through budget 40, or none. The second map, timing,
other controls and energy cannot rescue a null.

Report path-wise vote mass per reference path, total variation across q,
top-reference switches, and average vote-weighted discrepancies in
current geometry (slots 0,4) and electronic descriptors (1,2,3) separately.
Use reference-standardized mean squared distance with the better of the
two channel matchings within each block. These deliberately coarse
proxies are diagnostics. For prediction a under q=1 and b under q=½
attribute the signed change in squared error at target y by summing

    (w₁ⱼ − w½ⱼ) labelⱼ (a + b − 2y)

over each reference path, normalizing as above. Zero change is the fixed
label origin. Changing the origin redistributes contributions. Report
the largest final increase per query path with top neighbors, earliest
row on ties, and keep all rows. This accounting does not remove a donor.
The [vote identity](lean/Readout.lean), [loss bound](lean/Settling.lean)
and [pair split](lean/NativeAtlas.lean) are **PROVEN (Lean 4)** under
their stated premises. Signed differences and the two-factor split are
**ALGEBRAIC IDENTITY**. Numerical conformance is tested separately.

### Custody

One local CPU worker, one BLAS thread. Lock source and inputs in Git,
check the study paths are clean, preserve deterministic raw trajectories,
forecasts and controls with a hashed environment lock and resource log.
Stop on nonfinite data, split drift, stationary live links, endpoint drift
or failed accounting. Compare archived direct, standard fixed, native
and crossed forecasts, final states, motion and votes exactly. Recompute
the summary from raw data and replay in reversed q order in optimized
Python. Record independent reviews and all nulls. Any failure is retained.
