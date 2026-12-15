# M3D-07 · Does using more directions improve molecular forecasts?

**HYPOTHESIS · Local preregistration · 15 December 2026**

**PRELIMINARY / EXPLORATORY.** The [6400-step result](SETTLING_RESULTS.md)
had median participation ratio (PR) 2.93 at width 16. That value measures
concentration. It cannot count the independent chemical coordinates.
We have seen the original outcomes on all six paths. No new measurement
of these interventions precedes this plan.

## Paired comparisons

Run exactly one two-by-two comparison. Width D is 16 or 32 and the
reference capital exponent p is ½ or 1. The baseline is D=16, p=½.
Use 6400 as the upper limit with the same native stopping conditions.
Do not select a setting by its accuracy or extend a stalled fit.
Preserve the [M3D-05](TRANSITION_PROTOCOL.md) data, all 12 arms, three
readouts, zero predictor, five family splits, both approach directions
and seeds 20261215 through 20261219. The [input manifest](dimension_inputs.sha256)
pins the prior methods, archive, solver and baseline. Require exact
reproduction of all original M3D-06 endpoint folds before changing D or p.

1. **Primary** double the reward exponent at width 16. This changes the
   incentive to spread weight while holding available width fixed.
2. **Width control** double available width at p=½. Does extra room alone
   change how the atlas is used?
3. **Interaction diagnostic** repeat both contrasts at the other setting.
   Report the difference of the two exponent effects. No secondary cell
   can replace the primary decision.

The original seeded Gaussian N×16 block is shared by all four runs in
each fold. For 32D append the next N×16 Gaussian block from the same
generator *before* normalizing each row. The first 16 components keep
their relative orientation, with new mass in the extra axes. This pairs
the starts without confining the solver to the old subspace. The width
contrast includes the effect of redistributing that initial mass. One
initialization per fold, no claims of seed independence or significance.

## Dynamics, accounting and controls

The LP096 diagnostic K follows the driven CLR law K′ = c I₁(K)/I₀(K) − K/3.
The molecular traces at clock 500 and the 0.02 external seed are sealed
inputs. No additional nuclear motion or physical work is simulated.
Only the reference solve and its induced insertion field vary. Reference
rows Z have unit norm. On the same normalized training affinity A maximize

    I = ⟨A, ZZᵀ⟩,   PR = N² / ‖ZᵀZ‖²_F,   C_p = I PR^p.

Use the existing ZeroNN backtracking ascent with tolerance 10⁻⁶, no
centering and the original row order. Reject illegal capital trajectories.
Record stops and final relative gradients. Compare I and both common
scores C_½ and C_1 on every live solution. Raw objectives with different
exponents cannot be compared as a single score. These dimensionless
objectives describe the estimator. They are distinct from free molecular
capital under external drive.

Keep held-out insertion (40 steps per call), eight query CLR updates
K′ = cosine I₁(K)/I₀(K) − 2K/25 over one dimensionless unit, and the
same exponential vote with effective count ten. Held-out outcomes never
enter solving, insertion, scales or votes. Direct estimates must match
the baseline across all settings. Reuse a reference solve within a fold
only for exactly identical kernels. In particular clamp and swap use live
anchors, and uniform must reproduce last. Check both identities.

**Insertion control.** The reference objective affects insertion through
γ = 2p N I / ‖ZᵀZ‖²_F. For each live solution also insert queries using
the other exponent q, scaling γ by q/p on the same anchors with the
same covariance and alignment. Repeat the entire eight-update trajectory
from its original edges. Save the predictions and vote weights. This
crossed readout separates changing the query coefficient from changing
the reference solve. Fixing q still permits the fitted covariance and I
to change. Crossed scores are diagnostic only.

## Spectral measurements

For each live fold report the spectrum of ZᵀZ and of the scatter matrix
after subtracting the training centroid. Report PR = (Σλ)²/Σλ² and
the minimum number of modes for 95% of the trace for both. A vanishing
centered trace has dimension zero by convention. Record the uncentered
leading share and fraction of total squared norm in the centroid.
Centering only measures variation within the reference set. Do not
recenter the atlas before predicting. [Lean](lean/Dimension.lean)
bounds PR from a single large share and supplies a family of spectra
with many occupied residual directions.

**ALGEBRAIC IDENTITY.** For symmetric A with positive part A₊,
C_½/(N ‖A₊‖_F) = ⟨A,ZZᵀ⟩/(‖A₊‖_F ‖ZZᵀ‖_F) ≤ 1 by positivity and
Cauchy–Schwarz. Report this ratio, PR of A₊ and the fraction of positive
squared eigenvalue mass in its leading 16 and 32 modes. The positive
part is a trace-relaxed comparison. It need not satisfy the unit diagonal
or width constraint. Eigenspectra are computed on training data only
and never fed to the dynamics. Report medians over the five live fits,
raw fold values and within-fold changes. A pooled correlation across
shared paths and interventions would be misleading.

## Decision and limits

Apply the [original scorer](transition_summary.py) at every standard
setting, including all older-history and transfer gates. Primary target
is signed change in total force magnitude per mass-weighted distance.
Energy change per distance is secondary. Keep paired mean and directional
errors, division by each path's shared-answer oracle floor, then equal
averaging within family and between families. The two substitutions stay
together. Use all 120 pairs, including overlapping windows. Score crossed
live forecasts with identical denominators.

**Primary spread and forecast decision.** At 16D compare p=1 with p=½.
Require (i) higher median uncentered PR, (ii) lower equal-family force
loss both with native insertion and with insertion fixed at q=½, (iii)
higher PR and lower losses on both comparisons in the **same** four or
more families, and (iv) no capped votes for either standard setting or
its fixed-q comparison. All differences must strictly exceed 10⁻¹⁰.
Otherwise HONEST NULL. This is a paired numerical test of the intervention
at the specified budget. It cannot establish that PR causes the change.
Report the same quantities for secondary contrasts at common q=½ and
for energy without awarding another primary pass. A positive intervention
comparison cannot replace the physical controls or establish transfer.

Use one local CPU worker with a single BLAS thread. Require clean study
paths, hash bindings, finite complete rows, split isolation, approved
pre-score review, exact summary recomputation, reverse-arm replay and
independent post-run review. Preserve all inputs, forecasts, live states,
solver diagnostics, costs and failed runs. No new chemistry, language
evaluation, external compute or publication.
