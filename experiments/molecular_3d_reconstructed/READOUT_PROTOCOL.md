# M3D-04 · Can a continuous vote recover useful direction?

**HYPOTHESIS · Local preregistration · 15 December 2026**

**PRELIMINARY / EXPLORATORY.** We have seen the six LP096 paths and
[M3D-03 outcomes](NATIVE_RESULTS.md). The [readout audit](native_readout_audit.py)
found that changing the approach to a geometry changed the ten-neighbor
weights for only 12 of 120 pairs. The other 108 are a previously identified
subset. This test asks whether retaining continuous similarity differences
reduces physical prediction error. The old verdict stands. This is an
exposed development panel with no tuning, fresh confirmation, statistical
independence claims or inferential p-values.

## What stays fixed

Use the [sealed inputs](readout_inputs.sha256), including the M3D-03 raw
file from d93acf694c207cc7ce7ebab23caea5158a0f7def and vote audit from
b11217b62b26e993870d2a8c0e346d074543caf3. Read all 240 traversal rows
separately at 120 interior points. They overlap within paths. Hold out
each of the five whole families below, including both substitutions
together.

| Fold | Whole paths excluded from the reference set | Seed inherited from M3D-03 |
|---|---|---:|
| Hydrogen exchange | R1 | 20261215 |
| Malonaldehyde | R2 | 20261216 |
| Substitution | R3 and R6 | 20261217 |
| Cycloaddition | R4 | 20261218 |
| Amide surrogate | R5 | 20261219 |

Use the archived live and query-swap coordinates verbatim. For other
similarities, replay the locked solver with all settings unchanged.
Require exact primary and swap coordinates, scales, recorded trajectories
of capital and original votes on every arm. Abort on failed checks or
nonfinite data. No update, continuation, change of seed, new training,
new path, language input or evaluation-label feedback. Preserve the
[query-only correction](NATIVE_AMENDMENT.md). Fold order, reference
order and both directions remain sealed. During verification reverse
arm order. One CPU worker and one BLAS thread.

**Dynamics and limits.** The [prior protocol](NATIVE_PROTOCOL.md)
defines the full dynamics and units. K follows the externally driven
CLR law K′ = c I₁(K)/I₀(K) − K/3 with τ = 500 and an external 0.02
seed above threshold. The direction of traversal is hidden. The fixed
16D reference solve maximizes spectral capital ⟨A,ZZᵀ⟩√PR for up to
200 steps. The held-out query changes its incident edges over eight
updates. We read these finite-time states exactly as obtained. No
additional physical work or dynamics occurs at the readout. No
assumption of joint free-capital ascent, reciprocal feedback or actual
time calibration. Only the first path reached the original minimum-basin
criterion. The six paths use investigator-selected atom pairs.

## One replacement rule

For each similarity row s (cosines in the atlas or raw direct affinities)
apply normalized exponential weights to all reference rows

    wᵢ(β) = exp(β(sᵢ−max s)) / Σⱼ exp(β(sⱼ−max s))
    N_eff = 1 / Σᵢ wᵢ²,       prediction = Σᵢ wᵢ yᵢ.

Choose β ≥ 0 **for each query separately from its similarities alone** to
give N_eff = 10. This matches the weight concentration of ten equal votes,
not the number of statistically independent observations. Original cutoff
ties can increase the hard vote's N_eff. Record both. N_eff decreases
with β for nonconstant rows because log N_eff = 2 log Z(β) − log Z(2β)
has derivative 2(Eβ[s] − E2β[s]) ≤ 0. Double an upper bracket starting
at 1 up to 2³⁰, then use 60 bisection steps. If still above 10 at the
cap, use the capped weights and flag the row. Keep it in the scores.
Otherwise require N_eff within 10⁻⁸. Any cap on the primary prevents
a positive decision. No search across rules or bandwidths. Check
normalization, row isolation and reference permutation invariance.
Predictions are bounded by training outcomes. Test targets, partner
queries and pair means are absent from the readout.

The hard vote is the saved fractional ten-neighbor estimator. Keep both
rules for all 33 original method/readout combinations, including the
live, endpoint-frozen, uniform, reset, snapshot, mean, query exchange,
prefix-shuffled and previous-c states. Retain direct and fixed-query
versions and the original two alternative clocks. Use a zero forecast
as a secondary diagnostic for regression towards zero. No alternative
can replace the primary method after scoring.

## Paired loss and decisions

The target stays the signed one-step secant (E[i+d]−E[i])/|s[i+d]−s[i]|
for d = +1 and −1 (Hartree per bohr √u). Let m and h denote pair mean
and half-difference. [The paired loss proof](lean/NativeAtlas.lean)
splits mean squared error into (m_pred−m_y)² + (h_pred−h_y)². For
each path divide by its original oracle floor mean(h_y²). Average
paths within family, then the five families equally. Skill = 1 minus
normalized error. Keep all comparisons unrounded.

For the primary live atlas at τ = 500, report hard minus continuous
loss (positive favors continuous). Report contributions of mean and
directional errors, each also split into the 108 unchanged hard votes
and the other 12. Use the original audit's exact zero total variation
mask. Mask contributions by setting excluded terms to zero before
averaging with the original denominators. The two parts sum to the
full contrast. Report prediction gaps above 10⁻¹² in target units,
weight total variation, and the label-range bound on prediction gaps
from [Readout.lean](lean/Readout.lean). Movement alone earns no credit.

1. **Primary readout decision.** Require lower total error overall and
   in at least four families, lower aggregate directional error, and
   lower total and directional error contributions on the 108. Also
   require zero capped primary rows. Every required improvement must
   exceed 10⁻¹⁰ in normalized loss. Otherwise return HONEST NULL.
2. **Stronger physical transfer decision.** Require the primary pass,
   positive continuous skill overall and in at least four families,
   and superiority over each of the ten original required controls
   with the same continuous rule, both hard and continuous previous-c
   direct readouts and the zero predictor. Use the same 10⁻¹⁰ strict
   margin. No positive transfer if any gated continuous arm hits the
   cap. Otherwise return HONEST NULL. This would still be exploratory.

Preserve exact scores, row predictions, primary weights, rowwise
concentrations, locks and resource receipts. Check all raw rows against
the prior split and recompute the summary, then replay and independently
audit. No broad benchmark, new chemistry or language run.
