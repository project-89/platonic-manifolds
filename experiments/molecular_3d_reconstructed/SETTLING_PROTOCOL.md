# M3D-06 · Does a longer reference solve change the molecular result?

**HYPOTHESIS · Local preregistration · 15 December 2026**

**PRELIMINARY / EXPLORATORY.** All 60 [M3D-05](TRANSITION_RESULTS.md)
arm-by-fold fits hit their limit. This is a numerical sensitivity study on
six exposed LP096 paths. It cannot supersede the original decisions or
establish generalization. We have seen 200-step results only. No search
for a favorable checkpoint, tolerance, initialization or metric.

## One intervention

Change only the maximum number of main reference updates in the
[original protocol](TRANSITION_PROTOCOL.md). Use 200, 400, 800, 1600,
3200 and 6400. The 6400 ceiling including any earlier native stop is the
designated endpoint. The 200 run must reproduce the sealed M3D-05 folds
exactly before any longer solver runs. Compare intermediate results as
diagnostics. Execute each ceiling from the original seeds with the
unmodified solver, no restart from coordinates. Verify the complete
capital prefix at every increase. Require unchanged results after a
native early stop. Report actual accepted counts, stop reasons, solver
flags and final relative gradient separately. A repeated stopped state
gives no independent confirmation. Record every arm even if unfinished.

Reuse [sealed](settling_inputs.sha256) M3D-05 molecular states, path
observations, split and ordered rows. R1, R2, R3+R6, R4 and R5 are
held out as whole families, seeds 20261215–20261219. Score both
traversals of every interior point. Keep all 12 arms, three readouts,
the zero-change forecast, continuous concentration 10 and both targets.
Reference fitting and insertion get no outcome values. Only reference
labels enter the vote. Verify direct predictions unaffected throughout.
Keep the live reference bath for clamp and swap. Ensure the constant
uniform control still matches last. Repeat in reverse arm order at replay.

## Dynamics and numerical observables

The prior diagnostic K evolves under the externally driven LP096 CLR law
K′ = c I₁(K)/I₀(K) − K/3 with clock 500 and seed floor 0.02 above
threshold. Here those trajectories are fixed inputs. On the normalized
reference graph A solve for 16D unit rows Z by backtracking ascent of
spectral capital C = ⟨A,ZZᵀ⟩√PR, with PR = N² / ‖ZᵀZ‖²_F. Tolerance
10⁻⁶, p = 0.5, no centering. Verify nondecreasing capital. Optional
attractive warm-up and rejected line-search attempts do not count toward
the cap. Each held-out query sees fixed reference coordinates. Use the
same 40-step insertion limit per call and eight adaptive query-edge
updates K′ = cosine I₁(K)/I₀(K) − 2K/25 over one dimensionless unit.
There is no additional molecular time or external forcing in this
sweep. An ascent of spectral capital need not improve physical forecasts.

- **Solver.** Report convergence counts across all 60 arm/fold fits and
  the five primary live fits. Some arms have identical reference graphs.
  Call the live solver converged only if all five native flags are true.
  Also report how many live final relative gradients are ≤10⁻⁶. A small
  displacement can trigger a native stop with a larger residual. Neither
  measure certifies a global optimum. Report live PR, capital, relative
  capital gain from 200, and gradient distributions across folds.
- **Neighborhood.** For live, compare consecutive budgets and every budget
  with 200. Use cosine similarity between reference rows with self
  excluded, and between held-out final insertions and references. Top-ten
  retention is the sum of the minimum weight on each common row using
  [fractional boundary ties](readout.py). For the actual continuous
  query vote use total variation (TV) = ½ Σ |w_new − w_old|. Pool aligned
  rows, including every fold-specific reference occurrence. Report mean,
  median, p95, minimum and maximum with linear quantiles. Call the final
  interval practically stable only if p95 query TV ≤0.01 and mean top-ten
  retention ≥0.99 on both reference and query rows. These diagnostic
  tolerances allow at most one percent vote mass change at the 95th
  percentile and one percent average neighbor turnover. They are separate
  from solver termination. The [Lean bound](lean/Settling.lean) addresses
  sensitivity of squared error at fixed labels. It does not prove stability.
- **Capability.** Recompute the [M3D-05 scoring and both gates](transition_summary.py)
  from every checkpoint's raw predictions. Force magnitude change per
  mass-weighted distance stays primary, energy change per distance secondary.
  Keep per-path oracle normalization, equal family weighting, paired
  components and the strict 10⁻¹⁰ margin. Report final versus initial
  live loss and changes against the one-interval reset. A favorable
  intermediate cannot rescue the endpoint. For each target and gate,
  report any checkpoint verdict change and the endpoint decision.
  If a gate remains null, longer settling has not rescued that claim
  through the tested ceiling. No inference about later steps or other
  systems. No p-values on overlapping directional observations.

## Custody and tests

One CPU worker, single threaded BLAS, no GPU or external datasets.
Lock study files on clean paths and verify input hashes before scoring.
Fail on split drift, malformed or nonfinite data, parity failures or
moving direct predictions. Preserve raw predictions, live anchors,
insertions, query weights, capital histories, diagnostics, costs and
hashes. Check synthetic prefix, stop, vote and neighborhood cases,
independent review before and after, exact summary recomputation and
byte-identical reverse-order replay excluding measured resources. No
changes to M3D-05, the solver library, the 2D track or shared documents.
