# Lean 4 Failure Obstructions & Success-Design Laws (`multiscale_3d_failure_success_proof`)

**Tier:** `PROVEN (Lean 4)` (`10/10` public theorems, `0 sorry`, `-DwarningAsError=true`, strictly `[propext, Classical.choice, Quot.sound]`).

**Epistemic Boundary:** Every theorem below proves an exact analytical obstruction or sufficient design law under its explicitly stated mathematical hypotheses (single-mode harmonic Verlet, explicit `L1`/`L0` block predicates, 1D unwrapped slope crossing, two-phase differential inequalities, local nearest-neighbor graph updates, and refined-block counting). Full nonlinear 3D PDE rollouts, wrapped-phase octree eligibility, `L2` split/merge dynamics, empirical onset-time ordering, and the empirical mapping from rewiring density `p` to refined block count `m(p)` are verified separately via preregistered numerical experiments (`MS-5`).

| # | Theorem | Analytical Scope & Role |
|---:|---|---|
| 1 | `verlet_unnormalized_energy_drift_obstruction` | **Failure 1 (Harmonic Mechanism for `MS-4B` Gate 1):** Exact shadow-Hamiltonian invariance + arbitrarily large 1-step absolute drift for any fixed `(h, ω, ε)` |
| 2 | `verlet_relative_energy_bound_and_success_step_law` | **Success 1 (Design Law for `MS-5` Gate 1):** Uniform all-time harmonic relative bound `h²ω²/(4 - h²ω²)` and sufficient step-size law |
| 3 | `sparse_adaptation_silence_under_pinned_quiet_bulk` | **Failure 2 (Predicate Mechanism for `MS-4B` `P2-2`):** Exact `canSplitL1`/`canMergeL0` exclusion under pinned `L0` + quiet `L1`, plus independent per-bond elastic energy gradient ceiling |
| 4 | `dynamic_remeshing_activation_and_merge_energy_dissipation` | **Success 2 (Design Law for `MS-5` Gate 2):** 1D unwrapped discrete-slope pigeonhole crossing + exact momentum conservation and within-block variance KE dissipation on mean-velocity merge |
| 5 | `clr_finite_horizon_impossibility_and_fast_plasticity_collapse` | **Failure 3 (Analytical Mechanism for `MS-4` & `MS-4B` G4A):** Finite-horizon impossibility under bounded rate + `log I₀(K) ≤ K²/4` directly from `Foundation.Bessel` + double-rate exponential stiffness collapse under fast `η_K` |
| 6 | `admissible_living_plasticity_goldilocks_window` | **Success 3 (Design Law for `MS-5` Gate 3):** Sufficient (non-maximal) two-sided interval `(η_min, η_max)` guaranteeing `K(τ_u) > K_pin` and `K(T) > K_tgt` under stated two-phase differential inequalities |
| 7 | `matched_local_gauge_discrete_lightcone_indistinguishability` | **Failure 4 (Analytical Mechanism for `MS-4B` Guardrails #7/#9):** Exact sub-light-cone indistinguishability for all `m ≤ D` steps of any local nearest-neighbor update |
| 8 | `causal_return_distance_separates_cohomology_horizon` | **Success 4 (Design Law for `MS-5` Gate 4):** Additive `D`-layer pure-gauge return field vs flat `H¹` Wilson sheet (`2D < L`; exclude `δ₀ ∈ 2πℤ` for `U(1)` phase nontriviality), exact agreement on symmetric ring ball of radius `D - 1`, and earliest *possible* causal influence bound (`≥ D` steps; actual PDE onset ordering tested empirically) |
| 9 | `nonlocal_rewiring_compression_lower_bound` | **Failure 5 (Accounting Law for Gate 4B):** Exact active-DOF identity, strict monotonicity, and compression cap inversion in terms of refined `L0` block count `m` (`p → m(p)` measured empirically) |
| 10 | `foundation_clr_survival_wall_and_ms5_bridge` | **Foundation Bridge:** Direct `clrDrift` equality, strict `log I₀(K) < K²/4`, survival wall `4/r`, and explicit Module 92 `kirchhoffSeriesConductance` definition unfolding |

## Verification

```bash
python3 -B -O experiments/multiscale_living_coupling/multiscale_3d_failure_success_proof/check.py --foundation <path-to-foundation>
python3 -B    experiments/multiscale_living_coupling/multiscale_3d_failure_success_proof/check.py --foundation <path-to-foundation>
```
