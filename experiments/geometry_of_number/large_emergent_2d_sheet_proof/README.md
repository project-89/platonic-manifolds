# Formal Lean 4 Companion — Experiment `R-J18` (`LargeEmergent2DSheet.lean`)

- **Evidence Tier:** `PROVEN (Lean 4)` (`10` kernel-checked public declarations, `0 sorry`, `-DwarningAsError=true`, axioms strictly `⊆ [propext, Classical.choice, Quot.sound]`).
- **Upstream Pin:** `Foundation` commit `e62d4f1b58e6bcb5eed017b36a42bb85d20dd6e8` (importing BOTH Rung-2 Module 92 `AdaptiveMetaOscillatorCoarseGrainingAndScaleHandoff` and Rung-0 `MaxwellOrganogenesisAndScaleLaws`).

## Declarations

1. `clr_r5_supercritical_bulk_and_pi_flux_gap` — Supercritical bulk equilibrium existence-uniqueness at `r_eff = 5`, plus strict bounds `cos(π/4) = √2/2 < 4/5` and `cos(13/20) < 4/5`.
2. `unbroken_pi_flux_plaquette_to_subcritical_clr_decay` — Unbroken deductive chain from any unwrapped frustrated plaquette (`|d_i| ≤ π`, `13/5 ≤ |circulation|`, covering every simulated seam plaquette with `2 A_0 ≥ 2.96`) to instantaneously negative `Foundation.CLR` drift `clrDrift η 5 (cos d_i) k < 0` on at least one edge (sustained full-seam severing is measured numerically in Gates 2–4).
3. `exact_curl_free_pure_gauge_zero_circulation` — Exact zero plaquette curl and zero-mismatch phase lift for any discrete gradient gauge `A = d χ`.
4. `square_2d_conductance_conformal_scale_invariance` — Exact `K* < G_hom^(2D)(b) ≤ 2 K*` scale invariance for all `b ≥ 2` vs `O(1/b)` 1D span conductance.
5. `spanning_seam_2d_schur_vs_rigid_gain_and_log_time` — Exact 2D spanning-seam Schur-to-Rigid drop ratio `(b - 1) / (1 + (b - 2)(K_s/K*))` for `K_s ∈ (0, K*)` (identical in absolute and relative units), composed with Module 92's logarithmic-time living decoupling bound under constant subcritical alignment `c`.
6. `noise_unit_equivalence_2d_vs_1d_collapse` — Exact 2D fixed-absolute noise boundedness `σ_abs / G_hom^(2D)(b) < σ_abs / K*` vs 1D linear blowup `(b - 1)(σ_abs / K*)`.
7. `conformal_2d_slit_dipole_linear_gain` — Algebraic quotient and monotonicity identity for the continuum 2D slit-dipole ansatz definitions `dG_schur := (π/4)(ℓ/L)² K*` and `dG_rigid := (ℓ/L²) K*` (discrete lattice scaling is measured numerically in Gate 4A).
8. `double_dissociation_ranking_inversion` — Scalar ranking-inversion lemma under hypotheses `G_d0 < G_hom` and `G_fT < G_dT` (physical evolution achieving `G_fT < G_dT` is measured numerically in Gates 2 & 3A).
9. `planar_2d_weyl_screening_and_inv_L2_alpha_bound` — Scalar mean-field identities `c = 1/(1-α)` and `cosh(μ) = 1/(1-α)` under `g_s = (1-α)K*`, `g_p = 2αK*`, plus the exact non-asymptotic bound `0 < 1 - 1 / cosh(u / L) ≤ u² / (2 L²)`.
10. `foundation_module92_and_maxwell_bridge_rj18` — Direct joint bridge invoking Module 92 and `MaxwellOrganogenesisAndScaleLaws`.

## Verification Command

```bash
python3 -B experiments/geometry_of_number/large_emergent_2d_sheet_proof/check.py \
  --foundation <path-to-foundation-at-e62d4f1b>
```
