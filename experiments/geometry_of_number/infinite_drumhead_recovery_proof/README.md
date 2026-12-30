# Formal Lean 4 Companion — Experiment R-J17 (`InfiniteDrumheadRecovery.lean`)

**Evidence Tier:** `PROVEN (Lean 4)` (`10/10` declarations, `0 sorry`, `-DwarningAsError=true`, standard axioms `[propext, Classical.choice, Quot.sound]` only on `Foundation` `e62d4f1b58e6bcb5eed017b36a42bb85d20dd6e8`).

Directly imports both `Foundation.Rung2.AdaptiveMetaOscillatorCoarseGrainingAndScaleHandoff` (Module 92) and `Foundation.Rung0.MaxwellOrganogenesisAndScaleLaws`, proving:

1. `rigid_block_arithmetic_washout_bound` — `O(1/b)` washout of linear block averaging even at `K_seam = 0`.
2. `kirchhoff_schur_vs_frozen_washout_and_log_time_emergence` — exact double dissociation: `O(1/b)` washout for any frozen seam vs. uniform `>= 1/2` Kirchhoff–Schur emergence for living `CliffordCLR` (`U(1)` & `SU(2)`) in logarithmic time `T >= (1/γ_sub) ln(K_0 b / K_*)`.
3. `gauge_curvature_plaquette_invariance_and_pure_gauge_unwinding` — exact unwrapped `U(1)` plaquette holonomy invariance, `O(1/b)` pure-gauge ramp unwinding, and unwrapped `>= |A_0|/2` frustration lower bound on alternating flux seams (`|A_0| <= pi/2` avoids `2pi` wraparound on `S^1`; 2D coupled severing is verified numerically in Gate 2).
4. `dirichlet_variational_schur_monotonicity_2d` — 2D/general-graph Dirichlet variational Schur conductance monotonicity and exact zero conductance across a severed cut.
5. `recursive_kirchhoff_tree_logarithmic_recovery_bound` — arbitrary-depth inductive binary Kirchhoff tree exactness (`treeG t = (treeFineR t)⁻¹`), strict `zoomActiveNodes M 2 L < treeLeaves M 2 L` for all `M >= 1, L >= 4`, and concrete `N = 1,048,576` (`48` active, `> 21,845×`) witness.
6. `feshbach_schur_exact_resolvent_identity_and_ab_gauge_reciprocity` — unified `P ⊕ Q` Feshbach–Schur block inverse identity, explicit zero static `P × P` sensitivity & exact Schur-complement difference, and Aharonov–Bohm open-chain compressed `P`-port reciprocity `‖G_P i j‖ = ‖G_P j i‖` and `|‖G_P i j‖ - ‖G_P j i‖| = 0`.
7. `screened_1d_laplacian_nonlocal_decay_law` — exact discrete screened 1D Helmholtz/Laplacian exponential fundamental solutions with mean-field screening length `ξ_MF(α) = 1 / arccosh(1 / (1 - α))` for `g_p = 2 α K_*`, `g_s = (1 - α) K_*`.
8. `parallel_bypass_conductance_ceiling` — exact `G_s / (G_s + G_p)` parallel nonlocal bypass ceiling bridging local recovery continuously to the `R-J16` expander compression wall.
9. `module92_and_maxwell_scale_bridge_rj17` — direct joint bridge to Module 92 and `MaxwellOrganogenesisAndScaleLaws`.
10. `metriplectic_jm_component_laws_rj17` — component `J+M` norm/energy conservation, `CLR` dissipation nonnegativity, and `r_c = 4` threshold.

## Verification Command

```bash
python3 -B experiments/geometry_of_number/infinite_drumhead_recovery_proof/check.py \
  --foundation /path/to/foundation
```
