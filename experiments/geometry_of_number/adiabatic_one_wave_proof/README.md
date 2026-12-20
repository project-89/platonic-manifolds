# Experiment R-X17 Formal Proof Packet (`PROVEN (Lean 4)`)

Machine-checked Lean 4 formalization supporting **Experiment R-X17 (The Adiabatic One-Wave Bridge)**, pinned to Foundation `18f6765b378fb3f6eda61cf53f9e10a4984bac7b` (`Lean v4.31.0-rc1`, `0 sorry`, standard axioms `[propext, Classical.choice, Quot.sound]` only), extending the core One-Wave Bridge theorems verified in [OneWaveBridge.lean](../one_wave_bridge_proof/OneWaveBridge.lean).

## Verified Declarations (`AdiabaticOneWave.lean`)

1. `conformal_cauchy_curvature_exact_and_bound` — Exact first and second derivatives of the open-line Cauchy-Lorentz edge alignment `c(σ, d) = (σ² - d²) / (σ² + d²)`, exact zero-residual curvature `c''(σ, 0) = -4 / σ²`, and global bound `|c''(σ, d)| ≤ 4 / σ²`.
2. `conformal_edge_source_curvature` — Exact source-vertex second derivative `-(4 K / σ²) e^{λ}` at zero residual for the `Aff+(ℝ)` edge potential, formalizing the `e^{λ}` stiffness scaling across larger prime multipliers (`×7` vs `×5`).
3. `rk2_midpoint_stability_iff` — Exact scalar explicit midpoint RK2 stability interval `|1 - z + z²/2| < 1 ↔ z < 2` (`z > 0`) and instability `1 < rk2Amp z` for `z > 2`.
4. `premature_window_clr_starvation` — Whenever a Gaussian reach envelope satisfies `0 ≤ env < 4/r`, Foundation CLR gives `clrDrift η r (env * c) K < 0` for all `K > 0` and all `c ≤ 1` (including `c = 1`), proving premature long-range spring starvation when CLR activates before `env = 1`.
5. `post_window_clr_dichotomy` — At `env = 1`, pairs with `c ≤ c_max < 4/r` strictly starve for all `K > 0`, whereas pairs with `clrCostSlope r K < c` strictly amplify.
6. `waveProp_transpose_and_group` — Skew-symmetric matrix exponential orthogonality and additive group law.
7. `phase_drift_warped_line_identity` — Pairwise wave alignment on a warped open line `x_i = a (n_i + δ_i)` coupled to a faithful compact crystal `Q_i = exp(n_i A) q₀` via `Ω = a⁻¹ A` reduces identically to `⟨q₀, exp((δ_j - δ_i) A) q₀⟩`.
8. `clr_spring_dissipation_nonneg` — Nonnegative pointwise Foundation CLR dissipation `(c - Φ'_r(K)) * K' ≥ 0` for `K > 0`.
9. `adiabatic_autonomous_ascent` — Conditional continuous-time `MonotoneOn F_tot (Set.Icc T_auto T_end)` on the post-schedule autonomous zero-work window under the stated chain-rule derivative decomposition.
10. `sign_test_holm_rank1_bounds_n24_vs_n12` — Exact `Nat.choose` conservative rank-1 (first-step multiplier `m`, no-ties) null Holm sign-test tail bounds (not statistical power under an alternative distribution; later Holm ranks carry smaller multipliers `< m`): under `n = 24` Holm-4, `21/24` wins clears `0.001`, `20/24` clears `0.01`, and `19/24` clears `0.05` at rank 1; under `n = 12` Holm-6, `11/12` exceeds `0.01` and `12/12` exceeds `0.001` at rank 1.

## Re-Verification (`-B` and `-B -O`)

```bash
python3 -B experiments/geometry_of_number/adiabatic_one_wave_proof/check.py --foundation /path/to/foundation
python3 -B -O experiments/geometry_of_number/adiabatic_one_wave_proof/check.py --foundation /path/to/foundation
```
