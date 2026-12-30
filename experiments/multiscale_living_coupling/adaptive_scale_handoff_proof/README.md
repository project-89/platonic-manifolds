# Lean 4 Companion — Experiment MS-1 (`adaptive_scale_handoff`)

Machine-checked mathematical foundations for **Experiment MS-1** (*Bidirectional Living Adaptive Scale-Coupling, Kirchhoff Harmonic Lifting, Coordinate-Blind Intrinsic Organogenesis & the Locality-to-Expander Self-Diagnostic Horizon*), directly importing `Foundation` Module 92 (`AdaptiveMetaOscillatorCoarseGrainingAndScaleHandoff.lean`) and Rung-0 Maxwell scale-stepping (`MaxwellOrganogenesisAndScaleLaws.lean`) on `Foundation` HEAD `e62d4f1b58e6bcb5eed017b36a42bb85d20dd6e8`.

- **Evidence Tier:** **`PROVEN (Lean 4)`** under stated mathematical premises (`0 sorry`, `-DwarningAsError=true`, standard Lean axioms `[propext, Classical.choice, Quot.sound]` only).
- **Files:** [`AdaptiveScaleHandoff.lean`](AdaptiveScaleHandoff.lean) · [`check.py`](check.py) · [`receipt.json`](receipt.json).

## Verified Declarations (`10` Main Theorems + `2` Wrap Helpers)
1. `kirchhoff_harmonic_lift_unique_minimizer_and_rigid_seam_excess` — Exact Pythagorean harmonic lift identity, unique uniform Kirchhoff minimizer `δ_j = Δ / b`, and exact rigid-seam shock excess `((b - 1) / b) * (K / 2) * Δ² > 0`.
2. `xy_cosine_kirchhoff_lift_strictly_beats_rigid_seam` — Nonlinear XY cosine energy strictly satisfies `b * (1 - cos(Δ / b)) < 1 - cos Δ` for all `b ≥ 2` and `0 < |Δ| ≤ π / 2`.
3. `topological_winding_conservation_and_escape_threshold` — Exact discrete `U(1)` plaquette winding conservation under `|d_{s,j}| < π / b` and exact `-1` winding slip at `π + ε`.
4. `bidirectional_merge_variance_and_zero_shock_limit` — Exact internal energy defect `1 - R_S²`, unit-rotor merge MSE `2(1 - R_S)`, and `R_S = 1 → ∀ i ∈ S, u_i = U_S` zero-shock re-condensation limit.
5. `coordinate_blind_clr_permutation_equivariance_and_scramble_collapse` — Exact permutation equivariance of total energy, intrinsic block resultant `R_{σ(A)} = R_A`, and interface alignment under any `σ ∈ Perm(Fin N)`, paired with an interleaved 2-domain counterexample where `R_coord = 0` while `R_intrinsic = 1`.
6. `living_clr_adversarial_crosslink_purification` — Unique positive equilibrium for coherent intra-domain bonds (`c_in * rEff > 4`) and exponential self-severing for frustrated adversarial cross-links (`c_out * rEff < 4`) via `Foundation` Module 92.
7. `small_world_rewiring_coherence_horizon_and_self_diagnostic` — Exact `R_S = 1 - p`, `1 - R_S² = 2p - p² ≥ p`, and guaranteed alarm `p > ε_split → 1 - R_S > ε_split` (zero silent invalid coarse-graining).
8. `adaptive_hysteresis_zero_chatter_dwell_time` — Minimum dwell time `(ε_split - ε_merge) / L_D > 0` for `L_D`-Lipschitz dispersion signals under hysteresis `ε_merge < ε_split`.
9. `kirchhoff_and_living_basin_shadowing_bridge_ms1` — Direct Module 92 bridge uniting Kirchhoff conductance, intensive 3-term `CliffordCLR` drift fidelity, and basin-retaining shadowing.
10. `metriplectic_and_maxwell_scale_bridge_ms1` — Component `J + M` orthogonality, `r_c = 4` threshold, and direct `MaxwellOrganogenesisAndScaleLaws` coarse-scale reduction and 4-tier timescale hierarchy bridge.

## Replay
```bash
PYTHONDONTWRITEBYTECODE=1 python3 -B check.py --foundation /path/to/foundation
```
