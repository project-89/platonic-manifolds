# Lean 4 Formal Companion — Experiment `R-J19` (`LivingShortcutUncloakingBridge.lean`)

**Evidence tier:** `PROVEN (Lean 4)` (`10/10` public declarations, `0 sorry`, `-DwarningAsError=true`, standard axioms `[propext, Classical.choice, Quot.sound]` only).

**Pinned upstream Foundation commit:** `e62d4f1b58e6bcb5eed017b36a42bb85d20dd6e8` (unifying `JointCoherenceAscent`, `SettledLattice`, `MaxwellOrganogenesisAndScaleLaws`, and Rung-2 Module 92 `AdaptiveMetaOscillatorCoarseGrainingAndScaleHandoff`).

## Declarations & Honest Scope

| # | Theorem | What Is Deductively Proven | Empirical Counterpart in `R-J19` |
|---|---|---|---|
| 1 | `clr_joint_ascent_arbitrary_bond_graph` | Time-rescaled `JointCoherenceAscent` (`d𝒞/dt ≥ 0`, zero work) on any finite `BondGraph n m` with `η_θ > 0, η_K ≥ 0, r > 0, k_e > 0` | Gate 1 RK2 monotone free-capital ascent on both 2D+Weyl and scrambled graphs |
| 2 | `obtuse_clr_strict_exponential_decay` | Obtuse mismatch (`cos φ ≤ 0`) forces `K(t) ≤ K(0) exp(-(2 η_K / r) t)` | Gate 2A & Gate 3 cross-bond pruning |
| 3 | `universal_clr_decay_rate_floor` | Universal lower bound `K(0) exp(-η_K (1/2 + 2/r) t) ≤ K(t)` for arbitrary `φ(t)` via `0 < R₀(K) < K / 2` | Opposite-world merger timescale floor |
| 4 | `collective_two_domain_self_pruning_survival_theorem` | Conservative `O(1)` sufficient condition `d_eff < (η_K / η_θ)(φ(0) - π/2)/(r K(0))` (`0.2521` at canonical parameters) for the coupled 2-domain mean-field ODE guaranteeing `π/2 < φ(t) ≤ φ(0)` and exponential decay of `K(t)` on `[0, T]` | Mean-field survival benchmark (finite-size 2D/scrambled realizations exceeding this conservative bound are measured in Gates 2 & 3) |
| 5 | `collective_two_domain_opposite_world_merger_theorem` | Conservative `O(η_K / η_θ)` sufficient merger condition (`d_eff > 5.464` at canonical parameters) guaranteeing `∃ t₁ ∈ [0, t_*]` with `φ(t₁) < φ_crit` while `K(t₁) ≥ K(0)/2` (does not prove subsequent healing) | Analytic upper bracket; empirical mergers inside `(0.252, 5.464)` are measured in Gates 2 & 3 |
| 6 | `living_O1_vs_frozen_inv_L2_tolerance_separation` | `d_living / α_frozen(L) ≥ (2 d_living / u²) L²` (`Ω(L²)`) for all `L ≥ 1` | Gate 2A empirical living-vs-frozen crossing-degree tolerance ratio across `L = 32, 64, 128` |
| 7 | `subcritical_decoy_healing_at_r5` | `cos(9/20) > 4/5` via `Real.cos_bound`, giving unique positive equilibrium and strictly positive healing drift below `K*` for `|Δφ| ≤ 0.45 rad` | Gate 2B pre-weakened `0.45 rad` decoy healing |
| 8 | `spectral_cleavage_rayleigh_upper_bound` | Exact two-block Rayleigh quotient identity and Courant-Fischer `λ₂ ≤ (2 / M) ∑_{cross} w_e ≤ 2 d_cross ε` | Gate 3 label-free scrambled-graph Fiedler cleavage |
| 9 | `noise_model_snr_and_clipped_seam_saturation` | Exact algebraic SNR quotients for equal coarse readout (`O(1)` vs `O(1/L)`) and multiplicative per-bond noise (`O(L)` vs `O(1)`), plus exact Kirchhoff `O(1/L)` drop saturation under positive additive-noise clipping `k_floor > 0` | Gate 4B Monte Carlo three-regime noise phase map |
| 10 | `foundation_module92_maxwell_and_ascent_bridge_rj19` | Direct joint invocation of Foundation Module 92 + `MaxwellOrganogenesisAndScaleLaws` + `JointCoherenceAscent` | Structural spine |

## Re-Verification Command

```bash
python3 -B -O experiments/geometry_of_number/living_shortcut_uncloaking_bridge_proof/check.py \
  --foundation <path-to-foundation-at-e62d4f1b>
```
