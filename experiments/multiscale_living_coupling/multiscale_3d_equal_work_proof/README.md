# Formal Lean 4 Companion for Experiment MS-6 (`multiscale_3d_equal_work_proof`)

**Evidence Tier:** `PROVEN (Lean 4)` (`8/8` public theorems, `0 sorry`, `0 admit`, `-DwarningAsError=true`, axioms subset of `[propext, Classical.choice, Quot.sound]`).

## Scope & Honest Epistemic Boundary

These eight theorems establish exact conditional analytical laws under their explicitly stated mathematical premises. They **do not** formally verify Python/NumPy simulator code, Float64 roundoff, nonlinear 3D PDE wave accuracy, Kirchhoff conductance assembly, CLR time evolution, or live CPU timing behavior — all of which are evaluated empirically in `experiments/multiscale_living_coupling/multiscale_3d_equal_work_scaling/`.

| # | Public Theorem | Exact Mathematical Scope & Key Premises |
|---|---|---|
| 1 | `thm1_fsal_velocity_verlet_exact` | Exact algebraic invariance of FSAL force reuse across arbitrary iterates `n : ℕ` for any state/force/advance maps without topological mutation |
| 2 | `thm2_moving_window_beats_static_envelope` | Under `T > 0`, `0 < B + δ < U`, `0 < W_ad ≤ T (B + δ)`, and `T U ≤ W_st`: proves `W_ad < W_st` and `W_st / W_ad ≥ U / (B + δ) > 1` |
| 3 | `thm3_equal_work_static_coverage_deficit` | Finite-set pigeonhole deficit: for any `S.card ≤ B < U.card` and per-block dwell `≥ τ > 0` on `U`, proves `(U \ S).card ≥ U.card - B > 0` and unrefined dwell sum `≥ (U.card - B) * τ > 0` |
| 4 | `thm4_packed_soa_persistent_memory_ratio` | Under `c₀, c_d > 0`, `n₂ ≥ 1`: exact rational decomposition of `sparseMemRatio` on `L = 16 n₂` and strict monotonicity in active `L0` count `M` for **fixed** `n₂` and fixed face count `E` |
| 5 | `thm5_cubic_volume_scaling_memory_asymptote` | Under `c₀, c_f ≥ 0`, `c_d > 0`, `c₀ M_max + c_f E₀ > 0`, and localized bounds `M ≤ M_max`, `E ≤ E₀ + 3 n₂³`: proves `sparseMemRatio ≤ localizedMemBound`, strict decrease in `n₂ ≥ 1`, and strict gap above `coarseMemFloor` |
| 6 | `thm6_amortized_speedup_volume_scaling` | Under positive `d, K_ad`, `b₁, c_ad ≥ 0`, positive fixed overhead `(a + c_ad / K_ad) M + b₀ > 0`, and threshold inequality: proves linear-model speedup strictly increases with `n₂` and achieves `≥ γ` |
| 7 | `thm7_packed_face_bucket_momentum_conservation` | Exact discrete momentum conservation (`∑_i F_i = 0`) for any finite directed face bucket `(src, dst : Fin E → Fin N)` and flux vector `Φ` |
| 8 | `thm8_equal_work_pareto_and_foundation_clr_bridge` | For `K > 0`: proves `0 < R_U1 K`, `0 < Real.log (I0 K)`, and `0 < Real.sqrt (Real.log (I0 K))`; under `W_ad ≤ W_st`, `M_ad ≤ M_st`, `F_ad < F_st`, `ε_ad < ε_st`, and nonnegative weights with `w_ε > 0`, proves strict linear-scalarization Pareto dominance |

## Verification

```bash
python3 -B -O experiments/multiscale_living_coupling/multiscale_3d_equal_work_proof/check.py --foundation <path-to-foundation>
python3 -B    experiments/multiscale_living_coupling/multiscale_3d_equal_work_proof/check.py --foundation <path-to-foundation>
```
