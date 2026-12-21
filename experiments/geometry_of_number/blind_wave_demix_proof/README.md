# Experiment R-J1 Panel 1 Formal Proof Packet (`PROVEN (Lean 4)`)

Machine-checked Lean 4 formalization supporting **Experiment R-J1 Panel 1 (Zero-Clamp Adiabatic Bridge & Variational `env`-Gated Blind Cross-Place De-Mixing)**, pinned to Foundation `18f6765b378fb3f6eda61cf53f9e10a4984bac7b` (`Lean v4.31.0-rc1`, `13` public declarations, `0 sorry`, standard axioms `[propext, Classical.choice, Quot.sound]` only).

## Verified Declarations (`BlindWaveDemix.lean`)

1. `gated_clr_zero_premature_starvation` — Under variational `env`-gated Foundation CLR (`gatedClrDrift η env r c K := env * clrDrift η r c K`), distant pairs (`env = 0`) experience zero drift (`0` premature starvation), while aligned pairs (`clrCostSlope r K < c`) strictly amplify for every `env > 0` (even `0 < env < 4 / r`).
2. `gated_clr_dichotomy_any_pos_env` — At any `env > 0`, unaligned/rival pairs (`c ≤ c_max < 4 / r`) strictly starve (`< 0`) while aligned pairs (`clrCostSlope r K < c`) strictly amplify (`> 0`).
3. `gated_clr_dissipation_nonneg` — Nonnegative pointwise variational dissipation `env * (c - clrCostSlope r K) * gatedClrDrift ≥ 0` for `env ≥ 0, K > 0`.
4. `waveProp_transpose_and_group` — Orthogonality and additive group law of `exp(t • Ω)` on `so(D)`.
5. `mirror_wave_exact_equivariance` — Exact `Ω ↦ -Ω` pairwise wave-alignment equivariance between a faithful crystal `Q_k = exp(n_k • A) q₀` and its mirror twin `Q'_k = exp((S - n_k) • A) q₀` for any skew-symmetric `Ω` commuting with `A`.
6. `symmetric_mirror_zero_deriv_at_origin` — Exact zero first derivative at `s = 0` for any symmetric mirror sum `s ↦ f s + f (-s)` (continuous Lie-algebra analog of `antisym_inv_vanish`).
7. `galois_affine_bijective_fixed_point_free_z30` — Decidable proof that `n ↦ (7 n + 1) mod 30` on `Fin 30` is bijective and fixed-point-free.
8. `galois_affine_involution_fpf_z30` — Decidable proof that `n ↦ (11 n + 5) mod 30` on `Fin 30` is a bijective, fixed-point-free involution (`f (f n) = n`), partitioning `Z_30` into 15 disjoint 2-cycles for rival-invariant held splits.
9. `galois_affine_bijective_fixed_point_free_z42` — Decidable proof that `n ↦ (5 n + 1) mod 42` on `Fin 42` is bijective and fixed-point-free.
10. `galois_wave_exact_lock` — Exact pairwise crystal lock `⟨Q'_j, exp((x_j - x_i) Ω_m) Q'_i⟩ = ‖q₀‖²` for affine Galois twins `Q'_k = exp((m n_k + b) • A) q₀` under `Ω_m = (m / a) • A`.
11. `tier1_gap_exact_branch_separation` — Whenever winning-branch scores lie in `[hi, top]` and rival-branch scores lie in `[bot, lo]` with both within-branch spreads strictly below `hi - lo`, every cross-branch gap strictly exceeds every within-branch gap.
12. `zero_clamp_gated_autonomous_ascent` — Conditional continuous-time `MonotoneOn F_tot (Set.Icc T_auto T_end)` on any zero-clamp, zero-external-work autonomous window under the stated chain-rule derivative decomposition.
13. `sign_test_holm_rank1_bounds_rj1` — Exact `Nat.choose` conservative rank-1 (first-step multiplier `m`, no-ties) null binomial tail bounds for `n = 24` Holm-4 and Holm-3 (not statistical power under an alternative distribution).

## Re-Verification (`-B` and `-B -O`)

```bash
python3 -B experiments/geometry_of_number/blind_wave_demix_proof/check.py --foundation /path/to/foundation
python3 -B -O experiments/geometry_of_number/blind_wave_demix_proof/check.py --foundation /path/to/foundation
```
