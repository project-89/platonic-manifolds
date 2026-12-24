# `living_wave_sieve_proof` — Formal Lean 4 Companion for Experiment `R-J6`

Machine-checked Lean 4 formal companion (`LivingWaveSieve.lean`, `0 sorry`, standard axioms `[propext, Classical.choice, Quot.sound]` only) verified against `Foundation` commit `18f6765b378fb3f6eda61cf53f9e10a4984bac7b`.

## Declarations Verified (`14` Theorems & Lemmas)

1. **`airyDenom_pos`**: Strict positivity `0 < 1 - 2 γ cos θ + γ²` for all `γ ∈ (-1, 1)` and `θ ∈ ℝ`.
2. **`airyZeroDC_at_zero_eq_cos`**: Exact reduction of the zero-DC Fabry–Pérot alignment kernel to `Real.cos θ` at `γ = 0`.
3. **`airy_affine_bridge_and_bounds`**: Exact affine bridge `(1 + γ) airyPos γ θ - (1 - γ) = 2 γ airyZeroDC γ θ` and sharp bounds `-(1 - γ)/(1 + γ) ≤ airyZeroDC γ θ ≤ 1`, `0 < airyPos γ θ ≤ 1` for `γ ∈ [0, 1)`.
4. **`airy_resonance_iff_cos_eq_one`**: Peak resonance `airyZeroDC γ θ = 1` holds if and only if `cos θ = 1`.
5. **`subharmonic_divisibility_resonance_iff`**: For any integer `n : ℕ` and cavity divisor period `d > 0`, subharmonic phase `2 π n / d` hits peak resonance (`airyZeroDC = 1`) if and only if `d ∣ n`.
6. **`prime_subharmonic_strict_silence`**: Exact wave-interference characterization of primality — `Nat.Prime n` holds if and only if `2 ≤ n` and every proper subharmonic cavity `2 ≤ d < n` is strictly silent (`airyZeroDC γ (2 π n / d) < 1`).
7. **`prime_subharmonic_sqrt_cone_iff`**: Testing only subharmonic cavities inside the wave-train coherence cone `2 ≤ d` with `d * d ≤ n` is already necessary and sufficient for primality (`Nat.Prime n`).
8. **`subharmonic_octave_degeneracy_break`**: At false octave `ω = 2 ω₀`, both fundamental `cos(ω x)` and half-subharmonic `cos((ω / 2) x)` collapse to `+1` on all integer multiples `x = m λ₀`, whereas at true fundamental `ω = ω₀` every odd multiple `(2 k + 1) λ₀` evaluates to `-1` on `ω / 2`.
9. **`stormerVerlet_symplectic_and_shadow_conserved`**: Exact unit Jacobian determinant (`det = 1`), strict positive-definiteness of `H_mod(q, p)` on `0 < |ω h| < 2`, and exact discrete shadow-Hamiltonian invariance across arbitrary step counts `N : ℕ`.
10. **`waveguide_cascade_composite_extinction_vs_linear_inclusion`**: Waveguide cascade bounds in `[0, 1]`, complete composite shadowing at upstream prime resonance, Foundation `clrDrift < 0` extinction below `4 / r` vs prime amplification, and strictly positive residual background `K_eq = τ c_pos > 0` under linear positive leaky springs for every `c_pos > 0`.
11. **`shifted_clr_medium_shift_reawakening_dichotomy`**: Under a non-stationary medium shift, `K = 0` cavities are permanently trapped at `0` under unshifted `clrDrift`, whereas shifted-nucleation `shiftedClrDrift` (`k_obs > 0`) re-nucleates iff `c > 0` and rejects `c ≤ 0`.
12. **`conformal_sl2_blind_multiplicative_ruler`**: Exact `SL(2, ℝ)` residual vanishing at `λ = log m` on any affine integer lattice `x(n) = u₀ + s n` (`s ≠ 0`) and exact scale/offset-invariant recovery of `u₀`, `s`, and `n` from active multiplicative and additive edges.
13. **`living_wave_sieve_autonomous_ascent`**: Continuous-time post-schedule `MonotoneOn` free-capital ascent covering both `k_obs = 0` and `k_obs > 0`.
14. **`sign_test_holm_rank1_bounds_rj6`**: Exact `Nat.choose` conservative `n = 24` Holm sign-test bounds.

## Scope Boundaries Between Formal Proofs and Discrete Empirical Simulators

- **Shifted-nucleation floor & pulse jitter (`Theorem 10` vs `Theorem 11`):** `waveguide_cascade_composite_extinction_vs_linear_inclusion` proves strict `clrDrift < 0` below `4 / r` at `k_obs = 0` and exact `cascadeTrans 1 1 = 0`. In Gates 3 & 4, `living_clr` runs `k_obs_seed = 0.006 > 0` (per `shifted_clr_medium_shift_reawakening_dichotomy`) under `1.5%` pulse wavelength jitter, so sub-threshold modes with `0 < c < 4 / r` settle to a tiny `O(k_obs_seed)` positive equilibrium while `c ≤ 0` decays to `0`.
- **Abstract chain-rule ascent vs non-reciprocal waveguide cascade (`Theorem 13`):** `living_wave_sieve_autonomous_ascent` establishes continuous-time `MonotoneOn` free-capital ascent from the chain-rule hypothesis `hF_deriv` (`D_geom t ≥ 0`). Gate 1 verifies discrete RK2 free-capital ascent on the stiff near-crystallized 2D conformal ODE and on the fixed-field waveguide slice (`c_fixed`), and verifies full directed non-reciprocal cascade convergence via `dt → dt/2 → dt/4` step refinement.
- **Zero-DC circle integral:** Zero circle mean of `airyZeroDC` is verified numerically to `< 1e-13` in Gate 1 (`airy_dc_integral_err`), whereas `airy_affine_bridge_and_bounds` proves the exact algebraic bridge and pointwise bounds in Lean 4.

## Independent Verification

```bash
python3 -B experiments/geometry_of_number/living_wave_sieve_proof/check.py --foundation <path-to-foundation>
python3 -B -O experiments/geometry_of_number/living_wave_sieve_proof/check.py --foundation <path-to-foundation>
```
