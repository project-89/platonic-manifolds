# Experiment R-X14 Lean 4 Proof Packet (`PrimeLadderPhase.lean`)

**Tier:** `PROVEN (Lean 4)` (`21` verified declarations — `11` main theorems + `10` supporting lemmas, `0 sorry`, standard axioms `[propext, Classical.choice, Quot.sound]` only).  
**Foundation Pin:** `18f6765b378fb3f6eda61cf53f9e10a4984bac7b` (`lean-toolchain = leanprover/lean4:v4.31.0-rc1`).

## Normalization & Python-to-Lean Correspondence

- **Maintenance cost lower limit:** `Foundation.Rung0.JointCoherenceAscent.clrCost r K` integrates `Φ_r'(s) = 2s / (r R_0(s))` from `1` to `K`, whereas `prime_ladder_phase/physics.py:clr_cost_exact` integrates from `0` to `K`. At `r = 5`, the exact constant offset is `∫_0^1 Φ_5'(s) ds ≈ 0.8325353744` per bond, which cancels identically from all derivatives, relative surpluses, work balances, and fixed-graph comparisons.
- **Compact Gram coupling convention:** In `Foundation.faithfulGaugeCapital`, the scalar parameter `γ₂` corresponds to Python `g2 / N`.

## Universal Theorem Inventory (Arbitrary Squarefree Composites & Arbitrary Dimension `d : ℕ`)

1. `general_prime_cosine_sum` — For ANY prime `p` and ANY `d : ℕ` with `¬ (p ∣ d)`, `∑_{m=1}^{p-1} cos(2π m d / p) = -1` (proved via complex roots of unity without case-splitting on `p`).
2. `direct_sum_character_minimax_upper_and_attainment` — For ANY finite family of `k ≥ 1` pairwise distinct primes `p : Fin k → ℕ` (squarefree modulus `N = ∏ p_j` and `S = ∑ (1 - 1/p_j)`), the balanced direct-sum prime-factor character kernel satisfies `K_bal(0) = 1`, `K_bal(d) ≤ 1 - 1/S` for all `¬ (N ∣ d)`, and exact attainment `K_bal(d_j) = 1 - 1/S` at every single-factor CRT step `d_j = ∏_{i ≠ j} p_i`.
3. `direct_sum_character_minimax_lower_bound` — Exact weight-optimality converse: for ANY probability weighting `w` (`∑_j w_j = 1`) on the direct-sum prime-factor character family, `∃ j₀, 1 - 1/S ≤ K_w(d_{j₀})`. Thus `c*(N) = 1 - 1/S(N)` is the sharp minimax cosine over character weightings within the direct-sum family (not a dimension-minimality lower bound over arbitrary embeddings).
4. `universal_prime_cauterization_and_ladder_values` — Universal bound `c*(p) < 1 - 1/k` for EVERY `k` primes (`< 2/3 < 4/5` for all 3-prime and `< 3/4 < 4/5` for all 4-prime squarefree composites, automatically inside the `r = 5` CLR lie-cauterization zone `4/r = 4/5`), plus exact ordered ladder values `29/59 < 43/85 < 71/137 < 81/151 < 383/593 < 4/5` for `N ∈ {30, 42, 66, 70, 210}`.
5. `prime_simplex_realization_minimal_dim` — Constructive `(p - 1)`-dimensional real spherical embedding for EVERY prime `p` (`1D` parity for `p = 2`, `(p-1)/2` orthogonal 2D harmonic planes for odd `p`) realizing `primeChar p (y - x)` as an exact inner product.
6. `direct_sum_minimal_sphere_realization` — Constructive balanced direct sum in additive dimension `d = ∑_j (p_j - 1)` for pairwise distinct primes achieves exact unit norms and off-diagonal inner products `≤ 1 - 1/S(p)` for all distinct `x ≠ y ∈ Fin (∏ p_j)` (constructive upper-dimension realization; does not exclude smaller-dimensional non-direct-sum embeddings).
7. `general_parity_lift_embeds_od_in_sod_plus_one` — Universal block parity-lift `U ↦ U ⊕ det(U)` maps EVERY `U ∈ O(d)` into `SO(d + 1)` as an exact group homomorphism preserving orthogonality, `det = +1`, inner products, and unit-sphere transport on `q ⊕ 0` (covering `Z_30 ⊂ SO(8)`, `Z_42 ⊂ SO(10)`, `Z_70 ⊂ SO(12)`, `Z_66 ⊂ SO(14)`, `Z_210 ⊂ SO(14)`, and arbitrary squarefree `N = ∏ p_j` in `SO(1 + ∑(p_j - 1))`).
8. `inverse_temperature_horizon_law` — Exact iff `deltaLog N c β m > 0 ↔ β > log((N - 1)/(m - 1)) / (1 - c)`, specializing at `m = 2, c = 1 - 1/S` to the exact horizon `β_min(N) = S(N) log(N - 1)`.
9. `beta12_horizon_separation_rx14_ladder_vs_210` — Verified separation showing all four R-X14 ladder moduli `N ∈ {30, 42, 66, 70}` lie strictly inside the `β = 12` horizon (`deltaLog > 0`), whereas the 4-prime primorial `N = 210` lies strictly beyond it (`deltaLog < 0`).
10. `monotone_collapse_susceptibility_in_N_and_cmax` — Proves `deltaLog` is strictly decreasing and the conditional sufficient coefficient `alphaCrit` is strictly increasing in both `N` and `c`, climbing strictly along `Z_30 → Z_42 → Z_66 → Z_70`.
11. `composite_ladder_global_quotient_dominance_and_ascent` — Conditional ideal-witness comparison on `Foundation.Rung0.FaithfulGaugeCoherenceCapital.faithfulGaugeCapital` (assuming exact true-edge alignment at `k*`, starved lie bonds `ε`, pairwise overlap `≤ c*(p)`, favorable combined bulk-penalty ordering `hbulk`, and exact `m`-to-1 multiplicity at every shadow site), paired with zero-work `[0, T]` `MonotoneOn` autonomous ascent and `K_e(t) > 0`. Does not prove dynamical convergence to the ideal witness or formally exclude the empirical single-pair collapse proxy `max_{i ≠ j} ⟨Q_i, Q_j⟩ ≥ 0.95`.

## Verification

```sh
PATH="$HOME/.elan/bin:$PATH" python3 -B experiments/geometry_of_number/prime_ladder_phase_proof/check.py --foundation /path/to/foundation
PATH="$HOME/.elan/bin:$PATH" python3 -B -O experiments/geometry_of_number/prime_ladder_phase_proof/check.py --foundation /path/to/foundation
```
