# Formal Companion for Experiment NA-2 (`NonAbelianChiralUnknotting.lean`)

**Evidence Tier:** `PROVEN (Lean 4)` (`6/6` public theorems, `0 sorry`, `0 admit`, `-DwarningAsError=true`, axioms strictly subset of `[propext, Classical.choice, Quot.sound]`).

## Proved Theorems & Explicit Premises

1. **`so4_isoclinic_chiral_splitting_and_parity_inversion`** — Exact orthogonality of unit-quaternion left- and right-isoclinic 4D rotations `L(q), R(p) ∈ O(4)`, exact opposite-chirality commutativity `L(q) R(p) = R(p) L(q)`, exact same-chirality non-commutation witness (`‖[L(i), L(j)]‖_F² = 16`), and exact spatial parity inversion `H L(a,b,c,d) Hᵀ = R(a,-b,-c,-d)` via `H = diag(1,-1,-1,-1)` (`det H = -1`).
2. **`extra_dimensional_so_lift_connects_chiral_and_det_sectors`** — Exact homomorphism `liftSO : O(r) → SO(r+1)` (`A ↦ blockDiag(A, det A)`) placing BOTH `det = +1` and `det = -1` inside `SO(r+1)`, together with an explicit continuous trigonometric path `parityPath5 : ℝ → SO(5)` (`γ(0) = I₅`, `γ(π) = liftSO H`) connecting Left-chiral `liftSO(L(q))` to Right-chiral `liftSO(R(q̄))` strictly inside `SO(5)`.
3. **`wilson_plaquette_commutator_energy_gap`** — Exact quadratic plaquette bound `‖(R₂ R₁ - R₁ R₂) v₀‖² ≤ 8 ∑_{k=1}^4 (1 - c_k)` for unit-sphere states and orthogonal rotors on any commuting square.
4. **`gauge_covariant_spectral_compactification_invariance`** — Exact global `O(r_lift)` (`det = ±1`) gauge covariance of `stateCov(V) = ∑_x v_x v_xᵀ`, exact invariance of compactified coordinates and projected rotors under simultaneous basis rotation, and exact gauge invariance of trailing-subspace confining energy.
5. **`autonomous_thermostat_invariance_and_stability`** — Exact global `O(r)` gauge invariance of `meanAlign`, `coherenceDeficit`, and `thermoStep`; exact dead-zone quiescence (`φ = 0`, `θ = 0` fixed point, monotone geometric contraction `(1 - 1/τ_cool) θ`) whenever `c_bar ≥ c_melt`; and strict autonomous crisis activation (`θ' > 0` from `θ = 0`) whenever `c_bar < c_melt`.
6. **`streaming_clr_dominance_and_majority_capital_inversion`** — Riding `Foundation.Rung0.JointCoherenceAscent` and `SettledLattice`: exact global optimality of the unique positive `CliffordCLR` equilibrium `K*` for `c > 4/r`, conditional strict edge-capital dominance of living `(K*, K_melt)` over any uniform frozen coupling `K_f > K_melt` on mixed streams with `n_bad > 0`, and exact symmetric `50%` majority edge-capital inversion (`F_new > F_old ↔ n_new > n_old`) under matched clean/corrupt alignment profiles.

## Honest Scope Boundary
These theorems prove exact algebraic, topological, differential, and capital-ordering laws under their stated premises. Finite-step numerical crystallization yields, random-start escape probabilities, and empirical streaming generalization accuracy are tested separately in `../nonabelian_basin_escape_and_streaming/`.

## Verification
```bash
python3 -B -O experiments/nonabelian_basin_escape_and_streaming/nonabelian_basin_escape_and_streaming_proof/check.py
python3 -B    experiments/nonabelian_basin_escape_and_streaming/nonabelian_basin_escape_and_streaming_proof/check.py
```
