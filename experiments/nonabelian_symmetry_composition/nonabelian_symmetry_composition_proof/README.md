# Formal Companion for Experiment NA-1 (`NonAbelianSymmetryComposition.lean`)

**Evidence Tier:** `PROVEN (Lean 4)` (`8/8` public theorems, `0 sorry`, `0 admit`, `-DwarningAsError=true`, axioms strictly subset of `[propext, Classical.choice, Quot.sound]`).

## Proved Theorems & Explicit Premises

1. **`abelian_commutator_collapse_obstruction`** — Every homomorphism `ρ : G →* A` into any commutative group `A` collapses every commutator `g h g⁻¹ h⁻¹ ↦ 1` and merges `ρ (g h x) = ρ (h g x)`; includes concrete non-commuting witnesses on `S_3` (`Equiv.Perm (Fin 3)`) and `S_4` (`Equiv.Perm (Fin 4)`).
2. **`nonabelian_faithful_composition_closure_and_separation`** — Exact arbitrary-depth parallel transport `w.foldr (ρ · *ᵥ ·) (ρ x *ᵥ v₀) = ρ (w.prod * x) *ᵥ v₀` (riding `Foundation.Rung0.MultiHopCompositionObstruction.hom_foldr_leftMul`), strict separation on any injective orbit, and an explicit `SO(3)` cube-rotation witness (`rotX90, rotY90`, `det = 1`) separating `Rx Ry v₀ ≠ Ry Rx v₀`.
3. **`global_orthogonal_gauge_invariance_of_free_capital`** — Exact invariance of all inner products, gauge-transported edge alignments, Welch diversity penalty, Boltzmann distinctness barrier, and total `freeGaugeCapital` under arbitrary global `O(r)` gauge rotations `v_x ↦ Q v_x`, `R_g ↦ Q R_g Qᵀ`.
4. **`polar_procrustes_exact_rotor_ascent`** — Exact MotherPrimitive generator trace identity `∑_{gen e = g} K_e ⟨v_y, R v_x⟩ = Tr(Rᵀ M_g)` and exact global optimality of the orthogonal polar factor `P ∈ O(r)` for any polar decomposition `M = P (Aᵀ A)`.
5. **`joint_nonabelian_coherence_ascent_law`** — Exact instantaneous joint coherence ascent identity `dF/dt = ∑_x ‖V̇_x‖² + ∑_g ‖Ω_g‖_F² + ∑_e η R₀(K_e)(c_e - 2 K_e / (r_clr R₀(K_e)))² ≥ 0` along smooth unit-sphere oscillator, `O(r)` Lie-algebra rotor, and exact `Foundation` `CliffordCLR` trajectories without frozen-`c`, frozen-`K`, or timescale-separation assumptions.
6. **`clr_corrupted_bond_expulsion_vs_clean_survival`** — Riding `SettledLattice` and `CliffordMotherPrimitive`: exact `Spine.clr` rooting, pointwise conditional strict negative drift (`< 0`) and explicit linear-exponential expulsion upper bounds whenever alignment satisfies `c ≤ 4/r`, unique positive coherent equilibrium `K* > 0` with restoring drift whenever `c > 4/r`, and strict Free Coherence Capital superiority of melting a bond with `c ≤ 4/r` over a larger coupling `K₁`.
7. **`welch_schur_diversity_and_coset_collapse_barrier`** — Exact Welch / Participation-Ratio lower bound `N² / r ≤ ∑_{x,y} ⟨v_x, v_y⟩²` (vs `N²` at single-point collapse) and strict Boltzmann distinctness barrier `exp(β(⟨u, w⟩ - 1)) ≤ exp(-β δ) < 1` separating well-spaced states from coset collapse.
8. **`direct_product_g2_factored_composition_and_q8_obstruction`** — Exact sufficient `O(r₁ + r₂)` direct-sum orthogonality, cross-factor commutativity, unit-norm preservation, and zero-shot factored transport `blockDiag (ρ₁ g₁) (ρ₂ g₂) *ᵥ compositeState u w = compositeState (ρ₁ g₁ *ᵥ u) (ρ₂ g₂ *ᵥ w)` for unseen pairs `(a, b)`, paired with the exact `Q_8 = DicyclicGroup 2` non-embeddability obstruction in BOTH `SO(3)` AND the full orthogonal group `O(3)` (via the odd-dimensional determinant-twist homomorphism riding `Foundation.Rung0.MultiHopCompositionObstruction.dicyclic_no_faithful_so3`).

## Honest Scope Boundary
These theorems prove exact algebraic, geometric, and differential laws under their stated premises. Floating-point stepping, inertial heavy-ball convergence from random initializations, sparse/corrupted empirical zero-shot accuracy, trajectory-level purification on coupled graphs, and approximate nearest-state decoding accuracy are empirical claims tested separately in `../nonabelian_symmetry_composition/`.

## Verification
```bash
python3 -B -O experiments/nonabelian_symmetry_composition/nonabelian_symmetry_composition_proof/check.py
python3 -B    experiments/nonabelian_symmetry_composition/nonabelian_symmetry_composition_proof/check.py
```
