# Formal Companion for Experiment NA-3 (`NonAbelianCompactificationAndCrossGroup.lean`)

Machine-checked Lean 4 companion for **Experiment NA-3** (`nonabelian_compactification_and_crossgroup_streaming`), verifying six exact analytical laws on top of live Rung-0 Foundation modules (`Bessel`, `CLR`, `SettledLattice`, `JointCoherenceAscent`, `CliffordMotherPrimitive`) and `Mathlib`.

## Six Public Theorems (`PROVEN (Lean 4)`)

1. **`extra_dim_outlier_absorption_and_projection_annihilation`** — Exact `ℝ^{r + k}` block-diagonal orthogonal algebra proving that an over-expanded lifted state `w = cos α · embedClean v + sin α · tailVector u` strictly inflates alignment on a misaligned outlier edge (`c_bad < 1`) whenever `sin α ≠ 0` (up to exact alignment `1` in the tail), while projection `projClean` back onto the clean `r`-subspace annihilates the tail absorption component identically.
2. **`spectral_compactification_clean_subspace_stability`** — Exact Rayleigh-quotient and eigenvector localization theorem for `stateCov V = ∑_x v_x v_xᵀ`: proves `O(r + k)` gauge invariance of the Rayleigh quotient, unconditional clean-vs-tail Rayleigh separation whenever total tail energy `< λ_min` (with zero cross-covariance assumption needed), and exact zero-tail localization (`projTail w = 0`) for every eigenvector with eigenvalue `≥ λ_min` under vanishing clean–tail cross-covariance.
3. **`nonisomorphic_order24_groups_S4_A4Z2_D12`** — Canonical finite-group proof on `Equiv.Perm (Fin 4)` (`S_4`), `alternatingGroup (Fin 4) × Multiplicative (ZMod 2)` (`A_4 × Z_2`), and `DihedralGroup 12` (`D_12`): certifies exact order `24`, strict non-Abelianness, exact center/involution/order-4/order-12 invariants (`|Z| = 1, 2, 2`; involutions `9, 7, 13`; order-4 `6, 0, 2`; order-12 `0, 0, 4`), exact pairwise non-isomorphism (`IsEmpty (G ≃* H)` for all three pairs), and exact 3-generator full closure (`Subgroup.closure = ⊤`) matching the Python Gate 5 builders.
4. **`structure_preserving_partial_poisoning_alignment_floor`** — Exact `O(r)` gauge invariance of global mean alignment and thermostat deficit, strict alignment floor and strict deficit reduction vs. full turnover when a preserved factor `G_1` remains intact alongside poisoned `G_2`, exact `50/50` quiescence threshold (`c_1 + c_2 ≥ 2 c_melt`), and strict deficit ceiling `≤ 1 - 1 / (2 c_melt) < 1`.
5. **`factor_quarantine_clr_dominance`** — Riding `Foundation.Rung0.JointCoherenceAscent` and `SettledLattice`, proves strict living `CliffordCLR` Free Coherence Capital dominance on preserved `G_1` + poisoned `G_2` over BOTH arbitrary uniform frozen couplings `K_f > K_melt` AND the oracle-matched mean coupling `K_mean = (n_1 K_1* + n_2 K_melt) / (n_1 + n_2)` (where both preserved and poisoned terms strictly lose).
6. **`partial_and_cross_group_majority_capital_inversion`** — Riding `Foundation.Rung0.JointCoherenceAscent` and `SettledLattice`, proves Factor-1-independent exact `50%` majority capital inversion (`F_new > F_old ↔ n_old < n_new`), exact positive linear coherent-vs-incoherent capital surplus scaling with `n_new`, and non-isomorphic cross-group majority inversion (`n_1 = 0`).

## Honest Scope Boundary

- **Proved (`PROVEN (Lean 4)`):** The six exact analytical theorems above under their stated premises (`0 sorry`, `0 admit`, standard axioms `[propext, Classical.choice, Quot.sound]` only, `-DwarningAsError=true`).
- **Not proved in Lean (tested empirically in NA-3):** Finite-step floating-point dynamics, empirical over-expanded replacement-corruption accuracy (`Stay-Lifted` vs. `Compactified`), empirical `G_1` retention under `50%` targeted `G_2` poisoning, and empirical cross-group zero-shot accuracy across `S_4 ↔ A_4 × Z_2 ↔ D_12`.

## Independent Verification

```bash
python3 -B -O experiments/nonabelian_compactification_and_crossgroup_streaming/nonabelian_compactification_and_crossgroup_streaming_proof/check.py
python3 -B    experiments/nonabelian_compactification_and_crossgroup_streaming/nonabelian_compactification_and_crossgroup_streaming_proof/check.py
```
