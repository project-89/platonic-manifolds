# Lean 4 Formal Companion — Experiment `R-J23` (`DynamicSOUncloaking.lean`)

**Evidence Tier:** `PROVEN (Lean 4)` (`0 sorry`, `-DwarningAsError=true`, standard axioms `[propext, Classical.choice, Quot.sound]` only)  
**Pinned Upstream `Foundation`:** `73607b2f2ac580a25e2201ce3f4fbbdd2562142a` (all 10 imported upstream files verified byte-for-byte via SHA-256)

## Machine-Checked Declarations (6 Theorems)

1. **`zero_knob_equilibrium_reset_pendant_escape`** — Exact single-site clutter-pendant escape stiffness gain `d_s (1 - β) q K* > 0` and noise-tolerance threshold expansion from `1 / (d_s β)` down to `1 / d_s` (`20/21 → 1/3` on `(111)` diamond rim, `4/7 → 1/5` on 3D cubic rim) under the zero-knob uniform bond-equilibrium reset `K_e ← K*` (preserving relaxed spin frames `U`), plus exact Riemannian `O(D)` second-variation instability `((d_s q - 1) K* / D) ‖U'(0)‖_F² > 0` whenever `d_s q > 1`.
2. **`symplectic_generalized_quadrangle_exact_girth_eight`** — Proves over **every field `F`** (including `𝔽_4` for cracked `2 × W(4)` and prime `𝔽_5` for `W(5)`) that the Levi point-line incidence graph of the symplectic generalized quadrangle `W(F)` in `(F⁴, ω)` has exact girth `≥ 8` (`n_3 = n_4 = n_5 = n_6 = n_7 = 0`), establishing that all one-pass short-cycle holonomy baselines (`tri3`, `sq4`, and `hex6`) have zero structural buried loops.
3. **`quenched_holonomy_exponential_cycle_attenuation_and_clr_threshold`** — Exact exponential `ℓ`-cycle holonomy decay (`0 < q⁶ < q⁴ < q` for `q ∈ (0, 1)`) paired with the exact `Foundation.CLR` quenched-noise critical alignment cutoff `c_crit = 4 / r` (`clrDrift η r c K < 0` for all `K > 0` whenever `c ≤ 4 / r`, explaining `r = 5` evaporation vs. `r = 7` survival at `σ = 0.85, q ≈ 0.68`).
4. **`nonstationary_dead_bond_obstruction_and_blind_reset_rehealing`** — Exact Grönwall dead-bond obstruction `K(t) ≤ ε · exp(η (1/2 - 2/r) t)` without reset (exponent `27/5` at `r = 5, η = 0.30, T = 180`), contrasted with simultaneous blind-reset exact equilibrium (`clrDrift η r 1 K* = 0`) on healed Crack A and exponential evaporation `K_B(t) ≤ K* exp(-γ t)` on newly opened Crack B.
5. **`post_reset_free_capital_ascent_and_subcritical_decay`** — Exact autonomous post-reset `SO(D) × ℝ_+^M` `CliffordMotherPrimitive + Foundation.CLR` Free-Capital ascent `dF_mat / dt ≥ 0` (zero permanent floor) and subcritical exponential decay envelope from `K*`.
6. **`foundation_clifford_clr_anchor_rj23`** — Direct `Foundation` anchor bundling `Bessel.R0_lt_half`, `JointCoherenceAscent`, `SettledLattice`, `MaxwellOrganogenesisAndScaleLaws`, `CliffordMotherPrimitive` (`U(1)` + `SU(2)`), and Rung-2 Module 92.

## Verification Command

```bash
python3 -B experiments/geometry_of_number/dynamic_so_uncloaking_proof/check.py \
  --foundation /path/to/coherence-lattice/foundation
```
