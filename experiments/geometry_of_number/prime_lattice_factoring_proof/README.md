# Lean 4 Formal Spine — Experiment `R-J24` (`PrimeLatticeFactoring.lean`)

*`PROVEN (Lean 4)` · `6` public declarations · `0 sorry` · `-DwarningAsError=true` · standard axioms `[propext, Classical.choice, Quot.sound]` only · pinned `Foundation` ancestor `73607b2f2ac580a25e2201ce3f4fbbdd2562142a`*

## Lineage Bridge from Our Main Trunk (`R-X11` → `R-J16` → `R-J23` → `R-J24`)

1. **From `R-X11` (`PrimeTower.lean`):** The non-compact affine clash forces the exact logarithmic prime scale `λ_p = log p` and smooth bounded Lorentzian clash alignment `(σ² - δ²) / (σ² + δ²)`.
2. **From `R-J16` / `R-J17`:** Linear compression of the `O(M)` modular ring `ℤ / M ℤ` hits wrap, Krylov, and Nyquist walls; Schnorr prime-base lattices live instead in compact dimension `k + 1` (`k ~ poly(log M)`).
3. **From `R-J23` (`DynamicSOUncloaking.lean`):** Living `Foundation.CLR` autonomously softens discordant barriers while a uniform equilibrium reset (`K ← K*`) escapes dead-bond traps under monotone Free-Capital ascent.

## Six Verified Declarations

| # | Declaration | Core Statement |
|---|---|---|
| 1 | `prime_base_log_clash_to_arithmetic_residue_and_factor_gcd` | Exact log-ratio identity, two-sided smooth-residue bound `|u - vM| ≤ vM(e^δ - 1)`, and nontrivial factor extraction `1 < gcd(|X-Y|, M) < M` from congruence of squares |
| 2 | `gf2_parity_kernel_forces_square_congruence` | Guaranteed nonzero `GF(2)` kernel vector for any `m + 1` smooth relations over an `m`-element factor base, producing an exact integer square |
| 3 | `schnorr_precision_smoothness_barrier` | Non-tautological compact dimension separation (`16 ≤ M ∧ k ≤ 2 * Nat.log 2 M → k + 1 < M`) paired with the honest Schnorr–Ducas precision-smoothness obstruction `0 < ∑ e_i log p_i - log M ≤ B / (v M)` and `v ≥ 2^(∑_{e_i < 0} |e_i|)` |
| 4 | `living_prime_lattice_clr_ascent_and_quantization_wells` | Exact alignment bounds, continuous-time autonomous Free Coherence Capital ascent (`MonotoneOn` on `[0, T]`, `K_e > 0`), and integer-well curvature `-(2π)²` / ridge height `2` |
| 5 | `ridge_softening_and_equilibrium_reset_lattice_escape` | Autonomous `Foundation.CLR` barrier softening at half-integer ridges (`drift ≤ -(2 η_K / r) K < 0`), dead-bond Gronwall trap, and `K ← K*` reset equilibrium |
| 6 | `foundation_and_prime_tower_lineage_anchor_rj24` | Direct trunk anchor to `Foundation` (`Bessel`, `CLR`, `JointCoherenceAscent`, `CliffordMotherPrimitive`, `Maxwell`, Module `92`) + `R-X11` log-prime identity |

## Reproducible Verification

```bash
python3 -B experiments/geometry_of_number/prime_lattice_factoring_proof/check.py \
  --foundation <path-to-clean-foundation-checkout>
```
