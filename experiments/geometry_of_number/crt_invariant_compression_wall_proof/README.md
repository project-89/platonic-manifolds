# Formal Lean 4 Companion — Experiment R-J16 (`CrtInvariantCompressionWall.lean`)

**Evidence Tier:** `PROVEN (Lean 4)` under stated premises (`10` declarations, `0 sorry`, `-DwarningAsError=true`, standard axioms `[propext, Classical.choice, Quot.sound]` only on `Foundation` `e62d4f1b58e6bcb5eed017b36a42bb85d20dd6e8`).

## Declarations

1. `gcd_preserved_under_unit_multiplication` — Exact `gcd(k, N)` invariance under invertible dilation.
2. `crt_four_block_dimension_partition_and_pocket_bound` — Exact 4-block CRT dimension sum and `O(1/√N)` zero-divisor pocket-fraction bound.
3. `weyl_fourier_action_and_zero_offblock_leakage` — Exact unitary DFT conjugation of `W_a = S_N M_a` on `ZMod N` and zero off-stratum leakage for any pure multi-generator chiral Weyl Hamiltonian.
4. `low_freq_fourier_truncation_wrap_blindness` — Compression Obstruction #1: zero modular wraparound on low-frequency Fourier windows `|k|, |k'| ≤ B` when `(a + 1) * B < N`.
5. `unit_frequency_krylov_pocket_exclusion` — Compression Obstruction #2: unit-frequency Krylov polynomials remain strictly trapped inside `ℤ_Nˣ` with zero overlap on zero-divisor pockets at every depth.
6. `zero_divisor_spatial_nyquist_wall` — Compression Obstruction #3: every nonzero zero-divisor Fourier mode has circular frequency `≥ min(p1, p2)`, strictly above Nyquist cutoffs `B < min(p1, p2)`.
7. `smooth_potential_fourier_bridge_coupling` — Smooth `cos(2πx/N)` `±1` Fourier shift couples `p1` into `ℤ_{p1*p2}ˣ`, explaining Archimedean crack-healing.
8. `prime_index2_subgroup_coset_split` — Odd-prime quadratic-residue subgroup coset invariance and nonemptiness of both cosets.
9. `metriplectic_jm_component_laws_rj16` — Component `J`-sector orthogonality, `M`-sector `Foundation.CLR` dissipation, and `r_c = 4` threshold.
10. `maxwell_coarse_graining_scale_bridge_rj16` — Direct invocation of `Foundation.Rung0.MaxwellOrganogenesisAndScaleLaws.coarse_scale_meta_oscillator_reduction_and_timescale_hierarchy`.

## Verification

```bash
python3 -B experiments/geometry_of_number/crt_invariant_compression_wall_proof/check.py \
  --foundation <path/to/foundation> \
  --out experiments/geometry_of_number/crt_invariant_compression_wall_proof/receipt.json
python3 -B -O experiments/geometry_of_number/crt_invariant_compression_wall_proof/check.py \
  --foundation <path/to/foundation>
```
