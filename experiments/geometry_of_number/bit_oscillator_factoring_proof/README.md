# Lean 4 Formal Spine — Experiment `R-J25` (`BitOscillatorFactoring.lean`)

*`PROVEN (Lean 4)` · `6` public declarations · `0 sorry` · `-DwarningAsError=true` · standard axioms `[propext, Classical.choice, Quot.sound]` only · pinned `Foundation` ancestor `73607b2f2ac580a25e2201ce3f4fbbdd2562142a`*

## Lineage Bridge from Our Main Trunk (`R-J16` → `R-J23` → `R-J24` → `R-J25`)

1. **From `R-J24` (`PrimeLatticeFactoring.lean`):** Compact logarithmic prime-base lattices escaped `R-J16`'s `O(M)` ring wall and factored `20`- and `24`-bit semiprimes, yet hit Lean Theorem 3's Schnorr–Ducas precision-smoothness cliff (`0%` yield at `44` bits).
2. **Frontier #2 (`R-J25`):** Eliminates prime-base smoothness entirely by encoding exact binary multiplication $p \times q = M$ column-by-column in only `4n - 5 = O(log M)` continuous $U(1)$ bit and carry oscillators under living `Foundation.CLR` + `R-J23` uniform equilibrium reset (`K ← K*`).

## Six Verified Declarations

| # | Declaration | Core Statement |
|---|---|---|
| 1 | `carry_column_telescoping_and_factor_equivalence` | Exact carry-column telescoping identity, zero-residual nontrivial factorization (`p * q = M`, `1 < p, q < M`), and non-tautological compact oscillator count `4n - 5 < M` (`n ≥ 4`, `2^(2n-2) ≤ M`) |
| 2 | `factorization_implies_bounded_exact_carries` | Exact converse: recursive binary carries satisfy `c_t ≤ n`, `c_{2n} = 0`, and exact column balance `S_t + c_t = m_t + 2 c_{t+1}` for every binary product |
| 3 | `swap_symmetry_and_single_bit_flip_barrier` | Exact `ℤ₂` factor-swap degeneracy `(p, q) ↔ (q, p)` (domain-wall glassiness) and single-bit flip column-`k` frustration (`|Δ_k| = 1`, strict Lorentzian alignment drop) |
| 4 | `bit_oscillator_clr_free_capital_ascent_and_wells` | Smooth `U(1)` phase-to-bit map `(1 - cos θ)/2 ∈ [0, 1]`, harmonic well curvature `-4` / ridge height `2`, and continuous-time autonomous Free Coherence Capital ascent (`MonotoneOn` on `[0, T]`, `K > 0`) |
| 5 | `ridge_softening_clause_starvation_and_reset_escape` | Autonomous half-bit/half-carry ridge softening paired with the honest clause-starvation obstruction (`|Δ_t| ≥ σ → colAlign ≤ 0 →` `CLR` decay & Gronwall dead-bond trap) vs. `R-J23` uniform reset `K ← K*` |
| 6 | `foundation_and_rj24_lineage_anchor_rj25` | Direct `Foundation` (`Bessel`, `CLR`, `JointCoherenceAscent`, `CliffordMotherPrimitive`, `Maxwell`, Module `92`) + `R-J24` compact-dimension trunk anchor |

## Reproducible Verification

```bash
python3 -B experiments/geometry_of_number/bit_oscillator_factoring_proof/check.py \
  --foundation <path-to-clean-foundation-checkout>
```
