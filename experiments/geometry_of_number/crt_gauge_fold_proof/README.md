# Formal Lean 4 Spine — Experiment `R-J26` (`CrtGaugeFold.lean`)

**Evidence Tier:** `PROVEN (Lean 4)` under stated premises (`6` public declarations, `0 sorry`, `-DwarningAsError=true`, standard axioms `[propext, Classical.choice, Quot.sound]` only, anchored to `Foundation` `73607b2f2ac580a25e2201ce3f4fbbdd2562142a` with `10/10` upstream SHA-256 verification).

## Public Declarations

1. `crt_polynomial_decoupling_and_seam_locking` — Exact CRT decoupling for iterated quadratic maps `x ↦ (x^2 + c) mod (p*q)` and modular exponentiation `a^t mod (p*q)`, forward-invariance of the `p`-seam once two probes collide modulo `p`, and exact non-Archimedean `gcd(|x - y|, p*q) = p` extraction.
2. `blind_multiharmonic_coset_orthogonality_screening` — Exact Archimedean Blind Multi-Harmonic Coset-Orthogonality Screening Theorem: every complex/cos/sin mode with `q ∤ ξ` sums to `0` over every `p`-coset `{x0 + k*p | k < q}`, so every blind multi-harmonic gauge potential of bandwidth `< min(p, q)` has `p`-coset mean identically equal to its constant term `a0`.
3. `crt_seam_pair_density_and_birthday_barrier` — Exact `p`-seam density `(q - 1)/(pq - 1) < 1/p`, birthday union bound `(L(L-1)/2)/p < 1/2` for `L^2 < p`, and non-tautological compact probe bound `L < M` for `8 ≤ b`, `2^(b-1) ≤ M`, `L ≤ 2b`.
4. `living_crt_gauge_fold_free_capital_ascent` — Continuous-time autonomous Free Coherence Capital ascent (`MonotoneOn` on `[0, T]`, `K > 0`) for compact living `Foundation.CLR` gauge folds, exact oracle-gauge cross-coset bond tearing (`drift ≤ -(2 η_K / r) K < 0`), and `R-J23` equilibrium `K*`.
5. `oracle_harmonic_contrast_vs_blind_screening_separation` — Direct constructive `1 vs 0` separation on the `p`-seam `{k * p | k < q}` between the oracle `p`-folded harmonic `ξ = q` (`mean = 1`) and every blind nonzero harmonic `1 ≤ |ξ| < q` (`mean = 0`).
6. `foundation_and_compact_trilogy_anchor_rj26` — Direct `Foundation` (`73607b2f2ac580a25e2201ce3f4fbbdd2562142a`) + compact `O(log M)` probe-count lineage anchor.

## Independent Verification

```bash
python3 -B experiments/geometry_of_number/crt_gauge_fold_proof/check.py \
  --foundation <path-to-clean-foundation-checkout> \
  --out experiments/geometry_of_number/crt_gauge_fold_proof/receipt.json
python3 -B -O experiments/geometry_of_number/crt_gauge_fold_proof/check.py \
  --foundation <path-to-clean-foundation-checkout>
```
