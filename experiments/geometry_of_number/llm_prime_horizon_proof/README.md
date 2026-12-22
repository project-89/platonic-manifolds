# Experiment R-J4 Formal Proof Packet (`PlatonicPrimeHorizon.lean`)

`PROVEN (Lean 4)` — `10` public declarations, `0 sorry`, standard axioms (`[propext, Classical.choice, Quot.sound]`) only, importing `Foundation.Rung0_Substrate.FaithfulGaugeCoherenceCapital` at pinned commit `18f6765b378fb3f6eda61cf53f9e10a4984bac7b`.

## Machine-Checked Declarations

1. `mod4_last_two_digits_all_scales` — Exact `(d₁, d₀)` determinism of `n % 4` at every scale.
2. `multiscale_cop30_escape_witnesses` — Explicit identical-last-two-digit coprime-to-30 triples `(P, C_small, C_hard)` across `D = 4, 5, 6`.
3. `orthogonal_projector_annihilates_surface_span` — Exact annihilation `(1 - Q Qᵀ)(Q α) = 0` and orthogonality `(Q α) · ((1 - Q Qᵀ) x) = 0`.
4. `train_only_residual_zero_leakage` — Exact invariance of train-only projection weights `β` to held-out perturbations.
5. `sieve_oracle_exact_dissociation` — Exact Mann–Whitney AUROC dissociation for a small-divisor sieve (`P vs C_small = 1`, `C_hard vs C_small = 1`, `P vs C_hard = 1/2`).
6. `finite_horizon_lookup_dissociation` — Exact Mann–Whitney AUROC dissociation for a finite-horizon lookup table (`P vs C_small = P vs C_hard = 1` & `C_hard vs C_small = 1/2` below `H`; simultaneous `1/2` collapse above `H`; strict `1/2 > 0` within-digit-length drop across `H`).
7. `famous_resurgence_and_prefix_halo` — Exact separation of true famous-prime memory (`P_fam vs C_near = 1`, `C_near vs C_obs = 1/2`) from prefix-halo bias (`P_fam vs C_obs = C_near vs C_obs = 1`, `P_fam vs C_near = 1/2`).
8. `prime_confound_divisor_clustering_bias` — Exact proof that pooling primes and composites creates a strictly positive spurious `within_mult - cross_mult = 2 n_P / (n_P + n_C) > 0` clustering gap even with zero internal divisor structure, whereas restricting strictly to composites yields exact `0`.
9. `orthogonal_procrustes_gram_invariance` — Exact `O(d)` invariance of cross-model cosines and Gram products across all scales.
10. `exact_holm_headroom_rj4` — Exact `B = 2000` permutation Holm-6 (`< 0.005`), Holm-15 (`< 0.01`), and Holm-18 (`< 0.01`) arithmetic headroom.

## Verification

```bash
python3 -B experiments/geometry_of_number/llm_prime_horizon_proof/check.py --foundation ../wt-foundation-faithful-capital
python3 -B -O experiments/geometry_of_number/llm_prime_horizon_proof/check.py --foundation ../wt-foundation-faithful-capital
```

*Scope boundary:* Certifies idealized arithmetic, projection, AUROC dissociation, and statistical headroom only — proves nothing about neural-network checkpoints, PNT, $\zeta(s)$, or the Riemann Hypothesis.
