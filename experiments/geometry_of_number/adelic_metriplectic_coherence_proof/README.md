# Formal Lean 4 Companion — Experiment `R-J13` (`AdelicMetriplecticCoherence.lean`)

- **Evidence Tier:** `PROVEN (Lean 4)` (`12` public declarations, `0 sorry`, `-DwarningAsError=true`, axioms strictly inside `[propext, Classical.choice, Quot.sound]`).
- **Required `Foundation` Pin:** `e62d4f1b58e6bcb5eed017b36a42bb85d20dd6e8` (`leanprover/lean4:v4.31.0-rc1`).
- **Scope:** Pure finite-ring representation theory, multi-scale Schur wave intersection, component laws of living `CliffordCLR` (`r_c = 4`) and $J+M$ orthogonality, single-generator Hermitian/transpose symmetries, and consecutive gap-ratio bounds. Coupled trajectory balance and multi-generator finite-size spectral comparisons against Poisson/GOE/GUE ensemble reference bands are tested empirically in Gates 1 and 4. Explicitly makes zero claims toward proving the Riemann Hypothesis or cryptographic applications.

## Reproduce Verification

```bash
python3 -B experiments/geometry_of_number/adelic_metriplectic_coherence_proof/check.py --foundation /path/to/foundation
python3 -B -O experiments/geometry_of_number/adelic_metriplectic_coherence_proof/check.py --foundation /path/to/foundation
```

Expected: `VERIFIED 12 declarations, 0 sorry, standard axioms only.`
