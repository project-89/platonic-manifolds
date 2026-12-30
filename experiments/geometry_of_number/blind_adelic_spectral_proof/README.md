# Formal Lean 4 Companion — Experiment `R-J14` (`BlindAdelicSpectralUniversality.lean`)

- **Evidence Tier:** `PROVEN (Lean 4)` (`10` public declarations, `0 sorry`, `-DwarningAsError=true`, axioms strictly inside `[propext, Classical.choice, Quot.sound]`).
- **Required `Foundation` Pin:** `e62d4f1b58e6bcb5eed017b36a42bb85d20dd6e8` (`leanprover/lean4:v4.31.0-rc1`).
- **Scope:** Exact AM-GM Schur vs additive separation under `Foundation.Rung0.clrDrift`, blind contiguous window zero-structural-leakage guarantees, two-target cross-ghost suppression, full 3-generator Adelic shift-dilation Hamiltonian symmetries (`q >= 11`), mixed-channel autonomous Weyl purification, Wigner-surmise small-gap repulsion ordering, spectral number variance properties, component $J+M$/`CLR` laws, Maxwell coarse-graining bridge, and exact rational Holm bounds (`n = 24, m = 5`). Multi-diagnostic finite-size spectral comparisons and coupled trajectory balance are tested empirically in Gates 1 and 4. Zero claims toward proving the Riemann Hypothesis or cryptographic applications.

## Reproduce Verification

```bash
python3 -B experiments/geometry_of_number/blind_adelic_spectral_proof/check.py --foundation /path/to/foundation
python3 -B -O experiments/geometry_of_number/blind_adelic_spectral_proof/check.py --foundation /path/to/foundation
```

Expected: `VERIFIED 10 declarations, 0 sorry, standard axioms only.`
