# M3D-16 Pre-Run Adversarial Review — Round 1 (Astra, `gpt-6.3-astra`, `xhigh`)

## Story Emerging from the Review

The experiment asks whether allowing molecular connections to reorganize improves prediction beyond simpler changes in connection strength. The numerical implementation and matched controls look sound, and the pilot molecules behaved as intended. The remaining problem is that the formal companion claims more than it currently proves, particularly about the numerical update and the rank-matched control. I recommend closing those proof gaps before launching, while preserving the existing experimental design.

## Technical Details & Receipts

**VERDICT — BLOCK (P0/P1 FOUND)**

**0 P0 · 2 P1 · 4 P2**
Evidence ceiling remains **PRELIMINARY / EXPLORATORY**.

### P0 Blockers

None found. No reachable physics failure, train/test leakage, broken primary comparator or incorrect statistical decision rule identified.

### P1 Blockers

1. **P1-1 — The permutation theorem covers a different integrator.** `LivingMolecule.lean` defined normalized Euler updates, whereas `living3d_physics.py` evaluates the gradient at a normalized midpoint, applies it to the original state, and symmetrizes `K`. Fix: prove generalized base/eval update equivariance, compose half-step and full-step explicit midpoint with final symmetrization, and prove multi-step midpoint equivariance by induction.
2. **P1-2 — The promised rank-preservation implication is trivialized.** `LivingMolecule.lean` proved only `w (Equiv.refl _ i) = w i` by reflexivity, with no ordering hypothesis, canonical tie-breaking permutation, or inner-product equality. Fix: formalize canonical tie-breaking permutations `π₀, π₁`, prove uniqueness of canonical ordering, and prove that order-preserving `w` yields identical reassigned weights and identical inner products against arbitrary anchor coefficients.

### P2 Non-Blocking Notes

1. **Energy convention:** Preserved preregistered `E_int` sum; document in final report that archived `uniform_3d` retains legacy per-atom normalization.
2. **Frozen numerical parity:** Feed `cross_q` directly to `insert(cross_q, bath)` in `nl_frozen` to eliminate `6.66e-16` scale/unscale roundoff.
3. **Scaffold wording:** Qualify multi-ring Bemis–Murcko scaffold separation (matching M2D-01) in viewer and final report.
4. **Capital and inference scope:** Note fixed-support additive constant between quadrature from 0 vs Foundation's base 1, pilot numerical ascent verification, and conditional groupwise sign-symmetry assumption.
