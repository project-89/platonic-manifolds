# Independent pre-run audit

The test asks whether a reader can narrow down the possible rules for a single world and detect an unnamed pattern across worlds. The design looks sound, but the first energy check calls a missing function and will stop the run. The pattern is built into how the reader measures signs, so matching the frozen control would leave no evidence that changing the bonds helped. Fix the energy calculation and verify the instrument before opening the samples.

## Technical Details & Receipts

**HYPOTHESIS · R-X5 · R1 · HOLD**

- **P1** — `unknown_rules/chain.py:35` calls `flow._cost`, absent from `living/flow.py`. This raises `AttributeError` at the initial checkpoint. Reuse the quadrature in `role_blind/probe.py:capital` with `flow._slope(..., 8.)` and sum over bonds.
- No further blockers found in the torque signs, coupling law, precommitted policy, costs, split isolation, or blind reader. The independent analytic mean costs for Part A are `4.09375` optimal and `5.6145833333…` uniform, with worst case `6` for both.
- Part B’s restricted source necessarily permits one excluded table per panel under the proposed parity. This defeats the stronger exact characterization claim even if the primary succeeds. The challenge uses direct parity after physical candidate selection.
- Static review only. No evaluation seeds generated, experiments run, or files changed.

### Correction

The toy preflight found the same missing call in normal and optimized execution. The chain now passes signed per-edge displacements and an identity matrix to the existing capital function. A synthetic three-link regression compares the result with independent scalar quadrature and the trajectory with DOP853. Both execution modes passed after repair, before the source lock. No evaluation samples were opened.

### Independent verification

The revised energy calculation resolves the blocker. It preserves each signed angle difference and charges each bond once. The independent toy test checks both the motion and the final energy. The study can proceed under the locked protocol.

## Technical Details & Receipts

**HYPOTHESIS · R-X5 · R2 · CLEAR** — `chain.py:33–36` correctly reuses `living/flow.py:37–55` with identity incidence and `r = 8`. `test_study.py:12–33` independently checks the signed trajectory with DOP853 and the final maintenance integral with `quad`. Static verification only. No simulation or seed generation.
