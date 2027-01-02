# Experiment `R-J25` — Compact `O(log M)` Carry-Coupled Bit-Oscillator Multiplication on Living `Foundation.CLR` + `R-J23` Reset

*`PROVEN (Lean 4)` + `MEASURED (Audited)` · Archived Outcome: **Honest Mixed (`3/4` Gates, `10/11` Checks, `5/5` Invariants, `32` Held-Out Worlds)** · Post-Run Certification: **`AUDIT PASSED WITH GUARDRAILS` (`0 P0 / 0 P1 / 4 P2`)***

## Overview

Frontier #2 of the Compact Polynomial-in-$\log M$ Classical Factoring Program, moving directly past `R-J24`'s prime-base smoothness cliff to a zero-smoothness `4n - 5` carry-coupled binary-multiplication oscillator substrate on living `Foundation.CLR` + `R-J23` equilibrium reset and dual-sign clause memory:

- **Formal Spine (`PROVEN (Lean 4)`):** [`../bit_oscillator_factoring_proof/BitOscillatorFactoring.lean`](../bit_oscillator_factoring_proof/BitOscillatorFactoring.lean) (`6/6` declarations, `0 sorry`, `-DwarningAsError=true`, standard axioms only, pinned `Foundation` `73607b2f2ac580a25e2201ce3f4fbbdd2562142a`).
- **Pre-Registered Protocol:** [`PROTOCOL.md`](PROTOCOL.md)
- **Post-Run Review & Audit Guardrails:** [`POST_RUN_REVIEW.md`](POST_RUN_REVIEW.md)
- **Sealed Confirmatory Receipts:** [`../../../results/geometry_of_number/bit_oscillator_factoring/`](../../../results/geometry_of_number/bit_oscillator_factoring/) (`PIN = d2b5524946fc14afca5ac69fa2a7710231740a2a`, `ARCHIVE = 7e56ecc9b5eaeb3f7b6e8fc67bd212b90428eb5e`)

## Quick Verification Commands

```bash
# 1. Verify Lean 4 formal spine (6 declarations, 0 sorry, standard axioms only)
python3 -B experiments/geometry_of_number/bit_oscillator_factoring_proof/check.py \
  --foundation <path-to-clean-foundation-checkout>

# 2. Run unit, Weyl-strided PRNG separation, 4-thread C++/Python parity & Lyapunov tests
python3 -B experiments/geometry_of_number/bit_oscillator_factoring/test_bit_oscillator_factoring.py

# 3. Verify archived SHA-256 receipts & recompute all gates/Holm p-values from per_world.jsonl
(cd results/geometry_of_number/bit_oscillator_factoring && shasum -a 256 -c receipts.sha256)
python3 -B experiments/geometry_of_number/bit_oscillator_factoring/score.py \
  results/geometry_of_number/bit_oscillator_factoring/per_world.jsonl --mode confirm

# 4. Run fast 6-world disjoint smoke check
python3 -B experiments/geometry_of_number/bit_oscillator_factoring/run.py --smoke
```
