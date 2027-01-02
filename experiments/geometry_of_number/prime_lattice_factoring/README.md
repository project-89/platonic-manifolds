# Experiment `R-J24` — Compact Logarithmic Prime-Base Lattice Factoring on Living `Foundation.CLR`

*`PROVEN (Lean 4)` + `MEASURED (Audited)` · Archived Outcome: **Honest Mixed (`3/4` Gates, `13/14` Checks, `5/5` Invariants, `32` Held-Out Worlds)** · Post-Run Certification: **`AUDIT PASSED WITH GUARDRAILS` (`0 P0 / 0 P1 / 4 P2`)***

## Overview

Frontier #1 of the Compact Polynomial-in-$\log M$ Classical Factoring Program, bridging `R-X11` (`λ_p = log p` & Lorentzian clash), `R-J16` (`O(M)` linear-ring barrier), and `R-J23` (living `Foundation.CLR` + zero-knob uniform equilibrium reset `K ← K*`):

- **Formal Spine (`PROVEN (Lean 4)`):** [`../prime_lattice_factoring_proof/PrimeLatticeFactoring.lean`](../prime_lattice_factoring_proof/PrimeLatticeFactoring.lean) (`6/6` declarations, `0 sorry`, `-DwarningAsError=true`, standard axioms only, pinned `Foundation` `73607b2f2ac580a25e2201ce3f4fbbdd2562142a`).
- **Pre-Registered Protocol:** [`PROTOCOL.md`](PROTOCOL.md)
- **Post-Run Review & Audit Guardrails:** [`POST_RUN_REVIEW.md`](POST_RUN_REVIEW.md)
- **Sealed Confirmatory Receipts:** [`../../../results/geometry_of_number/prime_lattice_factoring/`](../../../results/geometry_of_number/prime_lattice_factoring/) (`PIN = 56241918faba74921ffc224bb168eb041578c186`, `ARCHIVE = 0d33a04bd02a8b0512de317a7297e81bead0d600`)

## Quick Verification Commands

```bash
# 1. Verify Lean 4 formal spine (6 declarations, 0 sorry, standard axioms only)
python3 -B experiments/geometry_of_number/prime_lattice_factoring_proof/check.py \
  --foundation <path-to-clean-foundation-checkout>

# 2. Run unit & exact invariant tests
python3 -B experiments/geometry_of_number/prime_lattice_factoring/test_prime_lattice_factoring.py

# 3. Verify archived SHA-256 receipts & recompute all gates/Holm p-values from per_world.jsonl
(cd results/geometry_of_number/prime_lattice_factoring && shasum -a 256 -c receipts.sha256)
python3 -B experiments/geometry_of_number/prime_lattice_factoring/score.py \
  results/geometry_of_number/prime_lattice_factoring/per_world.jsonl --mode confirm

# 4. Run fast 6-world disjoint smoke check
python3 -B experiments/geometry_of_number/prime_lattice_factoring/run.py --smoke
```
