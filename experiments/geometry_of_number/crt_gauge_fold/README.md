# Experiment `R-J26` — Compact `O(log M)` Nonlinear Living Gauge Fold vs. the Nonlocal CRT Screening Wall

*`PROVEN (Lean 4)` + `MEASURED (Audited)` · Archived Outcome: **`PASS` (`4/4` Gates, `10/10` Checks, `5/5` Invariants, `32` Held-Out Worlds)** · Post-Run Certification: **`AUDIT PASSED WITH GUARDRAILS` (`0 P0 / 0 P1 / 3 P2`)***

## Overview

Frontier #3 of the Compact Polynomial-in-$\log M$ Classical Factoring Program, eliminating both prime-base smoothness sieves (`R-J24`) and binary carry chains (`R-J25`) to test compact `L = 36` living `Foundation.CLR` + `R-J23` reset gauge folds directly on the CRT product manifold $\mathbb{Z}/M\mathbb{Z} \cong \mathbb{Z}/p\mathbb{Z} \times \mathbb{Z}/q\mathbb{Z}$ across `16..36`-bit semiprimes:

- **Formal Spine (`PROVEN (Lean 4)`):** [`../crt_gauge_fold_proof/CrtGaugeFold.lean`](../crt_gauge_fold_proof/CrtGaugeFold.lean) (`6/6` declarations, `0 sorry`, `-DwarningAsError=true`, standard axioms only, pinned `Foundation` `73607b2f2ac580a25e2201ce3f4fbbdd2562142a`).
- **Pre-Registered Protocol:** [`PROTOCOL.md`](PROTOCOL.md)
- **Post-Run Review & Audit Guardrails:** [`POST_RUN_REVIEW.md`](POST_RUN_REVIEW.md)
- **Sealed Confirmatory Receipts:** [`../../../results/geometry_of_number/crt_gauge_fold/`](../../../results/geometry_of_number/crt_gauge_fold/) (`PIN = abe0afed375a18bf4219f42931446cdd865b3473`, `ARCHIVE = 79fa7a3035ea4dafb325c6286a60cd183022421f`)

## Quick Verification Commands

```bash
# 1. Verify Lean 4 formal spine (6 declarations, 0 sorry, standard axioms only)
python3 -B experiments/geometry_of_number/crt_gauge_fold_proof/check.py \
  --foundation <path-to-clean-foundation-checkout>

# 2. Run unit & exact invariant tests
python3 -B experiments/geometry_of_number/crt_gauge_fold/test_crt_gauge_fold.py

# 3. Verify archived SHA-256 receipts & recompute all gates/Holm p-values from per_world.jsonl
(cd results/geometry_of_number/crt_gauge_fold && shasum -a 256 -c receipts.sha256)
python3 -B experiments/geometry_of_number/crt_gauge_fold/score.py \
  results/geometry_of_number/crt_gauge_fold/per_world.jsonl --mode confirm

# 4. Run fast 6-world disjoint smoke check
python3 -B experiments/geometry_of_number/crt_gauge_fold/run.py --smoke
```
