# M3D-18 Pre-Run Verification — Round 2 (Astra)

**Reviewer:** Astra (`gpt-6.3-astra`, `reasoningEffort: xhigh`, read-only)  
**Date:** 17 December 2026  
**Verdict:** **PASS (0 P0 · 0 P1)** — Both R1 blockers closed. Evidence tier: `PRELIMINARY / EXPLORATORY` (`PROVEN (Lean 4)` for formal theorems under stated premises).

**Summary:** Both blockers are closed. The externally driven controls now enforce the same stepwise checks and account for the cost of maintaining changing bonds. The independent pilot reproduced the original findings. Proceed with the pre-run commit lock and local execution.

| Verification | Result |
|---|---|
| P1-1 certification | PASS — all 22 arm diagnostics retained, both `all_controls_certified=True`, zero bisections |
| P1-2 work accounting | PASS — all 10 affected cases match R1 to six decimals |
| Independent step-bound reconstruction | PASS — maximum error `5.71e-13` |
| Independent maintenance and net work | PASS — maximum error `2.84e-14` |
| P2-2 Lean tolerance corollary | PASS — `PROVEN (Lean 4)` under stated premises |
| Lean compilation | PASS — 5/5 theorems, standard axioms only, zero warnings and `sorry` |
| Unit tests | PASS — 5/5 in both `-B` and `-B -O` |
| Input integrity | PASS — 67 entries across 61 distinct paths |
| Workstation path leaks | PASS — zero |

All affected minimum bounds matched R1 to eight decimal places. Work differences were limited to floating-point roundoff, with maximum absolute difference `5.63e-14`.

The review used exclusively fold-0 draw-0 reference molecules. No held-out predictive endpoints were evaluated. No files were edited or committed. R2 closed; no further review round required.
