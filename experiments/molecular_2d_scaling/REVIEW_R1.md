## Story Emerging from the Data

The design separates the effect of adding structures from the effect of adding labeled neighbors. A gain at fixed supervision could reflect changes in descriptor scaling, graph neighborhoods or the anchor solution. The matched controls test whether adapting query edges contributes beyond those changes. Reuse of archived molecules limits conclusions to exploratory transfer.

**M2D-01 R1 — PASS for PRELIMINARY / EXPLORATORY execution after a clean commit.** No reachable P0 or P1 blockers found.

I verified all seven input hashes and reviewed the split logic, solver, controls, chart fitting, scoring and paired component resampling. The reviewed protocol SHA-256 is `ff1946097ff3b7274b31a3a1e7d05d0315f1454aae88d45bb6ebc5f26700080c`. This was a read-only review. I did not execute the sweep.

**P2, non-blocking**

- Capture wall time and peak RSS externally for the sweep and preserve them with the receipt hashes. `sweep.py` records neither.
- Report convergence and final gradients by size and dimension from the retained diagnostics. `analyze.py` currently pools them across the grid, which could obscure a width-dependent convergence problem.
