# M3D-19 · Astra R2 Cold-Start Pre-Run Verification

**Reviewer:** Astra (`codex` / `gpt-6.3-astra`, `reasoningEffort: xhigh`, cold-start read-only)  
**Preregistration HEAD:** `4cb8f3afa4a06a0656a0fcc4165ccb6f75422c92`  
**Foundation HEAD:** `9cc45d6908cbe4944e436631ac2f9acaf7e82a65`  
**Independently Recomputed Bundle SHA-256:** `b0ba1102020a31e56e304212aa45f67e83ead505119b0e7d08de54e1ce2d7b92`  
**Lean SHA-256:** `fce55c6f98434d49eebf4dda85aa9d87efa288a9a78439b2477bf0dcac2b4683`  
**R2 Verdict:** **PASS — `0 P0 · 0 P1 · no remaining scientific blockers`**

---

## Independent Verification Summary

- **Unit tests:** `7/7 PASS` under `-B` and `7/7 PASS` under `-B -O`.
- **Historical Part-A `f0d0` genuine replay:** `14/14` arms PASS; `28/28` exact score comparisons (`max cosine diff = 0.0`); `70/70` recomputed archived aggregate comparisons PASS (`max err = 1.67e-16`).
- **Prescribed external work (P1-2):** Independently reconstructed across all four trajectories (`gain`, `rank0`, `frozrank`, `tieavg`) with maximum net-work discrepancy `3.55e-15` and exact terminal amplitude recovery.
- **Execution custody (P1-3, P1-4):** `6/6` manifests PASS (`70` unique verified inputs), `21/21` dependency files tracked and clean, all four missing-BLAS-thread checks reject execution, existing output directories and invalid replay-flag combinations rejected under both `-B` and `-B -O`.
- **Lean 4 (`lean/FullFieldLattice.lean`):** Compiled with `-DwarningAsError=true`, `0 sorry`, `0 admit`, `6/6` printed theorem declarations strictly on `[propext, Classical.choice, Quot.sound]`.
- **Non-blocking observations recorded:** (1) `assign_by_tie_avg_fast` matches assigned weights bit-for-bit across all 96 trajectory stages (returning `0.0` discrepancy on the no-tie fast path vs up to `3.45e-16` summation roundoff in reference); (2) historical `f0d0` dense equilibrium hits the 400-step budget (`final_rel_grad = 0.00717855`), explicitly accommodated as a finite-budget equilibrium approximation in `FULLFIELD_PROTOCOL.md` §1.2; (3) no B1/B2 predictive outcomes accessed prior to locked commit.
