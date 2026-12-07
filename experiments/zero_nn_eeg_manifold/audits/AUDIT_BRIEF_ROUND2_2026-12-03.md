# Cold Read-Only Round-2 Adversarial Audit Brief (`2026-12-03`)

You are conducting a **cold, independent, read-only Round-2 scientific & formal-methods adversarial audit** of the remediated `experiments/zero_nn_eeg_manifold/` track after BOTH Round-1 referees (**Opus 5.5** and **Fresh Neon**) issued `BLOCK`.

**Your mission:** Verify with zero charity whether EVERY Round-1 `P0` and `P1` blocker has actually been fixed cleanly — AND hunt ruthlessly for any remaining bugs, leakage, misreported figures, overstated claims, or weak/vacuous proofs in the v2 deliverables!

**Strict Rules:**
- **READ-ONLY:** Do NOT modify any files.
- Verify every number directly against the raw `.json` receipts, `.lean` source, `LEAN_BUILD_AXIOM_RECEIPT.txt`, and `.py` scripts — NEVER trust prose in `.md` reports without checking the underlying receipt.

## Files to Audit (All inside `platonic-manifolds/experiments/zero_nn_eeg_manifold/`)

1. **Round-1 Verbatim `BLOCK` Audits (Check Every Blocker Was Addressed):**
   - `audits/OPUS55_ADVERSARIAL_AUDIT_EEG_BCI_2026-12-03.md`
   - `audits/NEON_ADVERSARIAL_AUDIT_EEG_BCI_2026-12-03.md`
2. **Reconciled v2 Reports (Check 100% Verbatim Receipt Traceability):**
   - `FINDINGS_DEPTH_ANATOMY_AND_PUBLIC_BENCHMARKS_2026-12-03.md`
   - `FAILURE_EDGES_AND_EXPERIMENTAL_PROTOCOL_2026-12-03.md`
3. **Hardened Lean 4 Failure-Edge Module v2 (`20` Theorems) & Verbatim Build/Axiom Receipt:**
   - `lean_edges/FailureEdgeTheorems.lean`
   - `lean_edges/LEAN_BUILD_AXIOM_RECEIPT.txt`
4. **Remediated Muse Studio Engine v2 & Invariant Test Suite:**
   - `muse_studio/muse_engine.py`
   - `muse_studio/server.py`
   - `muse_studio/static/index.html`
   - `muse_studio/test_muse_engine_invariants.py`
5. **Pre-Registered Clean Re-Run Scripts & Raw JSON Receipts:**
   - **Tang v2 (`Pilot F4c`):** `run_pilot_f4c_tang_preregistered_clean.py` + `results_pilot_f4c_tang_preregistered_clean.json`
   - **Kunz v2 (`Pilot F3c`):** `run_pilot_f3c_kunz_preregistered_causal.py` + `results_pilot_f3c_kunz_preregistered_causal.json`
   - **Causal Norm & Depth Control (`Pilot D3E`):** `run_pilot_d3e_causal_norm_and_depth_control.py` + `results_pilot_d3e_causal_norm_and_depth_control.json`
   - **Automated Receipt Gate:** `verify_receipts_and_invariants.py`

## Required Round-2 Audit Output Structure
1. **Verdict:** `PASS`, `PASS WITH MINOR CAVEATS`, or `BLOCK` (explicitly state whether every Round-1 P0 is cleared).
2. **Round-1 P0/P1 Closure Matrix:** Mark each Round-1 blocker `CLOSED`, `PARTIALLY CLOSED`, or `STILL OPEN` with exact file/line evidence.
3. **Any Remaining P0 Blockers / P1 Gaps / P2 Polish Issues** newly introduced or still unresolved in v2.
4. **Assessment of Lean 4 v2 (`20` Theorems):** Evaluate mathematical depth, non-vacuity, and fidelity to the 6 physical failure edges (note whether the SHA256 + `EXIT_CODE=0` + `0 sorryAx` + 20/20 axiom receipt closes P0-6 cleanly).
5. **Assessment of `muse_engine.py` v2:** Check whether all `M1–M11` and `Neon #1–6` bugs are cleanly eliminated and whether any subtle live-evaluation defects remain.
