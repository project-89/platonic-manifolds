# Post-Run Adversarial Audit Trail — `EXP-NEXT-19 (CONV-025, v1.1.0)`

**Date:** 2026-12-02  
**Auditor:** Fresh Independent Strictly Read-Only Cold Post-Run Adversarial Subagent (`EXP-NEXT-19 Cold Post-Run Adversarial Auditor`)  
**Audited Scope:** `PREREGISTRATION_EXP_NEXT_19_EXEC.md`, `bench_exp_next_19_spontaneous_organogenesis.py`, `audits/PRE_AUDIT_EXP_NEXT_19_2026-12-02.md`, `results/exp_next_19_spontaneous_organogenesis_results.json`, `results/FINDINGS_EXP_NEXT_19_SPONTANEOUS_ORGANOGENESIS_2026-12-02.md`.  
**Final Post-Run Certification:** **`PASS (0 P0 / 0 P1 / 0 P2)`** (Round 2)

---

## Round 1 Verdict: `FAIL (0 P0 / 1 P1 / 1 P2)`

*(Frozen confirmatory JSON `results/exp_next_19_spontaneous_organogenesis_results.json` certified **100% PASS with 0 defects** — no rerun required. Both items were isolated prose/rounding fixes in `FINDINGS`.)*

### Round 1 Findings Summary
- **`P0` Blockers:** `0`.
- **`P1-1` (`FINDINGS:162`):** Mechanistic note attributed the `9/800` `H3b` `AUTO DampedSafeBgHbar` abstentions to `h_bar` rising close to `0.96`. Direct deterministic replay of all 20 confirmatory `H3b` `AUTO` bodies proved `h_bar_state` stayed in `[0.8754, 0.8927]` (mean `0.8836`; `max_h_bar_seen` `[0.8913, 0.9066]`, mean `0.8979`), lowering supercritical ODE growth rate `theta_lit + g_drive * (h_cue - h_bar)` from `~+1.14` (at `static=0.85`) to `+0.794–+0.887` so `9/800` probes with low stochastic gap-rest amplitude stopped just shy of `theta_lit = 0.25` at `n_steps = 90` (e.g., `p_final = 0.2133` on `fold_idx = 0, idx = 48`, lighting to `1-lit, cos = 1.0000` by `n_steps = 120`).
- **`P2-1` (`FINDINGS:148`, `:5`):** `F1 Spontaneous Cross-Leakage` `SD` rounded to `4.62e-05` instead of exact `4.61e-05` (`4.6145958e-05`); provenance note on line 5 updated to distinguish frozen-JSON extraction from deterministic replay of tail-fold `H3b` ODE diagnostics.

---

## Round 2 Re-Verification Audit Report: `PASS (0 P0 / 0 P1 / 0 P2)`

**Final Certification Verdict:** **`PASS (0 P0 / 0 P1 / 0 P2)`**

### Round 1 Findings Closure Verification
1. **`P1-1` (`FINDINGS:162`) — VERIFIED CLOSED:** Exact deterministic-replay ODE mechanism documented (`h_bar_state in [0.8754, 0.8927]`, mean `0.8836`; `max_h_bar_seen in [0.8913, 0.9066]`, mean `0.8979`; supercritical growth rate `+0.794–+0.887` vs `~+1.14`; fixed `90`-step window stopping just shy of `theta_lit = 0.25`, lighting to `1-lit, cos = 1.0000` by `n_steps = 120`; `0` multi-lit and `0` wrong attractors). Every figure verified verbatim against direct replay.
2. **`P2-1` (`FINDINGS:148`, `:5`) — VERIFIED CLOSED:** Updated `SD` to exact `4.61e-05` (`np.std(leak_spontaneous, ddof=1) = 4.61459580811384e-05`); updated line 5 provenance wording accurately.
3. **Fold Cross-Reference Clarity (`FINDINGS:162-163`) — VERIFIED APPLIED:** Explicit `[1-based; JSON fold_idx = 2, 6, 10]` and `[1-based; JSON fold_idx = 17]` cross-references added.

### Machine-Verified Integrity & Recomputation Summary
- **Execution Lock & Cleanliness:** `head_pre == head_post == 72b0e69661168e652021db8c6d125aab3d5e7969`; `git_dirty_pre == False`, `git_dirty_post == False`; `zero_writes_to_foundation == True` (`Foundation HEAD = 77922a3ddee6a12ce9dc0f84d1853a28c83b7835`); `0` diff across all 18 earlier `zero_nn` modules vs `609118b`.
- **SHA-256 Locks (3/3 exact 64-hex matches on disk):** `d435_body.py` (`26f57a19118b8d6a...`), `zero_nn/spontaneous_organogenesis.py` (`abe4d76d69b80f96...`), `PREREGISTRATION_EXP_NEXT_19_EXEC.md` (`6368993cf18a3487...`).
- **Bit-Exact Confirmatory Replay:** Independent in-process `_execute_single_fold(0, "confirmatory_20fold_v19")` (`workers=1`) matched saved `workers=6` JSON `per_fold[0]` with **`0` diffs at `tol = 1e-15`**.
- **Full Recomputation from `per_fold`:** **`0` mismatches** across all `9/9` Holm-3 IUT hypotheses (`p_raw = 1.907e-06`, `p_holm = 5.722e-06`), all `27/27` conjunction subtests (`20/20` wins each), all `55,520` live `LivingMindS4Body` calls, and all 7 tables in `FINDINGS`.
- **AST, ML, Seed & PII Gates:** `0` AST `argmax`/sort violations across `2,169` lines of `d435_body.py` + all `5` physical functions; `0` ML imports; `all_disjoint = True` (`0` overlap vs `dry_run_v19`, `EXP-NEXT-17`, `EXP-NEXT-18`; `2,187` draws = `2,187` unique, `0` rogue seeds); `0` PII / local-path hits across all artifacts.
