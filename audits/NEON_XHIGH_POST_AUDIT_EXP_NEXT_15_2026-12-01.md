# Cold Neon Xhigh Post-Run Adversarial Audit — `EXP-NEXT-15` (`CONV-021`)

- **Date:** `2026-12-01`
- **Target Artifacts:**
  - `experiments/exp_next_15_multimodel_harvesting/PREREGISTRATION_EXP_NEXT_15.md` (`v1.1.0`)
  - `results/exp_next_15_multimodel_harvesting_results.json` (`sha256:59446d4c7ebadde16868926ec9856399d1ddb18cecc89bc33c94227d6ed96f2b`)
  - `results/FINDINGS_EXP_NEXT_15_MULTIMODEL_HARVESTING_2026-12-01.md` (`v1.1.0`, `sha256:c446e07c81ba..`)
  - `audits/NEON_XHIGH_PRE_AUDIT_EXP_NEXT_15_2026-12-01.md` (`R2 PASS: 0 P0 / 0 P1 / 0 P2`)
  - Local gitignored Process 1 manifest (`cache/exp_next_15_traces_manifest.json`) and traces (`exp_next_15_{qwen3_4b,phi4_mini,gemma3_4b}_traces.jsonl`)
- **Audit Trajectory:** `R1 REMEDIATE (1 P0 / 3 P1 / 5 P2)` → `R2 REMEDIATE (0 P0 / 0 P1 / 1 P2)` → **`R3 PASS (0 P0 / 0 P1 / 0 P2)`**
- **Scope Integrity:** Zero defects were found in any experimental script, library code, Process 1 trace manifest, cryptographic lock chain, or frozen Process 2 results JSON (`sha256:59446d4c7eba..`). All findings across R1 and R2 were strictly transcription, invariant-reporting, or causal-note precision items inside `FINDINGS_EXP_NEXT_15_MULTIMODEL_HARVESTING_2026-12-01.md`, remediated cleanly to `v1.1.0` without re-running or touching frozen experimental outputs.

---

## Round 1 (R1) — Initial Cold Audit (`REMEDIATE: 1 P0 / 3 P1 / 5 P2`)

### Verified PASS Gates in R1 (Zero Defects)
1. **Cryptographic Provenance & Pre-Registration Integrity — PASS:**
   - `git_head_platonic_manifolds == c21d5599bb2fa2fc57938ce67c7f88820465d6bc` and `git_dirty_platonic_manifolds == False` verified in both Process 1 manifest and Process 2 results JSON, matching live `git rev-parse HEAD`.
   - All `8 / 8` SHA-256 locks verified byte-for-byte against files on disk (`preregistration_md`, `collector_py`, `bench_py`, `multimodel_geometric_harvesting_py`, `problems_json`, `trace_qwen3_4b`, `trace_phi4_mini`, `trace_gemma3_4b`).
   - Frozen results JSON SHA-256 verified: `59446d4c7ebadde16868926ec9856399d1ddb18cecc89bc33c94227d6ed96f2b`.
   - All `16 / 16` mandatory boolean audits passed (`all_mandatory_audits_passed == True`, `cross_process_parser_mismatches == 0`, `zero_ml_imports == True`, `20/20` valid folds across all 5 Family 2 checks, `sm_telescoping_err <= 3.91e-14 < 1e-12`, `max_orth_err <= 9.88e-15 < 1e-13`, `max_assoc_err <= 9.89e-16 < 1e-13`, `max_abelian_comm <= 8.31e-15 < 1e-13`, `max_base_drift_gated == 0.0`, `constant_collapse_max_coherence == 0.0`).
   - All 4 Holm-3 families + IUT effective-p values independently recomputed from `results.json` — exact match (`9 / 12` PASS).
2. **Post-Hoc Diagnostics (§4.2) — PASS (100% Independently Verified):**
   - Exact $2^{20}$ paired Wilcoxon tests for `unweighted_pooled_multidonor` (`73.33%`) independently recomputed from `fold_accs`: vs. `harvested_winner_mosaic` (`+10.56 pp`, `11/5/4`, `p_raw = 1.54e-02`), vs. `Z_CC(Qwen3-4B)` (`+17.78 pp`, `16/3/1`, `p_raw = 1.37e-04`), vs. `Z_CC(Phi-4-mini)` (`+25.56 pp`, `16/4/0`, `p_raw = 3.05e-05`), vs. `Z_CC(Gemma-3-4B)` (`+27.22 pp`, `17/2/1`, `p_raw = 3.81e-05`), vs. `Qwen3-4B MC6` (`+28.70 pp`, `17/1/2`, `p_raw = 1.91e-05`), vs. `Gemma-3-4B MC6` (`+38.98 pp`, `20/0/0`, `p_raw = 1.91e-06`), vs. `Phi-4-mini MC6` (`+44.91 pp`, `20/0/0`, `p_raw = 1.91e-06`).
   - Cross-company wrong-output decorrelation independently recomputed directly from cached `train` traces: `D1` ($S_3$) `34 / 145 = 23.4%` same wrong state (`76.6%` decorrelated); `D3` ($D_4$) `53 / 124 = 42.7%` same wrong state (`57.3%` decorrelated).
3. **Zero-NN Framing, Null Candor & Privacy Scan — PASS:**
   - All 3 honest nulls/refutations (`H3a`, `H3c`, `H4c`) reported transparently with strict separation of confirmatory vs. post-hoc findings; `0` PII/path leaks.

### R1 Findings (All Inside `FINDINGS` `v1.0.0`)
- **`P0-1` (L35–40, L42, L44–45):** 9 of 12 reported 95% bootstrap CIs in Table 2 deviated from frozen `results.json` (`ci95_lo`, `ci95_hi`).
- **`P1-1` (L26, L48, L87):** 5 cited numerical invariants understated exact maxima (`sm_telescoping_err`: `1.60e-14` routed / `3.91e-14` prefix-unweighted; `max_orth_err`: `9.88e-15`; `max_abelian_comm`: `8.31e-15` in both summary note and Table 3.3).
- **`P1-2` (L43):** Table 2 `H3c` parenthetical stated `Abelian/Shuf 20/0/0` instead of `Abelian 20/0/0, Shuf 19/0/1`.
- **`P1-3` (L130):** `D3` `step_shuffled` (`56.67%`) vs. `winner_mosaic` (`55.00%`) transparency note omitted `Gemma-3-4B`'s noisy reflection generators on the `32/60` (`53.3%`) genuinely order-sensitive `D3` sequences (`flip_h = 40.4%`, `flip_v = 53.8%` vs. `turn_cw = 92.8%`, `turn_ccw = 90.2%`, collapsing `flip_v` toward a pure side-flip commuting with rotations on `6/8` modal states vs. `0/8` in true $D_4$, alongside `28/60 = 46.7%` exact $D_4$ order-invariance under `shuffle_steps_seed = 15399`).
- **`P2-1` (L14):** Combined 450-prompt `Phi-4-mini` truncation rate `3/450 = 0.67%` rounds to `0.7%` (`0.0%–0.7%`).
- **`P2-2` (L48):** Individual mandatory boolean audits total `16 / 16` (`17` double-counted `all_mandatory_audits_passed`).
- **`P2-3` (L127):** `prefix_unweighted_multimodel_270` had `0` OOV (`D2 = 55.0%` resulted from sparse transition sampling: `25` vs. `56` `Qwen3-4B` `D2` calls); only `uniform_rand20` had rare OOV.
- **`P2-4` (L128):** Clarify `D3` `tau` ratios (`Gemma 0.3304` = `12.0×` over `Qwen 0.0275`, `4.9×` over `Phi 0.0676`, `77.7%` of total `D3` precision weight).
- **`P2-5` (L72):** Use serialized JSON key `non_trivial_gate` (`0.758 vs. 1.000`) instead of local variable name `gauge_gate`.

---

## Round 2 (R2) — Verification Pass (`REMEDIATE: 0 P0 / 0 P1 / 1 P2`)

- **Closed:** `P0-1`, `P1-1`, `P1-2`, `P1-3`, and `P2-1`–`P2-5` (`0` regressions).
- **Single Remaining Finding (`P2-R2-1`, L39):** `H2a` `ci95_lo` reported `+0.0798` from double-rounding `0.079750`; exact full-precision value in `results.json` L368 is `0.07974995866610934` → exact 4dp value is `+0.0797`.

---

## Round 3 (R3) — Final Certification (`PASS: 0 P0 / 0 P1 / 0 P2`)

- **Final Verdict:** **`PASS (0 P0 / 0 P1 / 0 P2)`**
- **Certified Findings Report:** `results/FINDINGS_EXP_NEXT_15_MULTIMODEL_HARVESTING_2026-12-01.md` (`v1.1.0`, `sha256:c446e07c81ba..`)
- **Frozen Results JSON:** `results/exp_next_15_multimodel_harvesting_results.json` (`sha256:59446d4c7eba..`, untouched)
- **Verification Summary:**
  1. **`P2-R2-1` CLOSED:** `FINDINGS` L39 now reads `[+0.0797, +0.1263]`, matching `results.json` L368–369 verbatim to 4 decimal places.
  2. **100% Programmatic Numeric Parity:** All `12 / 12` Table 2 rows (`108 / 108` checked fields) have `0` mismatches against `results.json`, along with all invariants, Tables 3.2–3.4, §4.2 post-hoc Wilcoxon diagnostics, cross-company error decorrelation counts (`34/145`, `53/124`), and the `D3` `step_shuffled` mechanistic note.
  3. **Cryptographic Provenance & Pre-Registration Integrity:** `git_head_platonic_manifolds == c21d5599bb2fa2fc57938ce67c7f88820465d6bc`, `git_dirty_platonic_manifolds == False` in both Process 1 and Process 2, all `8 / 8` SHA-256 locks + frozen results JSON SHA-256 intact, and `16 / 16` mandatory audits (`all_mandatory_audits_passed == True`) verified.
  4. **Epistemic Hygiene & Zero-Leak Scan:** Zero-AI / Zero-NN / Pure Physics & Geometry framing intact; honest candor on all 3 nulls/refutations (`H3a`, `H3c`, `H4c`) and clear separation of confirmatory (`9/12` PASS) vs. post-hoc findings; `0` PII/path leak matches across all 5 audited files.
