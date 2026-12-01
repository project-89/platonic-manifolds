---
# PROJECT 89 DOCUMENT METADATA
doc_id: audit-neon-xhigh-exp-next-14-001
version: 1.0.0
last_updated: 2026-12-01
status: remediated
author: Antigravity (Cold Neon Xhigh Post-Run Adversarial Auditor)
contributors:
  - Michael Sharpe

# DOCUMENT RELATIONSHIPS
parent_docs:
  - doc_id: findings-exp-next-14-gauge-capital-001
    relationship: audits
  - doc_id: prereg-exp-next-14-gauge-capital-equivariance-exec-001
    relationship: verifies
child_docs: []
related_docs: []

# CONTENT CLASSIFICATION
domain: intelligence
sub_domain: adversarial_audit
keywords: exp_next_14, conv_020, neon_xhigh_audit, post_run, zero_nn, lean4, provenance

# SYNCHRONIZATION
last_sync: 2026-12-01
sync_notes: Cold Neon Xhigh Post-Run Adversarial Audit R1 for EXP-NEXT-14 (CONV-020, zero_nn v0.9.0). Verdict: REMEDIATE (0 P0 / 3 P1 / 3 P2 — text-only precision fixes in FINDINGS v1.0.0; 100% PASS on provenance, 9/9 SHA-256 lock chain, zero leaks, and all 12/12 confirmatory statistics with zero re-runs required).
---

# Post-Run Cold Adversarial Audit Report (R1) — `EXP-NEXT-14` (`CONV-020`, `zero_nn v0.9.0`)

## Verdict: `REMEDIATE` (**0 P0 / 3 P1 / 3 P2**)
- **Execution, Provenance Lock, Raw JSON & All `12/12` Confirmatory Statistics:** **SOLID PASS (0 P0 — ZERO re-runs required).**
- **Remediation Scope:** Text-only precision fixes in `FINDINGS_EXP_NEXT_14_GAUGE_CAPITAL_2026-12-01.md` (`3 P1`, `3 P2`).

---

## 1. End-to-End Provenance, Lock & Privacy Verification (`PASS`)
- **Bit-for-Bit SHA-256 Lock Chain (`9/9` EXACT MATCHES):**
  - `PREREGISTRATION_EXP_NEXT_14_EXEC.md`: `6a7ee59bc19064a642a5956ed95a42f2d7115de42029d5d333197d0f2707eb9c` — matches git blob `ffd18013f`, Process 1 manifest, Process 2 JSON, and `FINDINGS`.
  - `collect_exp_next_14_traces.py`: `fbb44a4653f4469c1031b86ceeb4b48074d03297894b51e93698f47f1629c587` — matches git blob `ffd18013f`, Process 1 manifest, and `FINDINGS`.
  - `bench_exp_next_14_gauge_capital.py`: `fd8d7a4bddd5415a0b872d020e90e9d4a9669e6df6cce35696d7ed12d7ea76d3` — matches git blob `ffd18013f`, Process 1 manifest, Process 2 JSON, and `FINDINGS`.
  - `cache/exp_next_14_traces_manifest.json`: `705ec4b39cf2d7814cdf113f202c4595ba193bac07a368a15a2c2905e7b0fa2f` — matches Process 2 JSON and `FINDINGS`.
  - `cache/exp_next_14_problems.json`: `d6023c989ef6bf2a43a7ae02137c05c62ff74cdc0913151b4b863b111dc4e671` — matches Process 1 manifest and `FINDINGS`.
  - `cache/exp_next_14_traces_qwen3_4b.jsonl`: `3465c0da2dc51206d9720e4aefb20353f55e14fdf329fdc6175842336d913724` — matches Process 1 manifest and `FINDINGS`.
  - `cc_dirjw_p05_80st_s911.npz`: `6af4d4fe8284c5ab25aafa802908a9b9cace9bd12f59890b4846b50a0ff686e0` — matches Process 2 JSON.
- **Git Commits & Zero-NN Library:**
  - `wayfaring @ ffd18013fc3b2eb2f6a0e69f5e9c923957cad728` (zero tracked diff in `experiments/geometric_intelligence_transfer/`).
  - `platonic-manifolds @ 491dbf2ea22c88c1622b3264a8826b33b02abc95` (`dirty = False`, `version = "0.9.0"`, `64/64` `pytest` PASS, pure NumPy/stdlib imports in `zero_nn/gauge_coherence_capital.py`).
  - `foundation @ 110b73cbc64055d7b2652081b4898958244a2b99` (both `ba83b3b50` and `76a373139` verified ancestors; `exp/lean-m26-unified-ascent @ de06157ad`).
- **Freshness & Disjointness:** Verified `540` problems & `540` traces (`max_diff = 0.00e+00` vs. manifest split stats), `0` overlap in `D1` names/objects vs. `EXP-NEXT-13`, and `0/180` test prompt overlap vs. `EXP-NEXT-13`.
- **Path / Username Leak Scan:** **0 matches** for local absolute home paths or usernames across all prereg, findings, results JSON, manifest, and script files.

---

## 2. Independent Statistical & Numeric Reconciliation (`PASS` on All `12/12` Table Cells)
- Independently recomputed all `4` Holm-3 adjustments, all `6` IUT `max-p` conjunctions and binding subtests, all `12/12` confirmation predicates, exact $2^m$ paired Wilcoxon tests from stored fold arrays (`H3a`, `H4b`, `H4c`), and `H4a` strictly out-of-fold partitioning directly from raw traces (`nc = 459, ni = 492, ns = 63`; fold-mean `0.719635 vs. 0.152950`, pooled `0.723577 vs. 0.152505`).
- Every table cell, confidence interval, W/T/L count, audit invariant, and `EXP-NEXT-13` historical reference matches raw JSON/manifest to stated precision.
- Scientific candor checks **PASS** (`coupled_base_fiber` explicitly framed as isolated Exp 24A Theorem 4b ablation alongside data-fitted `joint_o24_procrustes_diag`; `D1`/`D3` $\eta = 1/2$ cliff boundaries, `eq_cons`, and `oov_eval_lookups` candidly reported; pure analytical coherence-geometry framing preserved throughout).

---

## 3. Graded Findings Requiring Text Remediation (`0 P0 / 3 P1 / 3 P2`)

### P1 — Factual / Citation Precision Items (`FINDINGS_EXP_NEXT_14_GAUGE_CAPITAL_2026-12-01.md`)
1. **`P1-1` — Non-Existent Backticked Lean 4 Identifiers (L147–149):** Replace shorthand names `abelian_gauge_capital_zero`, `filler_transparency`, and `base_fiber_commutation` with the exact kernel-checked `Foundation @ 110b73cbc` declarations:
   - Module 25 Thm 3: `gaugeSector_coherenceCapital_nonabelian_separation` (part `(c)`)
   - Module 25 Thm 4a & 4b: `filler_transparency_and_subspace_factored_gauge_fold` (part `(a)` trailing filler-transparency; parts `(b)/(c)` `blockDiagIdRot` base-fiber factorization)
   - Also cite exact names for Thm 6e-ii (`unified_space_gauge_density_coherence_capital_and_intelligence_flux`), Module 26 Thm 1 (`gaugeSector_metriplectic_ascent_and_selfDual_su2_crystal`), and Module 26 Thm 2b (`unified_space_gauge_metriplectic_ascent_and_capital_legality`).
2. **`P1-2` — Overstated `git_dirty_wayfaring = True` Scope (L60):** Clarify that inside `experiments/geometric_intelligence_transfer/`, `0` tracked files are modified (only untracked caches, logs, results, and findings), whereas repo-wide `git_dirty_wayfaring = True` also includes unrelated parallel-session changes elsewhere in `wayfaring`.
3. **`P1-3` — Omitted `val` Split Floor in Step-Parse Range (L58):** Change `98.5%–99.1%` to **`96.8%–99.1%`** (`98.5% train / 96.8% val / 99.1% test`).

### P2 — Minor Numerical / Mechanistic Precision Items (`FINDINGS_EXP_NEXT_14_GAUGE_CAPITAL_2026-12-01.md`)
4. **`P2-1` — Runtime Attribution (L37, L59):** Distinguish `38.8s` JSON compute elapsed (`elapsed_sec = 38.78s`) from `40.2s` total wall time including git provenance subprocesses and JSON write.
5. **`P2-2` — Global `455` vs. `D2`-Specific `2` Dropped Transitions in `eq_consistent` Diagnostic (L135):** Clarify that `455` transitions were dropped globally (`243 D1, 2 D2, 210 D3`), where dropping the single `1`-vs-`1` tie on `(add3, -7)` removed the sole training observation of `-7 -> -4` and flipped `6/60` (`-10.0 pp`) `D2` test problems (`||R_full - R_cons||_F = 0.886` on `add3`, `0.000` on the other 3 moves).
6. **`P2-3` — `Foundation @ 110b73cbc` Registry Node-Count Nuance (L52):** Note `2,604` live Lean nodes (`ba83b3b50`; `generated/registry.yaml @ 110b73cbc` still reported `2,598` prior to Module 25 view refresh).

---

## 4. Closure Condition
Remediate `P1-1..3` and `P2-1..3` in `FINDINGS_EXP_NEXT_14_GAUGE_CAPITAL_2026-12-01.md` (`v1.1.0`) and re-verify in R2 to advance cleanly to **`PASS (0 P0 / 0 P1 / 0 P2)`**.
