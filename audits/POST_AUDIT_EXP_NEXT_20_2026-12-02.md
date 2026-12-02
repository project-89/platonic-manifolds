# EXP-NEXT-20 (CONV-026, v1.0.2) — Independent Cold Post-Run Adversarial Audit Trail

- **Date:** 2026-12-02
- **Experiment:** `EXP-NEXT-20` (`CONV-026`, `zero_nn v0.15.0`)
- **Auditor:** Independent Cold Read-Only Post-Run Adversarial Auditor (`self`, conversation `59f3ecf8`)
- **Final Post-Run Verdict:** **`PASS (0 P0 / 0 P1 / 0 P2)`** (Round 1 `0 P0 / 0 P1 / 2 P2` -> Round 2 `0 P0 / 0 P1 / 0 P2`)
- **Sealed Confirmatory Artifacts Verified:**
  - `results/exp_next_20_10k_oscillators_results.json` (`238,258` bytes, SHA-256 `cf0bad06b3dfe20bbe351790c052ac4a2fbcbeea741cd2cb5394e2a223526b63`)
  - `results/FINDINGS_EXP_NEXT_20_10K_OSCILLATORS_2026-12-02.md` (SHA-256 `81228aca51b2a1329eedc3f796dccd1b6771385cb1746818491045c28474824f`)
  - Locked Pre-Run Commit: `platonic-manifolds @ 661542b524a1bf74349dc7fdb739e67cfc23bb11` (`git_dirty_pre = False`, `git_dirty_post = False`, `zero_writes_to_foundation = True`)

---

## Round 1 Verdict & Findings

**VERDICT: `FAIL (0 P0 / 0 P1 / 2 P2)`**

### P0 Findings (0)
None.

### P1 Findings (0)
None. All frozen confirmatory data, SHA-256 locks, zero-`argmax`/zero-ML/seed/PII audits, `29/29` exact paired Wilcoxon subtests, `9/9` Holm-3 IUT PASS verdicts (`20/20` fold wins on every single subtest, `p_raw = 1.907e-06`, `p_holm = 5.722e-06`), `131/131` summary fields, `131,200` live read-only `Foundation` S4 calls, bit-exact Fold 0 replay (`259` numeric fields, `max_abs_diff = 0.0`, `0` diffs), Fold 5 & Fold 16 `H3b` tail-fold replays, and 20-fold `H1c` gated `0-lit` replays passed independently with zero discrepancies.

### P2 Findings (2 — Report Formatting & Provenance Scope Only)
1. **P2-1 (`results/FINDINGS_EXP_NEXT_20_10K_OSCILLATORS_2026-12-02.md:105`):** Unescaped `||` norm bars inside a backtick code span (`max_c ||V_c^T k_i||^2`) parsed as extra GFM table delimiters in a 3-column table; required replacing with Unicode norm bars (`max_c ‖V_c^T k_i‖^2`), LaTeX, or escaped pipes.
2. **P2-2 (`results/FINDINGS_EXP_NEXT_20_10K_OSCILLATORS_2026-12-02.md:5,95`):** Provenance line (`Line 5`) cited deterministic replay for `H3b` `2/720` abstentions but omitted `H1c` gated `1,417/1,440` `0-lit` (`0` multi-lit) shock quarantine (independently verified by auditor's 20-fold `H1c` replay: `shock_0lit = 1,417`, `shock_1lit = 23`, `shock_multi = 0` on both Spontaneous and Oracle; `unshock_multi = 0`). Optional clarity polish on `Line 18`: qualify `min = 291` as `>85%-pure oscillators`.

---

## Round 2 Verdict & Independent Verification Matrix

**VERDICT: `PASS (0 P0 / 0 P1 / 0 P2)`**

| Verification Gate | Independent Result | Status |
|---|---|---|
| **P2-1 (`FINDINGS:105`)** | Replaced with Unicode norm bars `` `max_c ‖V_c^T k_i‖^2` `` (`4` unescaped `|` delimiters, `3` columns); all `101` Markdown table rows verified: **`0` pipe/column errors, `0` stray tabs** | **CLOSED / PASS** |
| **P2-2 (`FINDINGS:5,95` + `L18`)** | `Line 5` explicitly cites both `H3b` `2/720` abstentions and `H1c` gated `1,417/1,440` `0-lit` (`0` multi-lit) shock quarantine as replay-verified; `Line 18` clarified to `` `min = 291` `>85%`-pure oscillators `` | **CLOSED / PASS** |
| **Immutable Pre-Run Lock & Zero Upstream Writes** | `head_pre == head_post == 661542b524a1bf74349dc7fdb739e67cfc23bb11`; `git_dirty_pre = False`, `git_dirty_post = False`; `git diff` empty; `zero_writes_to_foundation = True` (`d435_body.py` SHA-256 `26f57a19118b8d6a...` exact match) | **PASS** |
| **5-Way SHA-256 Lock Match** | `d435_body.py`, `zero_nn/hierarchical_npd_10k.py`, `zero_nn/spontaneous_organogenesis.py`, `PREREGISTRATION_EXP_NEXT_20_EXEC.md`: **4/4 exact 64-hex match** across disk, JSON, `PRE_AUDIT`, parity receipt, and `FINDINGS` | **PASS** |
| **Zero-`argmax`, Zero-ML, Seed & PII Audits** | `2,169` lines (`d435_body.py`) + `12` physical fns (`0` violations); `0` banned ML imports; `0` seed overlap across `dry_run_v20`, `EXP-NEXT-17/18/19`; `3,109` draws / `0` rogue; `0` PII hits; `0` NaN/Inf | **PASS** |
| **Independent Statistical & Summary Recomputation** | All `29` exact paired Wilcoxon tests (`20/20` wins, `p_raw = 1.907e-06`), `9/9` Holm-3 IUT PASS (`p_holm = 5.722e-06`), `29/29` ULP-safe margins, `131/131` summary fields, and `131,200` S4 calls recomputed from `per_fold`: **`0` discrepancies (`tol = 1e-12`)** | **PASS** |
| **Bit-Exact Independent Fold 0 Replay** | `_execute_single_fold(0, "confirmatory_20fold_v20")` (`416.85 s`, single worker) vs `per_fold[0]`: **`259` numeric fields compared, `max_abs_diff = 0.0`, `0` diffs** | **PASS** |
| **Tail-Fold & `H1c` `0-lit` Deterministic Replays** | **Fold 6 (`fold_idx = 5`, `idx = 55`):** `n_lit = 0, t_stop = 180, p_max = 0.129090, h_bar = 0.930016` -> `n_steps = 240: 1-lit, cos = 1.000000`. **Fold 17 (`fold_idx = 16`, `idx = 155`):** `n_lit = 0, t_stop = 180, p_max = 0.191477, h_bar = 0.931115` -> `n_steps = 240: 1-lit, cos = 1.000000`. **All 20 folds `H1c` gated:** Spontaneous `1,417` `0-lit` / `23` `1-lit` / `0` multi-lit; Oracle `1,417` `0-lit` / `23` `1-lit` / `0` multi-lit | **PASS** |

**Certification:** `EXP-NEXT-20` (`CONV-026`, `v1.0.2`, `zero_nn v0.15.0`) is certified **`PASS (0 P0 / 0 P1 / 0 P2)`** and cleared for final documentation sync and local sealing commit.
