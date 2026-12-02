# Pre-Run Adversarial Audit Trail — `EXP-NEXT-21` (`CONV-027`, `v1.0.1`, `zero_nn v0.16.0`)

**Date:** 2026-12-02  
**Auditor:** Independent Cold Read-Only `self` Subagent (`86732786-ac70-42f5-b859-3414c1d7a2f0`)  
**Final Verdict:** **PASS (`0 P0 / 0 P1 / 0 P2`)**  
**Cleared For:** Clean Pre-Run Lock Commit & Single Blind 20-Fold Confirmatory Battery (`--confirmatory --workers 6`)

---

## Round 1 — Initial Pre-Run Audit (`EXP-NEXT-21 v1.0.0`)

**VERDICT: HOLD / REVISE BEFORE PRE-RUN LOCK (`0 P0 / 2 P1 / 3 P2`)**

Overall scientific soundness is **strong** (`0 P0`): zero leakage, zero oracle cheating, zero circularity, exact SHA-256 receipt integrity, bit-exact `w=1` vs `w=2` parity independently reproduced in-memory (`0` diffs across all fold & Holm-3 IUT metrics), zero diff on all 20 earlier `zero_nn` modules, literal `0` `argmax`/sort violations across all 5,009 upstream lines + `zero_nn/continual_thought_and_sleep.py`, zero ML imports pre/post-run, and `5/5` unit tests passing. However, I found **2 P1** and **3 P2** issues that should be resolved (or explicitly documented) before the pre-run lock commit and blind 20-fold confirmatory run.

### Findings (Round 1)
- **P0:** None (`0 P0`).
- **[P1-1] Degenerate `SO(12)` Reflexive Self-Loop Plane-Stride Bug (`zero_nn/continual_thought_and_sleep.py:L262-L266, L303-L304`):** `run_continual_inner_monologue` initialized `self_cur = [1, 0, ..., 0]` while `step_free_running_inner_monologue` rotated disjoint planes `(2 * step_index) % d_s`, leaving 10/12 coordinates permanently zero and 12/15 steps identity no-ops.
- **[P1-2] Recall-vs-Gate Confounding in `H2b`/`H2c` `linear_matched_gate` (`bench:L868-L875, L905-L938`):** `linear_matched_gate` changed both gate (`‖W_lin @ q‖`) and spoken vector (`W_lin @ q`), missing a pure gate-only `linear_norm_on_s6` control applying `lin_top_m` directly to S6's open-recall vector `y_o`.
- **[P2-1] `PureNumPyCSC.rmatvec` Cross-Column Cancellation (`continual_thought_and_sleep.py:L143-L157`):** Prefix-sum subtraction (`np.cumsum`) suffers cancellation on mixed-scale columns (`1e12` vs `1e-4`); replace with per-column `np.add.reduceat`.
- **[P2-2] Minor Prereg-vs-Code Precision Gaps:** Document `min(90 / max(t_stop, 20), 1.5)` + mechanism note; add Mezzadri QR `sign(diag(R))` fix for exact Haar measure on `O(64)` vault transfer; list `F3_DEV_NOISE_STD = 0.025`; match within-day derangement wording for `sleep_corrupted_archive`.
- **[P2-3] Physical Invariants Logged-Only + Dead OOD RNGs:** Make `all_outer_drifts_zero` and `max_f1_self_norm_err < 1e-12` fail-closed (`RuntimeError`), gate `H1c` pass explicitly on `max_f1_outer_drift == 0.0`, score all-3-steps `0-lit` silence in `H1c`, and remove unused `rng_ood_g`/`rng_ood_o`.

---

## Round 2 — Re-Audit After Fixes (`EXP-NEXT-21 v1.0.1`)

**VERDICT: PASS (`0 P0 / 0 P1 / 0 P2`)**

Cleared for pre-run lock commit and blind 20-fold confirmatory run (`--confirmatory`). Every Round 1 finding (`2 P1 / 3 P2`) has been independently verified fixed from source, tests, AST, SHA-256 locks, and live in-memory bit-exact parity reproduction with zero regressions and zero remaining issues.

### Independent Verification of All 5 Fixes
1. **P1-1 (`SO(12)` Reflexive Self-Loop) — VERIFIED FIXED:** `zero_nn/continual_thought_and_sleep.py:L261-L264, L301-L302` initializes `self_cur = np.full(d_s, 1.0 / np.sqrt(float(d_s)))` on $S^{11}$ and rotates overlapping cyclic Givens planes `p0 = int(step_index) % max(d_s, 2)`, `p1 = (p0 + 1) % max(d_s, 2)`. Verified by 13-step live unit test (`|st[-1]| > 1e-9`, all step deltas `> 1e-3`, `max_self_norm_err = 2.22e-16`).
2. **P1-2 (Pure Gate-Only `linear_norm_on_s6` Confirmatory Control) — VERIFIED FIXED:** Added `prec_lin_on_s6`, `util_lin_on_s6`, and `surp_lin_on_s6` as full confirmatory Holm-3 IUT conjunction subtests in `H2b` (`>= +0.15` prec, `>= +0.10` util) and `H2c` (`>= +1.5` nats). Exact 1-to-1 match across all 9 hypotheses / 37 subtests and `WILCOXON_KEYS` (`37 == 37`). Dry-run `s6_gate` beats gate-only `linear_norm_on_s6` by `+0.250` prec, `+0.1875` util, and `+4.433` nats.
3. **P2-1 (`PureNumPyCSC.rmatvec` Per-Column `add.reduceat`) — VERIFIED FIXED:** Replaced prefix-sum subtraction with `np.add.reduceat(prods, self.indptr[:-1][non_empty])`; independently stress-tested on consecutive empty columns + mixed-scale `1e12 / 1e-5` (`rmatvec_err = 0.000e+00`).
4. **P2-2 (Prereg & Mezzadri-Haar QR Precision) — VERIFIED FIXED:** Exact Mezzadri QR `sign(diag(R))` fix applied for Haar `O(64)`; prereg explicitly documents `min(90 / max(t_stop, 20), 1.5)`, within-day derangement, `F3_DEV_NOISE_STD = 0.025`, and Mezzadri-Haar `O(64)`.
5. **P2-3 (Fail-Closed Physical Invariants & Clean F1 OOD) — VERIFIED FIXED:** `all_outer_drifts_zero` and `max_f1_self_err < 1e-12` fail closed (`RuntimeError`); `H1c["pass"]` gates on `max_f1_outer_drift == 0.0`; dead `f1_ood_gated`/`f1_ood_open` keys removed; `H1c` scores all-3-steps `0-lit` silence.

### Final Lock Integrity, Purity, Seed & Parity Checks
- **7/7 SHA-256 Locks (`receipts/exp_next_21_v101_dry_run.json`):** Exact 64-hex match on `d437_body_py` (`785498adcdfb66cd...`), `foldcore_vault_py` (`3831009c7b402a38...`), `portable_o_d_codec_py` (`8025bfbf46f9cc54...`), `cc_atlas_npz` (`6af4d4fe8284c5ab...`), `continual_thought_and_sleep_py` (`76d1f865c7425763...`), `preregistration_md` (`3e8261dc92811e43...`), `benchmark_py` (`f5dc038b43eae182...`).
- **Parity Receipt Lock (`receipts/exp_next_21_v101_parity_check.json`):** `sha256(exp_next_21_v101_dry_run.json) == 5cf86c84a6f6880187107a0cf48c0190313181fa45f18942663a0dccd6c603b0`; `760` numeric fields checked, `max_abs_diff = 0.0`, `bit_exact = True`. Independently reproduced in-memory (`0` fold diffs, `0` Holm-3 IUT diffs).
- **AST Purity & Zero-ML:** Whole-file AST check on `zero_nn/continual_thought_and_sleep.py` (`imports=['__future__', 'numpy', 'typing']`, `0` asserts, `0` `argmax`/sort) + all `5,009` upstream lines (`0` asserts, `0` `argmax`/sort); `0` ML imports; `0` PII hits.
- **Seed Ledger:** `n_dry = 165` (`165/165`, `0` rogue), `n_conf = 1,317`, `0` overlap dry vs conf and `0` overlap vs `EXP-NEXT-17/18/19/20`.
- **Zero Diff on Earlier `zero_nn` Modules & Upstream Repos:** `0` diff on all 20 earlier `zero_nn` modules; `zero_writes_to_foundation = True`, `zero_writes_to_coherence_compression = True`.
- **Full Test Suite:** `112 passed in 11.93s`.
