# Post-Run Adversarial Audit Trail — `EXP-NEXT-21` (`CONV-027`, `v1.0.1`, `zero_nn v0.16.0`)

**Date:** 2026-12-02  
**Auditor:** Independent Fresh Cold Read-Only `self` Subagent (`eead97fa-f16f-46ab-b793-e93951192446`)  
**Verdict:** **PASS (`0 P0 / 0 P1 / 0 P2`)**  
**Cleared For:** Final Seal Commit & Top-Level Documentation Sync

---

## Round 1 — Independent Cold Post-Run Verification (`VERDICT: PASS — 0 P0 / 0 P1 / 0 P2`)

Strictly read-only (`PYTHONDONTWRITEBYTECODE=1`, `python -B`, zero file writes verified via post-audit `git status`) end-to-end verification of `results/exp_next_21_continual_thought_and_sleep_results.json`, `results/FINDINGS_EXP_NEXT_21_CONTINUAL_THOUGHT_AND_SLEEP_2026-12-02.md`, `experiments/exp_next_21_continual_thought_mouth_and_foldcore_sleep/PREREGISTRATION_EXP_NEXT_21_EXEC.md`, `experiments/exp_next_21_continual_thought_mouth_and_foldcore_sleep/bench_exp_next_21_continual_thought_and_sleep.py`, `zero_nn/continual_thought_and_sleep.py`, and `audits/PRE_AUDIT_EXP_NEXT_21_2026-12-02.md`.

### 1. Clean Pre-Run Lock & Immutability Provenance — PASS
- `platonic_manifolds_head_pre == platonic_manifolds_head_post == HEAD == 31ea6d4d98520ba569a7b733b72de8dcda923f35`; `git_dirty_pre == False`, `git_dirty_post == False`.
- `zero_writes_to_foundation == True` (`HEAD == 8efd6379d496418c651f1bff20ec8453af4956f9`).
- `zero_writes_to_coherence_compression == True` (`HEAD == 7360afc65d4c542310e21cf5a8397f338065b765`, clean working tree).
- Zero modifications to all `20` earlier `zero_nn` modules (`zero_nn.__version__ == "0.16.0"`).
- **8 / 8 Independent SHA-256 Exact Match:**
  - `d437_body_py`: `785498adcdfb66cdcb334b20bc1960cc3fd22837f3c05d2108811af754be9a65`
  - `foldcore_vault_py`: `3831009c7b402a38f42af48ffde272d764fef3d23439c68b26ead29653b9a119`
  - `portable_o_d_codec_py`: `8025bfbf46f9cc54b08c1748a0315ee4f03a382aead7064c57234dfc5329e256`
  - `cc_atlas_npz`: `6af4d4fe8284c5ab25aafa802908a9b9cace9bd12f59890b4846b50a0ff686e0`
  - `continual_thought_and_sleep_py`: `76d1f865c7425763979964f01a0894808947e0ecf255068103204028c638730d`
  - `preregistration_md`: `3e8261dc92811e431807f85fb64e1219ca66a0327dba675359ceba3241de2359`
  - `benchmark_py`: `f5dc038b43eae1829998cf657cda33a5b1e5d31ce53b395569102b663f4c5cac`
  - `results/exp_next_21_continual_thought_and_sleep_results.json`: `f149fed36172928fb9f9ecd4221a3d439b703747af2fa1aa5dda69c3451b6602` (prefix `f149fed36172928f` matches Findings Line 5)

### 2. Independent Bit-Exact Fold 0 Replay — PASS
- Executed `run_single_fold(0, CONFIRMATORY_MODE_TAG)` in-memory under single-threaded BLAS (`OPENBLAS/OMP/VECLIB/MKL/NUMBA=1`):
  - **Numeric fields checked (`f1`, `f2`, `f3`, including nested arrays & `sparse_mem_stats`):** `96`
  - **`n_nonzero_diffs`:** `0`
  - **`max_abs_diff`:** `0.0` (exact IEEE-754 bit-identical reproduction)
  - **`n_seed_draws`:** `64 == 64`

### 3. Independent Recomputation of ALL `9` Holm-3 IUT Hypotheses (`37` Subtests) — PASS
- Standalone pure-NumPy $2^{20}$ exact paired Wilcoxon + keyed 10,000-draw bootstrap CIs + Berger IUT + Holm-3 + `H1c` `max_f1_outer_drift == 0.0` gate:
  - `9 / 9` PASS (`all_pass == True`, every binding `p_iut_raw = 1.9073486328125e-06`, `p_iut_holm = 5.7220458984375e-06`)
  - `37 / 37` unanimous `20 / 20` wins (`0` ties, `0` losses), `37 / 37` margin floors match `PREREGISTRATION_EXP_NEXT_21_EXEC.md`
  - `0` discrepancies vs `results["holm3_iut"]` (`max_float_diff = 0.0`)

### 4. Findings Report & Direct Independent Forensic Replays — PASS
- `407 / 407` GFM table cells (`37 × 11`), `77 / 77` summary metrics, `14 / 14` derived counts, and Section 4 upstream citations verified with `0` mismatches.
- **Fold 17 F1 `50K` (`0.9778`, `88/90`):** Replayed step-by-step -> `max ‖z_s6 - gt‖_2 = 2.473e-16`; identical `88 / 90` (`s6_misses == nl_misses`), confirming `0` trajectory-induced word errors.
- **Fold 13 F3 Day-1 (`0.8673`):** Replayed both Mind A and Mezzadri-Haar $O(64)$-rotated Mind B -> `14 / 16` exact `1.0000` cold hits + `2 / 16` identical `top_k_pages=4` `centered_only` cold-page misses (`idx=24, 66`) in BOTH Mind A and Mind B (`abs_diff = 0.000e+00`).
- **`Pi-A` Day-1 vs `Pi-B` Portable $O(64)$ Vault across all `20` folds:** `max_abs_diff = 0.000e+00` (`19 / 20` folds `1.0000`, Fold 13 `0.8673` in both).
- **GFM, SI Units & PII:** All `39` table rows uniform pipe count `12`, `0` unescaped `||`, `0` tabs, consistent SI units, `0` PII/local-path hits.

### 5. Runtime Purity, Seed Coverage & Physical Invariants — PASS
- `audit_zero_argmax_and_purity_ast()` (`pass == True`, `5,009` upstream lines + `PureNumPyCSC` + `12` physical functions, `0` violations, `0` `scipy`/ML/`pickle`/`assert` in `continual_thought_and_sleep.py`).
- `audit_zero_ml_imports()` (`pass == True`, `[]` loaded, `[]` AST).
- `runtime_seed_coverage = 1,317 / 1,317` (`0` rogue seeds); `seed_disjointness.all_disjoint == True` (`0` overlap vs `EXP-NEXT-17/18/19/20` and `dry_run_v21`).
- `all_outer_drifts_zero == True` (`min_f1_outer_in_use = 4`, `min_f3_outer_in_use = 4`, all outer/paging/wire drifts `== 0.0`, `max_f1_self_norm_err = 2.220e-16`).

### Findings Summary
- **P0:** `0`
- **P1:** `0`
- **P2:** `0`
- **VERDICT: PASS (`0 P0 / 0 P1 / 0 P2`)**
