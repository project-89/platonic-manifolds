# Cold Neon Xhigh Pre-Run Adversarial Audit (R1 → R2 PASS) — `EXP-NEXT-15` (`CONV-021` Candidate)

- **Date:** `2026-12-01`
- **Target:** `zero_nn/multimodel_geometric_harvesting.py`, `tests/test_multimodel_geometric_harvesting.py`, `experiments/exp_next_15_multimodel_harvesting/{PREREGISTRATION_EXP_NEXT_15_EXEC.md,collect_exp_next_15_traces.py,bench_exp_next_15_multimodel_harvesting.py}`
- **Auditor Mode:** Strictly read-only cold pre-run adversarial audit before any real `seed = 15000` MLX trace collection
- **R1 Verdict:** `REMEDIATE (2 P0 / 3 P1 / 4 P2)`
- **Final R2 Verdict:** **`PASS (0 P0 / 0 P1 / 0 P2)`** — Cleared for real Process 1 MLX trace collection and Process 2 pure-CPU Zero-NN evaluation.

---

## R1 → R2 Closure Ledger (`9 / 9` Closed, `0` Regressions)

| ID | Severity | R1 Finding | R2 Verified Closure |
|---|---|---|---|
| **`P0-1`** | `P0` | Under `tau ≡ 1` (`prefix_unweighted_multimodel_270`) with `allow_duplicate_prompts=False`, `argsort` dumped all `135` active calls onto donor `0` (`180/45/45` imbalance). | **CLOSED:** Added live `(counts[d,s], total_counts[d])` round-robin tie-breaking + permutation-invariance unit test (`test_unweighted_multimodel_fisher_balanced_tie_breaking`, `70/70` `pytest` PASS); fresh dry-run confirms exact `90/90/90` balanced allocation (`[31,34,25]`, `[30,35,25]`, `[31,34,25]`). |
| **`P0-2`** | `P0` | `H2c` all-255 unanimity left empty consistent folds (`13/20` on `gemma3_4b` dry-run) and imputed `0.0` error rate, fabricating spurious significance. | **CLOSED:** Replaced with bidirectional OOF high-purity consensus (`H2C_PURITY_THRESH = 0.75`, support `>= 2` in at least one direction), eliminated ALL empty-fold `0.0` imputation via `_paired_valid`, and enforced `family2_valid_folds_coverage_ge_15` (`20/20` valid folds across all 3 donors on dry-run). |
| **`P1-1`** | `P1` | `H2b` silently imputed `0.0` / `2.0` on empty `p2` or `0`-loop held-out folds. | **CLOSED:** `_eval_cells_oof` returns `None` when empty; `_paired_valid` restricts Wilcoxon strictly to valid folds (`20/20` valid folds on dry-run, guarded by `>= 15` audit). |
| **`P1-2`** | `P1` | `SUPPORT_PRIOR_N = 40.0` and `allow_duplicate_prompts = False` were undocumented in `PREREGISTRATION_EXP_NEXT_15_EXEC.md`. | **CLOSED:** Hoisted named constants `SUPPORT_PRIOR_N = 40.0`, `H2C_PURITY_THRESH = 0.75`, `MIN_VALID_FOLDS_AUDIT = 15` in `bench` and documented verbatim in `PREREGISTRATION_EXP_NEXT_15_EXEC.md`. |
| **`P1-3`** | `P1` | `sha256_locks` had `is None` escape hatches, omitted `zero_nn/multimodel_geometric_harvesting.py`, and didn't assert `manifest["mode"]` parity upfront. | **CLOSED:** Process 1 asserts existence and writes 8 strict non-null 64-hex SHA-256 locks (including `multimodel_geometric_harvesting.py`); Process 2 asserts `manifest["mode"]` and all 8 SHA locks + `0` parser mismatches fail-fast upfront. |
| **`P2-1`** | `P2` | `parse_d2_int_from_line` edge cases on `≡` / multi-number `rhs` / pure instruction echoes. | **CLOSED:** Hardened identically in Process 1 & Process 2 (`0` regex diffs via `unified_diff`). |
| **`P2-2`** | `P2` | High bag-of-words Jaccard overlap on Family 1 `D4` test paraphrases and test fillers. | **CLOSED:** Replaced with genuinely novel lexical `D4` paraphrases (mean max Jaccard `0.713 → 0.170`) and 16 novel narrative scenes (`0.763 → 0.112`); Family 1 still achieves `1.0000` gated vs. `0.1950` ungated (`min_F1 = 1.0000`). |
| **`P2-3`** | `P2` | Statistical directionality `w_plus > mean_w`, IUT `eff_p` binding selection, `H2a` 3-tuple tie-break, `if recs_s:` Abelian guard, unused import. | **CLOSED:** All five items hardened and verified. |
| **`P2-4`** | `P2` | Stale `90/180` comments, `68/68` pytest count in prereg, missing `max_tokens` in dry-run manifest. | **CLOSED:** Updated to `135/135`, `70/70`, and `max_tokens` logged in both modes. |

---

## Pre-Run Gate Verification
- **`pytest -q` (`platonic-manifolds/`):** `70 passed in 1.63s`
- **Privacy / PII Leak Scan:** `0` hits across all 5 files
- **Dry-Run Mandatory Audits (`all_mandatory_audits_passed`):** `True` (`8/8` SHA locks, `0` parser mismatches, all `O(D)` & associativity & commutator invariants `< 1e-13`, `base_drift == 0.0`, `sm_telescoping_err < 1e-12`)
