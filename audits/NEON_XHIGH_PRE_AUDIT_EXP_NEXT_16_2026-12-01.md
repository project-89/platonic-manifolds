# Cold Neon Xhigh Pre-Run Adversarial Audit — `EXP-NEXT-16` (`CONV-022`)

- **Date:** `2026-12-01`
- **Target Suite:** `experiments/exp_next_16_stage_s3_living_mind_confirmatory/` + `zero_nn/living_mind_organ_transplant.py` (`zero_nn v0.11.0`)
- **R1 Verdict:** `REMEDIATE (0 P0 / 5 P1 / 4 P2)`
- **R2 Final Verdict:** **`PASS (0 P0 / 0 P1 / 0 P2)`**

---

## R2 Verification Summary (`PASS — 0 P0 / 0 P1 / 0 P2`)

Strictly read-only R2 verification completed with **zero** files created, modified, or deleted anywhere on disk. All **5 `P1`** and **4 `P2`** R1 findings are cleanly closed with zero regressions. The suite is cleared for git commit (locking clean `HEAD`) and real `seed = 16000` 4-model offline MLX trace collection.

### R1 → R2 Remediation Verification Matrix

| R1 ID | Severity | Status | Verified Implementation & Evidence |
|---|---|---|---|
| **`P1-1`** | P1 | **CLOSED** | `PREREGISTRATION_EXP_NEXT_16_EXEC.md` bumped to `v1.1.0` with scoped read-only `../foundation/` clause. `bench_exp_next_16_stage_s3_confirmatory.py` captures `_snapshot_dir(D433_DIR)` *before* `d433_body` import vs. end of `main()`, asserts `PINNED_D433_BODY_SHA256_PREFIX = "56193cd21d89214a"`, and wires both `zero_writes_to_foundation` and `git_clean_both_processes_and_head_matched` into `mandatory_audits`. Dry-run JSON verifies `19/20` audits `True`, ONLY `git_clean_both_processes_and_head_matched: false`, and `all_mandatory_audits_passed: false` (honest pre-commit behavior). |
| **`P1-2`** | P1 | **CLOSED** | `collect_exp_next_16_traces.py` writes all `10/10` non-null SHA-256 digests into `manifest["sha256_locks"]`. `bench_exp_next_16_stage_s3_confirmatory.py` enforces exact 10/10 cross-process SHA-256 equality + pinned `d433_body_py` prefix. Independently verified: all 10 SHA-256 digests on live disk == P1 manifest == P2 dry-run results (100% exact 64-hex match). |
| **`P1-3`** | P1 | **CLOSED** | `PREREGISTRATION_EXP_NEXT_16_EXEC.md` §4 updated before lock to specify **two-sided exact $2^{20}$ paired Wilcoxon signed-rank tests with strict directional gating (`mean_diff > 0` and $W_+ > \mathbb{E}[W_+]$)**, matching `exp15.exact_paired_wilcoxon` and `EXP-NEXT-15` verbatim. |
| **`P1-4`** | P1 | **CLOSED** | `bench_exp_next_16_stage_s3_confirmatory.py` reorders Family 3 Episode 3 to `([d1[1], d2[2], d3[2]], d1[2])` (`d1 -> d2 -> d3 -> inter d1`), so every push and interruption across depths `1, 2, 3` strictly crosses harvested sectors. |
| **`P1-5`** | P1 | **CLOSED** | `bench_exp_next_16_stage_s3_confirmatory.py` aggregates `max_orth_err`, `max_det_err`, and `max_noether_norm_err` across all 4 families and folds Fam 4's `SO(2)^8` `max_abelian_comm` (`5.46e-15`) into `abelian_comm_lt_1e13`. Verified `global_invariants` in dry-run JSON: `orth = 1.18e-14`, `det = 9.99e-15`, `noether = 1.78e-15`, `abelian_comm = 6.88e-15` (all `< 1e-13`). |
| **`P2-1`** | P2 | **CLOSED** | All stale `7-donor`/`soft7`/`3 broken donors` references cleanly updated to 8-donor (`0` grep matches). `PREREG` updated to `15` earlier protected `zero_nn` modules. |
| **`P2-2`** | P2 | **CLOSED** | Added `len(state_vocab) >= 2 and len(gated_pairs) > 0` guard in `zero_nn/living_mind_organ_transplant.py` and OOV `in s2i` guards for outer/inner initial states & candidates in Family 3 (`total_oov: 0` logged). |
| **`P2-3`** | P2 | **CLOSED** | `zero_nn/living_mind_organ_transplant.py` sets `n_fast_registers = n_c + 4`. Independently stress-tested across `600` rings (`n_c in {6, 8}`, cosines `{0.0, 0.30, 0.50}`): **`600/600` exact accuracy, `0/600` `bad_inuse`, `0/600` `multi_w`, `0/600` `zero_w`**. Logged `oscillator_audit` verified in Fam 3 (`1,560` ODE races, `100.0%` recall 1-lit, `100.0%` WTA 1-lit, `0` abstentions) and Fam 4 (`1,160` ODE races, `100.0%` recall 1-lit, `100.0%` WTA 1-lit, `0` abstentions). |
| **`P2-4`** | P2 | **CLOSED** | `gc.collect()` added right before `mx.clear_cache()` in `collect_exp_next_16_traces.py`; unused `seed=16150` removed; `_independently_audit_disjointness(problems)` added and verified against `manifest["disjointness_audit"]`; unified `base_seed=16200` CRN across all 5 Family 2 arms. |

### Verified Clean Gates (R1 + R2)
- **Zero Data/Label Leakage:** Verified across unsupervised routing, donor observable extraction, soft coherence-gated pooling, deterministic Byzantine construction, train-whitened `SO(32)` time-cell key construction, and unsupervised prose discovery.
- **Exact `seed = 16000` Disjointness vs. `EXP-NEXT-15` (`seed = 15000`):** `0` overlap on `train vs test`, `0` on `test vs EXP-15`, `0` on `train vs EXP-15`; `450/450` unique prompts; `20` folds × `9` balanced.
- **Zero `argmax` Bypass & Genuine `C0` ODE Execution:** AST scan verified zero `argmax`/`argmin`/`argsort`/`argpartition`/`sorted`/`max`/`min` inside `physical_c0_candidate_wta_decision`, `evaluate_stressed_living_mind_arm`, and `_run_stacked_episode_arm`.
- **Unit & Invariant Regression Suite:** `77 passed` (`77/77` PASS), `0` diff across all 15 earlier `zero_nn` modules, `0` local path/PII leaks.
- **4 Pinned Offline MLX Snapshots Verified:** `Qwen3-4B-4bit`, `Phi-4-mini-instruct-4bit`, `gemma-3-4b-it-4bit`, `Qwen3-0.6B-4bit` all verified offline with `mlx_lm` and tokenizers.
