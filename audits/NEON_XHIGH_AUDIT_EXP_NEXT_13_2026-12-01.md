---
# PROJECT 89 DOCUMENT METADATA
doc_id: audit-exp-next-13-unsupervised-fisher-neon-xhigh-001
version: 1.0.0
last_updated: 2026-12-01
status: complete
author: Neon Xhigh (Adversarial Post-Run Scientific Auditor)
contributors: []

# DOCUMENT RELATIONSHIPS
parent_docs:
  - doc_id: findings-exp-next-13-unsupervised-fisher-001
    relationship: audits
  - doc_id: prereg-exp-next-13-unsupervised-fisher-exec-001
    relationship: verifies
child_docs: []
related_docs:
  - doc_id: findings-exp-next-12-trace-transfer-001
    relationship: contextualizes

# CONTENT CLASSIFICATION
domain: intelligence
sub_domain: adversarial_scientific_audit
keywords: exp_next_13, conv_019, wave17b, post_run_audit, neon_xhigh, zero_nn, lean4, number_fidelity, preregistration_audit

# SYNCHRONIZATION
last_sync: 2026-12-01
sync_notes: Cold adversarial post-run audit of EXP-NEXT-13 (CONV-019) covering number-for-number fidelity, pre-registration SHA-256 and git commit provenance, Zero-NN and process-separation verification, direct trace-level re-verification of D1/D3 eta > 1/2 and flip_h/flip_v diagnostics, Lean 4 Wave 17-B theorem alignment, scientific candor, and path hygiene. Verdict: REVISE (0 P0 / 3 P1 / 3 P2) — zero re-runs needed; all P1 items are surgical text/number fixes in FINDINGS.
---

# Cold Adversarial Post-Run Scientific Audit: `EXP-NEXT-13` (`CONV-019`)

> **Verdict:** **`REVISE (0 P0 / 3 P1 / 3 P2)`**
> **Execution & Scientific Core:** **CLEAN (`0 P0`)** — Pre-registration lock, git provenance, Process 1 / Process 2 separation, Zero-NN enforcement, `10/10` split disjointness, numerical tolerances, Lean 4 Wave 17-B spine (`2,596` zero-`sorry` nodes), `58/58` `zero_nn` pytest suite, and all `12` confirmatory Holm-corrected hypothesis tests (`6` CONFIRMED, `6` candid NULLS) independently reproduce **bit-for-bit** with **zero re-runs required**.
> **Required Revisions (`3 P1` in `FINDINGS_EXP_NEXT_13_UNSUPERVISED_FISHER_2026-12-01.md`):**
> 1. **`P1-1`:** Fix transcription typo on `mean_pairwise_agreement_train` in §3.2 L117 (`0.858` → **`0.869`**; JSON & raw traces = `0.868748`).
> 2. **`P1-2`:** Fix metric/scope conflation in §5 L164 attaching D3 warm-start sector agreement (`83.2%`) directly to `flip_v` accuracy (`19.2%`); direct trace recomputation gives **`flip_v` 3-draw step pairwise agreement = `78.6%` (`0.7863`)**, while `83.2%` (`0.8322`) is the empirical-Bayes shrunk (`prior_strength = 2.0`) warm-start sector agreement on the 9 D3 probe prompts (full-train D3 step agreement = `82.2%`; raw 9-prompt warm means in §3.3 L129 are `D2 = 1.000, D3 = 0.833, D1 = 0.648` before EB shrinkage to `0.969, 0.832, 0.681`).
> 3. **`P1-3`:** Add the explicitly pre-registered (`PREREGISTRATION_EXP_NEXT_13_EXEC.md` §4 `H2a`) negative-sign diagnostic `T_agree vs. single-draw temp=0.0` (**`-1.67 pp`**, `38.89% vs. 40.56%`, `w/t/l = 1/16/3`, `p = 0.500`, already computed in JSON `diag_vs_single_draw_temp0`) to `FINDINGS` §3.2 prose.

---

## 1. Audited Artifact Inventory

All checks below were executed directly against the frozen files on disk, git object history, and raw JSONL traces inside `06_intelligence/coherence_lattice/experiments/geometric_intelligence_transfer/` plus sibling repos `coherence-lattice/platonic-manifolds` and `coherence-lattice/foundation`:

1. `FINDINGS_EXP_NEXT_13_UNSUPERVISED_FISHER_2026-12-01.md` (`166` lines, `v1.0.0`)
2. `PREREGISTRATION_EXP_NEXT_13_EXEC.md` (`125` lines, `v1.1.0`)
3. `exp_next_13_unsupervised_fisher_results.json` (`2,195` lines)
4. `cache/exp_next_13_traces_manifest.json` (`114` lines)
5. `run_bench_exp_next_13.log` (`44` lines) & `run_collect_exp_next_13.log`
6. `bench_exp_next_13_unsupervised_fisher.py` (`1,889` lines) & `collect_exp_next_13_traces.py`
7. Raw trace caches: `cache/exp_next_13_problems.json`, `cache/exp_next_13_traces_qwen3_4b.jsonl`, `cache/exp_next_13_traces_qwen3_4b_train_s1.jsonl`, `cache/exp_next_13_traces_qwen3_4b_train_s2.jsonl`, `cache/exp_next_13_traces_qwen3_06b.jsonl`
8. Sibling library & formal spine: `platonic-manifolds/zero_nn/unsupervised_fiber_transfer.py` (`0d66b4f`) and `foundation/Foundation/Rung0_Substrate/HeteroscedasticFisherAndUnsupervisedFiber.lean` + `generated/registry.yaml` (`76a373139`).

---

## 2. Audit Pillar 1 — Provenance, Pre-Registration Fidelity & Cryptographic Chain

| Check | Claimed in `FINDINGS` | Independently Verified Value | Status |
| :--- | :--- | :--- | :---: |
| `PREREGISTRATION_EXP_NEXT_13_EXEC.md` SHA-256 | `5a6c29df95b9118f53f2459d8264ad5d3735e93fd91718983fcf79716be7319c` | Disk = `5a6c29df...`, git blob at `071034f0c` = `5a6c29df...`, Process 1 manifest = `5a6c29df...`, Process 2 results = `5a6c29df...` | **PASS** |
| `bench_exp_next_13_unsupervised_fisher.py` SHA-256 | `794f2f10b61d2816d7671959396bea52bbda5af4373d6d42143891fd2a7b10d7` | Disk = `794f2f10...`, git blob at `071034f0c` = `794f2f10...`, Process 2 results = `794f2f10...` | **PASS** |
| `collect_exp_next_13_traces.py` SHA-256 | *(in manifest)* `4357e8cb3a58b8d349f6188f128cb74da332264086a96d5ebcc67c48eb66f8ea` | Disk = `4357e8cb...`, git blob at `071034f0c` = `4357e8cb...`, Process 1 manifest = `4357e8cb...` | **PASS** |
| `exp_next_13_traces_manifest.json` SHA-256 | `ae6b9c07e99d59b69626c79756465a38ad06c078f81a8027d7f3fa46113a3900` | Disk = `ae6b9c07...`, Process 2 results = `ae6b9c07...` | **PASS** |
| Frozen `CC_dirJW_p0.5` atlas SHA-256 | `6af4d4fe8284c5ab25aafa802908a9b9cace9bd12f59890b4846b50a0ff686e0` | Disk = `6af4d4fe...`, Process 2 results = `6af4d4fe...` | **PASS** |
| `git_commit_wayfaring` | `071034f0c969079e948b69f9ee0dfe25321ebed5` | Exact HEAD (`2026-12-01T15:04:22Z`, **22 min before Process 1 ended** at `15:26:10Z` and **49 min before Process 2 started** at `15:53:30Z`) | **PASS** |
| `git_commit_platonic_manifolds` & pytest | `0d66b4fcefb594ea68b39ba0f8375d15024a23cf`, `zero_nn v0.8.0`, `58/58` pytest | Exact HEAD, `pyproject.toml` `version = "0.8.0"`, `python3 -m pytest -q` → **`58 passed in 1.54s`** *(P2-3: `__init__.py` still `"0.7.0"`)* | **PASS** |
| `git_commit_foundation` & Lean 4 spine | `76a3731393575b2f5455685181d2573da12f1e09`, `2,596` zero-`sorry` nodes | Exact commit at `15:53:10Z` (20s before Process 2): `generated/registry.yaml` has `node_count: 2596`, `2,596` `- decl:` entries, **`0` `sorry: true`**, all 4 Wave 17-B theorems `kind: proven`, `root: rooted` | **PASS** |
| Pre-analysis `v1.1.0` & audit coverage disclosure | Neon Xhigh R2 + Opus 5.5 pre-run; Neon Xhigh post-run + Lean due to Opus 5-hour quota | Candidly and accurately disclosed in `PREREGISTRATION` L29/L34 and `FINDINGS` §1.1 L48 & §5 L165 | **PASS** |

**Timeline Verification:** Commit `99a11b159` (`14:49:07Z`) locked `v1.0.0` before Process 1 collection began (~`14:49:21Z`, `elapsed_sec = 2209.09s`). Commit `071034f0c` (`15:04:22Z`) hardened `v1.1.0` comparators while Process 1 was still running and **before any traces were written/analyzed**. Because `collect_exp_next_13_traces.py` hashes `PREREG_MD` and queries `git rev-parse HEAD` when finalizing `exp_next_13_traces_manifest.json` (`15:26:10Z`), both Process 1 manifest and Process 2 results (`15:53:38Z`) carry identical locked `v1.1.0` hashes (`5a6c29df...`, `071034f0c...`), and zero edits occurred to `bench_exp_next_13_unsupervised_fisher.py` after `071034f0c`.

---

## 3. Audit Pillar 2 — Zero-NN Contract, Process Separation & Mandatory Verification Gates

All mandatory gates in `PREREGISTRATION_EXP_NEXT_13_EXEC.md` §5 were verified in `exp_next_13_unsupervised_fisher_results.json`, `bench_exp_next_13_unsupervised_fisher.py`, and `platonic-manifolds/zero_nn/*.py`:

- **`all_audits_pass`:** `True` (JSON L2193).
- **Strict Process Separation & Zero-NN Imports:** `torch_loaded = False`, `mlx_loaded = False`, `transformers_loaded = False` (JSON L2183–2187). Static regex scan across all files in `platonic-manifolds/zero_nn/*.py` and `bench_exp_next_13_unsupervised_fisher.py` confirms **zero** imports of `torch`, `mlx`, `transformers`, `tensorflow`, or `jax`.
- **Split Disjointness:** `10 / 10` boolean flags `True` (`d1_names`, `d1_objects`, `d1_op_tuples`, `d1_test_phrasing`, `d2_starts`, `d2_op_tuples`, `d2_test_phrasing`, `d3_starts`, `d3_op_tuples`, `d3_test_phrasing`; JSON L2171–2182).
- **Numerical Tolerances:**
  - `max_orthogonality_err = 1.313598e-14 < 1e-13` (JSON L2188; `FINDINGS` L62: `1.31e-14` — **PASS**).
  - `max_associativity_err = 6.584984e-16 < 1e-13` (JSON L2189; `FINDINGS` L63: `6.58e-16` — **PASS**). Independent walk of all `12` evaluated models stored in JSON confirms every model has `max_associativity_err <= 6.585e-16`.
  - `max_mdl_telescoping_err = 1.421085e-14 < 1e-12` (JSON L2190; `FINDINGS` L64: `1.42e-14` — **PASS**).
- **Formal Invariant Runtime Checks:**
  - `thm5a_lower_bound_all_hold = True` across `20/20` folds (`H4c`, JSON L2122 & L2191).
  - `cc_monotone_legal_all = True` across all `K=3` sectors and pooled `K=1` fiber (JSON L127, L135, L143, L153, L2192).
- **OOV Transitions Dropped:** `0` across all `8` arms (`q4_trans_k3`, `q4_trans_k1`, `shuf_trans`, `q06_trans`, `sc_agree`, `sc_disagree`, `sc_all3`, `sc_agree_k1_m12`; JSON L156–165).
- **Leak-Free Query Subsets:** `_eval_query_subset` in `bench_exp_next_13_unsupervised_fisher.py` (L1485–1500) discovers `Z_CC` strictly from transitions emitted on the queried prompt subset `indices` (passing `train_problems` only for pre-query prompt/candidate vocabulary enumeration — zero unqueried donor traces ever leak into the fiber).

---

## 4. Audit Pillar 3 — Independent Statistical Recomputation & Number-for-Number Fidelity

### 4.1 Independent Recomputation of All `18` Exact $2^{20}$ Paired Wilcoxon & `4` Holm-3 Families

Every single paired contrast (`12` confirmatory hypotheses + `6` subtests/diagnostics) was independently recomputed directly from the stored `20`-fold accuracy/distance arrays in `exp_next_13_unsupervised_fisher_results.json`. **All `18 / 18` Wilcoxon tests (`mean_diff`, `w/t/l`, `W^+`, `sum_ranks`, `p_exact_two_sided`) and all `4 / 4` Holm–Bonferroni families match JSON to `< 1e-12` (`100%` exact match).**

### 4.2 Line-by-Line Number-for-Number Check of `FINDINGS` vs. JSON / Manifest / Log / Raw Traces

- **Section 2 Confirmatory Table (`H1a`–`H4c`, L78–91):** **100% EXACT MATCH** across all `12` rows (`mean_diff`, subtest diffs, `w/t/l`, `p_raw`, `p_holm`, `F_ld`, `ΔF_ld`, commutators, verdicts).
- **Section 3.1 Model Table (L99–110) & Structural Diagnostics (L113–114):** **100% EXACT MATCH** across all `10` rows (overall, `D1`, `D2`, `D3`, commutators matching JSON & log L10–16, `1` parse fail / `15` OOC, `d_eff_pr`, `max_off_diag_cos`, `343` D2 transitions, `2.2 pp` / `+32.8 pp` / `21.7 pp` gaps).
- **Section 3.3 Precision-Weighted Fisher Table & Equal-Draw Accounting (L128–145):** **100% EXACT MATCH** on every budget (`68` / `122`, `135` / `189`, `81` / `135`), domain allocation (`15/30/23`, `29/20/19`, `31/19/18`, `37/55/43`, `66/36/33`, `67/35/33`, `19/35/27`), Fisher `log det` (`12.13`, `11.69`, `11.89`, `10.99`, `16.69`, `16.18`, `16.29`, `15.67`, `13.23`), overall test accuracy, `D2` clean accuracy (`43.33%`, `26.67%`, `70.00%`, `48.33%`, `56.67%`), `p`-values (`0.375`, `0.320`, `0.602`, `0.368`, `0.0273`, `0.602`, `0.848`, `0.504`), `15.6%` D1 train teacher acc, and `40%` fewer unique prompts (`81` vs. `135`). *(Note: both `25%` and `50%` `Prec vs. Rand20` happen to share `W^+ = 119.5 / 210` and `p = 0.60205` vs. `0.60210`, both legitimately rounding to `0.602`.)*
- **Direct Raw-Trace Re-Verification of `D1`/`D2`/`D3` `η > 1/2` and `flip_h`/`flip_v` Claims (`cache/exp_next_13_traces_qwen3_4b.jsonl` + `s1` + `s2`):**

| Domain / Op (Train `temp=0`, parsed transitions) | `FINDINGS` Claim | Direct Trace Value | 3-Draw Step Agreement | `T_agree` Acc (`Δ` vs. Raw) | Match? |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `D1` ($S_3$) aggregate | `η = 0.594` (acc `40.6%`) | `180/303 = 0.5941` (`40.59%`) | `0.7850` *(prompt `0.7367`)* | `123/291 = 42.27%` (`+1.67 pp`) | **EXACT** |
| `D1` `swap_12` | `η = 0.733` | `44/60 = 0.7333` | `0.7705` | `15/59 = 25.42%` (`-1.24 pp`) | **EXACT** |
| `D1` `rotate_fwd` | `η = 0.714` | `55/77 = 0.7143` | `0.8397` | `25/79 = 31.65%` (`+3.08 pp`) | **EXACT** |
| `D2` (`Aff(Z/31Z)`) aggregate | `η = 0.012` (acc `98.8%`) | `4/343 = 0.0117` (`98.83%`) | `0.9903` *(prompt `0.9907`)* | `339/343 = 98.83%` (`0.00 pp`) | **EXACT** |
| `D3` ($D_4$) aggregate | `η = 0.598` (acc `40.2%`) | `205/343 = 0.5977` (`40.23%`) | `0.8222` *(warm EB `0.8322`)* | `136/334 = 40.72%` (`+0.49 pp`) | **EXACT** *(see P1-2)* |
| `D3` `flip_v` | `η = 0.808` (`19.2%` acc), `side` ok `76–88%`, **`83.2%` agreement** | `63/78 = 0.8077` (`19.23%` acc), `side_ok = 69/78 = 88.46%` | **`0.7863` (`78.6%`)** | `18/74 = 24.32%` (`+5.09 pp`) | **`η`/`side` EXACT; `83.2%` MISMATCH (P1-2)** |
| `D3` `flip_h` | `η = 0.716`, `side` ok `76–88%` | `68/95 = 0.7158` (`28.42%` acc), `side_ok = 72/95 = 75.79%` | `0.8105` | `26/93 = 27.96%` (`-0.46 pp`) | **EXACT** |
| Overall `mean_pairwise_agreement_train` | **`0.858`** (§3.2 L117) | **`0.868748` (`0.869`)** (JSON L987 & raw traces, `n=993`) | `0.8687` | — | **MISMATCH (P1-1)** |

---

## 5. Complete Findings List (`0 P0 / 3 P1 / 3 P2`)

### Critical / Blocking Issues (`0 P0`)
None. Every confirmatory hypothesis test, audit gate, pre-registration SHA-256 hash, git commit, Zero-NN boundary, and Lean 4 formal reference holds under direct re-verification.

### Material Fidelity & Disclosure Revisions Required (`3 P1`)

1. **`P1-1` — Transcription Error on `mean_pairwise_agreement_train` (`FINDINGS` §3.2, L117)**
   - **Found:** `FINDINGS` L117 writes `mean train pairwise agreement \`0.858\``.
   - **Ground Truth:** `exp_next_13_unsupervised_fisher_results.json` L987 (`family2_self_consistency.mean_pairwise_agreement_train`) and independent recomputation across all `993` train steps with `>= 2` parsed draws both equal **`0.8687479019805304`** (rounds to **`0.869`**). Neither prompt-averaged train agreement (`0.8492`) nor warm-start global agreement (`0.8272`) equals `0.858`; this is a 1-digit transcription error (`869` → `858`, off by `-0.011`).
   - **Required Fix:** Change `0.858` to **`0.869`** on L117.

2. **`P1-2` — Scope Conflation on `flip_v` Agreement (`83.2%` vs. `78.6%`) & Warm-Start EB Labeling (`FINDINGS` §5 L164, Executive Verdict L41, §3.3 L129, §4 L156)**
   - **Found:** `FINDINGS` §5 L164 writes `(such as Qwen3-4B's flip_v compass error on D3, 83.2% agreement at 19.2% accuracy)`.
   - **Ground Truth:** Direct recomputation from the 3 cached train JSONLs shows that while `flip_v`'s `temp=0` single-step accuracy is indeed `15/78 = 19.23%`, **`flip_v`'s actual 3-draw step pairwise agreement is `78.6%` (`0.7863`)** (with `59.0%` of all draw pairs agreeing on a *wrong* transition, `E2_emp = 0.5897`), **not `83.2%`**. The `83.2%` value (`0.832211`) is `sector_agreements_warm[0]` — the **empirical-Bayes shrunk (`prior_strength = 2.0`) warm-start sector agreement** over the 9 D3 warm-start prompts (`raw_warm_mean = 0.8333`), whereas the full-train D3 step-level pairwise agreement is **`82.2%`** (`0.8222`; prompt-mean `82.0%`). Likewise, §3.3 L129 labels `D2 = 0.969, D3 = 0.832, D1 = 0.681` as `"Observed pairwise agreements"`, when these are the empirical-Bayes shrunk warm-start posteriors (shrinking raw 9-prompt warm means `D2 = 1.000, D3 = 0.833, D1 = 0.648` toward the 27-prompt global mean `0.827`).
   - **Required Fix:** Update §5 L164 to cite `flip_v`'s actual **`78.6%` 3-draw agreement at `19.2%` accuracy** (`59.0%` pairwise wrong-answer consensus); distinguish full-train D3 step agreement (`82.2%`) from EB-shrunk warm-start D3 agreement (`83.2%`) in L41/L156; and label L129 accurately as `"Empirical-Bayes shrunk warm-start pairwise agreements (prior_strength = 2.0)"`.

3. **`P1-3` — Omission of Pre-Registered Adverse-Sign Diagnostic `T_agree vs. single-draw temp=0.0` (`FINDINGS` §3.2)**
   - **Found:** `PREREGISTRATION_EXP_NEXT_13_EXEC.md` §4 `H2a` (L105) explicitly requires: `also reports T_agree vs. single-draw temp=0.0, raw teacher EM, and size-matched T_agree subsample transparently`. While `exp_next_13_unsupervised_fisher_results.json` computes and stores `diag_vs_single_draw_temp0` (L921–936: `T_agree = 38.89%` vs. single-draw `temp=0.0 = 40.56%`, **`mean_diff = -0.0167` (`-1.67 pp`), `w/t/l = 1/16/3`, `p = 0.500`**) and `diag_vs_qwen4b_teacher_raw_em` (`+2.22 pp`, `9/4/7`, `p = 0.578`), `FINDINGS` §3.2 omits this negative-sign contrast entirely from prose.
   - **Required Fix:** Explicitly report `T_agree vs. single-draw temp=0.0` (`38.9% vs. 40.6%`, `-1.67 pp`, `1/16/3`, `p = 0.500`) and `T_agree vs. raw teacher EM` (`+2.22 pp`, `9/4/7`, `p = 0.578`) in §3.2.

### Minor Polish & Methodological Notes (`3 P2`, Non-Blocking)

1. **`P2-1` — Lean 4 Theorem 4 & Theorem 2(b) Exact Regime Precision (`FINDINGS` §4 L156 & L158):**
   - **Theorem 4 (L158):** `FINDINGS` writes `"Polar Procrustes uniquely recovers R* for unbiased/minor noise iff η < 1/2"`. In `HeteroscedasticFisherAndUnsupervisedFiber.lean` (L2508–2535), **Thm 4(b1)** proves unbiased/irrep-cancelled noise ($E = c R^*$, e.g. $c=0$) uniquely recovers $R^*$ for **all $\eta < 1$** (`0 < (1 - η) + η c`), whereas the sharp **`η < 1/2` boundary (Thm 4(b2))** specifically applies to a **single adversarial rival orthogonal operator** $E \in O(d)$ ($E \neq R^*$). Direct action-decomposition of `cache/exp_next_13_traces_qwen3_4b.jsonl` shows that `D1` and `D3` suffer **multi-rival corruption** whose total error exceeds `1/2` and where individual rival operators beat or tie $R^*$: on `D3 flip_v` (`n=78`), two wrong reflections (`flip_other(rot=3)` = `21`, `flip_h` = `19`) individually outnumber true `flip_v` (`15`), and on `D1 rotate_fwd` (`n=77`), `id` (`22`) ties true `rotate_fwd` (`22`) with `swap_01` (`21`). Clarifying Thm 4(b1) vs. 4(b2) and noting multi-rival dominance tightens the theorem-to-data bridge.
   - **Theorem 2(b) (L41 & L156):** Aggregate D3 `T_agree` accuracy moved slightly *upward* (`40.23% → 40.72%`, `+0.49 pp`, 3-draw `E2_emp = 0.488`, `q(1-q) = 0.241`) due to inter-op difficulty heterogeneity (`turn_cw/turn_ccw` vs. `flip_h/flip_v`), while strict purity degradation (`agreePurity < q`) occurred on individual ops: `D3 flip_h` (`28.4% → 28.0%` raw vs. `T_agree`; `28.1% → 26.0%` 3-draw pairwise, `E2_emp = 0.600 > q(1-q) = 0.202`), `D3 turn_ccw` (`55.6% → 51.9%`), and `D1 swap_12` (`26.7% → 25.4%`). Framing aggregate D3 as "correlated-bias stagnation (`40.2% → 40.7%`) with outright Thm 2(b) purity reversal on `flip_h`, `turn_ccw`, and `D1 swap_12`" is more exact.

2. **`P2-2` — Secondary Pre-Registered Diagnostics & `H2b` Fold-Mean Labeling (`FINDINGS` Executive Verdict L39, §3.1, §3.2):**
   - Explicitly label `H2b`'s `69.2% vs. 38.5% (+30.7 pp)` as the **`20`-fold mean** (pooled transition error across all `227` / `968` transitions is `150/227 = 66.1%` vs. `370/968 = 38.2%`, `+27.9 pp`).
   - Briefly report the two remaining secondary diagnostics promised in `PREREGISTRATION_EXP_NEXT_13_EXEC.md` §3.2–3.3 and already stored in JSON: `eval_T_agree_K1_M4_diag` (`19.44%`, `D1=26.67%`, `D2=16.67%`, `D3=15.00%`) and `eval_T_all3_mix` (`37.22%`, `D1=13.33%`, `D2=78.33%`, `D3=20.00%`).

3. **`P2-3` — Minor Runtime, Audit-Tuple & Version Housekeeping:**
   - **Runtime:** `FINDINGS` §2 L76 cites `7.8s` (from `run_bench_exp_next_13.log` L31, timed after `OUT_JSON.write_text`), whereas JSON L5 records `elapsed_sec = 7.616` (`7.6s` prior to JSON write); clarifying `7.6s` (`7.8s` including JSON write) avoids an apparent `0.2s` discrepancy.
   - **Audit Tuple Coverage:** `bench_exp_next_13_unsupervised_fisher.py` L1675–1682 aggregates `max_orth_err`/`max_assoc_err` over the 8 primary banks (omitting diagnostic banks `bank_hb_o24`, `bank_sc_mix`, `bank_sc_pos_k1_m4`, and Fisher subset banks from the assertion tuple). Independent audit of all 12 banks in JSON + `bank_hb_o24` in the log confirms every one satisfies `< 1e-13` (`max_associativity_err <= 6.585e-16`, `bank_hb_o24` `orth = 6.7e-15`).
   - **Library Version Drift:** `platonic-manifolds/pyproject.toml` declares `version = "0.8.0"`, while `zero_nn/__init__.py` still declares `__version__ = "0.7.0"`.

---

## 6. Hygiene & Path-Leak Audit

Automated scan for absolute macOS/Linux home-directory path prefixes and personal username strings across all 5 core experiment documents (`FINDINGS_EXP_NEXT_13_UNSUPERVISED_FISHER_2026-12-01.md`, `PREREGISTRATION_EXP_NEXT_13_EXEC.md`, `exp_next_13_unsupervised_fisher_results.json`, `cache/exp_next_13_traces_manifest.json`, `bench_exp_next_13_unsupervised_fisher.py`) and this audit report returned **ZERO hits (`0` leaks)**. *(Only raw local stdout logs `run_collect_exp_next_13.log` and `run_bench_exp_next_13.log` contain local filesystem paths, as expected for raw local execution logs.)*

---

## 7. Final Verdict

**`REVISE (0 P0 / 3 P1 / 3 P2)`**

- **P0:** None.
- **P1:**
  - `P1-1`: `FINDINGS` §3.2 L117 `mean train pairwise agreement` typo (`0.858` → `0.869`).
  - `P1-2`: `FINDINGS` §5 L164 `flip_v` agreement conflation (`83.2%` → `78.6%` `flip_v`-specific; clarify `83.2%` as EB-shrunk 9-prompt warm-start D3 agreement vs. `82.2%` full-train D3 agreement in L41/L129/L156).
  - `P1-3`: `FINDINGS` §3.2 missing pre-registered negative-sign diagnostic `T_agree vs. single-draw temp=0.0` (`-1.67 pp`, `1/16/3`, `p = 0.500`, plus `H2a` raw-EM contrast `+2.22 pp`, `p = 0.578`).
- **P2:**
  - `P2-1`: Tighten Wave 17-B Thm 4 (`(b1)` unbiased `< 1` vs. `(b2)` single-rival `< 1/2` + multi-rival empirical trace breakdown) and Thm 2(b) (aggregate D3 stagnation vs. per-op `flip_h`/`turn_ccw`/`swap_12` reversal) wording in §4.
  - `P2-2`: Label `H2b` `69.2% vs. 38.5%` as 20-fold mean (pooled `66.1% vs. 38.2%`) and briefly add secondary preregistered diagnostics `K=1 M=4` (`19.44%`) and `T_all3_mix` (`37.22%`).
  - `P2-3`: Note `7.6s` JSON vs. `7.8s` log runtime, `bench` 8-bank audit tuple coverage (verified clean across all 12 JSON banks), and `zero_nn/__init__.py` `__version__ = "0.7.0"` vs. `pyproject.toml` `"0.8.0"`.
