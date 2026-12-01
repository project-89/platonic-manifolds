---
# PROJECT 89 DOCUMENT METADATA
doc_id: audit-neon-xhigh-exp-next-12-001
version: 1.0.0
last_updated: 2026-12-01
status: completed
author: Neon Xhigh Post-Run Adversarial Auditor
contributors:
  - Antigravity

# DOCUMENT RELATIONSHIPS
parent_docs:
  - doc_id: findings-exp-next-12-trace-transfer-001
    relationship: audits
  - doc_id: prereg-exp-next-12-trace-transfer-exec-001
    relationship: verifies_compliance_with
child_docs: []
related_docs:
  - doc_id: coherence-lattice-convergence-ledger-001
    relationship: gates

# CONTENT CLASSIFICATION
domain: intelligence
sub_domain: adversarial_audit
keywords: exp_next_12, conv_018, neon_xhigh, post_run_audit, provenance, wilcoxon, holm, zero_nn, wave16c, lean4

# SYNCHRONIZATION
last_sync: 2026-12-01
sync_notes: Independent cold post-run adversarial audit of EXP-NEXT-12 (CONV-018) covering provenance/SHA-256 lock verification, independent exact 2^m Wilcoxon and Holm-Bonferroni recomputation, direct JSONL recomputation of per-op accuracies and post-hoc curated diagnostics, zero-NN/black-box/PII compliance, and framing candor across all 4 test families.
---

# Neon Xhigh Post-Run Adversarial Audit: `EXP-NEXT-12` (`CONV-018`)

> **VERDICT:** **`REVISE`** *(Findings-document text & table revisions ONLY — ZERO code/experiment re-runs required)*
> **Issue Counts:** **`0 P0` (Critical / Integrity Blockers) · `4 P1` (Required Factual & Candor Fixes in `FINDINGS`) · `5 P2` (Precision & Polish Improvements)**
> **Experimental & Provenance Integrity:** **100% INTACT.** Every pre-run SHA-256 lock, `git show a1fd1513d` blob, JSONL trace digest, cross-repo HEAD commit, exact $2^m$ Wilcoxon/Holm statistic, AST zero-NN check, split disjointness check, and `55/55` library unit test passes independent verification. The required revisions are strictly confined to factual transcription errors and framing candor gaps in `FINDINGS_EXP_NEXT_12_TRACE_TRANSFER_2026-12-01.md`.
> **External Second-Opinion Check (`claude -p --model opus`):** Checked once as instructed; CLI exited with code `1` (`You've hit your 5-hour limit · resets 2:10am (America/Vancouver)`). Not retried.

---

## 1. Audited Artifacts Scope

All seven target artifacts (plus Process 1/2 logs and cached JSONL trace corpora) were inspected read-only with zero modifications to any experiment script, JSON, cache, or log:

1. `experiments/geometric_intelligence_transfer/PREREGISTRATION_EXP_NEXT_12_EXEC.md`
2. `experiments/geometric_intelligence_transfer/FINDINGS_EXP_NEXT_12_TRACE_TRANSFER_2026-12-01.md`
3. `experiments/geometric_intelligence_transfer/exp_next_12_trace_transfer_results.json`
4. `experiments/geometric_intelligence_transfer/cache/exp_next_12_traces_manifest.json`
5. `experiments/geometric_intelligence_transfer/collect_exp_next_12_traces.py`
6. `experiments/geometric_intelligence_transfer/bench_exp_next_12_trace_transfer.py`
7. `platonic-manifolds/zero_nn/trace_manifold_transfer.py`

---

## 2. Pre-Run Lock & Provenance Integrity Audit (`PASS — 0 Issues`)

Every cryptographic digest and git revision recorded in `exp_next_12_traces_manifest.json`, `exp_next_12_trace_transfer_results.json`, and `FINDINGS_EXP_NEXT_12_TRACE_TRANSFER_2026-12-01.md` was recomputed directly from bytes on disk and compared against the locked pre-run commit `a1fd1513d`:

| Artifact / Check | Recomputed SHA-256 / Commit | Matches Manifest / JSON | Matches `git show a1fd1513d` | Status |
|---|---|---|---|---|
| `PREREGISTRATION_EXP_NEXT_12_EXEC.md` | `417bb49d6c6d39d84c8738925c0cddfc83b93202cd5d6bd9d4d66aeaeeb218d8` | Exact | Exact | **PASS** |
| `collect_exp_next_12_traces.py` | `45e9371c893b6aa2ba4a41ccedc12eed82e13057134db0eb5baf9e9d1c4a5f1f` | Exact | Exact | **PASS** |
| `bench_exp_next_12_trace_transfer.py` | `a51decda7cd4d00fd208419261a0b53e8c1ccc5febe63560561cbae316af7537` | Exact | Exact | **PASS** |
| `cache/exp_next_12_traces_manifest.json` | `61ede7c76ee7c80d1e7aa24bff51b2f1761007b6a5aa013e3ed99c25b1b6e71e` | Exact (`results.json`) | — (post-run) | **PASS** |
| `cache/exp_next_12_problems.json` | `a333c999e29c687e1c37fe7aa6a91bbc0ec9c78e7656e7b62fd5837c0759a623` | Exact (`manifest`) | — (post-run) | **PASS** |
| `cc_dirjw_p05_80st_s911.npz` | `6af4d4fe8284c5ab25aafa802908a9b9cace9bd12f59890b4846b50a0ff686e0` | Exact (`results.json`) | — (frozen atlas) | **PASS** |
| All `6` trace JSONL files in `cache/` | `qwen3_4b`, `qwen3_06b`, `llama32_1b`, `s1`, `s2`, `wikitext_null` | `6/6` Exact (`manifest`) | — (post-run) | **PASS** |
| `wayfaring` `HEAD` | `a1fd1513d125a9fb26bbc1674c237773076db591` | Exact | Exact | **PASS** |
| `platonic-manifolds` `HEAD` | `878db6bbbabcd0365fda7c5436aa1bb3f8fa7116` (clean working tree; `55 passed in 1.58s`) | Exact | — | **PASS** |
| `foundation` `HEAD` | `6c80ef563c644d2874cf1d68bfbb9329b9a7ffa7` (`+5 .rooted -> 2,592 nodes`) | Exact | — | **PASS** |

- **Zero post-hoc edits confirmed:** `PREREGISTRATION_EXP_NEXT_12_EXEC.md`, `collect_exp_next_12_traces.py`, and `bench_exp_next_12_trace_transfer.py` are byte-identical to `git show a1fd1513d`.
- **Protected module isolation verified:** `git diff --name-only a341c70~1..878db6b` in `platonic-manifolds` touches only `pyproject.toml`, `zero_nn/__init__.py`, `zero_nn/trace_manifold_transfer.py`, and `tests/test_trace_manifold_transfer.py` (zero modifications to earlier modules).
- **Strict OS Process Separation verified:** `run_collect_exp_next_12.log` started `07:26:18 UTC` and completed at `07:50:58 UTC` (`1,480.6s`); `run_bench_exp_next_12.log` started `07:51:20 UTC` (`22s` later) and completed at `07:51:37 UTC` (`16.8s`).

---

## 3. Independent Statistical & Direct-JSONL Recomputation (`PASS — Machine Precision`)

### 3.1 Exact $2^m$ Paired Wilcoxon Signed-Rank & Holm–Bonferroni Verification

All 13 confirmatory hypotheses, all IUT subtests (`H1c` PR, `H3b` max-null, `H4b` `random_P`), and all 3 `H4a` diagnostic contrasts were independently recomputed from raw `fold_vectors` and `fold_accs` in `exp_next_12_trace_transfer_results.json`. Every single `mean_diff`, `W/T/L`, `w_plus`, `p_exact_two_sided`, and `p_holm` in JSON matched to `< 1e-12`:

| Contrast | Recomputed `mean_diff` | Recomputed `W/T/L` | Recomputed `p_exact` | Recomputed `p_holm` | Matches JSON | Matches `FINDINGS` |
|---|---|---|---|---|---|---|
| `H1a` (cross vs. within) | `+0.026980` | `19/0/1` | `5.7220e-06` | `1.1444e-05` | Exact | Exact |
| `H1b` (scale vs. within) | `+0.016252` | `20/0/0` | `1.9073e-06` | `5.7220e-06` | Exact | Exact |
| `H1c` (asym & PR IUT) | `+0.016554` / `-0.895883` | `14/0/6` / `0/0/20` | `4.8441e-02` / `1.9073e-06` | `4.8441e-02` | Exact | Exact *(see P2-2, P2-3)* |
| `H2a` (`O32` vs. `step_shuf`) | `+0.420000` | `20/0/0` | `1.9073e-06` | `7.6294e-06` | Exact | Exact |
| `H2b` (`O32` vs. `Abelian`) | `+0.365000` | `20/0/0` | `1.9073e-06` | `7.6294e-06` | Exact | Exact |
| `H5a` (`K=2` vs. `K=1`) | `+0.045000` | `8/8/4` | `1.8506e-01` | `1.8506e-01` | Exact | Exact |
| `H5b` (`O32` vs. `R=I`) | `+0.430000` | `20/0/0` | `1.9073e-06` | `7.6294e-06` | Exact | Exact |
| `H3a` (`4B` vs. `0.6B`) | `+0.455000` | `20/0/0` | `1.9073e-06` | `7.6294e-06` | Exact | Exact |
| `H3b` (`4B` vs. `1B` & max null) | `+0.445000` / `+0.415000` | `20/0/0` / `20/0/0` | `1.9073e-06` | `7.6294e-06` | Exact | Exact |
| `H4a` (`w=1.5` gold vs. `pos_only`) | `+0.690000` | `20/0/0` | `1.9073e-06` | `7.6294e-06` | Exact | Exact *(see P1-3, P1-4)* |
| `H4b` (ctx vs. static & `rand_P`) | `+0.016768` / `+0.156109` | `20/0/0` / `20/0/0` | `1.9073e-06` | `7.6294e-06` | Exact | Exact *(see P2-4)* |
| `H6a` (`dopt 25%` vs. `rand20`) | `-0.017750` | `6/0/14` | `2.3407e-01` | `2.3407e-01` | Exact | Exact *(see P2-5)* |
| `H6b` (`dopt 50%` vs. `rand20`) | `-0.056750` | `3/0/17` | `1.1253e-04` | `2.2507e-04` | Exact | Exact *(see P2-5)* |
| `H4a` diag `Qwen3-4B` natural | `-0.015000` | **`1/15/4`** | `3.7500e-01` | — | Exact | **MISMATCH (`0/17/3`, P1-1)** |
| `H4a` diag `Qwen3-0.6B` natural | `+0.095000` | `15/1/4` | `4.3777e-02` | — | Exact | Exact |
| `H4a` diag `Llama-3.2-1B` natural | `-0.055000` | `3/7/10` | `3.2715e-02` | — | Exact | Exact |

### 3.2 Direct JSONL Recomputations (Not Stored in Results JSON)

1. **`Qwen3-4B` Per-Op Local Single-Step Accuracy (`cache/exp_next_12_traces_qwen3_4b.jsonl`):**
   - `train` Domain 2: `add3 = 132/133 (99.2%)`, `double = 93/95 (97.9%)`, `negate = 206/206 (100.0%)`, `sub1 = 140/140 (100.0%)` — **100% verbatim match** with `FINDINGS` L78.
   - `test` Domain 2: `sub1 = 80/98 (81.6%)`, `add3 = 75/85 (88.2%)`, `negate = 149/161 (92.5%)`, `double = 33/33 (100.0%)` — **100% match** with `FINDINGS` L78 (`81.6%–100.0%`).
   - `train` Domain 1: `swap_01 = 75/134 (56.0%)`, `swap_02 = 66/127 (52.0%)`, `rotate_fwd = 47/138 (34.1%)` (with `22/138 = 15.9%` exact inverse cycle `[b, c, a]`), `swap_12 = 29/121 (24.0%)` — **100% verbatim match** with `FINDINGS` L79.
2. **Post-Hoc Curated `bank_pos` (`1,890` verified-correct transitions from `qwen3_4b + s1 + s2`):**
   - `K = 2, shrink_lambda = 1.0`: `test_acc = 98.0%` (`196/200`; `D1 = 96.0%`, `D2 = 100.0%`, `max_orth_err = 8.12e-15 < 1e-14`) — **100% verbatim match** with `FINDINGS` L41, L44, L141, L146.
   - `K = 1, shrink_lambda = 0.0`: `test_acc = 60.5%` (`D1 = 22.0%`, `D2 = 99.0%`, `max_orth_err = 9.93e-15`) — **100% verbatim match** with `FINDINGS` L44, L146.
   - Paired Wilcoxon (`K = 2, lam = 1.0` vs. `K = 1`): `+37.5 pp`, `20/0/0`, `p_exact = 1.9073e-06` — **100% verbatim match**! *(Additional audit observation: at `shrink_lambda = 0.0`, `bank_pos` `K = 2` reaches `100.0%` [`D1 = 100.0%, D2 = 100.0%`], `+39.5 pp` over `K = 1`, confirming that the 4 Domain-1 errors at `lam = 1.0` come solely from shrinking toward the global mixed operator.)*
3. **`WikiText-103` Prose Null (`cache/exp_next_12_traces_wikitext_null.jsonl`):**
   - Actual JSONL metrics: Train `final_acc = 0.3%` (`1/300`, `pid=156` incidental integer `5` in prose), Val `final_acc = 2.0%` (`2/100`, `pid=391, 397`), Test `final_acc = 0.0%` (`0/200`), Test `step_parse_rate = 0.0%`, Train `step_parse_rate = 0.2%` (`pid=177, 191` each parsed 1 final step with `prev=None`, yielding `0` valid consecutive transitions). **Discrepancy flagged as `P1-2`.**

---

## 4. Zero-NN, Black-Box, Anti-Leakage & PII Compliance Audit (`PASS — 0 Issues`)

| Audit Gate | Method | Result |
|---|---|---|
| Runtime Zero-NN Guard | `results.json` `verification_audits.zero_nn_process_separation` | `torch_loaded=False`, `mlx_loaded=False`, `transformers_loaded=False` (**PASS**) |
| Static AST Import Scan | Python `ast.parse` on `bench_exp_next_12_trace_transfer.py` & `trace_manifold_transfer.py` | Zero forbidden imports (`torch`, `mlx`, `transformers`, `jax`, `tensorflow`, `keras`, `flax`). String hits (`SGD`, `autograd`) occur strictly in module docstrings declaring their absence. (**PASS**) |
| Zero Symbolic Simulator | Code inspection of Process 2 + library | Zero execution of swap/arithmetic rules in student; rollout is pure `O(32)` matrix multiplication on the analytical fiber bundle. (**PASS**) |
| Split Disjointness | `7/7` automated checks in Process 2 + direct verification | Exact `∅` overlap for D1 names, D1 objects, D1/D2 op tuples, D2 start values, and test phrasing templates. (**PASS**) |
| PII / Absolute Home-Path Leak Scan | Regex scan for absolute macOS home paths and local account usernames across all 7 audited files | `0` hits in `PREREGISTRATION_EXP_NEXT_12_EXEC.md`, `FINDINGS_EXP_NEXT_12_TRACE_TRANSFER_2026-12-01.md`, both JSONs, both scripts, and `trace_manifold_transfer.py`. (**PASS**) |

---

## 5. Deep Adversarial Findings (`0 P0 · 4 P1 · 5 P2`)

### P0 Issues (`0`)
None. No provenance tamper, no p-hacking, no test-set leakage, no Zero-NN violation, and no overturned statistical conclusion.

---

### P1 Issues — Required Revisions to `FINDINGS_EXP_NEXT_12_TRACE_TRANSFER_2026-12-01.md` (`4`)

#### `P1-1` — Factual Transcription Error in Table 4.3 (`H4a` `Qwen3-4B Natural` `W/T/L`)
- **Location:** `FINDINGS_EXP_NEXT_12_TRACE_TRANSFER_2026-12-01.md` L158.
- **Reported:** `0/17/3` with `p_exact = 3.75e-01`.
- **Actual (JSON L1367–1372 & independent recomputation):** **`1/15/4`** (`wins = 1` [fold 1: `0.9 → 1.0`], `ties = 15`, `losses = 4` [folds 6, 8, 9, 11: `1.0 → 0.9`], `w_plus = 3.0`, `m_nonzero = 5`, `p_exact = 12/32 = 0.375`). Moreover, `0/17/3` (`m = 3`) cannot mathematically yield `p = 0.375` (`2/2^3 = 0.25`).
- **Required Fix:** Change `0/17/3` to `1/15/4` in Table 4.3 L158.

#### `P1-2` — Factual Transcription Error in Table 2 (`WikiText-103 Prose Null` Train/Val Final Accuracy)
- **Location:** `FINDINGS_EXP_NEXT_12_TRACE_TRANSFER_2026-12-01.md` L75.
- **Reported:** `| WikiText-103 Prose Null | 0.0% | 0.0% | 0.0% | 0.0% | 0 |`.
- **Actual (`cache/exp_next_12_traces_wikitext_null.jsonl`):** Train Final Acc = **`0.3%`** (`1/300`, `pid=156` incidental regex fallback match to integer `5` in prose), Val Final Acc = **`2.0%`** (`2/100`, `pid=391, 397`), Test Final Acc = `0.0%` (`0/200`), Test Step Parse Rate = `0.0%`, Parsed Train Step Transitions = `0` (`exp_next_12_traces_manifest.json` did not serialize `stats_by_split` for `wikitext_null`, so `0.0%` was assumed rather than read from JSONL).
- **Required Fix:** Update L75 to `0.3%` (`0.0%` / `0.7%`) Train, `2.0%` (`0.0%` / `4.0%`) Val, `0.0%` Test, `0.0%` Test Step Parse Rate, `0` Parsed Train Step Transitions (noting incidental regex integer hits in Domain 2 prose).

#### `P1-3` — Missing Explicit Train-Time Programmatic Verifier Disclosure for `bank_pos` (`98.0%`) and `H4a` (`96.5%`)
- **Location:** `FINDINGS_EXP_NEXT_12_TRACE_TRANSFER_2026-12-01.md` L41, L141, L146, L153.
- **Issue:** `FINDINGS` prominently contrasts `bank_pos` (`98.0%`, `2.3×` its own teacher's `42.5%`) and `H4a` (`96.5%`) against the `Qwen3-4B` donor without explicitly stating anywhere in `FINDINGS` that partitioning `train` transitions into verified-correct `bank_pos` (`1,890`) vs. genuine first-error `bank_err` (`467`) **uses programmatic ground-truth verification of `train` step states** (i.e., an exact train-time verifier, unlike the zero-verifier uncurated `59.5%` student that consumes only raw ungraded donor text). Although pre-registered in `PREREGISTRATION_EXP_NEXT_12_EXEC.md` L80, leaving this unstated in `FINDINGS` creates a serious overclaiming risk that readers will mistake `98.0%` for zero-verifier black-box distillation.
- **Required Fix:** Explicitly distinguish in the Headline (L41), Table 4.2 (L141), and Section 4.3 (L153) between (a) **zero-verifier uncurated black-box transfer (`59.5%`, `+17.0 pp` over teacher)** and (b) **train-time programmatically verified step-curated transfer (`bank_pos = 98.0%`, `H4a = 96.5%`; zero test labels, requires ground-truth `train` step verifier)**.

#### `P1-4` — Headline & Master Scorecard Candor on `H4a`'s Synthetic Competing-Basin Weight Floor (`w_err = 1.500` vs. `w_nat = 0.247`)
- **Location:** `FINDINGS_EXP_NEXT_12_TRACE_TRANSFER_2026-12-01.md` L41, L98.
- **Issue:** While Section 4.3 Table (L157–158) candidly reports `w_nat = 0.247 → w_use = 1.500` alongside the zero-amplification `Qwen3-4B Natural` row (`pos_only = 98.0%`, `Shifted-Goldilocks = 96.5%`, `-1.5 pp`), the Headline (L41) and Master Scorecard (L98) present `w_err = 1.500` (`27.5% → 96.5%`) without stating inline that `1.500` is a **pre-registered synthetic weight floor** above `Qwen3-4B`'s pooled natural ratio `w_nat = 0.247` (where positive-only is *not* trapped and achieves `98.0%`).
- **Required Fix:** State explicitly in L41 and L98 that `w_err = 1.500` is a pre-registered competing-basin floor applied above `Qwen3-4B`'s pooled `w_nat = 0.247` (where `α = 0` already scores `98.0%` vs. shifted-Goldilocks `96.5%`, `-1.5 pp`). Optionally include our domain-disaggregated finding: `Qwen3-4B`'s Domain 1 *organically* sits in the competing-basin regime (`w_nat(D1) = 452/222 = 2.036 > 1.500`), whereas Domain 2's near-zero error rate (`w_nat(D2) = 15/1668 = 0.009`) pulls the pooled ratio below `1`.

---

### P2 Issues — Minor Precision, Transparency & Polish Improvements (`5`)

#### `P2-1` — Misstated Count of Wave 16-C Theorem 5a Fold-Level Gram Checks
- **Location:** `FINDINGS_EXP_NEXT_12_TRACE_TRANSFER_2026-12-01.md` L119.
- **Issue:** States `(80 fold comparisons + 6 global pairwise comparisons)`. Actual code (`bench_exp_next_12_trace_transfer.py` L493–515) calls `o_d_invariant_gram_distance` `4` times (`r_c1, r_c2, r_wa, r_wb`) for each of `2` donor pairs across `20` folds = **`160` fold-level inequalities** + `6` global = **`166` total** (`80` undercounts by `2×`).
- **Fix:** Update `80 fold comparisons` → `160 fold comparisons`.

#### `P2-2` — Strict Inequality Boundary Error in Table 5 (`p_holm <= 0.048`)
- **Location:** `FINDINGS_EXP_NEXT_12_TRACE_TRANSFER_2026-12-01.md` L194.
- **Issue:** Writes ``5/5 tests p_holm <= 0.048``. Exact `H1c` `p_holm = 0.0484409... > 0.048`, making the strict inequality false.
- **Fix:** Change to `p_holm <= 0.0484` (or `p_holm < 0.05`).

#### `P2-3` — `H1c` Directed-Asymmetry Marginality & `dim=64` vs. `dim=32` Headline Disambiguation
- **Location:** `FINDINGS_EXP_NEXT_12_TRACE_TRANSFER_2026-12-01.md` L39, L91, L118.
- **Issue:** `H1c` IUT passes narrowly at `p_holm = 0.04844` (`14/0/6`, 95% CI `[+0.0025, +0.0300]`) on the directed-asymmetry leg, whereas the spectral `PR` leg is overwhelmingly significant (`0/0/20`, `p_exact = 1.91e-06`). Our independent fragility check shows flipping even the single smallest positive fold (`+0.00939`) drops `w_plus` from `158` to `156` and raises `p_exact` to **`0.0583 > 0.05`** (failing the IUT). Additionally, L39 cites full-train `dim = 64` diagnostic numbers (`PR: 26.78 vs. 29.26`, `asym: 1.191 vs. 1.163`) immediately after the `20`-fold `dim = 32` `H1c` p-value (whose confirmatory means are `PR: 14.25 vs. 15.15`, `asym: 1.1647 vs. 1.1481`).
- **Fix:** Explicitly flag the marginal `p_holm = 0.0484` (`14/0/6`) sensitivity on directed asymmetry alongside the decisive `PR` divergence (`1.91e-06`), and tag L39's parenthetical numbers as `dim = 64` full-train.

#### `P2-4` — `H4b` Pair-Level vs. Fold-Level Aggregation Mixing & Deep Overlap / OOD Generalization Check
- **Location:** `FINDINGS_EXP_NEXT_12_TRACE_TRANSFER_2026-12-01.md` L42, L99, L168, L170.
- **Issue (Aggregation Clarity):** L168 reports `157`-pair means (`ctx = +0.1614`, `static = +0.1447`, `rand_P = +0.0048`, whose direct differences are `+0.0167` and `+0.1566`) alongside the `20`-fold unweighted Wilcoxon mean differences (`+0.0168` and `+0.1561`, derived from fold means `0.1609`, `0.1441`, `0.0047`) without explaining why `0.1614 - 0.0048 ≠ 0.1561` (unequal fold sizes of `5–11` negate steps per fold).
- **Issue (Overlap Structure & Independent OOD Verification):** L170 candidly reports `23/24` unique test intermediate integer overlap. Our independent audit uncovered the exact structure:
  - The 1 unseen signed test input value is **`v = 14`** (`4/157` test steps, indices `8, 26, 59, 101`), on which causal one-way reflection **holds decisively** (`ctx_dcos = +0.1478` vs. `static = +0.0944`, `own = +0.1496`, `rand_P = +0.0043`; `‖P(m - m_hat)‖ = 0.0297 < ‖Pd‖ = 0.2735`, strictly inside Lean anchor radius).
  - **Crucial caveat:** `-14` *did* appear twice as a `train` input (`-14 → 14`), so `0/24` test pairs had a completely unseen unsigned magnitude `|v|` (zero pairs where neither `+v` nor `-v` appeared in `train`).
  - **Independent Leave-One-Magnitude-Out (`±|v|` strictly held out) Stress Test:** Holding out *both* `+v` and `-v` from `train` across all `|v| ∈ {1..15}` (`30` held-out signed directions), causal context-anchored reflection **still generalizes strongly**: `ctx_dcos = +0.1441` vs. `static = +0.1187` (`+0.0254`, **`28/30` wins**), `own_dcos = +0.1472` (`89.0%` of gap closed), and **`30/30` (`100.0%`) strictly inside the Lean anchor radius** (driven by shared GPT-2 BPE polarity tokenization `['Ġvalue', 'Ġ=', 'Ġ<v>']` vs. `['Ġvalue', 'Ġ=', 'Ġ-', '<v>']` in `CC_dirJW_p0.5`).
- **Fix:** Clarify pair-level vs. fold-level means in L168, note in L170 that `v = 14` (`4` test steps) had `-14` in `train` (`0/24` unseen `|v|`), and optionally cite the clean `v = 14` / LOMO behavior.

#### `P2-5` — Minor IEEE-754 Rounding Note (`H6a`/`H6b`) & `H5a` Curated Diagnostic Parameter Specification
- **Location:** `FINDINGS_EXP_NEXT_12_TRACE_TRANSFER_2026-12-01.md` L44, L100–101, L146.
- **Details:**
  - `H6a`/`H6b` exact rational differences over `4,000` evaluations (`20` draws × `200` test problems) are `-71/4000 = -0.01775` and `-227/4000 = -0.05675`, which round to `-0.0178` and `-0.0568` (as printed in `FINDINGS` L100–101), whereas IEEE-754 representation (`-0.01774999999999991`, `-0.05674999999999987`) printed as `-0.0177` and `-0.0567` in `run_bench_exp_next_12.log`. Mathematically benign; worth noting if cross-checked programmatically against the log.
  - In L44 and L146, explicitly specify `shrink_lambda = 1.0` for the post-hoc curated `bank_pos` `K = 2` (`98.0%`) diagnostic so readers can reproduce it verbatim (noting `shrink_lambda = 0.0` yields `100.0%` vs. `60.5%`, `+39.5 pp`).
  - `H5a` uncurated null (`p_holm = 0.185`) and `H6a`/`H6b` null & `-5.7 pp` refutation (`p_holm = 2.25e-04`, backed by our independent check confirming Domain 1 prompt `logdet = 49.31` exceeds Domain 2 `45.05` by `+4.26`) are already framed with exemplary scientific candor.

---

## 6. Gate Checklist for Convergence Ledger (`CONV-018`) Promotion

- [x] Pre-run lock & SHA-256 provenance intact (`a1fd1513d`, zero post-hoc script/prereg edits)
- [x] Exact $2^m$ Wilcoxon & Holm–Bonferroni statistics independently reproduced (`13/13` hypotheses + diagnostics)
- [x] Strict OS process separation & Zero-NN/AST/PII compliance verified (`0` violations, `0` absolute home-path or local-username leaks)
- [x] Direct JSONL recomputation of per-op accuracies & curated `bank_pos` diagnostic verified
- [ ] Apply `P1-1` through `P1-4` (and recommended `P2-1` through `P2-5`) edits to `FINDINGS_EXP_NEXT_12_TRACE_TRANSFER_2026-12-01.md` before final archival / `CONV-018` ledger commit.
