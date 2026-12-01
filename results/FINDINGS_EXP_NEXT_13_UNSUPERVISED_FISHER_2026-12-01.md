---
# PROJECT 89 DOCUMENT METADATA
doc_id: findings-exp-next-13-unsupervised-fisher-001
version: 1.1.0
last_updated: 2026-12-01
status: verified
author: Antigravity
contributors:
  - Michael Sharpe

# DOCUMENT RELATIONSHIPS
parent_docs:
  - doc_id: prereg-exp-next-13-unsupervised-fisher-exec-001
    relationship: reports
  - doc_id: findings-exp-next-12-trace-transfer-001
    relationship: extends
  - doc_id: coherence-lattice-convergence-ledger-001
    relationship: updates
child_docs: []
related_docs:
  - doc_id: prereg-exp-next-12-trace-transfer-exec-001
    relationship: generalizes

# CONTENT CLASSIFICATION
domain: intelligence
sub_domain: zero_nn_unsupervised_fiber_transfer
keywords: exp_next_13, conv_019, wave17b, unsupervised_fiber_discovery, coherence_capital, self_consistency, precision_weighted_fisher, heteroscedastic, dihedral_d4, zero_nn, lean4, sharp_phase_boundary

# SYNCHRONIZATION
last_sync: 2026-12-01
sync_notes: v1.1.0 post-audit remediation (closing 3 P1 and 3 P2 text/candor items from Neon Xhigh R1 audit with 0 P0 and zero re-runs): fixes mean_pairwise_agreement_train (0.869), separates exact flip_v 3-draw step agreement (78.6%, 59.0% wrong-answer pair agreement) from full-train D3 agreement (82.2%) and EB-shrunk 9-prompt warm-start agreements (0.969/0.832/0.681), adds pre-registered adverse-sign T_agree vs single-draw temp=0.0 (-1.67 pp, p=0.500) and T_all3_mix/K1_M4 diagnostics, labels H2b 20-fold mean vs pooled rates, and sharpens Wave 17-B Thm 2(b) and Thm 4(b1/b2) regime wording.
---

# `EXP-NEXT-13` Findings: Unsupervised Coherence-Capital Fiber Discovery, Verifier-Free Self-Consistency & Precision-Weighted Fisher Querying (`CONV-019`, `zero_nn v0.8.0`)

> **Executive Verdict (`6 / 12` Pre-Registered Holm-Corrected Hypotheses Confirmed; `100%` of Mandatory Audits PASS):**
> On a strictly fresh, never-inspected 3-domain non-Abelian benchmark (`seed = 13000`, `N = 540` problems: `S_3` object swaps + `Aff(Z/31Z)` affine sign-flip arithmetic + brand-new **Dihedral $D_4$** 2D compass/mirror tracking), **pure Zero-NN analytical coherence geometry** (`zero_nn v0.8.0`, zero neural networks, zero backpropagation, zero teacher weights/logits/hidden states, zero symbolic simulator in student, zero hand-built state coordinate frames in `Z_CC`) confirmed **6 of 12** Holm-corrected hypotheses while **all 6 honest nulls cleanly mapped onto the sharp converse boundaries proved in Lean 4 Wave 17-B (`Foundation/main @ 76a373139`, `2,596` unified zero-`sorry` nodes)**:
> 1. **100% Unsupervised Transition-Graph Coherence Capital Fiber Discovery (`Z_CC`, ZERO hand-built state coordinate frames) WORKS (`H1a` `p_holm = 3.81e-05`, `H1b` `p_holm = 5.72e-06`):** Pure Zero-NN Coherence Capital on anonymous discrete state-transition graphs recovers `40.6%` held-out unseen-phrasing test accuracy (`78.3%` on `Aff(Z/31Z)`), beating `identity` (`16.1%`, `18/1/1`), `step_shuffled` (`14.4%`, `18/1/1`), and commuting maximal-torus `Abelian SO(2)^{12}` (`12.2%`, **`20/0/0`**, mean non-Abelian commutator `6.168`), while matching hand-built analytical state frames (`42.8%`) within `2.2 pp` and outperforming hand-built frames on both `D1` (`20.0% vs. 8.3%`) and `D3` (`23.3% vs. 20.0%`).
> 2. **100% Verifier-Free Self-Consistency Error Enrichment & Shifted-Goldilocks Escape WORK (`H2b` `p_holm = 5.72e-06`, `H2c` `p_holm = 1.95e-03`):** Without touching a single ground-truth `train` step label, `T_disagree` isolates **`69.2%` true step errors vs. `38.5%` in `T_agree`** (`+30.7 pp` 20-fold mean; pooled `150/227 = 66.1%` vs. `370/968 = 38.2%`, `+27.9 pp`; **`20/0/0` folds**), `T_agree` beats `T_disagree` **`19/0/1` (`38.9% vs. 19.4%`, `p = 1.91e-05`)**, and zero-verifier shifted-Goldilocks contrastive relaxation (`R^+_sc` vs. `R^-_sc`, `w_err = 1.500`) rescues rival-basin capture **`26.7% → 39.4%` (`+12.8 pp`, `13/6/1`)**.
> 3. **Fair 3-Domain Fiber-Bundle Dominance (`H4a` `p_holm = 3.42e-03`) & 3-Domain Equal-Token Fingerprinting (`H4c` `p_holm = 1.89e-04`) WORK:** Against a standalone fair pooled `K = 1` pipeline (`Z_CC_K1`, `12/12` global move clusters, `1.000` train / `0.920` test routing, own `val`-locked `λ`), `K = 3` (`38.9%`, `D2 = 78.3%`) strictly dominates `K = 1, M = 12` (`26.7%`, `D2 = 38.3%`, `+12.2 pp`, `14/4/2`; diagnostic `K = 1, M = 4` = `19.4%`) due to genuine fiber crowding (`max_off_diag_cos = 0.918` in `K = 1` vs. `0.212–0.635` in `K = 3`). Equal-token `O(d)` Gram fingerprinting separates `Qwen3-4B` from `Qwen3-0.6B` on `19/20` disjoint 3-domain folds (`0.1290 vs. 0.1167`, `thm5a_lower_bound_all_hold = True`).
> 4. **Sharp Lean 4 Wave 17-B Boundaries Empirically Hit (`H1c`, `H2a` teacher arm, `H3a–H3c`, `H4b` — Candid Nulls):** On `seed = 13000`, `Qwen3-4B`'s own single-step corruption exceeds `0.50` on **2 of 3 domains** (`D1`: `η = 0.594`, `swap_12 = 0.733`, `rotate_fwd = 0.714`; `D3`: `η = 0.598`, `flip_v = 0.808`, `flip_h = 0.716`, with structured multi-rival misconceptions outnumbering truth on `flip_v` and tying `rotate_fwd`), AND on `D3` `Qwen3-4B` exhibits **high-agreement systematic errors** (full-train `D3` step agreement `82.2%`, EB-shrunk warm-start agreement `83.2%`, and `flip_v` 3-draw step agreement `78.6%` despite `19.2%` `flip_v` accuracy), hitting Wave 17-B Theorem 2(b)'s systematic-bias converse on individual biased operators (`flip_h`, `turn_ccw`, `D1 swap_12`). Consequently: (i) `Z_CC` modestly edges `Qwen3-4B` on fair MC6 parity (`40.6% vs. 38.15%`, `+2.41 pp`, `p = 0.554`; `+3.89 pp` vs. `36.67%` raw EM) without Holm significance; (ii) `T_agree` (`38.89%`) does not improve over single-draw `temp = 0.0` (`40.56%`, `-1.67 pp`, `p = 0.500`); and (iii) Precision-Weighted Fisher **reverses the `EXP-NEXT-12` `H6b` no-prefix noise trap** at `50%` (`35.0% vs. 25.6%` no-prefix unweighted D-Opt, `+9.44 pp`, `12/6/2`, `p = 0.0273`) and boosts learnable **`D2` accuracy by `+21.7 pp` (`70.0% vs. 48.3%`)** against prefix-matched unweighted D-Opt, but 2-of-3-domain high-corruption dilution + inflated verifier-free $\hat{\tau}_{\text{D3}} = 0.480$ keep aggregate `H3a`–`H3c` (`+4.44 pp`, `+4.44 pp`, `+2.08 pp`) non-significant at Holm `α = 0.05`.

---

## 1. Provenance, Formal Spine & Mandatory Audit Verification

### 1.1 Exact Git Commits, Hashes & Software Lineage
- **Pre-Analysis Locked Commit (`wayfaring`):** `071034f0c969079e948b69f9ee0dfe25321ebed5` (`PREREGISTRATION_EXP_NEXT_13_EXEC.md` `v1.1.0`, locked after dual-model Neon Xhigh R2 `PASS (0 P0/0 P1/0 P2)` + Claude Opus 5.5 pre-run referee audit **prior to Process 1 completion and with zero traces analyzed**).
- **Pure Zero-NN Library (`platonic-manifolds`):** `0d66b4fcefb594ea68b39ba0f8375d15024a23cf` (`zero_nn v0.8.0`, `58/58` pytest PASS).
- **Lean 4 Formal Spine (`foundation`):** `76a3731393575b2f5455685181d2573da12f1e09` (`Foundation/main`, Wave 17-B `HeteroscedasticFisherAndUnsupervisedFiber.lean` merged after cold Neon Xhigh Lean referee **`APPROVE (0B/0S)`**; **`2,596` unified zero-`sorry` Lean 4 nodes**, `PROGRAM CHECK PASS`).
- **SHA-256 Fingerprints:**
  - `PREREGISTRATION_EXP_NEXT_13_EXEC.md`: `5a6c29df95b9118f53f2459d8264ad5d3735e93fd91718983fcf79716be7319c` (exact match between Process 1 collector manifest and Process 2 results!)
  - `bench_exp_next_13_unsupervised_fisher.py`: `794f2f10b61d2816d7671959396bea52bbda5af4373d6d42143891fd2a7b10d7`
  - `exp_next_13_traces_manifest.json`: `ae6b9c07e99d59b69626c79756465a38ad06c078f81a8027d7f3fa46113a3900`
  - Frozen `CC_dirJW_p0.5` atlas: `6af4d4fe8284c5ab25aafa802908a9b9cace9bd12f59890b4846b50a0ff686e0`

### 1.2 Mandatory Verification Audits (`ALL PASS`)
| Audit Gate | Required Threshold | Measured Value | Status |
| :--- | :--- | :--- | :--- |
| Split Disjointness (D1/D2/D3 names, objects, starts, op tuples, test phrasings) | `10 / 10` disjoint | **`10 / 10` `True`** | **PASS** |
| Strict Process Separation (`sys.modules` in Process 2) | `torch=False, mlx=False, transformers=False` | **`False / False / False`** | **PASS** |
| Orthogonal Step Operator Error (`max ‖RᵀR - I‖_F`) | `< 1e-13` | **`1.31e-14`** *(verified `< 1e-13` across all 12 JSON banks)* | **PASS** |
| Associative Rollout Path Error (`max ‖R_L⋯R_1 f_0 - (R_L⋯R_1) f_0‖`) | `< 1e-13` | **`6.58e-16`** *(verified across all 12 JSON models)* | **PASS** |
| Matrix Determinant Lemma Telescoping Error | `< 1e-12` | **`1.42e-14`** | **PASS** |
| Wave 16-C Theorem 5a Gram Lower Bound (`20/20` folds) | `All True` | **`True`** | **PASS** |
| Unsupervised `Z_CC` Coherence Capital Monotone-Legal (`K=3` + `K=1`) | `All True` | **`True`** | **PASS** |
| Out-of-Vocabulary Transitions Dropped (all 8 arms) | Logged & dropped | **`0` across all 8 arms** | **PASS** |
| Unsupervised `K = 3` Base Sector Purity (`train/val/test`) | Zero domain labels | **`1.000 / 1.000 / 1.000`** | **PASS** |
| Zero-Shot `M = 4` Unseen-Phrasing Routing (`train/val/test`) | Zero phrasing labels | **`1.000 / 1.000 / 1.000`** | **PASS** |
| Fair `K = 1` Global `M = 12` Routing (`train/val/test`) | `12` distinct clusters | **`12/12` (`1.000 / 1.000 / 0.920`)** | **PASS** |

---

## 2. Complete Pre-Registered Confirmatory Table (`12` Hypotheses Across `4` Holm-3 Families)

All `20`-fold contrasts use **exact two-sided $2^{20}$ paired Wilcoxon signed-rank tests** (requiring BOTH `mean_diff > 0` AND signed-rank direction $W^+ > \frac{1}{2}\sum r_i$) with Holm–Bonferroni familywise control ($\alpha = 0.05$) and valid IUT max-$p$ conjunctions. Process 2 runtime: **`7.6s`** recorded JSON compute (`7.8s` total log runtime including JSON write) on pure CPU float64.

| Family | Hypothesis | Contrast (`X` vs. `Y`) | `mean_diff` | `w / t / l` | `p_raw` | `p_holm` | Verdict |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **F1 (Holm-3)** | **`H1a`** | Unsupervised `Z_CC O(24)` (`40.6%`) vs. `identity` (`16.1%`) & `step_shuffled` (`14.4%`) *(IUT, binding: `identity`)* | **`+0.2444`** *(+0.2611 shuf)* | `18/1/1` *(18/1/1)* | `1.91e-05` *(1.14e-05)* | **`3.81e-05`** | **CONFIRMED** |
| **F1 (Holm-3)** | **`H1b`** | Unsupervised `Z_CC O(24)` (`40.6%`, comm=`6.168`) vs. `Abelian SO(2)^{12}` (`12.2%`, comm=`0.000`) | **`+0.2833`** | `20/0/0` | `1.91e-06` | **`5.72e-06`** | **CONFIRMED** |
| **F1 (Holm-3)** | **`H1c`** | Unsupervised `Z_CC O(24)` (`40.6%`) vs. `Qwen3-4B` fair MC6 parity (`38.15%`; raw EM `36.67%`) | `+0.0241` *(+0.0389 EM)* | `9/3/8` *(9/6/5)* | `5.54e-01` *(2.94e-01)* | `5.54e-01` | **NULL** |
| **F2 (Holm-3)** | **`H2a`** | Zero-verifier `T_agree` (`38.9%`) vs. `T_disagree` (`19.4%`) & `Qwen3-4B` MC6 (`38.15%`) *(IUT, binding: teacher)* | `+0.0074` *(+0.1944 dis)* | `9/3/8` *(19/0/1)* | `9.74e-01` *(1.91e-05)* | `9.74e-01` | **NULL** *(dis arm PASS)* |
| **F2 (Holm-3)** | **`H2b`** | Train `T_disagree` error (`69.2%`) vs. `T_agree` error (`38.5%`, `20/20` non-empty folds) | **`+0.3072`** | `20/0/0` | `1.91e-06` | **`5.72e-06`** | **CONFIRMED** |
| **F2 (Holm-3)** | **`H2c`** | Zero-verifier shifted-Goldilocks (`39.4%`) vs. positive-only `α=0` (`26.7%`, `w_err=1.500`, `R^+_sc` vs. `R^-_sc`) | **`+0.1278`** | `13/6/1` | `9.77e-04` | **`1.95e-03`** | **CONFIRMED** |
| **F3 (Holm-3)** | **`H3a`** | `25%` (`k=68`) Prec-Weighted Fisher (`24.4%`, `F_ld=12.13`) vs. Prefix-Matched Unw D-Opt (`20.0%`, `F_ld=11.69`) | `+0.0444` *(ΔF=`+0.44`)* | `10/3/7` | `3.75e-01` | `1.00e+00` | **NULL** |
| **F3 (Holm-3)** | **`H3b`** | `50%` (`k=135`) Prec-Weighted Fisher (`35.0%`, `F_ld=16.69`) vs. Prefix-Matched Unw D-Opt (`30.6%`, `F_ld=16.18`) | `+0.0444` *(ΔF=`+0.50`)* | `10/4/6` | `3.68e-01` | `1.00e+00` | **NULL** |
| **F3 (Holm-3)** | **`H3c`** | `50%` (`k=135`) Prec-Weighted Fisher (`35.0%`, `F_ld=16.69`) vs. `20`-draw Uniform Random (`32.9%`, `F_ld=15.67`) | `+0.0208` *(ΔF=`+1.02`)* | `11/0/9` | `6.02e-01` | `1.00e+00` | **NULL** |
| **F4 (Holm-3)** | **`H4a`** | `K = 3` base-sector bundle (`38.9%`) vs. Fair pooled `K = 1, M = 12` (`26.7%`, own `val`-locked `λ`) | **`+0.1222`** | `14/4/2` | `1.71e-03` | **`3.42e-03`** | **CONFIRMED** |
| **F4 (Holm-3)** | **`H4b`** | Brand-new `D3` ($D_4$) alone: `Z_CC O(24)` (`23.3%`) vs. `Abelian` (`10.0%`) & `step_shuffled` (`20.0%`) *(IUT)* | `+0.0333` *(+0.1333 ab)* | `9/5/6` *(7/12/1)* | `8.38e-01` *(5.47e-02)* | `8.38e-01` | **NULL** |
| **F4 (Holm-3)** | **`H4c`** | 3-domain-stratified equal-token `O(d)` Gram distance: cross (`0.1290`) vs. within (`0.1167`) | **`+0.0124`** | `19/0/1` | `6.29e-05` | **`1.89e-04`** | **CONFIRMED** |

---

## 3. Detailed Model Breakdown & Transparent Diagnostics

### 3.1 Family 1 — Unsupervised Coherence-Capital Fiber (`Z_CC`) vs. Hand-Built Diagnostic & Baselines (`test`, `N = 180`)

| System (Zero Neural Weights in All Students) | Overall `test` | `D1` ($S_3$) | `D2` (`Aff(Z/31Z)`) | `D3` ($D_4$) | Mean Commutator |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`ZeroNN_O24(Z_CC)` — 100% Unsupervised Fiber (`Qwen3-4B`, `λ=0.1`)** | **`40.56%`** | **`20.00%`** | **`78.33%`** | **`23.33%`** | `6.168` |
| `Hand-Built Diag O(24)` — Analytic State Frames (`Qwen3-4B`, `λ=0.1`) | `42.78%` | `8.33%` | `100.00%` | `20.00%` | `3.777` |
| `Qwen3-4B` Black-Box Teacher (Fair 6-Candidate Parity `MC6`) | `38.15%` | — | — | — | — |
| `Qwen3-4B` Black-Box Teacher (Raw Open-Ended EM; `1` parse fail, `15` OOC) | `36.67%` | `11.67%` | `78.33%` | `20.00%` | — |
| `Candidate-Structure-Only Baseline` (Zero prompt / zero trace input) | `28.47%` | `16.67%` | `45.56%` | `23.19%` | — |
| `Z_CC O(24) Fair Pooled K = 1, M = 12` (Single-draw `Qwen3-4B`) | `25.56%` | `10.00%` | `38.33%` | `28.33%` | `3.049` |
| `Z_CC Identity (R = I)` | `16.11%` | `13.33%` | `20.00%` | `15.00%` | `0.000` |
| `Z_CC Step-Shuffled Control` | `14.44%` | `16.67%` | `6.67%` | `20.00%` | `6.425` |
| `Z_CC O(24) (Qwen3-0.6B Weak Donor)` (`10.0%` raw teacher EM) | `12.78%` | `10.00%` | `18.33%` | `10.00%` | `4.711` |
| `Z_CC Abelian SO(2)^{12}` (Maximal Commuting Torus) | `12.22%` | `13.33%` | `13.33%` | `10.00%` | `0.000` |

**Key Structural Takeaways:**
- Without a single hand-built state coordinate (zero slot permutations, zero cyclotomic cosines/sines, zero $D_4$ matrices), pure Zero-NN Coherence Capital on anonymous discrete transition graphs constructs well-conditioned unit-sphere sector fibers (`D3`: `d_eff = 7.04`, `max_off_diag_cos = 0.309`; `D1`: `d_eff = 5.52`, `max_off_diag_cos = 0.212`; `D2`: `d_eff = 22.45`, `max_off_diag_cos = 0.635`; `monotone_legal = True` across all sectors).
- On `D2` (`Aff(Z/31Z)`), unsupervised `Z_CC` reaches **`78.3%`** (`+32.8 pp` above the candidate-structure baseline `45.6%`, matching `Qwen3-4B`'s own `78.3%` on unseen phrasings) — compared against `100.0%` for hand-built cyclotomic frames (a genuine `21.7 pp` finite-sample gap when discovering a `31`-state non-Abelian group from only `343` transitions in `24D`). Conversely, on noisy `D1` and `D3`, unsupervised `Z_CC` actually outperforms hand-built frames (`20.0% vs. 8.3%` on `D1`; `23.3% vs. 20.0%` on `D3`).

### 3.2 Family 2 — Verifier-Free Self-Consistency Diagnostics & Correlated-Bias Physics
- **Locked threshold (`val`-only):** `min_agree = 2` (`n_agree = 968`, `n_disagree = 227`, exact `mean_pairwise_agreement_train = 0.869` [`0.8687`, `n = 993` steps with `≥ 2` parsed draws]).
- **Per-Domain Single-Step Purity (`train`, post-hoc evaluation ONLY):**
  - `D1` ($S_3$): raw `40.6%` (`123/303`) → `T_agree` `42.3%` (`123/291`) vs. `T_disagree` error **`69.2%`** (`81/117`).
  - `D2` (`Aff(Z/31Z)`): raw `98.8%` (`339/343`) → `T_agree` `98.8%` (`339/343`) vs. `T_disagree` error **`40.0%`** (`2/5`).
  - `D3` ($D_4$): raw `40.2%` (`138/343`) → `T_agree` `40.7%` (`136/334`) vs. `T_disagree` error **`63.8%`** (`67/105`); full-train `D3` step agreement = **`82.2%`** (`0.8222`), and `flip_v` 3-draw step agreement = **`78.6%`** (`0.7863`, with `59.0%` wrong-answer pair agreement despite `19.2%` `flip_v` accuracy).
  - **20-Fold Mean vs. Pooled `H2b`:** 20-fold mean `T_disagree` error **`69.2%`** vs. `T_agree` error **`38.5%`** (`+30.7 pp`, `20/0/0`, `p_holm = 5.72e-06`); pooled counts **`150/227 = 66.1%`** vs. **`370/968 = 38.2%`** (`+27.9 pp`).
- **Pre-Registered `H2a` Secondary Comparators & Diagnostics (`test`, `N = 180`):**
  - `T_agree` (`38.89%`) vs. **single-draw `temp = 0.0` `Z_CC O(24)` (`40.56%`)**: **`-1.67 pp`** (`w/t/l = 1/16/3`, `p = 0.500` — candid adverse-sign null reflecting `min_agree = 2` retaining `968/989` transitions under correlated `D1`/`D3` bias).
  - `T_agree` (`38.89%`) vs. **`Qwen3-4B` raw open-ended EM (`36.67%`)**: `+2.22 pp` (`w/t/l = 9/4/7`, `p = 0.578`).
  - **Pooled 3-draw mixture (`T_all3_mix`)**: `37.22%`; **Fair `K = 1, M = 12` (`T_agree`)**: `26.67%`; **Diagnostic `K = 1, M = 4` (`T_agree`)**: `19.44%`.
  - **Size-Matched `H2a` Diagnostic (`n = 227` transitions, `10` draws):** Subsampled `T_agree` achieves **`23.8% ± 3.6%`** vs. `T_disagree` `19.4%` (`13/1/6`, `p = 0.0581`), confirming that `T_agree`'s full-sample `38.9% vs. 19.4%` advantage (`19/0/1`, `p = 1.91e-05`) combines genuine purity gain with higher sample coverage (`968` vs. `227` transitions).
- **Zero-Verifier Contrastive Relaxation (`H2c`):**
  - Under the pre-registered competing-basin floor (`w_err = 1.500`, `locked gold_frac = 0.10`), shifted-Goldilocks rescues **`26.7% → 39.4%`** (`+12.8 pp`, `13/6/1`, **`p_holm = 1.95e-03`**) using strictly verifier-free `R^+_sc` vs. `R^-_sc` banks.
  - Under the un-amplified natural ratio (`w_nat = 227/968 = 0.235 < 1`), positive-only is ALREADY uncaptured (`40.6%` vs. `39.4%` shifted-Goldilocks, `-1.1 pp`, `p = 0.727`), matching Wave 16-C Theorem 4's exact `w_err < 1` non-capture regime cleanly!

### 3.3 Family 3 — Precision-Weighted Fisher Querying & Transparent Draw-Budget Accounting
- **Verifier-Free Warm-Start Precision Estimates (`27` prompts: `9` per unsupervised sector, `54` extra `temp = 0.8` probe draws, ZERO ground-truth labels):**
  - Empirical-Bayes-shrunk warm-start sector agreements (`prior_strength = 2.0`): **`D2 = 0.969`**, `D3 = 0.832`, `D1 = 0.681` (raw 9-prompt warm-start means: **`D2 = 1.000`**, `D3 = 0.833`, `D1 = 0.648`).
  - Val-locked precision weights (`power = 4.0`, `floor = 0.0`, `eps_reg = 1.0`, `min_tau = 0.01`): **`τ_D2 = 0.880`**, **`τ_D3 = 0.480`**, **`τ_D1 = 0.215`**.
- **Domain Allocation & Test Accuracy Comparison:**

| Budget Regime | Strategy | Unique Prompts | Total LLM Calls | Domain Allocation (`D1 / D2 / D3`) | Fisher `log det` | Overall `test` | `D2` Clean Acc | `p` vs. Prec |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`25%` (`H3a`)** | **Prec-Weighted Fisher** | `68` | `122` | **`15 / 30 / 23`** | **`12.13`** | `24.44%` | **`43.33%`** | — |
| `25%` (`H3a`) | Prefix-Matched Unw D-Opt (`τ≡1`) | `68` | `68` | `29 / 20 / 19` | `11.69` | `20.00%` | `26.67%` | `0.375` |
| `25%` (Diag) | No-Prefix Unw D-Opt (`H6b` trap) | `68` | `68` | `31 / 19 / 18` | `11.89` | `28.33%` | — | `0.320` |
| `25%` (Diag) | `20`-Draw Uniform Random | `68` | `68` | `~23 / 23 / 23` | `10.99` | `22.81%` | — | `0.602` |
| **`50%` (`H3b/H3c`)** | **Prec-Weighted Fisher** | `135` | `189` | **`37 / 55 / 43`** | **`16.69`** | **`35.00%`** | **`70.00%`** | — |
| `50%` (`H3b`) | Prefix-Matched Unw D-Opt (`τ≡1`) | `135` | `135` | `66 / 36 / 33` | `16.18` | `30.56%` | `48.33%` | `0.368` |
| `50%` (Diag) | No-Prefix Unw D-Opt (`H6b` trap) | `135` | `135` | **`67 / 35 / 33`** | `16.29` | `25.56%` | — | **`0.0273`** |
| `50%` (`H3c`) | `20`-Draw Uniform Random | `135` | `135` | `~45 / 45 / 45` | `15.67` | `32.92%` | — | `0.602` |
| **Equal-Draw Diag** | **Prec-Weighted Fisher (`k=81 + 54`)** | **`81`** | **`135`** | **`19 / 35 / 27`** | `13.23` | `30.56%` | `56.67%` | `0.848` vs. `unw_pref(135)` |

- **Exact Mechanistic Reading:** No-prefix homoscedastic D-Opt fell into the exact same noise trap as `EXP-NEXT-12` `H6b` (`67` prompts dumped into `15.6%`-accurate `D1` → `25.6%` test accuracy), and Precision-Weighted Fisher beat No-Prefix D-Opt cleanly (`35.0% vs. 25.6%`, `+9.44 pp`, `12/6/2`, `p = 0.0273`), while lifting clean **`D2` accuracy by `+21.7 pp` (`70.0% vs. 48.3%`)** at `50%` and **`+16.7 pp` (`43.3% vs. 26.7%`)** at `25%` relative to Prefix-Matched Unweighted D-Opt. At strict equal-total-draw parity (`135` LLM calls: `k = 81 + 54` probe draws), Precision-Weighted Fisher (`30.56%`, `D2 = 56.7%`) matched Prefix-Matched Unweighted D-Opt (`30.56%`, `D2 = 48.3%`) despite `40%` fewer unique training prompts (`81` vs. `135`), while trailing Uniform Random (`32.92%`, `p = 0.504`) because `54` probe calls reduce unique prompt coverage when only `1` of `3` sectors is cleanly learnable.

---

## 4. Exact Wave 17-B Lean 4 Theorem vs. Empirical Mechanism Map

Every single confirmed win **and** every single honest null in `EXP-NEXT-13` aligns with the exact mathematical regimes proved in `Foundation/Rung0_Substrate/HeteroscedasticFisherAndUnsupervisedFiber.lean` (`76a373139`):

| Wave 17-B Lean 4 Theorem | Proven Mathematical Law / Sharp Boundary | `EXP-NEXT-13` Empirical Observation |
| :--- | :--- | :--- |
| **Thm 1:** `heteroscedastic_fisher_dopt_and_noise_trap_law` | Unweighted D-Opt traps budget in high-leverage noisy sectors; precision-weighted Fisher $\log\det(I + \varepsilon^{-1}\sum \tau_i x_i x_i^\top)$ strictly dominates when $\tau_i$ reflects true sector reliability. | **Partially verified + boundary exposed:** Unweighted D-Opt again trapped `67/135` prompts in noisy `D1` (`25.6%`). Precision-weighted Fisher reversed allocation (`37 D1 / 55 D2 / 43 D3`), beating no-prefix D-Opt (`+9.44 pp`, `p = 0.0273`) and lifting clean `D2` `+21.7 pp` (`70.0% vs. 48.3%`) over prefix-matched D-Opt; however, verifier-free $\hat{\tau}_{\text{D3}} = 0.480$ was inflated by correlated `D3` bias, diluting aggregate `H3a`–`H3c` below Holm `0.05`. |
| **Thm 2:** `verifier_free_self_consistency_purity_and_disagreement_law` | **(c)** Disagreement pairs are provably error-enriched; **(b)** Agreement amplifies purity **iff** $E_2 < q(1-q)$ and **reverses** under dominant correlated bias ($q(1-q) < p_{e_0}^2$); **(d)** Shifts competing-basin escape threshold. | **BOTH halves confirmed:** **(c)** `H2b` confirmed **`20/0/0`** (`69.2% vs. 38.5%` 20-fold mean; `66.1% vs. 38.2%` pooled, `p_holm = 5.72e-06`); **(d)** `H2c` confirmed **`13/6/1`** (`26.7% → 39.4%`, `p_holm = 1.95e-03`); **(b) converse** hit directly on individual biased operators (`D3 flip_h`, `D3 turn_ccw`, `D1 swap_12`), leaving aggregate `D3` `T_agree` nearly flat (`40.2% → 40.7%`) despite `82.2%` full-train `D3` step agreement (`78.6%` on `flip_v`), explaining the `H2a` teacher-arm and single-draw nulls. |
| **Thm 3:** `unsupervised_transition_graph_equivariant_fiber_law` | Pure Zero-NN Coherence Capital on an opaque transition graph induces exact orthogonal non-Abelian representations $R_m \in O(d)$ with zero hand-built state coordinate frames; compact fiber crowding separates `K = 3` from pooled `K = 1`. | **Strongly confirmed:** `H1a` (`p_holm = 3.81e-05`), `H1b` (`20/0/0`, `p_holm = 5.72e-06`), and fair `H4a` (`K=3` `38.9%` vs. pooled `K=1, M=12` `26.7%`, `p_holm = 3.42e-03`, `max_off_diag_cos` `0.918` vs. `0.212–0.635`). |
| **Thm 4:** `noisy_transition_moment_procrustes_denoising_law` | **(b1)** Under unbiased/irrep-cancelled errors ($E = 0$), polar Procrustes uniquely recovers $R^*$ for **all $\eta < 1$**; **(b2)** Against a single coherent adversarial rival operator $E \in O(d)$, recovery obeys a **sharp $\eta < 1/2$ threshold** above which polar Procrustes locks onto $E$ instead of $R^*$. | **Exact multi-rival high-corruption regime hit:** On `D2` (`η = 0.012 ≪ 1/2`), `Z_CC` hits `78.3%` (`100.0%` hand-built). On `D1` (`η = 0.594`: `swap_12 = 0.733`, `rotate_fwd = 0.714`) and `D3` (`η = 0.598`: `flip_v = 0.808`, `flip_h = 0.716`, where `Qwen3-4B` flips `side` correctly `75.8–88.5%` of the time but applies structured wrong compass rotations — multi-rival corruption where competing wrong modes outnumber `flip_v` and tie `rotate_fwd`), even hand-built frames cap at `8.3%` (`D1`) and `20.0%` (`D3`), explaining `H1c` and `H4b` cleanly. |

---

## 5. Honest Scope Boundaries & Next Geometric Direction (`EXP-NEXT-14` Candidate)

1. **No Overclaim on Verifier-Free Precision Under Correlated Misconception:** `EXP-NEXT-13` establishes a crisp, fundamental theorem-backed boundary: **multi-draw self-consistency reliably isolates *inconsistent* errors (`H2b`, `20/0/0`), but cannot detect *consistently repeated systematic misconceptions*** (such as `Qwen3-4B`'s `D3` compass errors: `82.2%` full-train `D3` step agreement / `83.2%` EB-shrunk warm-start agreement at `40.2%` step accuracy, and `78.6%` 3-draw step agreement [`59.0%` wrong-answer pair agreement] on `flip_v` at `19.2%` accuracy). Detecting systematic misconceptions without a ground-truth domain simulator requires an **algebraic self-consistency check** — specifically **group-theoretic involution & cycle closure** ($R_{\text{flip}}^2 = I$, $R_{\text{turn}}^4 = I$, $R_{\text{cw}} R_{\text{ccw}} = I$, loop-holonomy defect $\Vert R_{m_k} \cdots R_{m_1} - I\Vert_F$ on returning paths), which detects coherent wrong operators strictly from the discovered fiber algebra with zero ground-truth labels!
2. **Audit Disclosure:** Pre-run review was dual-model (**Neon Xhigh R2 `PASS (0 P0/0 P1/0 P2)`** + **Claude Opus 5.5** pre-run audit catching 3 comparator hardenings all fixed in `v1.1.0` prior to analysis). Post-run audit and Wave 17-B Lean 4 audit were conducted by cold **Neon Xhigh** referees (Claude Opus CLI hit its 5-hour account quota immediately after the pre-run audit).
3. **Preservation:** All scripts, manifests, raw JSONLs, logs, and results remain archived locally; zero neural weights or backprop were used anywhere in Process 2 or `zero_nn v0.8.0`.
