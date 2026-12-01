---
# PROJECT 89 DOCUMENT METADATA
doc_id: prereg-exp-next-13-unsupervised-fisher-exec-001
version: 1.1.0
last_updated: 2026-12-01
status: locked-pre-analysis
author: Antigravity
contributors:
  - Michael Sharpe

# DOCUMENT RELATIONSHIPS
parent_docs:
  - doc_id: findings-exp-next-12-trace-transfer-001
    relationship: extends
  - doc_id: coherence-lattice-convergence-ledger-001
    relationship: executes
child_docs: []
related_docs:
  - doc_id: prereg-exp-next-12-trace-transfer-exec-001
    relationship: generalizes

# CONTENT CLASSIFICATION
domain: intelligence
sub_domain: zero_nn_unsupervised_fiber_transfer
keywords: exp_next_13, conv_019, wave17b, unsupervised_fiber_discovery, coherence_capital, self_consistency, precision_weighted_fisher, heteroscedastic, dihedral_d4, zero_nn, lean4

# SYNCHRONIZATION
last_sync: 2026-12-01
sync_notes: Pre-analysis hardened execution pre-registration (v1.1.0, locked prior to Process 2 analysis after dual-model Neon Xhigh R2 + Claude Opus 5.5 pre-run audit): adds fair pooled K=1 (M=12, val-locked lambda) comparator for H4a, fair 6-candidate multiple-choice teacher scoring (MC6) for H1c/H2a, prefix-matched unweighted D-Opt comparator for H3a/H3b, exact fractional tie-breaking, candidate-structure baseline, size-matched H2a diagnostic, and full hyperparameter disclosure.
---

# Locked Execution Pre-Registration: `EXP-NEXT-13` — Unsupervised Coherence-Capital Fiber Discovery, Verifier-Free Self-Consistency & Precision-Weighted Heteroscedastic Fisher Querying (`CONV-019` Candidate, `zero_nn v0.8.0`)

> **Status:** `LOCKED PRE-ANALYSIS (v1.1.0)` — `v1.0.0` locked before collecting any `seed = 13000` black-box donor traces; `v1.1.0` hardened Process 2 comparators (`H1c`/`H2a` MC6 teacher parity, `H3a`/`H3b` prefix-matched unweighted D-Opt, `H4a` fair pooled `K=1 M=12`) strictly from Claude Opus 5.5 pre-run referee feedback **before Process 1 finished and with zero traces analyzed**.
> **Zero Double-Dipping Guarantee:** Uses a strictly fresh, never-inspected `seed = 13000` 3-domain benchmark (`N = 540` problems: `270` train / `90` val / `180` test across `20` disjoint folds), adding a brand-new 3rd non-Abelian domain (**Dihedral Group $D_4$** 2D compass rotation & horizontal/vertical mirror tracking).
> **Formal Spine:** Directly operationalizes all **4 machine-checked `.rooted` Rung-0 theorems** of Lean 4 Wave 17-B (`Foundation/Rung0_Substrate/HeteroscedasticFisherAndUnsupervisedFiber.lean`):
> 1. `heteroscedastic_fisher_dopt_and_noise_trap_law` — explains `EXP-NEXT-12` `H6b`'s refutation under heteroscedastic teacher noise and proves precision-weighted Fisher D-optimality $\log\det(I + \varepsilon^{-1}\sum_{i \in S} \tau_i x_i x_i^\top)$ strictly dominates unweighted homoscedastic D-optimality.
> 2. `verifier_free_self_consistency_purity_and_disagreement_law` — proves quadratic Bayes purity amplification on multi-draw agreement ($q > r$) and guaranteed error enrichment on disagreement pairs ($y_1 \ne y_2$), enabling both **verifier-free precision weights $\hat{\tau}_s$** and **verifier-free contrastive basins (`R^+_sc` vs. `R^-_sc`)**.
> 3. `unsupervised_transition_graph_equivariant_fiber_law` — proves that pure Zero-NN Coherence Capital on an **opaque anonymous state-transition graph** induces exact non-Abelian orthogonal representations $R_m \in O(d)$ with zero hand-built state coordinate frames.
> 4. `noisy_transition_moment_procrustes_denoising_law` — proves polar Procrustes uniquely recovers true $R^*$ on an unsupervised fiber even under substantial black-box transition corruption.
> **Hard Zero-NN & Black-Box Contract:** **Zero Neural Networks, Zero Backpropagation, Zero Autograd, Zero SGD, Zero Teacher Weights/Logits/Hidden States, Zero Symbolic Simulator in Student, Zero Hand-Built State Coordinate Frames in the Primary Unsupervised Fiber (`Z_CC`), and Zero Ground-Truth `train` Step Labels Ever Used for Fitting, Filtering, or Hyperparameter Selection** (post-hoc single-step grading is computed strictly for `H2b` error-enrichment evaluation only). State regex parsers extract discrete text state tokens per domain surface format without injecting geometric coordinates, and `step_norm_texts` canonicalize step phrases while `train/val` vs. `test` phrasings remain strictly disjoint.

---

## 1. Fresh 3-Domain Non-Abelian Benchmark (`N = 540`, `seed = 13000`, Strict Disjointness)

All `540` problems are split into `270` `train` (`90` per domain), `90` `val` (`30` per domain), and `180` `test` (`60` per domain, packed into `20` strictly disjoint `9`-problem folds of `3 D1 + 3 D2 + 3 D3` each), every problem evaluated against **`6` distinct near-miss final-state candidates (`1/6 = 16.7%` uniform chance across all 3 domains)**:

1. **Domain 1 — Non-Abelian $S_3$ Object-Swap & Cycle Tracking (`6` states, `3–4` steps):**
   - Strictly disjoint `train`/`val`/`test` entity names, objects, op tuples, and unseen `test` phrasing (`exchange` / `shift forward loop` vs. `swap` / `cycle rotate forward`).
2. **Domain 2 — Non-Commutative Affine Arithmetic & Sign-Flip Tracking (`31` states `[-15, 15]`, `3–4` steps):**
   - Strictly disjoint `train`/`val`/`test` start integers, op tuples, and unseen `test` phrasing (`times 2`, `flip its sign`, `plus 3`, `minus 1` vs. `multiply by 2`, `reverse the sign`, `add 3`, `subtract 1`).
3. **Domain 3 — Brand-New Non-Abelian Dihedral $D_4$ 2D Compass & Mirror Orientation Tracking (`8` states `(facing ∈ {North, East, South, West}, side ∈ {up, down})`, `3–4` steps):**
   - `4` non-commuting moves: `turn_cw` (`90°` clockwise, `side` unchanged), `turn_ccw` (`90°` counterclockwise, `side` unchanged), `flip_h` (horizontal mirror across N-S line: `East ↔ West`, `side` flips `up ↔ down`), `flip_v` (vertical mirror across E-W line: `North ↔ South`, `side` flips `up ↔ down`). Every sequence guaranteed non-commuting (`turn_cw ∘ flip_h ≠ flip_h ∘ turn_cw`).
   - **Strict Disjointness:**
     - `train` starts: `(North, up), (East, down), (South, up), (West, down)`
     - `val` starts: `(East, up), (West, up)`
     - `test` starts: `(North, down), (South, down)`
     - Strictly disjoint operation tuples `(op_1, ..., op_L)` across `train`/`val`/`test`.
     - Strictly disjoint phrasing verified at `4/4` (`100%`) zero-shot alignment on frozen `CC_dirJW_p0.5`:
       - `train`/`val`: `"turn right 90"`, `"turn left 90"`, `"flip horizontal"`, `"flip vertical"`
       - `test`: `"rotate right quarter"`, `"rotate left quarter"`, `"mirror horizontal"`, `"mirror vertical"`

---

## 2. Black-Box Donor Runs (Process 1 — Separate OS Process)

- **Teacher A (Strong):** `mlx-community/Qwen3-4B-4bit` (`temp = 0.0` on all `540` prompts; plus `2` independent `temp = 0.8` train-only draws `s1, s2` at seeds `13101, 13102` for verifier-free self-consistency!).
- **Teacher B (Same-Family Weak):** `mlx-community/Qwen3-0.6B-4bit` (`temp = 0.0` on all `540` prompts).
- All donors use `max_tokens = 140`, `enable_thinking = False`, and `add_special_tokens = False` (no duplicate BOS).

---

## 3. Pure Zero-NN Analytical Student (`zero_nn v0.8.0`, Process 2)

1. **Unsupervised Base Sectors ($B^{32}$, `K = 3`) & Unsupervised Zero-Shot Move Routing ($M_{\text{ops}} = 4$):**
   - Train-only `32D` PCA of mean-centered frozen `CC_dirJW_p0.5` prompt embeddings → unsupervised `K = 3` spherical k-means sectors on `train` `B^{32}` → unsupervised `M_{\text{ops}} = 4` move centroids per sector strictly on `train` step instruction embeddings.
2. **Unsupervised Transition-Graph Coherence Capital Fiber Discovery (`Z_CC`, Wave 17-B Thm 3 — ZERO Hand-Built State Coordinate Frames!):**
   - Every parsed state across all 3 domains is mapped to a discrete opaque symbol ID (zero slot tensor, zero cyclotomic `cos/sin`, zero $D_4$ group matrix; `discover_unsupervised_transition_fiber` never inspects or parses symbol strings).
   - Inside each unsupervised `train` base sector `s ∈ {0, 1, 2}`, build the empirical transition graph strictly from Teacher A's raw emitted `train` transitions and run `discover_unsupervised_transition_fiber(..., dim=24, p=1.0, n_steps=80, self_loop=0.5, seed=13001+s)` (pure Zero-NN Coherence Capital, independent per-sector seeds, shared compact `24D` fiber $F^{24}$, zero SVD, zero NNs!).
   - Fit base-sector orthogonal Procrustes step operators `R_{s, m} ∈ O(24)` (`shrink_lambda ∈ {0.0, 0.1, 1.0, 5.0}` locked on `val`) + commuting maximal-torus `Abelian SO(2)^{12}` (`12` angles vs. `276` parameters in `O(24)`), `step_shuffled`, and `identity (R = I)` comparators on the EXACT SAME discovered fiber `Z_CC`!
   - **Fair Pooled `K = 1` Global Baseline (`H4a`):** Build a standalone flat `K = 1` pipeline on a single pooled `24D` unsupervised fiber `Z_CC_K1` (`n_sectors = 1`, `45 > 24` total opaque states in one flat space), with global unsupervised `M = 12` move clustering (`3 × 4` operators, zero move-ID collision across domains) and its own `shrink_lambda ∈ {0.0, 0.1, 1.0, 5.0}` locked strictly on `val` (plus global `M = 4` reported as a diagnostic).
   - **Fair 6-Candidate Teacher Scoring Parity (`H1c`, `H2a`):** Because the Zero-NN student selects from `6` discrete candidates (`1/6` chance floor, exact `1/n_tied` fractional tie credit), Teacher A (`Qwen3-4B`) is scored on the **exact same 6-candidate multiple-choice expectation (`teacher_mc6`)** as the confirmatory comparator: `1.0` if parsed final equals ground truth, `0.0` if parsed final matches a distractor candidate, and `1/6` if parse-failed, truncated, or out-of-candidate. Raw open-ended exact-match accuracy, parse-failure rate, out-of-candidate rate, and a candidate-structure-only baseline (zero prompt/trace input) are reported transparently as diagnostics.
   - Also evaluate a **transparent diagnostic** comparing `Z_CC` (unsupervised discovered fiber) head-to-head against hand-built analytical fibers (`S_3` 9D + `Aff(Z/31Z)` 11D cyclotomic + `D_4` 8D permutation basis embedded in `R^{24}`).
3. **Verifier-Free Self-Consistency Denoising & Contrastive Basins (`zero_nn v0.8.0`, Wave 17-B Thm 2):**
   - Partition Teacher A's 3 `train` draws (`temp=0.0, s1, s2`) strictly via `filter_transitions_by_self_consistency(..., min_agree=min_ag)` (`min_ag ∈ {2, 3}` locked on `val`, ZERO ground-truth `train` step labels!) into `T_agree` (`R^+_sc`) and `T_disagree` (`R^-_sc`, singleton conflicting draws on steps with `≥ 2` distinct parsed transitions). Any transition containing an out-of-vocabulary symbol is logged and dropped prior to bank fitting; also report a size-matched `T_agree` subsample diagnostic (`10` deterministic draws at `min(|T_agree|, |T_disagree|)`).
   - Run shifted-Goldilocks competing-basin relaxation (`w_err = 1.500`, `gold_frac ∈ {0.10, 0.25, 0.50, 0.75}` locked on `val`, basin-symmetric nematic orientation) comparing `shifted_goldilocks` vs. `positive_only (α = 0)` strictly using the **zero-verifier** `R^+_sc` and `R^-_sc` banks! (Also report un-amplified natural ratio `w_nat = |T_disagree| / |T_agree|` and direct rollouts transparently!)
4. **Precision-Weighted Heteroscedastic Fisher D-Optimal Querying (`zero_nn v0.8.0`, Wave 17-B Thm 1):**
   - Select a deterministic balanced `10%` warm-start probe (`27` prompts: `9` per unsupervised `K = 3` base sector), measure **verifier-free** pairwise agreement rate across `Qwen3-4B`'s 3 draws inside each sector, estimate sector precision weights $\hat{\tau}_s$ via `fit_self_consistent_precision_weights` (`prior_strength = 2.0`, grid `power ∈ {1.0, 2.0, 4.0} × baseline_floor ∈ {0.0, 0.25, 0.50}` locked strictly on `val` at `k = 68`, `min_tau = 0.01`, unit-prior Bayesian regularization `eps_reg = 1.0` matching unit-norm prompt vectors `‖x_i‖ = 1` — zero ground-truth `train` labels!), and run `select_precision_weighted_fisher_subset` with `fixed_prefix_indices = warm_start_idx` at exact unique-prompt budgets **`25%` (`68` prompts)** and **`50%` (`135` prompts)** (student trained strictly on single-draw `temp=0.0` of the selected `68` / `135` prompts, with end-to-end subset-only `Z_CC` fiber discovery so zero unqueried teacher traces ever leak into the fiber!).
   - **Prefix-Matched Confirmatory Unweighted Comparator (`H3a`, `H3b`):** To isolate the causal effect of precision weighting $\hat{\tau}_s$ with zero warm-start prefix confound, the confirmatory unweighted D-Opt comparator uses the **exact same `27`-prompt warm-start prefix** (`select_precision_weighted_fisher_subset(X_prompts, np.ones(270), budget_k, eps_reg=1.0, fixed_prefix_indices=warm_idx)`). No-prefix unweighted D-Opt is also reported transparently as a secondary diagnostic.
   - *Transparent Draw-Budget Accounting:* While the unique-prompt training set size `|S| ∈ {68, 135}` is strictly identical across Precision-Weighted Fisher, Prefix-Matched Unweighted D-Opt, and `20`-draw Uniform Random, estimating $\hat{\tau}_s$ on the `27` warm-start prompts uses `27 × 2 = 54` extra `temp=0.8` black-box inference calls (`122` / `189` total draws vs. `68` / `135`); we therefore ALSO report a **strict equal-total-draw-budget diagnostic** (`k = 81` prompts + `54` probe draws = `135` total LLM calls vs. Prefix-Matched Unweighted D-Opt, No-Prefix Unweighted D-Opt, and Uniform Random at `135` total LLM calls).

---

## 4. Pre-Registered Confirmatory Hypotheses (`12` Hypotheses Across `4` Holm-Corrected Families)

All `20`-fold contrasts use **exact two-sided $2^{20}$ paired Wilcoxon signed-rank tests** (ties rounded to `1e-12`, requiring BOTH `mean_diff > 0` AND rank-sum direction `W^+ > \frac{1}{2}\sum r_i`) with Holm–Bonferroni familywise control ($\alpha = 0.05$). Conjunction hypotheses use valid Intersection-Union Tests (`p = max(p_1, p_2)`).

### Family 1 — Unsupervised Coherence-Capital Fiber Discovery (`Holm-3`, Wave 17-B Thms 3 & 4)
- **`H1a`:** Unsupervised `ZeroNN_O24(Z_CC)` (zero hand-built state coordinate frames) beats BOTH `identity (R = I)` AND `step_shuffled` on held-out `test` accuracy (`20` folds, IUT).
- **`H1b`:** Unsupervised `ZeroNN_O24(Z_CC)` beats commuting maximal-torus `Abelian_SO2x12(Z_CC)` (`20` folds) with strictly positive mean commutator `E[‖[R_a, R_b]‖_F] > 1e-6`.
- **`H1c`:** Unsupervised `ZeroNN_O24(Z_CC)` beats its own 4B black-box neural teacher `Qwen3-4B` on **fair 6-candidate multiple-choice parity (`teacher_mc6`)** over held-out unseen-phrasing `test` folds (`20` folds; raw open-ended exact match also reported).

### Family 2 — Verifier-Free Self-Consistency Denoising & Contrastive Escape (`Holm-3`, Wave 17-B Thm 2)
- **`H2a`:** Zero-verifier self-consistency-filtered `ZeroNN_O24(T_agree)` beats BOTH `ZeroNN_O24(T_disagree)` AND `Qwen3-4B (teacher_mc6)` on held-out `test` accuracy (`20` folds, IUT; also reports `T_agree` vs. single-draw `temp=0.0`, raw teacher EM, and size-matched `T_agree` subsample transparently).
- **`H2b`:** On `20` disjoint `train` folds (evaluating all folds with non-empty `T_disagree` and `T_agree`), `T_disagree` has strictly higher true error rate than `T_agree` (verifying Wave 17-B Thm 2's zero-verifier error-enrichment law).
- **`H2c`:** Zero-verifier shifted-Goldilocks contrastive relaxation (`R^+_sc` vs. `R^-_sc` under competing-basin floor `w_err = 1.500`, zero ground-truth `train` labels) beats positive-only (`α = 0`, `20` `test` folds).

### Family 3 — Precision-Weighted Heteroscedastic Fisher D-Optimal Querying (`Holm-3`, Wave 17-B Thm 1)
- **`H3a` (`25%`, `k=68`):** Precision-Weighted Fisher D-Opt beats **Prefix-Matched Unweighted Homoscedastic D-Opt** (`τ ≡ 1`, identical `27`-prompt warm-start prefix) on held-out `test` accuracy (`20` folds) AND achieves higher effective Fisher volume $\log\det(I + \varepsilon^{-1}\sum \hat{\tau}_i x_i x_i^\top)$.
- **`H3b` (`50%`, `k=135`):** Precision-Weighted Fisher D-Opt beats **Prefix-Matched Unweighted Homoscedastic D-Opt** on held-out `test` accuracy (`20` folds) AND achieves higher effective Fisher volume.
- **`H3c` (`50%`, `k=135` vs. `20`-draw Uniform Random):** Precision-Weighted Fisher D-Opt beats `20`-draw uniform random on held-out `test` accuracy (`20` folds) AND achieves higher effective Fisher volume.

### Family 4 — 3-Domain Base-Sector Routing, Brand-New $D_4$ Domain & Black-Box Fingerprinting (`Holm-3`, Wave 16-C Thm 3 + Wave 17-B Thm 3)
- **`H4a`:** Across all 3 domains (`T_agree`), base-sector `K = 3` fiber bundle (`Z_CC`, `M = 4`/sector) strictly beats the **fair standalone pooled `K = 1` flat manifold (`Z_CC_K1`, global `M = 12`, val-locked `λ`)** (`20` folds).
- **`H4b`:** On the brand-new unseen **Domain 3 ($D_4$)** alone (`3` D3 problems per fold across `20` folds; note Holm-3 IUT requires `≥ 6–7` untied folds with consistent sign in both arms), unsupervised `ZeroNN_O24(Z_CC)` beats BOTH `Abelian_SO2x12(Z_CC)` AND `step_shuffled` (`20` folds, IUT).
- **`H4c`:** Equal-token `O(d)`-invariant Gram fingerprinting separates `Qwen3-4B` from `Qwen3-0.6B` beyond within-model split-half noise on this fresh 3-domain corpus (`20` strictly disjoint, 3-domain-stratified `train` folds).

---

## 5. Mandatory Verification Audits & Honest Kill Rules
1. **Strict `10/10` Split Disjointness Audit:** Assert `∅` overlap across `train`/`val`/`test` for D1 names, D1 objects, D1 op tuples, D1 test phrasings, D2 starts, D2 op tuples, D2 test phrasings, D3 starts, D3 op tuples, and D3 test phrasings.
2. **Strict Process-Separation & Zero-NN Guard:** Assert `torch_loaded=False`, `mlx_loaded=False`, `transformers_loaded=False` at Process 2 runtime.
3. **Numerical & Matrix Determinant Lemma Precision Audits:** Assert `max_orth_err < 1e-13`, `max_assoc_err < 1e-13`, `max_mdl_telescoping_err < 1e-12`, `thm5a_bound_all_hold == True`, and `cc_monotone_legal_all == True`.
4. **Honest Kill Rule:** Any hypothesis failing Holm `α = 0.05` or having adverse sign is reported verbatim as an honest null/refutation with diagnostic mechanism analysis.
