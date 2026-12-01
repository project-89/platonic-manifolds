---
# PROJECT 89 DOCUMENT METADATA
doc_id: prereg-exp-next-14-gauge-capital-equivariance-exec-001
version: 1.0.0
last_updated: 2026-12-01
status: locked-pre-run
author: Antigravity
contributors:
  - Michael Sharpe

# DOCUMENT RELATIONSHIPS
parent_docs:
  - doc_id: findings-exp-next-13-unsupervised-fisher-001
    relationship: extends
  - doc_id: coherence-lattice-convergence-ledger-001
    relationship: executes
child_docs: []
related_docs:
  - doc_id: prereg-exp-next-13-unsupervised-fisher-exec-001
    relationship: generalizes

# CONTENT CLASSIFICATION
domain: intelligence
sub_domain: unified_space_gauge_coherence_capital
keywords: exp_next_14, conv_020, module25, module26, wave17b, gauge_coherence_capital, metriplectic_ascent, chiral_crystal, filler_transparency, algebraic_equivariance, zero_extra_draw_fisher, zero_nn, lean4

# SYNCHRONIZATION
last_sync: 2026-12-01
sync_notes: Locked pre-run execution preregistration for EXP-NEXT-14 (CONV-020 candidate, zero_nn v0.9.0) unifying Lean 4 Modules 25 & 26 (Space ⊕ Gauge Coherence Capital, chiral su(2)_L/su(2)_R crystallization, filler-transparent subspace folding) with Wave 17-B on a strictly fresh zero-double-dipping seed=14000 benchmark: (1) Single-equation Space ⊕ Gauge metriplectic ascent & 20-seed chiral crystal stability, (2) Zero-backprop unsupervised filler (R=I) vs. non-Abelian operator discovery on 90%-filler streams (m=5..20, T=512..2048), (3) Zero-extra-draw algebraic equivariance precision curing heteroscedastic Fisher querying at strict equal total LLM calls (135 vs. 135) on brand-new seed=14000 Qwen3-4B single-draw traces, and (4) Zero-extra-draw algebraic error enrichment & unsupervised Z_CC replication.
---

# Locked Execution Pre-Registration: `EXP-NEXT-14` — Unified Space $\oplus$ Gauge Coherence Capital, Zero-Backprop Filler/Operator Discovery & Zero-Extra-Draw Algebraic Equivariance Precision (`CONV-020` Candidate, `zero_nn v0.9.0`)

> **Status:** `LOCKED PRE-RUN` — committed before collecting any `seed = 14000` black-box donor traces or running any confirmatory evaluation.
> **Zero Double-Dipping Guarantee:** Every single evaluation in Families 1–4 uses **strictly fresh, never-inspected `seed = 14000` problems, streams, and random seeds** (zero reuse of `EXP-NEXT-12` `seed = 12000` or `EXP-NEXT-13` `seed = 13000` test data).
> **Formal Spine (Cross-Track Unification):** Directly operationalizes Lean 4 **Module 25** (`GaugeCoherenceCapitalAndMetriplecticDynamics.lean`, `Foundation/main @ ba83b3b50`, Dual-Family PASS), **Module 26** (`UnifiedGaugeMetriplecticAscent.lean`, staged on `exp/lean-m26-unified-ascent`, Gemini R2 PASS), and **Wave 17-B** (`HeteroscedasticFisherAndUnsupervisedFiber.lean`, `Foundation/main @ 76a373139`, Cold Referee PASS) via `zero_nn v0.9.0` (`zero_nn/gauge_coherence_capital.py`, `platonic-manifolds @ 491dbf2`, `64/64` `pytest` PASS).
> **Hard Zero-NN & Black-Box Contract:** **Zero Neural Networks, Zero Backpropagation, Zero Autograd, Zero SGD, Zero Teacher Weights/Logits/Hidden States, Zero Symbolic Simulator in Student, Zero Token-Type Labels in Family 2, Zero Hand-Built State Coordinate Frames in Families 2–4, Zero Extra `temp > 0` Probe Draws and Zero Extra `val`-Grid Trace Reads in Family 3 (`135` Total Single-Draw LLM Calls Strictly), and Zero Ground-Truth `train` Step Labels Ever Used for Fitting, Filtering, or Hyperparameter Selection** (post-hoc single-step grading is computed strictly for `H4a` error-enrichment evaluation only).

---

## 1. Two-Track Fresh `seed = 14000` Experimental Design

### Track A — Pure Analytical Space $\oplus$ Gauge Physics & Unsupervised Stream Operator Discovery (Families 1–2, Pure CPU Float64)
1. **Family 1 (`20` fresh random seeds `14101..14120`):**
   - **Single-Equation Coupled Space $\oplus$ Gauge Metriplectic Ascent (`Module 26 Thm 2b`):** Initialize collapsed spatial clusters (`N = 6, D = 4`, `PR_S ≈ 1.05–1.30`) + near-Abelian Cartan-torus gauge triples (`M = 3, D = 4`, `F_hat < 0.05`) with strong shared skew transport $A \in \mathfrak{so}(4)$ ($A \neq 0$). Integrate `solve_unified_metriplectic_ascent(..., lam=0.5, p=1.0, eta=1.0, dt=0.05, n_steps=140)` vs. pure-transport baseline ($\eta = 0, A \neq 0$), spatial-only ($\lambda = 0$), and gauge-only ($\lambda = 1$).
   - **20-Seed Spontaneous Chiral Symmetry Breaking & Rational Hessian (`Module 26 Thm 1`):** From `20` independent Gaussian skew triples in $\mathfrak{so}(4)^3$ (`seeds 14151..14170`), integrate pure `gauge_spherical_grad` (`p = 1.0`, `dt = 0.08`, `n_steps = 260`) and verify exact convergence to `F_hat = 4/3, PR_G = 3.000, min|χ| > 0.999` vs. matched-norm random skew triples, alongside exact `15×15` Riemannian Hessian spectrum `{0^3, (-1/3)^9, (-(1+2p)/3)^3}` at `p ∈ {0.5, 1.0, 2.0}`.
2. **Family 2 (`20` strictly disjoint evaluation folds, `seed = 14200`, BOTH non-Abelian $S_3$ and $D_4$ — Closing `Exp 24B` / Milestone #3):**
   - For each domain ($S_3$ `6` states and $D_4$ `8` states), generate a raw interleaved training observation stream (`2,400` transitions per domain) mixing **`20` transparent background filler tokens (`90%` of training stream tokens, with `3%` realistic observation jitter during training)** and **`4` true non-Abelian group operators (`10%` of training stream tokens)** — **ZERO token-type labels, ZERO hand-built state frames, ZERO neural networks**.
   - Run `discover_gauge_operators_from_stream(..., dim=16, cc_steps=80, shrink_lambda=0.0, min_disp_floor=0.12)` (using nullspace-aligned canonical polar Procrustes `_polar_orth_canonical` so unobserved orthogonal complements stay identically aligned to `I`!) to discover (i) the `16D` unsupervised Coherence Capital state fiber `Z_CC`, (ii) exact operator vs. filler partition (`is_operator`, gating fillers strictly to `R_v = I` per Module 25 Thm 4a), and (iii) exact subspace-factored `I_base ⊕ Q_fiber` folding (`base_dim = 8` radar vector + `16D` fiber per Module 25 Thm 4b).
   - Evaluate on **`400` strictly unseen deep test streams** (`20` disjoint folds of `20` streams: `10 S_3 + 10 D_4`, `10` at depth `m ∈ [5, 9]` with `T = 512` [`98.2%–99.0%` interleaved fillers] and `10` at deep `m ∈ [10, 20]` with `T = 2048` [`99.0%–99.5%` interleaved fillers]), scoring exact joint radar-plus-final-state recovery (exact fractional `1/n_tied` tie credit; base radar match required alongside final state match so coupled base-fiber distortion is honestly scored!).
   - Comparators on the EXACT SAME discovered fiber `Z_CC`: (i) **Ungated `ZeroNN`** (`R_raw`, noisy fillers NOT gated to `I`), (ii) **Commuting `Abelian SO(2)^8`** (forward column-vector transposed parity `R_row.T`, $\widehat{C}_p^{\mathrm{gauge}} \equiv 0$, verified `max_comm < 1e-13`, Module 25 Thm 3), (iii) **Coupled Base-Fiber** (explicitly documented as the **Exp 24A Isolated Algebraic Theorem 4b Subspace-Misalignment Ablation**: Haar-random $U_{\text{mix}} \in SO(24)$ conjugation $U_{\text{mix}}(I_{\text{base}} \oplus Q_{\text{fiber}})U_{\text{mix}}^\top$, preserving exact group isomorphism, orthogonality, and filler transparency while violating ONLY Theorem 4b base invariance — NOT a data-fitted baseline; a separate **data-fitted joint `O(24)` Procrustes diagnostic** is also reported alongside it with its empirical nonzero base radar drift vs. `0.0e+00`), (iv) **`step_shuffled` (Active-Operator Order-Shuffled Control)** (identical discovered `R_gated` operators and identical active-operator multiset per stream, randomly permuting ONLY the non-Abelian composition order of the `m` active operators), and (v) **`identity (R = I)`**.

### Track B — Brand-New `seed = 14000` Real Black-Box `Qwen3-4B` Single-Draw Suite (Families 3–4, Strict OS Process Separation)
1. **Fresh `seed = 14000` 3-Domain Benchmark (`N = 540`: `270` train / `90` val / `180` test across `20` disjoint `9`-problem folds):**
   - Exact same 3 non-Abelian domains (`S_3` swaps + `Aff(Z/31Z)` affine arithmetic + Dihedral $D_4$ compass/mirror, `6` distinct candidates per problem = `1/6` uniform floor) with **fresh `seed = 14000`**, brand-new `D1` entity names & objects **programmatically asserted `100%` case-insensitive disjoint from `EXP-NEXT-13` (`seed = 13000`)**, fresh disjoint op-tuple partitions, and strict **`10/10` intra-benchmark split disjointness**.
   - **Process 1 (`collect_exp_next_14_traces.py` — Separate OS Process, MLX):** Runs **ONE single deterministic pass (`temp = 0.0`)** of `mlx-community/Qwen3-4B-4bit` (`max_tokens = 140`, `enable_thinking = False`, `add_special_tokens = False`) across all `540` prompts — **ZERO extra `temp = 0.8` draws!** Writes JSONL before freeing model memory and logs `gen_tokens`, `hit_max_tokens`, `has_final_line`, plus hashes of prereg, collector, bench, and `platonic-manifolds` HEAD/dirty state.
2. **Process 2 (`bench_exp_next_14_gauge_capital.py` — Pure CPU Float64, Zero ML Imports):**
   - Asserts exact cross-process SHA-256 parity of `PREREGISTRATION_EXP_NEXT_14_EXEC.md` and `bench_exp_next_14_gauge_capital.py` against the Process 1 manifest.
   - Unsupervised `K = 3` base sectors (`B^{32}` train-only PCA) + unsupervised `M = 4` per-sector move centroids + standalone fair pooled `K = 1` (`Z_CC_K1`, global `M = 12` move clusters, own `val`-locked `λ`). Fiber vocabularies are constructed strictly from the queried problems' initial states (`init_opaque_symbol`) and observed black-box trace transitions (ZERO candidate-list vocab injection, ZERO unselected-problem vocab leakage!).
   - **Strict Zero-Leakage Equal-135-Call Zero-Extra-Draw Algebraic Equivariance Precision (`estimate_algebraic_equivariance_precision`):** On a deterministic balanced `10%` warm-start prefix (`27` prompts: `9` per unsupervised sector — **strictly included inside the `135`-prompt budget, `0` extra LLM calls!**), compute cross-prompt functional determinism $D_s$ and orthogonal bijectivity $B_s$ (ZERO ground-truth labels, ZERO extra draws!) using **pre-registered fixed parameters** (`power = 4.0`, `baseline_floor = 0.0`, `prior_strength = 2.0`, `min_tau = 0.01`, `eps_reg = 1.0`, `shrink_lambda = 0.0` — **ZERO `val` grid over extra `train` subsets and ZERO borrowing of `270`-trace shrinkage**, guaranteeing literally **ZERO traces outside the `135` selected prompts are ever touched**!). Select `s^* = argmax_s` lexically on `(sector_taus, sector_alg_scores_shrunk, sector_alg_scores_raw)` and evaluate at **strict equal total LLM call budget `k = 135` (`50%`)** against:
     - **Prefix-Matched Unweighted Homoscedastic D-Opt** (`τ ≡ 1`, identical `27`-prompt warm-start prefix, `135` total calls),
     - **No-Prefix Unweighted Homoscedastic D-Opt** (`135` total calls — the `EXP-NEXT-12` `H6b` noise trap), and
     - **`20`-Draw Uniform Random** (`135` total calls).
   - **Zero-Extra-Draw Strictly Out-of-Fold Algebraic Equivariance Partitioning (`H4a`):** On `20` disjoint 3-domain-stratified `train` folds (`temp = 0.0` single-draw ONLY), for each fold `f`, build reference bucket counts `ref_oof[(sec, mid, src)][dst]` strictly on `train \ f`, partitioning fold `f`'s transitions (`tot_ref >= 2`) into `T_consistent(f)` (`frac > 0.5`) vs. `T_inconsistent(f)` (`frac <= 0.5`) with ZERO cross-fold self-voting dependence (global `filter_transitions_by_equivariance` is used only for the post-hoc diagnostic student).
   - Fair `6`-candidate multiple-choice parity (`teacher_mc6`), raw open-ended EM, and candidate-structure-only baseline all reported transparently.

---

## 2. Pre-Registered Confirmatory Hypotheses (`12` Hypotheses Across `4` Holm-3 Families)

All `20`-fold / `20`-seed contrasts use **exact two-sided $2^{20}$ paired Wilcoxon signed-rank tests** (ties rounded to `1e-12`, requiring BOTH `mean_diff > 0` AND signed-rank direction $W^+ > \frac{1}{2}\sum r_i$). Directional effective p-values (`p_directional = p_exact_two_sided` if strictly positive, else `1.0`) govern both IUT max-$p$ conjunctions and Holm–Bonferroni familywise control ($\alpha = 0.05$), preventing wrong-sign subtests from masking adverse failures or stealing step-down Holm ranks.

### Family 1 — Module 25/26 Unified Space $\oplus$ Gauge Metriplectic Ascent & Chiral Crystal (`Holm-3`, `20` fresh seeds)
- **`H1a`:** Single-equation coupled Space $\oplus$ Gauge metriplectic ascent ($\eta = 1, \lambda = 0.5, A \neq 0$) strictly beats pure skew transport ($\eta = 0, A \neq 0$) on final $\widehat{C}_1(\lambda)$ (`20` seeds) with Jacobi–Noether invariance $|\Delta \widehat{C}_1(\eta=0)| < 10^{-5}$ and `100%` monotone-legal ascent.
- **`H1b`:** Pure Gauge Coherence Capital ascent on $\mathfrak{so}(4)^3$ spontaneously breaks chiral symmetry (`min|χ| > 0.999`, $\widehat{F} \to 4/3$, $\mathrm{PR}_G \to 3$) strictly above matched-norm random skew triples on $|\chi|$ AND $\widehat{C}_1^{\mathrm{gauge}}$ (`20` seeds, IUT), with exact `15×15` Riemannian Hessian spectrum (`0` positive / `3` zero / `12` negative, `max_abs_err < 1e-6`).
- **`H1c`:** Coupled Space $\oplus$ Gauge ascent ($\lambda = 0.5$) beats Spatial-only ($\lambda = 0$) on $\widehat{C}_1^{\mathrm{gauge}}$ AND beats Gauge-only ($\lambda = 1$) on $\widehat{C}_1^{\mathrm{space}}$ (`20` seeds, IUT).

### Family 2 — Zero-Backprop Unsupervised Filler ($R = I$) vs. Non-Abelian Operator Discovery (`Holm-3`, `20` disjoint folds, `90%`-filler train / `98.2%–99.5%`-filler test $S_3 + D_4$ streams)
- **`H2a`:** Unsupervised Gauge-Capital Filler-Gated `ZeroNN` (`discover_gauge_operators_from_stream`, zero token-type labels, zero hand-built frames) separates operators from fillers with `min(F1_S3, F1_D4) >= 0.95` AND beats **Ungated `ZeroNN`** on unseen `m = 5..20` (`T = 512..2048`) streams (`20` folds).
- **`H2b`:** Unsupervised Gauge-Capital Filler-Gated `ZeroNN` beats BOTH commuting `Abelian SO(2)^8` ($\widehat{C}_p^{\mathrm{gauge}} \equiv 0$, forward-transposed parity) AND **Coupled Base-Fiber** (Exp 24A isolated algebraic Theorem 4b ablation) on unseen `m = 5..20` streams (`20` folds, IUT; exact `0.0e+00` base radar drift verified).
- **`H2c`:** On deep unseen **`m = 10..20` (`T = 2048`, `99.0%–99.5%` interleaved fillers)**, Unsupervised Gauge-Capital Filler-Gated `ZeroNN` beats BOTH **Active-Operator Order-Shuffled (`step_shuffled`)** AND **`identity (R = I)`** (`20` folds, IUT).

### Family 3 — Zero-Extra-Draw Algebraic Equivariance Precision at Strict Equal Total LLM Calls (`Holm-3`, `20` folds, fresh `seed = 14000` `Qwen3-4B` traces)
- **`H3a`:** On `20` disjoint 3-domain-stratified `train` folds (`seed = 14000`, single-draw ONLY, zero extra LLM calls, zero labels), strictly out-of-fold (`train \ f`) cross-prompt algebraic equivariance score (mean over fold transitions of the available forward/backward out-of-fold agreement `0.5*(P_oof(dst|sec,mid,src) + P_oof(src|sec,mid,dst))`) is strictly higher on the clean domain (`D2`) than on the equal-weighted high-corruption domains (`0.5 * (mean(D1) + mean(D3))`) (`20` folds).
- **`H3b`:** At **strict zero-leakage equal total LLM call budget `k = 135` (`50%`, `0` extra probe draws, `0` extra val-grid draws, fixed `power = 4.0, floor = 0.0, shrink_lambda = 0.0`)**, Zero-Extra-Draw Algebraic-Precision Fisher D-Opt beats **No-Prefix Unweighted Homoscedastic D-Opt** (`135` calls — curing the `EXP-NEXT-12` `H6b` noise trap!) on overall 3-domain held-out `test` accuracy (`20` folds) AND achieves higher effective Fisher log-det volume.
- **`H3c`:** At **strict zero-leakage equal total LLM call budget `k = 135` (`0` extra draws)**, on the unsupervised highest-precision sector $s^* = \arg\max_s \hat{\tau}^{\mathrm{alg}}_s$ (selected lexically on `train` warm-start with zero labels!), Zero-Extra-Draw Algebraic-Precision Fisher D-Opt beats **BOTH** **Prefix-Matched Unweighted Homoscedastic D-Opt** (`τ ≡ 1`, identical `27`-prompt prefix, `135` calls) **AND** **`20`-Draw Uniform Random** (`135` calls) (`20` folds, IUT; overall 3-domain contrasts against both also reported transparently!).

### Family 4 — Zero-Extra-Draw Strictly Out-of-Fold Error Enrichment & Unsupervised Fiber Replication (`Holm-3`, `20` folds, fresh `seed = 14000` `Qwen3-4B` traces)
- **`H4a`:** On `20` disjoint `train` folds (evaluating all folds with non-empty strictly out-of-fold `T_inconsistent(f)` & `T_consistent(f)`, single-draw ONLY, zero extra calls, zero cross-fold self-voting), algebraically inconsistent transitions (`T_inconsistent(f)`) have strictly higher true step error rate than consistent transitions (`T_consistent(f)`).
- **`H4b`:** On brand-new `seed = 14000`, 100% unsupervised `ZeroNN_O24(Z_CC)` beats BOTH commuting `Abelian SO(2)^{12}` AND `step_shuffled` (`20` folds, IUT) with strictly positive mean non-Abelian group commutator.
- **`H4c`:** On brand-new `seed = 14000`, base-sector `K = 3` (`Z_CC`, `M = 4`/sector) beats fair standalone pooled `K = 1` (`Z_CC_K1`, global `M = 12`, own `val`-locked `λ`) (`20` folds).

---

## 3. Mandatory Verification Audits & Honest Kill Rules
1. **Strict `10/10` Split Disjointness Audit** on fresh `seed = 14000` problems + programmatic zero-overlap assertion against `EXP-NEXT-13` `D1` entities + cross-process SHA-256 parity check on prereg & bench scripts.
2. **Strict Process-Separation & Zero-NN Guard:** Assert `torch_loaded=False`, `mlx_loaded=False`, `transformers_loaded=False` at Process 2 runtime.
3. **Numerical & Physical Precision Audits:** Assert `max_orth_err < 1e-13` (across ALL Family 2, 3, and 4 banks), `max_assoc_err < 1e-13` (across ALL rollouts including `rand20`), `max_base_radar_drift == 0.0`, `max_abelian_commutator < 1e-13`, `max_mdl_telescoping_err < 1e-12`, `max_jacobi_noether_err < 1e-5`, `max_hessian_err < 1e-6`, `cc_monotone_legal_all == True` (across Families 1–4), and log both `oov_transitions_dropped` across all arms AND test-time `oov_eval_lookups`.
4. **Honest Kill Rule:** Any hypothesis failing directional Holm `α = 0.05` or having adverse sign is reported verbatim as an honest null/refutation with full mechanistic analysis.
