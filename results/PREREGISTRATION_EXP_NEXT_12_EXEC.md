---
# PROJECT 89 DOCUMENT METADATA
doc_id: prereg-exp-next-12-trace-transfer-exec-001
version: 1.0.0
last_updated: 2026-12-01
status: locked-pre-run
author: Antigravity
contributors:
  - Michael Sharpe

# DOCUMENT RELATIONSHIPS
parent_docs:
  - doc_id: prereg-geometric-intelligence-transfer-001
    relationship: operationalizes
  - doc_id: coherence-lattice-convergence-ledger-001
    relationship: executes
child_docs: []
related_docs:
  - doc_id: findings-wave14-continuous-fiber-001
    relationship: builds_on

# CONTENT CLASSIFICATION
domain: intelligence
sub_domain: zero_nn_geometric_transfer
keywords: exp_next_12, wave16c, trace_manifold_transfer, zero_nn, black_box, non_abelian, procrustes, base_sector, competing_basin, shifted_goldilocks, d_optimal, lean4

# SYNCHRONIZATION
last_sync: 2026-12-01
sync_notes: Locked execution pre-registration for EXP-NEXT-12 (Black-Box Geometric Intelligence Transfer), directly translating all 5 machine-checked Wave 16-C Lean 4 theorems (TraceManifoldTransferAndAnchorGeometry.lean) into falsifiable zero-NN predictions, exact prompt splits, negative controls, and Holm-corrected test families prior to collecting any teacher traces or running any test evaluation.
---

# Locked Execution Pre-Registration: `EXP-NEXT-12` — Black-Box Geometric Intelligence Transfer & Wave 16-C Lean 4 Validation (`CONV-018` Candidate, `zero_nn v0.7.0`)

> **Status:** `LOCKED PRE-RUN` — committed before collecting any black-box teacher traces or running any confirmatory evaluation.
> **Formal Spine:** Directly operationalizes and tests all **5 machine-checked `.rooted` Rung-0 theorems** of Lean 4 Wave 16-C (`Foundation/Rung0_Substrate/TraceManifoldTransferAndAnchorGeometry.lean`, Opus 5.5 R1 `0B/6S` remediated → Cold Referee R2 `APPROVE: 0B/0S`, `#print axioms ⊆ [propext, Classical.choice, Quot.sound]`):
> 1. `adaptive_ema_spike_variance_bias_law` — explains Wave 14 `H-W2.5` failure and predicts curvature pivots should segment **waypoint/step boundaries**, not throttle EMA decay.
> 2. `affine_anchor_radius_and_random_projector_floor` — explains Wave 14 `W4` global failure + own-midpoint `2.7×–4.0×` transfer and predicts **context-anchored local reflections** inside radius $\|P(m - \hat{m})\| < \|P d\|$ beat both static centroids and the $\frac{4r}{D}\|d\|^2$ random-projector floor.
> 3. `base_sector_procrustes_dominance_and_variance_reduction` — explains Wave 14 `W2-b` `K = 16 > K = 1` (`20/0/0`) and predicts **base-sector-conditioned step fibers (`K > 1`)** strictly beat global `K = 1` on multi-domain reasoning traces.
> 4. `competing_basin_shifted_goldilocks_escape` — explains Wave 14 `H-W5.2`'s `w_err = 0` tie and proves that under competing near-miss attractors ($w_{\text{err}} > c^2$), positive-only (`α = 0`) is provably trapped while **shifted-Goldilocks contrastive suppression** ($\alpha \in (w_{\text{err}} + c^2,\; w_{\text{err}} + 1/c^2)$) escapes and beats positive-only.
> 5. `blackbox_trace_manifold_transfer_predictions` — establishes exact $O(d)$-invariant dual-teacher Gram separability (`H1`), irreducible non-Abelian commutator lower bound $\ge \frac{1}{2}\|[A, B]\|_F$ for every commuting Abelian family (`H2`/`H5`), and D-optimal Sherman–Morrison $\log\det$ query dominance (`H6`).
> **Hard Zero-NN & Black-Box Contract:** **Zero Neural Networks, Zero Backpropagation, Zero Autograd, Zero SGD, Zero Teacher Weights/Logits/Hidden States, Zero Symbolic Rule Execution in the Student.** The ONLY artifact crossing from any donor LLM to the analytical `zero_nn` Living Mind is raw UTF-8 generated text traces on `train`/`val` prompts.

---

## 1. Verifiable Two-Domain Multi-Step Symbolic Benchmark (`N = 600` Problems, Strict Entity & Template Disjointness)

All `600` problems are generated deterministically (`seed = 12000`) across two strictly non-commutative symbolic reasoning domains (`300` `train`, `100` `val`, `200` `test` packed into `20` strictly disjoint 10-problem folds of `5` Domain-1 + `5` Domain-2 problems each), with **100% programmatic ground-truth verification** of every intermediate step and final state:

1. **Domain 1 — Non-Abelian $S_3$ Object-Swap & Cycle Tracking (`3–4` steps, `|S_3| = 6` states):**
   - `3` distinct entities hold `3` distinct objects; `L ∈ {3, 4}` non-commuting instructions from `{swap_01, swap_12, swap_02, rotate_fwd}` (`swap_01 ∘ swap_12 ≠ swap_12 ∘ swap_01`, `swap_01 ∘ rotate_fwd ≠ rotate_fwd ∘ swap_01`).
   - **Strict Disjointness (zero lexical overlap across splits):**
     - `train` names (`12`): `Alice, Bob, Carol, David, Emma, Frank, Grace, Henry, Iris, Jack, Kate, Liam`
     - `val` names (`6`): `Maya, Noah, Olive, Paul, Quinn, Rosa`
     - `test` names (`12`): `Soren, Tessa, Uma, Victor, Wendy, Xander, Yara, Zane, Clara, Owen, Petra, Felix`
     - `train` objects (`12`): `apple, book, coin, drum, flute, globe, harp, jade, key, lamp, map, ring`
     - `val` objects (`6`): `bell, cup, fan, gem, hat, orb`
     - `test` objects (`12`): `amber, badge, crown, dagger, easel, flask, goblet, helmet, ingot, jewel, locket, medal`
     - `train`/`val` phrasing: `"swap"` / `"cycle rotate forward"` vs. `test` phrasing: `"exchange"` / `"shift forward loop"`.
2. **Domain 2 — Non-Commutative Affine Arithmetic & Sign-Flip Tracking (`3–4` steps, bounded integers `[-15, 15]`):**
   - Start at an integer $v_0$; apply `L ∈ {3, 4}` non-commuting transformations from `{double (×2), negate (×-1), add_3 (+3), sub_1 (-1)}` (guaranteed every intermediate value stays in `[-15, 15]` so all transitions are exact isometries on the closed `11`-dimensional cyclotomic real-DFT fiber of $\mathbb{Z}/31\mathbb{Z}$, and at least two adjacent ops fail to commute).
   - **Strict Disjointness:**
     - `train` start values `{-5, -3, -2, 1, 2, 4, 5, 6}`, `val` start values `{-4, 3}`, `test` start values `{-6, -1, 7, 8}` AND strictly disjoint operation tuples `(op_1, ..., op_L)` across `train`/`val`/`test`.
     - `train`/`val` phrasing (`"multiply by 2"`, `"reverse the sign"`, `"add 3"`, `"subtract 1"`) vs. `test` phrasing (`"times 2"`, `"flip its sign"`, `"plus 3"`, `"minus 1"`).

---

## 2. Equal-Budget Black-Box Donor Ladder & Mandatory Negative Controls

Every donor receives the **exact same user prompt** (`max_tokens = 140`, deterministic `temp = 0.0`, `enable_thinking = False` where supported so all models emit concise `Step 1..L / Final:` text in identical format):

| Source | Role | Disk Footprint / Access | Format-Matched? |
|---|---|---|---|
| **`Qwen3-4B-4bit`** (local MLX) | **Teacher A (Strong Reasoning Donor)** | `2.28 GB` cached; black-box UTF-8 text only | Yes (same family as Teacher B) |
| **`Qwen3-0.6B-4bit`** (local MLX) | **Teacher B (Same-Family Weak Donor, `6.7×` smaller)** | `0.35 GB` cached; black-box UTF-8 text only | Exact same tokenizer & chat template as Teacher A |
| **`Llama-3.2-1B-Instruct-4bit`** (local MLX) | **Teacher C (Cross-Family Weak Donor)** | `0.71 GB` cached; black-box UTF-8 text only | Instruct CoT format, distinct model family |
| **`WikiText-103` Prose** | **Corpus Null** | Local cached WikiText-103; exact token-length matched to Teacher A | Controls for generic English statistics |
| **`token_shuffled(Qwen3-4B)`** | **Vocabulary-Preserving Null** | Random within-trace token permutation of Teacher A | Preserves exact unigram vocabulary, destroys sequence |
| **`step_shuffled(Qwen3-4B)`** | **Order-Destroying Null** | Random permutation of `Step 1..L` lines of Teacher A | Preserves intra-step syntax & vocab, destroys non-Abelian order |

*Contrastive Near-Miss Failure Traces (`H4`):* On `train` prompts ONLY, we programmatically verify each donor trace against exact step/final ground truth (zero LLM judge). For Teacher A (`Qwen3-4B`), we additionally draw `2` temperature-sampled black-box traces (`temp = 0.8`, fixed seeds `12101, 12102`) on `train` prompts ONLY so verified-wrong near-miss failure traces $\mathcal{T}_A^-$ are collected organically from the black-box donor (zero hand-crafted errors) alongside verified-correct traces $\mathcal{T}_A^+$.

---

## 3. Pure Zero-NN Analytical Student Architecture (`zero_nn/trace_manifold_transfer.py`, `v0.7.0`)

1. **Part 1 — Black-Box Manifold Fingerprint (`H1`, Wave 16-C Thm 5a):**
   - Tokenize every donor's `train` trace corpus (`300` prompts) with a **single neutral tokenizer** (`GPT-2` BPE loaded via pure `tokenizers.Tokenizer`, zero `torch`/`mlx`) partitioned into `20` strictly disjoint `15`-prompt folds $F_0, \dots, F_{19}$ (each split into two disjoint, identically domain-stratified halves $H_{f,1}, H_{f,2}$ of `7` prompts each, truncated to the **exact same token budget** $T_{\text{eq}}(f)$ across all donors and both halves, plus a full-`train` `dim = 64` diagnostic solve at equal total token budget $T_{\text{eq}} = \min_M T_{\text{train}}(M)$).
   - Solve each donor's directed Jordan–Wielandt Coherence Capital manifold $(U_M, V_M)$ (`dim = 32` per fold / `dim = 64` full-`train`, `p = 1.0`, `60` steps, identical init `seed = 12001`, zero SVD, zero NNs).
   - Compare cross-model $O(d)$-invariant Gram distance $d_{\text{Gram}}(M_A(H_{f,1}), M_B(H_{f,2}))$ against exact sample-size-matched and common-vocabulary-matched within-model split-half noise floor $\frac{1}{2}[d_{\text{Gram}}(M_A(H_{f,1}), M_A(H_{f,2})) + d_{\text{Gram}}(M_B(H_{f,1}), M_B(H_{f,2}))]$ across all `20` strictly disjoint folds (`H1a`, `H1b`), and compare `Qwen3-4B` vs. equal-token `WikiText-103` corpus null on BOTH directed asymmetry $\|U V^\top - V U^\top\|_F / \|U V^\top\|_F$ AND spectral Participation Ratio $\mathrm{PR}(U_M)$ via an exact Intersection-Union Test (`p = max(p_asym, p_PR)`) across all `20` full `15`-prompt folds (`H1c`).
2. **Part 2 — Pure-Geometry Multi-Step Waypoint Transport, Base-Sector Routing & Contrastive Basins (`H2–H6`, Wave 16-C Thms 1–5):**
   - **Zero Symbolic Simulator Rule:** The student NEVER calls any Python swap/arithmetic execution function at training or test time.
   - **Principal Fiber Bundle State Representation ($E = B^{32} \oplus F^{32} \subset S^{63}$):**
     - **Base Manifold $B^{32}$ (dims `0..31`):** Pure Zero-NN `CC_dirJW_p0.5` semantic base vector of the problem/trace context (projected onto the top `32` `train`-only PCA axes of the frozen Zero-NN English atlas; naturally clusters distinct reasoning domains and sub-regimes into base sectors $S_1, \dots, S_K$).
     - **Shared Active Reasoning Fiber $F^{32}$ (dims `32..63`):** Holds the active symbolic state vector on $S^{31}$ in a **shared `11`-dimensional active fiber subspace** (rotated by a single fixed orthogonal frame $Q_{\text{fiber}} \in O(32)$, `seed = 12005`, so both domains reuse the same shared working-memory fiber and genuinely require base-sector routing): deterministic analytical role-slot tensor frame for Domain 1 (`3` local slots × `3` local items = `9D`) and exact closed cyclotomic real-DFT basis of $\mathbb{Z}/31\mathbb{Z}$ (`1` DC + `5` cosine + `5` sine modes on the multiplicative orbit $H = \{1, 2, 4, 8, 15\}$ of $2 \bmod 31$, since $2^5 = 32 \equiv 1 \pmod{31}$ = `11D`) for Domain 2 (100% deterministic analytical basis, zero learned neural weights, zero hard-coded group tables, supporting zero-shot generalization to unseen integers!).
     - Each step instruction text (e.g., `"Alice and Bob swap"` / `"multiply by 2"` / unseen `"Soren and Tessa exchange"` / `"times 2"`) is mapped purely via **Zero-NN centered `CC_dirJW_p0.5` lexical cosine** (frozen `50K` `[U_out, W_in]` atlas with role-normalized slot tokens `first`, `second`, `third`) to a shared bank of **$M_{\text{ops}} = 4$ unsupervised move-cluster indices** (`m ∈ {0, 1, 2, 3}`, fitted via deterministic multi-start spherical k-means within each unsupervised base sector strictly on `train` step instructions, so both `K = 1` global and `K > 1` sector banks receive the exact same 4 move indices `m`; we also report a transparent diagnostic `K = 1 (M = 8 global moves)` comparator!).
   - **Black-Box Transition Extraction From Donor Text ONLY:**
     - From each donor's raw `train` text trace, extract its emitted step-state fiber vectors $(f_0^{(M)}, f_1^{(M)}, \dots, f_L^{(M)}) \in S^{31}$ paired with the base context $b^{(M)} \in S^{31}$ purely from the donor's own emitted step text (if the donor hallucinated Step $k$, $f_k^{(M)}$ encodes the donor's hallucinated state!).
     - Fit **base-sector Voronoi centers $\{c_s\}_{s=1}^K \subset S^{31}$** ($K \in \{1, 2, 4\}$ locked on `val`) on the base manifold $B^{32}$, and for each `(sector s, move cluster m)` solve exact **Orthogonal Procrustes** $R_{s,m}^{(M)} = \mathrm{polar}(\sum f_{k+1}^{(M)} (f_k^{(M)})^\top) \in O(32)$ acting on the shared reasoning fiber $F^{32}$ (with single-stage shrinkage $\lambda_{\text{sh}} \in \{0.0, 0.1, 1.0, 5.0\}$ locked on `val` toward $R_{\text{global}, m}$).
     - Fit matched-DOF comparators identically on the exact same donor transitions: (i) **Abelian commuting torus $SO(2)^{16}$** (data-fitted Schur basis per sector), (ii) **Global `K = 1` Procrustes** (no base-sector routing), (iii) **Identity fiber (`R = I`)**, and (iv) **Ridge unconstrained linear**.
   - **Associative Multi-Step Inference & Competing-Basin Contrastive Relaxation (`H4a`):**
     - On each unseen `test` problem (`200` problems → `20` strictly disjoint folds), route base context $b$ to sector $s(b) = \arg\max_s \langle b, c_s\rangle$ and roll out purely by orthogonal matrix multiplication on $F^{32}$: $\hat{f}_k = R_{s(b), m_k}^{(M)} \hat{f}_{k-1}$ (`k = 1..L`) from initial fiber state $f_0$, then score `6` candidate final states (`1` true ground-truth state + `5` plausible **near-miss** distractors: swapped-order result, missed-negation result, off-by-one/wrong-swap results!) via cosine similarity.
     - For **`H4a` (Wave 16-C Theorem 4)**, fit a verified-correct fiber bank $R^+$ from Teacher A's organic verified-correct `train` transitions $\mathcal{T}_A^+$ (`temp=0.0 + s1 + s2`), a verified-wrong first-error bank $R^-$ strictly from Teacher A's genuine first-error `train` transitions $\mathcal{T}_A^-$ (avoiding downstream cascading-error contamination, zero synthetic errors, zero test labels!), and an uncurated bank $R^{\text{mix}}$ from all parsed transitions. In a competing-basin associative memory $J = z_{\text{pos}} z_{\text{pos}}^\top + w_{\text{err}} z_{\text{err}} z_{\text{err}}^\top$ (initialized from the uncurated mixed-stream rollout $z_{\text{mix}}$, with basin-symmetric nematic orientation), compare positive-only relaxation ($\alpha_{\text{ctrl}} = 0$) against **shifted-Goldilocks contrastive relaxation** ($\alpha_{\text{ctrl}} = w_{\text{err}} + c^2 + \gamma_{\text{gold}}(\min(1/c^2, c^2 + 4) - c^2)$, with $\gamma_{\text{gold}} \in \{0.10, 0.25, 0.50, 0.75\}$ locked strictly on `val`) under the canonical Theorem 4 competing-basin load $w_{\text{err}}^{\text{comp}} = \max(N_{\text{err}}/N_{\text{pos}},\, 1.5)$ (primary confirmatory `H4a`), while ALSO reporting direct uncurated/positive rollouts, the un-amplified natural Teacher-A ratio $w_{\text{err}}^{\text{nat}} = N_{\text{err}}/N_{\text{pos}}$, and the un-amplified organic weak-donor ratios (`Qwen3-0.6B` / `Llama-3.2-1B`) as transparent diagnostics!
   - **Local Context-Anchored Negation Reflection (`H4b`, Wave 16-C Thm 2):**
     - On Domain 2 non-zero `negate / flip its sign` transitions (`v != 0`) embedded purely in the frozen Zero-NN `CC_dirJW_p0.5` semantic manifold (`emb("value = v") -> emb("value = -v")`), fit rank-$r$ polarity projector $P$ ($r \in \{1, 2, 4, 8\}$ locked on `val`) and causal linear-ridge anchor predictor $\hat{m}_{\text{ctx}}(a) = W_{\text{mid}} a + c_{\text{mid}}$ (`ridge_lam` locked on `val`, strictly from pre-negate state $a$ alone on Teacher A's `train` negate transitions — ZERO peeking at post-negate target $b$!), and evaluate **strictly causal one-way forward cosine gain** $\cos(T_{\hat{m}, P}(a), b) - \cos(a, b)$ comparing (a) static cluster mean $\bar{m}_c$, (b) causal context-anchored midpoint $\hat{m}_{\text{ctx}}(a)$, and (c) 100-draw `random_P` rank-matched geometric floor!
   - **D-Optimal Active Teacher Querying (`H6`, Wave 16-C Thm 5c):**
     - Using `LivingPlatonicManifold.select_max_surprise_subset()` on the `300`-prompt `train` pool (represented purely by prompt-text Zero-NN vectors BEFORE querying any teacher!), select `25%` (`75` prompts) and `50%` (`150` prompts), extract Teacher A's geometry strictly from those selected traces, and compare against `20` uniform random subsets of identical size (`75` and `150` prompts) on held-out `test` accuracy & $\log\det$ volume!

---

## 4. Pre-Registered Confirmatory Hypotheses (`13` Hypotheses Across `4` Holm-Corrected Families)

All `20`-fold contrasts use **exact two-sided $2^{20}$ paired Wilcoxon signed-rank tests** with Holm–Bonferroni familywise control ($\alpha = 0.05$):

### Family 1 — Black-Box Manifold Shape Divergence (Holm-3, `Wave 16-C Thm 5a`)
- **`H1a`:** Cross-family $O(d)$-invariant Gram distance `d_Gram(Qwen3-4B, Llama-3.2-1B)` > within-model split-half noise floor (`20` folds).
- **`H1b`:** Same-family cross-scale `d_Gram(Qwen3-4B, Qwen3-0.6B)` > within-model split-half noise floor (`20` folds).
- **`H1c`:** `Qwen3-4B` trace manifold differs from equal-token `WikiText-103` corpus null on directed asymmetry & spectral $\mathrm{PR}$ (`20` folds).

### Family 2 — Non-Abelian Step Holonomy & Base-Sector Fiber Escape (Holm-4, `Wave 16-C Thms 3 & 5b`)
- **`H2a`:** `ZeroNN_O32(Qwen3-4B)` beats `step_shuffled(Qwen3-4B)` on held-out multi-step final-state Top-1 accuracy (`20` folds).
- **`H2b`:** `ZeroNN_O32(Qwen3-4B)` beats matched-DOF data-fitted `Abelian_SO2x16(Qwen3-4B)` on held-out multi-step accuracy (`20` folds), with strictly positive mean pairwise commutator $\mathbb{E}\|[R_a, R_b]\|_F > 0$.
- **`H5a`:** Base-sector-conditioned `ZeroNN_O32_sector (K > 1)` beats global `K = 1` single-operator control (`20` folds, Wave 16-C Thm 3).
- **`H5b`:** Step-level non-Abelian `O(32)` fibers beat `identity_fiber (R = I)` (`20` folds) AND account for **`>= 15%`** fractional share of total held-out accuracy gain above `1/6` chance (vs. `2.0%` at raw token level in `CONV-014`).

### Family 3 — Black-Box Teacher Superiority, Shifted-Goldilocks Contrastive Escape & Local Anchor Reflection (Holm-4, `Wave 16-C Thms 2 & 4`)
- **`H3a`:** Same-family teacher superiority: `ZeroNN(Qwen3-4B)` > `ZeroNN(Qwen3-0.6B)` on held-out multi-step accuracy (`20` folds, zero format confound).
- **`H3b`:** Cross-family & null superiority: `ZeroNN(Qwen3-4B)` > `ZeroNN(Llama-3.2-1B)` AND `ZeroNN(Qwen3-4B)` > `max(WikiText-Null, token_shuffled)` (`20` folds).
- **`H4a`:** Shifted-Goldilocks contrastive relaxation (`J^+ - α J^-` using real verified-correct vs. verified-wrong teacher traces) beats positive-only / uncurated (`α = 0` under competing near-miss basin) on held-out near-miss discrimination accuracy (`20` folds, Wave 16-C Thm 4).
- **`H4b`:** Context-anchored local midpoint reflection on Domain 2 `negate` steps beats both static cluster-mean reflection AND the 100-draw `random_P` floor (`20` folds, Wave 16-C Thm 2).

### Family 4 — D-Optimal Active Teacher Query Efficiency (Holm-2, `Wave 16-C Thm 5c`)
- **`H6a`:** D-optimal `25%` (`75` prompts) beats `20`-draw uniform random `25%` mean on held-out `test` transfer accuracy (`20` folds) and achieves higher $\log\det$ coverage.
- **`H6b`:** D-optimal `50%` (`150` prompts) beats `20`-draw uniform random `50%` mean on held-out `test` transfer accuracy (`20` folds) and achieves higher $\log\det$ coverage.

---

## 5. Mandatory Verification Audits & Honest Kill Rules
1. **Zero Entity/Template Overlap Audit:** Automated assertion verifying exact `∅` intersection of names, objects, start values, operation sequences, and phrasing templates between `train`, `val`, and `test`.
2. **Zero Teacher-Weight & Zero-NN Audit:** Automated assertion confirming zero `nn.Module`/autograd/backprop/SGD in `zero_nn/trace_manifold_transfer.py` and `bench_exp_next_12_trace_transfer.py` (donor trace collection runs in a completely separate script `collect_exp_next_12_traces.py` that writes plain JSONL UTF-8 text traces and exits before the pure NumPy/SciPy Zero-NN transfer script ever starts!).
3. **Orthogonality, Associativity & Involution Audits:** Verify `max ||R^T R - I||_F < 1e-13`, `max ||R_super - R_L...R_1||_F < 1e-13`, and `max ||T(T(x)) - x|| < 1e-13` in float64.
4. **Honest Kill Rule:** Any hypothesis with `p_holm >= 0.05` or adverse sign is reported verbatim as an **honest null / refutation** with diagnostic mechanism analysis — zero post-hoc threshold tuning, zero test peeking.
