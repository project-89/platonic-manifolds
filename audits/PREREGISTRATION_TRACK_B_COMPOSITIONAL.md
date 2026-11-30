---
# PROJECT 89 DOCUMENT METADATA
doc_id: preregistration-track-b-compositional-001
version: 1.0.0
last_updated: 2026-11-30
status: locked_pre_run
author: Antigravity (Track B Lead Researcher)
contributors: [Michael Sharpe]

# DOCUMENT RELATIONSHIPS
parent_docs:
  - doc_id: findings-organ4-procrustes-50k-001
    relationship: extends
child_docs: []
related_docs:
  - doc_id: findings-coherence-capital-50k-wikitext-001
    relationship: informs

# CONTENT CLASSIFICATION
domain: intelligence
sub_domain: coherence-lattice
keywords: preregistration, non-abelian-holonomy, fiber-bundle, npd-folding, signed-reflection, zero-nn, track-b

# SYNCHRONIZATION
last_sync: 2026-11-30
sync_notes: Frozen pre-run preregistration locking all datasets, splits, architectures, hyperparameters, controls, statistical families, and wording rules prior to running any Track B test evaluation.
---

# Pre-Registration v1.0.0: Track B — Compositional Algebra Closure (`B1` Non-Abelian Holonomy, `B2` Real-English Fiber-Bundle & NPD Folding, `B3` Signed Reflection Polarity Inversion)

**Freeze Status:** LOCKED PRIOR TO BENCHMARK EXECUTION (`2026-11-30`, before authoring or running `bench_track_b_compositional_algebra.py`).  
**Philosophy & Compute Discipline:**
- **Zero-NN Principle:** Every representation, operator bank, NPD bridge peeler, fiber-bundle section, and signed reflection operator built by our methods uses **zero neural networks, zero backpropagation, zero autograd, zero SGD, and zero LLM training/tuning**.
- **Explicit Adversarial Comparator Disclosure:** In Part B1 ONLY, we construct two **adversarial commuting upper-bound oracles** (`comm_oracle_grad_O48_dof24` and `comm_oracle_grad_O56_dof32`) using CPU PyTorch gradient optimization directly mirroring Claude Fable 5.2's Round-2 `R2-P1-1` gradient-basis attack. These are strictly **adversarial comparators** demonstrating that even an omniscient gradient-optimized commuting family is mathematically locked to chance on pure order holonomy and noun×order binding — they are NOT Zero-NN methods.
- **Hardware Isolation:** All PyTorch / HuggingFace inference (`GPT-2 L12`, `Qwen2.5-1.5B L14`, and Part B1 adversarial commuting oracle) is forced **CPU-only** (`device = torch.device("cpu")`) to prevent any MPS GPU contention.

---

## 1. Frozen Upstream Artifacts & Probe Hygiene Locks (Verified Pre-Run)

| Artifact | Path | Exact SHA-256 |
|---|---|---|
| Track B Probes & Splits | `experiments/zero_nn_e7_frontier/track_b_probes.py` | `8b58f14e86a253118188296461c40a18285cfcbab29161cea174a09483ee98ce` |
| CONV-013 Canonical Role-100 Probes | `experiments/zero_nn_e7_frontier/organ4_compositional_probes.py` | `642e1168e3354eef51e563412bec591d0af58233c6301d47451a029156ed28ae` |
| 50,257-Token `CC_dirJW_p0.5` Atlas | `experiments/zero_nn_e7_frontier/cache/cc_dirjw_p05_80st_s911.npz` | `6af4d4fe8284c5ab25aafa802908a9b9cace9bd12f59890b4846b50a0ff686e0` |
| Train-Only Trigram Stats (`UW`) | `experiments/zero_nn_e7_frontier/cache/wt103_trigram_stats_k2000_uw.npz` | `b235ed4b8b83cac2870055c485db9eae39a32ceb7b54c3a66c08e2e191da674e` |
| Train-Only Trigram Stats (`UU`) | `experiments/zero_nn_e7_frontier/cache/wt103_trigram_stats_k2000_uu.npz` | `1b3b1026bc6e5a417426618bee97173cff7dfe8e784473b38c3d1c274cb66b06` |
| Train-Only Trigram Stats (`WW`) | `experiments/zero_nn_e7_frontier/cache/wt103_trigram_stats_k2000_ww.npz` | `d277f273045c5ba45c12f396424b71c5677de1c4504ea2efd05bea2f394b5568` |
| `CONV-013` Val Calibration Receipt | `experiments/zero_nn_e7_frontier/val_calibration_organ4_procrustes_50k.json` | `fd9cd6c9878d92067ef28fed9d5028cd72d0a469f0aabfef93308d3ca8893fec` |

**Verified Pre-Run Hygiene (`track_b_probes.py`):**
- `431` unique vocabulary words verified `100%` single-token in GPT-2 BPE (`" " + w`) AND `100%` active unit-norm (`> 0.99`) in both `U_out` and `W_in` of `CC_dirJW_p0.5`.
- `560` total probe strings (`200` Role-100 + `120` Nested-60 + `240` B3 test sentences) verified **`0` punctuation-normalized hits in WikiText-103 `val` and `0` in `test`** (positive overlap control confirmed `True`).
- Strict lexical disjointness verified programmatically across all calibration / validation / test / synonym / neutral splits.

---

## 2. Part B1 — Algebraic Non-Commutativity Closure (Closing `R2-P1-1` Permanently)

### Scientific Motivation & Exact Mathematical Separation
In `CONV-013` Pillar 1, Claude Fable 5.2 (`R2-P1-1`) constructed an existence witness showing that a gradient-optimized commuting $SO(2)^{24}$ basis could reach `93.43%` inner SRC/ORC argmax decoding because the embedded noun was injected at different timesteps ($t=4$ vs $t=3$), enabling amplitude splitting. Part B1 isolates **true group non-commutativity** cleanly across two subtasks:

- **Subtask `B1-a` — Pure Multiplicative Order Holonomy ($v_0 R_A R_B$ vs $v_0 R_B R_A$ and 6-Permutation Triples $v_0 R_A R_B R_C$):**
  - Zero intermediate additive injection: $h(x; A, B) = Z[x] R_A R_B$ and $h(x; A, B, C) = Z[x] R_A R_B R_C$.
  - **Algebraic Theorem:** For ANY commuting family ($R_A R_B = R_B R_A$, any dimension $d$, any shared orthogonal basis $Q \in O(d)$, any determinant $\pm 1$, any optimization method including an omniscient gradient oracle), $h(x; A, B) - h(x; B, A) \equiv 0$ identically; therefore 2-step order 2×2 accuracy is locked to **exact `50.00%`** and 3-step 6-permutation identification accuracy is locked to **exact `1/6 = 16.67%`**.
- **Subtask `B1-b` — Symmetric-Count Linguistic Modifier Composition (`[x, A, B]` vs `[x, B, A]` WITH Nonzero Additive Embeddings $Z[A], Z[B] \ne 0$):**
  - Exact gauge recurrence: $h_t = (h_{t-1} + Z[w_t]) R_{w_t}$ where $Z[x], Z[A], Z[B] \in S^{15}$ are ALL nonzero unit vectors.
  - Because $h(x, A, B) - h(x, B, A) = Z[x] R_x (R_A R_B - R_B R_A) + [Z[A] R_A (R_B - I) - Z[B] R_B (R_A - I)]$, we measure **BOTH**:
    1. **Raw order-only 2×2** (candidly measuring the additive-shift loophole exploited by commuting families when $Z[A], Z[B] \ne 0$), AND
    2. **Noun×Order Binding Interaction 2×2:** $(h(x_1, AB) - h(x_1, BA)) - (h(x_2, AB) - h(x_2, BA))$ matched against ground truth across all unseen noun pairs $(x_1, x_2)$ and unordered operator pairs $\{A, B\}$.
  - **Algebraic Theorem:** Even with nonzero $Z[A], Z[B]$ and an omniscient gradient oracle, ANY commuting family has $(h(x_1, AB) - h(x_1, BA)) - (h(x_2, AB) - h(x_2, BA)) = (Z[x_1] - Z[x_2]) R_x (R_A R_B - R_B R_A) \equiv 0$, locking Noun×Order Binding Interaction to **exact `50.00%`**!

### Frozen Experimental Design (`n = 20` Fresh Disjoint Seeds `52001..52020`)
- **Task Geometry:** `d = 16`, `K_op = 6` operators, `N_nouns = 32` (`20` calibration nouns `0..19`, `12` strictly unseen test nouns `20..31`). Ground-truth operators $G_0^*, \dots, G_5^*$ drawn Haar-uniformly from the block-diagonal non-abelian group $SO(4)^4 \subset O(16)$ (`24` continuous DOF/op).
- **Zero-Shot Calibration / Test Split:**
  - `B1-a` calibration (nouns `0..19` ONLY): noisy 2-step compositions on `24 / 30` ordered distinct pairs (`6` ordered pairs held out completely unseen!) + noisy 1-step anchors (`sigma = 0.05` normalized to $S^{15}$). **Zero** length-3 triples (`0 / 120`) and **zero** test nouns (`20..31`) appear during calibration.
  - `B1-b` calibration (nouns `0..19` ONLY): noisy `[x, A, B]` sequences on the same `24 / 30` ordered pairs + noisy `[x, A]` anchors (`sigma = 0.05`). Tested strictly on unseen nouns `20..31` across all 15 unordered pairs `{A, B}` (`15 × C(12, 2) = 990` noun×order interaction pairs/seed).
- **Five Arms (Exact DOF & Dimension Matching):**
  1. `nonab_block_O4x4_dof24`: Closed-form alternating Procrustes in $O(4)^4 \subset O(16)$ — **exact 24 continuous DOF/op**, zero backprop, zero SGD.
  2. `nonab_procrustes_O16`: Closed-form alternating Procrustes in full basis-free $O(16)$ (120 DOF/op, zero block-basis knowledge, zero backprop, zero SGD; plus random-Haar-basis orthogonal equivariance check verified to `<= 1e-12`).
  3. `comm_heuristic_O16`: Closed-form commuting $Q^\top (SO(2)^6 \times O(1)^4) Q \subset O(16)$ in fixed Real-Schur basis (6 rot + 4 sign DOF/op).
  4. `comm_oracle_grad_O48_dof24`: **Exact DOF-Matched (24 continuous DOF/op, $3\times$ dimension $d=48$) Omniscient Gradient-Optimized Commuting Oracle** in $Q^\top SO(2)^{24} Q \subset O(48)$ — lifts $\mathbb{R}^{16} \hookrightarrow \mathbb{R}^{48}$ and directly optimizes orthogonal $Q = \exp(S - S^\top) \in SO(48)$ and all $6 \times 24$ angles on CPU via Adam directly against ground-truth targets.
  5. `comm_oracle_grad_O56_dof32`: **Higher-DOF & Higher-Dimension (24 rot + 8 sign = 32 DOF/op, $3.5\times$ dimension $d=56$) Omniscient Gradient-Optimized Commuting Oracle** in $Q^\top (SO(2)^{24} \times O(1)^8) Q \subset O(56)$ (allowing $\det = -1$ reflections + higher DOF + higher dimension).
- **Frozen Confirmatory Contrasts (Holm-6, exact $2^{20}$ DP two-sided Wilcoxon signed-rank on $n=20$ seeds):**
  1. `B1a_2step_order_2x2`: `nonab_block_O4x4_dof24` vs `comm_oracle_grad_O56_dof32`
  2. `B1a_2step_order_2x2`: `nonab_procrustes_O16` vs `comm_oracle_grad_O56_dof32`
  3. `B1a_3step_6perm_acc`: `nonab_block_O4x4_dof24` vs `comm_oracle_grad_O56_dof32`
  4. `B1a_3step_6perm_acc`: `nonab_procrustes_O16` vs `comm_oracle_grad_O56_dof32`
  5. `B1b_interaction_2x2`: `nonab_block_O4x4_dof24` vs `comm_oracle_grad_O56_dof32`
  6. `B1b_interaction_2x2`: `nonab_procrustes_O16` vs `comm_oracle_grad_O56_dof32`
- **Pass Criteria:** All 6 Holm-6 contrasts `p_holm6 < 0.001` with mean accuracy `> 95%` for both non-abelian arms, AND every commuting arm numerically verified at `max_commutator <= 1e-12`, `max_B1a_diff <= 1e-12`, `B1a_2step == 50.00%`, `B1a_3step == 16.67%`, `max_B1b_interaction_diff <= 1e-12`, `B1b_interaction == 50.00%`.

---

## 3. Part B2 — Real-English Fiber-Bundle (`Base ⊕ Isometric Fiber`) + Unsupervised NPD Clause Folding

### Sub-part B2-(i): LLM-Aligned Compositional & Broad-Retrieval Evaluation (CPU-Only)
- **Frozen Assets & Compass:** 50,257-token `CC_dirJW_p0.5` atlas, 119.08M train-only trigram banks (`reg_lam_proc = 0.20`, `alpha_sent = 0.45` locked from `val_calibration_organ4_procrustes_50k.json`). Rigid Procrustes compass (`d_proj = 256` strictly matched across ALL composers!) fitted on `800` WikiText-103 `val` sentences against frozen CPU-only `GPT-2 L12` and `Qwen2.5-1.5B L14` (`padding_side="right"`, per-token unit-sphere normalization).
- **Strictly `val`-Only Fiber-Bundle Mixing Calibration (Zero Probe Tuning, Zero LLM Tuning):**
  - Fiber Bundle Section: $E_\lambda(s) = [\sqrt{1-\lambda}\, B(s) \;\|\; \sqrt{\lambda}\, F(s)] \in S^{511}$, where $B(s) = \text{cc\_mean}(s) \in S^{255}$ is the order-invariant lexical base and $F(s) = \text{norm}(G(s) - \langle G(s), B(s)\rangle B(s)) \in S^{255}$ is the orthogonal high-pass isometric gauge residual ($F(s) \perp B(s)$ identically).
  - Split the `800` `val` sentences into `600 val_fit` / `200 val_select` (article-disjoint!). Over $\lambda \in \{0.15, 0.25, 0.35, 0.50, 0.65\}$, fit `val_fit` 256D PCA $P_{256}$ and select $\lambda^*$ maximizing the unsupervised geometric balance $C_{\text{base}}(\lambda) \cdot D_{\text{ord}}(\lambda)$, where $C_{\text{base}}$ is mean pairwise Gram correlation between $P_{256}(E_\lambda)$ and $B$ on `val_select` and $D_{\text{ord}}$ is mean forward-vs-reversed separation $1 - \cos(P_{256}(E_\lambda(s)), P_{256}(E_\lambda(s_{\text{rev}})))$ on `val_select`. Zero LLMs and zero probe strings are touched.
- **Unsupervised NPD Clause Peeling on Real English (`CC_dirJW_p0.5` Bond Energy):**
  - For any candidate span `[i .. j]` (`i >= 1`, `j <= L - 2`, length `3 <= j - i + 1 <= 6`), define the purely unsupervised `CC_dirJW_p0.5` net coherence-bridge gain:
    $$\Delta E_{\text{NPD}}(i, j) = \langle U_{\text{out}}[w_{i-1}], W_{\text{in}}[w_{j+1}] \rangle - \frac{1}{2}\Bigl(\langle U_{\text{out}}[w_{i-1}], W_{\text{in}}[w_i]\rangle + \langle U_{\text{out}}[w_j], W_{\text{in}}[w_{j+1}]\rangle\Bigr).$$
  - Two explicitly scoped peelers (recursively innermost-to-outermost, up to depth 2; zero parse trees, zero POS taggers, zero fixed span length):
    1. `cc_npd_rel_bridge_folded`: Anchors span start `i` at the 4 closed-class English relativizer tokens `{that, who, which, whom}` (explicitly disclosed) and picks closing boundary $j^* = \arg\max_{j \in [i+2, \min(i+6, L-2)]} \Delta E_{\text{NPD}}(i, j)$ (if $\Delta E_{\text{NPD}} > \tau_{\text{rel}}$, with $\tau_{\text{rel}}$ set at the `val` median of negative non-clause controls or `0.0` — specifically we lock $\tau_{\text{rel}} = -0.10$ strictly pre-run so real relative clauses always peel at their maximum-bridge-gain closure without arbitrary tuning!).
    2. `cc_npd_pure_bridge_folded`: Zero opener list — searches ALL spans `(i, j)` of length `3..6` and peels if $\Delta E_{\text{NPD}}(i, j) > \tau_{\text{pure}}$, where $\tau_{\text{pure}}$ is the `val` 90th percentile of $\max_{i,j} \Delta E_{\text{NPD}}$ across non-relative `val` sentences.
  - Each peeled span is folded by applying $R_{\text{super}} = \prod_{m=i}^j R_{w_m} \in O(128)$ across the attachment site on the outer skeleton (preserving exact orthogonality) and collecting inner span states `z_super` into an orthogonal fiber component $F_{\text{inner}}$, yielding $E_{\text{NPD}}(s) = [\sqrt{1-\lambda^*}\, B(s) \| \sqrt{\lambda^*/2}\, F_{\text{outer}}(s) \| \sqrt{\lambda^*/2}\, F_{\text{inner}}(s)] \in S^{767}$ (projected to the exact same `d_proj = 256` compass!).
- **Nine Composers Evaluated on `Role-100` (4×25 strata), `Nested-60` (3×20 exact-BOW strata), AND `WT103 Post-1202` (`400` sents / `33` articles broad retrieval + order):**
  `cc_mean`, `cc_ordered_uv_unif`, `cc_identity_recurrent`, `cc_procrustes_gauge`, `cc_fiber_bundle_base_plus_gauge`, `cc_fiber_bundle_base_plus_identity` (512D matched control), `cc_fiber_bundle_base_plus_perm_null` (512D matched permuted null), `cc_npd_rel_bridge_folded`, `cc_npd_pure_bridge_folded`.
- **Frozen Statistical Families (`n_boot = 10,000`, canonical per-stratum LOO shift-removed 2×2):**
  - **Family B2i-Retrieval (Holm-4, 33-article clustered bootstrap):** `cc_fiber_bundle_base_plus_gauge` vs `cc_procrustes_gauge` on `GPT-2 L12` Top-1 & MRR and `Qwen2.5-1.5B L14` Top-1 & MRR (tests whether Fiber-Bundle heals flat Procrustes' broad-retrieval trade-off!).
  - **Family B2i-Probes (Holm-8, paired bootstrap):** `cc_fiber_bundle_base_plus_gauge` and `cc_npd_rel_bridge_folded` vs `cc_procrustes_gauge` and `cc_mean` on canonical per-stratum shift-removed 2×2 for `Role-100` (G12, Q14) and `Nested-60` (G12, Q14).
  - **Honest Null Rule:** If any probe contrast fails Holm-8 (`p_holm8 >= 0.05` or `ci95_lo <= 0`), report it candidly as a null without post-hoc re-tuning.

### Sub-part B2-(ii): Intrinsic Zero-LLM Role-Binding Readout on Real English 50K `CC_dirJW_p0.5` Embeddings
- **Strictly Disjoint Splits:** `40` calibration nouns & `16` calibration verbs (`cal_d0 = 240`, `cal_d1 = 480`) vs `40` strictly unseen test nouns & `16` strictly unseen test verbs (`test_d1 = 240` Depth-1 SRC/ORC, `test_d2 = 120` Depth-2 doubly-nested, plus the `60` hand-verified nested pairs = `120` sentences).
- **Tier 1 (Frozen Unsupervised WikiText-103 Trigram Representations + Closed-Form Ridge/Procrustes Role Readout):**
  Fit closed-form Tikhonov linear readout $W_{\text{role}} = (X_{\text{cal}}^\top X_{\text{cal}} + \lambda_{\text{ro}} I)^{-1} X_{\text{cal}}^\top Y_{\text{cal}}$ (`lambda_ro` selected via 5-fold CV strictly inside `cal_d1` over `{0.1, 1.0, 10.0, 50.0}` — zero test peeking!) mapping each unsupervised composer's representation directly to $Z_{\text{concat}}[\text{MatrixSubj}]$ and $Z_{\text{concat}}[\text{EmbSubj}] \in S^{255}$. Score in-sentence candidate disambiguation (`MatrixSubj` 3-way, `EmbSubj` 2-way, `Joint` 6-way) AND 40-way unseen-noun codebook Top-1!
- **Tier 2 (Real-English Clause-Calibrated Analytical Orthogonal Gauge + Unsupervised NPD Folding on Frozen 50K `CC_dirJW_p0.5` Embeddings):**
  - Token embeddings = frozen 50,257-token `CC_dirJW_p0.5` `Z_concat` projected to its top `D = 64` unsupervised vocabulary SVD subspace (zero labels; real correlated English geometry!).
  - Unsupervised spherical Lloyd clustering (`k = 5` clusters on `[U_out || W_in]` of calibration vocabulary; purity logged!).
  - Closed-form backtracking Gauss-Seidel alternating Procrustes operators (zero backprop, zero SGD) fitted strictly on `cal_d0` + `cal_d1` (ONLY calibration nouns & verbs!) targeting orthogonal role slots $[P_{\text{mat\_subj}}, P_{\text{mat\_obj}}]$ (outer) and $[P_{\text{emb\_subj}}, P_{\text{emb\_obj}}]$ (inner) populated with the real `CC_dirJW_p0.5` noun vectors!
  - Five arms evaluated zero-shot on unseen `test_d1` (`240` sents) and zero-shot `test_d2` (`120` doubly-nested sents):
    1. `real_en_npd_folded_O64` (unsupervised `U_out · W_in` bridge-drop NPD peeling + `R_super` folding + inner `z_super`)
    2. `real_en_flat_procrustes_O64` (flat $O(64)$ transport without NPD peeling)
    3. `real_en_abelian_commuting_O64` (commuting $Q^\top (SO(2)^{28} \times O(1)^8) Q \subset O(64)$ in fixed Schur basis)
    4. `real_en_identity_recurrent` ($R = I_{64}$ recurrence)
    5. `real_en_bow_mean` (BOW mean)
  - **Frozen Confirmatory Contrasts (Family B2ii-Tier2, Holm-6, `n_boot = 10,000` paired bootstrap on `test_d1` and `test_d2` Joint Matrix+Embedded In-Sentence & 40-Way Decoding):** `real_en_npd_folded_O64` vs `real_en_flat_procrustes_O64`, `real_en_abelian_commuting_O64`, and `real_en_bow_mean` on `test_d1` (3 contrasts) and `test_d2` (3 contrasts).

---

## 4. Part B3 — Analytical Signed Reflection Operator $R_{\text{not}} \in O(128)$ ($\det = -1, R_{\text{not}}^2 = I$) for Compositional Polarity Inversion

### Strictly Disjoint Pure-Lexical Splits (Zero Prefix Antonyms)
- **Calibration (`cal_60`):** `60` pure non-morphological antonym pairs (`120` unique words).
- **Validation (`val_20`):** `20` strictly disjoint pure non-morphological antonym pairs (`40` unique words) — used ONLY to select odd reflection rank $k^* \in \{1, 3, 5, 7, 9, 11, 15, 21\}$, select the winning analytical reflection constructor (`svd_diff` vs `involutory_procrustes`), and select additive-shift step $\eta^* \in \{0.1, 0.2, 0.35, 0.5, 0.75, 1.0\}$.
- **Held-Out Test (`test_40`):** `40` strictly unseen pure non-morphological antonym pairs (`80` unique words -> `80` bidirectional queries: `40 pos -> ant` + `40 ant -> pos`), PLUS `40` disjoint synonyms of `pos` and `40` disjoint neutral concrete nouns.

### Analytical Operators (Zero NNs, Zero Backprop, Zero SGD)
On each 128D fiber (`U_out` and `W_in`) independently, construct $R_{\text{not}} = I_{128} - 2 Q_k Q_k^\top \in O(128)$ for odd $k$ (guaranteeing exact $R_{\text{not}}^\top R_{\text{not}} = I_{128}$, exact $R_{\text{not}}^2 = I_{128}$, exact $\det(R_{\text{not}}) = (-1)^k = -1$):
1. **`R_not_svd_diff`**: $Q_k$ = top-$k$ right singular vectors of $D_{\text{ant}} = A_+ - A_-$ (100% pair-orientation invariant).
2. **`R_not_involutory_procrustes`**: $Q_k$ = top-$k$ eigenvectors of the exact Ky Fan variational matrix $H_{\text{inv}} = \frac{1}{n}\sum_{i=1}^{60} (d_i d_i^\top - 4 m_i m_i^\top) = -\frac{2}{n}\sum_{i=1}^{60} (u_i^+ (u_i^-)^\top + u_i^- (u_i^+)^\top)$, which globally minimizes $\frac{1}{2n}\sum_i (\|u_i^+ R - u_i^-\|_2^2 + \|u_i^- R - u_i^+\|_2^2)$ over all rank-$k$ reflections while protecting semantic midpoints $m_i$.
   *(The single hero reflection between `R_not_svd_diff` and `R_not_involutory_procrustes` is locked strictly by `val_20` bidirectional word-level $\Delta\cos\to\text{ant}$; BOTH are reported transparently!)*

### Sentence-Level Prefix-Scope Reflection Transport
When composing any sentence containing `" not"`, `" not"` acts as a pure gauge reflection operator multiplying the local predicate scope gauge $G \leftarrow G R_{\text{not}}$ ($G$ initialized to $I_{128}$) without injecting lexical noise; the immediately following content token is reflected $\tilde{u}_t = u_t G, \tilde{w}_t = w_t G_W$ and $G$ resets to $I_{128}$.
- **Exact Double-Negation Invariant Gate:** On `"was not not [adj]."` vs `"was [adj]."`, $G = R_{\text{not}}^2 = I_{128}$, so word-level AND sentence-level max L2 discrepancy MUST satisfy **`<= 1e-14`** across all 40 test sentences!

### Comparators & Specificity / Falsification Controls
1. `cc_procrustes_gauge + R_not` (and `cc_mean + R_not`) — hero analytical signed reflection transport.
2. `cc_procrustes_gauge` & `cc_mean` — unsupervised baselines without $R_{\text{not}}$.
3. `random_det_minus1_reflection` — matched odd rank $k^*$ random Haar orthogonal reflection ($\det = -1, R^2 = I$), averaged across `20` random draws (`seeds 53001..53020`).
4. `abelian_antonym_shift` — additive shift $u \mapsto \text{norm}(u + \eta^* \hat{\delta})$ ($\hat{\delta} = \text{norm}(\text{mean}(u^- - u^+))$ on `cal_60`), tuned on `val_20`; tested on forward (`pos -> ant`), reverse (`ant -> pos`), bidirectional, AND double negation (`u + 2 eta delta != u`)!
5. Frozen CPU-only `GPT-2 L12` and `Qwen2.5-1.5B L14` (val-centered spherical embeddings, matching `CONV-013` Pillar 4).
6. **Antonym-vs-Synonym Specificity Control (`40` unseen `(pos, ant, syn)` triplets):** Measure $\Delta\cos \to \text{ant}$, $\Delta\cos \to \text{syn}$, and Specificity Margin $\Delta_{\text{spec}} = (\Delta\cos \to \text{ant}) - (\Delta\cos \to \text{syn})$.
7. **Neutral-Word Preservation Control (`40` unseen neutral concrete nouns):** Measure $\cos(u_{\text{neut}} R_{\text{not}}, u_{\text{neut}})$ vs $\cos(u_{\text{polar}} R_{\text{not}}, u_{\text{polar}})$ (testing selective polarity targeting vs global distortion).

### Frozen Confirmatory Contrasts (Family B3, Holm-8, `n_boot = 10,000` paired bootstrap on `test_40`)
1. Sentence bidirectional (`80` triplets) $\Delta\cos\to\text{ant}$: `cc_procrustes_gauge + R_not` vs `cc_procrustes_gauge`
2. Sentence bidirectional (`80` triplets) $\Delta\cos\to\text{ant}$: `cc_procrustes_gauge + R_not` vs `random_det_minus1_reflection`
3. Sentence bidirectional (`80` triplets) $\Delta\cos\to\text{ant}$: `cc_procrustes_gauge + R_not` vs `abelian_antonym_shift`
4. Sentence bidirectional (`80` triplets) $\Delta\cos\to\text{ant}$: `cc_procrustes_gauge + R_not` vs `GPT-2 L12`
5. Sentence bidirectional (`80` triplets) $\Delta\cos\to\text{ant}$: `cc_procrustes_gauge + R_not` vs `Qwen2.5-1.5B L14`
6. Sentence forward-only (`40` triplets) $\Delta\cos\to\text{ant}$: `cc_procrustes_gauge + R_not` vs `random_det_minus1_reflection`
7. Sentence specificity margin (`40` triplets, $\Delta\cos\to\text{ant} - \Delta\cos\to\text{syn}$): `cc_procrustes_gauge + R_not` vs `random_det_minus1_reflection`
8. Word neutral-vs-polar self-retention selectivity: `R_not` (`mean_neut_ret - mean_polar_ret`) vs `random_det_minus1_reflection` (exact bootstrap across 40 neutrals & 80 polar words).

---

## 5. Locked Reporting & Wording Discipline
- Every confirmatory pass requires **`p_holm < 0.05` AND `ci95_lo > 0.0` AND `delta > 0.0`**.
- Every null, negative trade-off, or non-significant contrast is reported candidly in the Executive Summary and tables.
- All results are written with full SHA-256 provenance digests (scripts, probes, preregistration, caches, calibration receipt) and UTC start/end timestamps to `results_track_b_compositional_algebra.json` and `run_track_b_compositional_algebra.log`.
