---
# PROJECT 89 DOCUMENT METADATA
doc_id: prereg-geometric-intelligence-transfer-001
version: 0.1.0
last_updated: 2026-11-30
status: registered-not-executed
author: Antigravity
contributors:
  - Michael Sharpe

# DOCUMENT RELATIONSHIPS
parent_docs:
  - doc_id: coherence-lattice-convergence-ledger-001
    relationship: extends
child_docs: []
related_docs:
  - doc_id: findings-fiber-bundle-50k-lm-001
    relationship: builds_on

# CONTENT CLASSIFICATION
domain: research
sub_domain: zero_nn_geometric_transfer
keywords: coherence_capital, fiber_bundle, procrustes_gauge, living_mind, trace_manifold, geometric_intelligence_transfer, non_abelian_trajectories

# SYNCHRONIZATION
last_sync: 2026-11-30
sync_notes: Initial pre-execution registration; zero code executed and zero teacher traces collected yet.
---

# Registered Experiment Proposal: Black-Box Geometric Intelligence Transfer & Multi-Step Trajectory Extraction (`CONV-015` Candidate)

> **Status:** `REGISTERED — NOT YET EXECUTED` (2026-11-30).
> **Core Constraint:** **Zero Neural Networks, Zero Backpropagation, Zero SGD, Zero White-Box Teacher Access.** Every geometric object $(B, \mathcal{A}, J^+, J^-)$ is constructed analytically from black-box text traces alone via Coherence Capital, Orthogonal Procrustes, associative `R_super` folding, and continuous-time nematic/Lohe relaxation.

---

## 1. Scientific Question

`CONV-011` through `CONV-014` established that:
1. Directed Jordan–Wielandt Coherence Capital ($C_p = I_\phi \cdot \mathrm{PR}^p$) reconstructs a `50,257`-word English semantic atlas from raw text alone (`95.40%` Top-10 match to `GPT-2 wte`, `0.00 pp` drift across $10^6\times$, `0.0`-drift online insertion).
2. A Fiber Bundle (mean-centered contractive semantic base $B$ $\oplus$ isometric $O(128)$ Procrustes syntax fiber $F$) beats exact full-50K `MKN-3` (`99.47 -> 85.82` PPL) and recursive `MKN-4` (`82.14 -> 76.51` PPL) on `20/20` real Wikipedia chunks — with `98.0%` of the hybrid lift coming from $B$ and `-0.26` PPL from per-token $F$.
3. Non-Abelian $O(d)$ transport beats omniscient Adam commuting recurrences at matched DOF (`100%` vs `50%`), and associative `R_super` folding transfers to real `50K` English embeddings at zero-shot Depth-2 (`30.0%` vs `10.0%` flat), while single global negation (`R_not`) fails cross-domain transfer.

**Open Question:** Can we extract a teacher model's **reasoning geometry** purely from its **black-box output/CoT traces** (no weights, no hidden states) — producing measurably distinct manifold shapes across models — and implant that extracted $(B, \{R\}, J^\pm)$ geometry directly into a small Zero-NN `Living Mind` oscillator organism for **multi-step symbolic reasoning**?

---

## 2. Three-Stage Extraction Architecture (From Text Tokens to Manifold Trajectories)

### Stage 1 — Lift Token Streams onto the Base Manifold ($B$) & Measure Intrinsic Trajectory Kinematics
Given a trace $x_1, \dots, x_T$ emitted by teacher model $M$ (with fixed shared base atlas $U_{\text{base}} \in S^{d-1}$ or teacher-sculpted directed Coherence Capital atlas $U_M, V_M \in S^{d-1}$):
1. **Causal Base Trajectory (Slow Geodesic Position):**
   $$b_t = \frac{\tilde{b}_t}{\|\tilde{b}_t\|_2}, \qquad \tilde{b}_t = \lambda \tilde{b}_{t-1} + (1 - \lambda)\,\hat{u}_M(x_t)$$
   tracking continuous movement across the concept sphere $S^{d-1}$ (reset cleanly at trace boundaries).
2. **Intrinsic Differential Geometry Along the Trace:**
   - **Geodesic Velocity (Step Direction):** tangent vector $v_t = \log_{b_{t-1}}(b_t) \in T_{b_{t-1}}S^{d-1}$ and arc-length speed $s_t = \arccos(\langle b_{t-1}, b_t\rangle)$.
   - **Turning Curvature (Reasoning Pivot Detector):** $\kappa_t = \arccos(\langle \hat{v}_{t-1}, \mathcal{P}_{b_{t-1}\to b_t}(\hat{v}_t)\rangle)$ — detects *where* the trajectory turns sharply (new clause, lemma, case split, or deductive step).
   - **Sherman–Morrison Information Surprise (`LivingPlatonicManifold`):** $\Delta_t = \log(1 + u_t^\top \Sigma_{t-1}^{-1} u_t)$ — detects *when* a novel concept enters working memory.
3. **Unsupervised Trajectory Segmentation (Tokens $\to$ Symbolic Waypoints):**
   - Segment each trace into discrete reasoning waypoints $z_0 \to z_1 \to \dots \to z_K \in S^{d-1}$ at local maxima of $(\kappa_t, \Delta_t)$ (or explicit CoT step boundaries as a supervised reference ablation), folding each intra-step span into a single compressed waypoint vector + composite `R_super` operator.

### Stage 2 — Extract Step-Level Non-Abelian Gauge Operators ($\mathcal{A}_M$) & Contrastive Coupling Landscape ($J_M^+, J_M^-$)
Instead of fitting `50,000` sparse per-token $O(128)$ matrices (the Track A `-0.26` PPL bottleneck), extract **low-cardinality / subspace-factored symbolic move operators** at the **waypoint/step level**:
1. **Unsupervised Move-Operator Discovery:** Cluster normalized tangent/secant transitions $(z_k \to z_{k+1})$ (or parallel-transported step vectors) into $M_{\text{ops}} \in \{16, 32, 64\}$ canonical reasoning moves (e.g., *substitute*, *factor*, *negate/branch*, *retrieve premise*, *conclude*).
2. **Analytical Polar / Procrustes Connection:** For each move cluster $m$, solve the exact orthogonal Procrustes operator
   $$R_m = \operatorname{polar}\!\left(\sum_{(z_k \to z_{k+1}) \in m} z_{k+1} z_k^\top\right) \in O(d),$$
   or subspace-factored $R_m = Q_m \oplus I_{d-r}$ acting on the active $r$-dimensional reasoning fiber while leaving orthogonal topical dimensions untouched (fixing Track B Part B3's rank-1/global reflection failure).
3. **Associative Multi-Step Folding (`Wave 12 Thm 5a`):** Any sub-derivation $(m_1, \dots, m_\ell)$ compiles analytically to one exact composite orthogonal operator $R_{\text{super}} = R_{m_\ell}\cdots R_{m_1} \in O(d)$ with machine-precision associativity ($\sim 10^{-15}$).
4. **Contrastive Dark-Knowledge Extraction ($J_M^+, J_M^-$):** For each prompt, sample both verified-correct traces $\mathcal{T}^+$ and verified-incorrect / perturbed traces $\mathcal{T}^-$ from teacher $M$:
   - Positive transitions $(z_k \to z_{k+1}) \in \mathcal{T}^+$ reinforce attractive coherence couplings $J^+$.
   - Divergent error transitions $(z_k \to z_{k+1}^{\text{err}}) \in \mathcal{T}^-$ carve repulsive/inhibitory boundaries $J^-$ (replacing missing teacher logits purely from black-box trajectory contrast).

### Stage 3 — Implantation into a Small Zero-NN `Living Mind` & Active D-Optimal Query Loop
1. **Implantation:** Load $(U_M, V_M, \{R_m\}, J_M^+, J_M^-)$ directly into a `Living Mind` multi-slot coupled oscillator (`Organ 4B` + CFL relaxation + logistic habit pruning) with zero gradient training.
2. **Multi-Step Symbolic Inference as Coupled Relaxation:** Starting from problem state $z_0$, the Living Mind proposes candidate move sequences via $R_{m_k} \cdots R_{m_1} z_0$, relaxes candidate states on the sphere under $(J_M^+, J_M^-)$, and prunes incoherent branches via energy / coherence-capital gating.
3. **D-Optimal Active Teacher Querying (`Paper 3`):** Use `LivingPlatonicManifold.select_max_surprise_subset()` to choose the next prompts maximizing $\log\det$ manifold volume expansion, minimizing teacher trace queries needed for coverage.

---

## 3. Pre-Registered Falsifiable Hypotheses (Locked Before Any Execution)

### Part 1 — Manifold Shape Divergence (Equal-Token-Budget Black-Box Fingerprint)
Given identical prompt sets (e.g., `N >= 500` structured multi-step symbolic/math/logic problems, strictly split into `train`/`val`/`test`) and **equal token budgets** across three trace sources: (i) **Teacher A** (frontier reasoning model CoT), (ii) **Teacher B** (smaller / weaker baseline model CoT), and (iii) **Corpus Null** (length-matched Wikipedia / domain prose):
- **H1 (Spectral Shape Divergence):** Directed Coherence Capital manifolds $(B_A, B_B, B_{\text{wiki}})$ exhibit statistically significant, reproducible differences in Participation Ratio ($\mathrm{PR}$), spectral decay exponent, and directed asymmetry $\|U_M V_M^\top - V_M U_M^\top\|_F$ across disjoint prompt folds.
- **H2 (Non-Abelian Holonomy Divergence):** Step-level Procrustes operator banks $\{R_m^{(A)}\}$ exhibit strictly higher non-Abelian commutator energy $\mathbb{E}_{a \neq b}\|[R_a, R_b]\|_F$ and lower held-out step-prediction geodesic error than shuffled-order trace controls and Abelian $SO(2)^{d/2}$ baselines.

### Part 2 — Black-Box Geometric Intelligence Transfer (Zero Teacher Weights)
Implant each trace-reconstructed geometry $(B_M, \{R_m^{(M)}\}, J_M^\pm)$ into the exact same Zero-NN Fiber-Bundle / Living Mind solver (identical DOF, zero neural nets, zero backprop, all scalar temperatures locked strictly on `val`):
- **H3 (Teacher Superiority Transfer):** Held-out multi-step next-waypoint prediction and final-answer verification accuracy follow the teacher hierarchy:
  $$\text{LivingMind}(M_{\text{strong}}) > \text{LivingMind}(M_{\text{weak}}) > \text{LivingMind}(\text{Corpus Null})$$
  on `>= 16/20` disjoint test folds (`Holm`-corrected Wilcoxon $p < 0.05$).
- **H4 (Contrastive Dark Knowledge Lift):** Adding black-box contrastive boundaries $(J^+, J^-)$ from verified vs. failed traces strictly improves multi-step trajectory accuracy over positive-only $(J^+)$ traces at matched query count.
- **H5 (Step-Level Fiber Escape from `-0.26` PPL Token Bottleneck):** Step-level factored $O(d)$ gauge operators $\{R_m\}$ contribute a **substantially larger fractional share** of total held-out NLL/geodesic reduction (`>= 15%` of total gain, vs. `2.0%` at raw token level in `CONV-014` Track A) and beat Abelian commuting operators at matched DOF.
- **H6 (D-Optimal Query Efficiency):** Selecting teacher trace prompts via `LivingPlatonicManifold` D-optimal $\log\det$ surprise achieves higher held-out transfer accuracy at `25%` and `50%` trace budget than uniform random prompt sampling.

---

## 4. Mandatory Negative Controls & Kill Criteria
1. **Token-Shuffled & Step-Shuffled Trace Controls:** Destroy directional and compositional geometry while preserving exact unigram/vocabulary frequencies (isolates true trajectory geometry from mere vocabulary overlap).
2. **Abelian Commuting & Identity-Fiber Controls:** Verify every claimed multi-step gain truly requires non-Abelian transport $[R_a, R_b] \neq 0$ rather than static base clustering (`B (+) F_id`).
3. **Strict Prompt & Entity Disjointness:** Held-out test problems must have zero shared problem templates or entity bindings with trace-extraction prompts.
4. **Honest Failure / Kill Rule:** If $\text{LivingMind}(M_{\text{strong}}) \le \text{LivingMind}(M_{\text{weak}})$ after controlling for vocabulary overlap, or if step-level $O(d)$ operators fail to beat Abelian/identity controls on multi-step accuracy, report an **honest null** and pivot directly to explicit multi-slot / tensor-product memory rather than forcing single-vector sphere transport.

---

## 5. Planned Next Gate Before Execution
1. Complete and adjudicate the ongoing `CONV-014` Neon Xhigh + Claude Opus 5.5 adversarial cross-audit.
2. Select one clean, verifiable multi-step symbolic benchmark domain with exact programmatic ground-truth verification (e.g., multi-step algebraic rewriting / symbolic logic / compositional state tracking with real natural-language CoT traces).
3. Lock exact prompt splits, hyperparameter grids, and SHA-256 hashes before running any test evaluation.
