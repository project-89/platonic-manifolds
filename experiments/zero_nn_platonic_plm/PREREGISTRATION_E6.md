# Pre-Registration — Experiment E6: Zero-NN Analytical PLM / Coupling-Laplacian Platonic Key

**Date:** 2026-11-26  
**Status:** Pre-registered before running any E6 geometry alignment or causal LLM injection  
**Philosophy & Core Hypothesis:** *No AI, No Neural Networks, All Physics/Math/Geometry.*  
Trained LLMs converge onto a shared Platonic representation manifold up to $O(d)$ not because neural networks invent geometry, but because SGD slowly approximates the **pre-existing Universal PLM Coupling Manifold** $M(K_{\text{world}})$ determined analytically by the coupling topology of world relations and co-occurrence (cf. `universal_plm_manifold.md` Theorem 2.1, Theorem 3.2, Theorem 8.1; `PlatonicProcrustes.lean`; `CouplingLaplacianPlatonic.lean`).

---

## 1. Mathematical Construction (100% Zero Neural Networks, Zero SGD)

Given a finite entity set $V$ ($|V| \approx 2{,}100$ CounterFact entities covering all `train_shared`, `val_shared`, `test_shared`, and cross-model `dark_memory` entities from `clean_dataset.json`):

### 1.1 Strictly Redacted Symbolic & Co-occurrence Coupling Matrices $K_{\text{world}}$

To eliminate trivial leakage ("the graph just contained the exact queried edge"):

1. **`K_wd_strict` (Redacted Wikidata Structural Coupling Graph — ZERO text, ZERO target relations):**
   - Fetch symbolic Wikidata claims `(subject, property, value)` for each entity via `wbgetentities`.
   - **GLOBAL STRICT REDACTION:** Delete **every claim** whose Wikidata property belongs to ANY of the 14 CounterFact benchmark relations (`P17, P19, P27, P36, P37, P101, P103, P106, P131, P159, P176, P178, P495, P740`), AND delete any claim whose string/QID label matches the entity's CounterFact `object`!
   - Weight surviving `(property, value)` incidence columns by smoothed IDF ($w_c = \log((N + 1)/(df_c + 1))$) and form the symmetric nonnegative coupling matrix $K_{\text{wd}} = B_{\text{wd}} B_{\text{wd}}^T$ (zeroing the diagonal).

2. **`K_wiki_redacted` (Redacted Wikipedia Co-occurrence + Wikilink + Category Coupling Graph — ZERO relation labels):**
   - Fetch plain Wikipedia lead extract, categories, and outgoing wikilinks via the MediaWiki Action API.
   - **STRICT TARGET REDACTION:** Before tokenization/counting, remove every case-insensitive match (and multi-word substring) of:
     (a) the entity's own CounterFact target `object`, AND
     (b) the entire CounterFact target-object vocabulary for that entity's `domain` (e.g., all country names for `D2_countries`, all languages for `D4_languages`, all professions for `D6_professions`, all cities for `D3_cities`/`D1_capitals`, all companies for `D5_products`)!
   - Build deterministic TF-IDF / positive PMI (PPMI) feature matrix $M_{\text{wiki}}$ over unigrams, bigrams, categories, and wikilinks, then form symmetric coupling $K_{\text{wiki}} = M_{\text{wiki}} M_{\text{wiki}}^T$ (zero diagonal).

3. **`K_fused_strict` (Fused Strictly Redacted World Coupling Matrix):**
   - Combine degree-normalized coupling kernels:
     $$K_{\text{fused}} = \frac{1}{2}\bigl(\widetilde{K}_{\text{wd,strict}} + \widetilde{K}_{\text{wiki,redacted}}\bigr), \qquad \widetilde{K} = D^{-1/2} K D^{-1/2}.$$

4. **Transparent Diagnostic Controls:**
   - `K_fused_unredacted` (upper-bound diagnostic measuring how much information target-redaction removes vs. pure structural coupling geometry).
   - `Z_random_null` (Haar-random unit vectors on $S^{D-1}$, matched dimension).

### 1.2 Pure Analytical Manifold Coordinates (Zero Backprop, Zero Neural Weights)

1. **`Z_spec` — Fenichel Slow Modes (Normalized Graph Laplacian / Diffusion Eigenmap):**
   - Compute top-$D$ nontrivial eigenvectors $u_1, \dots, u_D$ of the symmetric normalized coupling operator $\widetilde{K} = D^{-1/2} K D^{-1/2}$ (equivalently smallest nontrivial eigenvalues of $L_K = I - \widetilde{K}$), scaled by diffusion weight $\lambda_k^t$ (with $t$ selected on `val_shared` only from $\{0, 0.5, 1, 2\}$), and L2-normalized onto $S^{D-1}$.
2. **`Z_lohe_plm` — Repulsive Liquid-Crystal Lohe / Hyperspherical Kuramoto Equilibrium:**
   - Directly integrate the continuous-time repulsive Lohe coupled-oscillator ODE on $(S^{D-1})^N$:
     $$\dot{z}_i = \sum_{j=1}^N \bigl(\widetilde{K}_{ij} - \gamma\bigr)\bigl(z_j - \langle z_j, z_i\rangle z_i\bigr), \qquad z_i \leftarrow \frac{z_i + h \dot{z}_i}{\|z_i + h \dot{z}_i\|},$$
     starting from BOTH:
     - **(a) Pure random Haar initialization** on $S^{D-1}$ (proving zero spectral initialization is even required — the physics finds the manifold from random phases alone!), and
     - **(b) Spectral-seeded Lohe relaxation** (testing whether nonlinear spherical Lohe dynamics sharpens cluster separation beyond linear eigenmaps).
   - Monitor the exact Dirichlet energy $\mathcal{E}_K(Z)$, repulsive Lohe Hamiltonian $H_{K,\gamma}(Z)$, global order parameter $R = \|\frac{1}{N}\sum_i z_i\|$, and local intra-cluster vs. global phase alignment (v3 PLM signature).
3. **`Z_torus` — Dressed PLM Torus Chart ($\mathbb{T}^k \hookrightarrow S^{2k-1}$):**
   - Pair consecutive slow modes into phase angles $\theta_{i,r} = \operatorname{atan2}(u_{i,2r}, u_{i,2r-1})$ and embed on the flat torus $z_i^{\text{torus}} = \frac{1}{\sqrt{k}}(\cos\theta_{i,1}, \sin\theta_{i,1}, \dots, \cos\theta_{i,k}, \sin\theta_{i,k}) \in \mathbb{T}^k \subset S^{2k-1}$.

---

## 2. Pre-Registered Hypotheses & Endpoints

All Procrustes maps $R_{\text{math} \to B} \in O(D)$ (thin-QR + SVD partial isometry, identical to E1–E5) are fit **strictly on `train_shared`** (zero leakage), hyperparameter $(D, t, \gamma)$ selected **strictly on `val_shared`**, and evaluated once on **`test_shared` (358 deranged pairs)** and **`dark_memory` sets** across our 5 flagship LLMs (`llama3_8b`, `qwen25_7b`, `gemma2_9b`, `mistral_7b`, `falcon3_7b`).

- **H-E6.1 (Geometric Match to Empirical Platonic Hub $C^\star$):**  
  Strictly redacted `Z_fused_strict_spec` and `Z_fused_lohe_plm` achieve significantly higher held-out centered CKA and Spearman Gram correlation with the 5-LLM Platonic Centroid $C^\star$ than random-permutation null ($p < 10^{-4}$).
- **H-E6.2 (Zero-NN Causal Factual Steering into 8B LLMs):**  
  Injecting $R_{\text{math} \to B}(z_{\text{donor}}^{\text{strict}})$ (computed with **zero neural networks and strict target redaction**) into live LLMs at their canonical layers achieves pooled causal factual swap accuracy significantly above the matched shuffled-donor null (two-sided paired cluster bootstrap + McNemar $p < 10^{-3}$).
- **H-E6.3 (Pure-Physics Lohe ODE from Random Phases):**  
  `Z_lohe_plm_randinit` (relaxed purely by repulsive Lohe oscillator physics from random initial vectors on $S^{D-1}$, zero eigensolver, zero neural net) achieves causal factual swap accuracy significantly above shuffled null and retains $\ge 70\%$ of the spectral eigenmap (`Z_spec`) causal swap rate.
- **H-E6.4 (Zero-NN Dark-Memory Unlocking):**  
  Injecting $R_{\text{math} \to B}(z^{\text{strict}})$ unlocks dark memories (facts missed by recipient $B$ but known by $\ge 3$ other LLMs) significantly above the shuffled dark-memory null.
- **H-E6.5 (Empirical Platonic Hub $C^\star$ Anatomy):**  
  Descriptive / diagnostic characterization of $C^\star$ itself: eigenvalue spectrum, participation ratio, Fiedler eigengaps, PLM cluster count $m$, local-vs-global alignment spread (v3 signature), and toroidal winding fit $R^2$ via `coherence_lattice.plm`.
