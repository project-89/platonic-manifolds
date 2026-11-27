---
doc_id: paper-zero-nn-platonic-manifold-001
version: 2.0.0
last_updated: 2026-11-27
status: standalone_paper_a_zero_chemistry_opus_remediated
author: Michael Sharpe
affiliation: Project 89 / Green Loom Association
canonical_repo: project-89/platonic-manifolds
lean_foundation_ref: project-89/Foundation (feat/manifold-unification-e7-theorems @ 5bb63c875, 2092 nodes, 0 sorry)
---

# The Analytical Shape of Shared Representations: Zero-Neural-Network Spectral-Nematic Geometry Causally Steers Five Pretrained Language Models

> **Working Thesis (Strictly Scoped):** Independently trained large language models (LLMs) converge onto a shared relational subspace (up to orthogonal rotation) not solely by architectural coincidence, but because gradient-based pretraining approximates a **pre-existing, convex spherical equilibrium of the underlying relational co-occurrence operator**. That equilibrium can be computed directly on a CPU in under two seconds—with zero neural networks, zero backpropagation, and zero gradient descent in manifold construction—via **Nematic Lohe (= Higham Nearest Correlation Matrix) oscillator physics** or **Fenichel Nyström spectral projection**, aligned to any recipient LLM via a single closed-form orthogonal Procrustes rotation, and updated online in `< 1 ms` with zero anchor drift.
>
> *(Cross-modal 2D/3D molecular chemistry & electron-density alignment has been separated into companion Paper B: `02_3d_molecular_resonance` so this paper stays strictly focused on mathematical theory, Lean 4 verification, and live 5-LLM factual/symmetry-breaking dynamics.)*

---

## Abstract

We investigate whether the shared factual representation manifold observed across independent 7B–9B language models (`Llama-3.1-8B`, `Qwen2.5-7B`, `Gemma-2-9B`, `Mistral-7B-v0.1`, `Falcon3-7B-Base`) requires neural-network training or reflects the canonical equilibrium geometry of relational co-occurrence operators. Combining live residual-stream causal interventions, exact statistical-mechanics derivations, and machine-checked Lean 4 proofs (`0 sorry`, standard axioms only, independently audited by Claude Opus), we establish five findings:

1. **Exact Algebraic Bridge Between Contrastive InfoNCE and Nematic Lohe Physics:** We prove algebraically (verified numerically to `|err| ≤ 2.22e-16` and formalized in Lean 4) that the second-order spherical cumulant expansion of InfoNCE uniformity $\mathbb{E}[\exp(\beta\langle z_i, z_j\rangle)]$ is **identically** $1 + \beta\|\bar{z}\|^2 + \frac{\beta^2}{2}\|C\|_F^2$, whose gradient is exact mean-centered Nematic Lohe quadrupole repulsion $-\gamma_{\text{nem}} Z C - \gamma_m \bar{z}$. Across `900` train entities, 2nd-order Nematic Lohe matches exact exponential uniformity to `0.143%` ($\beta = 1$) and `1.362%` ($\beta = 2$), correlates at `Gram r = 0.7760` with 400-epoch SGD InfoNCE, and matches the 5 real LLMs' Wang–Isola uniformity (`-3.727` vs. `-3.704`), while factoring $O(N^2 D)$ repulsion into $O(N D^2)$.
2. **Live 5-LLM Causal Steering from Fail-Closed Zero-NN Geometry (`E6 v4`, Opus-Audited):** On `1,775` brand-new, subject- and QID-disjoint CounterFact entities (`438` unanimous 5/5 pairs; `2,190` live interventions), a strictly inductive, fail-closed redacted world-graph manifold solved via Nematic Lohe / Higham NCM (`CKA = 0.9991` verified) steers factual recall across **5/5 LLMs** at **`24.61%`** vs. **`2.92%`** same-domain null (`+21.69 pp`, 95% CI `[+18.49, +25.07]`, `5/5` McNemar `p < 10^{-20}`), beating onomastic name-morphology (`13.84%`, `+10.78 pp`, `p_holm = 0.0014`) and 9-D coarse domain controls (`11.05%`, `+13.56 pp`, `p_holm = 0.0014`). Steering is strictly answer-class-level (tying k-means class quantization `24.84%`, `p_holm = 0.828`, and same-object peer swaps `Null c`, `p_holm = 0.211`).
3. **Universal Spectral-Thermodynamic Pareto Collapse Across 5 Real LLMs:** Sweeping three distinct zero-NN physics families—closed-form **Fenichel Nyström** ($t$), **2nd-Order Nematic Lohe** ($\gamma$), and **Full-Order Boltzmann-Lohe** ($\beta, \lambda$)—reveals collapse onto a single universal 1-D Pareto curve indexed solely by effective rank (`PR`). Near the LLMs' effective rank (`PR ≈ 102`), Nematic Lohe (`g = 40`) and Nyström (`t = 0.5`, `0.30 s` solve) achieve **`59.9%` / `59.3%` Top-10 unseen-entity retrieval** (`63%` of the `94.8%` LLM-to-LLM ceiling).
4. **Sub-Millisecond Online Insertion & Strictly Causal Anti-Collapse Physics:** Freezing the anchor bath $(Z_{\text{anc}}, C_{\text{anc}})$ inserts brand-new entities online with **`0.0` anchor drift** in **`0.0215 ms`** (Nyström) or **`0.6019 ms`** (Frozen-Bath Lohe `T = 20`), with **`cos = 0.9998`** global basin uniqueness and **`cos = 0.9977`** vs. full transductive recomputation (`1,627×` speedup). Adapting the same quadrupole tensor causally over sequence prefixes (`0.0e+00` future leakage in FP64/FP32) flips deep recurrent Lohe associative recall (`S = 16` loops) from destructive rank-1 collapse (`6.9%`, `PR = 2.44`) to **`90.8%` Top-1 MQAR** (`PR = 22.65`, `13.2×` lift).
5. **$O(d)$ Symmetry Breaking & Honest Frontier Boundaries (`E7b` & `E7a`, Opus-Audited):** Consistent with our Lean 4 $K!$ discrete domain-automorphism barrier (`K! ≤ |gramAut G|`), zero-anchor unsupervised Gromov–Wasserstein alignment yields null steering (`3.84%` vs. `4.11%`, `-0.27 pp`, CI `[-1.28, +0.69]`, **`H-E7b.2 PASS`**). Just `16` anchors break symmetry (`+5.40 pp`, `p ≤ 0.0002`), and `128` anchors recover `65.0%` of `N = 900` net lift (`+12.88` vs. `+19.82 pp`). Pre-registered `H-E7b.1` (`N64` PASS `p_holm = 0.0004`, `N32` tie `-0.14 pp`) and underpowered conjunctive multi-attribute `E7a` (`n = 23`, `val = 2`) failed / remained `INCONCLUSIVE` and are reported verbatim.

---

## 1. Motivation: Are Neural Embeddings Inventing Geometry or Discovering It?

Independently trained neural networks with distinct architectures, tokenizers, and training objectives develop internal representations that agree up to an orthogonal rotation $R \in O(D)$ (Huh et al., 2024; verified constructively across 7 text embedders at `99.3%` top-1 in our companion study `00_platonic_rotation`, and causally across 5 live 7B–9B LLMs in `E1–E5` at `47.5%` target flip accuracy vs. `2.4%` same-domain null).

Two competing explanations arise:
- **Optimization-Inductive-Bias Hypothesis:** Shared geometry is an artifact of deep neural parameterization and stochastic gradient descent (SGD).
- **Analytical Manifold Discovery Hypothesis:** Shared geometry is an **intrinsic spectral/convex invariant of the relational co-occurrence operator itself**. Backpropagation approximates a pre-existing spherical equilibrium computable analytically without neural networks.

We test the second hypothesis across three strictly verified pillars: (i) **live 5-LLM causal interventions** under pre-registered fail-closed controls and independent Claude Opus pre-run and post-run adversarial audits, (ii) **exact analytical derivations & CPU scaling benchmarks**, and (iii) **machine-checked Lean 4 formal verification** (`project-89/Foundation`, `2,092` nodes, `0 sorry`).

---

## 2. Mathematical Formulation: Nematic Lohe ≡ Higham NCM ≡ 2nd-Order InfoNCE

Given a strictly train-only, symmetric degree-normalized sparse relational coupling matrix $\tilde{K} \in \mathbb{R}^{N \times N}$, we place $N$ unit-norm oscillators $Z = [z_1, \dots, z_N]^\top \in (S^{D-1})^N$ on the hypersphere and maximize the **mean-centered Nematic Lohe free energy**:
$$F(Z) = \frac{1}{2}\operatorname{Tr}(Z^\top \tilde{K} Z) - \frac{\gamma_{\text{nem}}}{4N}\|Z^\top Z\|_F^2 - \frac{\gamma_m}{2}\|\bar{z}\|^2, \qquad \bar{z} = \frac{1}{N}\sum_{i=1}^N z_i, \quad C = \frac{1}{N} Z^\top Z.$$

### 2.1 Convex Nearest-Correlation Equivalence (`CKA = 0.9991`)
Writing the Gram matrix $X = Z Z^\top \succeq 0$ ($\operatorname{diag}(X) = \mathbf{1}$), $\|Z^\top Z\|_F^2 = \|X\|_F^2$. Completing the square yields:
$$F(Z) = -\frac{\gamma_{\text{nem}}}{4N}\left\|X - \frac{N}{\gamma_{\text{nem}}}\tilde{K}\right\|_F^2 - \frac{\gamma_m}{2N^2}\mathbf{1}^\top X \mathbf{1} + \text{const}.$$
Thus the continuous-time spherical flow
$$\dot{z}_i = P_{T_{z_i} S^{D-1}}\!\left(\sum_j \tilde{K}_{ij} z_j - \gamma_{\text{nem}} C z_i - \gamma_m \bar{z}\right)$$
is a **trap-free continuous-time solver for Higham's convex Nearest Low-Rank Correlation Matrix (NCM) problem**, with unique global Gram equilibrium $X^\star$ up to $O(D)$. Step-0 forensics on `E6 v4` verified this empirically to **`CKA = 0.9991`** (`Gram r = 0.9991`; `98.19%` variance inside the top-256 eigenspace of $\tilde{K}$).

### 2.2 Exact Algebraic Identity: Contrastive InfoNCE Uniformity → Nematic Lohe
Contrastive representation learning (Wang & Isola, 2020) balances positive-pair alignment against spherical log-sum-exp uniformity $\log \frac{1}{N^2}\sum_{i,j}\exp(\beta\langle z_i, z_j\rangle)$. Expanding the exponential kernel to second order yields an **exact algebraic identity**:
$$\frac{1}{N^2}\sum_{i=1}^N \sum_{j=1}^N \left(1 + \beta\langle z_i, z_j\rangle + \frac{\beta^2}{2}\langle z_i, z_j\rangle^2\right) = 1 + \beta\|\bar{z}\|^2 + \frac{\beta^2}{2}\|C\|_F^2.$$

- **Order 1** gives exact mean-centering $-\gamma_m \bar{z}$; **Order 2** gives exact Nematic quadrupole repulsion $-\gamma_{\text{nem}} C z_i$.
- **Complexity factorization:** $O(N^2 D)$ pairwise repulsion collapses to $O(N D^2)$ via $C = \frac{1}{N} Z^\top Z$.
- **Empirical verification (`results_analytical_theory_suite.json`):** `|LHS − RHS| ≤ 2.22e-16` across $\beta \in \{0.5, 1, 2, 5\}$; truncation error vs. exact $\mathbb{E}[\exp(\beta\langle z_i, z_j\rangle)]$ is `0.016%` ($\beta = 0.5$), `0.143%` ($\beta = 1$), `1.362%` ($\beta = 2$); Gram correlation vs. 400-epoch SGD InfoNCE is **`r = 0.7760`** (held-out Procrustes `cos = 0.7327`), matching the 5 LLMs' Wang–Isola uniformity (`-3.727` vs. `-3.704`).

---

## 3. Live 5-LLM Confirmatory Verification (`E6 v4`, Opus-Audited)

`E6 v4` built strictly inductive, fail-closed world-graph manifolds (`900` train anchors; `0` val/test vocabulary, IDF, banlist, or bath leakage; symmetric LOO train coordinates; `74` Wikidata answer/proxy properties banned with `0` unlabeled QIDs; NFKD ASCII-folded + gazetteer stem redaction on Wikipedia) and evaluated `1,775` brand-new subject+QID-disjoint CounterFact entities across all **5 flagship 7B–9B LLMs** (`Llama-3.1-8B` L7, `Qwen2.5-7B` L8, `Gemma-2-9B` L12, `Mistral-7B-v0.1` L9, `Falcon3-7B` L6). Independent Claude Opus post-run audit returned `CONDITIONAL PASS` (`0 P0`; all 7 P1 wording/scope items and disk integrity checks closed).

### Primary Confirmatory Results (`438` Unanimous 5/5 Fresh Pairs, `2,190` Causal Interventions)

| Arm / Contrast | Pooled Causal Acc | Same-Domain Null (b) | Paired Lift (95% CI) | Holm-Adjusted `p` |
|---|---:|---:|---:|---:|
| **`PRIMARY` (`Z_L3_fc_lohe_g20`, val-selected)** | **24.61%** | 2.92% | **`+21.69 pp`** `[+18.49, +25.07]` | **`0.0002`** (`5/5` LLMs `p < 10^{-20}`) |
| `PRIMARY − Z_CTRL_name_g10` (onomastic control) | 24.61% vs. 13.84% | — | **`+10.78 pp`** `[+7.58, +14.06]` | **`0.0014`** |
| `PRIMARY − Z_CTRL_coarse_9d` (domain + type) | 24.61% vs. 11.05% | — | **`+13.56 pp`** `[+10.41, +16.76]` | **`0.0014`** |
| `PRIMARY − Z_CTRL_quant_g20` (k-means class quant.) | 24.61% vs. 24.84% | — | `-0.23 pp` `[-2.42, +1.96]` | `0.8281` *(tie → answer-class scope)* |
| `PRIMARY − Null (c)` (same-obj peer, `n=384`) | 27.76% vs. 24.64% | — | `+3.13 pp` `[-0.68, +6.98]` | `0.2108` *(NS → answer-class scope)* |
| `Z_L3_fc_nystrom_t05` (closed-form spectral) | 21.69% | 2.51% | `+19.18 pp` `[+16.30, +22.28]` | `0.0002` |
| `Z_L4_fc_wd_lohe_g10` (ZERO TEXT, WD-only, expl.) | 15.57% | 5.02% | `+10.55 pp` `[+7.72, +13.47]` | `0.0002` |
| `L0_unred_lohe_g10` (unredacted upper bound) | 49.27% | 1.23% | `+48.04 pp` `[+44.38, +51.78]` | `0.0002` |
| `Z_NULL_haar_random` (matched-dim random sphere) | 3.65% | 4.29% | `-0.64 pp` `[-1.87, +0.64]` | NS |

- **Matched-$\gamma$ check ($\gamma = 10$):** `Z_L3_fc_lohe_g10` (`24.75%`) beats `Z_name_g10` (`13.84%`, `+10.91 pp`, `p = 0.0002`).
- **Out-of-domain (`LORFO`) & Cross-type (`LOTO`):** `LORFO` = `6.16%` vs. `1.23%` (`+4.93 pp`, `p_holm = 0.0014`); `LOTO` = `+1.51 pp` (`p_holm = 0.0264`).
- **Dark Memory (`DM`, `n=449`) vs. Unknown (`U`, `n=1,000`):** `PRIMARY` reaches `29.62%` on `DM` vs. `17.37%` Haar (`+12.25 pp`, `p_holm = 7.50e-7`) and `2.60%` on `U` vs. `0.00%` Haar (`4.7×` net amplification).
- **Mandatory Scope Disclosures:** (1) "Zero-NN" applies strictly to $Z_{\text{math}}$; each Procrustes rotation $R_m : Z_{\text{math}} \to H_m$ uses `900` train hidden states from recipient LLM $m$; (2) causal steering is **answer-class-level**, not entity-unique beyond quantization; (3) `438` 5/5 pairs span 3 domains (`D2_countries: 208`, `D4_languages: 203`, `D3_cities: 27`); (4) residual literal object-word rate in redacted Wikipedia is `8.96%` (`0.0%` on Wikidata).

---

## 4. Universal Spectral-Thermodynamic Pareto Collapse Across 5 Real LLMs

Sweeping three distinct zero-NN physics families on the exact same fail-closed `E6 v4` graph (`results_boltzmann_nematic_pareto.json`, evaluated strictly out-of-sample on `629` held-out entities across all 5 LLMs) reveals that **Fenichel Nyström**, **2nd-Order Nematic Lohe**, and **Full-Order Boltzmann-Lohe** collapse onto one universal 1-D frontier indexed by effective rank (`PR`):

| Zero-NN Solver Family | Solve Time | Train `PR` | Uniformity (`t=2`) | 5-LLM Cos | 5-LLM Top-1 | 5-LLM Top-10 | 5-LLM MRR |
|---|---:|---:|---:|---:|---:|---:|---:|
| `nystrom_t=0.25` (closed-form) | **0.42 s** | 199.2 | -3.937 | 0.2029 | **17.3%** | 58.9% | **0.3057** |
| `nystrom_t=0.50` (closed-form) | **0.30 s** | 146.6 | -3.903 | 0.2419 | 17.0% | 59.3% | 0.3042 |
| `nystrom_t=1.00` (closed-form) | 0.40 s | 57.3 | -3.736 | 0.2999 | 13.5% | 54.3% | 0.2634 |
| `nematic_lohe_g=4` (2nd-order) | 4.30 s | 16.0 | -3.051 | 0.3203 | 6.1% | 34.9% | 0.1531 |
| `nematic_lohe_g=20` (2nd-order) | 4.45 s | 73.9 | **-3.727** | 0.2881 | 13.7% | 57.0% | 0.2708 |
| **`nematic_lohe_g=40` (2nd-order)** | 4.21 s | 134.7 | -3.856 | 0.2594 | 16.2% | **59.9%** | 0.2979 |
| `boltzmann_lohe_b3_l1` (full exp) | 7.65 s | 14.3 | -3.193 | **0.3247** | 6.8% | 38.4% | 0.1688 |
| `boltzmann_lohe_b5_l2` (full exp) | 6.74 s | 68.3 | -3.829 | 0.2800 | 15.2% | 56.3% | 0.2810 |
| *Reference: LLM-to-LLM (20 pairs)* | *N/A* | *102.3* | *-3.704* | *0.4830* | *71.5%* | *94.8%* | *0.7990* |

Expensive $O(N^2)$ full-order Boltzmann/InfoNCE repulsion offers **zero Pareto advantage** over its $O(N D^2)$ 2nd-order Nematic Lohe factorization (`59.9%` vs. `56.3%`) or closed-form Nyström (`59.3%` in `0.30 s`).

---

## 5. Sub-Millisecond Online Insertion & Strictly Causal Anti-Collapse Physics

### 5.1 Zero-Retraining Online Entity Insertion (`results_online_insertion_bench.json`)
Freezing the anchor bath $(Z_{\text{anc}}, C_{\text{anc}}, m_{\text{anc}})$ inserts brand-new entities online with **`0.0` anchor drift**:
- **Closed-form Nyström:** **`0.0215 ms`** per entity (`900` anchors, `1,775` unseen world entities).
- **Frozen-Bath Nematic Lohe (`T = 20`):** **`0.6019 ms`** per entity, **`cos = 0.999834`** global basin uniqueness (random init vs. warm-start, `min = 0.9648`), and **`cos = 0.9977`** against full transductive recomputation (**`1,626.6×` speedup**).

### 5.2 Strictly Causal Prefix Nematic Repulsion (`results_causal_prefix_nematic_bench.json`)
Replacing global $C$ with strictly causal prefix covariance $C_{\le t} = \frac{1}{t}\sum_{\tau=1}^t z_\tau z_\tau^\top$ and applying $G_t = G_{t,\text{att}} - \gamma_{\text{nem}} C_{\le t} z_t$:
- **Exact Causality:** Perturbing any future token $\tau > t$ yields **`0.0e+00`** leakage at all $\le t$ in FP64 and FP32 (uniform & EMA `0.9`).
- **Anti-Collapse Depth Scaling (`S = 0 → 32`):** Purely attractive Lohe ($\gamma = 0$) collapses to `PR = 1.62` (`offdiag_cos = +0.9866`); $\gamma = 4.0$ stabilizes at `PR = 21.93`, $\gamma = 8.0$ at `29.45`.
- **Zero-NN Directed-Shift Causal MQAR (`m = 16`, depth `S = 16`):** Flips destructive collapse ($\gamma = 0$: `15.6% @S4 → 6.9% @S16`, `PR = 2.44`) to constructive deepening ($\gamma = 8$: `43.3% → 90.8%`, `PR = 22.65`, **`13.2×` lift** with zero learned weights).

---

## 6. Symmetry-Breaking Minimal-Anchor Curve (`E7b`) & Multi-Attribute Scoping (`E7a`)

Executed live across all 5 flagship 7B–9B LLMs in `E7 v1.1.1` (Opus Post-Run Verified `CONDITIONAL PASS → ALL 11 P1s Closed`; `cos_bs1 = 1.000000` on 5/5 LLMs):
- **`E7b` (`H-E7b.2 PASS`, `H-E7b.1 FAIL`):** On the `438` `E6 v4` fresh pairs (`2,190` obs, 3 nested draws), zero-anchor unsupervised Gromov–Wasserstein (`N0_gw_zero`) scored **`3.84%` vs. `4.11%`** (`-0.27 pp`, CI `[-1.28, +0.69]`, upper bound `+0.69% << 5.0%` → **`H-E7b.2 PASS`**, empirically confirming the $K!$ discrete domain-automorphism barrier). Just **`16` anchors** (`1.8%` of train) broke symmetry (`+5.40 pp` net, `p ≤ 0.0002`), and **`128` anchors** recovered `65.0%` of the `N = 900` net lift (`+12.88` vs. `+19.82 pp`). `csls_icp` significantly beat `raw_Dmatched` on 5/5 LLMs at `N = 64` (`+1.20 pp`, `p_holm = 0.0004`, PASS) and exploratory `N = 16` (`+2.13 pp`) / `N = 128` (`+0.82 pp`), but tied at `N = 32` (`-0.14 pp`), causing the conjunctive `{N32, N64}` gate `H-E7b.1` to fail.
- **`E7a` (`FAIL / INCONCLUSIVE`):** Underpowered (`n = 23 < 30`, `val = 2`): conjunctive `P27 ∧ P106` scored `0.87%` (below Haar `1.74%`, vs. `ORACLE = 35.65%`), with mixed marginal diagnostics (`P106 vs PN1 = +23.08 pp`, `p = 0.0006`; `P27 vs PN1 = -12.31 pp`, `p = 0.0486`). Multi-attribute composition remains open pending a properly powered cohort (`n ≥ 100`, `val ≥ 30`).

---

## 7. Machine-Checked Formal Verification in Lean 4 (`project-89/Foundation`)

Every core analytical identity above is machine-checked in Lean 4 (`0 sorry`, `#print axioms ⊆ [propext, Classical.choice, Quot.sound]`, independently audited to **Unconditional PASS** by Claude Opus):
- **Core 10-Module Unified Chain (`feat/manifold-unification-lean @ 39543df4d`):** `10/10` Unconditional Opus PASS, `2,066` `GenViews`-verified nodes (`PlatonicProcrustes.lean`, `CouplingLaplacianPlatonic.lean`, `UniversalCouplingManifold.lean`, curvature, Gram rigidity, fiber-bundle routing).
- **Frontier Module 11 (`feat/manifold-unification-e7-theorems @ 5bb63c875`, `ZeroNNFrontierTheorems.lean`, `2,223` lines, 3-Round Unconditional Opus PASS `0 P0 / 0 P1`):** `26` theorems (`2,092` total `GenViews`-verified nodes; `8,921`-job `lake build Foundation` with 0 errors/warnings):
  1. `infonce_second_order_eq_mean_plus_nematic`, traceless $Q$-tensor Pythagorean decomposition, `1/D ≤ ‖C‖_F²` isotropy bound, `N = 2D` antipodal witness, exact `HasDerivAt` of Nematic Lohe repulsion (`7` nodes).
  2. Unconditional non-singular frozen-bath retraction (`‖z + η v‖² = 1 + η²‖v‖² ≥ 1`), sharp ascent threshold, `T`-step zero anchor drift, Nyström operator Lipschitz bound (`9` nodes).
  3. `gwQuadraticLoss G σ = 0 ↔ σ ∈ gramAut G`, injective `Perm(Fin K) ↪ gramAut G` (`K! ≤ |gramAut G|`, with explicit tight Euclidean witness), and sharp `K − 1` symmetry-breaking theorem (`5` nodes).
  4. Cross-modal orthogonal composition `R_AB = R_A R_Bᵀ ∈ O(D)`, Procrustes triangle transfer bound, and exact Grassmann chordal identity `‖P_A − P_B‖_F² = 2(r − ‖Q_Aᵀ Q_B‖_F²)` (`5` nodes).

---

## 8. Limitations, Honest Boundaries & Companion Work

1. **Answer-Class vs. Instance Resolution:** `E6 v4` proves causal steering of *answer-class relational geometry*, not entity-unique steering beyond class quantization.
2. **Minimal Grounding Anchors Required:** Because the universal geometry is $O(D)$-invariant (and $S_K$-invariant across symmetric domain blocks), fixing the coordinate orientation $R_m$ requires minimal anchors (`N_anc = 16–128`).
3. **Companion Papers in `project-89/platonic-manifolds`:**
   - `00_platonic_rotation/` — Constructive orthogonal rotations across 7 text embedders (`99.3%` Gemini ↔ OpenAI).
   - `02_3d_molecular_resonance/` — Cross-modal 2D molecular graphs (`E7c` live 5-LLM steering) and clean-room $E(3)$-invariant 3D electron-density/electrostatic spectra (`R3D v0+`) aligned to pharmacology and language models.

---

## 9. Reproducibility

Run the standalone 2-second CPU verification of all analytical theorems & frozen benchmark tables via:
```bash
python reproduce.py
```
Installable library (`zero_nn`): `pip install -e .` from `project-89/platonic-manifolds` (pure NumPy + SciPy).
