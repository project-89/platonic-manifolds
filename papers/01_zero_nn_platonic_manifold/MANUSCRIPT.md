---
doc_id: paper-zero-nn-platonic-manifold-001
version: 2.1.0
last_updated: 2026-11-29
status: arxiv_grade_preprint_v2_1_focused
author: Michael Sharpe
affiliation: Project 89 / Green Loom Association
canonical_repo: project-89/platonic-manifolds
lean_foundation_ref: project-89/Foundation (main @ 1a48860a9, 2,407 unified Rung-0/Foundation nodes, 0 sorry)
---

# The Analytical Shape of Shared Representations: Coupled-Oscillator Physics, Spectral Unification, and Zero-NN Steering of Five Pretrained Language Models

> **Thesis & Scope Disclosures:** Independently pretrained large language models (LLMs) converge onto a shared relational subspace (up to orthogonal rotation) because pretraining approximates a **pre-existing spherical equilibrium of the underlying relational co-occurrence operator**, computable on a CPU in seconds with zero neural networks in manifold construction.
> 1. *"Zero-NN" applies strictly to $Z_{\text{math}}$ construction.* Each alignment map $R_m : Z_{\text{math}} \to H_m$ is a closed-form orthogonal Procrustes rotation fit on recipient LLM $m$'s hidden states for `900` (`E6 v4`), `216` (`E7a`), or $N_{\text{anc}}$ (`E7b`) train prompts.
> 2. *Steering is strictly answer-class-level*, not entity-unique beyond quantization (`E6 v4` ties k-means quantization and same-object peers).
> 3. *Audit discipline:* Pre-registered live 5-LLM tracks (`E6 v4`, `E7a–b`) were reviewed by AI-assisted Claude Opus model-audit records (model audits, not independent human peer review; empirical results remain `PRELIMINARY / EXPLORATORY`) (`E6 v4`: reported `CONDITIONAL PASS — 0 P0, 7 P1 edits closed`, session lacked filesystem tools so SHA-256 locks and inter-query isolation were author-verified in upstream record `FINDINGS_E6_v4.md` §2, Opus audit in `../../audits/OPUS_ADVERSARIAL_VERIFICATION_E6_v4_2026-11-27.md`; `E7a–b`: reported `CONDITIONAL PASS — 0 P0, 11 P1s closed`, verified directly on raw records). The five-family val-selected 5-LLM Pareto benchmark (§4.2, `results_pareto_burg_resolvent_5llm.json`) is an exploratory CPU suite with a Claude Fable 5.2 AI model-audit record (Round-2 reported `CONDITIONAL PASS — 0 P0, 0 P1, 13 P2`, prose conditions closed; not human peer review); earlier exploratory sweeps (§2.3, §4.1) are checked directly against pinned JSONs in `reproduce.py`. Section 6 is explicitly fenced as **`HYPOTHESIS / INTERPRETIVE DISCUSSION`**.

---

## Abstract

Independently pretrained language models with distinct architectures, tokenizers, and corpora converge onto internal representation spaces agreeing up to a rigid orthogonal rotation $R \in O(D)$. Does this reflect an inductive bias of neural optimization, or an intrinsic equilibrium invariant of relational co-occurrence operators? Combining coupled-oscillator statistical mechanics, exact spectral duality, live residual-stream interventions across five flagship 7B–9B LLMs (`Llama-3.1-8B`, `Qwen2.5-7B`, `Gemma-2-9B`, `Mistral-7B-v0.1`, `Falcon3-7B-Base`), and machine-checked Lean 4 proofs (`project-89/Foundation`, `main @ 1a48860a9`, `2,407` unified nodes, `0 sorry`), we establish five findings:

1. **Coupled-Oscillator Physics $\equiv$ 2nd-Order InfoNCE $\equiv$ Burer–Monteiro NCM (`ZeroNNFrontierTheorems.lean`, 26 thms):** Grounded in hyperspherical/`SU(2)` Lohe oscillators, the second-order Taylor/moment expansion of spherical InfoNCE uniformity equals $1 + \beta\|\bar{z}\|^2 + \frac{\beta^2}{2}\|C\|_F^2$ (`|err| ≤ 2.22e-16`), factoring $O(N^2 D)$ repulsion into $O(N D^2)$ Nematic quadrupole repulsion. On our world graph it reaches Higham's Nearest Correlation Matrix optimum (`CKA = 0.9991`), correlates at `Gram r = 0.7760` with SGD InfoNCE, and at $\gamma = 20$ matches the five LLMs' Wang–Isola uniformity (`-3.7269` vs. `-3.7039`).
2. **Spectral Lohe–Nyström–Fiedler Unification & Full-Rank Cures (`SpectralLoheNystromDuality.lean`, 38 thms):** On the spectrahedron, Nematic Lohe solves exact water-filling $\sigma_m^*(\gamma) = \frac{N}{\gamma}(\lambda_m - \tau)_+$ with Fiedler collapse threshold $\gamma_{\text{crit}}(1) = \mu_F$ and exact Diffusion Nyström ($t = 1/2$) coincidence at $\gamma_{\text{Nys}} = \mathrm{Tr}(K_+)$. We prove two strictly full-rank cures—**Graph Heat Kernel** $\exp(-\beta\mathcal{L})$ and **Burg Log-Det / Laplacian Resolvent** $\alpha((\tau - d)I + \mathcal{L})^{-1}$—plus **Jordan–Wielandt directed product-sphere duality** ($S^{d/2-1} \times S^{d/2-1}$).
3. **Five-LLM Pareto Plateau & Isotropy–SNR Trade-Off (`IsotropySNRTradeoffLaws.lean`, 5 thms):** All five analytical families plus an unfused $S^{127}\times S^{127}$ product sphere (`68.51%`) converge onto a **`66.55%–68.61%`** `test_388` Top-10 plateau (`58.54%–60.10%` comb-629). Unregularized whitening (`nystrom_t=0.0`, `PR = 218.49`) crashes combined Top-10 to **`50.33%`**, whereas Tikhonov-regularized whitening (`η = 0.05`) avoids collapse (`58.70%` comb / `65.88%` test)—explained in a two-zone spiked model by Module 21.
4. **Live 5-LLM Causal Steering (`E6 v4`, Opus AI model-audit record; not human peer review):** On `1,775` disjoint CounterFact entities (`438` 5/5 pairs; `2,190` interventions at `21%–29%` depth), fail-closed Nematic Lohe steers factual recall across **5/5 LLMs** at **`24.61%`** vs. **`2.92%`** Null (b) (**`+21.69 pp`**, CI `[+18.49, +25.07]`, raw `p ≤ 0.0002`, `5/5` McNemar `p < 10^{-20}`), alongside closed-form Nyström (`21.69%`), beating onomastic (`13.84%`, `p_holm = 0.0014`) and coarse 9-D (`11.05%`, `p_holm = 0.0014`) controls while tying k-means quantization (`24.84%`, `p_holm = 0.8281`).
5. **$O(d)$/$S_K$ Symmetry Breaking (`E7b`) & Honest Null (`E7a`):** Consistent with our Lean 4 $K!$ barrier (`K! ≤ |gramAut G|`), zero-anchor Gromov–Wasserstein yields null steering (`3.84%` vs. `4.11%`, `-0.27 pp`, **`H-E7b.2 PASS`**); `16–128` anchors break symmetry (`65.0%` of `N = 900` net lift at `N = 128`), while `H-E7b.1` failed on an `N = 32` tie (`-0.14 pp`) and underpowered conjunctive `E7a` (`n = 23`) returned `FAIL / INCONCLUSIVE` (`0.87%` vs. Haar `1.74%`).

---

## 1. Motivation: Analytical Manifold Discovery vs. Optimization Inductive Bias

Independently pretrained neural models with different architectures, parameter scales, tokenizers, and training objectives develop internal representations agreeing up to a rigid orthogonal rotation $R \in O(D)$ (Huh et al., 2024). Companion study `00_platonic_rotation` verified this constructively across text embedders (`99.3%` top-1 Gemini $\leftrightarrow$ OpenAI on `2,000` texts across `10` domains), motivating direct causal tests inside live 7B–9B language models (`E6 v4`, `E7a–b`, CounterFact; Meng et al., 2022).

Two competing explanations follow:
- **Optimization-Inductive-Bias Hypothesis:** Shared geometry is an artifact of deep neural parameterization, attention circuits, and stochastic gradient descent (SGD).
- **Analytical Manifold Discovery Hypothesis:** Shared geometry is a **pre-existing spectral/convex equilibrium invariant of the relational co-occurrence operator itself**. Neural pretraining numerically approximates a canonical spherical manifold discoverable analytically on a CPU via coupled-oscillator and spectral physics—with zero neural networks in manifold construction.

We test the second hypothesis across coupled-oscillator derivations (§2), machine-checked spectral unification (§3), five-LLM Pareto sweeps (§4), live residual-stream causal interventions and symmetry-breaking curves (§5), an explicitly fenced mechanistic interpretation of transformer geometry (§6), and a `2,407`-node Lean 4 formal spine (§7), reporting every falsified hypothesis verbatim (§8).

---

## 2. Coupled-Oscillator Physics $\equiv$ Contrastive InfoNCE $\equiv$ Burer–Monteiro NCM

### 2.1 Hyperspherical Lohe Oscillators and the `SU(2)` Coherence Spine
Given a strictly train-only, symmetric, degree-normalized sparse relational coupling matrix $\tilde{K} \in \mathbb{R}^{N \times N}$, place $N$ unit-norm oscillators $Z = [z_1, \dots, z_N]^\top \in (S^{D-1})^N$ on the hypersphere. Attractive coupling alone synchronizes oscillators to rank-1 consensus; adding mean-centering and nematic quadrupole repulsion stabilizes a high-rank equilibrium maximizing the **mean-centered Nematic Lohe free energy** (matching `zero_nn/nematic_lohe.py` lines 101–112):
$$F(Z) = \frac{1}{2}\operatorname{Tr}(Z^\top \tilde{K} Z) - \frac{\gamma_{\text{nem}}}{4N}\|Z^\top Z\|_F^2 - \frac{\gamma_m N}{2}\|\bar{z}\|^2, \qquad \bar{z} = \frac{1}{N}\sum_{i=1}^N z_i, \quad C = \frac{1}{N} Z^\top Z.$$

Projecting the Euclidean gradient $\nabla_{z_i} F(Z) = \sum_{j=1}^N \tilde{K}_{ij} z_j - \gamma_{\text{nem}} C z_i - \gamma_m \bar{z}$ onto $T_{z_i} S^{D-1}$ yields the continuous-time spherical Lohe flow (Lohe, 2009):
$$\dot{z}_i = \Pi_{T_{z_i} S^{D-1}}\!\left(\sum_{j=1}^N \tilde{K}_{ij} z_j - \gamma_{\text{nem}} C z_i - \gamma_m \bar{z}\right).$$
In `SpectralLoheNystromDuality.lean`, two `.rooted` theorems (`nematicLoheEnergy_su2Energy_bridge`, `nematicLohe_quat_descent_eq_loheRHS_sub_nematic`) ground $F(Z)$ and its spherical flow directly in the quaternionic `SU(2)` oscillator substrate (`SpineSU2.su2Energy`, `SpineSU2.su2Flow`, `BridgeLohe.loheRHS`) at $D = 4$ ($S^3 \cong \mathrm{SU}(2)$), generalizing seamlessly to $S^{D-1}$ in $O(N D^2)$ per step.

### 2.2 Burer–Monteiro Nearest-Correlation Factorization (`CKA = 0.9991`)
Writing the Gram matrix $X = Z Z^\top \succeq 0$ ($\operatorname{diag}(X) = \mathbf{1}$), the identities $\|Z^\top Z\|_F^2 = \|X\|_F^2$ and $N\|\bar{z}\|^2 = \frac{1}{N}\mathbf{1}^\top X \mathbf{1}$ complete the square:
$$F(Z) = -\frac{\gamma_{\text{nem}}}{4N}\left\|X - \frac{N}{\gamma_{\text{nem}}}\tilde{K}\right\|_F^2 - \frac{\gamma_m}{2N}\mathbf{1}^\top X \mathbf{1} + \text{const}.$$
Over the full elliptope $\{X \succeq 0 : \operatorname{diag}(X) = \mathbf{1}\}$, Higham's Nearest Correlation Matrix (NCM) problem (Higham, 2002) is globally convex with unique Gram optimum $X^\star$. Factorizing $X = Z Z^\top$ at rank $D$ is its **Burer–Monteiro spherical factorization** (Burer & Monteiro, 2003; a non-convex rank-$D$ factorization in $Z$ of a convex elliptope problem; see Boumal et al., 2016, for smooth low-rank landscape analysis). Step-0 forensics on our `E6 v4` world graph verified empirically that Nematic Lohe reaches Higham's convex NCM optimum to **`CKA = 0.9991`** (`Gram r = 0.9991`, `CKA vs. water-filling = 0.9602`, `98.19%` variance inside the top-256 eigenspace of $\tilde{K}$).

### 2.3 Exact Algebraic Bridge: Contrastive InfoNCE Uniformity $\to$ Nematic Lohe
Contrastive objectives (Wang & Isola, 2020) balance positive alignment against spherical log-sum-exp uniformity $\log\frac{1}{N^2}\sum_{i,j}\exp(\beta\langle z_i, z_j\rangle)$. Truncating the exponential Taylor/moment expansion to second order yields an **exact algebraic identity** (`infonce_second_order_eq_mean_plus_nematic`):
$$\frac{1}{N^2}\sum_{i=1}^N \sum_{j=1}^N \left(1 + \beta\langle z_i, z_j\rangle + \frac{\beta^2}{2}\langle z_i, z_j\rangle^2\right) = 1 + \beta\|\bar{z}\|^2 + \frac{\beta^2}{2}\|C\|_F^2.$$
Order 1 gives exact mean-centering $-\gamma_m \bar{z}$; Order 2 gives exact Nematic quadrupole repulsion $-\gamma_{\text{nem}} C z_i$, collapsing $O(N^2 D)$ pairwise repulsion into $O(N D^2)$. Direct verification via `zero_nn.verify_infonce_nematic_identity` (`reproduce.py`, `N = 256, D = 64`, seed `42`) confirms `|LHS − RHS| ≤ 2.22e-16` across $\beta \in \{0.5, 1, 2, 5\}$, with truncation relative error vs. exact $\mathbb{E}[\exp(\beta\langle z_i, z_j\rangle)]$ of **`0.009%`** ($\beta = 0.5$), **`0.087%`** ($\beta = 1$), and **`0.927%`** ($\beta = 2$), diverging to **`29.460%`** at $\beta = 5$ where higher-order moments dominate. On the `900`-entity world graph (`results_analytical_theory_suite.json`), 2nd-order Nematic Lohe (`3.467 s` CPU) correlates at **`Gram r = 0.7760`** with 400-epoch SGD InfoNCE (`6.606 s`, held-out Procrustes `cos = 0.7327`), matches the five real LLMs' Wang–Isola uniformity specifically at $\gamma = 20$ (**`-3.7269`** vs. **`-3.7039`**; auto-$\gamma = 45.4$ gives `-3.8695`, Nyström $t=0.5$ gives `-3.9027`; `real_5_llms_mean_pr = 102.25` full-dim, `72.35` in `D_proj = 192`), and correlates at `Gram r = 0.9261` with Fenichel Nyström (`0.214 s`).

---

## 3. Spectral Lohe–Nyström–Fiedler Unification & Strictly Full-Rank Cures

Why did fixed-$\gamma$ Nematic Lohe ($\gamma = 10$) consistently hit a low effective-rank ceiling (`PR = 38.49 / 256` on our world graph) and trail Fenichel Nyström? We resolve this completely in `Foundation/Rung0_Substrate/SpectralLoheNystromDuality.lean` (`38` Lean 4 theorems, `2 .rooted + 36 .mathematics`, `0 sorry`, 2-round Claude Fable 5.2 AI model-audit record `0 P0, 0 P1`; not human peer review).

### 3.1 Spectral Water-Filling, Fiedler Collapse, and Nyström ($t = 1/2$) Coincidence
Relaxing $\{G \succeq 0 : G_{ii} = 1\}$ to the trace-matched spectrahedron $\{G \succeq 0 : \mathrm{Tr}(G) = N\}$, minimizing
$$E_{\text{Lohe}}(G; \gamma) = -\frac{1}{2}\operatorname{Tr}(K G) + \frac{\gamma}{4N}\|G\|_F^2, \qquad K = dI - \mathcal{L}$$
admits a unique closed-form global minimizer sharing the eigenbasis of $K$ (`spectral_waterfilling_global_minimizer`):

1. **Exact Water-Filling Spectrum:** For eigenvalues $\lambda_0 \ge \lambda_1 \ge \dots \ge \lambda_{N-1}$ of $K$, the unique optimal eigenvalues of $G^*(\gamma)$ are
   $$\sigma_m^*(\gamma) = \frac{N}{\gamma}\bigl(\lambda_m - \tau(\gamma)\bigr)_+, \qquad \sum_{m=0}^{N-1} \sigma_m^*(\gamma) = N,$$
   with unique Lagrange threshold $\tau(\gamma)$ (`spectral_waterfilling_threshold_exists_unique`).
2. **Mode Activation & Exact Fiedler Bifurcation (`waterfilling_mode_activation_iff`, `fiedler_bifurcation_threshold_and_rank1_collapse`):** Mode $k$ activates ($\sigma_k^*(\gamma) > 0$) iff $\gamma > \gamma_{\text{crit}}(k) := \sum_{m < k} (\lambda_m - \lambda_k)$. In particular, **$\gamma_{\text{crit}}(1) = \lambda_0 - \lambda_1 = \mu_F$ (the Fiedler gap)**: for $0 < \gamma \le \mu_F$, Nematic Lohe collapses strictly to **rank-1 consensus** ($\mathrm{PR}(G^*) = 1$), and for $\gamma \le \gamma_{\text{crit}}(k)$, $\mathrm{PR}(G^*) \le k$ for any ambient dimension $D \ge k$ (`nematicLohe_rank_saturation_ceiling`).
3. **Exact Coincidence with Positive-Spectral Diffusion Nyström ($t = 1/2$):** At the trace-matched coupling $\gamma_{\text{Nys}} := \operatorname{Tr}(K_+) = \sum_{\lambda_m > 0} \lambda_m$, the threshold hits $\tau = 0$ and Nematic Lohe coincides **identically** with positive-spectral Diffusion Nyström ($t = 1/2$, `nematicLohe_eq_diffusionNystrom_half_at_trace_gamma`):
   $$G_{\text{Lohe}}^*(\gamma_{\text{Nys}}) = \frac{N}{\operatorname{Tr}(K_+)} K_+.$$
   On our `900`-entity world graph (`results_pareto_burg_resolvent_5llm.json`), `zero_nn.water_filling_diagnostics` drops the trivial stationary mode $\lambda_0 = 1$ for mean-centered embeddings (retaining $\lambda_0$ for $\mu_F = \lambda_0 - \lambda_1 = 0.12028$), giving non-trivial-spectrum $\gamma_{\text{Nys}} = 45.39$ (top-256 partial trace `44.25`, `~335` positive modes; `46.39` / `336` including $\lambda_0$). Fixed $\gamma = 10 \ll 45.39$ yields predicted `WF_PR(10) = 32.59` (active rank `64`) vs. empirical `PR = 38.49`, whereas trace-matched $\gamma = 45.39$ lifts empirical `PR` to **`146.28`**, matching `nystrom_t=0.5` (`146.56`) to `0.2%`. *(Formal scope: spectrahedron $\{G \succeq 0 : \mathrm{Tr}(G) = N\}$ vs. unit-diagonal elliptope $\{G \succeq 0 : G_{ii} = 1\}$; empirical $S^{D-1}$ row projection tracks analytical `WF_PR` closely without literal equality on irregular graphs.)*

### 3.2 Schatten-$p$ Generalization and Two Strictly Full-Rank Analytical Cures
Replacing $\|G\|_F^2$ with general spectral barriers yields a sharp taxonomy (`SpectralLoheNystromDuality.lean`, Family 3):
- **Schatten-$p$ Generalization (NOT Full-Rank):** Using $\|G\|_{S_p}^p$ with $p = 1 + \frac{1}{2t}$ recovers arbitrary-$t$ positive-spectral Diffusion Nyström $G^* \propto K_+^{2t}$ (`schatten_p_lohe_eq_diffusionNystrom_t`), **while retaining a hard water-filling cutoff** on $\lambda_m \le \tau$.
- **Full-Rank Cure 1 — Von Neumann Entropic Lohe $\Longleftrightarrow$ Graph Heat Kernel:** Replacing quadratic repulsion with Von Neumann entropy $\frac{1}{2\beta}\operatorname{Tr}(G\log G)$ gives the strictly positive-definite **Graph Heat Kernel** (`entropicLohe_eq_graphHeatKernel_full_rank`):
  $$G_{\text{VN}}^*(\beta) = \frac{N}{\operatorname{Tr}(\exp(\beta K))}\,\exp(\beta K) = \frac{N}{\operatorname{Tr}(\exp(-\beta\mathcal{L}))}\,\exp(-\beta\mathcal{L}) \succ 0 \qquad \forall \beta > 0.$$
- **Full-Rank Cure 2 — Burg Log-Det Lohe $\Longleftrightarrow$ Graph Laplacian Resolvent:** Replacing quadratic repulsion with $-\frac{\alpha}{2}\log\det G$ yields the **exact Graph Laplacian Resolvent** (`burgLogDetLohe_eq_laplacianResolvent_full_rank`):
  $$G_{\text{Burg}}^*(\alpha) = \alpha(\tau I - K)^{-1} = \alpha\bigl((\tau - d)I + \mathcal{L}\bigr)^{-1} \succ 0 \qquad \forall \alpha > 0,$$
  with unique pole-safe shift $\tau > \lambda_{\max}(K)$ (`burg_resolvent_threshold_exists_unique`). Sitewise on $(S^{D-1})^N$, $-\frac{\alpha}{2}\log\det C$ yields purely local zero-`eigh` repulsion $+\frac{\alpha}{N} C^{-1} z_i$ (or $+\alpha C^{-1} z_i$ for $-\frac{\alpha N}{2}\log\det C$, matching $G$ identically at $D = N$ via $\det G = N^N \det C$, `burg_logDet_sitewise_directional_deriv`). In $D < N$ embeddings, `solve_burg_logdet_lohe` uses ridge $(C + \varepsilon I_D)^{-1}$ ($\varepsilon = 0.2/D$); because finite $\varepsilon$ caps the barrier, moderate $\alpha \in [1, 3]$ stays high-rank while small $\alpha \le 0.5$ can contract (§4).

### 3.3 Directed Bipartite Jordan–Wielandt Product-Sphere Duality
For asymmetric directed couplings $M \in \mathbb{R}^{N \times N}$, the **Jordan–Wielandt Hermitian dilation** $\mathcal{H}(M) = \begin{pmatrix} 0 & M \\ M^\top & 0 \end{pmatrix}$ maps singular triplets $(u_k, v_k, \sigma_k)$ bijectively onto symmetric eigenpairs $\pm\sigma_k$ (`jordanWielandt_eigenpair_iff_svd`). Embedding incoming and outgoing fibers onto the orthogonal **product sphere** $e_i = \frac{1}{\sqrt{2}}(z_{L,i} \oplus z_{R,i}) \in S^{d/2-1} \times S^{d/2-1}$ obeys the exact harmonic-mean PR lower bound (`bipartite_productSphere_frobSq_identity`):
$$\frac{2}{\mathrm{PR}(z_L)^{-1} + \mathrm{PR}(z_R)^{-1}} \;\le\; \mathrm{PR}(e), \qquad \text{with equality iff } G(z_L) = G(z_R).$$

---

## 4. Five-LLM Pareto Convergence & The Isotropy–SNR Trade-Off

We evaluate all five analytical geometry families against the five real 7B–9B LLMs on the fail-closed `E6 v4` world graph (`n_tr = 900`, `val = 241`, `test = 388`, `combined = 629`, $D = 256$, $D_{\text{proj}} = 192$; Figure 1). Every solver passes `inductive_isolation_gate.all_5_families_pass` (`0.0` train and inter-query drift).

![Figure 1: Continuous 5-LLM Pareto Convergence and Five-Family Val-Selected test-388 Plateau](figures/fig1_pareto_spectral_unification.png)

### 4.1 Three-Family Continuous Pareto Sweep (`results_boltzmann_nematic_pareto.json`)
Sweeping closed-form **Fenichel Nyström** ($t$), **2nd-Order Nematic Lohe** ($\gamma$), and **Full-Order Boltzmann-Lohe** ($\beta, \lambda$, tested up to `PR = 68.28`) traces closely overlapping PR–accuracy trajectories (Figure 1A). Within the tested grid, $O(N^2)$ exponential repulsion (`boltzmann_lohe_b5_l2`: `56.28%` comb-629 Top-10 in `6.738 s`) showed no Pareto gain over $O(N D^2)$ 2nd-order Nematic Lohe (`nematic_lohe_g=40`: **`59.94%`** in `4.209 s`) or closed-form Nyström (`nystrom_t=0.5`: **`59.33%`** in **`0.305 s`**; `nystrom_t=0.25`: `58.86%`, Top-1 `17.33%`, MRR `0.3057`), reaching `~63%` of the `94.79%` LLM-to-LLM ceiling (`20` pairs, `cos = 0.4830`, Top-1 `71.54%`, MRR `0.7990`). PR alone does not uniquely determine accuracy across families (e.g., `boltzmann_lohe_b5_l1` at `PR = 24.77` hits `47.38%` above interpolated Nematic, while unregularized `nystrom_t=0.0` at `PR = 218.49` drops to `50.33%` vs. `burg_a=5.0` at `PR = 217.61` hitting `57.49%`).

### 4.2 Five-Family Val-Selected Plateau (`results_pareto_burg_resolvent_5llm.json`)
Selecting hyperparameters strictly on `val_241` and testing on `test_388` (`C = 92` object clusters; 600-step Nematic Lohe arms hit the iteration cap with `train_converged: false`, `max_step = 5.7e-4` at auto-$\gamma$, and 500-step Burg arms hit their cap) shows **all five analytical geometry families—two hard-cutoff operators (Nyström, auto-$\gamma$ Lohe) and three strictly full-rank cures (Heat Kernel, Resolvent, Burg Lohe)—converging onto a narrow `66.55%–68.61%` test Top-10 plateau (`22.99%–23.51%` Top-1; `58.54%–60.10%` comb-629)** (Figure 1B):

| Analytical Geometry Family (`D=256`, `D_proj=192`) | `PR` | `val_241` | `test` T1 | `test` T10 | `MRR` | `comb` T10 | vs. `nystrom_t=0.5` (`test` T10, unadj. `p`) |
|---|---:|---:|---:|---:|---:|---:|---|
| `nystrom_t=0.5` *(val-sel)* | 146.56 | 76.85% | 23.51% | 68.20% | 0.3769 | 59.33% | baseline (`0.646 s`) |
| `nematic_lohe_auto_g=45.4` *(val-sel)* | 146.28 | 77.26% | 23.40% | **68.61%** | **0.3782** | **60.10%** | `+0.41 pp` `[-0.83, +1.44]`, `p=0.529` *(cap)* |
| `tikh_heat_kernel_b=2.0` *(val-sel)* | 153.50 | 76.93% | 22.99% | 67.73% | 0.3725 | 59.46% | `-0.46 pp` `[-1.32, +0.62]`, `p=0.472` |
| `tikh_resolvent_d=1.0` *(val-sel)* | 193.86 | 76.68% | 23.35% | 67.22% | 0.3754 | 59.62% | `-0.98 pp` `[-2.09, +0.45]`, `p=0.221` |
| `burg_logdet_lohe_a=2.0` *(val-sel)* | 214.44 | 75.85% | 23.45% | 66.55% | 0.3730 | 58.54% | `-1.65 pp` `[-2.91, -0.12]`, `p=0.0495` *(ns mult.; T1 `0.971`)* |
| `tikh_nys_t=0.0` *(reg. whit., $\eta=0.05$)* | 205.16 | 75.60% | 23.25% | 65.88% | 0.3716 | 58.70% | `+0.16 pp` comb floor; `-0.67 pp` test floor |
| `nematic_lohe_g=10` *(rank-starved)* | 38.49 | 69.63% | 13.71% | 58.76% | 0.2768 | 48.52% | `-9.85 pp` vs. auto-$\gamma$ |
| `burg_logdet_lohe_a=0.25` *(ridge drop)* | 3.69 | 46.31% | 6.70% | 31.13% | 0.1502 | 26.80% | finite $\varepsilon=0.2/D$ contraction |
| `burg_logdet_lohe_a=5.0` *(high-$\alpha$)* | 217.61 | 73.69% | 22.58% | 64.85% | 0.3635 | 57.49% | mild high-PR taper |
| `product_sphere_wk_x_wd_burg_a1` | 144.89 | 77.18% | 21.24% | **68.51%** | 0.3639 | 59.84% | $S^{127}\times S^{127}$, no pre-fusion |
| `jordan_wielandt_dir_fc` *(`14.47%` cov)* | 27.75 | 61.74% | 11.44% | 49.48% | 0.2341 | 40.92% | mostly $K_{\text{wk}} K_{\text{wd}}$ (`<1 pp` filter caveat) |
| *REF: `bge-large` / `e5-large` (335M)* | *39.3/31.7* | *87.4/86.6%* | *35.5/37.0%* | *78.6/80.4%* | *0.494/0.514* | *71.6/73.0%* | pretrained neural embedders |
| *REF: `LLM-to-LLM` (20 pairs)* | *72.35* | *—* | *—* | *—* | *—* | *94.79%* | `unif=-3.7039`, `cos=0.4830` |

### 4.3 Unregularized vs. Regularized Whitening: The Isotropy–SNR Trade-Off
At high effective rank (`PR > 200`), **unregularized whitening** (`nystrom_t=0.0`, floor `1e-6`, `PR = 218.49`) drops 5-LLM combined Top-10 sharply to **`50.33%`**, whereas **Tikhonov-regularized whitening** (`tikh_nys_t=0.0`, $\eta = 0.05$, `PR = 205.16`) avoids the crash (`58.70%` comb / `65.88%` test). Two formal Lean 4 modules provide a mechanistic spectral model for this behavior:
- **`IsotropySNRTradeoffLaws.lean` (Module 21, 5 Lean thms, Fable 5.2 AI model-audit record; not human peer review):** In a **two-zone spiked model** (rank-$r$ signal $s^2$ in $D$-dimensional ambient noise $\sigma^2$, $0 < r < D$), total-covariance whitening maximizes `matPR` while collapsing semantic `traceSNR` strictly below $r/(D - r)$ and amplifying the nearest-centroid noise-to-signal functional `ncNoiseToSignal` quadratically by $(1 + s^2/\sigma^2)^2$, proving the strict four-filter ordering $\text{Whitening} < \text{Ridge} < \text{Raw} < \text{Shrinkage}$ in `traceSNR` (and its exact reverse in `matPR`).
- **`OutOfSampleSpectralTransferLaws.lean` (Module 18, 8 Lean thms, Fable 5.2 AI model-audit record; not human peer review):** Proves Pythagorean PR compression $\mathrm{matPR} = \mathrm{diagPR}/(1 + \mathrm{offDiagRatio})$ and the sharp equicorrelation diagonal-filter ceiling $\mathrm{matPR} \le \frac{D}{1 + (D - 1)\rho^2} < 1/\rho^2$ ($\rho \in (0, 1)$), showing why diagonal-only rescaling cannot break off-diagonal correlation ceilings while unregularized non-diagonal whitening triggers the Module 21 SNR trade-off. Moderate spectral decay (`PR ≈ 146–154`) or ridge damping ($\eta = 0.05$) avoids that collapse.

---

## 5. Live Causal Steering of Five Pretrained LLMs (`E6 v4`, `E7b`, `E7a`)

To test whether zero-NN analytical geometry is **causally operative inside live transformers**, we intervened directly on the residual streams of all five 7B–9B LLMs at their canonical early-to-mid layers (`Falcon3-7B` L6/28, `Llama-3.1-8B` L7/32, `Mistral-7B-v0.1` L9/32, `Qwen2.5-7B` L8/28, `Gemma-2-9B` L12/42—`21.4%–28.6%` depth). All three live tracks were pre-registered with SHA-256 locks, hook-identity assertions (`id_diff = 0.00e+00`, `readback = 0.00e+00`, plus `cos_bs1 = 1.000000` on `5/5` LLMs in `E7a–b`), and independent Claude Opus post-run audits. *(Audited summaries reside in `../../audits/FINDINGS_E7.md` and `../../audits/OPUS_ADVERSARIAL_VERIFICATION_E6_v4_2026-11-27.md`; raw GPU generation logs reside in the upstream experiment archive.)*

### 5.1 Fail-Closed World-Graph Factual Steering (`E6 v4`, Opus `CONDITIONAL PASS`, Author Hash-Verified)
`E6 v4` constructed strictly inductive, fail-closed manifolds (`900` train anchors; `0` val/test vocabulary, IDF, banlist, or bath leakage; `74` Wikidata answer/proxy properties banned; NFKD + gazetteer redaction on Wikipedia) and evaluated `1,775` subject+QID-disjoint CounterFact entities (`438` unanimous 5/5 pairs; `2,190` live interventions across 3 domains: `D2_countries: 208`, `D4_languages: 203`, `D3_cities: 27`; residual literal object-word rate `8.96%` in redacted Wikipedia, `0.0%` on Wikidata). Validation picked $\gamma^\star = 20$ (`30.25%` vs. `26.70%` at $\gamma=10$, `24.32%` at $\gamma=4$). Figure 2 shows both the complete analytical solver ladder and per-LLM replication.

![Figure 2: E6 v4 Live 5-LLM Causal Steering Across Analytical Solvers and Per-LLM Replication](figures/fig2_e6_v4_live_5llm_steering.png)

#### Pooled Analytical Solver & Mechanism Scoreboard (`438` 5/5 Fresh Pairs, `2,190` Obs)

| `E6 v4` Analytical Arm / Contrast | Pooled Causal Acc | Same-Domain Null (b) | Paired Lift vs. Null (b) (95% CI) | Lift Raw `p` | Holm Contrast vs. `PRIMARY` |
|---|---:|---:|---:|---:|---:|
| **`PRIMARY` (`Z_L3_fc_lohe_g20`, val-selected)** | **24.61%** | 2.92% | **`+21.69 pp`** `[+18.49, +25.07]` *(E5: `18.45`)* | **`≤ 0.0002`** *(`5/5` McNemar `p < 10^{-20}`)* | — *(single primary)* |
| `Z_L3_fc_lohe_g10` *(matched $\gamma = 10$ Lohe)* | 24.75% | 4.34% | `+20.41 pp` `[+17.17, +23.79]` | `CI > 0` | — *(matched-$\gamma$)* |
| `Z_L3_fc_nystrom_t05` *(closed-form Fenichel Nyström)* | 21.69% | 2.51% | `+19.18 pp` `[+16.30, +22.28]` | `CI > 0` | — *(secondary solver)* |
| `Z_L4_fc_wd_lohe_g10` *(ZERO TEXT, WD-only, expl.)* | 15.57% | 5.02% | `+10.55 pp` `[+7.72, +13.47]` | `CI > 0` | — *(exploratory)* |
| `Z_CTRL_name_g10` *(onomastic 3–5-grams)* | 13.84% | 2.33% | `+11.51 pp` `[+9.04, +14.16]` | `CI > 0` | `PRIMARY − name`: `+10.78 pp`, `p_raw ≤ 0.0002`, **`p_holm = 0.0014`** |
| `Z_CTRL_coarse_9d` *(9-D domain + type)* | 11.05% | 11.05% | `0.00 pp` `[0.00, 0.00]` | — | `PRIMARY − coarse`: `+13.56 pp`, `p_raw ≤ 0.0002`, **`p_holm = 0.0014`** |
| `Z_CTRL_quant_g20` *(k-means class-quantized)* | 24.84% | 8.72% | `+16.12 pp` `[+12.65, +19.77]` | `CI > 0` | `PRIMARY − quant`: `-0.23 pp`, `p_raw = 0.8281`, `p_holm = 0.8281` *(tie)* |
| `PRIMARY − Null (c)` *(same-obj peer, `n = 384`)* | 27.76% vs. 24.64% | — | `+3.13 pp` `[-0.68, +6.98]` | `0.1054` | `p_holm = 0.2108` *(NS $\to$ class scope)* |
| `L0_unred_lohe_g10` *(unredacted upper bound)* | 49.27% | 1.23% | `+48.04 pp` `[+44.38, +51.78]` | `CI > 0` | — *(upper bound)* |
| `Z_NULL_haar_random` *(matched-dim random sphere)* | 3.65% | 4.29% | `-0.64 pp` `[-1.87, +0.64]` | NS (`0 ∈ CI`) | — |

#### Per-LLM Confirmatory Replication (`E1`, All 5 Flagship 7B–9B LLMs)

| Recipient LLM | Layer (Depth) | `D*` (val) | **`PRIMARY` (`centered_shell`)** | Same-Domain Null (b) | Exact McNemar `p` | Same-Obj Peer Null (c) *(PRIM sub)* |
|---|---:|---:|---:|---:|---:|---:|
| `falcon3_7b` | L6 / 28 (`21.4%`) | 192 | **29.91%** | 4.11% | `4.24e-29` | 31.25% *(33.85%)* |
| `gemma2_9b` | L12 / 42 (`28.6%`) | 128 | **27.63%** | 3.65% | `3.98e-26` | 27.86% *(31.25%)* |
| `llama3_8b` | L7 / 32 (`21.9%`) | 192 | **27.63%** | 4.57% | `5.15e-25` | 27.86% *(31.25%)* |
| `mistral_7b` | L9 / 32 (`28.1%`) | 192 | **20.55%** | 1.60% | `4.95e-23` | 19.27% *(23.18%)* |
| `qwen25_7b` | L8 / 28 (`28.6%`) | 192 | **17.35%** | 0.68% | `4.02e-21` | 16.93% *(19.27%)* |
| **Pooled (`2,190` obs)** | — | — | **24.61%** | **2.92%** | **`+21.69 pp`, `p ≤ 0.0002`** | **24.64%** *(27.76%)* |

Matched-$\gamma = 10$ `Z_L3_fc_lohe_g10` (`24.75%`) confirms invariance to $\gamma$ (`+10.91 pp` vs. `Z_CTRL_name_g10`, `+9.18 pp` vs. `Z_L4_fc_wd_lohe_g10`, both `p ≤ 0.0002`). Causal out-of-domain holdout (`LORFO`) hits `6.16%` vs. `1.23%` (`+4.93 pp`, `p_holm = 0.0014`), and 3-way cross-type holdout (`LOTO`) hits `+1.51 pp` (`3.20%` vs. `1.69%`, `p_holm = 0.0264`—small positive, not null). On Dark Memory (`DM`, `n = 449`, union OR criterion) vs. `0-of-5` Unknown (`U`, `n = 1,000`), `PRIMARY` reaches `29.62%` vs. `17.37%` Haar (`+12.25 pp`, `p_holm = 7.50e-7`) and `2.60%` vs. `0.00%` Haar (`p_holm = 2.68e-7`), a `4.7×` net ratio showing mixed latent-memory amplification plus external answer-class transfer.

### 5.2 $O(d)$ & $S_K$ Symmetry-Breaking Minimal-Anchor Curve (`E7b`)
Because $G^\star = Z Z^\top$ is invariant under global $O(D)$ rotations and $S_K$ block permutations of symmetric domains, `ZeroNNFrontierTheorems.lean` proves `gwQuadraticLoss G σ = 0 ↔ σ ∈ gramAut G`, `K! ≤ |gramAut G|`, and a sharp $K - 1$ discrete symmetry-breaking threshold. Testing this live on the exact `438` `E6 v4` pairs (`D = 64`, 3 nested anchor draws for `N ∈ {16, 32, 64, 128}`; `audits/FINDINGS_E7.md`, Figure 3A):

![Figure 3: E7b O(d) and S_K Symmetry-Breaking Curve (Panel A) and Synthetic N=120 Full-Spectrahedron Water-Filling Phase Transition vs. Full-Rank Cures (Panel B)](figures/fig3_e7b_symmetry_and_waterfilling.png)

| `E7b` Anchor Budget | Alignment Mode | Pooled Fresh Acc | Null (b) | Net Lift vs. Null (b) (95% CI) | vs. `raw_Dmatched` (`p_holm` on `{N32,N64}`) | Per-Draw Spread |
|---:|---|---:|---:|---:|---|---:|
| **`N = 0`** | **`N0_gw_zero`** | **3.84%** | 4.11% | **`-0.27 pp`** `[-1.28, +0.69]` | **`H-E7b.2 PASS`** (CI upper `+0.69% << 5%`) | single draw |
| `N = 16` (`1.8%`) | `raw_Dmatched` / `csls_icp` | 6.65% / **8.78%** | 3.96% / 3.38% | `+2.69` / **`+5.40 pp`** `[+4.31, +6.58]` | `+2.13 pp` (`p ≤ 0.0002`, `5/5` LLMs, expl.) | `[8.36–9.18%]` |
| `N = 32` (`3.6%`) | `raw_Dmatched` / `csls_icp` | 10.41% / 10.27% | 3.07% / 2.94% | `+7.34` / `+7.34 pp` `[+5.91, +8.83]` | `-0.14 pp` (`p_holm = 0.7837` → **`H-E7b.1 FAIL`**) | `[8.58–11.23%]` |
| **`N = 64`** (`7.1%`) | `raw_Dmatched` / **`csls_icp`** | 10.21% / **11.42%** | 2.98% / 3.00% | `+7.23` / **`+8.42 pp`** `[+6.71, +10.23]` | **`+1.20 pp`** (`p_holm = 0.0004`, `5/5` LLMs, PASS) | `[10.46–12.33%]` |
| `N = 128` (`14.2%`) | `raw_Dmatched` / **`csls_icp`** | 14.67% / **15.49%** | 2.74% / 2.62% | `+11.93` / **`+12.88 pp`** `[+10.65, +15.22]` | `+0.82 pp` (`p = 0.0006`, `5/5` LLMs, expl.; `65.0%` of `N900`) | `[15.43–15.53%]` |
| `N = 900` (`100%`) | `N900_full_900` | 22.47% | 2.65% | **`+19.82 pp`** `[+16.67, +23.11]` | Full-anchor reference | single draw |

Unsupervised Gromov–Wasserstein + ICP scores `-0.27 pp` net (`H-E7b.2 PASS`, consistent with the $5! = 120$ domain-swap barrier). Just `16` anchors break symmetry (`+5.40 pp` net), and `128` recover `65.0%` of the single-draw `N = 900` net lift (`12.88 / 19.82`, 3-draw mean vs. single draw). Because `csls_icp` tied `raw_Dmatched` at `N = 32` (`-0.14 pp`, driven by `falcon3_7b = -2.96 pp` and `qwen25_7b = -0.69 pp`) despite winning `5/5` LLMs at `N = 16, 64, 128`, the conjunctive `{N32, N64}` gate `H-E7b.1` returned **FAIL**.

### 5.3 Honest Conjunctive Multi-Attribute Null (`E7a`, `FAIL / INCONCLUSIVE`)
Testing single-donor conjunctive steering (`P27` citizenship $\wedge$ `P106` occupation) proved severely underpowered (`n = 23 < 30`, `val = 2`; `audits/FINDINGS_E7.md`). Conjunctive `PRIMARY` scored **`0.87%`**, below Haar random (**`1.74%`**) and name control (`2.61%`, vs. `ORACLE = 35.65%`), passing `0/7` Holm tests. Marginal diagnostics (`n = 13–17`, all `INCONCLUSIVE`) were mixed: occupation specificity `P106_PRIM_vs_PN1` was positive (`+23.08 pp`, `p = 0.0006`), whereas positive control `P27_PRIM_vs_PN1_pos_ctrl` failed in reverse (`7.69%` vs. `20.00%`, `-12.31 pp`, `p = 0.0486`). Multi-attribute composition remains open pending a powered cohort (`n ≥ 100, val ≥ 30`).

---

## 6. Theoretical Implications & Speculation: What This Reveals About the Nature of Transformers

> **`HYPOTHESIS / INTERPRETIVE DISCUSSION` (Epistemic Boundary Notice):** Sections 2–5 presented machine-checked theorems (`Foundation/main @ 1a48860a9`) and empirical measurements. Here we ask *why* five independently pretrained transformers align with—and causally respond to—a zero-NN coupled-oscillator equilibrium built purely from sparse world-graph co-occurrences. The five propositions below are explicitly **mechanistic hypotheses**, not theorems proven about trained transformer weights.

### 6.1 Residual + Normalization as Discrete Sphere Retraction and Attention as Directed Boltzmann Coupling
A transformer block combines normalized residual updates, softmax attention $\sum_j a_{ij}(x)\, W_O W_V \tilde{x}_j$, and an MLP write. Three Rung-0 Lean 4 modules isolate the exact single-step structural correspondence and its formal hard boundary:
- **Discrete Retraction (`NormalizedResidualRetraction.lean`):** For post-add Euclidean normalization, $x \mapsto \mathrm{normalize}(x + h \cdot F(x))$ equals an explicit Euler step followed by radial retraction onto $S^{D-1}$ (`sphereRetraction`, `normalizedResidualUpdate`; the module explicitly models exact unit-sphere normalization, not generic affine LayerNorm or pre-norm sublayer placement).
- **Directed Boltzmann Coupling (`GeneralizedDirectedLoheField.lean`):** Tangentially projecting a single-head softmax write $\sum_j \mathrm{softmax}(\beta\langle Q x_i, K x_j\rangle)\,(W_O W_V x_j)$ onto $T_{x_i} S^{D-1}$ yields a **generalized directed Lohe field** (`generalizedDirectedLoheField`) with Gibbs–Boltzmann weights and transport $B_{ij} = W_O W_V$.
- **Formal Hard Boundary (`NormalizationFlowObstruction.lean`):** These are exact *single-state discrete identities*, NOT proofs that transformers integrate a continuous Lohe ODE; any block factoring strictly through non-injective normalization without an injectivity-restoring bypass cannot be a finite-time slice of a reversible two-sided flow, and real blocks include nonlinear MLPs. Still, transformers' core primitives—Boltzmann aggregation plus normalized residual retraction—are discrete structural cousins of spherical oscillator relaxation.

### 6.2 Why Independent Architectures Converge at Early-to-Mid Depth (`21%–29%`) onto One Universal Globe
Across all five 7B–9B models (five distinct weight initializations and tokenizers), causal steering succeeds at our canonical early-to-mid `E6 v4` intervention layers (`L6/28`, `L7/32`, `L8/28`, `L9/32`, `L12/42`—`21.4%–28.6%` depth, chosen from upstream layer sweeps outside this paper). Convex duality (§2–3) motivates a mechanistic hypothesis: conditional token pretraining over overlapping corpora approximates a shifted-PMI relational operator $K$ whose spectrahedron / Higham NCM equilibrium $G^\star(K)$ is unique up to a global rotation $R \in O(D)$. Under this hypothesis, early layers resolve lexical surface forms, early-to-mid layers assemble a tokenizer-independent relational globe, and later layers rotate toward unembedding and formatting.

### 6.3 The Unit Sphere for Relational Meaning vs. Radial Norm as a Depth/Confidence Dial
In `E6 v4`, centered unit-shell injection (`centered_shell`, preserving the layer's radial shell while setting direction via $R_m z_{\text{math}}$) succeeded across `5/5` LLMs (`24.61%`), whereas uncentered scaling (`global_s`) degraded `falcon3_7b` (`29.91% → 24.89%`) and collapsed `qwen25_7b` (`17.35% → 6.62%`). This suggests a geometric factorization: **angular coordinates on $S^{D-1}$ encode relational and answer-class identity**, while **radial norm $\|h_i\|$ acts as a separate depth-dependent gain/confidence dial**—explaining why unit-norm equilibria steer non-unit-norm residual streams.

### 6.4 Why Real LLMs Live at Intermediate Effective Rank (`PR ≈ 72–102`), Never Rank-1 and Never Unregularized-Whitened
Real LLM hidden states (`PR = 72.35` in `D_proj = 192`, `102.25` full-dim) and our best analytical operators (`PR = 146–154`) avoid both spectral extremes, sitting on a **Goldilocks ridge** analogous to the two-sided spectral regimes proved in our formal models (Figure 1A and the synthetic $N = 120$ spectrahedron illustration in Figure 3B):
- **Lower Regime (Fiedler Collapse, `SpectralLoheNystromDuality.lean`):** Insufficient repulsion ($\gamma \le \mu_F$, or excessive diffusion $t \gg 1$) zeroes non-leading modes and crushes relational distinctions (`nematic_lohe_g=2`: `PR = 8.5`, `26.39%` Top-10).
- **Upper Regime (Isotropy–SNR Trade-Off, `IsotropySNRTradeoffLaws.lean`):** Unregularized whitening (`nystrom_t=0.0`, floor `1e-6`, `PR = 218.5`) collapses `traceSNR < r/(D-r)` and amplifies `ncNoiseToSignal` by $(1 + s^2/\sigma^2)^2$ (`50.33%` comb Top-10). Semantic representations sit where leading relational modes survive without inflating trailing noise.

### 6.5 Gauge Freedom ($O(D)$) and the Analytical–Inductive Division of Labor
Because equilibrium depends only on inner products $G = Z Z^\top$, any pure-physics manifold is gauge-free ($O(D) \times S_K$); aligning it to an LLM requires zero fine-tuning and zero neural adapters, only minimal symmetry-breaking anchors (`16–128` entities) to lock one chart $R \in O(D)$. Equally important is the negative boundary from `E6 v4` and `E7a`: static world-graph equilibria capture **answer-class relational structure** (tying k-means `24.84%`), not entity-unique recall or multi-attribute syntax. This suggests a clean division of labor: **static relational atlases obey universal gauge-invariant spectral physics**, while **inductive composition, syntax, and contextual routing** belong to the transformer's attention and MLP computation—which reads external analytical geometry across one orthogonal rotation.

---

## 7. Machine-Checked Formal Verification Spine in Lean 4 (`project-89/Foundation`)

Every analytical theorem in Sections 2–4 and 5.2 (plus §6.1 single-step correspondences) is machine-checked inside the unified **`2,407`-node** `project-89/Foundation` spine (**`main @ 1a48860a9`**, module commit `307a84a17`; `gen_views OK — 2407 nodes`, `FORMAL DECLARATION MAP CURRENT: 2407 declarations`, `PROGRAM CHECK PASS: 31 claims, 21 packets, 2542 events, 18 organs, 2407 Lean nodes`, `0 sorry`, `#print axioms ⊆ [propext, Classical.choice, Quot.sound]`; earlier `796c3cd5` `2,256`-node spectral receipt in `../../audits/lean4_spectral_lohe_nystrom_verification.txt` and unified `1a48860a9` `2,407`-node verification receipt in `../../audits/lean4_causal_burg_sm_verification.txt`):

| Lean 4 Module (Paper 1 Scope) | Thms | Audit | Core Formalized Geometry |
|---|---:|---|---|
| **Core Platonic Substrate** (`PlatonicProcrustes`, `CouplingLaplacianPlatonic`, `UniversalCouplingManifold`, `PlatonicOscillatorBridge`) | *(base)* | `10/10` Opus PASS | Procrustes optimality, Gram rigidity, coupling-Laplacian equilibrium, fiber-bundle routing |
| **`ZeroNNFrontierTheorems.lean`** (M11) | **26** | 3-R Opus PASS (`0/0`) | InfoNCE $\equiv$ mean + Nematic, $Q$-tensor Pythagorean identity, `K! ≤ |gramAut G|`, sharp $K-1$ break, Grassmann identity |
| **`SpectralLoheNystromDuality.lean`** | **38** | 2-R Fable model-audit record (`0/0`) | `SU(2)` bridges (`2 .rooted`), water-filling, Fiedler $\gamma_{\text{crit}}(1)=\mu_F$, Nyström ($t=1/2$) at $\mathrm{Tr}(K_+)$, Schatten-$p$, Heat Kernel & Burg Resolvent cures, Jordan–Wielandt PR boost, `K₂`/`C₄(2,1)` |
| **`OutOfSampleSpectralTransferLaws.lean`** (M18) | **8** | 2-R Fable model-audit record | Pythagorean PR collapse, equicorrelation diagonal ceiling $\le D/(1+(D-1)\rho^2) < 1/\rho^2$ |
| **`IsotropySNRTradeoffLaws.lean`** (M21) | **5** | 2-R Fable model-audit record | Spiked-model isotropy-vs-`traceSNR` trade-off, `< r/(D-r)` collapse, $(1+s^2/\sigma^2)^2$ `ncNoiseToSignal`, 4-filter order |
| **Transformer Single-Step** (`NormalizedResidualRetraction`, `GeneralizedDirectedLoheField`, `NormalizationFlowObstruction`) | *(Rung-0)* | Unified spine | Discrete sphere retraction, single-head tangential attention as directed Lohe field, non-injective flow obstruction |
| *Unified Spine (`main @ 1a48860a9`)* | **`2,407`** | `foundationctl PASS` | `2,356` proven + `0` claim-orphaned assumed, `0 sorry` |

---

## 8. What Was Falsified or Scoped Back (Epistemic Ledger)

| Hypothesis / Claim Tested | Outcome | Evidence & Updated Boundary |
|---|---|---|
| **1. Entity-unique live steering** | **Falsified / Scoped** | `E6 v4` ties k-means (`24.61%` vs. `24.84%`, `p_holm=0.8281`) & `Null (c)` (`0.2108`): strictly **answer-class-level**. |
| **2. `E7b` `H-E7b.1` `{N32, N64}` CSLS-ICP** | **FAIL (Mixed)** | Passed `N=64` (`+1.20 pp`, `p_holm=0.0004`, `5/5`) & expl. `N=16,128`, but tied `N=32` (`-0.14 pp`, `p_holm=0.7837`). |
| **3. `E7a` conjunctive `P27 ∧ P106`** | **FAIL / INC** | Underpowered (`n=23`, `val=2`): `0.87%` < Haar `1.74%` (`0/7` Holm), `P27` pos. ctrl reversed (`-12.31 pp`, `p=0.0486`). |
| **4. Fixed-$O(1)$ $\gamma$ universality** | **Falsified** | Trace match needs $\gamma_{\text{Nys}} = \mathrm{Tr}(K_+)$ (`45.39`); fixed $\gamma=10$ starves (`PR=38.49`, `-9.85 pp` on `test_388`). |
| **5. Schatten-$p$ full-rank cure** | **Scoped Back** | Recovers arbitrary-$t$ Nyström but **keeps hard cutoff**; only Heat Kernel and Burg Resolvent are strictly full-rank. |
| **6. Aggressive whitening helps 5-LLM** | **Scoped** | Unreg. `nystrom_t=0.0` (`1e-6`, `PR=218.5`) drops comb Top-10 (`59.33→50.33%`, M21); reg. `η=0.05` avoids crash (`58.70%`/`65.88%`). |
| **7. Full $O(N^2)$ Boltzmann > 2nd-order** | **Not Seen in Grid** | Up to `PR=68.28` (`56.28%`, `6.74 s`), full exp repulsion showed no Pareto gain over Lohe (`59.94%`) or Nyström (`59.33%`, `0.305 s`). |

---

## 9. Reproducibility & Companion Papers

1. **CPU Verification (`< 4 s`, `~0.02–0.05 s` typical; pure NumPy + SciPy):** `PYTHONPATH=../.. python reproduce.py` verifies Paper 1's four static invariants live via `zero_nn v0.4.0` (InfoNCE $\equiv$ Nematic Lohe, water-filling/Fiedler + full-rank cures, Jordan–Wielandt PR boost, rigid $O(D)$ Procrustes) and asserts pinned 12-hex SHA-256 prefixes + exact headline values on Paper 1's three frozen 5-LLM JSONs (`results_analytical_theory_suite.json`, `results_boltzmann_nematic_pareto.json`, `results_pareto_burg_resolvent_5llm.json`).
2. **Figures (`300 DPI PNG + SVG`):** `python generate_figures.py` regenerates `fig1_pareto_spectral_unification`, `fig2_e6_v4_live_5llm_steering`, and `fig3_e7b_symmetry_and_waterfilling` from `../../results/*.json`, `MANUSCRIPT.md` §5.1, `../../audits/FINDINGS_E7.md`, and a synthetic $N = 120$ full-spectrahedron illustration verified against `zero_nn.solve_nystrom`.
3. **Package (`zero_nn v0.4.0`):** `pip install -e .` from `project-89/platonic-manifolds`.
4. **Companion Papers:**
   - **Paper 0 (`papers/00_platonic_rotation/`):** Constructive orthogonal rotations across text embedders (`99.3%` Gemini $\leftrightarrow$ OpenAI).
   - **Paper 2 (`papers/02_3d_molecular_resonance/`):** Cross-modal 2D/3D molecular fields (`E7c` live 5-LLM steering and `R3D v0–v3.2` spectral-duality validation on strict novel-scaffold ChEMBL cohorts).
   - **Paper 3 (`papers/03_living_platonic_dynamics/`):** Real-time living-world updating ($dK/dt \neq 0$) behind frozen Procrustes $R_0$, strictly causal $O(T D^2)$ Sherman–Morrison sequence physics (`CausalBurgShermanMorrison.lean`), and the `LivingPlatonicManifold` engine.

---

## References

- Boumal, N., Voroninski, V., & Bandeira, A. S. (2016). The non-convex Burer–Monteiro approach works on smooth semidefinite programs. *NeurIPS 2016*.
- Burer, S., & Monteiro, R. D. C. (2003). A nonlinear programming algorithm for solving semidefinite programs via low-rank factorization. *Mathematical Programming*, 95(2), 329–357.
- Higham, N. J. (2002). Computing the nearest correlation matrix—a problem from finance. *IMA Journal of Numerical Analysis*, 22(3), 329–343.
- Huh, M., Cheung, B., Wang, T., & Isola, P. (2024). The Platonic Representation Hypothesis. *ICML 2024*.
- Lohe, M. A. (2009). Non-Abelian Kuramoto models and synchronization. *Journal of Physics A: Mathematical and Theoretical*, 42(39), 395101.
- Meng, K., Bau, D., Andonian, A., & Belinkov, Y. (2022). Locating and editing factual associations in GPT. *NeurIPS 2022* (CounterFact).
- Wang, T., & Isola, P. (2020). Understanding contrastive representation learning through alignment and uniformity on the hypersphere. *ICML 2020*.
