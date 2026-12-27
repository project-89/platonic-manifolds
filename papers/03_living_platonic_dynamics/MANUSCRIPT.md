---
doc_id: paper-living-platonic-dynamics-001
version: 1.0.2
last_updated: 2026-11-29
status: arxiv_grade_preprint_v1
author: Michael Sharpe
affiliation: Project 89 / Green Loom Association
canonical_repo: project-89/platonic-manifolds
lean_foundation_ref: project-89/Foundation (main @ 1a48860a9, 2,407 unified Rung-0/Foundation nodes, 0 sorry)
---

# Dynamics on the Platonic Sphere: Frozen-Bath Online Insertion, Causal Sherman–Morrison Precision Updates, and Zero-NN Active Anchor Selection

> **Scope & Audit Disclosures:** Companion Paper 1 (`../01_zero_nn_platonic_manifold/`) established static spherical equilibria across five 7B–9B LLMs with zero neural networks. This paper develops **real-time dynamics on $S^{D-1}$** (`zero_nn v0.4.0`, `LivingPlatonicManifold`; `CausalBurgShermanMorrison.lean`, `19` Lean 4 theorems on `project-89/Foundation main @ 1a48860a9`). *Zero-NN scope:* manifold construction, online insertion, causal sequence updates, and anchor selection use pure analytical NumPy/SciPy geometry (zero LLM activations or labels touched during selection); only the rigid orthogonal compass $R_0 \in O(d)$ is fit via closed-form Procrustes on $N$ labeled pairs. *Epistemic & audit status:* empirical results are `PRELIMINARY / EXPLORATORY`; all benchmarks are CPU-only, single-thread BLAS-pinned exploratory evaluations on `CounterFact` (`N = 1,529`, five LLMs: `Llama-3-8B L7`, `Qwen2.5-7B L8`, `Gemma-2-9B L12`, `Mistral-7B L9`, `Falcon3-7B L6`) and synthetic MQAR. In multi-round Claude Fable 5.2 AI model-audit records (not independent human peer review), the overnight dynamics report (`FINDINGS_OVERNIGHT_SPECTRAL_DYNAMICS_2026-11-29.md` `v2.2.0`) reported `CONDITIONAL PASS (0 P0, 0 P1, 13 P2; all Round-2 prose conditions closed)`, while the engine report (`FINDINGS_LIVING_MANIFOLD_ENGINE_2026-11-29.md` `v2.1.0`) and 19-theorem Lean 4 module (`3`-round audit) reported `PASS (0 P0, 0 P1)`. Molecular 2D/3D manifolds belong to Paper 2 (`../02_3d_molecular_resonance/`); one external 2D drug OOD holdout is referenced briefly in §5.2 and summarized in §6 solely as a negative boundary condition.

---

## Abstract

Static relational geometry solves a fixed graph $K$ once. Real analytical manifolds must operate **dynamically**: absorbing evolving graphs ($dK/dt \neq 0$) behind a frozen orthogonal compass $R_0 \in O(d)$, evolving token sequences strictly causally ($0.0\mathrm{e}{+00}$ future leakage), and allocating minimal cross-model anchor budgets without inspecting target neural activations. We unify all three regimes on $S^{D-1}$ via frozen-bath online insertion and exact $O(D^2)$ Sherman–Morrison precision geometry, formalized in Lean 4 (`CausalBurgShermanMorrison.lean`, `19` theorems on unified `Foundation/main @ 1a48860a9`, `2,407` nodes, `0 sorry`, standard axioms only, 3-round Fable 5.2 model-audit record; not human peer review) and implemented in `zero_nn v0.4.0` (`LivingPlatonicManifold`).

1. **Formal Dynamical Laws (§2):** Rank-1 Sherman–Morrison updates obey exact Loewner contraction and telescope the Matrix Determinant Lemma into sequential information gain $\log\det S_T = D\log\varepsilon_0 + \sum_{t=0}^{T-1}\log(1 + z_t^\top S_t^{-1} z_t)$ (for strictly prior Gram sum $S_t$, $\tau < t$). On $S^{D-1}$, resolvent repulsion satisfies $\Pi_{T_z S^{D-1}}(P z) = -\frac{1}{\varepsilon}\Pi_{T_z S^{D-1}}(G(G+\varepsilon I_D)^{-1} z)$, identifying it as bounded Huber-saturated nematic repulsion recovering quadratic nematic ($\varepsilon h_\varepsilon(\lambda) \to \lambda$) as $\varepsilon \to \infty$, with a frozen-precision $S^3$ `SU(2)` spine bridge (`.rooted`).
2. **Living-World Updating Behind Frozen $R_0$ (§3):** Sign-fixed fresh `eigh` collapses behind frozen $R_0$ (`2.22% ± 1.52%`, `frame_cos = 0.0418`). Across 5 streaming seeds (`30% → 100%`, Holm-9), **zero-drift fresh-row insertion into a frozen $t = 0$ bath explains virtually the entire recovery** (`57.24%`, **`+7.55 pp`** vs. stale `49.68%` [pooled cluster baseline `49.69%`], `p_holm9 ≤ 0.0009` obj / `0.0189` rel; `75%` of the `59.78%` refit gap with zero `eigh`, zero ODE, and `0.0` drift; 40-step frozen-bath ODEs hit `~80–81%` at `57.77%–57.86%`; in a separate engine throughput gate, `LivingPlatonicManifold` streams at `0.156–0.206 ms/item`). Moving Burg anchors behind frozen $R_0$ costs `-0.95 pp` (`p_holm9 = 0.0336` obj / `0.1086` rel ns), while trace-matched `nematic_auto_adiabatic` (`57.93%`) ties its frozen control (`p_holm9 = 1.00`).
3. **Causal Sequence Physics & Speed Law (§4):** Causal Sherman–Morrison achieves exact FP64 invariants (`≤ 4.64e-15` inverse error, `0.0` telescoping error, `2.78e-16` tangent duality) and Gate 0 `0.0e+00` causality (FP64/FP32). Small-ridge Burg ($\varepsilon_0 = 0.5$) fails on low-rank MQAR (`1.11%–13.50%`), whereas large-ridge Huber ($\varepsilon_0 \in [20, 240]$) smoothly recovers running-sum nematic (`39.58% → 80.56%` vs. `81.81%` at `m = 48, @S32`). Fair $O(T D^2)$ running-sum nematic (`causal_prefix_nematic_force`) beats Huber Sherman–Morrison medians at every tier (**`1.33× / 1.15× / 1.19×`** in the pinned JSON; `1.30–1.42×` in an interleaved prior-audit timing); use Sherman–Morrison specifically when $P_t$ and $I_t$ are also required.
4. **D-Optimal Active Anchor Selection vs. OOD Boundaries (§5):** Operationalizing log-det telescoping on the pure-physics chart $Z_{p,64}$ (zero LLM labels touched), `select_max_surprise_subset` beats **all four** fair baselines across **5/5 LLMs** at `N = 128` (`36.34%`, `eps0 = 10`: `36.79%`, all `p_holm20 ≤ 0.0032`) and beats random (`+5.33 pp`), randomized leverage (`+3.54 pp`), and k-means++ (`+4.65 pp`) at `N = 64` (`28.82%`, `p_holm20 ≤ 0.0032`), with subset log-det rank-correlating with held-out alignment at **Spearman $\rho = 0.9597$ (`N = 64`) / `0.8881` (`N = 128`)**. Conversely, static projected-sphere surprise $I_{\text{static}}(z) := \log(1 + z^\top P_{\text{anc}} z)$ is not a universal OOD detector (`0.6181` 4-domain macro AUROC vs. `0.6122` 10-NN; online updating lowers global AUROC to `0.4446` while showing modest position-matched excess adaptation on `4/4` world-graph folds), whereas `ratio_margin_score` reaches `0.7780` correctness AUROC (`max scale err = 4.441e-16`).

---

## 1. Motivation: From Static Equilibria to Living Geometry

Companion Paper 1 (`../01_zero_nn_platonic_manifold/`) showed that shared representations across five 7B–9B LLMs are analytical equilibria of relational co-occurrence operators—unifying 2nd-order InfoNCE, Nematic Lohe, Fiedler collapse ($\mu_F$), Diffusion Nyström ($\gamma_{\text{Nys}} = \mathrm{Tr}(K_+)$), and full-rank Heat Kernel / Burg Resolvent duals on a narrow five-LLM plateau (`66.5%–68.6%` test Top-10) that causally steers five live LLMs through rigid Procrustes maps $R_m \in O(D)$.

Static equilibria leave three dynamical problems open:
1. **Living graphs ($dK/dt \neq 0$) behind frozen $R_0$.** Recomputing `eigh(K(t))` as edges arrive breaks a frozen orthogonal compass $R_0 \in O(d)$ via crossing-eigenvalue subspace rotations even after sign fixing. What truly drives online recovery: moving anchors or inserting fresh rows into a frozen $t = 0$ bath?
2. **Strictly causal sequence geometry ($0.0\mathrm{e}{+00}$ future leakage).** Global covariance mixes past and future tokens. How does non-anticipating $O(T D^2)$ causal Sherman–Morrison resolvent repulsion behave dynamically and in wall-clock speed against fair $O(T D^2)$ running-sum quadratic nematic repulsion?
3. **Minimal cross-model anchor budgets & surprise.** Because zero-anchor alignment hits an $O(d)$ / $S_K$ symmetry barrier (`E7b`, Paper 1), orienting $R_0$ requires $N$ labeled pairs. Can pure-physics Sherman–Morrison log-det maximization select optimal anchors without inspecting LLM activations—and does $I_t$ double as a static or online OOD detector?

---

## 2. Formal Dynamical Theory (`CausalBurgShermanMorrison.lean`)

All algebraic, spectral, causality, and chart-stability laws below are formally verified in Lean 4 (`Foundation/Rung0_Substrate/CausalBurgShermanMorrison.lean`, `1,528` lines, `sha256: 6031cd0c87d80c945d699350764eb8247ae634b7d0e5f030fcea7ca5cf19f139`), pinned at unified **`project-89/Foundation main @ 1a48860a9`** (module commit `307a84a17`, `gen_views OK — 2407 nodes`, `./foundationctl check` `PROGRAM CHECK PASS: 31 claims, 21 packets, 2542 events, 18 organs, 2407 Lean nodes`). All **`19` public theorems** (`1 .rooted` + `18 .mathematics`) compile with `0 sorry`, `0` forbidden tokens, and strictly standard axioms `[propext, Classical.choice, Quot.sound]`, with a 3-round Claude Fable 5.2 (`--effort xhigh`) AI model-audit record (`Round 3 reported PASS: 0 P0, 0 P1`; not human peer review; verification log in `../../audits/lean4_causal_burg_sm_verification.txt`).

### 2.1 Exact $O(D^2)$ Sherman–Morrison Precision, Loewner Contraction & Log-Det Telescoping

For ridge $\varepsilon_0 > 0$ and sequence $(z_t)_{t \ge 0} \subset \mathbb{R}^D$, define the **strictly prior** regularized Gram sum
$$S_t \;:=\; \varepsilon_0 I_D + \sum_{\tau < t} z_\tau z_\tau^\top, \qquad S_0 = \varepsilon_0 I_D, \qquad S_{t+1} = S_t + z_t z_t^\top.$$
*(Indexing convention: In Lean's 0-based indexing, $S_t$ sums strictly over $\tau < t$, $P_t := S_t^{-1}$ is the prior precision evaluated on $z_t$, and $P_{t+1} := S_{t+1}^{-1} = (S_t + z_t z_t^\top)^{-1}$ is the inclusive/posterior precision after ingesting $z_t$. In §5's streaming engine, the anchor atlas initializes $S_0^{\text{anc}} = \varepsilon_0 I_D + Z_0^\top Z_0$ with anchor-only precision $P_{\text{anc}} := (S_0^{\text{anc}})^{-1}$, static surprise $I_{\text{static}}(z) := \log(1 + z^\top P_{\text{anc}} z)$, and incoming item $t \ge 1$ scored against prior precision $P_{t-1}^{\text{stream}}$ initialized at $P_0^{\text{stream}} = P_{\text{anc}}$; both conventions coincide up to index shift.)*

Family 1 (`7 .mathematics` theorems) proves:
1. **Positive Definiteness & Denominator Bound (`rankOneUpdate_posDef`, `shermanMorrison_denom_ge_one`):** For $S \succ 0$ and $z \in \mathbb{R}^D$, $S + z z^\top \succ 0$ and $q := z^\top S^{-1} z \ge 0$, guaranteeing a pole-free denominator $1 + q \ge 1$.
2. **Exact Rank-1 Inverse & Vector Pull (`shermanMorrison_rankOne_inv`, `shermanMorrison_apply_vec`):** Setting $u := S^{-1} z$ and $q := z^\top u$,
   $$(S + z z^\top)^{-1} = S^{-1} - \frac{u u^\top}{1 + q} \succ 0, \qquad (S + z z^\top)^{-1} z = \frac{u}{1 + q},$$
   reusing $u$ directly with zero matrix inversions.
3. **Exact Loewner Contraction (`shermanMorrison_loewner_contraction`):** For every $v \in \mathbb{R}^D$,
   $$v^\top (S + z z^\top)^{-1} v \;=\; v^\top S^{-1} v - \frac{(v^\top u)^2}{1 + q} \;\in\; \bigl[0,\; v^\top S^{-1} v\bigr],$$
   powering both online precision assimilation (§5.2) and $O(N D)$ per-step cached greedy subset selection (§5.1).
4. **Matrix Determinant Lemma & Sequential Information Gain (`matrix_determinant_lemma_rankOne`, `causal_burg_logDet_telescoping_info_gain`):** From $\det(S + z z^\top) = \det(S)(1 + z^\top S^{-1} z)$, induction over $t < T$ telescopes to
   $$\log\det S_T \;=\; D\log\varepsilon_0 + \sum_{t=0}^{T-1} I_t, \qquad I_t \;:=\; \log\!\bigl(1 + z_t^\top S_t^{-1} z_t\bigr) \;\ge\; 0.$$
   Each $I_t$ is nonnegative and strictly prior ($\tau < t$). In Gaussian linear models with prior precision $\varepsilon_0 I_D$ and unit noise, $\frac{1}{2} I_t$ equals the Kalman mutual information gain; greedily maximizing $I_t$ performs exact greedy **D-optimal** log-determinant maximization.

### 2.2 Spherical Resolvent $\equiv$ Huber-Nematic Tangent Duality & Prefix Causality

Family 2 (`4 .mathematics` theorems) proves:
1. **Exact Spherical Tangent Duality (`sphere_tangentProj_resolvent_eq_neg_huberNematic`):** For $G \succeq 0$, $\varepsilon > 0$, $P := (G + \varepsilon I_D)^{-1}$, and $\|z\|_2 = 1$, $G P z + \varepsilon P z = z$ and $\Pi_{T_z S^{D-1}}(z) = 0$ yield
   $$\Pi_{T_z S^{D-1}}(P z) \;=\; -\frac{1}{\varepsilon}\,\Pi_{T_z S^{D-1}}\!\Bigl(G(G + \varepsilon I_D)^{-1} z\Bigr).$$
2. **Huber-Nematic Filter & Large-Ridge Limit (`huberNematic_spectral_filter_properties`):** On $\lambda \ge 0$, $h_\varepsilon(\lambda) := \frac{\lambda}{\lambda + \varepsilon}$ satisfies $h_\varepsilon(0) = 0$ (orthogonal noise untouched), $0 \le h_\varepsilon(\lambda) < 1$ and strict monotonicity (bounded Huber saturation), $\varepsilon h_\varepsilon(\lambda) \le \lambda$, and $\lim_{\varepsilon \to \infty} \varepsilon h_\varepsilon(\lambda) = \lambda$. In `causal_sherman_morrison_resolvent_force(..., mode="huber")`, scaling the inclusive pull $P_{t+1} z_t$ by $+\frac{\gamma_{\text{eff}}\varepsilon_0^2}{t+1}$ projects onto $T_{z_t} S^{D-1}$ as $-\frac{\gamma_{\text{eff}}}{t+1}\,\varepsilon_0\,\Pi_{T_{z_t} S^{D-1}}\!\bigl(G_{\le t}(G_{\le t}+\varepsilon_0 I_D)^{-1} z_t\bigr)$, recovering causal quadratic nematic $-\gamma_{\text{eff}}\,\Pi_{T_{z_t} S^{D-1}}(C_{\le t} z_t)$ as $\varepsilon_0 \to \infty$.
3. **Strict Causality & Tangent Retraction (`causal_shermanMorrison_strict_causality`, `sphere_retraction_chord_bound_and_unit`):** Sequences agreeing on $\tau \le t$ yield identical causal Gram sums, Sherman–Morrison inverses, and resolvent pulls at step $t$ (zero $\tau > t$ dependence). Unit tangent retraction $\mathrm{retract}(z, v, \eta) := (z + \eta v)/\|z + \eta v\|_2$ ($z \perp v$) preserves unit norm with squared chord displacement $\le \eta^2 \|v\|_2^2$.

### 2.3 Chart Instability, Adiabatic Stability, `SU(2)` Spine Bridge & Module 17

Family 3 (`4 .mathematics` + `1 .rooted`) and Family 4 (`3 .mathematics` non-vacuity witnesses) formalize frozen-chart stability behind orthogonal $R_0$ ($R_0^\top R_0 = I_D$):
- **Sign-Flip Instability (`gram_invariant_under_column_sign_flip`, `frozen_chart_alignment_flip_identity`):** Sign flips $z \mapsto s \odot z$ ($s_m \in \{\pm 1\}$) preserve $Z Z^\top$ yet shift alignment behind $R_0$ by $-2\sum_{m:\,s_m=-1} z_m(R_0^\top h)_m$ (`+1 → -1` under a global flip). Empirically (§3.2), crossing-eigenvalue subspace rotations in $O(D)$ scramble $R_0$ even after per-column sign canonicalization.
- **Bounded Adiabatic Drift (`adiabatic_frozen_chart_stability`, `adiabatic_multistep_frozen_chart_drift`):** Isometric $R_0$ yields $|(R_0\,\mathrm{retract}(z, v, \eta))^\top h - (R_0 z)^\top h|^2 \le \eta^2 \|v\|_2^2 \|h\|_2^2$ and $K$-step drift $\|R_0 z_K - R_0 z_0\|_2 \le \sum_{k < K} \delta_k$.
- **Spine-Rooted `SU(2)` Bridge (`causal_burg_quat_flow_eq_loheRHS_add_burg`, `.rooted`):** On $S^3 \subset \mathbb{H}$ with frozen $P \succ 0$ and coupling $K$ row-symmetric at $i_0$, the sitewise frozen-precision Burg/Huber constrained spherical gradient exists non-vacuously (`IsConstrainedGradientFor`) and maps under `Quaternion.toMatrixℂ (2 • (-t))` identically to `SpineSU2.su2Flow` plus exact Burg/Huber tangent repulsion (`loheRHS (q i₀) (α • quatMatApply (G * P) (q i₀))` for $P = (G + \varepsilon I_4)^{-1}$).
- **Scale-Invariant Probing (`ScaleInvariantActiveProbingLaws.lean`, Module 17, `11` theorems on the same `Foundation/main @ 1a48860a9` tree):** Proves additive margins suffer ranking inversion under positive rescaling $0 < c < c_0$ in the overlapping regime (`additive_margin_scale_collapse_obstruction`) while $\mathrm{sepRatio}(\Delta, \eta_1, \eta_2) := \Delta/(\eta_1 + \eta_2)$ is strictly positive-scale-invariant with critical threshold `1` (`asym_sepRatio_regime_trichotomy_and_scale_invariance`, `apollonius_shifted_two_sided_identification`). *(Note: the cited `#print axioms` log verifies the 19 `CausalBurgSM` theorems directly; Module 17 is verified as part of the unified `2,407`-node `gen_views` build.)*

*Formal-vs.-empirical boundary:* These modules prove exact finite-dimensional algebraic, spectral, causality, and invariance identities—not empirical OOD AUROC, 5-LLM retrieval, or numerical thresholds. Module 17 formalizes `scale_invariant_sep_ratio` and the Apollonius rule directly; top-2 cosine-affinity and $d_{(2)}/d_{(1)}$ ratios in `ratio_margin_score` are heuristics motivated by the same scale-invariance principle.

---

## 3. Living-World Updating ($dK/dt \neq 0$) Behind a Frozen Procrustes Compass $R_0$

We evaluate living-world dynamics on the CounterFact world graph across five 7B–9B LLMs (`n_tr = 900` anchors, `n_ho = 629` held-out entities, `D = 256`, `D_proj = 192`).

### 3.1 Zero-Drift Frozen-Bath Online Insertion & Sub-Millisecond Throughput

Holding anchor bath $Z_0 \in (S^{D-1})^{N_0}$ immutable embeds arriving rows $k_{\text{new}} \in \mathbb{R}^{N_0}$ strictly row-wise via closed-form $P_{\text{op}}$ (`insert_online_nystrom`) or single-oscillator ODE relaxation (`insert_online_frozen_bath`, `insert_online_burg_lohe`):
- **Raw Insertion vs. Transductive Oracle (`results_online_insertion_bench.json`, `900` anchors, `1,775` insertions):** Closed-form Nyström runs in **`0.0215 ms/entity`** (`0.0` drift, `59.33%` 5-LLM Top-10); Frozen-Bath Lohe (`T = 20`) runs in **`0.6019 ms/entity`** (`0.0` drift, basin uniqueness `cos = 0.999834`, `min cos = 0.9648`, `55.93%` Top-10 at `T = 20` and `57.01%` at `T = 200`), matching full transductive recomputation (`n = 25`, `979.0 ms/entity`, `0.0374` anchor drift) to **`cos = 0.9977`** (`min cos = 0.9857`) at **`1,626.6×` speedup**.
- **Integrated `LivingPlatonicManifold` Gate (`results_living_manifold_surprise_5llm.json`, `900` anchors, `629` streamed incl. `5` isolated zero-pull items with `is_isolated=True`, `D = 256`, `active_rank = 256/256`, single-thread pinned BLAS, median of 5 interleaved trials):** Anchor fit takes `0.2489 s`. All three streaming modes (`frozen_resolvent`, `frozen_burg_ode`, `frozen_nematic_ode`) verify **exact `0.0` anchor drift** and **exact `0.0` batch-composition inter-query drift**. Including the exact $O(D^2)$ Sherman–Morrison precision update, `frozen_resolvent` runs at **`0.1562 ms/item`** batch (`[0.1502, 0.1711]`) and **`0.2055 ms/item`** single-item (`[0.2012, 0.2157]`), while 40-step ODE batch modes run at `0.2480 ms/item` (`frozen_burg_ode`) and `0.2461 ms/item` (`frozen_nematic_ode`). After `629` FP64 updates, Matrix Determinant Lemma error is **`0.00e+00`** (`logdet_0 = 379.236229`, `total_logdet_gain = 99.635073`) and `‖S_T P_T − I‖_F = 2.287e-14`.

### 3.2 Controlled 5-Seed Streaming Knowledge Acquisition (`30% → 100%`)

Revealing `30% → 40% → 50% → 65% → 80% → 100%` of train-only vocabulary across 5 seeds behind $R_0$ **frozen at `30%`** (`results_adiabatic_ablation_5seed.json`, harmonized `query_steps = 40`, two-sided Holm-9 on `C = 118` objects and `C = 12` relations) exposes confound `P0-1`: comparing tracked anchors with `100%` rows against a stale `30%` baseline conflates fresh query information with anchor movement. Explicit **frozen-$t = 0$-anchor + fresh-row controls** and the reverse **tracked-anchor + stale-row control** cleanly separate both effects (Tables 1–2, Figure 1A).

| System (`5` seeds, `n_ho = 629`, Frozen $R_0$ at `30%`) | Top-10 (Mean ± SD) | `frame_cos` | 1-Shot Step |
|---|---:|---:|---:|
| `fresh_eigh_signfixed` (recomputed `eigh`, sign-fixed) | **2.22% ± 1.52%** | `0.0418` | `1.005 s` |
| `nematic_g10_adiabatic` (fixed $\gamma = 10$ ODE) | 46.37% ± 0.35% | `0.9525` | `0.669 s` |
| `ctrl_tracked_burg_stale_rows` *(tracked + stale)* | 48.72% ± 1.15% | — | — |
| `frozen_res_t0_stale` (stale anchors + stale rows) | 49.68% ± 1.20% | — | — |
| `eigh_chained_stitch` (chained stitch) | 55.91% ± 0.78% | — | — |
| `burg_a1_adiabatic` (local Burg ODE, zero `eigh`) | 56.92% ± 0.33% | `0.8945` | `1.071 s` |
| `eigh_direct_stitch_Z0` (direct stitch to `Z_0`) | 57.06% ± 0.85% | — | — |
| **`ctrl_frozen_res_t0_fresh_rows`** *(frozen `P_op` + fresh)* | **57.24% ± 0.36%** | — | — |
| **`ctrl_frozen_nem_auto_t0_fresh`** *(frozen Nem + fresh)* | **57.77% ± 0.59%** | — | — |
| **`ctrl_frozen_burg_t0_fresh_rows`** *(frozen Burg + fresh)* | **57.86% ± 0.65%** | — | — |
| **`nematic_auto_adiabatic`** ($\gamma(t) = \mathrm{Tr}(K_+(t))$ ODE) | **57.93% ± 0.58%** | `0.9155` | `0.976 s` |
| *REF: Train-only refit of $R$ at `100%`* | *59.78% ± 0.00%* | — | — |

*Table 1: Five-seed streaming ablation (`results_adiabatic_ablation_5seed.json`; single-shot step times descriptive only).*

| Contrast (Two-Sided Holm-9) | $\Delta$ (pp) | Object CI95 (`C = 118`) | `p_holm9 (obj / rel)` |
|---|---:|---|---:|
| `ctrl_frozen_res_fresh` vs. `frozen_stale` | **+7.55** | `[+5.99, +8.85]` | **`≤0.0009 / 0.0189`** |
| `burg_tracked` vs. `ctrl_frozen_burg_fresh` | **-0.95** | `[-1.60, -0.36]` | **`0.0336` / `0.1086` ns** |
| `ctrl_tracked_burg_stale` vs. `frozen_stale`† | **-0.96** | `[-1.72, -0.33]` | **`0.0308 / 0.0462`** |
| `nem_auto_tracked` vs. `ctrl_frozen_na_fresh` | `+0.16` | `[-0.51, +0.68]` | `1.0000 / 1.0000` |
| `burg_tracked` vs. `eigh_direct_stitch_Z0` | `-0.15` | `[-1.31, +0.81]` | `1.0000 / 1.0000` |
| `burg_tracked` vs. `nem_g10_tracked` | **+10.55** | `[+7.33, +14.26]` | **`≤0.0009 / 0.0189`** |
| `nem_auto_tracked` vs. `burg_tracked` | `+1.01` | `[+0.32, +1.57]` | `0.0630 / 0.8209` |

*Table 2: Core Holm-9 contrasts (`C = 118` objects / `C = 12` relations; remaining two contrasts `burg_tracked vs. ctrl_frozen_res_fresh`: `-0.32 pp, p = 1.00` and `vs. eigh_chained_stitch`: `+1.01 pp, p = 0.3268 / 1.00`). † Compares tracked-Burg stale against a Resolvent stale baseline (`49.69%` pooled); against a like-for-like frozen-Burg stale baseline (`50.02%`), the prior R2-7 audit measured `-1.30 pp` (CI `[-1.70, -0.85]`).*

1. **Fresh `eigh` collapses:** Sign-canonicalized `fresh_eigh_signfixed` drops to **`2.22% ± 1.52%`** (`frame_cos = 0.0418`) from crossing-eigenvalue subspace rotations (§2.3).
2. **Frozen-bath fresh-row insertion drives virtually the entire gain:** Passing fresh `100%` rows into frozen $t = 0$ `P_op` gains **`+7.55 pp`** (`57.24%` vs. `49.68%` seed-mean / `49.69%` pooled cluster baseline, `p_holm9 ≤ 0.0009` obj / `0.0189` rel), recovering **`75%`** of the `49.68% → 59.78%` refit gap with zero `eigh`, zero ODE, and `0.0` drift; 40-step frozen-bath ODEs recover **`~80–81%`** (`57.86%` Burg, `57.77%` Nematic Auto) with `0.0` drift.
3. **Burg drift cost vs. `nematic_auto_adiabatic` tie:** Moving Burg anchors behind frozen $R_0$ costs **`-0.95 pp`** (`p_holm9 = 0.0336` obj / `0.1086` rel ns). In the reverse stale control, tracked-Burg stale trails `frozen_res_t0_stale` by `-0.96 pp` (`p_holm9 = 0.0308 / 0.0462`), and trails a like-for-like frozen-Burg stale baseline (`50.02%`) by **`-1.30 pp`** (prior audit `R2-7`, CI `[-1.70, -0.85]`). Meanwhile `nematic_auto_adiabatic` (`57.93%`) ties its frozen control (`+0.16 pp`, `p_holm9 = 1.00`) and beats fixed-$\gamma = 10$ (`46.37%`) by **`+11.56 pp`** (`burg_a1_adiabatic` beats fixed-$\gamma = 10$ by **`+10.55 pp`**, `p_holm9 ≤ 0.0009`, tying `eigh_direct_stitch_Z0`).

### 3.3 Regime B: Cross-View Homotopy ($K_{\text{wk}} \to K_{\text{wd}}$, `s = 0.10 → 0.90`)

Linearly deforming Wikipedia (`K_wk`) into Wikidata (`K_wd`) behind $R_0$ frozen at `s = 0.10` (`results_adiabatic_gauge_tracking_5llm.json`, single descriptive run; Table 3, Figure 1B) shows `FreshSign` collapsing immediately (`11.07%` at `s = 0.20`, `5.36%` mean after `t0`), mild blending (`s ∈ [0.20, 0.40]`) lifting all stable arms above `FrozStale` (`59.65% → 60.51%–61.65%`), and stale `FrozStale` beating all adaptive arms once `s ≥ 0.60` (by `14.09 pp` at `s = 0.90`) because pure `K_wd` (`34.09%` audit refit) aligns more weakly to the 5 LLMs than pure `K_wk` (`57.23%`). Among arms receiving shifted $K(s)$ rows, `BurgODE` attains the highest after-`t0` mean (`56.73%`, `frame_cos = 0.9824`, `CKA = 0.9629`).

| Step | `FrozStale` | `CtrlResFr` | `CtrlBrgFr` | `FreshSign` | `ChStitch` | `DirStZ0` | `BurgODE` | `BurgCos` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `s=0.10` | 59.65% | 59.65% | 60.29% | 59.65% | 59.65% | 59.65% | 60.29% | 0.9922 |
| `s=0.20` | 59.65% | 61.34% | 61.30% | 11.07% | 61.08% | 61.08% | 61.34% | 0.9854 |
| `s=0.40` | 59.65% | 60.60% | 60.51% | 5.72% | 61.05% | 60.95% | 61.56% | 0.9845 |
| `s=0.60` | 59.65% | 56.06% | 56.47% | 6.58% | 57.11% | 56.47% | 58.25% | 0.9824 |
| `s=0.80` | 59.65% | 48.30% | 49.09% | 1.37% | 49.32% | 48.20% | 50.59% | 0.9792 |
| `s=0.90` | 59.65% | 44.01% | 44.23% | 2.38% | 44.26% | 43.02% | 45.56% | 0.9778 |
| **After-`t0`** | **59.65%** | 55.34% | 55.64% | 5.36% | 56.06% | 55.50% | 56.73% | 0.9824 |

*Table 3: Regime B cross-view homotopy checkpoints (`results_adiabatic_gauge_tracking_5llm.json`; full 9-step curve in Figure 1B).*

![Figure 1: Living-world updating behind a frozen Procrustes compass](figures/fig1_living_world_frozen_bath_vs_eigh.png)

*Figure 1: Living-world updating ($dK/dt \neq 0$) behind frozen $R_0$. **Panel A:** 5-seed streaming (`30% → 100%`, mean ± SD). **Panel B:** Regime B cross-view homotopy (`K_wk → K_wd`, all 9 steps).*

---

## 4. Strictly Causal Sequence Physics: Sherman–Morrison vs. Running-Sum Nematic

We next test §2's causal sequence operators (`causal_prefix_nematic_force`, `causal_sherman_morrison_resolvent_force`, `causal_sherman_morrison_rollout`) on depth-64 anti-collapse and zero-NN MQAR (`results_causal_sherman_morrison_burg.json`, single-thread pinned BLAS).

### 4.1 Exact FP64/FP32 Invariants, Gate 0 Causality & Depth-64 Anti-Collapse

- **FP64 Invariants (`T = 64, D = 32`):** Using §2.1's 0-based posterior precision $P_{t+1} = S_{t+1}^{-1} = (S_t + z_t z_t^\top)^{-1}$, dense inverse fidelity is `‖S_{t+1} P_{t+1} − I‖_F ≤ 4.64e-15`, exact vector pull is `‖P_{t+1} z_t − u_t/(1+q_t)‖ ≤ 4.86e-16`, Matrix Determinant Lemma telescoping error is **`0.0`** (total log-det gain $\sum I_t = 46.4582\text{ nats}$, corresponding to `23.2291 nats` Gaussian Kalman mutual information $\frac{1}{2}\sum I_t$; `min_denom = 1.4912 ≥ 1`), and spherical tangent Resolvent–Huber equivalence is **`2.78e-16`**.
- **FP32 Drift & Gate 0 Causality:** FP32 inverse drift `‖S_T P_T − I‖_F` stays at `2.5e-6` (`T = 64, 128`) and `2.7e-6` (`T = 512`). Perturbing future tokens $\tau > t$ across `S = 16` steps yields **`0.0e+00`** prefix leakage in FP64 and FP32 for both `burg` and `huber`.
- **Depth-64 Anti-Collapse (`D = 32`):** Attractive-only attention ($\gamma = 0$) collapses `PR` from `14.04 → 1.00` (`7.1%` retention), while running-sum nematic ($\gamma = 8.0$: `29.99`), Burg ($\alpha = 1.0$: `30.61`), and Huber SM ($\gamma = 8.0, \varepsilon_0 = 80$: `29.89`) stabilize high rank indefinitely.

### 4.2 Low-Rank MQAR & Honest `P0-2` Speed Law

| Method (Single-Shot Pinned BLAS) | `m=16, D=32` `@S16/@S32` (time) | `m=32, D=64` `@S16/@S32` (time) | `m=48, D=128` `@S16/@S32` (time) |
|---|---|---|---|
| `attractive_only` ($\gamma = 0$) | `6.25% / 6.50%` (`0.93s`) | `3.62% / 3.12%` (`3.11s`) | `2.08% / 2.22%` (`8.13s`) |
| `causal_nem_run_g=4.0` *(running sum)* | `88.50% / 39.50%` (**`1.18s`**) | `74.50% / 86.62%` (**`3.30s`**) | `35.42% / 74.31%` (**`6.71s`**) |
| `causal_nem_run_g=8.0` *(running sum)* | `88.50% / 21.50%` (**`1.20s`**) | `83.63% / 82.37%` (**`3.41s`**) | `48.75% / 81.81%` (**`7.71s`**) |
| `causal_nem_cumsum_g=8.0` *(legacy)* | `88.50% / 21.50%` (`3.46s`) | `83.63% / 82.37%` (`17.68s`) | `48.75% / 81.81%` (`44.27s`) |
| `causal_burg_a=1.0_e0.5` *(small ridge)* | `11.50% / 13.50%` (`1.89s`) | `3.38% / 4.00%` (`4.44s`) | `1.11% / 1.25%` (`8.88s`) |
| `huber_sm_g=8.0_e=20` *(fixed $\gamma=8$)* | `89.50% / 31.50%` (`1.55s`) | `69.63% / 81.13%` (`4.35s`) | `22.08% / 39.58%` (`9.14s`) |
| `huber_sm_g=8.0_e=40` | `89.25% / 25.75%` (`1.76s`) | `78.75% / 85.50%` (`3.55s`) | `37.08% / 72.08%` (`8.97s`) |
| `huber_sm_g=8.0_e=80` | `88.75% / 23.50%` (`2.10s`) | `81.63% / 83.75%` (`3.87s`) | `44.03% / 78.19%` (`9.11s`) |
| `huber_sm_g=8.0_e=120` | `88.50% / 23.25%` (`1.57s`) | `82.63% / 83.00%` (`3.93s`) | `45.69% / 79.31%` (`10.72s`) |
| `huber_sm_g=8.0_e=240` | `88.50% / 22.50%` (`1.60s`) | `83.25% / 82.87%` (`4.47s`) | `47.78% / 80.56%` (`9.49s`) |

*Table 4: Zero-NN causal MQAR recall and single-shot single-thread wall-clock time (`results_causal_sherman_morrison_burg.json`; single-shot timings reflect background load noise, e.g. `m=48` nematic `γ=4` at `6.71s` vs. attractive-only `8.13s`).*

1. **Small-Ridge Burg Failure:** At $\varepsilon_0 = 0.5$, `causal_burg_a=1.0_e0.5` keeps high `PR_S32` (`26.85 / 53.55 / 94.37`) yet collapses recall to **`11.50% / 3.38% / 1.11%`** (`@S16`) and **`13.50% / 4.00% / 1.25%`** (`@S32`): when $\varepsilon_0 \ll 1$, $h_{\varepsilon_0}(\lambda) \approx 1$ repels isolated key-value pairs nearly as strongly as the shared collapse cone while leaving orthogonal noise unpenalized.
2. **Large-Ridge Huber $\to$ Nematic Limit & Over-Deepening Caveat:** Sweeping $\varepsilon_0 \in \{20, 40, 80, 120, 240\}$ at $\gamma = 8.0$ monotonically recovers running-sum nematic (`m = 48, @S32`: **`39.58% → 72.08% → 78.19% → 79.31% → 80.56%`** vs. `81.81%`; Figure 2A). Candidly, on `m = 16, D = 32`, extending depth from `S = 16` (`88.50%–89.50%`) to `S = 32` degrades accuracy to `21.50%–39.50%` across both nematic and Huber SM (whereas `m = 48, D = 128` keeps rising from `48.75% @S16` to `81.81% @S32`).
3. **Honest `P0-2` Speed Law (Figure 2B):** Comparing against fair $O(T D^2)$ running-sum nematic (`causal_prefix_nematic_force`, `1.20s / 3.41s / 7.71s`) instead of legacy `(T, D, D)` `cumsum` (`44.27s` at `m = 48`) reverses the speed claim: in the pinned JSON, running-sum nematic beats Huber Sherman–Morrison medians (`1.60s / 3.93s / 9.14s`) at every tier by **`1.33× / 1.15× / 1.19×`** (cell ratios **`1.04–1.75×`**; an independent interleaved prior-audit benchmark measured `1.30–1.42×`), while Huber SM is `4.1–4.9×` faster than legacy `cumsum` (`5.7×` for running-sum nematic at `m = 48`). Use running-sum nematic for pure anti-collapse; use Sherman–Morrison specifically when $P_t$ and information gains $I_t$ are also needed.

![Figure 2: Causal Huber Sherman-Morrison limit and honest wall-clock scaling](figures/fig2_causal_huber_sherman_morrison_limit.png)

*Figure 2: Causal sequence physics (`results_causal_sherman_morrison_burg.json`). **Panel A:** Large-ridge Huber SM convergence (`ε₀ = 20..240`) from small-ridge Burg failure (`ε₀ = 0.5`) to running-sum nematic (`m = 48, D = 128`). **Panel B:** Honest wall-clock comparison (`causal_nem_run` vs. `huber_sm` vs. legacy `cumsum`).*

---

## 5. `LivingPlatonicManifold`: Active Anchor Selection vs. OOD Boundaries

`zero_nn.LivingPlatonicManifold` (`zero_nn v0.4.0`, `zero_nn/living_manifold.py`) integrates four analytical anchor geometries (`"tikhonov_resolvent"` default, `"tikhonov_heat_kernel"`, `"burg_logdet_lohe"`, `"nematic_lohe_auto"`), `water_filling_diagnostics`, explicit `active_rank` reporting, dual conditioning guards (`min_safe_ridge`, `min_safe_delta`), read-only `Z_anchors` / `P_op` / `P_init`, frozen rigid compass (`attach_compass` / `project_to_compass`), zero-drift `ingest` / `ingest_batch` with exact $O(D^2)$ Sherman–Morrison surprise updates, greedy D-optimal selection (`select_max_surprise_subset`, $O(N D^2 + k(N D + D^2))$ plus $\lfloor k/64\rfloor N D^2$ periodic exact refresh), and scale-invariant probing (`ratio_margin_score`, `scale_invariant_sep_ratio`).

### 5.1 Confirmed Win: Zero-NN D-Optimal Active Anchor Selection Across Five Real LLMs

Given `n_tr = 900` unlabeled pure-physics anchors and budget $N \in \{16, 32, 64, 128, 256\}$ for calibrating $R_0 \in O(64)$ across five real LLMs (`n_ho = 629`, `C = 118` held-out object clusters, 10 paired seeds `20260..20269`—which randomize the initial seed element for greedy `SM` and `FPS` as well as sampling draws for stochastic controls—unified two-sided `Holm-20` per protocol; `results_living_manifold_surprise_5llm.json`), `select_max_surprise_subset` operates strictly on the pure-physics top-64 PCA chart $Z_{p,64} \in (S^{63})^{900}$—**touching zero LLM activations or labels during selection**—and greedily maximizes $\log\det(\varepsilon_0 I_{64} + Z_{p,S}^\top Z_{p,S})$.

We compare against four fair, chart-matched 10-seed baselines on `Zp64` (`random_uniform`, without-replacement `leverage_sampling_zp64`, $D^2$ `kmeanspp_zp64`, greedy k-center `farthest_point_cosine`), plus deterministic top-$k$ leverage controls (`Holm-15`) and ambient `Z256` ablations under two protocols (full `N = 900` ref: `Top-1 = 9.76%`, `Top-10 = 48.68%`, `MRR = 0.2202`):
- **Protocol B1 (E7b-exact Unpaired PCA `d_proj = 64` + `N` labeled pairs):** Unpaired SVD on all `900` vectors, then `orthogonal_procrustes` on the `N` selected pairs. Primary inference focuses on well-posed `N ∈ {64, 128, 256}` (`N = 16, 32 < 64` are underdetermined; all 5 budgets appear in Figure 3A).
- **Protocol B2 (Pure Labeled-Only `attach_compass`, zero unlabeled `H_tr`):** Fits both PCA charts and $R_0$ strictly from the `N` labeled pairs, clamping `d_eff = min(64, N − 1) = 15, 31, 63, 64, 64`.

| `N` (B1 $\rho_{\text{ld,T10}}$) | Method (`Zp64`) | B1 Top-10 (%) | B1 MRR | $\log\det$ | B2 Top-10 (%) |
|---:|---|---:|---:|---:|---:|
| `64` (**`0.9597`**) | `random_uniform` | `23.49 ± 2.00` | `0.1037` | `36.65` | `23.55 ± 1.70` |
| `64` | `leverage_sampling_zp64` | `25.28 ± 1.13` | `0.1122` | `37.39` | `24.87 ± 1.41` |
| `64` | `kmeanspp_zp64` | `24.17 ± 2.35` | `0.1070` | `37.35` | `23.30 ± 2.55` |
| `64` | `farthest_point_cosine` | `26.73 ± 1.13` | `0.1184` | `40.57` | `27.59 ± 2.24` |
| `64` | **`max_surprise_sm_eps1`** / `eps10` | `28.82` / **`29.18`** | `0.1276` / **`0.1297`** | **`41.80`** | `28.19` / **`28.41`** |
| `128` (**`0.8881`**) | `random_uniform` | `31.99 ± 1.20` | `0.1405` | `61.81` | `27.73 ± 1.71` |
| `128` | `leverage_sampling_zp64` | `33.65 ± 1.13` | `0.1503` | `63.98` | `30.60 ± 1.29` |
| `128` | `kmeanspp_zp64` | `33.06 ± 0.92` | `0.1463` | `63.74` | `28.61 ± 1.28` |
| `128` | `farthest_point_cosine` | `33.15 ± 1.12` | `0.1473` | `65.46` | `26.98 ± 1.18` |
| `128` | **`max_surprise_sm_eps1`** / `eps10` | `36.34` / **`36.79`** | `0.1618` / **`0.1642`** | **`68.64`** | `31.83` / **`31.97`** |
| `256` (`0.6923`) | `random_uniform` | `39.17 ± 1.32` | `0.1755` | `95.98` | `32.07 ± 1.32` |
| `256` | `leverage_sampling_zp64` | `40.26 ± 0.86` | `0.1815` | `98.97` | `33.65 ± 1.17` |
| `256` | `kmeanspp_zp64` | `40.08 ± 0.85` | `0.1771` | `96.28` | `31.89 ± 1.24` |
| `256` | `farthest_point_cosine` | `39.57 ± 0.90` | `0.1779` | `96.26` | `27.80 ± 1.91` |
| `256` | **`max_surprise_sm_eps1`** / `eps01` | `41.49` / **`41.74`** | `0.1888` / **`0.1901`** | `101.97` | `34.23` / `34.52` |

*Table 5: Well-posed active anchor selection (`results_living_manifold_surprise_5llm.json`, 10 seeds; `SM(1.0)` SDs: `±1.66, ±0.70, ±0.54` B1 and `±1.94, ±1.37, ±1.38` B2; `SM(10)` reaches `34.63%` B2 at `N=256`; `SM(0.1)` hits `28.77%` B2 at `N=64`). Underdetermined `N=16, 32`: `FPS` edges `SM(1.0)` at `N=16` (`11.04%` vs. `9.85%` B1; `11.11%` vs. `10.76%` B2), while `SM(1.0)` leads at `N=32` (`18.64%` vs. `15.66%` random / `18.26%` FPS B1; `19.11%` vs. `15.29%` / `17.71%` B2).*

| Contrast (`SM(1.0)` minus Control, `C = 118`) | B1 $\Delta$ [95% CI] (`p_holm20`) | B2 $\Delta$ [95% CI] (`p_holm20`) |
|---|---|---|
| `N=64` vs. `random_uniform` | **`+5.33 [+3.50, +7.50]` (`≤0.0020`)** | **`+4.65 [+2.62, +6.88]` (`0.0057`)** |
| `N=64` vs. `leverage_sampling_zp64` | **`+3.54 [+1.74, +5.69]` (`0.0032`)** | **`+3.32 [+1.38, +5.48]` (`0.0136`)** |
| `N=64` vs. `kmeanspp_zp64` | **`+4.65 [+2.75, +7.10]` (`≤0.0020`)** | **`+4.89 [+2.47, +7.72]` (`≤0.0020`)** |
| `N=64` vs. `farthest_point_cosine` | `+2.09 [+0.65, +3.85]` (`0.1155`, `p2s=0.0105`) | `+0.60 [-1.04, +2.24]` (`1.0000`) |
| `N=128` vs. `random_uniform` | **`+4.35 [+2.80, +6.00]` (`≤0.0020`)** | **`+4.10 [+2.07, +6.11]` (`0.0136`)** |
| `N=128` vs. `leverage_sampling_zp64` | **`+2.69 [+1.29, +4.15]` (`0.0032`)** | `+1.23 [-0.36, +2.99]` (`0.9505`) |
| `N=128` vs. `kmeanspp_zp64` | **`+3.28 [+1.82, +5.08]` (`≤0.0020`)** | `+3.21 [+0.72, +5.80]` (`0.1620`) |
| `N=128` vs. `farthest_point_cosine` | **`+3.20 [+1.61, +5.22]` (`0.0032`)** | **`+4.85 [+2.49, +7.43]` (`0.0057`)** |
| `N=256` vs. `random_uniform` | **`+2.32 [+0.90, +3.91]` (`0.0182`)** | `+2.15 [-0.27, +4.71]` (`0.9455`) |
| `N=256` vs. `farthest_point_cosine` | `+1.92 [-0.17, +4.08]` (`0.5010`) | **`+6.43 [+2.90, +10.27]` (`0.0280`)** |

*Table 6: Unified `Holm-20` object-cluster contrasts (`C = 118`, `10,000` perms). On B2, `SM(1.0)` also reaches Holm-20 significance at `N=16` vs. `kmeanspp_zp64` (`+2.43 pp, p = 0.0286`) and `N=32` vs. `leverage_sampling_zp64` (`+4.23 pp, p = 0.0180`).*

- **5/5 LLM Sweep:** At `N = 128` (B1), `SM(1.0)` (`36.34%`; `SM(10) = 36.79%`) beats **all four** fair baselines (`p_holm20 ≤ 0.0032`) and wins on **5/5 LLMs** (`Llama-3-8B: 41.13%`, `Qwen2.5-7B: 31.11%`, `Gemma-2-9B: 39.29%`, `Mistral-7B: 38.33%`, `Falcon3-7B: 31.86%`). At `N = d = 64`, `SM(1.0)` (`28.82%`, **5/5 LLMs**) beats random, leverage sampling, and k-means++ (`p_holm20 ≤ 0.0032`), landing within `3.17 pp` of `128` random anchors (`31.99%`).
- **Dispersion & Top-$k$ Leverage Failures:** Under labeled-only Protocol B2, `farthest_point_cosine` regresses *below random* at `N = 128` (`26.98%` vs. `27.73%`; SM `+4.85 pp`, `p_holm20 = 0.0057`) and `N = 256` (`27.80%` vs. `32.07%`; SM `+6.43 pp`, `p_holm20 = 0.0280`). Separately, deterministic top-$k$ leverage controls (`leverage_zp64_topk_det`, `leverage_spectral_topk_det`, `leverage_ridge_topk_det`) cluster on extreme outliers: on **Protocol B1** they trail `SM(1.0)` by `8.39–11.90 pp` at `N = 64, 128` (all `p_holm15 ≤ 0.0055`), and on **Protocol B2** by `6.55–13.76 pp` (all `p_holm15 ≤ 0.0259` except `N = 128` ridge, `p_holm15 = 0.0630`, ns).
- **Chart Alignment & Log-Det Rank-Order Alignment ($\rho = 0.9597$):** Selecting in ambient `Z256` (`ablation_sm_eps1_Z256`: `24.32%` at `N = 64`, `34.11%` at `N = 128`) loses `4.50 pp` at `N = 64` vs. chart-aligned `Zp64` (`28.82%`). Across all 12 method means (including three closely spaced `SM` ridge variants), $\log\det(I_{64} + Z_{p,S}^\top Z_{p,S})$ rank-correlates strongly with held-out 5-LLM Top-10 at **Spearman $\rho = 0.9597$ (`N = 64`, nominal $p = 1.0 \times 10^{-6}$)** and **`0.8881` (`N = 128`)** (`0.8662` at `N = 16`, `0.9072` at `N = 32`, `0.6923` at `N = 256`; Figure 3B). *(Conditioning caveat: small eigen-gaps allow 1-ULP input perturbations to shift individual cells by up to `~0.84 pp` on B1 and `~1.48 pp` on B2, while all 16 Holm-20 significant primary contrasts remained significant; exact bit-identical determinism was verified across `PYTHONHASHSEED = 0` and `777`.)*

![Figure 3: Zero-NN D-optimal active anchor selection and log-det alignment](figures/fig3_active_anchor_doptimal_and_logdet.png)

*Figure 3: Zero-NN active anchor selection across 5 real LLMs (`results_living_manifold_surprise_5llm.json`, 10 seeds). **Panel A:** Protocol B1 Top-10 (%) vs. budget `N` (mean ± SD; shaded `N < 64` underdetermined). **Panel B:** Subset log-det volume vs. 5-LLM Top-10 across all 12 method means at `N = 64` (Spearman $\rho = 0.9597$).*

### 5.2 Honest Boundary: Static & Online OOD Surprise and Scale-Invariant Probing

On 4-fold leave-one-domain-out world-graph splits (`Exp A1`, `dim = 128`, `active_rank = 128/128`, `0` subject overlap, cluster bootstrap `B = 2,000`, `Holm-12`; `results_living_manifold_surprise_5llm.json`), static Sherman–Morrison surprise $I_{\text{static}}(z) := \log(1 + z^\top P_{\text{anc}} z)$ reveals a clear domain boundary (Table 7):

| Domain (`n_anc/n_id/n_ood`) | `SM_st(1)` | `SM_st(10)` | `SM_on(150p)` | `1-NN` | `10-NN` | `RawKer` | `RawDeg` | `DiD_pm` (OOD−ID) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `D2_countries` (`616/427/202`) | `0.5892` | `0.5996` | `0.4997` | `0.6907` | **`0.6999`** | `0.6172` | `0.6428` | `+0.0054 ± 0.0008` |
| `D3_cities` (`806/566/63`) | `0.7220` | **`0.7348`** | `0.5593` | `0.5048` | `0.6242` | `0.4171` | `0.5953` | `+0.0094 ± 0.0005` |
| `D4_languages` (`514/363/266`) | `0.5150` | `0.5097` | `0.2942` | **`0.6290`** | `0.5496` | `0.5430` | `0.4464` | `+0.0274 ± 0.0016` |
| `D5_products`† (`777/539/90`) | `0.6461` | `0.6402` | `0.4254` | `0.5688` | `0.5752` | `0.5787` | **`0.6676`** | `+0.0191 ± 0.0009` |
| **4-Fold Macro Mean** | `0.6181` | **`0.6211`** | `0.4446` | `0.5983` | `0.6122` | `0.5390` | `0.5880` | **4/4 positive** |

*Table 7: World-graph LODO OOD AUROC (including `RawDeg = raw_knn_degree_novelty`) and 150-permutation position-matched online adaptation. † `D5_products` has `C_ood = 8 < 15` (bootstrap anti-conservative; no static contrast significant).*

- **Static OOD & External Molecular Boundary:** `SM_st(1)` macro AUROC (`0.6181` vs. `0.6122` 10-NN, `0.5983` 1-NN, `0.5880` raw k-NN degree, `0.5390` raw kernel) wins strongly on `D3_cities` over 1-NN (`0.7220` vs. `0.5048`, `p_holm12 ≤ 0.0060`) and raw kernel (`0.4171`, `p_holm12 ≤ 0.0060`)—while trending ahead of 10-NN (`0.6242`, `p_holm12 = 0.3113`, ns)—where unseen cities overlap countries in raw TF-IDF yet occupy under-populated spectral directions, but trails on `D2_countries` (`0.5892` vs. `0.6999` 10-NN, `p_holm12 = 0.0400`) and `D4_languages` (`0.5150` vs. `0.6290` 1-NN, `p_2s = 0.0245`, `p_holm12 = 0.1959`), and trails `raw_knn_degree_novelty` on `D5_products` (`0.6461` vs. `0.6676`). Crucially, on a separate 2D ChEMBL drug holdout (full analysis in `../../results/FINDINGS_LIVING_MANIFOLD_ENGINE_2026-11-29.md`; molecular geometry in Paper 2, `../02_3d_molecular_resonance/`), pure `raw_kernel_novelty` decisively beat projected-sphere `sm_static` (`0.8626` vs. `0.6253` macro AUROC) because degree-normalized resolvent projection discards raw similarity magnitude.
- **Online Assimilation vs. Adaptation:** Updating $P_{t-1}^{\text{stream}}$ lowers global static AUROC on `100%` of 150 stream permutations (`0.4446` macro; `SM_st − SM_on ∈ [+0.0895, +0.2208]`) as repeat OOD arrivals are assimilated via Loewner contraction. Under a stream-position-matched ID control (`DiD_pm`, head/tail positions matched within `≤ 1.2` steps), excess first-arrival OOD decay is positive (`> 6 SE`) on all `4/4` world-graph folds (`+0.0054` to `+0.0274`; and `3/4` on the external drug holdout), confirming modest online adaptation rather than static OOD separation.
- **Scale-Invariant Active Probing (`Exp A3`):** Across `628` seen-domain 5-LLM items (`5` domains), nearest-centroid domain accuracy is `75.16%`, cosine `ratio_margin_score` achieves **`0.7780` AUROC** for correctness prediction, and maximum positive scale-invariance error (`7.3 * z`, `0.19 * centroids`) is **`4.441e-16`**.

---

## 6. Engineering Rulebook, Falsified Claims, & Reproducibility

| Task | Recommended Operator (`zero_nn v0.4.0`) | Verified Property & Caveat |
|---|---|---|
| Living graph behind frozen $R_0$ | `LivingPlatonicManifold("tikhonov_resolvent")` + `frozen_resolvent` | `0.0` drift; `75%` refit recovery (`+7.55 pp` in 5-seed streaming; `0.156–0.206 ms/item` in engine gate); 40-step ODEs hit `~80–81%` (`~0.25 ms/item`). |
| Anchors must track $K(t)$ | `nematic_auto_adiabatic` or `eigh_direct_stitch_Z0` | `57.93%` / `57.06%`; avoids `fresh_eigh_signfixed` collapse (`2.22%`) and Burg's `-0.95 pp` drift cost. |
| Causal anti-collapse only | `causal_prefix_nematic_force` / `causal_nematic_lohe_rollout` | `0.0e+00` causality; faster than Huber SM medians at every tier (`1.33×/1.15×/1.19×` JSON; `1.30–1.42×` prior interleaved audit); avoid over-deepening `m=16 @S32`. |
| Causal sequence + $P_t, I_t$ | `causal_sherman_morrison_resolvent_force(..., mode="huber", eps_0>=80)` | `0.0` FP64 telescoping & `0.0e+00` causality (library default `eps_0=60`; tested grid `20..240`); avoid small-ridge `burg` ($\varepsilon_0=0.5$) on low-rank recall. |
| Minimal anchors (`N ≈ d..2d`) | `select_max_surprise_subset(Zp_d, k=N, eps0=1..10)` **on `Zp_d`** | Zero target labels; sweeps all 4 controls on 5/5 LLMs at `N = 128` (`p_holm20 ≤ 0.0032`); $\rho = 0.9597$ (`N = 64`). Never select on `Z256` (`-4.50 pp`). |
| Static OOD novelty | **Retain `raw_kernel_novelty` + `is_isolated`** alongside $I_{\text{static}}$ | $I_{\text{static}}$ detects spectral-subspace novelty (`D3_cities: 0.7220`) but loses to raw kernel when resolvent discards magnitude. |
| Margin ranking | `ratio_margin_score` & `scale_invariant_sep_ratio` | `0.7780` correctness AUROC on 628 seen-domain items; `4.441e-16` max scale error. |

**Falsified or Scoped-Back Hypotheses:** (1) Sign-fixed fresh `eigh` behind frozen $R_0$ collapses (`2.22%`, `frame_cos = 0.0418`). (2) Confound `P0-1`: fresh query rows into a frozen $t = 0$ bath explain `75%–81%` of the refit gap (`+7.55 pp`), leaving zero net gain for moving Burg anchors. (3) Tracking Burg anchors behind frozen $R_0$ costs `-0.95 pp` (`p_holm9 = 0.0336` obj; reverse stale `-0.96 pp` vs. Resolvent stale, `-1.30 pp` like-for-like vs. frozen-Burg stale). (4) Small-ridge causal Burg ($\varepsilon_0 = 0.5$) collapses MQAR (`1.11%–13.50%`) despite high `PR`, and rolling `m = 16` to `S = 32` degrades recall (`88.50% → 21.50%–39.50%`). (5) Reversal `P0-2`: fair $O(T D^2)$ running-sum nematic beats Huber SM medians at every tier (`1.33× / 1.15× / 1.19×` in the pinned JSON; `1.30–1.42×` in an interleaved prior audit). (6) Static projected-sphere $I_{\text{static}}$ is not a universal OOD detector (`0.6181` world-graph macro AUROC; online `0.4446`; raw kernel wins `0.8626` vs. `0.6253` on the external 2D drug holdout).

**Reproducibility:** Running `PYTHONPATH=../.. python reproduce.py` inside `papers/03_living_platonic_dynamics/` completes in `< 3 s` on CPU (pure NumPy + SciPy, zero GPU), verifying all dynamical invariants live via `zero_nn v0.4.0` and auditing pinned 12-hex SHA-256 prefixes and exact headline values across all five frozen dynamics JSON artifacts archived in `../../results/` (generated by the upstream experimental harnesses). Figures 1–3 regenerate directly from `../../results/*.json` via `python generate_figures.py`.

---

## References

- Boumal, N., Voroninski, V., & Bandeira, A. (2016). The non-convex Burer–Monteiro approach works on smooth semidefinite programs. *NeurIPS 2016*.
- Higham, N. J. (2002). Computing the nearest correlation matrix—a problem from finance. *IMA Journal of Numerical Analysis*, 22(3), 329–343.
- Huh, M., Cheung, B., Wang, T., & Isola, P. (2024). The Platonic Representation Hypothesis. *ICML 2024*.
- Lohe, M. A. (2009). Non-Abelian Kuramoto models and synchronization. *Journal of Physics A: Mathematical and Theoretical*, 42(39), 395101.
- Pukelsheim, F. (2006). *Optimal Design of Experiments*. SIAM Classics in Applied Mathematics.
- Sharpe, M. (2026a). *The Analytical Shape of Shared Representations: Coupled-Oscillator Physics, Spectral Unification, and Zero-NN Steering of Five LLMs* (Paper 1, `../01_zero_nn_platonic_manifold/`).
- Sharpe, M. (2026b). *Do $E(3)$-Invariant 3D Electron-Density and Electrostatic Spectra Beat 2D Molecular Graphs on Novel Scaffolds?* (Paper 2, `../02_3d_molecular_resonance/`).
- Sherman, J., & Morrison, W. J. (1950). Adjustment of an inverse matrix corresponding to a change in one element of a given matrix. *Annals of Mathematical Statistics*, 21(1), 124–127.
- Wang, T., & Isola, P. (2020). Understanding contrastive representation learning through alignment and uniformity on the hypersphere. *ICML 2020*.
