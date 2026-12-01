---
# PROJECT 89 DOCUMENT METADATA
doc_id: preregistration-fiber-bundle-50k-lm-001
version: 1.0.0
last_updated: 2026-11-30
status: locked-preregistration
author: Antigravity
contributors: [Michael Sharpe]

# DOCUMENT RELATIONSHIPS
parent_docs:
  - doc_id: convergence-ledger-001
    relationship: extends
related_docs:
  - doc_id: findings-organ4-procrustes-50k-001
    relationship: extends

# CONTENT CLASSIFICATION
domain: intelligence
sub_domain: coherence-lattice
keywords: preregistration, fiber-bundle, coherence-capital, procrustes-gauge, modified-kneser-ney, wikitext-103, zero-nn

# SYNCHRONIZATION
last_sync: 2026-11-30
sync_notes: Locked strictly prior to any WikiText-103 test evaluation for Track A (CONV-014).
---

# Preregistration: Full 50,257-Token WikiText-103 Fiber-Bundle Pure-Physics Hybrid Language Model (`zero_nn v0.5.0`)

**Locked Timestamp:** 2026-11-30 (strictly BEFORE any evaluation on WikiText-103 `test`!)  
**Philosophy:** Zero neural networks, zero backpropagation, zero autograd, zero SGD, zero discrete token-ID cache tables, and zero LLM supervision. Every continuous field and operator is solved analytically from WikiText-103 `train` (`119,085,169` GPT-2 BPE tokens, `V = 50,257`).

---

## 1. Geometric Architecture & Physical Laws

We lift the Organ 4B Fiber-Bundle decomposition (`Base_contractive ⊕ Fiber_isometric`) from small `2K`-vocab WikiText-2 (`d427`) to the **full `50,257`-token Directed Jordan–Wielandt Coherence Capital Atlas (`CC_dirJW_p0.5`, `d = 128` per fiber, `CONV-012`)** and pair it via exact canonical Boltzmann–Gibbs coupling with **exact Chen & Goodman (1999) Modified Kneser–Ney 3-gram (`MKN-3`) and 4-gram (`MKN-4`)**:

1. **Contractive Long-Range Semantic Base $b_t \in S^{127}$ (Zero Token-ID Cache, Zero Cross-Article Leakage):**
   - From `train` unigram frequencies $p_{\text{uni}}(v)$ (excluding `<|endoftext|>`), compute the train unigram background cone $\bar{u}_{\text{train}} = \sum_v p_{\text{uni}}(v) U_{\text{out}}[v]$, centered unit embeddings $\tilde{u}_v = \text{norm}(U_{\text{out}}[v] - \bar{u}_{\text{train}})$, and unsupervised SIF weights $w_{\text{SIF}}(v) = a / (a + p_{\text{uni}}(v))$.
   - Strictly within each complete Wikipedia article (resetting `m = 0` at every top-level `= Title =` boundary, never crossing articles and never accessing future tokens $s > t$), integrate the causal contractive base field:
     $$m_t = \lambda m_{t-1} + w_{\text{SIF}}(w_t)\, \tilde{u}_{w_t}, \qquad b_t = \frac{m_t}{\|m_t\|_2} \in S^{127}.$$
   - Note: `b_t` is strictly a 128-dimensional continuous sphere vector scoring all `50,257` tokens via $\langle b_t, W_{\text{in}}[v] \rangle$. No discrete article token-ID cache is used.

2. **Isometric Local Syntax Fiber $f_t \in S^{127}$ (`O(128)` Analytical Procrustes Gauge Transport):**
   - Reusing the exact `train`-only `K_op = 2,000` trigram operator banks (`Procrustes O(128)`, `Abelian SO(2)^64`, `count-scaled Ridge`, `Permuted null`, `Identity`, `Static`) from `CONV-013`, compute lag-2 transported fiber queries $f_t = \text{norm}((1-\alpha) U_{\text{out}}[w_t] + \alpha\, U_{\text{out}}[w_{t-1}] R_{w_t}) \in S^{127}$.

3. **Exact Full-50,257-Way Canonical Boltzmann–Gibbs Coupling (`tau_mkn = 1.0` Strictly Fixed for Primary Arms):**
   - **Tier 1 (Standalone Pure-Continuous Zero-NN LM — ZERO bigram/trigram counts):**
     $$\log \tilde{p}_{\text{SA}}(v \mid h_t) = \log p_{\text{uni}}(v) + \beta_{\text{fib}} \langle f_t, W_{\text{in}}[v] \rangle + \beta_{\text{base}} \langle b_t, W_{\text{in}}[v] \rangle.$$
   - **Tier 2 (Pure-Physics Hybrid on exact Chen–Goodman `MKN-3` and `MKN-4`):**
     $$\log \tilde{p}_{\text{Hyb}}(v \mid h_t) = \log p_{\text{MKN}}(v \mid h_t) + \beta_{\text{base}} \langle b_t, W_{\text{in}}[v] \rangle + \gamma_{\text{bo}}(h_t)\, \beta_{\text{fib}} \langle f_t, W_{\text{in}}[v] \rangle,$$
     where $\gamma_{\text{bo}}(h_t) \in (0, 1]$ is the exact analytical Chen–Goodman backoff mass of the symbolic $n$-gram context $h_t$ (gating local syntax transport strictly by local $n$-gram uncertainty, with zero extra parameters), normalized **exactly** across all `50,257` tokens via $\log Z_t = \operatorname{logsumexp}_{v=0}^{50256} \log \tilde{p}(v \mid h_t)$.
   - Exact unit temperature `tau_mkn = 1.0` is strictly enforced on ALL primary Tier-2 arms to eliminate any temperature-rescaling confound. Separate diagnostic rows (`symbolic_mkn3_tempered` and `hybrid_mkn3_full_fb_tempered`) report temperature effects transparently.

---

## 2. Calibration Hygiene (`train` + `val` Only)

All continuous hyperparameters are swept and locked strictly in `calibrate_fiber_bundle_50k_val.py` → `val_calibration_fiber_bundle_50k.json` on WikiText-103 `val` (`60` complete Wikipedia articles, `242,366` transitions; `test` is discarded immediately on load and never read):
- Semantic base decay $\lambda \in \{0.90, 0.94, 0.96, 0.98, 0.99, 0.995\}$ and SIF scale $a \in \{10^{-4}, 5\times 10^{-4}, 10^{-3}, 5\times 10^{-3}, \infty\text{ (uniform)}\}$.
- Standalone Fiber-Bundle $(\beta_{\text{fib}}, \beta_{\text{base}})$ and backtracking spherical relaxation $\gamma_{\text{nem}}$ (extended grid avoiding top-edge saturation).
- Per-arm `val`-locked $\beta^*$ for EVERY single hybrid arm independently (`random_sphere_null`, `static_cc`, `identity`, `permuted`, `abelian`, `ridge`, `procrustes`, `sem_base_only`, `full_fiber_bundle`, and `mkn4_full_fiber_bundle`), with interior-optimum checks across wide grids!
- Exact Chen–Goodman Modified Kneser–Ney discounts $(D_1, D_2, D_{3+})$ are computed strictly in closed form from `train` count-of-counts $(n_1, n_2, n_3, n_4)$ — zero `val` or `test` tuning!

---

## 3. Pre-Registered Primary Contrasts (Exact `2^20` DP 2-Sided Wilcoxon + Holm-12)

Evaluated **ONCE** on all `60` complete WikiText-103 `test` articles partitioned into `20` strictly article-disjoint chunks (`0` split articles, `277,498` transitions):

| ID | Primary Contrast (Arm A vs Arm B) | Scientific Claim Isolated |
|---|---|---|
| `H1` | `sa_fiber_bundle` vs `sa_procrustes_fiber` | Standalone zero-count Fiber-Bundle beats $O(128)$ syntax fiber alone |
| `H2` | `sa_fiber_bundle` vs `sa_fiber_bundle_uncentered` | Train-mean cone centering improves contractive semantic base |
| `H3` | `sa_fiber_bundle_plus_relax` vs `sa_fiber_bundle` | Backtracking spherical relaxation further lowers standalone Fiber-Bundle PPL |
| `H4` | `hybrid_mkn3_full_fiber_bundle` vs `symbolic_kn_trigram_d075` | Full Fiber-Bundle beats `CONV-013` single-discount KN-3 (`107.86` PPL) |
| `H5` | `hybrid_mkn3_full_fiber_bundle` vs `symbolic_mkn_trigram` | Full Fiber-Bundle beats exact Chen–Goodman `MKN-3` (`tau = 1.0`) |
| `H6` | `hybrid_mkn3_full_fiber_bundle` vs `hybrid_mkn3_random_sphere_null` | Full Fiber-Bundle beats matched-EMA random-sphere control |
| `H7` | `hybrid_mkn3_full_fiber_bundle` vs `hybrid_mkn3_static_cc_gated` | Full Fiber-Bundle beats lag-1 static Coherence Capital hybrid |
| `H8` | `hybrid_mkn3_full_fiber_bundle` vs `hybrid_mkn3_sem_base_only` | **Single-factor syntax lift:** $O(128)$ Procrustes fiber adds lift on top of semantic base |
| `H9` | `hybrid_mkn3_full_fiber_bundle` vs `hybrid_mkn3_procrustes_fiber_gated` | **Single-factor base lift:** contractive semantic base adds lift on top of syntax fiber |
| `H10` | `hybrid_mkn3_procrustes_fiber_gated` vs `hybrid_mkn3_abelian_fiber_gated` | Full $O(128)$ fiber beats $SO(2)^{64}$ Abelian fiber inside `MKN-3` hybrid |
| `H11` | `hybrid_mkn3_procrustes_fiber_gated` vs `hybrid_mkn3_ridge_fiber_gated` | Full $O(128)$ fiber beats count-scaled optimal Ridge inside `MKN-3` hybrid |
| `H12` | `hybrid_mkn4_full_fiber_bundle` vs `symbolic_mkn_4gram` | **Crown 4-gram test:** Full Fiber-Bundle beats exact Chen–Goodman `MKN-4` (`tau = 1.0`) |

---

## 4. Mandatory Verification Gates & Falsification Criteria

1. **Full-Split Exact Normalization:** $\max_{t=1}^{277498} |\sum_{v=0}^{50256} p_{\text{MKN}}(v \mid h_t) - 1| \le 10^{-5}$ in float32 across ALL `277,498` test transitions AND $\le 10^{-14}$ in float64 across `20` diverse sampled contexts (frequent, median, rare) for both `MKN-3` and `MKN-4`.
2. **Multi-Arm MPS-vs-CPU64 Parity:** `abs_mean_nll_diff <= 1e-5` and `max_token_nll_diff <= 5e-5` on `2,048` transitions for `sa_fiber_bundle`, `hybrid_mkn3_full_fiber_bundle`, and `hybrid_mkn4_full_fiber_bundle`.
3. **Strict Causality (`0.0e+00`):** Verified in unit tests that perturbing any token at index $> t$ produces exact `0.0` change in `b_t`, `f_t`, and predicted distribution at step `t`.
4. **Honest Reporting:** Any contrast among `H1–H12` that fails `p_holm12 < 0.05` or shows adverse direction will be reported candidly as FAIL / NULL without post-hoc arm dropping.
