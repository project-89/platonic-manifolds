---
# PROJECT 89 DOCUMENT METADATA
doc_id: preregistration-wave14-continuous-fiber-001
version: 1.0.0
last_updated: 2026-11-30
status: locked-pre-run
author: Antigravity
contributors:
  - Michael Sharpe

# DOCUMENT RELATIONSHIPS
parent_docs:
  - doc_id: coherence-lattice-convergence-ledger-001
    relationship: extends
  - doc_id: findings-fiber-bundle-50k-lm-001
    relationship: extends
  - doc_id: findings-track-b-compositional-001
    relationship: extends
child_docs: []
related_docs:
  - doc_id: prereg-geometric-intelligence-transfer-001
    relationship: precedes

# CONTENT CLASSIFICATION
domain: intelligence
sub_domain: coherence-lattice
keywords: wave14, zero_nn, continuous_curve, fiber_bundle, d_eff, d_total, true_mkn4, subspace_factored, affine_reflection, contrastive_lohe, mahalanobis

# SYNCHRONIZATION
last_sync: 2026-11-30
sync_notes: Pre-run locked preregistration for Wave 14 Empirical Zero-NN Suite (CONV-017, zero_nn v0.6.0), anchored to git commit prior to benchmark execution.
---

# Pre-Registration: Wave 14 Continuous-Curve Fiber & Symbolic Transport Empirical Suite (`CONV-017`, `zero_nn v0.6.0`)

> **Status:** `LOCKED PRE-RUN` (committed to git BEFORE writing/executing `bench_wave14_continuous_fiber.py`).
> **Formal Lean 4 Spine Anchored:** `project-89/Foundation main @ e84238aae` (`2,579` unified zero-`sorry` Lean 4 nodes), directly operationalizing all 5 theorems of Wave 14-D (`Foundation/Rung0_Substrate/ContinuousCurveFiberSymbolicTransport.lean`, 3-round Claude Opus 5.5 R3 `PASS: 0 P0, 0 P1`) together with the metric/typing disciplines of Wave 14-A (`MetricCompatibilityAndShrinkage.lean`) and Wave 14-B (`BipartiteFiberFoldingVsEMA.lean`).
> **Core Philosophy & Compute Discipline:** **Zero Neural Networks, Zero Backpropagation, Zero Autograd, Zero SGD, Zero LLM Supervision.** All embeddings, operators, projections, and dynamics are analytical pure physics / linear algebra / coherence geometry in `zero_nn/wave14_continuous_fiber.py` (`v0.6.0`, leaving all `v0.5.0` hashed modules byte-identical).

---

## 1. Frozen Upstream Inputs & Zero-Leakage Protocol

1. **Frozen `50,257`-Token WikiText-103 Corpus & Atlas (unchanged from `CONV-012..014`):**
   - Token stream: `wikitext103_gpt2_tokens.pt` (`train` `~103M` toks, `val` `60` articles / `242,366` transitions, `test` `60` real Wikipedia articles partitioned into `20` strictly article-disjoint chunks / `277,498` transitions, `0` split articles).
   - Frozen directed Coherence Capital atlas: `cache/cc_dirjw_p05_80st_s911.npz` (`U_out`, `W_in` in $\mathbb{R}^{50257 \times 128}$, `sha256: 6af4d4fe8284...`, train-only).
   - Frozen trigram cross-covariance cache: `cache/wt103_trigram_stats_k2000_uw.npz` (`sha256: b235ed4b8b83...`, train-only).
2. **Strict `val`-Only Calibration Rule:** Every scalar hyperparameter (temperatures, shrinkage weights, pivot thresholds, cluster counts, rank $r$, Goldilocks $\alpha^*$) is selected strictly on `train`+`val` (or synthetic `val` seeds `63901..63905`) and frozen prior to touching `test` or confirmatory seeds (`64001..64020`). Any boundary/grid-edge selection MUST be candidly disclosed.
3. **Hard Verification Invariants (Recorded in JSON):**
   - Exact `0.0e+00` future-token & cross-article causality on EMA base, curvature pivots, Sherman–Morrison innovation, unigram cache, and base-sector routing.
   - Exact `< 1e-14` float64 probability normalization across 20 edge/interior contexts on true recursive Chen–Goodman `MKN-4` and canonical Gibbs hybrids ($\tau = 1.0$ strictly fixed).
   - MPS-vs-CPU64 parity check (`<= 1e-5` max token diff) if MPS is used for `50,257`-way softmax scoring (Pillars W3–W5 strictly CPU float64).
   - Exact `< 1e-14` involution error on `affineReflect m P` and exact `< 1e-13` agreement between numerical `BridgeLohe` `S³ ≅ SU(2)` flow and Wave 14 Thm 5 analytical formulas.

---

## 2. Five Pre-Registered Empirical Pillars & Statistical Families

All 20-chunk and 20-seed confirmatory contrasts use exact $2^{20}$ DP two-sided Wilcoxon signed-rank tests (`p_min = 2/2^20 = 1.907e-06`) with Holm-Bonferroni family-wise error control ($\alpha_{\text{FWER}} = 0.05$). All sentence/word-pair contrasts use **pair- or frame-clustered** paired bootstrap (`n_boot = 10,000`, `p_min ≈ 1e-4`) with Holm-Bonferroni adjustment.

### Pillar W1 — Spectral Fiber-Routing Overhead (`d_eff = exp(H_2)` vs `d_total = exp(H_1)`) & 50K Truncation Law (`Wave 14 Thm 1`)
- **Measurements (strictly on `train`/`val`):** Exact `(d_eff, d_total, M = d_total / d_eff)` for (i) train-active centered `U_out`, (ii) `W_in`, (iii) `val` causal base trajectory covariance, and (iv) pooled trigram `M_w`.
- **Confirmatory Truncation Sweep on `test` (`20` disjoint chunks, standalone zero-count `sa_fiber_bundle`):** Project centered `U_out` and `W_in` onto top-$r$ right-singular basis computed strictly on `train`-active rows at `r ∈ {floor(d_eff/2), floor(d_eff), floor(d_total), 128}` (`β_b, β_f` calibrated per rank on `val` interior grid `{2, 4, 6, 8, 10, 12, 16, 20}` so truncation is never confounded by mismatched norm scale!).
- **Family W1 (Holm-3, exact $2^{20}$ Wilcoxon):**
  - `H-W1.1`: `r = floor(d_total)` strictly beats `r = floor(d_eff)` in held-out 50K PPL.
  - `H-W1.2`: `r = floor(d_eff)` strictly beats `r = floor(d_eff / 2)` in held-out 50K PPL.
  - `H-W1.3`: `r = 128` vs `r = floor(d_total)` measures residual tail PPL gap (plus descriptive fractional recovery `(PPL(d_eff) - PPL(d_total)) / (PPL(d_eff) - PPL(128))`).

### Pillar W2 — Continuous-Curve Token Lifting, Curvature-Pivot Segmentation & True Recursive `MKN-4` Fiber-Bundle LM (`Wave 14 Thm 2` + `Wave 14-A/B` + Hostile Attack #1)
- **Part W2-a (Unsupervised Curvature-Pivot Boundary Detection on Real `60` Wikipedia `test` Articles):**
  - Compute strictly causal EMA base curve $b_t$ ($\lambda = 0.995$, article-reset), normalized orthogonal deflection $\delta_\perp(t)$, and causal rank-1 Sherman–Morrison innovation $\Delta_t = \log(1 + \tilde{u}_t^\top S_{t-1}^{-1}\tilde{u}_t)$ on the top-`32` train-only PCA subspace of `U_out` ($\varepsilon_0 = 1.0$, article-reset).
  - Form joint geometric pivot score $P_{\text{geo}}(t) = z(\delta_\perp(t)) + z(\Delta_t)$ (standardized via `val` mean/std).
  - Evaluate per-chunk AUROC across `20` disjoint test chunks for identifying **real Wikipedia paragraph/section boundaries** (tokens immediately following newline `\n` / section header transitions — zero boundary labels given to the curve!), comparing `P_geo(t)` against `0.50` chance and against `unigram_surprisal` (`-log p_uni(x_t)`).
- **Part W2-b (True Recursive Chen–Goodman `MKN-4` + Pivot-Adaptive Curve + Compact Base-Sector Fiber + Classic Unigram Cache Comparator on `277,498` Test Transitions):**
  - Implement **exact textbook 4-level recursive Chen–Goodman `MKN-4`** (`fit_true_recursive_mkn4_eval_tables`: exact continuation counts at levels 3, 2, and 1 derived strictly from all `~71.4M` unique train 4-grams, exact float64 sum-to-1 `< 1e-14`).
  - Interior `val`-only calibration grids (zero test peeking):
    - `bb ∈ {1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0}`
    - `bf ∈ {0.0, 0.25, 0.5, 1.0, 1.5, 2.0}`
    - Pivot-adaptive EMA: `λ_hi ∈ {0.99, 0.995}`, `λ_lo ∈ {0.85, 0.92, 0.96}`, pivot quantile `q_piv ∈ {0.85, 0.90, 0.95}` (measured on `val` `P_geo`)
    - Compact base-sector vertical fiber: `K = 16` spherical Lloyd clusters of train-sampled article base states $b_t$, fitting dense $O(128)$ sector transport operators `R_sec[k]` strictly from `train` via **Wave 14-A single-stage shrinkage** to global prior `M_0` (`lam_shrink ∈ {1e3, 1e4, 1e5, 1e6}` on `val`, strict Wave 14-B `U_out → W_in` typing!)
    - Classic Kuhn–De Mori article-level discrete unigram cache: `cache_alpha ∈ {0.02, 0.04, 0.06, 0.08, 0.10, 0.14, 0.18}`, `cache_decay ∈ {0.98, 0.99, 0.995, 0.999}` on `val`.
  - **7 Arms Evaluated on All `20` Disjoint Test Chunks (`tau = 1.0` strictly fixed):**
    1. `true_mkn4`
    2. `true_mkn4_plus_unigram_cache`
    3. `true_mkn4_plus_base_only`
    4. `true_mkn4_plus_pivot_base`
    5. `true_mkn4_plus_sector_fiber` (base + `K = 16` single-stage-shrunk base-sector `O(128)` fiber)
    6. `true_mkn4_plus_per_tok_fiber` (base + `CONV-014` per-token `O(128)` syntax fiber)
    7. `true_mkn4_plus_cache_plus_fb` (unigram cache + continuous Fiber-Bundle complementarity arm)
- **Family W2 (Holm-7, exact $2^{20}$ Wilcoxon across `20` disjoint chunks):**
  - `H-W2.1`: `P_geo(t)` Wikipedia boundary AUROC > `0.50`.
  - `H-W2.2`: `P_geo(t)` Wikipedia boundary AUROC vs `unigram_surprisal` (two-sided; honest reporting if surprisal leads or ties).
  - `H-W2.3`: `true_mkn4_plus_base_only` strictly beats `true_mkn4`.
  - `H-W2.4`: `true_mkn4_plus_per_tok_fiber` strictly beats `true_mkn4_plus_base_only` (true recursive `MKN-4` fiber-only ablation!).
  - `H-W2.5`: `true_mkn4_plus_pivot_base` vs `true_mkn4_plus_base_only` (honest test of curvature-pivot adaptive EMA).
  - `H-W2.6`: `true_mkn4_plus_sector_fiber` vs `true_mkn4_plus_base_only` (honest test of compact `K=16` base-sector fiber).
  - `H-W2.7`: `true_mkn4_plus_cache_plus_fb` strictly beats `true_mkn4_plus_unigram_cache` (proving continuous topical geometry adds gain orthogonal to discrete token-ID caching!).

### Pillar W3 — Depth Attenuation, Subspace-Factored Multi-Slot Stability (`I_outer ⊕ Q_in`) & Symmetric Mahalanobis Readout (`Wave 14 Thm 3` + `Wave 14-A` + Hostile Attacks #2 & #3)
- **Part W3-a (Real `50K` English Nested Clauses — Fair Parity Controls & Wave 14-A Mahalanobis Rescue):**
  - Strictly unseen `40` test nouns & `16` test verbs on frozen `50K CC_dirJW_p0.5` embeddings (`test_d1 n=240` chance `16.7%` Joint, `test_d2 n=120` chance `12.5%` Joint).
  - **6 Arms:**
    1. `wave14_subspace_factored_npd_mahal` — Block-orthogonal `I_outer ⊕ Q_in` (`O(64)`) + associative `R_super` + **Wave 14-A symmetric Mahalanobis readout (`mahalCos G`, $\varepsilon_{\text{mahal}} \in \{0.01, 0.1, 1.0, 10.0\}$ locked on `cal` CV)**.
    2. `wave14_subspace_factored_npd_cos` — Same `I_outer ⊕ Q_in` + `R_super` with Euclidean cosine readout.
    3. `ctrl_span_deletion_only` — **Explicit `apply_r_super=False` ablation** (identical `R_out`, `R_in`).
    4. `ctrl_2vec_flat_procrustes` — **Fair 2-vector flat comparator** (2 state vectors, 2 banks, zero clause folding).
    5. `ctrl_asym_whitened_collapse` — **Wave 14-A asymmetric `G⁻¹` whitening** (testing predicted metric collapse vs `mahalCos` rescue!).
    6. `real_en_bow_mean` — Bag-of-words floor.
- **Part W3-b (Multi-Step Symbolic Depth `L ∈ {1, 2, 4, 6, 8}` Under Per-Step Spherical Normalization & ZERO 1-Step Anchors, `n = 20` Fresh Seeds `64001..64020`):**
  - Ground-truth nested outer+inner symbolic state tracking (`D = 16`, `8D` outer slot $\oplus$ `8D` inner slot) with realistic estimation noise $\sigma = 0.05$, inner-clause interference, **per-step spherical normalization**, and **ZERO 1-step anchors** (operators learned strictly from multi-step transitions!).
  - **4 Arms:** (1) `subspace_factored_orth_O16` (`I_outer ⊕ Q_in`), (2) `single_vec_contractive` ($\alpha = 0.75$ single-vector recurrence), (3) `unconstrained_ridge` (non-orthogonal Ridge linear operators), (4) `commuting_abelian_norm` (per-step normalized commuting $SO(2)^8$ operators).
- **Family W3 (Holm-6):**
  - `H-W3.1`: Real-50K `test_d2` Joint (paired bootstrap `n=10,000`): `wave14_subspace_factored_npd_cos` beats `ctrl_span_deletion_only`.
  - `H-W3.2`: Real-50K `test_d2` Joint: `wave14_subspace_factored_npd_cos` beats fair `ctrl_2vec_flat_procrustes`.
  - `H-W3.3`: Real-50K `test_d2` `40`-way MatS+EmbS mean Top-1 (or Joint): `wave14_subspace_factored_npd_mahal` beats `ctrl_asym_whitened_collapse` (confirming Wave 14-A metric compatibility!).
  - `H-W3.4`: Depth-8 Symbolic (`20` seeds, exact $2^{20}$ Wilcoxon): `subspace_factored_orth_O16` beats `single_vec_contractive` on Joint accuracy.
  - `H-W3.5`: Depth-8 Symbolic (`20` seeds): `subspace_factored_orth_O16` beats `unconstrained_ridge` on state L2 error & Joint accuracy (linear $O(K\varepsilon)$ vs exponential divergence).
  - `H-W3.6`: Depth-8 Symbolic (`20` seeds): `subspace_factored_orth_O16` beats per-step normalized `commuting_abelian_norm` on Joint accuracy.

### Pillar W4 — Affine Midpoint-Centered Fiber-Localized Involution (`affineReflect m P`) vs Global Origin Reflection & Delete-Only `R = I` (`Wave 14 Thm 4` + Hostile Attack #5)
- **Two Strictly Disjoint Real-50K Benchmarks (`0` word overlap between `cal`, `val`, `test`, `syn`, `neutral`; pair-/frame-clustered bootstrap `n_boot = 10,000`):**
  - **W4-a (Exact Track B3 Cross-Domain Split: `cal_60 / val_20 / test_40 + 40 syn + 40 neutral`):** Sweep `K_dom ∈ {1, 2, 4, 6, 8}`, projector rank `r ∈ {1, 2, 4, 8}` strictly on `val_20`; unsupervised nearest-midpoint routing at test time.
  - **W4-b (Within-Domain Held-Out Antonym Transfer — Testing Wave 14 Thm 4's `1/k` Bessel Ceiling Directly):** `6`–`8` clean semantic polarity domains (`>= 10` active single-token pairs each, strictly split `60% cal / 20% val / 20% test` *within each domain*, `0` shared words across splits, zero `un-/in-/im-/il-` prefix leaks). Unsupervised nearest-cluster-midpoint routing (plus explicit domain-Oracle upper-bound diagnostic).
- **Mandatory Primary Comparators:** (1) `affine_domain_fiber`, (2) `origin_R_not_global` (`det = -1`), (3) `delete_only_R_eq_I`, (4) `random_affine_matched` (`20` draws).
- **Family W4 (Holm-4, pair/frame-clustered bootstrap):**
  - `H-W4.1`: `W4-a` (`test_40` cross-domain word bidir Δcos): `affine_domain_fiber` beats `origin_R_not_global`.
  - `H-W4.2`: `W4-a` (`test_40` cross-domain sent bidir Δcos): `affine_domain_fiber` vs `delete_only_R_eq_I` (honest test of cross-domain transfer!).
  - `H-W4.3`: `W4-b` (within-domain unseen words, word bidir Δcos): `affine_domain_fiber` strictly beats `origin_R_not_global` (confirming `1/k` Bessel floor escape!).
  - `H-W4.4`: `W4-b` (within-domain unseen words, sent bidir Δcos): `affine_domain_fiber` strictly beats BOTH `delete_only_R_eq_I` AND `random_affine_matched` while satisfying exact `< 1e-14` double-negation involution!

### Pillar W5 — Contrastive Dark-Knowledge Trajectory Separation (`J^+ - α J^-`), Goldilocks Window `c² < α < 1/c²` & Target-Bias Law (`Wave 14 Thm 5`)
- **Setup (`n = 20` fresh unseen seeds `64001..64020`, CPU float64, ZERO NNs):**
  - Evaluate spherical relaxation driven by contrastive coupling $J^+ - \alpha J^-$ on (a) real `50K` `CC_dirJW_p0.5` semantic neighborhoods ($S^{127}$, paired valid waypoint $z^+$ vs near-miss confounder $z_{\text{err}}$ with $c = \langle z^+, z_{\text{err}}\rangle \in [0.45, 0.85]$ across `5`-step symbolic branching trajectories) and (b) exact `S³ ≅ SU(2)` `BridgeLohe.loheRHS` quaternion trajectories.
  - **5 Regimes:** `uncurated_alpha_neg1` ($\alpha = -1$), `positive_only_alpha_0` ($\alpha = 0$), `sub_window` ($\alpha = 0.5 c^2$), `goldilocks_val` ($\alpha^* \in \{0.25, 0.5, 0.75, 1.0\}$ scaled into $(c^2, 1/c^2)$ locked strictly on `val` seeds `63901..63905`), `over_window` ($\alpha = 1/c^2 + 1.0$).
- **Family W5 (Holm-4, exact $2^{20}$ DP two-sided Wilcoxon across `20` seeds):**
  - `H-W5.1`: `positive_only_alpha_0` strictly beats `uncurated_alpha_neg1` on multi-step branch accuracy & midpoint hallucination rate.
  - `H-W5.2`: `goldilocks_val` strictly beats `positive_only_alpha_0` on multi-step near-miss branch selection & transverse error-repulsion rate.
  - `H-W5.3`: `goldilocks_val` strictly beats `over_window` on relaxed target alignment $\langle z_{\text{final}}, z^+\rangle$ (empirical confirmation of Wave 14 Thm 5's target-bias slope `|f'_α(arccos c)| = α c √(1 - c²)`!).
  - `H-W5.4`: Exact `S³ ≅ SU(2)` `BridgeLohe` energy/slope/curvature match to Wave 14 Thm 5 analytical formulas (`max_err < 1e-13`).

---

## 3. Honest Failure / Kill Criteria & Governance
- Every honest null (e.g., if compact `K = 16` base-sector fiber fails to beat `true_mkn4_plus_base_only` per `d429 FV2`, or if cross-domain `W4-a` still loses to `R = I`, or if `P_geo` trails `unigram_surprisal`) will be reported prominently alongside exact CIs and p-values — zero selective reporting, zero post-hoc re-tuning.
- **Pre-run Git Anchor:** This file MUST be committed to `wayfaring` BEFORE executing any Wave 14 calibration or test script, and both its SHA-256 and git commit hash MUST be embedded in the resulting JSON receipts.
