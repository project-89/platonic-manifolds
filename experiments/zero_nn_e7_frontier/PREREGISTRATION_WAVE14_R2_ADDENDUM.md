---
# PROJECT 89 DOCUMENT METADATA
doc_id: preregistration-wave14-r2-addendum-001
version: 1.0.0
last_updated: 2026-11-30
status: locked-pre-r2-run
author: Antigravity
contributors:
  - Michael Sharpe

# DOCUMENT RELATIONSHIPS
parent_docs:
  - doc_id: preregistration-wave14-continuous-fiber-001
    relationship: amends
  - doc_id: audit-neon-xhigh-wave14-continuous-fiber-r1-001
    relationship: remediates
child_docs: []
related_docs:
  - doc_id: findings-wave14-continuous-fiber-001
    relationship: governs

# CONTENT CLASSIFICATION
domain: intelligence
sub_domain: coherence-lattice
keywords: wave14, r2_remediation, preregistration_addendum, zero_nn, audit_closure

# SYNCHRONIZATION
last_sync: 2026-11-30
sync_notes: Pre-run locked R2 remediation addendum closing all 5 P0 and 12 P1 findings from the R1 Dual-Model Adversarial Audit (Neon Xhigh + Claude Opus 5.5). Committed with all R2 code prior to R2 execution.
---

# Pre-Registration Addendum (R2): Wave 14 Remediation Protocol (`CONV-017`, `zero_nn v0.6.0`)

> **Status:** `LOCKED PRE-R2-RUN` — committed together with `zero_nn/wave14_continuous_fiber.py`, `tests/test_wave14_continuous_fiber.py`, `bench_wave14_w1_w2_50k_lm_r2.py`, and `bench_wave14_w3_w4_w5_symbolic_r2.py` **prior** to executing any R2 calibration or confirmatory evaluation. All R1 scripts, JSONs, logs, and audits are preserved untouched for complete provenance.

## 1. Exact Remediation of All 5 R1 P0 Blockers & 12 P1 Findings

1. **`P0-1` (Fixed in `zero_nn/wave14_continuous_fiber.py`):** Removed the `200×` first-token EMA initialization bias in `rollout_continuous_curve_with_pivots` (`state = (1 - lam_hi) * u` on first non-EOS token; exact unit-sphere Wave 14 Thm 2 deflection `d_raw = (1 - lam_hi) * sin_c`, `d_norm = d_raw / ||lam_hi b_prev + (1 - lam_hi) u_hat||`; verified `< 1e-14` parity with equal-weight EMA and `< 1e-6` float32 parity with `v0.5.0`'s `rollout_causal_semantic_base` in `tests/test_wave14_continuous_fiber.py`, `49/49` `pytest` PASS).
2. **`P0-2` (Fixed in `bench_wave14_w1_w2_50k_lm_r2.py`):** All four W1 truncation ranks `r ∈ {52, 105, 118, 128}` now route through the identical clean `rollout_articles_wave14_aligned` pipeline and calibrate on **full `val` (`242,366` transitions)** over the verbatim pre-registered `{2..20} × {2..20}` grid.
3. **`P0-3`, `P1-2`, `P1-3`, `P1-4` (Fixed in `bench_wave14_w3_w4_w5_symbolic_r2.py`):**
   - Ground-truth outer and inner blocks BOTH evolve by non-identity `O(8)` operators (eliminating hard-coded `I_8` DGP circularity).
   - **Fair matched disturbance:** IDENTICAL inner-slot disturbance (`norm = 0.15` in inner 8D coordinates) is applied to ALL arms in the primary regime (with zero-disturbance rollout also logged as a companion diagnostic), and `single_vec_contractive` (`α = 0.75`) is fitted under its exact `α = 0.75` + disturbance recurrence.
   - `unconstrained_ridge` is solved via exact alternating least squares with `np.linalg.pinv(R_after, rcond=1e-3)` + singular-value & norm reporting.
   - `commuting_abelian_norm` fits its Schur torus basis `Q_ab` strictly from the data-fitted `O(16)` operator (plus an even stronger data-fitted `commuting_factored_SO2x4` diagnostic).
   - Multi-step operator fitting uses `3` deterministic restarts selected strictly on training loss, and full per-seed distributions (`mean, std, median, IQR, min, max`) are reported.
   - Family W3 Holm-7 includes BOTH `H-W3.5a` (L8 Ridge acc) and `H-W3.5b` (L8 Ridge L2 error).
4. **`P0-4` (Fixed in `bench_wave14_w3_w4_w5_symbolic_r2.py`):** W3-a genuinely implements Wave 14 Thm 3 `block_diag_orthogonal` (`Q_out ⊕ I_32`, `I_32 ⊕ Q_in`, `R_locked ⊕ I_32`) on a single unified `64D` state vector (`0.0` outer drift during inner clause rollout), alongside an explicit `v05_npd_dense_O64_cos` comparator, true 5-fold CV over verbatim `eps_grid = {0.01, 0.1, 1.0, 10.0}` on all `cal_d1` (excluding test nouns and verbs from the bath), and **40-noun-clustered** two-sided randomization bootstrap (`n_boot = 10,000`).
5. **`P0-5`, `P2-3`, `P2-18`, `P2-19` (Fixed in `bench_wave14_w3_w4_w5_symbolic_r2.py`):**
   - W5 removes all tautological algebraic checks (`e_err > 0`, `E(m) < E(z+)`) and replaces them with a genuinely **stateful, competing-basin 5-step chained trajectory benchmark** on real `50K` `S^{127}` pairs (previous relaxed state transported via minimal Householder $O(128)$ step into next neighborhood with stochastic confounder drift + ambient memory distractor weight `w_conf = 0.35`), measuring purely empirical `chained_5step_acc`, `empirical_escape_rate`, and `final_cos_pos`, with exact `(c^2, 1/c^2)` Goldilocks scaling (`gf ∈ {0.10, 0.25, 0.50, 0.75}` locked on `val` seeds `63901..63905`) and exact orthonormal Gram-Schmidt `w_trans`.
   - `H-W5.4` verifies actual Hamilton-product `S³ ≅ SU(2)` `BridgeLohe` RK4 ODE integration + energy, slope, target bias, and transverse Hessian curvature (`p_raw = null`).
6. **`P1-1`, `P1-5`, `P1-6`, `P1-7`, `P1-8`, `P1-9`, `P1-10`, `P1-11`, `P1-12` (Fixed Across Both R2 Scripts):**
   - W2-a scores true `blk[0]` paragraph starts (not `blk[1]`) and logs exact `val`/`test` `n_pos` + top-10 token histograms.
   - W2-b uses verbatim `bf_grid = {0.0, 0.25, 0.5, 1.0, 1.5, 2.0}` for sector fibers, `val P_geo` quantiles `{0.85, 0.90, 0.95}` for pivot triggers, adds deconfounding controls `ctrl_base_fixed_lam_hi` and `ctrl_global_k1_fiber`, computes exact `cache`/`FB` NLL overlap decomposition, audits causality on BOTH fixed-`0.995` and adaptive-pivot streams, verifies explicit `5+5+5+5` edge/interior float64 contexts, and verifies MPS-vs-CPU64 parity across ALL 9 arms.
   - W1 logs `B_val` spectral sensitivity `M(λ)` for `λ ∈ {0.95, 0.98, 0.99, 0.995}` (centered & uncentered).
   - W4 uses verbatim `{1, 2, 4, 6, 8} × {1, 2, 4, 8}` grids on both W4-a & W4-b, evaluates W4-a `+40 syn`, evaluates BOTH unsupervised and domain-labeled W4-b arms with matched domain frames + literal `"not"` sentence delta + exact own-midpoint (`m_new`) decomposition, and puts `random_affine_matched` inside Holm-5.
   - **Reused Test-Set Disclosure (`P1-12`):** WikiText-103 test (`60` articles), B2 English nested clauses (`test_d1/d2`), and B3 cross-domain antonyms (`test_40`) are reused benchmarks from `CONV-012..014` (`R2` is the second execution of the Wave 14 suite following the R1 audit); `W4-b`, `W3-b`, and `W5` use fresh splits/seeds. This R2 execution is explicitly labeled as an audit-remediated confirmatory re-run.
