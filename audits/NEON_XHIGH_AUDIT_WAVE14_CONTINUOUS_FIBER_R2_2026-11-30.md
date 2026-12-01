---
# PROJECT 89 DOCUMENT METADATA
doc_id: audit-neon-xhigh-wave14-continuous-fiber-r2-001
version: 1.0.0
last_updated: 2026-12-01
status: final-r2-audit
author: Neon Xhigh Independent Adversarial Auditor
contributors: []

# DOCUMENT RELATIONSHIPS
parent_docs:
  - doc_id: preregistration-wave14-continuous-fiber-001
    relationship: audits
  - doc_id: preregistration-wave14-r2-addendum-001
    relationship: audits
  - doc_id: findings-wave14-continuous-fiber-001
    relationship: audits
  - doc_id: audit-neon-xhigh-wave14-continuous-fiber-r1-001
    relationship: follows
child_docs: []
related_docs:
  - doc_id: coherence-lattice-convergence-ledger-001
    relationship: informs

# CONTENT CLASSIFICATION
domain: intelligence
sub_domain: coherence-lattice
keywords: audit, adversarial, r2, neon_xhigh, wave14, zero_nn, continuous_fiber, conv017
# SYNCHRONIZATION
last_sync: 2026-12-01
sync_notes: Round 2 independent Neon Xhigh adversarial forensic audit of the Wave 14 Continuous-Curve Fiber & Symbolic Transport Zero-NN Suite (CONV-017, zero_nn v0.6.0). Headless Claude Opus 5.5 CLI invocation was rate-limited by 5-hour quota and is pending re-run upon quota reset.
---

# Independent Adversarial Audit Report (R2): Wave 14 Continuous-Curve Fiber & Symbolic Transport Zero-NN Suite (`CONV-017`, `zero_nn v0.6.0`)

- **Auditor:** Neon Xhigh (independent mathematical, code, numerical, and forensic execution audit).
- **Dual-Model Referee Status (Claude Opus 5.5):** Headless invocation `claude -p --model opus --effort high --permission-mode plan` was attempted and exited with code `1` due to an active 5-hour account quota cap (`resets 8:10pm America/Vancouver`). Per strict provenance discipline, no fabricated or substituted Opus report was written (`OPUS_AUDIT_WAVE14_CONTINUOUS_FIBER_R2_2026-11-30.md` remains pending until quota reset and R3 verification).
- **Audited Artifacts (read-only; zero repository code, JSONs, logs, or findings modified):**
  1. `zero_nn/wave14_continuous_fiber.py` (`v0.6.0`, `platonic-manifolds @ 582ecfc4e63d`)
  2. `tests/test_wave14_continuous_fiber.py` (`platonic-manifolds @ 582ecfc4e63d`)
  3. `experiments/zero_nn_e7_frontier/PREREGISTRATION_WAVE14_CONTINUOUS_FIBER.md`
  4. `experiments/zero_nn_e7_frontier/PREREGISTRATION_WAVE14_R2_ADDENDUM.md`
  5. `experiments/zero_nn_e7_frontier/bench_wave14_w1_w2_50k_lm_r2.py`
  6. `experiments/zero_nn_e7_frontier/bench_wave14_w3_w4_w5_symbolic_r2.py`
  7. `experiments/zero_nn_e7_frontier/val_calibration_wave14_50k_lm_r2.json`
  8. `experiments/zero_nn_e7_frontier/results_wave14_w1_w2_50k_lm_r2.json`
  9. `experiments/zero_nn_e7_frontier/results_wave14_w3_w4_w5_symbolic_r2.json`
  10. `experiments/zero_nn_e7_frontier/run_wave14_w1_w2_50k_lm_r2.log`, `run_wave14_w1_w2_50k_lm_r2_test.log`, `run_wave14_w3_w4_w5_symbolic_r2.log`
  11. `experiments/zero_nn_e7_frontier/FINDINGS_WAVE14_CONTINUOUS_FIBER_2026-11-30.md` (`v2.0.0`, `wayfaring @ 86c46b5e29e2`)

---

## 1. Verdict: **`FAIL`** (`0 P0`, `3 P1`, `8 P2`) — All 5 R1 P0 Blockers Closed; 3 Surgical P1s Remain

| Auditor | Independent Verdict | Blockers (P0) | Major (P1) | Minor (P2) |
|---|---|---:|---:|---:|
| **Neon Xhigh (R2 forensic execution + code + math)** | **`FAIL`** | **0** *(5/5 R1 P0s CLOSED)* | **3** *(1 W5, 1 W3-b transcription, 1 W4 diagnostic)* | **8** |
| **Claude Opus 5.5 (headless CLI)** | **`BLOCKED (QUOTA)`** | — | — | — |

### Executive Bottom Line

**Major remediation triumph — all 5 R1 P0 blockers are genuinely closed, and Pillars W1, W2-a, W2-b, and W3-a are completely clean:**
- **Zero P0 blockers remain.** Fixing `P0-1` (`200× u_0` EMA initialization bug in `zero_nn/wave14_continuous_fiber.py:281-300`, verified `< 3.3e-7` fp32 / `min_cos = 0.99999990` against `v0.5.0` `rollout_causal_semantic_base` on WikiText-103 `val` Article 0) and `P0-2` (unified clean EMA + full-`val` `242,366`-transition calibration across `r ∈ {52, 105, 118, 128}`) completely eliminated the R1 W1 rank inversion (`3/3` Holm-3 PASS, strictly monotone `583.23 → 533.08 → 531.17 → 518.61` PPL).
- **W2-a (`2/2` PASS) and W2-b (`4/5` PASS, `H-W2.5` honestly refuted `0/0/20`) are rock-solid, zero-leakage, and properly scoped:** True `blk[0]` boundary scoring gives `P_geo = 0.5664` AUROC (and independent forensic stripping of all `" ="` WikiText headings confirms prose-only `val` AUROC remains clearly positive at `0.5441`, `def = 0.5317`, `sm = 0.5366`); `sector_fiber (K = 16)` reaches `72.82` PPL, unanimously beating both `base_only` (`73.11`, `19/0/1`) and the new `ctrl_global_k1_fiber` control (`73.00`, **`20/0/0`**); `cache + FB` reaches `64.55` PPL (`-6.03` PPL atop exact cache, `20/0/0`, `69.26%` retained / `30.74%` overlap candidly decomposed); and the `--load-val-lock` chain of custody (`1f8c2b5536c9 → 3ee3c891d98d`) is bit-identical to the single-pass calibration path.
- **W3-a (`P0-4`) and W3-b (`P0-3`, `P1-2..4`) code fixes are genuine and honest:** W3-a truly executes unified-64D `block_diag_orthogonal` (`I_32 ⊕ Q_32`, `0.0e+00` outer-slot drift), true 5-fold noun-excluding CV, and 38-noun-clustered randomization (`0/3` honest nulls). W3-b injects identical `0.15` inner-slot disturbance across all 5 arms under a non-identity `O(8) ⊕ O(8)` DGP with exact `pinv` Ridge ALS and data-fitted Abelian comparators (`H-W3.6` `89.13%` vs `0.38%` / `0.63%`, `20/0/0` PASS; `H-W3.4`, `H-W3.5a/b` honestly reported as Holm-7 NULL trends).
- **W4's own-midpoint polarity transfer is genuinely real (`3.1×–3.7×` above random projectors):** Independent 100-draw forensic verification confirms that even after accounting for the non-zero geometric floor of reflecting around `m_new = (a+b)/2`, learned `P_c` beats `own_midpoint + random_P` by `+0.00726` (`p = 0.0001`) on `W4-a` and `+0.01168` (`p = 0.0058` oracle; `+0.00852, p = 0.0137` unsupervised) on `W4-b`.

**Why R2 cannot pass yet (3 crisp, surgical P1 defects — zero code re-runs needed for W1/W2/W3-a/W3-b):**
1. **`R2-P1-1` (W5 Effective-$\alpha$ Parameterization Mismatch & Residual Zero-Variance Determinism):** `_alpha_eff_for_mode` (`bench_wave14_w3_w4_w5_symbolic_r2.py:1435-1450`) subtracts `W_CONF_MEM = 0.35` only from `uncurated_alpha_neg1` (passing **`α_eff = -1.35`**, making error `1.35×` stronger than target — NOT symmetric `-1.0` midpoint trapping!) and `positive_only_alpha_0` (passing **`α_eff = -0.35`**, NOT `0.0`), while cancelling `W_CONF_MEM` identically in `sub_window`, `goldilocks_val`, and `over_window`. Furthermore, `chained_5step_acc` remains zero-variance deterministic (`0.0% ± 0.0%` vs `100.0% ± 0.0%`), yet `H-W5.1`, `H-W5.3`, and analytic check `H-W5.4` are still folded into the headline `13 / 26` empirical pass tally without separation.
2. **`R2-P1-2` (`FINDINGS:224` Factual Transcription Error vs R2 JSON):** `FINDINGS:224` reports the W3-b zero-disturbance `L=8` companion as `unconstrained_ridge 88.06% / 100.0% / 0.3177` and `commuting_abelian_norm 0.38% / 0.0% / 1.4018`, contradicting the authoritative JSON receipt and log (**`86.75% / 100.0% / 0.4416`** and **`0.50% / 0.0% / 1.4032`**).
3. **`R2-P1-3` (W4 Own-Midpoint Diagnostic Undisclosed Oracle Routing & Random-Projector Floor):** `FINDINGS:58, 250, 257, 261, 309` directly compares `W4-b` own-midpoint (`+0.01599`, which secretly uses **oracle `test_doms`** at `bench_wave14_w3_w4_w5_symbolic_r2.py:1207`) against unsupervised-routed `affine_domain_fiber` (`-0.02629`, `28.1%` routing acc; matched unsupervised own-midpoint is `+0.01284`), and omits the strictly positive `own_midpoint + random_P` geometric floor (`+0.00346` on `W4-a`, `+0.00431` on `W4-b`). Disclosing both actually *strengthens* the genuine `3×–3.7×` transfer result cleanly.

---

## 2. Independent Mechanical, Cryptographic & Numerical Verification Summary

All mandatory independent checks were executed via `.venv/bin/python3`, `git`, and `pytest` against the live repositories:

| Check | Result | Verified Evidence |
|---|---|---|
| **1. Git Commits & Chain of Custody** | **PASS** | `platonic @ 582ecfc4e63d` (`2026-11-30 15:50:50 -0700`, clean working tree); `wayfaring @ 1f8c2b5536c9` (W1/W2 val lock script SHA-256 `33904988...` matches `val_calibration_wave14_50k_lm_r2.json` verbatim), `1f5fd49f5a60` (addendum + W3–W5 script match HEAD & JSON verbatim), `3ee3c891d98d` (4-line Audit 1 selector fix + read-only `--load-val-lock` committed pre-test), `86c46b5e29e2` (final results + `FINDINGS v2.0.0`). |
| **2. Protected `v0.5.0` Files (`platonic-manifolds`)** | **PASS** | `0` git diff vs `745987b2cda5` (`v0.5.0`) on `zero_nn/coherence_capital.py`, `zero_nn/sparse_coherence_capital.py`, `zero_nn/procrustes_gauge.py`, and `zero_nn/fiber_bundle_lm.py`. |
| **3. Unit Tests (`pytest`)** | **PASS** | `49 / 49` passed (`2.02 s`, `-p no:cacheprovider`, `PYTHONDONTWRITEBYTECODE=1`), including new `P0-1` EMA parity and `P2-8` 10K-token cache overflow tests. |
| **4. SHA-256 Provenance (`11/11` `FINDINGS` + all JSON fields)** | **PASS** | All `11 / 11` table hashes in `FINDINGS:83-93` and every internal `provenance.*` SHA-256 across all 3 R2 JSONs match disk verbatim. |
| **5. NaN / Inf Scan (all 3 R2 JSONs)** | **PASS** | `0` non-finite floats across `val_calibration_wave14_50k_lm_r2.json`, `results_wave14_w1_w2_50k_lm_r2.json`, `results_wave14_w3_w4_w5_symbolic_r2.json`. |
| **6. Zero-NN & Local Path Leak Scan** | **PASS** | `0` NN/autograd/backprop/SGD calls across `wave14_continuous_fiber.py` and both R2 scripts (only docstring disclaimers); `0` local path or username leaks in `FINDINGS`, `PREREGISTRATION_WAVE14_R2_ADDENDUM.md`, `wave14_continuous_fiber.py`, `test_wave14_continuous_fiber.py`. |
| **7. Independent $2^{20}$ Wilcoxon & Holm Recomputation** | **PASS** | `0.0e+00` discrepancy across all W1 (Holm-3), W2 (Holm-7), W3 (Holm-7), W4 (Holm-5), and W5 (Holm-3) raw and adjusted p-values. |
| **8. `P0-1` Live WikiText-103 `val` Article-0 Parity** | **PASS** | `rollout_articles_wave14_aligned` vs `v0.5.0` `rollout_causal_semantic_base` across `2,011` transitions: `max_abs_diff = 3.278e-07`, `min_cos = 0.99999990`. |
| **9. `--load-val-lock` Bit-Identity Verification** | **PASS** | Static diff (`1f8c2b5536c9..3ee3c891d98d`) confirms rebuilt `pgeo_stats_by_lam[0.99]` and `sec_models[1000.0]` (`seed=14002`) execute the exact same deterministic float64 operations and inputs as the `else:` branch; W1 `rank=128` orthogonal rotation invariance verified to `9.437e-16`. |
| **10. Exhaustive `FINDINGS v2.0.0` vs JSON Audit** | **FAIL (`R2-P1-2`)** | All W1, W2-a, W2-b, W3-a, W3-b matched, W4, and W5 table values match JSONs — **except `FINDINGS:224`** (`W3-b` zero-disturbance companion `unconstrained_ridge` and `commuting_abelian_norm` contradict JSON/log). |

---

## 3. Complete Round 1 Closure Matrix (`5 P0`, `12 P1`, `22 P2`)

### 3.1 R1 P0 Blockers (`5 / 5 CLOSED` at P0 Level)

| R1 ID | R1 Blocker | R2 Status | Exact Verification Evidence |
|---|---|---|---|
| **R1 P0-1** | `200× u_0` EMA init bias in `rollout_continuous_curve_with_pivots` | **CLOSED** | `zero_nn/wave14_continuous_fiber.py:283` initializes `state = (1.0 - lam_hi) * u`; unit-sphere `d_raw`/`d_norm` at `:292-299`; verified `max_abs_diff = 3.278e-07`, `min_cos = 0.99999990` vs `v0.5.0` on WikiText-103 `val` Article 0 (`2,011` transitions); unit-tested in `tests/test_wave14_continuous_fiber.py:260-290`. |
| **R1 P0-2** | W1 `r=128` rollout mismatch & `val60k` calibration | **CLOSED** | `bench_wave14_w1_w2_50k_lm_r2.py:476-504, 932-951` routes all 4 ranks through `rollout_articles_wave14_aligned` and calibrates on all `242,366` `val` transitions; strictly monotone `val` (`576.07→514.93`) and `test` (`583.23→518.61`), `3/3` Holm-3 PASS. |
| **R1 P0-3** | W3-b asymmetric `u_noise` injected only into `single_vec_contractive` | **CLOSED** | `bench_wave14_w3_w4_w5_symbolic_r2.py:820, 835-845` injects identical `0.15` inner-slot disturbance into ALL 5 arms in primary matched regime (+ zero-disturbance companion); `H-W3.4` honestly drops to Holm-7 NULL trend (`p_holm7 = 0.1383`). *(See `R2-P2-3` for minor training-target note.)* |
| **R1 P0-4** | W3-a dead `I_outer ⊕ Q_in` code / false attribution | **CLOSED** | `bench_wave14_w3_w4_w5_symbolic_r2.py:335-364, 501-533` executes true unified-64D `block_diag_orthogonal` (`Q_out32 ⊕ I_32`, `I_32 ⊕ Q_in32`, `R_locked32 ⊕ I_32`, verified `0.0e+00` outer drift) alongside explicit `v05_npd_dense_O64_cos` comparator; all 3 W3-a contrasts honestly reported as NULL under 38-noun clustering + Holm-7. |
| **R1 P0-5** | W5 tautological `transverse_repel_rate` / `midpoint_halluc_rate` & non-chained trials | **CLOSED** *(residual P1)* | Closed-form algebraic sign checks (`e_err > 0`, `E(m) < E(z+)`) and independent-step trials are completely removed (`bench_wave14_w3_w4_w5_symbolic_r2.py:1452-1505`); replaced by stateful 5-step Householder-chained trajectories and live `S³ ≅ SU(2)` RK4 integration; `"Anti-Hallucination Solved"` stripped. *(Residual effective-$\alpha$ mislabeling & zero-variance determinism graded as `R2-P1-1`.)* |

### 3.2 R1 P1 Findings (`11 / 12 CLOSED`, `1 PARTIAL` + `2 New R2 P1s`)

| R1 ID | Summary | R2 Status | Exact Verification Evidence |
|---|---|---|---|
| **R1 P1-1** | False "verbatim" grid claim & 12 deviations | **CLOSED** | Complete deviation & grid-edge table in `FINDINGS:286-300`; restored verbatim `bf_sec_grid`, `val P_geo` pivot quantiles, full-`val` W1, 5-fold CV `eps_grid`, `(c², 1/c²)` Goldilocks, W4 `{1..8}×{1..8}` + `syn_40`, Holm-7 (W3) and Holm-5 (W4). |
| **R1 P1-2** | Broken Ridge normal equation & false "exponential divergence" | **CLOSED** | Exact `np.linalg.pinv(R_after, rcond=1e-3)` ALS (`bench_symbolic_r2.py:748-773`) + singular-value report (`max_sv = 1.158, min_sv = 0.717, norm_L8 = 0.801`, mild contraction disclosed in `FINDINGS:225`). |
| **R1 P1-3** | Strawman random-basis `commuting_abelian_norm` | **CLOSED** | `Q_ab_data = real_schur_torus_basis(ops_contractive[0])` + stronger block-factored `commuting_factored_SO2x4` (`bench_symbolic_r2.py:776-800`); both collapse to `0.38%` / `0.63%` vs `89.13%` (`20/0/0`, `p_holm7 = 1.335e-05`). |
| **R1 P1-4** | Hard-coded `I_8` circularity & concealed 30% seed failures | **CLOSED** | Non-identity learned `O(8) ⊕ O(8)` DGP (`:648-650`); 3 deterministic restarts; full median/IQR/min-max and exact 3/20 (`15%`, indices `4, 14, 19`) local-minimum failure disclosure (`FINDINGS:218, 226`). *(See `R2-P2-3` for `8+8` partition disclosure.)* |
| **R1 P1-5** | W2-a wrong token (`blk[1]`) & false `"The"/"In"/"On"` narrative | **CLOSED** | Scores true `blk[0]` (`bi > 0`, `bench_w1_w2_r2.py:153-161, 207-210`), logs exact `val`/`test` `n_pos` + top-10 histograms, discloses `22.9%` `" ="` headings (`FINDINGS:153`); prose-only `val` AUROC verified `0.5441`. |
| **R1 P1-6** | W4-b hero config misreported (`K=1` vs `K=8`) | **CLOSED** | `FINDINGS:251-253` accurately reports `domain_labeled K=8, r=1` (`-0.02629`) alongside separately evaluated `affine_unsup_cluster_diag` (`K=1, r=1`, `-0.02023`) and `affine_domain_oracle_diag` (`-0.02157`). |
| **R1 P1-7** | W4 degenerate sentence metric & post-hoc spin | **CLOSED** *(new P1 on diag)* | Relabeled `frame_ctx_word_dcos`, added matched W4-b domain frames (`:961-970`) and literal `"not"` sentence delta (`:1105-1108`), cleanly called `H-W4.1–H-W4.4b` refuted (`0/5`). *(New `R2-P1-3` flags undisclosed oracle routing + random-`P` floor on the own-midpoint diagnostic.)* |
| **R1 P1-8** | Confounded `H-W2.5` tallied as PASS | **CLOSED** | Added `ctrl_base_fixed_lam_hi` (`73.28` PPL); `H-W2.5` (`73.43`) fails both `base_only` (`2/0/18`) and fixed `0.99` (`0/0/20`) and is excluded from PASS tallies (`FINDINGS:56, 181, 189`). |
| **R1 P1-9** | `H-W2.7` `"strictly orthogonal"` overclaim | **CLOSED** | Reworded to `"strongly complementary (~69% non-overlapping)"` with exact NLL overlap decomposition (`69.26%` retained, `30.74%` / `0.03964` nats overlap, `FINDINGS:190`). |
| **R1 P1-10** | W2-b `"frontier"` overclaim & undisclosed subset | **CLOSED** | `"Frontier"` dropped; `L >= 4`, `js ∈ [1, L-2]`, block n-gram reset, and absence of external baseline explicitly disclosed (`FINDINGS:157`). |
| **R1 P1-11** | Cherry-picked `M = 1.958×` Transformer claim | **CLOSED** | All 4 spectra presented neutrally + `M(λ)` centered/uncentered sweep for `λ ∈ {0.95, 0.98, 0.99, 0.995}` (`FINDINGS:101-117`); Transformer comparison dropped. |
| **R1 P1-12** | Unanchored code, hard-coded commit, reused test sets, "confirms theorem" | **PARTIAL** *(W5 only)* | Pre-run code commits, runtime `git rev-parse`, and reused test-set disclosure (`FINDINGS:42-44, 67`) are **CLOSED**; epistemic framing is cleaned up everywhere except `FINDINGS:282` (`"confirm the exact empirical midpoint-trap collapse at α = -1"`, folded into `R2-P1-1` / `R2-P2-5`). |
| *(Opus P1-14)* | W5 zero-variance deterministic Wilcoxon & `α=0` dominance | **PARTIAL (`R2-P1-1`)** | `H-W5.2` (`0/20/0` tie) and `α = 0 ≥ Goldilocks` are now candidly disclosed (`FINDINGS:282`), but `chained_5step_acc` remains zero-variance `0.0%` vs `100.0%` across all 20 seeds (under mislabeled `α_eff = -1.35` / `-0.35`) and `H-W5.1`/`H-W5.3`/`H-W5.4` are still tallied inside `13/26`. |

### 3.3 R1 P2 Items (`20 / 22 CLOSED`, `2 PARTIAL / CARRIED`)

- **Closed (`20`):** `P2-2` (`U^T W` docstring fixed `:619`), `P2-3` (exact Gram-Schmidt `w_trans` `:1415-1423`), `P2-4` (unit-sphere `d_norm` matches docstring `:185-186, 292-299`), `P2-5` (true Rademacher sign-flip randomization p-value `:143-145`), `P2-6` (true 5-fold CV `:424-441`), `P2-7` (dead `Q_out_basis`, `D_u`/`D_w`, `dr==-1` removed), `P2-8` (unified tested `build_sparse_article_cache_rows` in `zero_nn` + 10K-tok overflow test; unused `householder_origin_reflection` import removed), `P2-9` (2D batch Armijo halves per-row `eta_vec` `:1102-1110` + regression test), `P2-10` (6-way causality audit covers both fixed `0.995` and adaptive pivot `:894-924`), `P2-11` (explicit `5+5+5+5` edge/interior contexts `:860-882` + ALL-9-arm MPS-vs-CPU64 parity `:1078-1116`), `P2-12` (garbled W1 phrasing removed), `P2-13` (W5 `val` sweep compared strictly within `val` `:265`), `P2-14` (removed stale `1.23 s` pytest timing claim), `P2-15` (`val_w2a_n_pos_blk0` stored in JSON `:800`), `P2-16` (Top-1 dip candidly disclosed `FINDINGS:173`), `P2-17` (small `~0.3–0.4%` practical magnitude of `H-W2.4`/`H-W2.6` candidly disclosed `FINDINGS:180, 182, 188`), `P2-18` (`p_raw: null` for `H-W5.4` `:1544`), `P2-19` (genuine Hamilton-product `S³ ≅ SU(2)` RK4 ODE + curvature `:1313-1395`), `P2-20` (noun-clustered bootstrap `:611-614, 1608-1613`), `P2-21` (test nouns AND test verbs excluded from bath `:401-403`).
- **Partial / Carried (`2`):** `P2-1` (residual `"textbook"` / `"ALL unique 3-grams"` lines in `wave14_continuous_fiber.py:16, 378, 501, 567` → `R2-P2-1`), `P2-22` (`frac_pos > 1e-12` fixed `:1140`; W1 `F` projection onto `U`-space `V_r` now candidly disclosed in `FINDINGS:134` → `R2-P2-7`).

---

## 4. Detailed R2 P1 Findings (Major — Required Before Acceptance)

### `R2-P1-1`. Pillar W5 Effective-$\alpha$ Parameterization Mismatch (`α_eff = -1.35` / `-0.35` Labeled as `α = -1` / `0`) & Unclosed Zero-Variance Determinism (`Opus P1-14`)
- **Exact Location:** `experiments/zero_nn_e7_frontier/bench_wave14_w3_w4_w5_symbolic_r2.py:1413, 1435-1450`; `experiments/zero_nn_e7_frontier/FINDINGS_WAVE14_CONTINUOUS_FIBER_2026-11-30.md:48, 59, 267-282, 308`.
- **Mathematical & Reporting Defect:**
  1. `_alpha_eff_for_mode` returns `alpha_ctrl - W_CONF_MEM` (`W_CONF_MEM = 0.35`):
     - `uncurated_alpha_neg1` sets `alpha_ctrl = -1.0` → passes **`α_eff = -1.35`** to `contrastive_spherical_relaxation`. Under $E_{-1.35}(z) = -\frac{1}{2}(z^+\cdot z)^2 - \frac{1.35}{2}(z_{\text{err}}\cdot z)^2$, the error vector carries **`1.35×` more attractive weight** than the target $z^+$, tilting the global minimum strictly toward $z_{\text{err}}$ (forensic check at `c = 0.45`: `cp = 0.7674, ce = 0.9179`, `cp - ce = -0.1504`; versus symmetric midpoint trapping at true `α_eff = -1.0`: `cp = 0.8506, ce = 0.8523`).
     - `positive_only_alpha_0` sets `alpha_ctrl = 0.0` → passes **`α_eff = -0.35`** (not `0.0`), explaining why its relaxed `final_cos_pos` is `0.98445` (trailing `sub_window`'s `0.9979`) instead of `1.0000`.
     - `sub_window`, `goldilocks_val`, and `over_window` all compute `(W_CONF_MEM + target) - W_CONF_MEM = target`, cancelling `W_CONF_MEM` identically.
     - Yet `FINDINGS:59, 269-270, 277, 282` labels the arms `α = -1` and `α = 0` without stating `α_eff = -1.35` / `-0.35`, and claims `H-W5.1` confirms `"the exact empirical midpoint-trap collapse at α = -1"`.
  2. Across all `20` confirmatory seeds, `chained_5step_acc` still has **exact zero variance** (`0.00% ± 0.00%` for `uncurated` vs `100.00% ± 0.00%` for all 4 other regimes), `val` `gold_frac` selection deterministically hits the lower edge (`0.10`), and `H-W5.3` (`0.9778 vs 0.8902`) reflects deterministic $\alpha$-monotonicity. Folding `H-W5.1`, `H-W5.3`, and exact check `H-W5.4` into the headline **`13 / 26`** empirical tally leaves R1 `Opus P1-14` unclosed.
- **Remediation:** Explicitly document `α_eff = α_ctrl - 0.35` (`-1.35` and `-0.35`, dropping `"midpoint-trap collapse at α = -1"` unless re-run with true `α_eff = -1.0` and `0.0`), disclose zero-variance determinism (`std = 0.0%`) on `H-W5.1`, and partition the headline tally cleanly into **`10 / 26` substantive empirical PASS** + **`3 / 26` deterministic/analytic verification PASS (`H-W5.1`, `H-W5.3`, `H-W5.4`)**.

### `R2-P1-2`. Factual Transcription Contradiction in `FINDINGS:224` (W3-b Zero-Disturbance Companion vs R2 JSON Receipt & Log)
- **Exact Location:** `experiments/zero_nn_e7_frontier/FINDINGS_WAVE14_CONTINUOUS_FIBER_2026-11-30.md:224` vs `experiments/zero_nn_e7_frontier/results_wave14_w3_w4_w5_symbolic_r2.json` (`pillar_w3b_multistep_depth8.arms_zero_disturbance_diag`) and `experiments/zero_nn_e7_frontier/run_wave14_w3_w4_w5_symbolic_r2.log:28, 30`.
- **Defect:**
  - `FINDINGS:224` reports: `unconstrained_ridge 88.06% / 100.0% / 0.3177` and `commuting_abelian_norm 0.38% / 0.0% / 1.4018`.
  - Actual locked R2 JSON & log: `unconstrained_ridge` = **`86.75% / 100.0% / 0.4416`** (`+1.31 pp` and `-0.1239` L2 error mismatch!) and `commuting_abelian_norm` = **`0.50% / 0.0% / 1.4032`** (`-0.12 pp` and `-0.0014` mismatch).
- **Remediation:** Correct `FINDINGS:224` to match `results_wave14_w3_w4_w5_symbolic_r2.json` verbatim (`unconstrained_ridge 86.75% / 100.0% / 0.4416`, `commuting_abelian_norm 0.50% / 0.0% / 1.4032`, optionally noting `commuting_factored_SO2x4 0.69% / 0.0% / 1.3927`).

### `R2-P1-3`. Pillar W4 Own-Midpoint Diagnostic Omits Oracle `test_doms` Routing (`W4-b`) and the Strictly Positive `own_midpoint + random_P` Floor (`+0.00346` / `+0.00431`)
- **Exact Location:** `experiments/zero_nn_e7_frontier/bench_wave14_w3_w4_w5_symbolic_r2.py:1207-1219`; `experiments/zero_nn_e7_frontier/FINDINGS_WAVE14_CONTINUOUS_FIBER_2026-11-30.md:58, 250, 257, 261, 309`.
- **Defect & Independent Forensic Verification:**
  1. **Undisclosed oracle routing on `W4-b`:** Line `:1207` sets `dom_p = test_doms` when `test_doms is not None`, so `W4-b`'s `+0.01599` uses **oracle domain labels**, yet `FINDINGS:58, 261, 309` compares it directly against **unsupervised-routed** `affine_domain_fiber` (`-0.02629`, `28.1%` routing acc) rather than `affine_domain_oracle_diag` (`-0.02157`). Under matched unsupervised routing, `own_midpoint + learned_P` is **`+0.01284`** (`W4-b`), and independent unsupervised routing of `te_p`/`te_n` on `W4-a` gives **`+0.00915`** (vs `+0.01072` when `te_n` reuses `te_p`'s cluster).
  2. **Undisclosed non-zero random-projector floor:** Because $m_{\text{new}} = \frac{1}{2}(a+b)$ contains the target $b$, $\|T_{m_{\text{new}}, P}(a) - b\|^2 = \|a-b\|^2 - 4\|Pd\|^2 < \|a-b\|^2$ for **any** nonzero projector $P$ (even random!). Independent 100-draw forensic verification establishes:
     - **`W4-a` (`K=8` unsup, `r=1`):** `own_mid + random_P = +0.00346` vs `learned_P` `+0.01072` (`diff = +0.00726, p = 0.0001`; independent unsup `+0.00915`, `diff = +0.00569, p = 0.0001`).
     - **`W4-b` (`K=8` dom, `r=1`):** `own_mid + random_P = +0.00431` vs `learned_P` oracle `+0.01599` (`diff = +0.01168, p = 0.0058`) and unsup `+0.01284` (`diff = +0.00852, p = 0.0137`).
     - **`W4-b` (`K=1` unsup, `r=1`):** `own_mid + random_P = +0.00410` vs `learned_P` `+0.01562` (`diff = +0.01152, p = 0.0019`).
- **Impact & Remediation:** The underlying transfer finding is **genuinely real (`3.1×–3.7×` over random `P`, `p <= 0.0137`)**, but omitting oracle routing on `W4-b` and the `~27–32%` random-projector geometric floor misrepresents the diagnostic baseline. Disclose both explicitly in `FINDINGS` §1, §6.1, and §8 (and record `own_midpoint + random_P` and unsupervised-routed `own_midpoint` in the W4 script/JSON if re-run).

---

## 5. Detailed R2 P2 Findings (Minor / Polish)

| ID | Location | Issue |
|---|---|---|
| **R2-P2-1** | `zero_nn/wave14_continuous_fiber.py:5, 16, 378, 501, 567` | Residual R1 `P2-1` docstrings/comments still say `"Directly operationalizes all five kernel-verified theorems"`, `"exact textbook 4-level recursive Chen & Goodman"`, and `"from ALL unique 3-grams"` (while `:338-345` was correctly updated to `"Nested-continuation"`). |
| **R2-P2-2** | `FINDINGS:210, 230-231`; `bench_symbolic_r2.py:611-614` | `FINDINGS:210` cites `"+6.83 pp cluster-mean lead"` without noting why equal-weight 38-cluster mean differences (`+6.83 pp` for both `H-W3.1` and `H-W3.2`) differ from the sentence-level table gaps (`+5.83 pp` and `+8.33 pp`) due to unequal cluster sizes (`1..9`), or why `38/40` test nouns appear as `matrix_subj` in `test_d2` (`soldier`, `senator` absent). |
| **R2-P2-3** | `bench_symbolic_r2.py:670, 711-744` | In W3-b, `cal_seqs_dist` targets use `1.0 * (h @ M_true) + u_tr` while `single_vec_contractive` trains with `0.75 * (h @ R_c) + u_tr` (other arms train on clean `cal_seqs`), and `ops_factored` still receives the DGP's `8+8` coordinate partition. Forensic 5-seed ablation (`64001..64005`) shows clean-trained full isometric `O(16)` (`85.75%`) matches `factored` (`84.25%`) while clean-trained `0.75` (`73.00%`) matches code contractive (`70.75%`) — confirming contraction vs isometry drives the gap (and `H-W3.4`/`H-W3.5a/b` are already NULL while `H-W3.6` beats block-factored `SO(2)^4 ⊕ SO(2)^4` `20/0/0`). |
| **R2-P2-4** | `bench_symbolic_r2.py:1376-1379, 1426` | `curv_fd` (`:1376`) is dead/unused (`max_curv_err` evaluates directional derivative `curv_exact_dir` at `:1378`, mislabeled `curv_fd_err`); `_householder_transport` (`:1426`) calls `2 v v^T - I` (`det = -1` reflection in $\mathbb{R}^{128}$) a `"minimal O(128) rotation"`. |
| **R2-P2-5** | `FINDINGS:218-222, 270, 282` | Minor rounding inconsistencies (`0.984450 → 0.9844` vs `0.9845`; mixed half-up/half-even `89.13% / 95.63% / 85.62%`) and residual `"confirm"` phrasing on line `:282`. |
| **R2-P2-6** | `FINDINGS:153` | Candidly discloses `22.9%` `" ="` headings in W2-a `blk[0]`; adding the prose-only AUROC (`0.5441` on `val`, `def = 0.5317`, `sm = 0.5366` after removing `" ="`, vs `0.6028` on `" ="` headers alone) makes W2-a immune to a "heading-only detector" critique. |
| **R2-P2-7** | `bench_w1_w2_r2.py:482, 938`; `FINDINGS:134` | Carried R1 `P2-22`: W1 `r < 128` projects `W`-typed fiber `F` onto `U`-space PCA basis `V_r` (now transparently disclosed at `FINDINGS:134`). |
| **R2-P2-8** | `FINDINGS:294-295` | `sector_fiber` hit lower grid edge `shrink_lam = 1e3` (transparently disclosed); future sweeps should extend down to `{100, 300}` to verify an interior optimum. |

---

## 6. Audited Hypothesis Tally (`26` Pre-Registered Contrasts in R2)

| Audited Classification | Count | Hypotheses |
|---|---:|---|
| **Substantive, verified empirical PASS (clean & properly scoped)** | **10** | `H-W1.1` (`16/0/4`), `H-W1.2` (`20/0/0`), `H-W1.3` (`18/0/2`); `H-W2.1` (`18/0/2`), `H-W2.2` (`13/0/7`); `H-W2.3` (`20/0/0`), `H-W2.4` (`18/0/2`, modest `~0.3%` PPL), `H-W2.6` (`19/0/1`, beats `K=1` `20/0/0`, modest `~0.4%` PPL), `H-W2.7` (`20/0/0`, `69.26%` complementarity); `H-W3.6` (`20/0/0`, beats data-fitted Abelian & block-factored `SO(2)^4`) |
| **Deterministic / analytic verification PASS (separate from stochastic empirical tally per `R2-P1-1`)** | **3** | `H-W5.1` *(zero-variance `100% vs 0%`, executed at `α_eff = -0.35 vs -1.35`)*, `H-W5.3` *(monotone equilibrium target bias)*, `H-W5.4` *(exact `S³ ≅ SU(2)` RK4 + Hessian audit)* |
| **Honest nulls / refutations / adverse controls** | **13** | `H-W2.5` *(adverse, `2/0/18` vs `0.995` & `0/0/20` vs `0.99`)*; `H-W3.1`, `H-W3.2`, `H-W3.3`; `H-W3.4`, `H-W3.5a`, `H-W3.5b` *(Holm-7 trends `p_holm7 = 0.1383`)*; `H-W4.1`, `H-W4.2`, `H-W4.3`, `H-W4.4a`, `H-W4.4b` *(all adverse)*; `H-W5.2` *(exact `0/20/0` tie)* |

---

## 7. Prioritized Remediation Checklist for R3 Dual-Model Closure

1. **Close `R2-P1-1` (W5):** Either fix `_alpha_eff_for_mode` so `uncurated_alpha_neg1` / `positive_only_alpha_0` run true `α_eff = -1.0` / `0.0` (or state `α_eff = α_ctrl - 0.35 = -1.35 / -0.35` verbatim in `FINDINGS` and drop `"midpoint-trap collapse at α = -1"`), disclose zero-variance `std = 0.0%`, and split the headline tally explicitly as **`10 / 26` substantive empirical PASS + `3 / 26` deterministic/analytic verification PASS**.
2. **Close `R2-P1-2` (`FINDINGS:224`):** Correct W3-b zero-disturbance companion numbers to match `results_wave14_w3_w4_w5_symbolic_r2.json` verbatim (`unconstrained_ridge 86.75% / 100.0% / 0.4416`, `commuting_abelian_norm 0.50% / 0.0% / 1.4032`).
3. **Close `R2-P1-3` (W4 `own_midpoint`):** Disclose both oracle `test_doms` routing on `W4-b` (`+0.01599` oracle vs `-0.02157` oracle; `+0.01284` unsup vs `-0.02629` unsup) and the `own_midpoint + random_P` floor (`+0.00346` `W4-a` / `+0.00431` `W4-b`), highlighting the genuine `+0.00726` (`p = 0.0001`) / `+0.01168` (`p = 0.0058`) excess polarity transfer.
4. **Dual-Model R3 Sign-Off:** Once Claude Opus 5.5 CLI quota resets (`after 8:10pm America/Vancouver`), run independent headless Claude Opus 5.5 alongside Neon Xhigh on the remediated R3 `FINDINGS` (and `bench_symbolic` if re-run) to achieve unanimous dual-model `PASS (0 P0, 0 P1)`.
