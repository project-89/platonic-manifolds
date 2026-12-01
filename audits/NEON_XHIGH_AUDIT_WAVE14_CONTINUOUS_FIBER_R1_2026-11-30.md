---
# PROJECT 89 DOCUMENT METADATA
doc_id: audit-neon-xhigh-wave14-continuous-fiber-r1-001
version: 1.0.0
last_updated: 2026-11-30
status: final-r1-audit
author: Neon Xhigh Dual-Model Auditor (reconciled with Claude Opus 5.5)
contributors:
  - Claude Opus 5.5 (Independent Headless Audit)

# DOCUMENT RELATIONSHIPS
parent_docs:
  - doc_id: preregistration-wave14-continuous-fiber-001
    relationship: audits
  - doc_id: findings-wave14-continuous-fiber-001
    relationship: audits
child_docs: []
related_docs:
  - doc_id: coherence-lattice-convergence-ledger-001
    relationship: informs

# CONTENT CLASSIFICATION
domain: intelligence
sub_domain: coherence-lattice
keywords: audit, adversarial, dual_model, neon_xhigh, opus_5_5, wave14, zero_nn, continuous_fiber, conv017

# SYNCHRONIZATION
last_sync: 2026-11-30
sync_notes: Round 1 unified independent Dual-Model Adversarial Audit (Neon Xhigh + Claude Opus 5.5) of the Wave 14 Continuous-Curve Fiber & Symbolic Transport Zero-NN Suite (CONV-017, zero_nn v0.6.0).
---

# Dual-Model Adversarial Audit Report (R1): Wave 14 Continuous-Curve Fiber & Symbolic Transport Zero-NN Suite (`CONV-017`, `zero_nn v0.6.0`)

- **Auditors:** Neon Xhigh (independent mathematical, code, numerical, and forensic execution audit) + Claude Opus 5.5 (independent headless static adversarial audit via `claude -p --model opus --effort high --permission-mode plan`, verbatim report archived at `experiments/zero_nn_e7_frontier/OPUS_AUDIT_WAVE14_CONTINUOUS_FIBER_R1_2026-11-30.md`).
- **Audited Artifacts (read-only; zero repository files modified):**
  1. `platonic-manifolds/zero_nn/wave14_continuous_fiber.py` (`v0.6.0`)
  2. `platonic-manifolds/tests/test_wave14_continuous_fiber.py`
  3. `wayfaring/06_intelligence/coherence_lattice/experiments/zero_nn_e7_frontier/PREREGISTRATION_WAVE14_CONTINUOUS_FIBER.md`
  4. `wayfaring/06_intelligence/coherence_lattice/experiments/zero_nn_e7_frontier/bench_wave14_w1_w2_50k_lm.py`
  5. `wayfaring/06_intelligence/coherence_lattice/experiments/zero_nn_e7_frontier/bench_wave14_w3_w4_w5_symbolic.py`
  6. `wayfaring/06_intelligence/coherence_lattice/experiments/zero_nn_e7_frontier/val_calibration_wave14_50k_lm.json`
  7. `wayfaring/06_intelligence/coherence_lattice/experiments/zero_nn_e7_frontier/results_wave14_w1_w2_50k_lm.json`
  8. `wayfaring/06_intelligence/coherence_lattice/experiments/zero_nn_e7_frontier/results_wave14_w3_w4_w5_symbolic.json`
  9. `wayfaring/06_intelligence/coherence_lattice/experiments/zero_nn_e7_frontier/FINDINGS_WAVE14_CONTINUOUS_FIBER_2026-11-30.md`

---

## 1. Unified Verdict: **`FAIL`** (Unanimous Dual-Model Consensus)

| Auditor | Independent Verdict | Blockers (P0) | Major (P1) | Minor (P2) |
|---|---|---:|---:|---:|
| **Neon Xhigh** (code + math + forensic execution) | **`FAIL`** | **5** | **12** | **10** |
| **Claude Opus 5.5** (independent static audit) | **`FAIL`** | **4** | **15** | **20** |
| **Unified Reconciled R1 Tally** | **`FAIL`** | **5** | **12** *(covers all 15 Opus P1s)* | **22** *(covers all 20 Opus P2s + 2 Neon P2s)* |

### Executive Bottom Line

**What is genuinely solid and survives intact:**
- **Mechanical, cryptographic, causality, and Zero-NN hygiene is clean:** Pre-run git anchor `7c2a7579b4be3944d589cb03d69e4d21e173d50d` matches `PREREGISTRATION_WAVE14_CONTINUOUS_FIBER.md` byte-for-byte; all 4 protected `v0.5.0` files have zero git diff; all `10/10` SHA-256 hashes in `FINDINGS` and `16/16` SHA-256 provenance fields across the 3 JSONs match disk; `48/48` `pytest` pass; `0` NaN/Inf across all 3 JSONs; `0` neural-network/autograd/SGD calls; `0` local path leaks; `0.0e+00` recomputation error on every $2^{20}$ exact Wilcoxon signed-rank and Holm-adjusted p-value across all 5 families.
- **The core Pillar W2-b Language Modeling discoveries are real, strictly causal, and zero-leakage (once scoped properly):** Exact nested-continuation 4-level recursive `MKN-4` (`82.91` PPL) → `+base_only` (`73.88` PPL, `H-W2.3`: `20/0/0`, `p_holm7 = 1.335e-05`) → `+per_tok_fiber` (`73.59` PPL, `H-W2.4`: `19/0/1`, `p_holm7 = 2.861e-05`), and `+unigram_cache` (`70.58` PPL) → `+cache_plus_fb` (`64.90` PPL, `H-W2.7`: `20/0/0`, `p_holm7 = 1.335e-05`, retaining **~70.3%** of Fiber-Bundle's standalone NLL gain on top of exact article unigram caching — strongly complementary, though not "strictly orthogonal"). Notably, because `rollout_continuous_curve_with_pivots` suffers from a `200×` first-token initialization bug (`P0-1`), these `W2-b` gains are actually *conservative* and will likely strengthen once `P0-1` is fixed.

**Why Wave 14 R1 is an unambiguous `FAIL`:**
Five P0 blockers invalidate core library behavior or headline claims in **Pillars W1, W2-b (partially), W3-a, W3-b, and W5**:
1. **`P0-1` (Core `zero_nn v0.6.0` Math Bug — Neon Xhigh root-cause discovery):** `rollout_continuous_curve_with_pivots` (`wave14_continuous_fiber.py:255-270`) initializes `state = u.copy()` (weight `1.0`) and updates `state = lam * state + (1 - lam) * u` (weight `0.005`), giving token `0` of every article (`' ='` in `60/60` val and `60/60` test articles!) **`200×` weight** relative to every subsequent token (`cos(B_wave14, u[' =']) = +0.9989` over the first 50 tokens of Article 0; `cos(B_wave14, B_v05)` drops as low as `-0.0543`).
2. **`P0-2` (W1 Pipeline Mismatch — Convergent Neon Xhigh + Opus `P0-4`):** In W1 (`bench_wave14_w1_w2_50k_lm.py:384-400, 795-801`), truncated arms `r ∈ {52, 105, 118}` use `v0.5.0` `rollout_causal_semantic_base` (`1×` weight on `u_0`), whereas `r = 128` uses `rollout_continuous_curve_with_pivots` (`200×` weight on `u_0`), causing a `val60k` rank inversion (`492.88` worse than `488.89`) and invalidating `H-W1.3` and `dtotal_recovery_fraction = -0.172`.
3. **`P0-3` (W3-b Asymmetric Noise Injection — Convergent Neon Xhigh + Opus `P0-1`):** In `bench_wave14_w3_w4_w5_symbolic.py:641-642, 659-669`, per-step interference noise `u_noise` (`norm = 0.20`) is injected **exclusively** into `single_vec_contractive` (which was also trained without `0.75` or `u_noise`), while `subspace_factored_orth_O16`, `unconstrained_ridge`, and `commuting_abelian_norm` receive **zero** rollout noise, invalidating `H-W3.4`.
4. **`P0-4` (W3-a Dead `I_outer ⊕ Q_in` Code — Convergent Neon Xhigh + Opus `P0-2`):** In `bench_wave14_w3_w4_w5_symbolic.py:194-196, 291-314, 410-439`, `Q_out_basis` and `Q_in_basis` are dead unused variables and `block_diag_orthogonal` is never called in W3-a. The arms actually ran dense `O(64)` `v0.5.0` NPD peeling + folding (`H-W3.1` `R_super` is NULL), so attributing `H-W3.2` (`+12.50 pp`) to Wave 14 Thm 3 subspace factoring is false.
5. **`P0-5` (W5 Tautological Headline Metrics — Convergent Neon Xhigh + Opus `P0-3`):** In `bench_wave14_w3_w4_w5_symbolic.py:1176-1195`, `transverse_repel_rate` (`e_err > 0 ⇔ α > c²`) and `midpoint_halluc_rate` (`E(m) < E(z⁺) ⇔ α < -1/(1+2c)`) are deterministic closed-form algebraic identities of `(α, c)` with zero empirical dependence on the `3,102` 50K pairs; furthermore, "5-step symbolic branching trajectories" (`:1156-1199`) are 5 independent single-step trials AND-ed together with zero state propagation.

After applying all P0 and P1 findings, **6 of 24** pre-registered hypotheses remain substantive, non-trivial, valid empirical passes (`H-W1.2` [near-trivial 52 vs 105], `H-W2.3`, `H-W2.4`, `H-W2.6` [scoped], `H-W2.7` [complementarity], `H-W3.2` [re-attributed to v0.5.0 NPD peeling]), plus **3** true analytic/unit-test checks (`H-W5.1`, `H-W5.3`, `H-W5.4`), versus the **13 / 24** claimed in `FINDINGS`.

---

## 2. Independent Mechanical & Numerical Verification Summary

All mandatory independent checks were executed via `.venv/bin/python3`, `git`, and `pytest` against the live repository:

| Check | Result | Evidence |
|---|---|---|
| **1. Pre-run Git Anchor (`wayfaring`)** | **PASS** | `7c2a7579b4be3944d589cb03d69e4d21e173d50d` (`2026-11-30 13:32:09 -0700`) matches `PREREGISTRATION_WAVE14_CONTINUOUS_FIBER.md` byte-for-byte (`cmp` exit 0). |
| **2. SHA-256 Provenance (10 `FINDINGS` + 16 JSON fields)** | **PASS** | `10/10` table hashes and `16/16` JSON provenance fields match disk verbatim. |
| **3. Protected `v0.5.0` Files (`platonic-manifolds`)** | **PASS** | `0` git diff on `coherence_capital.py`, `sparse_coherence_capital.py`, `procrustes_gauge.py`, `fiber_bundle_lm.py` (only `zero_nn/__init__.py` modified and `zero_nn/wave14_continuous_fiber.py` added). |
| **4. Unit Tests (`pytest`)** | **PASS** | `48 / 48` passed (`1.78 s`, `-p no:cacheprovider`, `PYTHONDONTWRITEBYTECODE=1`). |
| **5. Zero-NN Compliance** | **PASS** | `0` imports or calls to `torch.nn`, `autograd`, `.backward()`, `optim`, `SGD`, `Adam`, `requires_grad` across `wave14_continuous_fiber.py`, `bench_wave14_w1_w2_50k_lm.py`, `bench_wave14_w3_w4_w5_symbolic.py` (only docstring disclaimers). |
| **6. NaN / Inf Scan (all 3 JSONs)** | **PASS** | `0` non-finite floats across `val_calibration_wave14_50k_lm.json`, `results_wave14_w1_w2_50k_lm.json`, `results_wave14_w3_w4_w5_symbolic.json`. |
| **7. Local Path Leak Scan** | **PASS** | `0` occurrences of local home-directory paths or host usernames in `PREREGISTRATION`, `FINDINGS`, `wave14_continuous_fiber.py`, `test_wave14_continuous_fiber.py`. |
| **8. Independent $2^{20}$ Wilcoxon & Holm Recomputation** | **PASS** | `0.0e+00` discrepancy across all 20-chunk (`W1`, `W2`) and 20-seed (`W3-b`, `W5`) raw and Holm-adjusted p-values, plus exact Holm verification of `W3` and `W4`. |
| **9. Brute-Force Textbook 4-Level MKN-4 Equivalence** | **PASS (with boundary note)** | Exact `0.000e+00` max abs diff vs nested-from-`u4` 4-level Chen–Goodman reference (`row_sum_err = 3.331e-16`; EOS edge case `0.000e+00`). Differs by `2.408e-02` on synthetic short articles (`L ∈ {3..25}`) vs a reference deriving Level-2/Level-1 continuation counts from *all* non-EOS 3-grams/2-grams rather than suffixes of non-EOS 4-grams (see `P2-1`). |
| **10. W4-b Split Disjointness & Prefix Check** | **PASS** | `160` total words / `160` unique across `W4B_DOMAINS`; `0` overlap across `cal`/`val`/`test`/`neutral_nouns_40`; `0` `un-/in-/im-/il-/ir-/non-/dis-` prefix pairs. |

---

## 3. Dual-Model Reconciliation of Helper-Dependent Hypotheses

Claude Opus 5.5 audited statically without the external helper files (`rollout_causal_semantic_base`, `build_centered_semantic_atlas`, `make_fiber_vec`, `peel_real_english_npd`, `group_articles_with_meta`, `procrustes_gauge.py`) and transparently flagged helper-dependent claims. Neon Xhigh inspected all helpers and verified them numerically on disk:

1. **Reconciling Opus `P0-4` (W1 `r=128` vs `r<128` mismatch):** Opus suspected `U_cent` in `r=128` was un-normalized compared to unit-normalized `U_r` in `r<128`. Direct inspection of `fiber_bundle_lm.py:95` and runtime verification confirm `U_cent` active rows **are** unit-normalized (`min = 0.99999994, max = 1.0`). Instead, Neon Xhigh identified the **actual, far more severe root cause** (`P0-1`): `rollout_continuous_curve_with_pivots` (`wave14_continuous_fiber.py:255-270`) initializes `state = u.copy()` (giving token 0 `' ='` a **`200×` weight**), whereas `rollout_causal_semantic_base` (`fiber_bundle_lm.py:166-171`) gives every token equal `1×` weight before decay! Both mechanisms explain the exact `val60k` rank inversion Opus spotted (`492.88` worse than `488.89`), and Neon Xhigh confirmed `P0-1` corrupts `B_curve` across **both W1 and W2**.
2. **Reconciling Opus `P1-7` second half (`deflection_norm` token-norm factor):** Because `U_cent` active rows have exact unit norm `1.0`, `||u_t||` is constant (`1.0`) on all active tokens in WikiText-103 — so token-norm weighting did **not** cause W2-a's `0.4656` AUROC inversion. Rather, the inversion is caused by (i) the `blk[1]` wrong-token bug confirmed by both auditors (`blk[1]` is `' ='` 646/2,824 times, `' the'` 162 times, `' of'` 37 times, `'haw'` 32 times) plus (ii) the `200× u_0 = ' ='` anchor pinning `b_prev` to `' ='` (and note even with clean EMA on `blk[0]`, `def_only` stays `0.4805` while `sm_only` rises from `0.5127` to `0.5471`). The `deflection_norm` docstring/code mismatch (`wave14_continuous_fiber.py:178-179` vs `:269-274`) remains a valid `P2` bug for arbitrary non-unit inputs.
3. **Reconciling Opus `P1-9` (`commuting_abelian_norm` strawman basis):** Neon Xhigh ran a 5-seed forensic ablation (`seeds 64001..64005`) fitting `Q_ab` from the data-fitted `O(16)` Procrustes operator (`7.00%` L=8) and also testing a block-factored `I_8 ⊕ SO(2)^4` Abelian baseline (`5.50%` L=8). Both still collapse against non-Abelian `O(8)` chains (vs `63.25%` factored `O(16)`), proving the underlying non-Abelian mathematical advantage is genuine — while confirming Opus's `P1-9` that the executed random-`Q_ab` code is a broken baseline that must be fixed before `H-W3.6` can stand.

---

## 4. Detailed P0 Findings (Blockers — Must Fix Before Acceptance)

### P0-1. Core `zero_nn v0.6.0` Math Bug: `200×` First-Token (`u_0 = ' ='`) Initialization Bias in `rollout_continuous_curve_with_pivots`
- **Source:** Neon Xhigh root-cause discovery (explains Opus `P0-4` + deepens W1, W2-a, W2-b).
- **Exact Location:** `platonic-manifolds/zero_nn/wave14_continuous_fiber.py:255-270` (specifically line `:256` `state = u.copy()` vs line `:269` `cand_raw = lam_hi * state + (1.0 - lam_hi) * u`).
- **Mathematical Defect:** On the first non-EOS token of every article (`not has_prev`), `state` is initialized to `1.0 * u_0` instead of `(1 - lam_hi) * u_0` (or bias-corrected EMA `state / (1 - lam^{t+1})`). Every subsequent token enters with weight `1 - lam_hi` (`0.005` at `lam_hi = 0.995`). Thus:
  $$\text{state}_k = \lambda^k u_0 + (1 - \lambda)\sum_{j=1}^{k} \lambda^{k-j} u_j$$
  giving token `0` **`1 / (1 - λ) = 200×`** the weight of token `1`! At token `k = 100`, token `0` still carries $\lambda^{100} = 60.6\%$ of the entire state mass, versus $39.4\%$ for tokens `1..100` combined.
- **Forensic Impact (Measured on Disk):**
  - **60 / 60** WikiText-103 `val` articles and **60 / 60** `test` articles start with token `' ='` (from Wikipedia article title headers `= Title =`).
  - Over the first 50 transitions of `val` Article 0, `mean cos(B_wave14, u[' =']) = +0.9989` (vs `+0.2926` for `v0.5.0`'s equal-weight `rollout_causal_semantic_base`).
  - Across all `242,366` `val` transitions, `cos(B_wave14, B_v05)` has mean `0.9269`, 10th percentile `0.7058`, and minimum **`-0.0543`** (max L2 diff `1.4521`).
  - Distorts `B_val_trajectory` spectral dimensions in `FINDINGS` §3.1: buggy `200× u_0` gives `(d_eff = 17.56, d_total = 34.38, M = 1.958×)` vs clean equal-weight EMA `(d_eff = 19.57, d_total = 38.64, M = 1.974×)`.
  - Doubly confounds `H-W2.5` (`pivot_base` with `lam_hi = 0.99` cuts the spurious `u_0` weight from `200×` to `100×` and decays it twice as fast) and corrupts `W2-b` `sector_fiber` spherical Lloyd centroids (trained on `200× u_0`-pinned `B_curve`).
- **Remediation:** Fix `wave14_continuous_fiber.py:256` to `state = (1.0 - lam_hi) * u` (or exact equivalent `state = u` with `state = lam * state + u` when `use_adapt=False`, or exact cumulative weight tracking `w_tot = lam_t * w_tot + (1 - lam_t)` initialized at `w_tot = 1 - lam_hi` so unit-normalized `b_t = state / ||state||` gives every token consistent scale; add a unit test verifying exact parity with `rollout_causal_semantic_base` when `adaptive_lambda_lo=None` and `sif_w=1`!). Re-run W1 and W2 calibration + confirmatory test.

### P0-2. Pillar W1 Pipeline Mismatch: `r = 128` Uses a Different Rollout Algorithm From Truncated Ranks `r ∈ {52, 105, 118}`
- **Source:** Convergent Neon Xhigh + Opus `P0-4`.
- **Exact Location:** `experiments/zero_nn_e7_frontier/bench_wave14_w1_w2_50k_lm.py:384-400` (`val60k`) and `:795-801` (`test`).
- **Defect:** For `r_val < 128` (`r_half_deff=52`, `r_deff=105`, `r_dtotal=118`), `B_r` is computed via `v0.5.0`'s `rollout_causal_semantic_base` (`1×` weight on `u_0`). For `r_val == 128` (`r_full`), the `else` branch reuses `val_ev["B_curve"]` / `ce["B_curve"]` from `rollout_continuous_curve_with_pivots` (`200×` weight on `u_0`, `P0-1`).
- **Evidence & Impact:** On `val60k`, `r_full = 128` scores *worse* (`492.88` PPL) than `r = 118` (`488.89`) and `r = 105` (`491.40`), then flips to best on `test` (`529.01`). This breaks apples-to-apples rank comparability and invalidates `H-W1.3`, `ppl_diff_dtotal_minus_full`, and `dtotal_recovery_fraction_of_deff_to_128 = -0.172` (`FINDINGS:63,120,126,128`).
- **Remediation:** Route `r = 128` through the exact same rollout function as `r < 128` (and calibrate on full `val`, not `val60k`). Recompute W1 and Holm-3.

### P0-3. Pillar W3-b Asymmetric Interference Noise: ONLY `single_vec_contractive` Receives `u_noise`, Invalidating `H-W3.4`
- **Source:** Convergent Neon Xhigh + Opus `P0-1`.
- **Exact Location:** `experiments/zero_nn_e7_frontier/bench_wave14_w3_w4_w5_symbolic.py:608-626` (training), `:641-642` (`u_noise` draw), `:659-669` (evaluation loop).
- **Defect:** `u_noise` (random ambient vector of norm `0.20` per step) is added **only** inside `if arm == "single_vec_contractive": h = 0.75 * (h @ ops_m[op]) + u_noise[step_i]`. The hero `subspace_factored_orth_O16` (as well as `unconstrained_ridge` and `commuting_abelian_norm`) receives **zero** rollout noise — not even in the inner subspace — contradicting `PREREGISTRATION:110` ("inner-clause interference" as a benchmark property) and even its own comment at `:641`. Moreover, `single_vec_contractive` was fitted (`:608-626`) without `0.75` or `u_noise` (note that without `u_noise`, `0.75 * (h @ R) / ||...||` is identical to `h @ R`).
- **Forensic Impact (5-seed ablation, `64001..64005`, `L=8`):**
  - `full_O16` without noise: **`56.75%`** vs with `0.75 + 0.20 u_noise`: **`35.25%`** (`-21.5 pp` pure injected noise penalty).
  - `factored_O16` without noise: **`63.25%`** vs with inner-slot `0.75 + 0.20 u_noise`: **`49.00%`**.
  - Headline `H-W3.4` (`+46.06 pp`, `19/0/1`, `p_holm6 = 9.537e-05`, `FINDINGS:56,200`) is invalid as an apples-to-apples test.
- **Remediation:** Inject matched interference noise cleanly across arms (e.g., identical inner-slot disturbance into inner coordinates for block-factored vs ambient mixing for coupled single-vector recurrence, clearly specifying the physics), train contractive operators under their evaluation recurrence, and rerun W3-b + Holm-6.

### P0-4. Pillar W3-a False Mechanism Attribution: Block-Orthogonal `I_outer ⊕ Q_in` Is Dead Code and Never Executed
- **Source:** Convergent Neon Xhigh + Opus `P0-2`.
- **Exact Location:** `experiments/zero_nn_e7_frontier/bench_wave14_w3_w4_w5_symbolic.py:194-196` (dead `Q_out_basis`, `Q_in_basis`), `:291-314` (dense `O(64)` `R_out`, `R_in`, `R_locked`), `:410-439` (evaluation loop).
- **Defect:** `PREREGISTRATION:103` and `FINDINGS:57,179,259` name the hero arms `wave14_subspace_factored_npd_cos` / `wave14_subspace_factored_npd_mahal` and claim they execute Wave 14 Thm 3's block-orthogonal `I_outer ⊕ Q_in` (`O(64)`). In reality, `Q_out_basis` and `Q_in_basis` (`:195-196`) are **never referenced anywhere in the file**, and `block_diag_orthogonal` is never called in `run_pillar_w3a`. The code actually executes two separate dense `O(64)` state rollouts via `v0.5.0`'s `peel_real_english_npd` + `fold_sequence_with_r_super`. Because `H-W3.1` (`R_super` vs `span_deletion_only`) is **NULL** (`p_holm6 = 0.1928`), the statistically genuine `H-W3.2` gain (`25.00%` vs `12.50%`, `+12.50 pp`, `p_holm6 = 0.0084`) comes from **`v0.5.0` NPD clause peeling/isolation**, NOT Wave 14 `I_outer ⊕ Q_in` subspace factoring.
- **Remediation:** Either implement true block-orthogonal `I_outer ⊕ Q_in` transport in `W3-a` and rerun, or rename the arms (e.g. `v05_npd_peel_fold_cos`), delete dead `Q_out_basis`/`Q_in_basis`, and accurately attribute `H-W3.2` to clause peeling (adding a peel-only flat-bank control to isolate peeling from `R_super`).

### P0-5. Pillar W5 Tautological Headline Metrics (`transverse_repel_rate`, `midpoint_halluc_rate`) & Non-Chained "5-Step Trajectories"
- **Source:** Convergent Neon Xhigh + Opus `P0-3` (+ Opus `P1-14`).
- **Exact Location:** `experiments/zero_nn_e7_frontier/bench_wave14_w3_w4_w5_symbolic.py:1156-1199`.
- **Defect:**
  1. **Tautological `transverse_repel_rate` (`:1194-1195`):** Checks `e_err > 0.0 and cp > ce`, where $E_\alpha(z_{\text{err}}) = \frac{1}{2}(\alpha - c^2)$. Thus `e_err > 0` is literally the algebraic inequality $\alpha > c^2$ — `False` (`0%`) by construction for `α = 0` and `α = 0.5c²`, and `True` (`100%`) by construction for `goldilocks` and `over_window`.
  2. **Tautological `midpoint_halluc_rate` (`:1176-1179`):** $E_\alpha(m_u) < E_\alpha(z^+) \iff \alpha < -\frac{1}{1+2c}$, which holds for **all** $c \in (0, 1)$ at $\alpha = -1$ (`100%`) and **never** holds for $\alpha \ge 0$ (`0%`). Neither rate depends empirically on the `3,102` 50K pairs.
  3. **Non-chained "5-step branching trajectories" (`:1156-1199`):** Each of the 5 steps draws an independent pair `(zp, ze)`, initializes a fresh `z0`, and relaxes independently with zero state carry-over across steps — 5 i.i.d. single-step trials AND-ed together.
  4. **Deterministic zero-variance outcomes + `α = 0` dominance:** At `α ∈ {-1, 0}`, relaxation deterministically converges to `m_u` (`0.0%` acc) or `z+` (`100.0%` acc, `cos_pos = 1.0000`), rendering `20/0/0` Wilcoxon p-values degenerate. On every non-tautological metric (`acc` and `cos_pos`), `positive_only (α = 0)` ties or strictly beats `goldilocks_val` (`100%` vs `100%`, `1.0000` vs `0.9847`).
- **Impact:** Invalidates headline claims "`flips transverse error repulsion from 0.0% → 100.0%`" (`FINDINGS:61,231`) and "`Anti-Hallucination Solved Analytically`" (`FINDINGS:259`).
- **Remediation:** Remove/relabel both rates as analytic identities, strip empirical claims of contrastive benefit until a genuinely stateful, competing-basin dynamic task is constructed where `α = 0` fails to escape `z_err` (e.g., multi-attractor basin where `z_err` has positive coupling in the uncurated memory, not a single-attractor `α = 0` potential that ignores `z_err`!).

---

## 5. Detailed P1 Findings (Major — Required Before Acceptance)

| ID | Pillar / Scope | Opus Ref | Concise Defect & Exact Location | Required Fix |
|---|---|---|---|---|
| **P1-1** | Suite-wide Governance | `P1-1` | **False "verbatim" grid fidelity claim (`FINDINGS:252`) & 12 undisclosed preregistration deviations:** (1) `bf_sec_grid = [0.25, 0.5, 1.0, 1.5]` drops `0.0` & `2.0` (`bench_w1_w2:474` vs `PREREG:78`); (2) pivot threshold uses `deflection_norm` only (`:461`), not `val P_geo` (`PREREG:79`); (3) W1 calibrated on first `60k`/`242k` `val` tokens (`:374` vs `PREREG:63`); (4) W3-a Mahalanobis `eps_grid = [0.005, 0.02, 0.1, 0.5, 2.0]` evaluated on `cal_d1[:80]` with NO CV (`bench_symbolic:334-351`, despite `:325` claiming `5-fold CV`) vs `PREREG:103` `{0.01, 0.1, 1.0, 10.0}` on CV; (5) W5 `goldilocks_val` scaled into `(c², 1.0]` (`:1171`), not `(c², 1/c²)` (`PREREG:134`, `FINDINGS:231`); (6) `H-W3.5` puts only accuracy in Holm-6, L2 outside (`:1305,:1316`); (7) `H-W4.4` splits `random_affine_matched` out of Holm-4 (`:1066-1072`); (8) `H-W5.1/5.2` test accuracy only (`:1246-1247`) under `Holm-3 + exact` vs `Holm-4` (`PREREG:135`; note Holm-4 with `p=0.0` yields identical `5.722e-06`); (9) W4-a `+40 syn` (`PREREG:122`) never evaluated; (10) W4-b `k_grid=[1,4,8]`, `r_grid=[1,2,3,4]` (`:1054-1055`); (11) single prereg script name split into two scripts; (12) `val60k` deviation omitted from §7.6. | Replace `FINDINGS:252` with a complete, transparent deviation table; rerun preregistered `bf_sec_grid`, `P_geo` pivot threshold, full-`val` W1, and `eps_grid` CV. |
| **P1-2** | Pillar W3-b (`H-W3.5`) | `P1-8` | **Broken `unconstrained_ridge` normal equation & false "exponential divergence" claim:** `bench_symbolic:572-581` back-propagates target via `yn @ R_after.T`, which is mathematically invalid for non-orthogonal `A_est`, yielding unstable bimodal fits (`49.0%` already at `L=1`!). Forensic singular-value audit on seed `64001` (`max_sv = 1.17..1.23`, `min_sv = 0.024..0.086`, `||h @ A^8|| = 0.67..0.97`) confirms Ridge **contracts** sublinearly (`L2 err 0.569 -> 0.742`), contradicting "exponential divergence" (`FINDINGS:56`, `PREREG:117`). | Fit Ridge via exact alternating least squares (`pinv(R_after)` or exact Kronecker/stepwise LS); report the true error-vs-depth curve honestly. |
| **P1-3** | Pillar W3-b (`H-W3.6`) | `P1-9` | **Strawman `commuting_abelian_norm` basis:** `bench_symbolic:587-589` locks `Q_ab = real_schur_torus_basis(R_init[0])` to an unlearned random Gaussian matrix (destroying even the commuting `I_8` outer block; `L=1` acc `2.31% < L=2` `7.25%`). Neon Xhigh's 5-seed check confirms a data-fitted `Q_ab` (`7.00%`) and block-factored `I_8 ⊕ SO(2)^4` (`5.50%`) still fail on non-Abelian `O(8)` chains, so fixing the baseline will preserve the qualitative conclusion honestly. | Fit `Q_ab` from data (e.g., data-fitted `O(16)` Procrustes or joint approximate diagonalization) and/or evaluate `I_8 ⊕ SO(2)^4`, then rerun `H-W3.6`. |
| **P1-4** | Pillar W3-b | `P1-10` | **DGP circularity & undisclosed 30% seed fit-failure rate:** Hero hard-codes `I_8` from the DGP (`:518,:557`) while no comparator gets `I_8` (guaranteeing `100%` outer retrieval and making per-step normalization a no-op for the hero). Meanwhile, `6/20` seeds (`30%`: indices `4, 10, 13, 14, 15, 16`) get trapped in multi-step Gauss-Seidel local minima (`L=8` acc `12.5%–41.25%`, L2 err `0.68–0.91`), concealed by reporting only the `78.12%` mean (`FINDINGS:56,190`). | Disclose DGP structure advantage, test a non-identity outer evolution, and report the bimodal per-seed distribution (median/IQR + failure count). |
| **P1-5** | Pillar W2-a | `P1-7` | **Wrong boundary token (`blk[1]` vs `blk[0]`) invalidates `"The"/"In"/"On"` explanation:** `bench_w1_w2:119-127` marks `para_b[0] = True` at `js = 1` (`blk[1]`), NOT `blk[0]`. Direct token histogram on WikiText-103 test: `blk[0]` top tokens are `(' =', 648), (' The', 412), (' In', 172), (' On', 97)`, whereas the scored `blk[1]` top tokens are `(' =', 646), (' the', 162), (' of', 37), (' ,', 33), ('haw', 32)`. Thus `FINDINGS:64,143` blames tokens that were never scored; scoring true `blk[0]` raises `sm_only` AUROC `0.5127 → 0.5471` (while `def_only` remains `0.4805` under clean EMA). | Score `blk[0]` explicitly (with clean EMA from `P0-1`), remove the false `"The"/"In"/"On"` explanation, and label `def_only`/`sm_only` decomposition as exploratory. |
| **P1-6** | Pillar W4-b | `P1-11` | **Hero configuration factually misreported in `FINDINGS`:** `bench_symbolic:862` sets `hero_mu = dom_mdl_u` (**`K = 8` domain-labeled clusters, `r = 1`**), discarding `val_selected_unsup_cfg` (`K = 1, r = 1`, positive `val_bidir = +0.00745`, never evaluated on test). `FINDINGS:216,250` falsely reports `(K=1, r=1)` and cites it as a grid-edge hit, contradicted by `unsupervised_domain_routing_acc = 28.125%` (`> 12.5%` 8-way chance). | Fix `FINDINGS:216,250` to report `(K=8 domain-labeled, r=1)` (and evaluate/report unsupervised `K=1` separately if desired). |
| **P1-7** | Pillar W4 | `P1-12`, `P1-13` | **Degenerate "sentence" metric + unsupported post-hoc theorem-confirmation spin:** (1) `bench_symbolic:886-899` inserts no `"not"` token (`normalize(f_sum + T(Zp))`), reducing sentence Δcos to frame-diluted word Δcos (`≈ word/13`), and W4-b reuses semantically mismatched W4-a frames (`:891,:1050`); (2) calling refuted `H-W4.3` an "empirical confirmation of Wave 14 Thm 4's exact midpoint mismatch penalty" (`FINDINGS:65,222`) is contradicted by learned projectors performing *worse* than random projectors with the **exact same midpoints** (`p_raw = 0.012`), pointing to polarity-axis mismatch `-2(I-P)d` as well. | Relabel as "frame-diluted word Δcos" (or construct real negation sentences with matched frames), call `H-W4.3` refuted, and add own-midpoint vs learned-axis decomposition diagnostics. |
| **P1-8** | Pillar W2-b (`H-W2.5`) | `P1-2` | **Confounded `H-W2.5` counted as PASS in `13/24` and `5/5` headlines:** Although §7.1 candidly discloses that `lam_hi = 0.99` vs `base_only` `0.995` confounds `H-W2.5` (and at matched `0.995`, pivot lost `74.48` vs `74.42` on `val`), `FINDINGS:43,48` still tallies it as a headline PASS — now doubly confounded by `P0-1` (`lam_hi = 0.99` halves the `200× u_0` bug). | Exclude `H-W2.5` from confirmed-pass tallies; test pivot adaptation against a matched fixed-`λ` baseline after fixing `P0-1`. |
| **P1-9** | Pillar W2-b (`H-W2.7`) | `P1-3` | **"Strictly orthogonal" and "proves beyond doubt" overclaim contradicted by NLL decomposition:** Overall NLL drops are `MKN→cache: -0.1609`, `MKN→FB: -0.1192`, `MKN→cache+FB: -0.2448` → `0.0353` nats (**~30%** of FB's standalone gain) overlaps with the cache, while **~70%** (`-0.0842` nats/chunk, `-5.68` PPL) is genuinely retained (`FINDINGS:53,169,258`). Also `cache+FB` received an extra `bb` recalibration on `val` (`:585`). | Reword to "strongly complementary (~70% of Fiber-Bundle NLL gain retained atop exact unigram caching)" and report the overlap decomposition explicitly. |
| **P1-10** | Pillar W2-b | `P1-4` | **"Pure-Physics 50K LM Frontier Reached 64.90 PPL" lacks external comparator & protocol disclosure:** Evaluation skips blocks with `L < 4` and each block's first 2 tokens (`js = 1..L-2`, `bench_w1_w2:118-123`) and resets n-gram contexts per block, without comparing against any external standard baseline (e.g., KN-5 + cache or matched-subset small Transformer). | Drop "frontier" framing, explicitly disclose the `L >= 4` / `js >= 1` evaluation subset, and add an external baseline on identical positions when claiming competitiveness. |
| **P1-11** | Pillar W1 | `P1-6` | **Cherry-picked `M = 1.958×` Transformer comparison & λ-dependence:** Of 4 reported multipliers (`1.121, 1.134, 1.958, 1.259`), only `B_val_trajectory` is headlined (`FINDINGS:63,111`), despite depending strongly on uncentered EMA `λ = 0.995` (and `P0-1` `200× u_0`: clean EMA gives `d_eff = 19.57, d_total = 38.64, M = 1.974×`), while the actual W1 truncation sweep used `U_cent` (`M = 1.121×`, only 7.6% energy between `105` and `118`, underpowering `H-W1.1`). | Present all 4 spectra neutrally, sweep `M(λ)` centered vs uncentered under clean EMA, and drop the unmatched Transformer Lohe Anatomy comparison. |
| **P1-12** | Governance & Epistemics | `P1-5`, `P1-15` | **Unanchored benchmark code, reused test sets, hard-coded commit hash, and "confirms Lean theorem" category error:** Only the prereg markdown (not `wave14_continuous_fiber.py` or bench scripts) was committed before runs; the git hash is hard-coded (`bench_w1_w2:647,1000`, `bench_symbolic:1327`) rather than verified via `git rev-parse`; test sets in W2-b, W3-a, W4-a are reused from `CONV-012..014`; and empirical runs test modeling *assumptions/predictions*, never "empirically confirming" already-proved Lean 4 theorems (`FINDINGS:38,65,222`, `PREREG:138`). | Record pre-run code commits, verify commit hash dynamically, disclose run counts & `Nth`-use status of reused test sets, and replace "confirms theorem" with "consistent/inconsistent with theorem assumptions/predictions". |

---

## 6. Detailed P2 Findings (Minor / Polish)

| ID | Location | Issue |
|---|---|---|
| **P2-1** | `wave14_continuous_fiber.py:307-312, 418-487` | Docstring says Level-2 continuation counts come from "ALL unique train 3-grams"; code derives them from suffixes of non-EOS 4-grams (`2.408e-02` diff vs all-non-EOS 3-grams on short synthetic articles; exact `0.000e+00` vs nested-from-`u4`). Also unigram uses `uni_eps=1e-6` additive smoothing rather than uniform interpolation. Relabel as "nested-continuation MKN-4". |
| **P2-2** | `wave14_continuous_fiber.py:586` vs `:626,638` | Docstring in `fit_base_sector_operators_single_stage` writes `M_sec[k] = sum W_next^T U_prev` (transposed relative to the implemented row convention `U^T W`). *(Neon Xhigh)* |
| **P2-3** | `bench_wave14_w3_w4_w5_symbolic.py:1184-1185` | `w_trans` Gram-Schmidt subtracts `zp` then `ze` without orthogonalizing `ze` against `zp` (`<zp, ze> = c ∈ [0.45, 0.85]`), leaving `<w_trans, zp> != 0`. *(Neon Xhigh)* |
| **P2-4** | `wave14_continuous_fiber.py:178-179` vs `:269-274` | `d_norm` docstring omits `||u_t||` factor present in code for non-unit `U_centered` inputs (harmless on unit-norm `U_cent`, buggy for general inputs). |
| **P2-5** | `bench_wave14_w3_w4_w5_symbolic.py:120,128-131` | `paired_bootstrap_ci_p` docstring says "exact Monte Carlo" and "sign-flip / centered bootstrap" p-value; code computes uncentered percentile-inversion p-value. |
| **P2-6** | `bench_wave14_w3_w4_w5_symbolic.py:325` | Comment claims `5-fold CV` for Mahalanobis `eps`; code does a single pass over `cal_d1[:80]`. |
| **P2-7** | `bench_wave14_w3_w4_w5_symbolic.py:194-196, 763-766, 976` | Dead code: unused `Q_out_basis`/`Q_in_basis`; unused `D_u`/`D_w` SVDs; `if dr == -1` dead branch. |
| **P2-8** | `wave14_continuous_fiber.py:655-704` vs `bench_w1_w2:180-215` | Tested module function `rollout_article_unigram_cache_logprobs` (rescale at `1e-100`) is not called by the benchmark, which uses an untested duplicate `build_sparse_article_cache_rows` (rescale at `1e-20`). `householder_origin_reflection` & `apply_affine_reflection` are imported but unused in `bench_symbolic`. |
| **P2-9** | `wave14_continuous_fiber.py:1022-1024` | In 2D batch mode, `contrastive_spherical_relaxation` never halves `eta` on Armijo rejection (rows freeze), unlike 1D mode (W5 uses 1D only). |
| **P2-10** | `bench_wave14_w1_w2_50k_lm.py:737-746` vs `:872,903` | Causality audit runs the pivot trajectory (`lam_hi=0.99`, adaptive), not the exact `lam=0.995` non-adaptive trajectory scored in `base_only`/`sector_fiber` (same underlying function, so causality holds by inspection). |
| **P2-11** | `bench_wave14_w1_w2_50k_lm.py:716, 937-942` | "20 edge/interior contexts" are `linspace` indices rather than explicit block-start (`p2=-1`) / zero-count contexts; MPS parity checks 4 of 7 arms (omits `pivot`, `sector`, `cache_only`). |
| **P2-12** | `FINDINGS:63, 128, 249` | Garbled phrasing in line `:63`; claiming `bb=2.0` "directly explains" `r=118` failing on test is unsupported because `r=118` beat `r=105` on `val60k` at `bb=2.0`. |
| **P2-13** | `FINDINGS:251` | Compares **test** `cos_pos = 0.9847` (at `0.25`) against **val** `cos_pos = 0.9594` (at `1.0`); `val` at `0.25` is `0.9843`. |
| **P2-14** | `FINDINGS:81` | Reports `pytest` runtime as `1.23 s` (re-run `1.78 s`); `48/48` count is exact. |
| **P2-15** | `FINDINGS:136` | `val` `n_pos = 2,400` printed to stdout but omitted from `val_calibration_wave14_50k_lm.json`. |
| **P2-16** | `FINDINGS:149-157` | Top-1 accuracy drops slightly for all non-cache semantic arms vs `true_mkn4` (`31.27% → 31.16–31.23%`); only the `cache+FB` rise (`31.56%`) is highlighted. |
| **P2-17** | `FINDINGS:164-166` | `H-W2.4`, `H-W2.5`, `H-W2.6` gains are `0.002–0.004` nats (`0.2–0.4%` PPL); distinguish statistical from practical significance. |
| **P2-18** | `bench_wave14_w3_w4_w5_symbolic.py:1249` | Stores `p_raw: 0.0` sentinel for deterministic exact check `H-W5.4`; use `null`. |
| **P2-19** | `bench_wave14_w3_w4_w5_symbolic.py:1095-1124` | `S³ ≅ SU(2)` check evaluates plain $\mathbb{R}^4$ closed-form functions against algebraic identities (no quaternion/SU(2) integration, no curvature check per `PREREG:139`); valid unit check, not numerical `BridgeLohe` flow integration. |
| **P2-20** | `bench_wave14_w3_w4_w5_symbolic.py:1301-1303` | W3-a bootstrap resamples 120 sentences that share 40 test nouns; noun- or verb-clustered resampling better matches `PREREG:59`. |
| **P2-21** | `bench_wave14_w3_w4_w5_symbolic.py:329-331` & `PREREG:115` | Mahalanobis bath excludes `test_noun_ids` but retains test verbs/function tokens (negligible effect), `cond = 2.67` underpowers `H-W3.3`, and `PREREG:115` ("mean Top-1 (or Joint)") had an unspecified metric fork. |
| **P2-22** | `results_wave14_w3_w4_w5_symbolic.json:1268,1320` & `bench_w1_w2:389,796` | `delete_only_R_eq_I` reports `word_frac_pos = 0.30 / 0.1875` from `±1e-16` float roundoff without tolerance; W1 projects W-typed fiber `F` onto `U`-space PCA basis `V_r`. |

---

## 7. Corrected Hypothesis Tally (Dual-Model Reconciled)

| Audited Classification | Count | Hypotheses |
|---|---:|---|
| **Substantive, valid empirical PASS (properly scoped / re-attributed)** | **6** | `H-W1.2` *(near-trivial 52 vs 105)*; `H-W2.3` *(`+0.1158` nats, 20/0/0)*; `H-W2.4` *(`+0.0039` nats, 19/0/1)*; `H-W2.6` *(scoped: 16-op fiber > no fiber, no K=1 control)*; `H-W2.7` *(~70% complementarity atop cache, 20/0/0)*; `H-W3.2` *(real `+12.50 pp`, re-attributed to `v0.5.0` NPD peeling)* |
| **Analytic / deterministic checks (true, zero empirical content)** | **3** | `H-W5.1`, `H-W5.3`, `H-W5.4` |
| **Confounded PASS (do not tally as evidence)** | **1** | `H-W2.5` *(confounded by `λ_hi=0.99` vs `0.995` AND `P0-1` `200× u_0`)* |
| **Invalid / broken comparator (P0/P1 blocked)** | **3** | `H-W3.4` (`P0-3`), `H-W3.5` (`P1-2`), `H-W3.6` (`P1-3`) |
| **Honest nulls / refutations** | **11** | `H-W1.1`, `H-W1.3` *(also confounded by `P0-2`)*, `H-W2.1`, `H-W2.2`, `H-W3.1`, `H-W3.3`, `H-W4.1`–`H-W4.4`, `H-W5.2` |

---

## 8. Prioritized Remediation Roadmap for R2 Re-Audit

1. **Fix `P0-1` & `P0-2` (`zero_nn/wave14_continuous_fiber.py` + `bench_wave14_w1_w2_50k_lm.py`):** Eliminate the `200× u_0` EMA initialization bug in `rollout_continuous_curve_with_pivots`, add a parity unit test against `rollout_causal_semantic_base`, unify W1's `r = 128` rollout path with `r < 128` on full `val`, fix `W2-a` to score `blk[0]`, restore the preregistered `bf_sec_grid` and `P_geo` pivot threshold, add a fixed-`λ = 0.99` control for `H-W2.5` (and `K = 1` global-prior control for `H-W2.6`), and re-run W1/W2.
2. **Fix `P0-3`, `P1-2`, `P1-3`, `P1-4` (W3-b):** Apply fair matched disturbance across arms (or none), train contractive operators under their evaluation recurrence, fix Ridge's non-orthogonal normal equation, fit `Q_ab` from data (or `I_8 ⊕ SO(2)^4`), disclose DGP structure & 30% seed bimodality, and re-run W3-b + Holm-6.
3. **Fix `P0-4` (W3-a):** Either genuinely implement `I_outer ⊕ Q_in` block-orthogonal transport in `run_pillar_w3a` or rename the arms and re-attribute `H-W3.2` to `v0.5.0` NPD clause peeling with dead code removed.
4. **Fix `P0-5` & `P1-14` (W5):** Remove tautological `transverse_repel_rate`/`midpoint_halluc_rate` as empirical outcomes, fix `w_trans` Gram-Schmidt, and either reframe W5 transparently as analytical verification or build a genuinely stateful competing-basin benchmark where `α = 0` fails and Goldilocks `c² < α < 1/c²` wins.
5. **Fix `FINDINGS` Reporting (`P1-1`, `P1-5`–`P1-12`, `P2-*`):** Add complete preregistration deviation table, fix W4-b hero config (`K = 8` domain-labeled, `r = 1`), correct W2-a/W4 mechanism narratives, replace "strictly orthogonal" with "~70% complementary" and drop "frontier" / "confirms theorem" overclaims, and commit all code before the R2 run with runtime `git rev-parse` verification.
