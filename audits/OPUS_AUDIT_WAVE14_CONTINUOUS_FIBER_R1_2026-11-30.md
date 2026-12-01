# Adversarial Audit: Wave 14 Continuous-Curve Fiber & Symbolic Transport Zero-NN Suite (`CONV-017`, `zero_nn v0.6.0`)

**Auditor:** Claude Opus 5.5 (independent, adversarial)
**Scope:** `PREREGISTRATION_WAVE14_CONTINUOUS_FIBER.md`, `zero_nn/wave14_continuous_fiber.py`, `bench_wave14_w1_w2_50k_lm.py`, `bench_wave14_w3_w4_w5_symbolic.py`, `FINDINGS_WAVE14_CONTINUOUS_FIBER_2026-11-30.md`, and the three JSON receipts.
**Method:** I read the code statically and checked the numbers by hand against the receipts. I ran no tools. Ten facts were checked mechanically beforehand (anchor, hashes, Wilcoxon/Holm recomputation, tests, NaN scan, zero-NN scan, MKN nesting, W4-b disjointness). I accept those as given and do not re-litigate them.
**Limitation:** Several helpers were not supplied: `rollout_causal_semantic_base`, `make_fiber_vec`, `peel_real_english_npd`, `fold_sequence_with_r_super`, `fit_ridge_linear_operator`, `fit_abelian_torus_u1`, `real_schur_torus_basis`, `group_articles_with_meta`, `score_gibbs_fiber_bundle_cpu64`. Findings that depend on them are marked **[helper-dependent]**.

---

## VERDICT: **`FAIL`**

The bookkeeping is clean: anchors, hashes, Holm arithmetic, normalization, causality and MPS parity all hold up. But four P0 defects invalidate or misattribute headline claims in Pillars W1, W3 and W5:

1. **W3-b (`H-W3.4`):** only the contractive comparator receives the injected per-step interference noise.
2. **W3-a:** the "subspace-factored `I_outer ⊕ Q_in`" mechanism credited for the result is never built or applied.
3. **W5:** the headline "transverse repulsion" and "midpoint hallucination" rates are closed-form functions of α and c². They have no empirical content.
4. **W1 (`H-W1.3` and the recovery fraction):** the r = 128 arm uses a different base-trajectory pipeline from the truncated arms.

The core LM result in W2-b survives, scoped: `H-W2.3`, `H-W2.4`, and `H-W2.7` read as "complementary", not "strictly orthogonal". With every P0 and P1 applied, roughly **6 of the 24 pre-registered hypotheses** remain substantive, correctly attributed empirical passes. The report claims 13.

---

## Executive Assessment

| Pillar | Reported | Audited status |
|---|---|---|
| W1 | 1/3 PASS | `H-W1.2` survives, but it is close to trivial (52 vs 105 dims). `H-W1.3` and the recovery fraction are confounded by a pipeline mismatch (P0-4). The "M = 1.958× matches Transformer ~2×" claim is cherry-picked (P1-6). |
| W2-a | 0/2 PASS | The null is valid. The mechanistic explanation is wrong: the scored token is the paragraph's second token, not "The"/"In". The deflection score is also token-norm weighted (P1-7). |
| W2-b | 5/5 PASS | `H-W2.3`, `H-W2.4` and `H-W2.7` survive (the last as complementarity only). `H-W2.5` is confounded and should not be tallied. `H-W2.6` survives only as "a 16-operator fiber beats no fiber". The "frontier" and "orthogonal" claims are overclaims (P1-2, P1-3, P1-4). |
| W3-a | 1/3 PASS | `H-W3.2` is statistically real, but it is credited to a mechanism that was not executed (P0-2). Undisclosed deviations in the Mahalanobis grid and the CV procedure (P1-1). |
| W3-b | 3/3 PASS | `H-W3.4` is invalid (P0-1). `H-W3.5` uses a broken baseline (P1-8). `H-W3.6` uses a strawman basis (P1-9). The factored arm has the data-generating process's (DGP's) true outer operator hard-coded in, which makes the comparison circular (P1-10). |
| W4 | 0/4 PASS | The null stands. The hero config is misreported, the "sentence" metric is not a sentence-level negation test, and "confirms Thm 4" is post-hoc spin (P1-11, P1-12, P1-13). |
| W5 | 3/4 PASS | The headline metrics are tautological (P0-3). Outcomes are deterministic, so the Wilcoxon p-values are not informative. On every non-tautological metric, α = 0 ≥ Goldilocks (P1-14). |

---

## P0 Findings (Blockers)

### P0-1. W3-b: the contractive comparator alone gets injected interference noise, so `H-W3.4` is not apples-to-apples
- **Code:** `bench_wave14_w3_w4_w5_symbolic.py:641-642` draws `u_noise` (norm 0.20 per step) for every evaluation case. In the evaluation loop (`:659-662`), only `single_vec_contractive` adds it: `h = 0.75*(h @ R) + u_noise[step_i]`. The other three arms (`:663-669`) receive **no noise**.
- **It gets worse:** the contractive operators were fitted (`:608-626`) with no 0.75 factor and no noise. The model is then evaluated under a recurrence it was never fitted for. The comment at `:641` claims the interference is "zero on outer subspace for factored; ambient for contractive". In fact it is zero for factored, ridge **and** abelian.
- **Prereg:** `PREREGISTRATION…md:110` lists "inner-clause interference" as a property of the **benchmark**, not of one arm.
- **Impact:** the "+46.06 pp, 19/0/1, `p_holm6 = 9.5e-05`" result (`FINDINGS…md:56`, `:200`) mostly measures the effect of the noise injection. After normalization the noise-to-signal ratio per step is 0.20/0.75 ≈ 0.27, compounded over 8 steps. Calling this "crushing" (`:56`) is unsupported.
- **Remediation:** apply the same `u_noise` to every arm (projected onto the inner subspace for every arm if that is the intended physics), or to none. Fit the contractive operators under the recurrence they are evaluated with. Rerun `H-W3.4` through `H-W3.6` and re-adjust the Holm-6 family.

### P0-2. W3-a: the "subspace-factored `I_outer ⊕ Q_in`" mechanism is never built or applied, so the `H-W3.2` attribution is false
- **Prereg** (`:103`): arm 1 is a "Block-orthogonal `I_outer ⊕ Q_in` (`O(64)`) + associative `R_super`".
- **Code:**
  - `Q_out_basis` and `Q_in_basis` are defined at `bench…symbolic.py:194-196` and **never used** (dead code).
  - `R_out`, `R_in` and `R_locked` (`:291-292`, `:314`) are unconstrained full 64×64 Procrustes matrices from `_fit_gs`.
  - `block_diag_orthogonal` is called only in W3-b (`:518`, `:557`), never in W3-a.
  - In the "wave14_subspace_factored" arms (`:410-439`), the outer state is the v0.5.0 `fold_sequence_with_r_super` over full matrices. The inner state is `_run_seq(...R_in)` on the peeled clause.
- **What actually separates the arms:** `ctrl_2vec_flat_procrustes` (`:440-444`) has the same two state vectors and the same `P_slot` readout. The only differences from `npd_cos` are:
  - the NPD peeler (clause segmentation, R_in applied to the isolated clause), and
  - `R_super` folding.

  `H-W3.1` (R_super vs span deletion) is **NULL** (`p_holm6 = 0.193`). The `H-W3.2` win is therefore attributable to **peeling and clause isolation**, a v0.5.0 mechanism. It is not attributable to subspace factoring or `R_super`.
- **Impact:** the findings' arm names and narrative (`FINDINGS…md:57`, `:179`; the synthesis at `:259`) credit a Wave 14 Thm 3 mechanism that the executed code does not contain. This is a misrepresentation of the code that ran.
- **Remediation:** either implement the factoring (block-diagonal `R_out ⊕ R_in` acting on `Q_out_basis` / `Q_in_basis`) and rerun, or rename the arms (e.g. `npd_peel_fold_cos`) and re-attribute `H-W3.2` to clause peeling. Delete the dead bases. Add a "peel-only, flat banks" control to isolate peeling from folding.

### P0-3. W5: "transverse repulsion" and "midpoint hallucination" are closed-form functions of (α, c), not measurements
- **Transverse repulsion** (`bench…symbolic.py:1194-1195`): the metric is `e_err > 0 and cp > ce`, with `e_err = E_α(z_err) = −c²/2 + α/2`. So `e_err > 0 ⇔ α > c²`.
  - α = 0 and α = 0.5c² give 0% **by definition**.
  - `goldilocks` (α = c² + gf(1 − c²) > c²) and `over_window` give 100% **by definition**. The `cp > ce` clause is also always satisfied there, since branch accuracy is 100%.
- **Midpoint hallucination** (`:1176-1179`): with `m = (z⁺ + z_err)/‖·‖`, we get `E(m) = (1 + c)(α − 1)/4` and `E(z⁺) = (αc² − 1)/2`. Then `E(m) < E(z⁺) ⇔ (1 − c)[α(1 + 2c) + 1] < 0 ⇔ α < −1/(1 + 2c)`.
  - For α = −1 this holds for **every** c ∈ (0, 1), giving 100%.
  - For any α ≥ 0 it **never** holds, giving 0%.

  The 3,102 "real 50K pairs" contribute nothing to either rate.
- **Headline claims invalidated:**
  - "flips transverse error repulsion from 0.0% → 100.0%" (`FINDINGS…md:61`, table `:231`).
  - "turn error basins into 100% transverse repellers without midpoint hallucination" (`:259`).
  - "Anti-Hallucination Solved Analytically" (`:259`).

  These are restatements of the sign of α − c², presented as empirical outcomes of dynamics.
- **Remediation:** remove both rates as empirical metrics, or relabel them "analytic identity (deterministic in α vs c²)". Report the closed forms. Any empirical W5 claim must use a quantity that the dynamics can actually change (see P1-14).

### P0-4. W1: the r = 128 arm uses a different base-trajectory generator and token weighting from the truncated arms
- **Truncated arms** (r < 128; `bench_wave14_w1_w2_50k_lm.py:385-392` for val, `:795-798` for test):
  - B comes from the v0.5.0 `rollout_causal_semantic_base(blocks, U_r, sif_w)`.
  - `U_r = normalize(U_cent @ V_r)` is **row-unit-normalized** (`wave14_continuous_fiber.py:143`), so each token gets equal EMA weight.
- **r = 128 arm** (`:395-398`, `:799-801`):
  - B comes from `val_ev["B_curve"]` / `ce["B_curve"]`, the new `rollout_continuous_curve_with_pivots` on **un-normalized centered** `U_cent`, so tokens are weighted by their norm.
  - Reset semantics may also differ (EOS-only vs per-block) **[helper-dependent]**.
- **Evidence the arms are not on one footing:** on val60k, r = 128 scores **worse** (492.88) than r = 118 (488.89) and r = 105 (491.40). On test it is best (529.01). A rank-nested family run through one pipeline would not normally invert like this.
- **Impact:** `H-W1.3`, `ppl_diff_dtotal_minus_full`, and `dtotal_recovery_fraction = −0.172` (`results…w1_w2.json`; `FINDINGS…md:67`, `:128`) compare two different models, not two truncation ranks. `H-W1.1` and `H-W1.2` are internally consistent (both r < 128).
- **Remediation:** run r = 128 through exactly the path the truncated arms use (`truncate_atlas_subspace(..., rank=128)` plus `rollout_causal_semantic_base`). Recalibrate, recompute `H-W1.3` and the recovery fraction, and re-run Holm-3.

---

## P1 Findings (Major)

### P1-1. False claim of "verbatim" grid fidelity, with multiple undisclosed preregistration deviations
`FINDINGS…md:252` states that every val grid "matches PREREGISTRATION… verbatim", with `cache_plus_fb` as the only addition. This is false. Undisclosed deviations:

| Item | Prereg | Code |
|---|---|---|
| Sector-fiber `bf` grid | `{0.0, 0.25, 0.5, 1.0, 1.5, 2.0}` (`:78`) | `bf_sec_grid = [0.25, 0.5, 1.0, 1.5]` (`bench…w1_w2.py:474`). bf = 0 and 2.0 are dropped, so the sector arm cannot fall back to base_only on val. |
| Pivot quantile | "measured on val `P_geo`" (`:79`) | Quantile of `deflection_norm` only (`:461`) |
| Mahalanobis ε | `{0.01, 0.1, 1.0, 10.0}`, "locked on cal CV" (`:103`) | `[0.005, 0.02, 0.1, 0.5, 2.0]`, single pass on `cal_d1[:80]` with no CV (`bench…symbolic.py:334-351`). The comment at `:325` claims "5-fold CV". |
| Goldilocks α | `α* ∈ {0.25..1.0}` "scaled into `(c², 1/c²)`" (`:134`) | Scaled into `(c², 1]` (`:1169-1171`). The findings table (`:231`) still says "in `(c², 1/c²)`". |
| W1 calibration | "calibrated per rank on val" (`:63`) | First 60k of 242k val transitions only (`:374`) |
| `H-W3.5` | L2 error **and** joint accuracy (`:117`) | Accuracy only in Holm (`:1305`). L2 is tested outside the family (`:1316`). |
| `H-W5.1` / `H-W5.2` | Conjunctions (accuracy & hallucination; accuracy & repulsion) (`:136-137`) | Accuracy only (`:1246-1247`) |
| `H-W4.4` | Must beat **both** delete-only **and** random-affine (`:129`) | Random-affine moved out of the family as a "descriptive diag" (`:1069-1072`) |
| Family W5 | Holm-4 (`:135`) | Holm-3 plus an exact check, with `p_raw: 0.0` as a sentinel (`:1249-1252`) |
| W4-b grid | Unspecified | `k_grid = [1, 4, 8]`, `r_grid = [1, 2, 3, 4]` (`:1054-1055`) |
| W4-a `+40 syn` | Listed (`:122`) | Never evaluated |
| Bench script | `bench_wave14_continuous_fiber.py` (`:36`) | Two differently named scripts |

**Remediation:** replace `:252` with a full deviation table. For deviations that could have changed a verdict (sector bf grid, pivot quantile, ε grid, the `H-W4.4` conjunction), report what the preregistered procedure gives.

### P1-2. `H-W2.5` (pivot) is counted as a PASS in the 13/24 tally despite a disclosed confound
The confound is honestly disclosed (`FINDINGS…md:54`, `:247`): at matched λ_hi = 0.995, adaptive pivoting **lost** on val (74.48 vs 74.42). But the headline still counts it under "5/5 LM Holm-7 PASS" (`:48`) and "13/24" (`:43`). This is a prereg design flaw: the base_only arm is fixed at λ = 0.995 (`bench…w1_w2.py:353`), while the pivot grid includes λ_hi = 0.99.
**Remediation:** remove it from the tally or mark it "PASS (confounded, not evidence for pivoting)". Add a fixed-λ = 0.99 base arm and test pivot vs that.

### P1-3. `H-W2.7`: "strictly orthogonal" and "proves beyond doubt" are contradicted by the receipts
From the overall NLLs in `results…w1_w2.json`:
- MKN → cache: −0.1609 nats
- MKN → base + fiber: −0.1192 nats
- MKN → cache + FB: −0.2448 nats

The two individual gains sum to 0.2801, so **≈0.035 nats overlap**. In per-chunk terms, FB adds 0.1198 over MKN alone but only 0.0842 over the cache, so ~30% of FB's gain is subsumed by the cache. The cache + FB arm also received an extra post-hoc bb recalibration (`:585`).
Claims affected: "strictly orthogonal to exact token-ID caching" (`:53`), "Continuous topical geometry and discrete token repetition caching are strongly complementary, not redundant" (`:169`), "proves beyond doubt… strictly orthogonal" (`:258`).
**Remediation:** say "largely complementary (~70% of FB gain retained on top of the cache)" and report the overlap decomposition.

### P1-4. "Pure-Physics 50K LM Frontier Reached 64.90 PPL" has no external baseline and is measured on a non-standard subset
- PPL is per GPT-2 BPE token, on 60 test articles.
- Evaluation skips each block's first two tokens: positions start at `js = 1` predicting `b[js+1]` (`bench…w1_w2.py:119-123`). Blocks with L < 4 are excluded entirely (`:118`).
- The MKN context resets at every block.

This systematically lowers PPL relative to standard protocols, and nothing places 64.90 against a published baseline (e.g. KN-5 + cache, or a small transformer on the same tokens and subset).
**Remediation:** drop "frontier". State the protocol and its exclusions. Add at least one standard external baseline on identical positions.

### P1-5. No pre-run anchor for the analysis code, undisclosed run count, and repeated reuse of the same test sets
- The git anchor covers only the prereg. Neither the `wave14_continuous_fiber.py` module nor either bench script is shown to have been committed before the run (only their post-hoc SHA-256s are recorded).
- W3/W4/W5 run in **66 s** (`results…symbolic.json` `elapsed_sec`), so nothing prevents iterate-until-satisfied on the confirmatory seeds and test words.
- The 60-article test set, the Track B2 nouns/sentences, and the B3 antonym split are reused from CONV-012 to CONV-014. Design choices in this wave (cache + FB arm, sector fiber, "fair" controls) were made knowing those earlier test results. That adaptive reuse weakens the "confirmatory" label.
- The commit hash is hard-coded (`bench…w1_w2.py:647`, `:1000`; `bench…symbolic.py:1327`) rather than read and verified at runtime.

**Remediation:** publish the git history of both bench scripts and the module, with timestamps relative to `7c2a7579`. Disclose how many times each script touched test or seeds `64001–64020`. Read the commit with `git rev-parse` at runtime. Label W2-b, W3-a and W4-a as "reused test set (Nth use)".

### P1-6. W1: "M = 1.958× matches Transformer Lohe Anatomy ~2×" is cherry-picked and not an intrinsic quantity
- Four multipliers were measured: 1.121, 1.134, **1.958**, 1.259 (`val_calibration…json`). Only the one near 2 is headlined (`FINDINGS…md:63`, `:111`).
- `B_val_trajectory` is an EMA with λ = 0.995. Its spectrum depends directly on λ, and it is uncentered: `spectral_fiber_dimensions(val_ev["B_curve"])` (`:356`) includes the mean direction. So M = 1.958 is set by the choice of λ, not an intrinsic property of the text.
- The confirmatory ranks (105/118) come from `U_cent` (M = 1.12; d_eff and d_total only 13 dims / 7.6% energy apart). `H-W1.1` was therefore underpowered by construction, and the headline `B_val` numbers were never tested.

**Remediation:** report all four values with equal weight. Show M(λ) for λ ∈ {0.95, 0.99, 0.995, 0.999}, centered and uncentered. Drop the Transformer comparison unless it uses a matched protocol.

### P1-7. W2-a: the mechanism is misattributed (wrong token), and the deflection score carries an undocumented token-norm factor
- **Wrong token.** The boundary label is `para_b[0] = True` at `js = 1` (`bench…w1_w2.py:119-127`), so the scored position is `cur = b[1]`, the paragraph's **second** token. The block's first token `b[0]` is never an evaluation position. The explanation that "paragraphs disproportionately open with 'The'/'In'/'On' that sit close to the running mean" (`FINDINGS…md:64`, `:143`) is therefore about a token that is not scored.
- **Norm factor.** The code computes `d_norm = ‖cand_perp‖ / ‖cand_raw‖ = (1−λ)·‖u_t‖·sin c / ‖cand‖` (`wave14_continuous_fiber.py:269-274`). The docstring says `(1−λ)·sin c / ‖b_raw‖` (`:178-179`). Deflection is thus scaled by the centered token norm ‖u_t‖. That factor is a frequency proxy, and it is the more plausible driver of the 0.4656 inversion.

**Remediation:** label `b[0]` (or the first scored position, explicitly). Report AUROC for `deflection_raw` (norm-free) and for ‖u_t‖ alone. Remove the "The/In/On" narrative unless it is tested.

### P1-8. W3-b: the unconstrained-ridge baseline is fitted with a mathematically incorrect normal equation
At `bench…symbolic.py:572-581`, the target for A_k is back-propagated as `yn @ R_after.T`. That is valid only if `R_after` is orthogonal, and the ridge operators are explicitly non-orthogonal (`:560`). The comment at `:575-576` admits it is an "approximation". The result is a biased least-squares fit.
- The per-seed accuracies are bimodal (0.96, 0.99, 0.82, 0.74 vs ~0.05). This is consistent with unstable fitting, not with an intrinsic deficit of linear transport.
- The claim of "linear O(Kε) vs exponential divergence" (`PREREG:117`) is not shown: ridge L2 error goes 0.57 → 0.74 over L = 1 → 8, which is sublinear.

**Remediation:** fit ridge by proper alternating least squares (pseudo-inverse of `R_after`) or by gradient-free exact least squares per step. Rerun `H-W3.5` and report the error-vs-L curve shape honestly.

### P1-9. W3-b: the commuting-abelian baseline is a strawman (fixed random torus basis)
`Q_ab = real_schur_torus_basis(R_init[0])` comes from a random near-identity matrix (`:587-589`) and is never re-estimated (`:605`). The DGP's outer block is the identity, which is itself commuting. A properly fitted commuting model should therefore get the outer slot right, yet the arm scores 2–8% joint accuracy, below its own L = 2 score at L = 1. That points to basis misspecification, not to non-commutativity.
"Closing Hostile Attack #2" (`FINDINGS…md:56`) is unsupported.
**Remediation:** fit the shared torus basis from data (joint approximate diagonalization of the fitted ops), or give the abelian arm `I_8 ⊕ (commuting inner block)`. Rerun `H-W3.6`.

### P1-10. W3-b: the factored arm has the DGP's structure hard-coded in, and its seed-level failures go unreported
- **Circular.** The DGP is `M_true = I_8 ⊕ Q_in` (`:518`). The factored arm is constructed as `I_8 ⊕ Q_est` (`:557`). Its outer readout (`:672`) is therefore correct by construction: h₀ has unit norm, orthogonal ops preserve that, and the "per-step normalization" is a no-op. Joint accuracy reduces to inner accuracy. Comparing a correctly specified model with misspecified ones says nothing about real data.
- **Unreported failures.** L = 8 per-seed accuracy is **bimodal**: 14/20 seeds at 1.000, 6/20 at a mean of 0.27, with L2 errors of 0.68–0.91 (`results…symbolic.json`). "Maintains 78.12%" (`FINDINGS…md:56`) hides that 30% of fits fail.

**Remediation:** state the circularity explicitly. Add a DGP in which the outer block is not exactly the identity (e.g. a slow outer rotation). Report the per-seed distribution and the fit-failure rate.

### P1-11. W4-b: the hero config is misreported
For W4-b, `cal_doms` is supplied, so `hero_mu = dom_mdl_u` (`bench…symbolic.py:862`). That is the **8-domain, label-fitted** model with r = `best_dom_r` = 1. The unsupervised `val_selected_unsup_cfg` (K = 1) is computed and then **discarded**.
The findings table (`:216`, "`K=1, r=1`") and §7.4 (`:250`, "W4-b hit lower K=1, r=1, reflecting the true negative performance…") describe a model that was not evaluated. The routing accuracy of 28.1% (chance 12.5%) itself confirms an 8-centroid hero. By the rubric's letter this contradicts the executed code; it is graded P1 because no verdict changes.
**Remediation:** correct the table and §7.4. Report the K = 1 unsupervised arm separately if it is meant to be evaluated.

### P1-12. W4: the "sentence" metric is not a sentence-level negation test
- No "not" token is ever inserted. `s_not_pos = normalize(f_sum + T(Zp))` (`:886-899`) is just the word-level transform diluted by a frame sum. Sentence Δcos ≈ word Δcos / 13 in every arm (e.g. −0.0274 vs −0.0021; −0.0080 vs −0.0007).
- `delete_only_R_eq_I` is identically zero by construction. So `H-W4.2` and `H-W4.4` are one-sample "is affine Δcos > 0" tests, nearly redundant with the word tests.
- W4-b uses W4-a's frames via `frames[pi % len(frames)]` (`:891`, `:1050`): the sentences are semantically mismatched to the W4-b pairs.
- `word_frac_pos = 0.30` and `sent_frac_pos = 0.05` for `R = I` (`results…symbolic.json`) are floating-point round-off noise, reported as rates.

**Remediation:** relabel as "frame-diluted word Δcos", or build true "frame + not + adj" sentences. Use per-benchmark frames. Report frac_pos with a tolerance.

### P1-13. W4: "empirically confirms Wave 14 Thm 4's midpoint mismatch penalty" is untested, and the data argue against attributing the failure to midpoints alone
- No experiment measures `4‖P_c(m_new − m̄_c)‖²` against the observed error.
- Learned projectors are **significantly worse than random projectors with the same midpoints** (sent −0.0021 vs −0.0003, `p_raw = 0.012`; word −0.0263 vs −0.0034). That is consistent with "any larger perturbation hurts". The error `T(a) − b = −2P(m_new − m̄) − 2(I − P)d` also contains a polarity-axis mismatch term that the findings ignore.
- The preregistered prediction (`H-W4.3`: "confirming 1/k Bessel floor escape") was **refuted**. Calling the refutation a "confirmation" of the theorem (`FINDINGS…md:65`, `:222`) is spin.
- W4-b "clean polarity domains" include pairs such as flame/frost, open/secret, swift/steady and solid/liquid, mixed parts of speech, and a heterogeneous domain ("light_sound_matter"). Test n = 16.

**Remediation:** add decomposition diagnostics (own midpoint + learned P; cluster midpoint + own axis; own midpoint + own axis as a sanity check that should give a positive Δcos). Report `H-W4.3` as "prediction refuted". Audit the pair lists.

### P1-14. W5: deterministic outcomes are reported with Wilcoxon p-values; "multi-step" means independent trials; α = 0 dominates on every non-tautological metric
- **Deterministic.** For α ∈ {−1, 0}, relaxation from `z₀ = 0.8z_err + 0.12z⁺ + 0.35w` goes deterministically to the midpoint eigenvector (α = −1) or to +z⁺ (α = 0). The 20/0/0 results with `p = 1.9e-06` (`H-W5.1`) are Wilcoxon tests on zero-variance outcomes.
- **Not multi-step.** The "5-step branching trajectory" (`:1157-1199`) is five **independent** relaxations on independently drawn pairs, combined with AND. No state carries from one step to the next. That contradicts "multi-step symbolic branching" (`PREREG:133`).
- **Degenerate selection.** The val score `acc + 0.5·cos_pos` (`:1215`) is monotone decreasing in gold_frac once accuracy saturates, so the lower edge (0.25) is guaranteed. The "window" is never actually explored.
- **α = 0 dominates.** `H-W5.3` (goldilocks beats over_window on cos_pos) is trivially monotone in α. On the two non-tautological metrics, α = 0 is ≥ Goldilocks: accuracy 1.000 vs 1.000, cos_pos **1.0000 vs 0.9847**. The data show **no empirical benefit** of the contrastive term.
- **Val vs test.** §7.5 (`:251`) compares a test value (0.9847) with a val value (0.9594).

**Remediation:** report W5 as an analytic and numerical illustration, not as a confirmatory empirical pillar. Construct a task where the contrastive term can matter (stateful chained steps, noisy or ambiguous initial conditions, an initialization basin closer to z_err). State plainly that α = 0 ≥ Goldilocks on target alignment.

### P1-15. Category error: empirical results presented as "confirming" Lean theorems
Examples:
- "empirical confirmation of Wave 14 Thm 5's target-bias slope" (`PREREG:138`). The code compares two α values and never fits a slope.
- "empirically confirms Wave 14 Thm 4's exact midpoint mismatch penalty" (`FINDINGS…md:65`).
- "directly operationalizing all 5 theorems" (`:38`).

Theorems are not empirically confirmed. What can be tested is whether their modeling assumptions hold on this data, and none of these tests checks those assumptions.
**Remediation:** reword as "consistent with" or "inconsistent with" the theorem's *assumptions or predictions*, and state the bridging assumptions.

---

## P2 Findings (Minor)

| # | Location | Issue |
|---|---|---|
| P2-1 | `wave14_continuous_fiber.py:310-311` vs `:468-469` | The docstring says level-2 continuation counts come from "ALL unique train 3-grams". The code uses only 3-grams that are suffixes of non-EOS 4-grams (mechanical fact #9: 2.4e-2 difference on short articles). This matches the prereg wording (`:75`), but "exact textbook Chen–Goodman" (`FINDINGS…md:49`, `:147`) is technically inaccurate. The unigram level uses ε = 1e-6 smoothing instead of uniform interpolation. Relabel as "nested-continuation MKN-4". |
| P2-2 | `bench…symbolic.py:120`, `:128-131` | `paired_bootstrap_ci_p` is described as an "exact Monte Carlo" and "sign-flip / centered bootstrap" p-value. It is neither: it is a percentile-interval inversion on the **uncentered** bootstrap distribution. |
| P2-3 | `bench…symbolic.py:325` | The comment claims "5-fold CV"; none is performed. |
| P2-4 | `bench…symbolic.py:763-766`, `:976`, `:194-196` | Dead code: unused `D_u`/`D_w` SVDs; `r_tmp = … if dr == -1` never executes; unused `Q_out_basis`/`Q_in_basis`. |
| P2-5 | `wave14_continuous_fiber.py:655-704` vs `bench…w1_w2.py:180-215` | The tested module cache function (`rollout_article_unigram_cache_logprobs`, rescale at 1e-100) is **not** the one executed. The bench uses an untested duplicate (rescale at 1e-20). The prereg names a third variant (`rollout_article_unigram_cache`). `householder_origin_reflection` and `apply_affine_reflection` are imported but unused by the benchmark. |
| P2-6 | `wave14_continuous_fiber.py:1022-1024` | In batch mode, Armijo never halves η for rows that fail, so those rows freeze. 1-D mode halves. This is an inconsistency (W5 uses 1-D only). |
| P2-7 | `bench…w1_w2.py:737-746` vs `:872`, `:903` | The causality audit rolls out the **pivot** trajectory (λ = 0.99, adaptive). The base_only and sector arms are scored on the λ = 0.995 non-adaptive trajectory. The function is the same, so causality holds by inspection, but the audit is not of the scored features. |
| P2-8 | `bench…w1_w2.py:716`, `:937-942` | The "20 edge/interior contexts" are `linspace` positions with no deliberate block-start or zero-count contexts. The parity check covers 4 of 7 arms (pivot, sector and cache-only are not checked). |
| P2-9 | `FINDINGS…md:63` | A garbled sentence conflates the r = 118 / 105 / 128 explanations. "Directly explaining" (`:128`, `:249`) is an unsupported causal claim: on val, r_dtotal was **better** than r_deff even at the edge. |
| P2-10 | `FINDINGS…md:81` | pytest time is given as "1.23 s"; the independent run took 1.78 s. "48/48" is correct. |
| P2-11 | `FINDINGS…md:136` | val `n_pos = 2,400` is printed by the script but not stored in any JSON, so it cannot be verified. |
| P2-12 | `FINDINGS…md:149-157` | Top-1 **falls** for every semantic arm vs MKN (31.27% → 31.16–31.23%). Only the cache + FB increase is discussed. |
| P2-13 | `FINDINGS…md:164-166` | `H-W2.4`, `H-W2.5` and `H-W2.6` effects are 0.002–0.004 nats (0.2–0.4% PPL). They are statistically real but practically tiny; no practical-significance statement is given. |
| P2-14 | `bench…symbolic.py:1249` | `p_raw: 0.0` stored as a sentinel for an exact check can be misread as a p-value. Use `null`. |
| P2-15 | `bench…symbolic.py:1095-1124` | The "BridgeLohe S³ ≅ SU(2)" check uses plain ℝ⁴ vectors with the same Python force function: no quaternion or SU(2) structure, no flow integration, and a single-point slope. Curvature (`PREREG:139`) is not checked. It is a valid unit test, not an independent "numerical BridgeLohe" validation. |
| P2-16 | `bench…symbolic.py:1301-1303` | W3-a bootstrap clusters are sentences, but 120 sentences share 40 test nouns. Noun- or template-clustered resampling is more appropriate given the prereg's "pair-/frame-clustered" language. |
| P2-17 | `bench…symbolic.py:329-331` | The Mahalanobis bath excludes test nouns but includes test verbs and function tokens. The effect is negligible but contradicts "zero test peeking" wording. Also, cond = 2.67 means `H-W3.3` could not detect O(1/κ) collapse; the test is underpowered by design. |
| P2-18 | `bench…w1_w2.py:118` | The L ≥ 4 block filter and `js ≥ 1` start are inherited protocol, but they are undisclosed in the findings. |
| P2-19 | `PREREG:115` | "MatS+EmbS mean Top-1 (**or Joint**)" leaves a forking path. The code picks `mean_40way`. |
| P2-20 | `bench…w1_w2.py:389`, `:796` | The truncated fiber F (W-typed, since `u @ R_proc ≈ w`) is projected onto the **U**-space PCA basis. This matches the prereg text, but it sits awkwardly with the Wave 14-B U→W typing discipline the suite invokes. |

---

## Pillar-by-Pillar Breakdown

### W1: Spectral overhead and truncation
- **Sound:** the spectra are computed correctly (eigvalsh of the smaller Gram matrix; H₁/H₂ formulas correct). `H-W1.2` (105 > 52 dims, 20/0/0) holds, but it is the near-trivial statement that discarding 47% of energy hurts.
- **Broken:** `H-W1.3` and the recovery fraction (P0-4). The headline M = 1.958 (P1-6). `H-W1.1` was underpowered because the 105 → 118 rank gap spans only 7.6% of energy.

### W2-a: Boundary detection
- The null is credible: AUROC 0.473, 8/12. The decomposition into deflection and Sherman–Morrison parts is exploratory (not preregistered) and should be labeled so.
- The mechanism narrative is invalid (P1-7). The Sherman–Morrison update itself is correct: P = S⁻¹ with exact rank-1 updates and EOS reset.

### W2-b: MKN-4 LM
- **Sound:** MKN interpolation is structurally correct (levels A₄ + γ₄·(A₃ + γ₃·(A₂ + γ₂·p₁)), with γ normalizers over the correct denominators). Discounts are estimated per level from count-of-counts. The causality design is correct (`B_curve[pos]` includes `cur`; target is `t+1`). The cache is causal and article-reset. The val lock is written before test. Holm arithmetic matches.
- **Scoped survivors:** `H-W2.3` (+0.116 nats, 20/0/0). `H-W2.4` (+0.004 nats). `H-W2.7` (+0.084 nats, as complementarity). `H-W2.6` only as "16-sector fiber > no fiber": there is no K = 1 control, per-token fiber is better (73.59 vs 73.68), the bf grid was truncated, and shrinkage sat at the lower edge.
- **Not evidence:** `H-W2.5` (P1-2). The "frontier" and "orthogonal" claims (P1-3, P1-4).

### W3-a: Real-50K nested clauses
- `H-W3.2` is statistically real (+12.5 pp, CI [+5, +20]) but misattributed (P0-2). `H-W3.1` and `H-W3.3` are nulls, and `H-W3.3` is underpowered (cond 2.67). Grid and CV deviations are in P1-1.

### W3-b: Symbolic depth
- `H-W3.4` is invalid (P0-1). `H-W3.5` rests on a broken baseline (P1-8). `H-W3.6` is a strawman (P1-9). The whole pillar is circular with respect to the DGP and has a 30% fit-failure rate (P1-10). No W3-b pass survives as stated.

### W4: Affine reflection
- The involution checks (≤ 2.7e-15) are correct, and the 0/4 null is real.
- Hero config misreported (P1-11). The sentence metric is degenerate (P1-12). The theorem-confirmation framing is unsupported, and learned < random undercuts the stated mechanism (P1-13). `H-W4.4`'s conjunction was split (P1-1).

### W5: Contrastive basins
- The force, energy and slope formulas are correct (I verified dE/dθ by hand). `H-W5.4` is a valid unit test.
- The headline metrics are analytic identities (P0-3). Outcomes are deterministic, steps are independent, the selection is degenerate, and α = 0 ≥ Goldilocks (P1-14). `H-W5.1` and `H-W5.3` are true but carry no empirical information beyond the closed forms.

---

## Corrected Tally (auditor's reading)

| Status | Hypotheses |
|---|---|
| **Substantive and correctly attributed (6)** | `H-W1.2`; `H-W2.3`; `H-W2.4`; `H-W2.6` (scoped); `H-W2.7` (complementarity); `H-W3.2` (re-attributed to peeling) |
| **True but analytic or trivial (3)** | `H-W5.1`, `H-W5.3`, `H-W5.4` |
| **Confounded (1)** | `H-W2.5` |
| **Invalid or broken comparator (3)** | `H-W3.4`, `H-W3.5`, `H-W3.6` |
| **Honest nulls or refutations (11)** | `H-W1.1`, `H-W1.3` (also confounded), `H-W2.1`, `H-W2.2`, `H-W3.1`, `H-W3.3`, `H-W4.1` through `H-W4.4`, `H-W5.2` |

---

## Remediation Checklist

**Required before re-audit (P0):**
- [ ] **P0-1:** Apply identical interference noise to all W3-b arms (or none). Fit the contractive operators under the evaluation recurrence. Rerun the Holm-6 family.
- [ ] **P0-2:** Implement block-diagonal `I_outer ⊕ Q_in` in W3-a, or rename the arms and re-attribute `H-W3.2` to peeling. Add a peel-only flat-bank control. Delete the dead bases.
- [ ] **P0-3:** Remove or relabel the W5 repulsion and hallucination rates as closed-form identities. Strip "anti-hallucination solved" and "flips 0 → 100%" from the executive summary and synthesis.
- [ ] **P0-4:** Route r = 128 through the same truncation and rollout pipeline. Recompute `H-W1.3`, the recovery fraction, and Holm-3.

**Required for acceptance (P1):**
- [ ] Replace the "verbatim" claim with a complete deviation table (P1-1). Rerun the sector arm with the preregistered bf grid and the pivot threshold on `P_geo`.
- [ ] Remove `H-W2.5` from the tally and add a fixed-λ = 0.99 control (P1-2).
- [ ] Reword the `H-W2.7` orthogonality claim and report the overlap decomposition (P1-3).
- [ ] Drop "frontier", disclose the evaluation-position exclusions, and add an external baseline (P1-4).
- [ ] Publish the bench script and module git history relative to the anchor, disclose run counts, read the commit at runtime, and label test-set reuse (P1-5).
- [ ] Report all four M values and M(λ); drop the Transformer comparison (P1-6).
- [ ] Fix the W2-a label position, add norm-free and ‖u‖-only AUROCs, and remove the "The/In/On" narrative (P1-7).
- [ ] Correct the ridge fit (P1-8) and fit the abelian basis (P1-9). Disclose W3-b circularity and the per-seed bimodality (P1-10).
- [ ] Correct the W4-b hero description (P1-11). Fix or relabel the sentence metric and frames (P1-12). Add the midpoint/axis decomposition diagnostics and call `H-W4.3` refuted (P1-13).
- [ ] Reframe W5 as analytic, design a task where α can matter, and report α = 0 ≥ Goldilocks (P1-14).
- [ ] Replace "confirms theorem" language throughout (P1-15).

**Polish (P2):** fix the docstrings for P2-1, P2-2, P2-3 and the `d_norm` formula; remove dead code; unify the cache implementation with the tested one; extend the parity and normalization audits to all arms and to real edge contexts; correct the garbled and val-vs-test sentences; store val `n_pos`; use `null` for the exact-check p-value; use noun-clustered bootstrap for W3-a.
