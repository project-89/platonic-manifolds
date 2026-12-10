# Verbatim Cold Adversarial Scientific Referee Archive — Pilot K6 (`Wave 14A Asymmetric Brain–Language Bridge & Edge 22 Parity Cure`)

- **Target:** `platonic-manifolds/experiments/zero_nn_eeg_manifold/run_pilot_k6_wave14a_asymmetric_brain_language.py`, `results_pilot_k6_wave14a_asymmetric_brain_language.json`, and `PILOT_K6_SPEECH_GALLERY.md`
- **Final Verdict:** **APPROVED WITH MINOR REVISIONS (`0 P0`, `0` code-bug `P1`, 15/15 Round 1 items closed; `P2-R2-1` docstrings fixed prior to commit)**

---

## Round 1 Audit (Rejected — 4 P0 + 6 P1 + 5 P2)

# Cold Adversarial Scientific Referee Report — Pilot K6

**Audited Artifacts (read directly from disk + independent read-only numerical verification):**
1. `wt-platonic-bci-k6/experiments/zero_nn_eeg_manifold/run_pilot_k6_wave14a_asymmetric_brain_language.py` (2,963 lines)
2. `wt-platonic-bci-k6/experiments/zero_nn_eeg_manifold/results_pilot_k6_wave14a_asymmetric_brain_language.json` (4,674 lines)
3. `wt-platonic-bci-k6/experiments/zero_nn_eeg_manifold/PILOT_K6_SPEECH_GALLERY.md` (156 lines)
4. `wt-foundation-bci-k6/Foundation/Rung0_Substrate/ZeroNNAsymmetricBrainLanguageLaws.lean` (1,361 lines, commit `e3cca7b64`)

---

## Executive Verdict: **REJECTED (FIX P0/P1 FIRST)**

Pilot K6 is built on a genuinely clean zero-NN / zero-`MKN-4` foundation with **zero sealed test-set leakage** across all four held-out evaluation suites (`Tang TEST_STORIES`, `Kunz ev_img`, `PhysioNet 20-human outer LOSO`, and `Live Muse 2`), **zero host path leaks**, and **exact JSON ↔ Speech Gallery parity** (`max_abs_err = 0.000479` across all 16 deterministically ranked entries on independent recomputation). Several empirical signals are real and strong (notably `Tang POOLED_3H` / `UTS01` / `UTS03` semantic steering above shifted & severed controls, `Edge 18a` hard-truncation noise blowup on `train24`, `Kunz Wave 14A-only` zero-shot `15.29` PPL beating `I2` `16.64` and crushing `Shuffled` at `p < 1e-6`, and `PhysioNet Edge 22` curing `L2`'s `L/R MI` regression from `0.5039` to `0.5803–0.5818`, Holm `p = 0.030 / 0.0013`).

However, ruthless code + data auditing uncovered **four blocking P0 defects** that directly invalidate specific flagship claims of Parts A and B (two internal validation/OOS-curve leakage bugs, one silent BPE truncation bug corrupting the Kunz Wave 14A prior table, and an inverted physical polarity bug in `compute_derived_coherence_capital_poise`), alongside **six material P1 defects** (confounded ablations in Part A, pseudo-replicated `N=198` Wilcoxon inference, dead-code parity checks & rank-deficient zero/duplicate columns in Part C, Lean ↔ empirical gaps, and prose fluency/null reporting caveats) and **five P2 polish items**. Pilot K6 cannot be promoted to `MEASURED (Audited)` until all P0 items and material P1 methodological defects are remediated and re-run.

---

## Summary of Audited Passes (What Stands Solidly)

- **Sealed Held-Out Split Hygiene (Zero Test Leakage):**
  - **Part A (`Tang`):** `TEST_STORIES` (`4` stories) is strictly disjoint from `train24` (`24` stories) and `CAL_STORIES` (`8` stories $\subset$ `train24`). Voxel selection (`select_train_voxels`), spatial SVD (`V_ka`), HRF z-scoring, Stage-2 GCV Ridge, and `UTS02`/`UTS03` zero-label Stage-1 Dual-Gram sync (`CAL_STORIES` only) NEVER touch `TEST_STORIES`. `S_2048`/`S_hk256`/`mask_a` are computed per story from frozen Non-Wiki 200M tables (`0/52` sampled 8-gram overlap between Tang `TEST_STORIES` and `clean_nonwiki_corpus_200m_v1.npz`).
  - **Part B (`Kunz T12`):** `ev_img` (`n=100`) is NEVER touched during `B1` validation, acoustic field fitting, CORAL bag fitting, or causal standardization/drift tracking (`load_kunz_trials_causal`, `causal_online_ewma_rates`, `fit_coral_word_bag_prior`, `_decode_kunz_with_lm` all update strictly causally on `0..t-1`). Independent check confirms `0/20` exact matches of Kunz `>=5`-word eval sentences in `nw_train[:120_000_000]`.
  - **Part C (`PhysioNet 20-Human + Live Muse 2`):** Strict 20-human LOSO in `eval_20human_loso_binary_strict` and `eval_20human_parity_split_dual_gcv` (lines 2501–2582): inner 5-fold CV sector weighting (`a_e, a_o`) and feature standardization operate strictly inside the 19 `tr_subs` with zero outer `s_te` peek. Live Muse 2 transfer fits all weights and standardization strictly on the 20 PhysioNet humans, and `prequential_causal_online_scores` updates `sum_x` strictly AFTER predicting sample `t`.
- **Zero-NN / Zero-Backprop / Zero-LLM / Zero-`MKN-4` in Generator:** Verified across K6 and `wt-living-mind-bci-k6`. `CompactRecursiveMKN4` (`self.mkn_conv`) is used strictly inside `K6MultiManifoldEvaluator._eval_mkn4_ppl_external` (lines 1313, 1340–1386, 1525) as an external fluency auditor, never inside `Wave14APurePhysicsEngine`, `Wave14ABatchedBrainVoice`, or `ConvexWave14AKunzLM`.
- **JSON ↔ Speech Gallery Parity & Zero Path Leaks:** Zero `/Users/`, `/home/`, or host path literals in all four files. Gallery deterministically prints `[Top-1, Top-2, Median-1, Worst-1]` via `np.argsort(-cos_arr)` across all 4 targets (16 entries). Independent recomputation directly from `PILOT_K6_SPEECH_GALLERY.md` matches all 16 `WT103-0% cos` values within 3-decimal rounding (`max_abs_err = 0.000479`). Holm-Bonferroni math in Parts A and C matches independent recomputation exactly.
- **Lean 4 Hygiene:** `ZeroNNAsymmetricBrainLanguageLaws.lean` has `0 sorry`, `0 admit`, `0` custom axioms, pure `Mathlib` + `Foundation.Meta`, and an exemplary `HARD BOUNDARY` header.

---

## P0 Findings (Blocking — Invalidates Specific Claims; Must Fix Before Promotion)

### P0-1 — Part A: In-Sample Estimation of `w_wiener` Inside `A1` Invalidates the `Edge 18a` `train24` OOS Wiener Curve and Corrupts `d*` Selection
- **Files & Lines:**
  - `wt-platonic-bci-k6/experiments/zero_nn_eeg_manifold/run_pilot_k6_wave14a_asymmetric_brain_language.py:1689-1746`
  - `wt-platonic-bci-k6/experiments/zero_nn_eeg_manifold/results_pilot_k6_wave14a_asymmetric_brain_language.json:45-275`
- **Defect:** In `A1`, `w_wiener_2048` (2,048 free per-mode scalars) and `w_wiener_hk` (256 free scalars) are fit on the pooled 8-fold `train24` OOS predictions (`P2_cat`, `Y2_cat`) via `np.clip(cov / varp, 0.0, 1.5)` (lines 1690–1703), and then evaluated **in-sample on the exact same `train24` OOS predictions** (`oos_pred_2048`, `oos_true_2048`) to produce `edge18a_train24_oos_curve_2048d` / `edge18a_train24_oos_curve_hk256` and lock `best_d_2048` and `best_d_hk` (lines 1707–1743).
- **Quantitative Proof of In-Sample Fabrication:**
  - On `HK256` (`train24`), going from `d=128` to `d=256` adds **`0` modes with `r > 0.05`** (`13 -> 13`), and genuinely-OOS `hard_trunc` drops `0.5732 -> 0.5674` (`relMSE` worsens `0.99985 -> 0.99996`), yet in-sample `wiener_shrunk` jumps **`+0.0188`** (`0.6270 -> 0.6458`) purely by zeroing negative-sample-covariance noise modes and keeping positively-correlated-by-chance noise modes!
  - On `2048D` (`train24`), genuinely-OOS `hard_trunc` peaks at **`d=64` (`0.6852`)** and declines monotonically to `d=2048` (`0.6635`), confirming `Edge 18a` high-D noise blowup — whereas in-sample `wiener_shrunk` climbs monotonically all the way to `d=2048` (`0.7156`, fabricated `+5.21pp` gap), locking `d_star_2048d = 2048` and `d_star_hk256 = 256` (**zero truncation**!).
  - On sealed `TEST_STORIES`, that `+5.21pp` gain vanishes: `UTS01` ties (`0.7930` vs `0.7930`), `UTS02` reverses (`0.6639` vs `0.6783`, `-1.44pp`), `UTS03` is `+1.07pp` (`0.7636` vs `0.7529`), `POOLED_3H` is `+0.09pp` (`0.8009` vs `0.8000`) — though continuous `mean_diag_cos` and `rel_mse` still edge ahead slightly on all 4.
- **Concrete Remediation:** Estimate `w_wiener_2048` and `w_wiener_hk` strictly **nested inside each of the 8 CV folds** (e.g., via inner CV or split-half strictly inside the 21 `tf` training stories of fold `fi`) before scoring the held-out `vf` stories. Recompute `edge18a_train24_oos_curve_*` and lock `d_star_2048d` / `d_star_hk256` strictly from genuinely out-of-fold Wiener scores.

### P0-2 — Part A: `compute_derived_coherence_capital_poise` Acts With the Exact Inverted Physical Polarity of Its Documented Claim (and Violates `"ZERO hardcoded band!"`)
- **Files & Lines:**
  - `wt-platonic-bci-k6/experiments/zero_nn_eeg_manifold/run_pilot_k6_wave14a_asymmetric_brain_language.py:1196-1207`
  - `wt-living-mind-bci-k6/living_mind/scope_fiber_bundle.py:282-358`
- **Defect:** Lines 1196–1199 state: *"Wave 12 Derived Coherence-Capital Dynamic Poise (ZERO free parameters, ZERO hardcoded band!) Compute `beta*_CC` strictly on Wave 14A's base syntax distribution `log_p[top32]` BEFORE brain coupling so syntactic crystal slots sharpen naturally (`poise_scale > 1`) while liquid-crystal open slots yield to the e-flat brain field (`scores = poise_scale * log_p + ...`)!"*
  - Direct verification against `compute_derived_coherence_capital_poise` proves it is **NOT a no-op**, and it acts with the **exact opposite polarity**: because `beta_star = b_cc_n / std(top32_lp)`,
    - **Forced syntactic crystal slots** (`H = 0.04..1.07`, large `std(top32_lp) = 2.06..6.18`) yield `beta_star = 0.165..0.495 -> clipped to 0.50` (**softening** `log_p` by `2×` instead of sharpening `> 1`!).
    - **Flat open slots** (`H = 9.0..10.5`, small `std(top32_lp) = 0.42..0.71`) yield `beta_star = 1.43..2.42 -> clipped up to 2.50` (**sharpening** `log_p` by `2.5×`, actively resisting the brain field on open slots!).
  - Furthermore, line 1206 hardcodes `np.clip(poise.beta_star, 0.5, 2.5)` directly contradicting `"ZERO hardcoded band!"`, and scaling `log_p` by `poise_scale != 1.0` scales closed-class pairwise log-odds by `poise_scale` (perturbing exact `Edge 19b` log-odds invariance even though rank/argmax is preserved).
  - Because `poise_scales` is gated by `if use_zerotax_gate:`, this directly causes/aggravates `zerotax_real` losing to `flat_ungated_tilt` on `wt103_excess` (`+0.0521` vs `+0.0559`), `conv256_excess`, `hk256_excess`, and `stem5_f1` (`0.0664` vs `0.0861`, `p = 4e-6` against `zerotax`!).
- **Concrete Remediation:** Fix the physical application of Coherence-Capital poise (either apply `beta*_CC` to the **un-tempered raw logits / coupled energy** rather than multiplying normalized `log_p` by `1/std(top32_lp)`, or remove `poise_scales` from the `Edge 19b/c` arm so `scores = log_p + (beta_brain * g_ent) * e_brain` matches `Edge 19` verbatim!), remove the false `"ZERO hardcoded band!"` claim, and ablate any poise term separately from `Edge 19b/c`.

### P0-3 — Part B: `100%` (`40/40`) Verbatim Sentence Leakage From `tr_att` Into `B1` Validation Split (`tr_img[160:]`) Sabotages `Edge 21a/c` Hyperparameter Locking
- **Files & Lines:**
  - `wt-platonic-bci-k6/experiments/zero_nn_eeg_manifold/run_pilot_k6_wave14a_asymmetric_brain_language.py:2239-2273`
  - `wt-platonic-bci-k6/experiments/zero_nn_eeg_manifold/results_pilot_k6_wave14a_asymmetric_brain_language.json:3786-3913, 3983-4050`
- **Defect:** Direct inspection of the Kunz `.mat` files reveals that `tr_att` (200 attempted trials) and `tr_img` (200 imagined trials) use the **exact same 200 unique sentences**:
  - `val_img = tr_img[160:]` has **`40/40` (`100.0%`) verbatim sentence overlap with `tr_att`** and **`197/197` (`100.0%`) trigram coverage** in `tr_att + tr_img[:160]`.
  - By contrast, held-out `ev_img` (`n=100`) has only **`2/100` (`2.0%`) sentence overlap** (`98/100` novel sentences; `330/507 = 65.1%` trigram coverage).
  - Line 2250 fits `lm_val_base = TrainOnlyWordNGramLM([t["words"] for t in (tr_att + val_tr_img)])` INCLUDING all 40 `val_img` sentences via `tr_att`. This gives `lm_val_base` a memorized **`val_lm_ppl = 5.27`** (`val WER = 0.3376`), whereas on novel `ev_img` its PPL jumps `3.16×` to **`16.64`** — **worse than zero-shot `Wave 14A-only` (`15.29` PPL)!**
  - Consequently, `B1` is rigged by construction to reject every `lam_w14a > 0` (`val WER` degrades monotonically `0.3376 -> 0.5732`) and lock `lam_w14a = 0.00, eps_floor = 0.00`, reducing `K6_wave14a_convex_poe_val_locked` to a literal byte-for-byte duplicate of `I2_baseline_train360_lm` (`mean_ed_reduction = 0.0, p = 1.0`) and leaving the `Edge 21a/c` convex mixture hypothesis **untested on novel inner speech**.
- **Concrete Remediation:** In `B1`, construct a **sentence-disjoint** internal validation LM: `val_sent_set = {" ".join(t["words"]) for t in val_img}` and fit `lm_val_base` ONLY on `[t["words"] for t in (tr_att + val_tr_img) if " ".join(t["words"]) not in val_sent_set]` (preserving `0` `ev_img` contact while matching `ev_img`'s novel-sentence regime!). Re-run `B1` lock and evaluate the locked `(lam_w14a, eps_floor)` once on `ev_img`.

### P0-4 — Part B: Silent BPE Subword Truncation on `5/50` Capitalized Kunz Words Corrupts the `51×51×51` Wave 14A Transition Table
- **Files & Lines:**
  - `wt-platonic-bci-k6/experiments/zero_nn_eeg_manifold/run_pilot_k6_wave14a_asymmetric_brain_language.py:42-44, 2077-2084, 2116, 2160, 2170`
  - `wt-platonic-bci-k6/experiments/zero_nn_eeg_manifold/results_pilot_k6_wave14a_asymmetric_brain_language.json:3781-3785`
- **Defect:** While all `50/50` lowercase Kunz words (`" I"`, `" " + w`) are genuinely single-token under GPT-2 BPE, **5/50 capitalized words (`cap_tids`) are multi-token** and are silently truncated by `[0]` at line 2082:
  - `" Closer" -> [' Cl', 'oser']` (`1012`)
  - `" Comfortable" -> [' Com', 'fortable']` (`955`)
  - `" Glasses" -> [' Glass', 'es']` (`12158`)
  - `" Thirsty" -> [' Th', 'irst', 'y']` (`536`)
  - `" Tired" -> [' T', 'ired']` (`309`)
  - Line 2160 then adds `p_full[cap_tids[wi]]` to `p51[wi]` at sentence start (`i1 == W`), falsely crediting `"thirsty"` with the huge sentence-initial probability of the subword prefix `' Th'` (from `"The"`, `"This"`, `"That"`, `"They"`) and `"tired"` with `' T'`. Simultaneously, line 2116 sets second-word context `all_h4[row] = [eos_id, eos_id, '.', cap_tids[i1]]`, so `P(w2 | BOS, thirsty)` conditions on the fragment `' Th'` instead of `"thirsty"`. Line 2170 hardcodes `"single_token_coverage": f"{W}/{W}"` without ever checking `len(tok.encode(...)) == 1`.
- **Concrete Remediation:** Assert `len(tok.encode(...)) == 1` for all lowercase `word_tids`. For `cap_tids`, only use `cap_tids[wi]` when `len(tok.encode(" " + w.capitalize())) == 1`; for the 5 multi-token capitalized words, either omit the broken `cap_tids[wi]` addition / fall back to `word_tids[wi]` for conditioning, or compute exact multi-token chain products `P(t_0 | '.') * P(t_1 | '.', t_0) ...`. Also remove the inaccurate `+ Wave 13 fibers` claim in docstring line 44 (since `build_kunz50_wave14a_transition_table` sets `use_schur=False` and never applies `Wave 13` fibers, while blending `0.75 * g1_full` sparse bigrams from `nw_train[:120M]` at line 2139).

---

## P1 Findings (Material Methodology, Statistical, or Framing Defects)

### P1-1 — Part A: `asymmetric_wiener` vs `naive_full_2048d` Ablation Confounds Adding `hk256` With Wiener Weighting
- **Files & Lines:** `run_pilot_k6_wave14a_asymmetric_brain_language.py:1751-1764`
- **Defect:** `E_tok_wiener` (`k6_w14a_asymmetric_zerotax_real`) concatenates BOTH `hk256` (`256D`) and `Z_2048` (`2048D`) (`2,304D` total, zero truncation!), whereas `E_tok_full2048` (`k6_ablation_naive_full_2048d`) uses ONLY `Z_2048` (`2048D`) and drops `hk256` entirely. Thus `asymmetric_wiener_vs_naive_full2048d` confounds adding the `hk256` subspace with mode-wise Wiener shrinkage (and evaluating both on `wave14a_hk256_inspace` is asymmetric because only the first arm is steered in `hk256`).
- **Remediation:** Compare `Wiener(2048D)` vs `NaiveFull(2048D)` on the exact same `2048D` space (or both on `hk256 + 2048D`), and add a true hard-truncated `d=64` arm matching the `train24` OOS hard-truncation peak.

### P1-2 — Part A: `traj_strike` vs `static_mean_no_strike` Bundles Three Mechanisms Including an Un-Theorem'd Ad-Hoc Bigram Penalty
- **Files & Lines:** `run_pilot_k6_wave14a_asymmetric_brain_language.py:1161-1169, 1182-1184, 1218-1225, 1245`
- **Defect:** Toggling `use_traj_strike` OFF disables: (1) time-indexed TR trajectory (`Edge 20a`), (2) Strike Depression (`Edge 20b/c`), AND (3) an ad-hoc `-3.0 * exp(-(step - last_t)/14.0)` `recent_bigrams` penalty (lines 1219–1222) absent from `Edge 20`. Consequently, the `rep3` collapse (`0.3859 -> 0.0000`, Holm `p = 0.0`) cannot be cleanly attributed to `Edge 20b/c` Strike Depression vs the ad-hoc bigram penalty, nor is `Edge 20a` moving trajectory isolated (and `traj_strike_vs_static|wt103_excess` is null: `diff = -0.0009`, Holm `p = 0.347`).
- **Remediation:** Decouple into separate ablations: (a) `static_mean_with_strike` (isolates `Edge 20a`), (b) `traj_strike_no_bigram` (isolates `Edge 20b/c` without the ad-hoc bigram penalty), and (c) `traj_no_strike_no_bigram`.

### P1-3 — Part A: Non-Independence of `N = 198` Pooled Wilcoxon Across 3 Humans Sharing the Exact Same 66 Story Segments
- **Files & Lines:** `run_pilot_k6_wave14a_asymmetric_brain_language.py:1948-1977`; `results_pilot_k6_...json:473-825`
- **Defect:** Pooling `66` segments × `3` humans into `N = 198` treats repeated observations on the identical 66 ground-truth story segments (further coupled via shared `UTS01` Stage-2 Ridge weights `W_lang` for `UTS02`/`UTS03` and within-story temporal autocorrelation) as independent, inflating effective sample size up to `3×` and making borderline `p`-values anti-conservative.
- **Remediation:** Promote `POOLED_3H` (`n = 66`, collapsing subjects per segment) or segment-averaged / story-block-bootstrapped inference as the primary statistical test, retain per-subject `n = 66` Wilcoxon + within-story circular-shift tests (increase `n_perm` from `500` to `>= 2000` so `circ_p` isn't floored at `0.002`), and explicitly label `N = 198` as descriptive pooled-across-subjects (non-independent).

### P1-4 — Part C: `runtime_parity_and_gain_checks` Tests Dead-Code Blocks (`spec_even`/`spec_odd`) Instead of `_extract_c_arms`, and `_v_even`/`_v_odd` Pack `75` Zero Columns + Redundant Duplicates
- **Files & Lines:** `run_pilot_k6_wave14a_asymmetric_brain_language.py:2404-2434, 2589-2611, 2653-2679`; `results_pilot_k6_...json:4288-4294, 4342-4351`
- **Defect:**
  - `runtime_parity_and_gain_checks` (lines 2597–2608) tests `extract_edge22_parity_decomposed_features` (`so4_even_chiral`, `so4_odd_currents`, `spec_even`, `spec_odd`). However, `spec_even` and `spec_odd` are **dead code** never passed to any LOSO or Muse 2 arm! The actual `_extract_c_arms` outputs (`s_base`, `dip`, `g_l2`, `_v_even`, `_v_odd`) are never tested by `runtime_parity_and_gain_checks`. (Independent referee testing confirms `_extract_c_arms` DOES satisfy `37.4× gain + 1240 DC` invariance to `<= 3.0e-11` and exact `P_LR` parity `0.0` on `_v_even`/`_v_odd`.)
  - `_v_even` (`360D`, actual matrix rank **`194`**, **`12` identically zero columns**) and `_v_odd` (`299D`, actual matrix rank **`168`**, **`63` identically zero columns**) report `dim = 659` despite having only `362` linearly independent columns! Duplicated mirrored columns silently `2×`-weight mirrored channel pairs relative to singletons under isotropic L2 Ridge. Also note `g_l2` (`181D`) is only `P_LR`-even on its first `85` columns (`g_l2[:85]`, `err = 6.7e-16`), while its last `96` raw flux columns (`g_l2[85:]`) are mixed (`max diff = 0.892`).
- **Remediation:** Run `runtime_parity_and_gain_checks` directly on `_extract_c_arms`; remove dead `spec_even`/`spec_odd` (or actually use them); construct non-redundant minimal bases for `_v_even` and `_v_odd` with zero duplicate or all-zero columns.

### P1-5 — Lean 4 ↔ Empirical Framing Gaps & Over-Claim Guards (`Edges 18a, 18b, 19b, 22c`)
- **Files & Lines:** `ZeroNNAsymmetricBrainLanguageLaws.lean:58-230, 477-512, 1174-1244` vs `run_pilot_k6_...py:1187-1207, 1692-1695, 1753-1764, 2455-2460`
- **Defect:**
  1. `Edge 18a` assumes unbiased noisy observations (`w_k = lamSq/(lamSq + vB) ∈ [0, 1]`), whereas Part A computes post-Ridge univariate recalibration slopes (`cov/varp`, clipped to `[0, 1.5]`) on heavily shrunk Ridge predictions (`alpha_s2 = 56,234.13`).
  2. `Edge 18b` proves invariance for an orthogonal matrix projector `P` (`Pᵀ = P, P² = P`), which is verified synthetically in Part 0 but NOT literally implemented in Part A (Part A uses scalar token zero-masking `e_brain[:, closed_mask] = 0.0`, which is `Edge 19b` — and even `Edge 19b`'s exact log-odds invariance is altered by `poise_scales != 1.0`).
  3. Half (`60/120`) of `edge22c_so4_odd_currents_only` consists of `P_LR`-odd *symmetric* lag-correlation contrasts (`0.5*(sy[0,0]-sy[3,3])`, etc., lines 2455–2460) rather than strictly skew-symmetric `so(4)` currents formalized in `Edge 22c`.
- **Remediation:** State the exact Lean-to-empirical mapping boundaries explicitly in docs/JSON (distinguishing `Edge 18a` ideal Wiener vs post-Ridge recalibration, `Edge 18b` synthetic Part-0 check vs `Edge 19b` closed-class mask, and skew `so(4)` vs symmetric lag-contrast components in `so4_odd_currents`).

### P1-6 — Mandatory Honest Reporting of All Nulls, Reversals, Pareto Trade-Offs, `det_verb_glitches` Insensitivity, and Telegraphic Prose Fluency
- **Files & Lines:** `results_pilot_k6_...json:387-825, 3786-4671`; `PILOT_K6_SPEECH_GALLERY.md:1-156`; `run_pilot_k6_...py:1513-1519`
- **Findings that MUST appear with equal footing in every summary:**
  - **Part A fluency honesty:** Generated prose at `beta_brain = 3.2` is heavily telegraphic word-stacking (`external_conv_mkn4_ppl_mean = 501.11` vs `32.34` severed voice), even in `Top-1` (`"I think know whether there are exactly like men like six hundred years"`) and the strong thematic `UTS01 Median-1` (`"She died last week ago month year later decade earlier hospital said"`). Frame strictly as thematic semantic-neighborhood steering, NOT fluent English decoding.
  - **Part A nulls/reversals:** `wiener_vs_full2048` is NOT significant on semantic alignment (Holm `p = 0.221` WT103, `p = 0.437` HK256; `UTS02` reverses `-0.0035`; `POOLED_3H` `p = 0.100`). `zerotax_vs_flat` is a Pareto trade-off where `flat_ungated` beats `zerotax` on `wt103_excess` (`+0.0559` vs `+0.0521`), `conv256_excess`, `hk256_excess`, and `stem5_f1` (`0.0861` vs `0.0664`, `p = 4e-6` against `zerotax`!), while `det_verb_glitches` only caught `1/198` glitches (`p = 1.0`) because lines 1513–1519 only detect `DET + FINITE_VERB/AUX` and miss the rampant `DET + PRON` / `DET + NEG` errors visible in the gallery (`"The you"`, `"My not"`, `"He the"`, lines 21, 39, 97, 126, 135).
  - **Part B nulls:** `val`-locked PoE collapsed to `lam = 0.00` (due to P0-3); `Wave 14A-only` (`WER = 0.5135`) trails `I2` (`0.4889`) on WER despite beating it on LM PPL (`15.29` vs `16.64`); `Edge 21b` (`floor002` vs `nofloor`) is null (`p = 0.295`, McNemar `p = 0.50`, and `nofloor` slightly edges `floor002` on `CC50K QA4` `53` vs `49`).
  - **Part C nulls & cross-hardware failure:** `Edge 22` recovers `L2`'s `L/R MI` regression (`0.5039 -> 0.5803..0.5818`), NOT beating `scale_inv_base_no_gauge` (`0.5829`, Holm `p = 1.0`). On Live Muse 2 `EO/EC`, **both standalone `so4` arms fail completely** (`edge22a_so4_even_chiral_only` `ZS AUC = 0.4732`; `edge22c_so4_odd_currents_only` `ZS AUC = 0.4554`), `parity_split` (`0.8597` / `0.7321`) trails `L2` (`0.8801` / `0.7500`), and no live Muse 2 `L/R MI` session exists.

---

## P2 Findings (Minor Polish / Notes)

1. **P2-1 — Ambiguous Part 0 JSON Key Names for `Edge 22a/22b` Determinants (`run_pilot_k6_...py:502-503, 532, 534`; `results_pilot_k6_...json:34, 36`):** `"edge22a_det_P_LR_minus_1": 0.0` checks `|det(P_LR) - 1| == 0` (`det = +1`) and `"edge22b_det_R12_plus_1": 0.0` checks `|det(R_12) + 1| == 0` (`det = -1`), but visually read like the opposite signs. Rename to `edge22a_det_P_LR_eq_plus1_err` and `edge22b_det_R12_eq_minus1_err`.
2. **P2-2 — BPE Subword-Glue Artifact `"Myths"` in Part A Generation (`run_pilot_k6_...py:615-628, 1022`; `PILOT_K6_SPEECH_GALLERY.md:24, 138, 142, 147`):** Unbanned non-space continuation token `"ths"` (`9998`) glues onto fixed starter `" My"` (`2011`) to emit `"Myths"` in both `POOLED_3H Median-1` and `Severed Voice`. Restrict step-1 continuations after whole-word starters to space-prefixed words or punctuation.
3. **P2-3 — `Edge 21b` Zero-Support Veto Never Literally Triggered in Part B (`run_pilot_k6_...py:2131, 2154, 2164`):** Because `p_full` comes from a strictly positive softmax and line 2164 clips `p51 = np.maximum(p51, 1e-12)`, `K6_wave14a_only_zero_kunz_lm_nofloor` never encounters exact `P_LM = 0` (`Edge 21b` is tested strictly in the near-zero smoothing regime). Note this explicitly.
4. **P2-4 — Label-Interleaved Live Muse 2 Stream (`run_pilot_k6_...py:2794-2799`):** `inter_ord_arr` uses ground-truth `y_m` to alternate 2 EO + 2 EC windows so `prequential_causal_online_scores` receives an artificially balanced running mean compared to contiguous blocks (note `zero_shot_online_acc` is `0.5179–0.5357` despite `ZS AUC = 0.85–0.88`). Report both contiguous-block and interleaved prequential accuracies.
5. **P2-5 — Dead Code & Dirty Worktree Provenance (`run_pilot_k6_...py:775-793, 2099`; `results_pilot_k6_...json:18`):** Remove unused `eval_wave14a_text_nll` and `p1_51`; commit the finalized script before generating the final receipt so `platonic_git.dirty` is `false` (or document untracked receipt status cleanly).

---

## Ordered Remediation Checklist to Reach `APPROVED`
1. **[P0-1 + P1-1]** Make `A1` `w_wiener` strictly nested inside each of the 8 `train24` CV folds, re-lock `d_star_2048d` / `d_star_hk256` from genuine nested OOS scores, and match feature spaces between `asymmetric_wiener` and `naive_full_2048d` (plus add a true `d=64` hard-truncation arm).
2. **[P0-2 + P1-2 + P2-2]** Fix `compute_derived_coherence_capital_poise` polarity (or remove it from the `Edge 19b/c` arm), remove the `"ZERO hardcoded band!"` overclaim, separate `Edge 20a`, `Edge 20b/c`, and the ad-hoc bigram penalty into clean arms, broaden syntax glitch auditing to include `DET+PRON`/`DET+NEG`, and ban mid-word BPE glues (`"Myths"`) after whole-word starters.
3. **[P0-3 + P0-4]** Exclude `val_img` sentences from `tr_att` inside `B1` (`lm_val_base`) to eliminate the 100% train/val sentence leakage, fix `cap_tids` multi-token handling on the 5/50 capitalized Kunz words, assert `50/50` single-token lowercase coverage explicitly, and fix docstring line 44.
4. **[P1-4 + P2-1 + P2-4]** Point `runtime_parity_and_gain_checks` directly at `_extract_c_arms`, eliminate dead `spec_even`/`spec_odd` and the `75` zero / redundant mirror columns in `_v_even`/`_v_odd`, rename `edge22a_det_P_LR_minus_1` / `edge22b_det_R12_plus_1`, and report contiguous vs interleaved Muse 2 prequential accuracy.
5. **[P1-3 + P1-5 + P1-6]** Re-run Pilot K6 cleanly, promote `POOLED_3H` (`n=66`) / segment-clustered tests alongside `N=198`, document exact Lean ↔ empirical boundaries, and report all nulls, reversals, Pareto trade-offs, and `extPPL` honesty upfront.


---

## Round 2 Re-Audit (Final Verdict — APPROVED WITH MINOR REVISIONS)

# COLD ADVERSARIAL SCIENTIFIC REFEREE REPORT — PILOT K6 (ROUND 2 RE-AUDIT)

**Subject:** Pilot K6 (`Zero-NN Wave 14A Asymmetric-Resolution Brain <-> Language Generation, Kunz T12 Inner-Speech Wave 14A PoE, and 4D Bilateral P_LR Chiral Parity Cure`)
**Artifacts Audited Directly from Disk (Read-Only):**
1. `wt-platonic-bci-k6/experiments/zero_nn_eeg_manifold/run_pilot_k6_wave14a_asymmetric_brain_language.py` (`3,106` lines)
2. `wt-platonic-bci-k6/experiments/zero_nn_eeg_manifold/results_pilot_k6_wave14a_asymmetric_brain_language.json` (`7,032` lines)
3. `wt-platonic-bci-k6/experiments/zero_nn_eeg_manifold/PILOT_K6_SPEECH_GALLERY.md` (`188` lines)
4. Cross-checked against companion Lean 4 module `wt-foundation-bci-k6/Foundation/Rung0_Substrate/ZeroNNAsymmetricBrainLanguageLaws.lean` (`1,361` lines, commit `e3cca7b64`, `0 sorry`, `0` custom axioms)

**Final Round 2 Verdict:** **APPROVED WITH MINOR REVISIONS**
*(0 P0 blocking defects; 0 code-bug P1 defects; 3 mandatory P1 scientific-framing / reporting conditions for Paper 08 & summaries; 6 minor P2 docstring/methodological polish items. All 4 Round 1 P0s, all 6 Round 1 P1s, and all 5 Round 1 P2s are independently verified closed.)*

---

## 1. Round 1 Remediation Verification Matrix (15/15 Closed)

| R1 ID | Remediation Verified on Disk | Status | Independent Verification Evidence |
|---|---|---|---|
| **P0-1** | `_fit_uts01_stage2_dual(..., compute_inner_wiener=True)` (`L834–890`) fits `w_wiener_inner` strictly via 3-fold inner story CV inside each fold's 21 training stories (`ZERO` outer-fold leakage). | **CLOSED** | True nested OOS `2048D` curve now peaks cleanly at **`d = 64`** (`2-way = 0.6828`, `relMSE = 0.99864`) and declines to `d = 2048` (`0.6764`), locking `d*_wiener_2048 = 64`, `d*_hard_2048 = 64`, `d*_wiener_hk256 = 128`. |
| **P0-2** | Removed inverted `compute_derived_coherence_capital_poise` & `[0.5, 2.5]` clip completely; generator (`L1208`) uses exact unit-weight `scores = log_p + (beta_brain * g_ent) * e_brain`. | **CLOSED** | `grep` confirms `0` occurrences of `compute_derived_coherence_capital_poise`; `L1208` matches Lean `Edge 19b` closed-class pairwise log-odds invariance verbatim. |
| **P0-3** | Filtered `disjoint_val_tr_sents` (`L2353–2365`) sentence-disjoint from `val_img` (`40/40 -> 0/40` overlap, `320` sentences, `ZERO` `ev_img` contact). | **CLOSED** | `val_lm_ppl` at `lam = 0.0` rose honestly from `5.27 -> 31.33`; `B1` cleanly locked **`lam_w14a = 0.30, eps_floor = 0.0`** (`val WER = 0.5223` vs `0.5669` at `lam = 0`). |
| **P0-4** | Verified `50/50` single-token lowercase BPE (`RuntimeError` guard `L2171`), `45/50` single-token capitals, clean lowercase fallback for `["closer","comfortable","glasses","thirsty","tired"]` (`L2168–2182, 2259`); docstring (`L50`) & JSON updated (`use_schur=False`, `wave13_fibers=False`). | **CLOSED** | Verified directly in `wave14a_prior_meta` and code; zero `[0]` subword fragment truncation remains. |
| **P1-1** | Removed `hk256` concatenation confound; all 3 `Edge 18a` generation arms (`asymmetric_zerotax_real`, `hard_trunc_dstar`, `naive_full_2048d`) operate strictly on `Z_2048` (`L1781–1785`). | **CLOSED** | `wave14a_hk256_unsteered` is now a genuinely unsteered third semantic evaluator. |
| **P1-2** | Removed `recent_bigrams` completely (`0` matches); cleanly decoupled `Edge 20a` (`static_mean_with_strike`) vs `Edge 20b/c` (`traj_no_strike`). | **CLOSED** | `Edge 20b/c` survives cleanly without the bigram hack (`rep3` `0.0987 -> 0.0014`, `63/0` wins clustered `n=66`, Holm `p = 0.000000`). |
| **P1-3** | Promoted non-pseudo-replicated **segment-clustered 3-human mean (`n=66`)** and **`POOLED_3H` (`n=66`)** Wilcoxon–Holm tests as primary; demoted `N=198` to `descriptive_pooled_n198_non_independent_wilcoxon`; raised `n_perm = 2000`. | **CLOSED** | Independently recomputed ALL 4 Holm-Bonferroni tables (`Part A clustered n=66`, `Part A POOLED_3H n=66`, `Part A descriptive N=198`, `Part C 20-human`): **`MAX_ERR <= 1.11e-16`**. |
| **P1-4** | Pointed `runtime_parity_and_gain_checks` directly at `_extract_c_arms` (`L2747–2774`); removed dead `spec_even`/`spec_odd`; deduplicated `_v_even` (`360->249`) and `_v_odd` (`299->178`) strictly via synthetic Gaussian mask (`ZERO` real EEG). | **CLOSED** | Independent 400-window synthetic matrix audit: `_v_even` (`249D`) has **`0` zero cols, `0` dup pairs, rank `237` (= 100% of raw rank)**; `_v_odd` (`178D`) has **`0` zero cols, `0` dup pairs, rank `168` (= 100% of raw rank)**; `so4_even` (`85/85`), `so4_pure_skew` (`60/60`), `so4_odd_plus_symlag` (`120/120`) are all **full rank**. Fresh-seed `P_LR` error `<= 1.33e-15`; `37.4x gain + 1240 DC` max error `= 2.03e-11`. |
| **P1-5** | Added `lean_to_empirical_mapping_notes` in JSON; split `Edge 22c` cleanly into `60D` pure skew `so(4)` vs `120D` (`+60D` symmetric lag contrasts). | **CLOSED** | Clean separation revealed a critical new scientific distinction (see **P1-R2-1** below). |
| **P1-6** | Broadened `det_syntax_glitches` (`DET+VERB/AUX/PRON/NEG/DET`, `L1515–1525`); preserved all nulls/reversals transparently in JSON. | **CLOSED** | `det_syntax_glitches` resolves the `0.000` floor (`0.0859 -> 0.0202`, clustered `n=66` Holm `p = 0.009877`). |
| **P2-1..5** | Renamed Part 0 determinant keys (`edge22a_det_P_LR_eq_plus1_err = 0.0`, `edge22b_det_R12_eq_minus1_err = 0.0`); masked `nonspace_sub_mask` at `step == 1` (`0` `"Myths"` hits); documented `Edge 21b` softmax floor; reported BOTH contiguous & interleaved Muse 2 prequential acc; removed dead `eval_wave14a_text_nll` and `p1_51`. | **CLOSED** | Verified directly on disk. |

---

## 2. Independent Numerical & Integrity Checks (All Passed)

1. **Zero-NN / Zero-MKN-4 / Zero-CGAT / Zero-Leakage Check:**
   - `grep` over `run_pilot_k6_wave14a_asymmetric_brain_language.py` confirms **`0`** matches for `torch`, `tensorflow`, `keras`, `sklearn`, `backward`, `adam`, `CGAT`, `recent_bigram`, `eval_wave14a_text_nll`, `p1_51`.
   - `CompactRecursiveMKN4` (`mkn_conv`) is instantiated and invoked **strictly** inside `K6MultiManifoldEvaluator` (`L1309, L1336–1382`) as an external fluency auditor; `zero_mkn4_in_generator = true`.
   - Zero host/workstation path leaks (`/Users/|/home/|<local-user>|Desktop`): **`0` hits** across all 3 artifacts (`.py`, `.json`, `.md`).
2. **Gallery ↔ JSON Verbatim Parity:**
   - Independently parsed all `16` entries (`4` cohorts × Top-1, Top-2, Median-1, Worst-1) from `PILOT_K6_SPEECH_GALLERY.md` and recomputed `WT103-0% cos` directly from the printed markdown prose against `PurePhysics50KAtlas` (`Z_concat[:5000].mean(0)`): **`MAX_ABS_ERR = 0.000447`** (exact 3-decimal rounding parity, matching JSON `gallery_parity_check.max_abs_wt103_cos_err = 0.0`).
3. **Summary & Statistical Table Recomputation:**
   - All `104` entries (`8` arms × `13` metrics) of `unweighted_3human_generation_summary` match `mean(UTS01, UTS02, UTS03)` to rounding (`MAX_ERR = 0.0033` on `ppl`, `<= 1e-4` on rates/cosines).
   - All `4` Holm-Bonferroni tables (`m=10, 10, 10, 9`) match independent step-down calculation to `<= 1.11e-16`.
   - All `4` Part B exact McNemar p-values match `scipy.stats.binomtest(..., alternative="greater")` to `<= 3.81e-6` (5-decimal rounding).

---

## 3. Mandatory P1 Findings (Scientific Framing & Honest Reporting Conditions — Zero Code Bugs)

No code bugs remain, **but the clean Round 2 re-run surfaced three sharp empirical realities that MUST be stated accurately in Paper 08, summaries, and commit messages (no over-claiming!):**

### **P1-R2-1 (Part C — Crucial Scientific Finding): Pure Skew `so(4)` (`Edge 22c`, `60D`) is NULL on `L/R MI` (`AUC = 0.4851`); 100% of Standalone `Edge 22c` `L/R MI` Signal Comes from `P_LR`-Odd Symmetric Lag Contrasts!**
- **Evidence (`results_pilot_k6_wave14a_asymmetric_brain_language.json`, `part_c_physionet_muse_edge22_parity`):**
  - On `imagined_left_vs_right_hand` (20-human LOSO):
    - **`edge22c_pure_skew_so4_odd_only` (`60D` — the literal Lean `Edge 22c` theorem):** `AUC = 0.4851 ± 0.0867` (**below chance**; `10/9` vs `edge22a_so4_even_chiral_only` `0.4511`, raw `p = 0.1386`, **Holm `p = 0.6930` — NULL**).
    - **`edge22c_so4_odd_plus_symlag` (`120D` — adding `60D` `P_LR`-odd *symmetric* lag-correlation contrasts `S_00-S_33, S_11-S_22, S_01-S_23, S_02-S_13`):** `AUC = 0.5807 ± 0.1017` (`16/4` vs `so4_even_chiral`, raw `p = 0.00035`, **Holm `p = 0.00280`**).
    - Notice why `scale_inv_plus_edge22c_pure_skew` (`0.5609`) beat `L2_scale_inv_plus_gauge_chiral` (`0.5039`, Holm `p = 0.0140`): **not** because `pure_skew` added signal (`0.5609` is actually `-0.0220` *below* `scale_inv_base_no_gauge` `0.5829`!), but because dropping L2's `181D` `P_LR`-even gauge block stopped diluting `scale_inv_base`!
  - Additional Part C nulls/regressions that must be reported on equal footing:
    - After `_v_even`/`_v_odd` deduplication, `edge22_parity_split_dual_gcv` **improved** on `L/R MI` (`0.5874` vs `L2` `0.5039`, Holm `p = 0.01716`; vs `scale_inv_base` `0.5829`, `+0.0045`, non-sig `p = 0.3614`) and `EO/EC` (`0.9675`), **but regressed on `imagined_fists_vs_feet` to `0.5108`** (vs `scale_inv_base` `0.5598`, `-0.049`, `6/14`; vs `L2` `0.5429`, `-0.032`, `7/13`, Holm `p = 1.0`).
    - On Live Muse 2 `EO/EC`, all three standalone `so(4)` arms fail cross-hardware zero-shot transfer (`AUC = 0.4388–0.4732`), and honest un-interleaved `prequential_contiguous_block_acc` is `0.5714–0.6250` (vs interleaved `0.6964–0.7500`).
- **Required Framing:** Credit the `L/R MI` recovery honestly to **(1) removing `P_LR`-even gauge dilution via `V_+ ⊕ V_-` parity splitting (`0.5039 -> 0.5874`, Holm `p = 0.0172`)** and **(2) `P_LR`-odd *symmetric* lag-correlation contrasts (`0.5807`, Holm `p = 0.0028`)** — explicitly reporting the **honest empirical null** of standalone `60D` skew-symmetric `so(4)` currents on 4-channel scalp EEG (`0.4851`, Holm `p = 0.693`).

### **P1-R2-2 (Part A — Fluency Cost (`extPPL = 1041.6`), Pareto Trade-Offs, & Exact Ablation Scope):**
- Removing the inverted `poise_scales` clip cleanly satisfied `Edge 19b` and substantially lifted semantic alignment (`unweighted 3h wt103_excess`: `+0.0521 -> +0.0680`; `POOLED_3H`: `+0.0698 -> +0.0916`, `within_story_2way_20s = 0.8005`, `10-way = 0.3333`, `circ_z = +5.49`), **at the direct cost of doubling external fluency perplexity**: `external_conv_mkn4_ppl_mean` jumped to **`1041.6`** unweighted 3-human (`822.4` mean / `670.8` median on `POOLED_3H`, vs `28.1` for severed Wave 14A). Gallery prose is strongly telegraphic with prominent PG-19 archaic diction (`"thou art"`, `"thy"`, `"thee"`, `"thou wilt"`) and must be presented honestly as **telegraphic brain-steered semantic generation**, not fluent conversational prose.
- Exact ablation boundaries to preserve verbatim:
  - **`Edge 18a` (`Wiener 64D` vs `Naive Full 2048D` vs `Hard 64D`):** In unconfounded `Z_2048` generation, `Wiener(64)` beats `naive_full_2048d` on `wt103_excess` (`+0.0680` vs `+0.0484`, clustered `n=66` Holm **`p = 0.009877`**; `POOLED_3H` `n=66` raw `p = 0.011575`, Holm `p = 0.06945`) and `wt103 2-way 60s` (`0.6895` vs `0.5877`), **but** ties `hard_trunc(64)` (`+0.0680` vs `+0.0670`, clustered `p = 0.440`), **loses** to `naive_full_2048d` on `stem5_f1` (`0.0494` vs `0.0708`, `p = 0.999997` against Wiener) and `ext_mkn4_ppl` (`1041.6` vs `896.3`, `p = 0.982` against Wiener), and on continuous sealed test `2048D` trajectories `NaiveFull` slightly edges `Wiener(64)` on `UTS01` (`0.7930` vs `0.7837`) and `POOLED_3H` (`0.8000` vs `0.7935`) while `Wiener(64)` wins on `UTS02` (`0.6830` vs `0.6783`) and `UTS03` (`0.7548` vs `0.7529`). (On nested `train24` OOS, `nested_wiener` strictly lowers `rel_mse` at every `d` and beats `hard_trunc` on `2-way` for `d >= 256`, while `hard_trunc` edges `nested_wiener` by `0.0024` at `d = 64`: `0.6852` vs `0.6828`.)
  - **`Edge 19b/c` (`zerotax_gated` vs `flat_ungated`):** Sharp Pareto trade-off — `zerotax` significantly cuts broadened `det_syntax_glitches` (`0.0859 -> 0.0202`, clustered `n=66` Holm **`p = 0.009877`**; `POOLED_3H` raw `p = 0.03125`, Holm `p = 0.15625`) and `rep3` (`0.0253 -> 0.0014`, clustered `p = 0.0`), **while `flat_ungated` wins decisively on `ext_mkn4_ppl` (`747.3` vs `1041.6`, `p = 0.999925` against `zerotax`), `stem5_f1` (`0.0706` vs `0.0494`), and edges `zerotax` across all 3 cosine excess metrics (`wt103 +0.0733 vs +0.0680`, `conv256 +0.0741 vs +0.0632`, `hk256 +0.0383 vs +0.0260`)**.
  - **`Edge 20a` (`traj_vs_static_mean_edge20a`):** Cuts `rep3` (`0.0158 -> 0.0014`, clustered `p = 2e-6`) and nudges `within_story_2way_20s` (`0.7310` vs `0.7106`), **but is NULL / slightly negative on `wt103_excess`** (`+0.0680` vs `+0.0703`, clustered Holm `p = 0.8774`; `POOLED_3H` `+0.0916` vs `+0.1031`, Holm `p = 1.0`).
  - **`Edge 20b/c` (`strike_vs_no_strike_edge20bc`):** Clean, decisive win on repetition collapse (`rep3` `0.0987 -> 0.0014`, `63/0` wins clustered `n=66` Holm **`p = 0.000000`**, `POOLED_3H` `42/2` Holm **`p = 0.000000`**), while `ext_mkn4_ppl` (Holm `p = 0.396`) and `wt103_excess` (`p = 0.703`) are non-significant.
  - **`UTS02` individual signal:** `real_vs_shifted` on `UTS02` alone is marginally non-significant (`+0.0363`, `p = 0.0646`), though `real_vs_severed` (`p = 0.0068`) and `circ_z = +3.30` are positive, and `POOLED_3H` (`Edge 18c`) outperforms every individual human (`wt103_excess = +0.0916`, `2-way 20s = 0.8005`, `extPPL = 822.4`).

### **P1-R2-3 (Part B — Marginal Statistical Significance vs `I2` Baseline at `n=100` & Exact `Edge 21b` Null):**
- Fixing `P0-3` + `P0-4` yielded a genuine, leak-free improvement on Kunz T12 pure inner speech (`n=100`, `98` novel): `K6_wave14a_convex_poe_val_locked` (`lam = 0.30, eps = 0.0`) cuts `eval_lm_ppl` by **`33.2%`** (`16.64 -> 11.11`), lowers `WER` by **`-2.70pp`** (`0.4889 -> 0.4619`), lifts `Exact` (`16/100 -> 21/100`, novel `15/98 -> 20/98`), `<=1w` (`38 -> 42`), `CC50K QA4` (`52 -> 54`), `QA2` (`72 -> 74`), and crushes `NegCtrl_shuffled_wave14a_only_floor002` (`p < 1e-6`, `18 vs 0` exact).
- **Required Statistical Framing:** Against `I2_baseline_train360_lm` on `n = 100`, paired sentence tests are **directionally positive but marginally non-significant at `alpha = 0.05`**: one-sided Wilcoxon edit-distance reduction **`p = 0.1048`** (`mean_ed_reduction = 0.11`, `19 wins / 7 losses`) and one-sided exact McNemar **`p = 0.0625`** (`6 vs 1`). Report honestly as a promising marginal/directional improvement (`p = 0.0625` / `0.1048`, underpowered at `n=100`) — NOT a `p < 0.05` statistically confirmed WER win. Also explicitly report `Edge 21b` (`floor002` vs `nofloor`) as an **exact empirical null** (`mean_ed_reduction = 0.0`, `6/6` wins/losses, `p = 0.5615`, `WER = 0.5135` tied).

---

## 4. Minor P2 Polish Items

1. **P2-R2-1 (Two stale docstrings in `run_pilot_k6_wave14a_asymmetric_brain_language.py`):**
   - `L1013` (`Wave14ABatchedBrainVoice` docstring) still says ``(`hk_topic` + top-`d*` `2048D`)`` despite `hk_topic` having been removed from generation.
   - `L2489` (`extract_edge22_so4_chiral_and_odd_blocks` docstring) says ``so4_even_chiral` (`72D`)`` when its actual verified dimension is **`85D`**.
2. **P2-R2-2 (Part A inner-CV voxel selection scope, `L843–885`):** Inside `_fit_uts01_stage2_dual(..., compute_inner_wiener=True)`, `top_vox`, `V_ka`, `fa_mu`, and `fa_sd` are fit once across all `21` `fit_stories` before the 3-fold `inner_folds` loop. This causes **ZERO outer-fold leakage** into held-out `vf` or `TEST_STORIES`, though sharing `top_vox` within the 21 training stories slightly overestimates inner `cov/varp` slopes (worth a one-line methods note).
3. **P2-R2-3 (Part B `B1` acoustic/bag attempted-speech exposure, `L2364–2366`):** `lm_val_base` is strictly sentence-disjoint (`0/40` overlap), whereas `val_field` and `bag_val` use all `200` `tr_att` trials (zero `val_img` neural data, zero `ev_img` contact, held fixed across all `(lam_v, eps_v)`). Strictly leak-free relative to sealed `ev_img`; note briefly in methods.
4. **P2-R2-4 (Rare `step >= 2` BPE glues & unsteered `severed_voice` greedy loops in Gallery):** `"Myths"` (`step == 1`) is completely eliminated (`0` hits), while rare `step >= 2` non-space continuations remain (`"baronetsky"` `G-L92`, `"hostessieur"` `G-L93`). Removing `recent_bigrams` also exposed natural greedy repetition loops in `k6_w14a_severed_voice` (`rep3_rate = 0.1057`). Both are honest properties of greedy decoding.
5. **P2-R2-5 (Part C `_v_even`/`_v_odd` remaining multi-column linear constraints):** `_dedup_nonzero_cols_mask` eliminated all `75` zero columns and `172` exact mirrored duplicates while preserving 100% of raw rank (`237/249` on `_v_even`, `168/178` on `_v_odd`); the remaining `12` and `10` null dims are benign multi-column simplex/zero-sum constraints (`sum(rel_band) = 1`), harmless under closed-form GCV Ridge.
6. **P2-R2-6 (Clean git provenance before archive):** In `wt-platonic-bci-k6`, the 3 Pilot K6 files are untracked (`worktree_provenance.platonic_git.dirty = true`). Fix the two P2-R2-1 docstrings and commit cleanly (no need to re-run the suite for docstring-only edits, or optionally note the clean commit SHA in the archive README).

---

## 5. Final Verdict

**VERDICT: APPROVED WITH MINOR REVISIONS**

Pilot K6 is now **scientifically clean, leak-free, 100% Zero-NN / Zero-backprop / Zero-LLM / Zero-MKN-4 inside the substrate, and quantitatively audited across all four parts (Parts 0, A, B, C) and all 16 gallery entries**. Fix the two trivial docstring inaccuracies (`P2-R2-1`), commit cleanly (`P2-R2-6`), and strictly enforce the three mandatory `P1-R2-1..3` honest-framing rules in all manuscripts, PR descriptions, and summaries.
