# Cold Adversarial Scientific Referee Audit: `Pilot K1`

**Date:** `2026-12-04`  
**Audited Script:** `run_pilot_k1_brain_to_living_mind_voice.py`  
**Audited Receipts:** `results_pilot_k1_brain_to_living_mind_voice.json`, `PILOT_K1_SPEECH_GALLERY.md`  
**Referee:** Independent Cold-Start Research Referee (`1a6e467e-c431-4f29-8a9c-298b61b40b3d`)  
**Verdict:** **`PASS WITH MINOR CAVEATS`** (`0` P0 blocking leakage/integrity failures, `7` substantive P1 caveats, `5` P2 hygiene/polish notes; `0` NaNs/Infs, `0` local-machine path leaks in all 3 audited artifacts).

---

## 1. P0 Audit (Leakage, Zero-Prompt Integrity, Numerical & Path Hygiene) — **0 P0 DEFECTS**

1. **Strict Zero Test-Story Leakage:** `TEST_STORIES` (`sweetaspie`, `againstthewind`, `myfathershands`, `thetiniestbouquet`) are strictly disjoint from `train24` and `CAL_STORIES`. All Stage-2 fits (`select_train_voxels`, `V_ka`, `fa_mu/fa_sd`, `y_mu`, `W_lang` `alpha = 13335.21`, `rms_train`, `W_gold_256`) touch ONLY `train24`. Stage-1 Person B (`UTS02`, `94,251` vox) and Person C (`UTS03`, `95,556` vox) use ONLY `CAL_STORIES` (`8` stories) with **ZERO language labels** (`stage1_gcv_alpha = 1957.3`) and ZERO `TEST_STORIES`. Public `C0` attractors (`12K` WT-103) and `Q_453_to_463` (`10K` WT-103, `orth_err = 2.33e-15`) use strictly public vocabulary.
2. **Zero Test-Story Prompt Words & Identical Control Execution:** Both `d453` and `d463` start strictly from empty sentence boundary + 4 fixed universal starters (`The, I, She, He`), scoring candidates strictly against the decoded brain vector with zero ground-truth access and identical `prior_pauli` / `seed_seg` on `Real_Brain` and `Shifted_Brain_Control`.
3. **Within-Story Permutation Null Passes Cleanly:** Strictly within-story `500`-draw circular shift yields `circ_z = +3.10 .. +6.68` (`circ_p = 0.002`, floor `1/501`) across all 3 humans, both voices, and both manifolds; all `Shifted_Brain` arms collapse to null (`circ_z in [-0.90, +1.21]`, `p >= 0.12`).
4. **Zero Local-Path Leaks, Zero NaNs/Infs, Exact Gallery Parity:** Independent recomputation of gallery `Indep-d463` cosines matches to `max_abs_err = 0.000474` (3-decimal rounding).

---

## 2. Substantive P1 Caveats (Mandatory Reporting Boundaries)

1. **P1-1 (`d463` Manifold Not Corpus-Disjoint From `CC_dirJW_50K`):** `d463` covers **4** domains (not 5) and `85.3%` (`24.0M / 28.1M`) of its `train_combined` tokens are `WT-103` (`Linear CKA = 0.6056`, pairwise cosine RSA `= 0.5633`, `O(128)` Procrustes `0.5101` top-10K / `0.3092` next-10K). For `d453`, `d463` is a different-algorithm, partially shared-corpus check; for `d463_zero_ngram_real`, neither manifold is out-of-space.
2. **P1-2 (Pooled 4-Story Foils in 2-Way / 60s Scores):** `spoken_2way_20s` (`76.1%` cross-story pairs) and `spoken_2way_60s_traj` (`78.9%` cross-story pairs) pool all 4 test stories. While `Shifted_Brain` sits near `0.500` on `UTS01` (`0.453–0.524`) and `UTS03` (`0.447–0.503`), it drifts up to `0.587–0.600` on `UTS02` 60s (`N = 20`). Only the strictly within-story `circ_z` is 100% free of cross-story foils; label 2-way/60s scores explicitly as **pooled 4-story**.
3. **P1-3 (`noC0` Beats `C0` Overall):** `d453_real_brain_noc0` beats `d453_real_brain_c0` on **`18/30` semantic metrics** (including all `3/3` humans on `CC256 mean_cos` and `circ_z`, `UTS01` `Indep-d463 60s = 83.4% vs 75.5%`, `UTS03` `8/10` metrics) AND improves `mean_mkn_ppl` by `4.7–5.1` points across all 3 humans (`33.3–36.1` vs `38.0–41.0`). Quantizing a continuous 128D brain trajectory onto ~2.5 of 48 coarse k-means hubs blurs semantic specificity.
4. **P1-4 (`g_speak = 0.000` Bypassed & `SO(12)_self` Clearing Never Fires):** On `UTS01`'s 668 TRs against 48 centroids, `h_peak` has `mean = 0.4227, max = 0.8287`, so **`0/668` TRs reach `thought_n2.py`'s `0.89/0.92/0.94` episodic thresholds**. Consequently `g_speak <= 2.1e-5` (`0.0000`, unconditionally bypassed by Stage 4), `d_confab` fires on `74.9%` of TRs, and **`d_clean == 0` on `668/668` TRs** (`s_self` saturates at `self_trust = 0.2800`; Lean Theorems 5b–5c clearing is vacuous on live brain streams until `entity_grounding` is SNR-normalized). Also `goc_fixed` vs `unmod` changes 7 config fields plus an external `u_ema` filter simultaneously (`31.2–33.7%` in `[0.72, 0.85]`, `65.7–69.2%` in `[0.60, 0.90]`, mean `0.785–0.789` vs `0.968–0.983`).
5. **P1-5 (Cross-Human Paired Wilcoxon Gaps & Asymmetric `noc0` Pairing):** `paired_d453_noc0` compares `noc0` against `shifted_with_C0` (no `shifted_noc0` arm). One-sided Wilcoxon `Real > Shifted` passes `CC256` on all 3 humans for `d453+C0` (`UTS01 p = 2.3e-5`, `UTS02 p = 0.0054`, `UTS03 p = 0.0014`), passes `d463_indep` & `Stem5_F1` on `UTS01` (`p = 0.0110 / 0.0067`), and passes `d463` zero-ngram on `UTS01` (`p = 0.0001 / 0.0023`) & `UTS03` (`p = 0.0002 / 0.0223`), but is **NS / negative** on `UTS02` `d463_indep` (`p = 0.118`), `UTS02` `Stem5_F1` (`-0.0038, p = 0.729`), `UTS02` `d463` zero-ngram (`p = 0.070 / 0.082`), and `UTS03` `d453+C0` `d463_indep` (`p = 0.062`) / `Stem5_F1` (`p = 0.076`).
6. **P1-6 (`Severed_Voice_Only` Control Mismatches):** `d453_severed_voice` runs a single 16-token sentence (`5.95` content words) vs 2 sentences (`14.5–15.0` content words) for Real/Shifted; `d463_zero_ngram_severed` emits a constant deterministic 5-word string on all 66 segments.
7. **P1-7 (Honest Readability & Lexical Ceiling):** Alongside unmistakable concrete topic hits (`lung cancer -> hospitalized/severe illness/surgery/lung`; Person C zero-label `apple pies -> ingredients/sugar/corn/raw and cooked`), typical/median `d453` segments remain Wikipedia-inflected mashups with grammar glitches despite `DetV = 0.000`, `Stem5_F1` sits at `~1–3%`, and `d463` zero-ngram emits rough, unreadable proto-syntax (`7.6–9.1%` Det+Verb).

---

## 3. P2 Code & Hygiene Notes

1. `w_win` and `w_spd` arguments in `BrainDrivenD453Voice.decode_20s_segment` are unused (weights hardcoded `0.50, 0.30, 0.12, 0.18`); `w_c0` only acts as a boolean gate (`> 0.0`).
2. Asymmetric apostrophe stripping between `gt_content_words` (keeps apostrophes) and `_extract_clean_content_words` (strips via `[a-z]+`).
3. `164` zero-count BPE fragments enter `clean_open_word` because `idf >= 7.8` omits `tok_counts > 0`.
4. Docstring/comment drift (`"5-domain"` vs `4`, `"200-shift"` vs `500`, `M = 10` vs `4`, `Bottom-2` vs `Worst-1`, `alpha_s2` omitted from JSON, `58` masked TR vs `66` wall-clock 20s segments).
5. Transitive import `d453_wt103_data.py` retains local-machine paths for cached corpora (all 3 Pilot K1 files themselves have `0` path leaks); `prior_pauli` adds symmetric lag-1 cross-segment dependence.
