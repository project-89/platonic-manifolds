# Cold Adversarial Referee Audit — Pilot K3

**Date:** `2026-12-04`  
**Target:** `Pilot K3 — Unified 0%-WT103 Conversational Brain Geometry + Stacked Causal Living Mind (FoldCore + W_ep + C^infty Specificity Gating)`  
**Audited Artifacts (disk-verified):**
- Stacked worktree `wt-living-mind-bci-k3` (`feat/bci-k3-causal-foldcore-specificity @ 9562cd7`, parent `8cdcd89`)
- `platonic-manifolds/experiments/zero_nn_eeg_manifold/build_k3_unified_conv_geometry.py` & `cache/k3_unified_conv/k3_unified_conv_manifest.json`
- `platonic-manifolds/experiments/zero_nn_eeg_manifold/run_pilot_k3_unified_conv_causal_living_mind.py`
- `platonic-manifolds/experiments/zero_nn_eeg_manifold/results_pilot_k3_unified_conv_causal_living_mind.json`
- `platonic-manifolds/experiments/zero_nn_eeg_manifold/PILOT_K3_SPEECH_GALLERY.md`
- External prose metric `foundation/experiments/lm_core/organism/studies/d453_continuous_language_organism/d453_voice.py`

---

## Strict Verdict: **`PASS WITH MINOR CAVEATS`** (0 P0 Blockers · 5 P1 Caveats · 4 P2 Minor Notes)

**Bottom Line:** Pilot K3 is **scientifically clean, leak-free, strictly causal, zero-NN/zero-LLM, and reproducibly verified on disk**. Its core scientific claim—that a 100% pure-physics, `0.0%`-WT-103 conversational geometry + causal Living Mind decodes statistically significant semantic trajectories into spoken English across **all 3 humans** (`UTS01` native + `UTS02`/`UTS03` zero-language-label full-cortex sync) when judged in a genuinely **`0.0%`-shared-text external space (`WT-103 CC_dirJW_50K`)**—**SURVIVES adversarial scrutiny**.  
However, **five P1 caveats strictly bound secondary claims**: (1) `voluntary_g_speak_abstention` is **NOT proven** (raw lift is negative on `UTS01`, non-significant `0/3`, and severely confounded by FoldCore HRF-autocorrelation warm-up + static-vs-cold calibration mismatch); (2) `CausalLM vs StaticC0` is **confounded** by toggling external `w_story = 0.10` vs `0.0`, and `CausalLM vs noC0` clears `p < 0.05` on `0/3` humans individually; (3) `WT103-0%` raw `mean_cos` has a strong centroid offset (`k3_severed_voice` beats `k3_causal_lm_real` in raw cosine despite `circ_z ≈ 0`); (4) `config.py:103` overstates `sensory_specificity_weight=0.0` as "bit-exact K2 behavior"; and (5) `det_verb_glitches == 0.0` is genuine but narrow, while lexical `stem5_f1` sits near floor (`2.1%–2.9%`).

---

## 1. P0 Blockers — **NONE (0 Found)**

All critical integrity, leakage, causality, symmetry, and hygiene checks **PASSED** directly from disk:

| Audit Check | Disk Verification | Status |
|---|---|---|
| **Worktree isolation & clean state** | `wt-living-mind-bci-k3` clean at `9562cd7` (parent `8cdcd89`); `wt-living-mind-bci-k2` untouched & clean at `8cdcd89`; `living-mind` clean at `f901b6a` (`main` independently merged K2 onto Wave 1B). Matches `worktree_provenance` live git checks (`run_pilot_k3:176–179, 2151–2155`). | **PASS** |
| **Proof manifest SHA256 parity** | All **9/9** `active_core_physics_modules_sha256` entries in `wt-living-mind-bci-k3/FOUNDATION_PROOF_MANIFEST.json` match disk exactly (`config.py=d1507a3cb09f`, `organism.py=98ecdf7647a5`, `thought_n2.py=d2e44f67aabf`), matching JSON receipts. `test_proof_manifest_integrity_and_zero_physics_drift` & K2/K3 tests pass. | **PASS** |
| **`O(D)` & `det(Q)=-1` invariance** | `living_mind/organism.py:605–618` computes `cue_amp`, `h_raw = keys_mat @ q_eff`, `h_peak`, `runner_up_margin`, `z_contrast`, and `sensory_specificity` purely from `O(D)`-invariant inner products/norms. Independent adversarial test with genuinely non-deduplicated cold FoldCore pages (`org.dock.fold_episode`) verified `det(Q)=-1` equivariance to **`5.55e-16`** (`v_topic=0.0`, `s_self=0.0`, `g_speak=0.0`, `spec=0.0`, `W_ep=1.13e-17`, `U_oja=5.55e-16`). | **PASS** |
| **Zero `TEST_STORIES` leakage** | `TEST_STORIES = ["sweetaspie", "againstthewind", "myfathershands", "thetiniestbouquet"]` is strictly disjoint from `train24`, `CAL_STORIES` (8 stories), `--dev-only` (`non_cal_tr[-2:]`), Stage-2 ridge/voxel selection (`build_stage2_native_uts01:1650–1703`), Stage-1 full-cortex dual-Gram SVD & 8-fold LOSO `rms_u_cal_oos` (`run_pilot_k3:1922–1949`), `M=256` attractors (`build_conv_public_attractors:421–453`), and `calibrate_k3_sensory_on_train_only` (`490–552`). | **PASS** |
| **Strict online causality (0 off-by-one)** | `run_k3_living_mind_stream` (`634–691`): **READ** (`tick_recall_persistent_c0`, line `644`) executes strictly BEFORE **WRITE** (`win_buf.append` -> `org.dock.fold_episode` -> `step_centered_ep_and_oja`, lines `675–690`), so FoldCore & `W_ep` only ever contain windows ending at `t' <= t - 1`. In `decode_story_set` (`1605–1629`): `v_story_causal` is passed to `decode_20s_trajectory_loop` BEFORE `v_story_ema` updates with segment `s`, strictly seeing only prior TRs (`tr_end <= i0`). (Standard 2–8s BOLD HRF `lags=(1,2,3,4)` and 10s half-window chunking are block-causal physical latency.) | **PASS** |
| **Unified `0.0%`-WT-103 geometry** | All 4 `.npz` SHA256s match `k3_unified_conv_manifest.json`. Sources are exclusively pre-LLM human corpora: Cornell Movie-Dialogs (2011), DialogSum (ACL 2021), WritingPrompts (ACL 2018, pre-GPT-2). Zero NN/LLM/backprop imports anywhere. Cornell numeric ID sort (`int(uid_str[1:])` ascending, `build_k3:158, 164`) verified directly on `movie-corpus.zip` first 5,000 utterances (**`0` `reply-to > id` inversions across 3,563 edges / 1,437 conversations**). `36,232` profanity docs dropped (`0` profanity tokens emitted across all 18 arms). `132` Tang 8-word shingle collisions dropped across all 28 stories (`39,508` shingles -> **`0` post-filter collisions**; docs separated by `EOS_ID`). `WT-103 CC_dirJW_50K` (`cc_dirjw_p05_80st_s911.npz`) is loaded strictly AFTER saving `k3_conv_cc_dirjw_256d.npz` (`build_k3:329, 344`) solely for diagnostic CKA (`0.4288`) / RSA (`0.5701`), guaranteeing **`0.0%` text overlap** with BOTH brain manifold and voice. | **PASS** |
| **`det_verb_glitches` & K2 bug fixes** | `run_pilot_k3:1488–1489` calls `compute_independent_prose_metrics` (`d453_voice.py:640–674`) with the real key `pm["det_verb_glitches"]`. Direct probe verified `UnifiedConvAtlas50K` masks (`is_det=60`, `is_fin_aux=92`, `is_fin_verb=464`): `"The went home." -> 1.0`, `"A was running." -> 1.0`, `"My told me." -> 1.0`, `"The man was running." -> 0.0`, and all 90 hypothesis lines in `PILOT_K3_SPEECH_GALLERY.md` independently returned `0.0`. `WIKI_CLICHE_WORDS` deduplicated (`41/41` unique literals). | **PASS** |
| **Receipts, NaN/Inf, path leaks, gallery** | `0` NaN/Inf across JSON; `0` local path leaks across all 5 K3 artifacts; `18/18` gallery `SPOKE`/`ABSTAINED` tags match `tau_g_speak_train_median = 0.6372` exactly. | **PASS** |

---

## 2. Verified Empirical Ledger (3 Humans × 4 Sealed Unseen Test Stories, `n = 66` 20s Segments/Human)

### Core Decoding Proof (`k3_causal_lm_real` vs `Shifted` & `Severed`) — **SOLID**

| Human | Arm | `WT103-0%` `circ_z` (`p`) | `WT103-0%` `ws20` / `ws60` / `p60` / `10w` | `Conv256` `circ_z` (`ws20` / `ws60`) | `d463` `circ_z` | `Stem5 F1` | `Conv PPL` | `DetVG` / `Wiki` / `Prof` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **UTS01** (Native) | `k3_causal_lm_real` | **+4.84** (`0.002`) | `0.650 / 0.750 / 0.732 / 0.229` | **+3.58** (`0.655 / 0.700`) | **+3.77** | `0.0291` | `27.93` | `0.0 / 0 / 0` |
| | `k3_static_c0_real` | +4.19 (`0.002`) | `0.636 / 0.738 / 0.737 / 0.211` | +3.45 (`0.657 / 0.675`) | +3.49 | `0.0244` | `25.63` | `0.0 / 0 / 0` |
| | `k3_noc0_real` | +4.60 (`0.002`) | `0.640 / 0.713 / 0.661 / 0.233` | +4.22 (`0.644 / 0.725`) | +3.39 | `0.0229` | `26.29` | `0.0 / 0 / 0` |
| | `k3_causal_lm_shifted` | +0.70 (`0.255`) | `0.544 / 0.513 / 0.563 / 0.082` | +0.11 (`0.499 / 0.488`) | +0.48 | `0.0251` | `26.77` | `0.0 / 0 / 0` |
| | `k3_severed_voice` | -0.36 (`0.653`) | `0.487 / 0.525 / 0.482 / 0.099` | -1.97 (`0.453 / 0.450`) | -2.10 | `0.0260` | `19.07` | `0.0 / 0 / 0` |
| **UTS02** (0-Label Sync) | `k3_causal_lm_real` | **+4.70** (`0.002`) | `0.649 / 0.775 / 0.782 / 0.211` | **+3.89** (`0.681 / 0.888`) | **+4.25** | `0.0258` | `26.74` | `0.0 / 2 / 0` |
| | `k3_static_c0_real` | +3.21 (`0.002`) | `0.600 / 0.700 / 0.705 / 0.179` | +3.09 (`0.618 / 0.700`) | +3.37 | `0.0192` | `25.67` | `0.0 / 2 / 0` |
| | `k3_noc0_real` | +4.07 (`0.002`) | `0.654 / 0.800 / 0.716 / 0.158` | +3.77 (`0.639 / 0.713`) | +3.75 | `0.0229` | `26.10` | `0.0 / 1 / 0` |
| | `k3_causal_lm_shifted` | +0.27 (`0.413`) | `0.508 / 0.525 / 0.490 / 0.074` | +0.47 (`0.513 / 0.525`) | +0.88 | `0.0146` | `25.03` | `0.0 / 1 / 0` |
| | `k3_severed_voice` | +1.07 (`0.156`) | `0.512 / 0.525 / 0.579 / 0.115` | -0.22 (`0.471 / 0.500`) | +0.32 | `0.0276` | `19.08` | `0.0 / 0 / 0` |
| **UTS03** (0-Label Sync) | `k3_causal_lm_real` | **+4.40** (`0.002`) | `0.628 / 0.775 / 0.690 / 0.191` | **+3.82** (`0.683 / 0.788`) | **+2.59** | `0.0205` | `25.22` | `0.0 / 0 / 0` |
| | `k3_static_c0_real` | +4.18 (`0.002`) | `0.652 / 0.688 / 0.690 / 0.230` | +3.38 (`0.666 / 0.763`) | +3.01 | `0.0289` | `26.24` | `0.0 / 0 / 0` |
| | `k3_noc0_real` | +4.01 (`0.002`) | `0.657 / 0.700 / 0.663 / 0.203` | +2.80 (`0.619 / 0.725`) | +2.72 | `0.0269` | `25.39` | `0.0 / 0 / 0` |
| | `k3_causal_lm_shifted` | -0.88 (`0.810`) | `0.479 / 0.475 / 0.458 / 0.089` | -0.96 (`0.477 / 0.413`) | -0.83 | `0.0235` | `25.61` | `0.0 / 0 / 0` |
| | `k3_severed_voice` | -0.04 (`0.529`) | `0.514 / 0.450 / 0.518 / 0.088` | -0.28 (`0.509 / 0.475`) | -0.98 | `0.0199` | `18.46` | `0.0 / 0 / 0` |

- **Paired Wilcoxon `CausalLM Real > Shifted`:** Significant **3/3 humans across ALL 3 semantic spaces** (`WT103-0%`: `p = 0.00421 / 0.00471 / 0.02330`; `Conv256`: `p = 0.00945 / 0.00112 / 0.00322`; `d463`: `p = 0.00702 / 0.00654 / 0.03267`). Notably, `noC0 Real > Shifted` misses `p < 0.05` on `WT103-0%` for **0/3 humans** (`p = 0.0622 / 0.0883 / 0.1987`), demonstrating lower variance / stronger Real-vs-Shifted separation under `CausalLM`.
- **Wiki-cliché audit:** Only benign everyday words (`"chart"`, `"county"`, `"species"` on `UTS02`, `0` on `UTS01`/`UTS03`), eliminating K1/K2 Wikipedia boilerplate.

---

## 3. P1 Caveats (Must Be Disclosed Prominently — Do NOT Overstate)

### P1-1. `voluntary_g_speak_abstention` FAILS Raw Accuracy Lift & Suffers from FoldCore Temporal Warm-Up Confound
- **Raw `real_brain` lift fails on `3/3` humans:**
  - `UTS01`: **NEGATIVE across all 3 semantic spaces** (`WT103-0% -0.0356, mw_p=0.8409, rho=-0.135`; `Conv256 -0.0902, mw_p=0.9752, rho=-0.180`; `d463 -0.0212, mw_p=0.7254`). All **6/6** `UTS01` examples in `PILOT_K3_SPEECH_GALLERY.md`—including Top-1 (`+0.790`), Top-2 (`+0.778`), and Top-3 (`+0.763`)—are marked `ABSTAINED`.
  - `UTS02`: tiny non-significant positive lift (`WT103-0% +0.0048, mw_p=0.4370`; `Conv256 +0.0107, mw_p=0.4111`; `d463 +0.0213, mw_p=0.2543`).
  - `UTS03`: tiny non-significant positive lift (`WT103-0% +0.0086, mw_p=0.5000`; `Conv256 +0.0260, mw_p=0.2268`; `d463 +0.0481, mw_p=0.1251`).
- **Root cause diagnosed directly in code & telemetry (Calibration Mismatch + BOLD HRF Autocorrelation Warm-Up):**
  1. `calibrate_k3_sensory_on_train_only` (`run_pilot_k3:504–524`) fits `sensory_grounding_floor = 0.2794` / `ceil = 0.6208` strictly against the **static `M=256` attractors** (`train_h_peak_mean = 0.4149`), whereas `tau_g_speak_train_median = 0.6372` (`526–549`) is fit with `use_causal_foldcore=True`.
  2. When FoldCore runs online (`run_pilot_k3:675–690`), it folds 10s BOLD-HRF + EMA-smoothed brain windows as cold pages. Because fMRI BOLD has strong 6–10s local temporal autocorrelation, the current brain state `u_ema[t]` immediately self-matches its own just-folded cold page (`cold_lit_tr_frac = 81.0% / 86.8% / 87.6%`), rocketing `h_peak_mean` from `0.416–0.434` (`static_c0_specificity`) to **`0.693–0.731`** (`causal_foldcore_wep_specificity`) and `sensory_specificity_mean` from `1.22` to **`1.58–1.67`** (blowing past `ceil = 0.6208` and saturating `d_clean = 76.7%–83.1%`).
  3. Consequently, `g_speak` tracks **elapsed story time / FoldCore warm-up** rather than semantic alignment: every `0s–20s` gallery segment has `g_speak = 0.000` (`UTS01 Median-2`, `UTS03 Median-2`), while later segments jump to `0.72–0.96`. Crucially, because circularly shifted real fMRI retains identical local BOLD autocorrelation, **`shifted_brain_control` fires `g_speak >= tau` EVEN MORE OFTEN than `real_brain` on all 3 humans** (`32 vs 30`, `42 vs 41`, `40 vs 37` spoken segments)!
- **Diff-in-Diff (`real_lift - shifted_lift`) is unvalidated:** Although positive 3/3 on `WT103-0%` (`+0.0189 / +0.0273 / +0.0573`) and `d463` (`+0.0584 / +0.0580 / +0.0658`), it is **negative on `UTS01` `Conv256` (`-0.0151`) and `WT103-0%` Spearman rho (`-0.0111`)**, is driven largely by negative shifted-control lifts (`-0.0545 / -0.0225 / -0.0487`), and `eval_g_speak_abstention_with_did` (`1575–1581`) computes **no interaction p-value or bootstrap CI**. **Grade: `INCONCLUSIVE / WARM-UP CONFOUNDED`.**

### P1-2. `CausalLM` vs `StaticC0` Is Confounded by External `w_story`, and Direct `CausalLM` Gains Over `StaticC0`/`noC0` Are Mixed & Mostly Non-Significant
- **Ablation confound (`run_pilot_k3:2060–2071`):** `k3_causal_lm_real` enables BOTH `living-mind`'s internal `FoldCore + W_ep` (`use_causal_foldcore=True`) **AND** the voice decoder's external causal segment-EMA `v_story_ema` (`w_story = 0.10`, `decode_story_set:1605–1629`), whereas `k3_static_c0_real` disables BOTH (`use_causal_foldcore=False`, `w_story = 0.0`). Thus the single significant `CausalLM > StaticC0` gain (`UTS02`: `WT103-0% +0.0335, p=0.01047`; `Conv256 +0.0436, p=0.01912`; `d463 +0.0317, p=0.02050`) cannot be attributed cleanly to `FoldCore + W_ep` alone without a matched `w_story` ablation arm.
- **Direct paired comparisons are modest and heterogeneous:**
  - `CausalLM vs noC0`: positive mean cosine diff 3/3 on `WT103-0%` (`+0.0199 / +0.0132 / +0.0138`), **but `0/3` reach `p < 0.05`** (`p = 0.1094 / 0.2188 / 0.2481`), and **loses on `Conv256` mean cosine on 2/3 humans** (`UTS01 -0.0197, p=0.8459`; `UTS03 -0.0084, p=0.6361`; `UTS02 +0.0036, p=0.1987`).
  - `CausalLM vs StaticC0`: wins significantly on `UTS02` (`p = 0.010–0.021`), trends positively on `UTS01` `WT103-0%` (`+0.0182, p=0.0867`, slight losses on `Conv256 -0.0044`, `d463 -0.0043`), and **loses slightly across all 4 metrics on `UTS03`** (`WT103-0% -0.0044, p=0.4818`; `Conv256 -0.0018, p=0.4986`; `d463 -0.0094, p=0.5709`; `stem5_f1 -0.0084, p=0.9379`), though `CausalLM` retains higher `circ_z` and `within_story_2way_60s` (`75.0 / 77.5 / 77.5%` vs `73.8 / 70.0 / 68.8%`) on 3/3 humans.

### P1-3. Raw `mean_cos` in `WT103-0%` and `d463` Is Confounded by Centroid Anisotropy (`k3_severed_voice > k3_causal_lm_real`!)
- `K3MultiManifoldEvaluator.__init__` (`run_pilot_k3:1300–1301`) centers `WT103-0%` by `mean(wt103_atlas.Z_concat[:5000])`—which averages raw GPT-2 BPE token IDs `0..4999` (including all 256 raw single-byte tokens and subwords; only `3,858/5,000` are `>=3`-char alpha words), NOT the narrative/spoken centroid.
- Consequently, generic conversational boilerplate (`k3_severed_voice`) has **HIGHER raw `mean_cos` than `k3_causal_lm_real` on all 3 humans** in BOTH `WT103-0%` (`0.5508 / 0.5655 / 0.5675` vs `0.5136 / 0.5124 / 0.5057`) and `d463` (`0.3768 / 0.3948 / 0.3936` vs `0.3683 / 0.3815 / 0.3499`), because `circ_null_mean` sits at `0.554–0.568` for severed vs `0.447–0.453` for real (`circ_z ≈ 0` vs `+4.40..+4.84`). Only **null-adjusted metrics** (`circ_z`, `mean_cos - circ_null_mean`, 2-way/10-way identification, and paired Real-vs-Shifted Wilcoxon) are valid; raw `mean_cos` must never be compared against `severed_voice`.

### P1-4. `config.py:103` Overstates `sensory_specificity_weight=0.0` as "Bit-Exact K2 Behavior", and `organism.py` Retains `C^0` Clips
- Default `sensory_grounding_enabled=False` IS bit-exact with `v0.2.0`/K2 default.
- However, when `sensory_grounding_enabled=True` and `sensory_specificity_weight=0.0`, `living_mind/thought_n2.py:226–229` unconditionally replaces K2's piecewise-linear `np.clip` with `C^infty` `smooth_sigmoid(3.2 * (g - mid) / half)` (giving `0.0392` vs `0.0` at `floor` and `0.9608` vs `1.0` at `ceil`). Thus `config.py:103`'s docstring `(default 0.0 = bit-exact K2 behavior)` is accurate only for `organism.py`'s `entity_grounding` scalar, not end-to-end K2 output.
- Likewise, while `thought_n2.py:228` genuinely eliminated its own `np.clip` kink, `living_mind/organism.py:605–618` still contains hard `C^0` clamps (`min(max(cue_amp, 0.0), 1.5)`, `np.clip(phase_coherence_hint, 0.0, 1.0)`, `np.clip(..., 0.0, 1.5)`), and `thought_n2.py:262–263` retains pre-existing `v0.2.0` `min(max(...))` clips on `d_confab`/`d_clean` (plus `h_peak` / `runner_up_margin` order-statistic kinks).

### P1-5. Lexical `stem5_f1` Remains Near Floor & `det_verb_glitches == 0.0` Does Not Imply Error-Free Prose
- `stem5_f1` is `0.0291 / 0.0258 / 0.0205` (beats `Shifted` at `p < 0.05` only on `UTS02` `p = 0.0386`, NOT `UTS01` `p = 0.3502` or `UTS03` `p = 0.7580`; comparable to `severed_voice` `0.020–0.028`). K3 decodes **semantic narrative trajectory geometry**, NOT verbatim words.
- Although `det_verb_glitches == 0.0` is genuine and verified, qualitative inspection of `PILOT_K3_SPEECH_GALLERY.md` reveals other non-`Det->FinV` artifacts that `det_verb_glitches` does not measure: truncated contractions (`"I was n."`, `"I could n."`, `"gon na"`), clause-final dangling adjectives (`"it wasn't a messy."`, `"leads to the wooden."`), subject-verb/auxiliary glitches (`"They weren't even know"`, `"They also doesn't"`), and unbanned bare `?` mid-segment (`run_pilot_k3:923` bans `tok.space_question_id`, missing bare `"?"`).

---

## 4. P2 Minor Notes

1. **P2-1 — Unit test cold-archive dedup blind spot (`wt-living-mind-bci-k3/tests/test_unified_spine.py:857–879`):** Because `m_fast=12` still has free slots (only 10 filled) when `write_episode_online(story_vec, ..., fold_to_cold=True)` runs, `story_vec` enters BOTH `K_fast[10]` and `dock.archive`; `organism.py:402` (`dot > 0.985`) immediately deduplicates the unfolded cold page, resulting in **`cold_cands = 0`** during the test. The physics is verified clean via direct `org.dock.fold_episode(...)` check (`max_err = 5.55e-16`), but the test should be updated to fold a cold-only page and assert `any(c["source"] == "cold" for c in ra["candidates"])`.
2. **P2-2 — In-sample vs LOSO `rms_u` asymmetry (`run_pilot_k3:1690–1692` vs `1934–1946`):** `UTS01` computes `rms_u = 0.0810` in-sample on `train24` (higher than OOS test norm), whereas `UTS02`/`UTS03` use proper 8-fold LOSO OOS RMS. Zero test leakage (purely conservative on `UTS01`), and partly explains why native `UTS01` has lower `g_speak` coverage (`45.5%`) than `UTS02` (`62.1%`) and `UTS03` (`56.1%`).
3. **P2-3 — Minor telemetry & dead-import hygiene:** `legacy_uncalibrated` logs `"sensory_specificity_weight": 0.65` in JSON (`run_pilot_k3:1997–2000` leaves the default `0.65` even though `sensory_grounding_enabled=False` ignores it); unused imports `row_unit_normalize` (`run_pilot_k3:109`) and `_unit_rows` (`build_k3_unified_conv_geometry.py:54`).
4. **P2-4 — Segment count documentation (`66` vs `58`):** `raw_stage3_continuous_check.seg20s_bag.n_segments = 58` (chunks TRs after `mask_a` filtering) vs `arms.*.n_segments = 66` (chunks full raw 10-TR grid keeping `>=3` content words). Valid, non-buggy, worth noting explicitly in documentation.

---

## 5. Recommended Next Steps (For Pilot K4 / Archival Framing)
1. **Archive Pilot K3 honestly as `MEASURED (Audited — PASS WITH MINOR CAVEATS)`:** Report the 3-human `0.0%`-WT-103 disjoint decoding proof (`circ_z = +4.40..+4.84`, `ws60 = 75.0%–77.5%`, Real > Shifted Wilcoxon `p = 0.004–0.023` across all 3 humans and all 3 spaces) alongside the **honest inconclusive/null results** on `voluntary_g_speak_abstention`, direct `CausalLM vs StaticC0/noC0` per-subject Wilcoxon, and floor-level `stem5_f1`.
2. **Fix FoldCore warm-up & calibration for K4:** Exclude self-matching cold pages within `< 20s` (hemodynamic refractory lag) from `entity_grounding` (or calibrate `floor`/`ceil` with FoldCore active and compute `g_speak` strictly against public `M=256` attractors while letting FoldCore assist `v_topic` recall!), and add a bootstrap CI / interaction p-value to `Diff-in-Diff`.
3. **De-confound `CausalLM` vs `StaticC0`:** Add `k3_static_c0_with_story_ema` (`w_story=0.10`) or `k3_causal_lm_no_story_ema` (`w_story=0.0`) so `FoldCore + W_ep` is isolated cleanly from external `v_story_ema`.
4. **Tighten `wt-living-mind-bci-k3` before merge:** Fix `config.py:103` wording, assert `cold_cands >= 1` in `test_v020_k3_c1_...`, and use OOS GCV predicted RMS for `UTS01`.
