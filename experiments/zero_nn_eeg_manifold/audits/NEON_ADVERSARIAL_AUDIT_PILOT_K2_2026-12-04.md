# Cold Adversarial Scientific Referee Audit: `Pilot K2`

**Date:** `2026-12-04`  
**Audited Worktree:** `wt-living-mind-bci-k2` (`feat/bci-snr-calibrated-voice-k2 @ 8cdcd89`, merge-base `5377f75`; `living-mind/` untouched on `main @ ed776ef4`)  
**Audited Scripts:** `build_k2_conversational_backbone.py`, `run_pilot_k2_conversational_living_mind_voice.py`  
**Audited Receipts:** `results_pilot_k2_conversational_living_mind_voice.json`, `PILOT_K2_SPEECH_GALLERY.md`, `cache/k2_corpora/k2_conversational_manifest.json`  
**Referee:** Independent Cold-Start Research Referee (`eeb206a1-9064-49ad-b996-6ca195143618`)  
**Verdict:** **`PASS WITH MINOR CAVEATS`** (`0` P0 blocking leakage/integrity failures; `1` real secondary-metric reporting bug [`det_verb_rate` key mismatch]; `5` substantive P1 empirical/methodological caveats; `5` P2 hygiene/polish notes; `0` NaNs/Infs; `0` local-machine path leaks).

---

## 1. P0 Audit (Blocking Integrity Checks) — **0 BLOCKERS**

1. **Git Isolation & Worktree Diff (`living-mind` vs `wt-living-mind-bci-k2`):**
   - `living-mind/` is completely clean (`0` dirty files) and untouched on `main @ ed776ef4` (`v0.3.0-dev`).
   - `wt-living-mind-bci-k2/` is clean on `feat/bci-snr-calibrated-voice-k2 @ 8cdcd89`, branched from merge-base `5377f75` (`v0.2.0-dev`). `git diff 5377f75..HEAD` touches strictly the 5 expected files (`+148 / -12` lines: `living_mind/config.py`, `living_mind/organism.py`, `living_mind/thought_n2.py`, `tests/test_unified_spine.py`, `FOUNDATION_PROOF_MANIFEST.json`).
   - All 9 core module SHA-256s in `FOUNDATION_PROOF_MANIFEST.json` and all 3 worktree SHA-256s in `results_pilot_k2_conversational_living_mind_voice.json` match disk 100%.
   - `ci/check_ast_invariants.py` passes (`0` violations); all 16 zero-arg tests in `tests/test_unified_spine.py` + `test_all_3_behavioral_gates_20_seeds` (`20/20` seeds) pass.
   - `sensory_grounding_enabled=False` preserves exact legacy v0.2.0 arithmetic (`organism.py:600-608`, `thought_n2.py:225-240`).
   - Independent 30-tick non-unit-amplitude `det(Q) = -1` reflection equivariance stress test (`sensory_grounding_enabled=True`) passed with **`max_err = 1.354e-14`** (`< 1e-13`).

2. **Zero Test-Story Leakage (Stage-2, Stage-1, LOSO `rms_u_cal_oos`, SNR Calibration, Prompts):**
   - Verified story set algebra against `stories_28_manifest.json`: `28` total, `train24 = 24`, `TEST_STORIES = 4` (`sweetaspie`, `againstthewind`, `myfathershands`, `thetiniestbouquet`), `CAL_STORIES = 8 ⊂ train24`, `CAL ∩ TEST = ∅`, `train24 ∩ TEST = ∅`.
   - **Stage-2 (`UTS01`, `run_pilot_k2:1486-1549,1713`):** `select_train_voxels`, SVD (`V_ka`), z-stats, `y_mu`, `W_lang` (`alpha_s2 = 13335.214`, interior), `W_gold_256`, `rms_train`, `rms_u_train` (`0.0791`) are all fit strictly on `train24`.
   - **Stage-1 (`UTS02`/`UTS03`, `run_pilot_k2:173-201,1742-1767`):** Full-cortex unsupervised SVD (`k=120`), z-stats, and GCV ridge (`UTS02 alpha_s1 = 3162.278`, `UTS03 alpha_s1 = 1778.279`, both interior) fit strictly on `CAL_STORIES` with zero `UTS02`/`UTS03` language labels and zero `TEST_STORIES`.
   - **LOSO `rms_u_cal_oos` (`run_pilot_k2:1750-1764`):** Computed strictly over `s_hold in CAL_STORIES` (`UTS02: 0.0190`, `UTS03: 0.0265`), zero test touch. *(Minor non-leakage caveat: `basis` SVD/z-stats and `alpha_s1` are fit once on all 8 `CAL_STORIES` rather than nested per LOSO fold, and `s2["W_lang"]` includes `CAL_STORIES` in `train24`; as a positive scalar gain only, this introduces zero test leakage.)*
   - **SNR Calibration (`run_pilot_k2:282-352,1718`):** `floor = 0.2518`, `ceil = 0.5639`, `tau_g_speak_train_median = 0.0276` calibrated strictly on `UTS01` `train24` (`tau` from `stories_sorted[:6]`).
   - **Prompts (`run_pilot_k2:994,1423-1480`):** Zero GT/prompt leakage; only 6 fixed universal English starters (`" I", " My", " She", " He", " We", " The"`).

3. **Conversational Corpus & Tang 8-Gram Overlap (`build_k2_conversational_backbone.py` & `k2_conversational_manifest.json`):**
   - `125,962` clean human docs (`77,509` Cornell Movie-Dialogs + `12,453` DialogSum + `36,000` pre-2018 WritingPrompts = `24,527,671` words, `30,664,753` BPE tokens).
   - Checked against all `39,508` unique 8-word shingles across all `28` Tang stories (`train + test`); `126` colliding docs dropped (`29 + 7 + 90`), leaving `0` post-filter 8-gram collisions by construction (`build_k2:147,164,186`).
   - `mkn4` and `disjoint` NPZ SHA-256s match manifest; word-count spot checks confirm `k2_disjoint_conv_manifold.npz` (`24,031,021` top-20k word counts = `97.98%` of `24,527,671`) aligns with `k2_conversational_mkn4.npz` (e.g., `kitchen: 2936 vs 2940`, `hospital: 2732 vs 2741`, `alzheimer: 55 vs 53`).

4. **Finiteness & Path Hygiene:**
   - **0 NaNs/Infs** across `results_pilot_k2_*.json`, `k2_conversational_manifest.json`, `k2_conversational_mkn4.npz`, and `k2_disjoint_conv_manifold.npz`.
   - **0 hardcoded local-machine path leaks** across all 10 audited scripts, receipts, gallery, and worktree files.

---

## 2. P1 Audit (Substantive Caveats & Closure Status of All 7 Pilot K1 P1s)

1. **[NEW P1 — REPORTING BUG] `det_verb_rate` is silently broken and hardcoded to `0.0` across all 18 arms (`run_pilot_k2:1322-1323` vs `d453_voice.py:671`):**
   - `compute_independent_prose_metrics()` returns key `"det_verb_glitches"` (integer count), NOT `"det_verb_rate"`.
   - `run_pilot_k2:1323` executes `pm.get("det_verb_rate", 0.0)`, silently recording `0.0` on every segment of every arm. Running the actual key on `PILOT_K2_SPEECH_GALLERY.md` immediately finds `5/24` non-zero hits (`det_verb_glitches=1`, `the+run`) on `k2_conv_severed_voice` alone, and numerous uncaptured syntax glitches appear in real-brain outputs (see P1-7). **Do NOT cite `det_verb_rate = 0.0` from this JSON.**

2. **P1-1 (`DisjointConv128` Independence Scope) — PARTIALLY CLOSED / SCOPED:**
   - Cleanly breaks circularity with Stage-2's WT-103 `CC_dirJW_50K` brain decoder (`0.0%` WT-103 text, whole-word vs BPE, `+-5` `cds=0.75` PPMI-SVD, `Linear CKA = 0.489`, `RSA r = 0.5446`), and `d463_4domain_85pct_wt103` is now honestly labeled.
   - **Critical caveat on `K2 vs K1` comparison:** `DisjointConv128` shares its exact 125,962-doc corpus with `k2_conversational_mkn4` (`w_wt=0.0`) AND `voice_conv`'s `mkn_conv.uni_raw >= 25` vocabulary filter (`run_pilot_k2:680`). While disclosed in `epistemic_disclosure` and properly controlled in `Real vs Shifted` / `circ_z` / `within_story_2way`, it produces a **`+0.097` to `+0.118` raw-cosine null-baseline shift** vs `k1_wt103_noc0_real` (`DisjointConv128` `circ_null_mean`: `0.272–0.280` for K2 vs `0.160–0.175` for K1; even no-brain `k2_conv_severed_voice` gets raw `mean_cos = 0.304–0.313 > K1 real 0.205–0.275`). Consequently, `paired_wilcoxon["k2_conv_noc0_vs_k1_wt103_noc0"]` (`p <= 5.1e-5` on `DisjointConv128`/`d463`) reflects **register baseline proximity, NOT superior brain-signal decoding**: on brain-above-null `DisjointConv128` metrics, `k1_wt103_noc0_real` actually edges out `k2_conv_noc0_real` on `UTS01` (`z: 5.61 vs 5.21`, `ws20: 0.7262 vs 0.6829`, `ws60: 0.7125 vs 0.6875`) and `UTS03` (`z: 5.91 vs 5.21`, `ws20: 0.6896 vs 0.6718`, `ws60: 0.7750 vs 0.6875`), while K2 beats K1 on `UTS02` (`z: 4.18 vs 2.45`, `ws20: 0.6264 vs 0.5865`, `ws60: 0.7375 vs 0.5500`).

3. **P1-2 (Strictly Within-Story vs Pooled 4-Story 2-Way) — CLOSED:**
   - Strictly separated and cleanly verified (`0%` cross-story foils in `within_story_2way_20s` and `within_story_2way_60s`; `ws60` has `80` strictly within-story pairs vs `380` pooled).
   - `k2_conv_c0_m256_real` stays strongly above chance across all 3 humans × 3 manifolds:
     - `UTS01`: `CC256` `ws20=0.7251`, `ws60=0.7875`, `z=+4.98` | `Disj` `ws20=0.6929`, `ws60=0.7500`, `z=+5.19` | `d463` `ws20=0.7417`, `ws60=0.8375`, `z=+5.23` (all `circ_p=0.002`).
     - `UTS02`: `CC256` `ws20=0.6807`, `ws60=0.7375`, `z=+4.03` | `Disj` `ws20=0.6641`, `ws60=0.7375`, `z=+3.97` | `d463` `ws20=0.6674`, `ws60=0.7250`, `z=+4.37` (all `circ_p=0.002`).
     - `UTS03`: `CC256` `ws20=0.7106`, `ws60=0.6875`, `z=+4.40` | `Disj` `ws20=0.6475`, `ws60=0.7250`, `z=+4.79` | `d463` `ws20=0.6408`, `ws60=0.6875`, `z=+4.15` (all `circ_p=0.002`).
   - All shifted & severed controls sit cleanly at chance (`ws20 = 0.4313–0.5366`, `circ_z = -2.21..+1.05`, all `p >= 0.144`).

4. **P1-3 (`M=256 C0` vs `noC0` Head-to-Head) — CLOSED (HONEST PARITY, NOT SUPERIORITY):**
   - Upgrading to `M=256` + residual mix (`0.45`, `w_c0=0.14`) removed K1's `M=48` accuracy drop, yielding statistical **parity** (`0/12` paired Wilcoxon tests reach `p < 0.05` across 3 humans × 4 metrics):
     - `UTS01`: `CC256` `+0.0009` (`33W/33L`, `p=0.400`), `Disj` `+0.0178` (`37W/29L`, `p=0.107`), `d463` `+0.0105` (`36W/30L`, `p=0.269`), `Stem5` `+0.0062` (`20W/15L/31T`, `p=0.095`).
     - `UTS02`: `CC256` `+0.0052` (`34W/32L`, `p=0.408`), `Disj` `+0.0014` (`38W/28L`, `p=0.333`), `d463` `+0.0119` (`35W/31L`, `p=0.130`), `Stem5` `-0.0023` (`15W/12L/39T`, `p=0.500`).
     - `UTS03`: `CC256` **`-0.0203`** (`27W/39L`, `p=0.901`), `Disj` `+0.0014` (`29W/37L`, `p=0.674`), `d463` `+0.0072` (`36W/30L`, `p=0.258`), `Stem5` `+0.0010` (`19W/17L/30T`, `p=0.422`).
   - Claim only non-inferiority / parity (small non-significant edge on `7/9` `ws20` and `6/9` `ws60`), NOT significant accuracy gain over `noC0`.

5. **P1-4 (Live `d_clean`/`g_speak` Activation & Voluntary Abstention Lift) — MECHANICALLY CLOSED, BEHAVIORALLY NULL & CONFOUNDED:**
   - **Mechanical activation succeeded across all 3 humans** (`legacy -> worktree`): `d_clean_fired_frac` `0.0 -> 32.4% / 32.5% / 24.7%`; `g_speak_mean` `0.0 -> 0.1477 / 0.1707 / 0.1220` (`max 0.922 / 0.910 / 0.846`); `pas_c0_mean = 0.7536 / 0.7510 / 0.7522` (`67.2%–70.3%` in `[0.60, 0.90]`, `30.6%–35.3%` in `[0.72, 0.85]`); speech coverage `60.6% / 65.2% / 47.0%`.
   - **Segment-level semantic abstention lift FAILS:**
     - `CC256` (`spoken - abstained`): `UTS01 = -0.0674` (`p=0.950`, `rho=-0.109`), `UTS02 = +0.0012` (`p=0.452`, `rho=-0.051`), `UTS03 = -0.0644` (`p=0.881`, `rho=-0.212`).
     - `DisjointConv128`: **0/3 humans reach significance** (`UTS01 = -0.0086 p=0.550`, `UTS02 = +0.0009 p=0.569`, `UTS03 = +0.0393 p=0.177`).
   - **Critical Shifted-Control Confound:** Even the nominally significant lifts on `stem5_f1` (`UTS01 +0.0309 p=0.0057`, `UTS03 +0.0214 p=0.0340`) and `UTS03 d463` (`+0.0781 p=0.0225`) **appear with nearly identical magnitude in `shifted_brain_control`** (`UTS01 shifted stem5_f1: +0.0228 p=0.0283`; `UTS02 shifted stem5_f1: +0.0189`; `UTS03 shifted stem5_f1: +0.0225 rho=+0.3567 p=0.0033`, `UTS03 shifted d463: +0.0859 p=0.0338`). High `h_peak` selects dense high-frequency generic attractor hubs, boosting random lexical/generic overlap even on time-shifted brains rather than true brain-grounding quality.

6. **P1-5 (Matched `shifted_noc0` & Paired Wilcoxon Across 3 Humans × 3 Manifolds) — CLOSED (1/18 BORDERLINE MISS):**
   - `C0 Real > C0 Shifted`: **9/9 significant (`p < 0.05`)** — `UTS01` (`p = 2e-6 / 0.0015 / 0.00026`), `UTS02` (`p = 0.00086 / 0.0420 / 0.0118`), `UTS03` (`p = 0.00010 / 0.0036 / 0.0110`).
   - `noC0 Real > noC0 Shifted`: **8/9 significant**, **1 miss** (`UTS02 d463`: `mean_diff = +0.0449`, `36W/30L`, `p = 0.0979`; `UTS02 Disj` is `p = 0.0493`).

7. **P1-6 (Length-Matched `Severed_Voice_Only`) — PARTIALLY CLOSED:**
   - Sentence count and token budget are now matched (2 consecutive 16-token halves + Pauli carry, `run_pilot_k2:1003-1019`).
   - Residual structural asymmetry: without brain drive (`delta_sem=0`), `Severed_Voice_Only` emits ~38% fewer content words (`8.29–8.41` vs `13.06–13.82`), much lower `conv_mkn4_ppl_mean` (`14.13–14.35` vs `37.63–45.81`), uses 1 deterministic starter/half (not best-of-6 inner-ear loop), and repeats verbatim boilerplate across stories/subjects (e.g., `PILOT_K2_SPEECH_GALLERY.md` L14 == L80 verbatim). Keep Shifted controls as the strictly matched primary negative control.

8. **P1-7 (Readability, Grammar Glitches, Profanity, `Stem5_F1` Ceiling) — HONEST REGISTER GAIN, SEVERE LITERAL-FIDELITY LIMITS:**
   - Real register improvement: `conv_mkn4_ppl_mean` drops ~4× (`37.6–44.5` vs `156.0–203.5` for K1) and Wiki clichés drop to `0` (vs `5 / 0 / 5`).
   - Unedited gallery reveals pervasive syntax/agreement glitches (`"The like a thin layer"` L10, `"forced to sufficient"` L26, `"make a quick sorted"` L27, `"door slides gate"` L50, `"I wears a suit"` L66, `"My yet, but"` L100, `"will let you couldn't help"` L100, `"The gazed at"` L109, `"I resigning"` L117, `"My myself and sorry"` L124, `"The too good"` L143, `"I says"` L143, `"call him a sentences"` L166, `"The here"` L183, `"I ain's"` L185).
   - Unfiltered Movie-Dialogs/WritingPrompts introduces profanity/adult words into unedited real-brain speech (`"bitch"` L42/43, `"prostitute"` L66, `"damn"` L143/191, `"shit"` L182; plus `"shit"` L29, `"damned"` L127 in Shifted).
   - `Stem5_F1` ceiling remains **`0.0281–0.0403`** (`2.8%–4.0%`, vs shifted `0.0215–0.0282`; **null on `UTS02`** `p=0.463 / 0.310` where `Severed_Voice_Only` `0.0325` beats both real arms; borderline on `UTS03 C0` `p=0.054`). Qualitative meaning is coarse semantic-neighborhood drift, not literal English decoding.

---

## 3. P2 Audit (Hygiene & Polish)

1. **Cornell Movie-Dialogs reverse turn order (`build_k2_conversational_backbone.py:137-143`):** `movie-corpus/utterances.jsonl` stores replies before roots (`L1045 -> L1044`, `L985 -> L984`, `L925 -> L924`), so joining in file order reverses turn-to-turn transitions across `3.37M` words (`13.7%` of corpus).
2. **`--dev-only` RMS dimension bug (`run_pilot_k2:1667,1674,1676`):** Passes 256D `s2["rms_train"]` instead of 128D `s2["rms_u_train"]` into 128D `U_tr22`/`U_dev` (sealed Mode B at lines 1718, 1822, 1826 correctly uses 128D `rms_u_train` / `human_rms_u[sub]`).
3. **Cached manifold reuse & docstring precision (`build_k2:212,216,269-272`):** `k2_disjoint_conv_manifold.npz` was reused from an earlier cache; docstring claims symmetric shifted PPMI while code computes asymmetric `cds=0.75`-smoothed PPMI.
4. **Dead parameters, duplicate literals & comment drift (`run_pilot_k2`):**
   - `build_stage2_native_uts01` (L1486) has 2 unused parameters: `eval_stories`, `atlas_wt`.
   - `WIKI_CLICHE_WORDS` (L127-135) duplicates `"census"` (`41` unique entries).
   - L1255 comment says `(500 deterministic draws)` while code executes `66 * 10 = 660` draws.
   - L1994 logs `git_base_head: "8cdcd89"` (worktree `HEAD`, not merge-base `5377f75`); L1998 hardcodes `"main_living_mind_untouched": True` without checking git.
   - `wt-living-mind-bci-k2` `thought_n2.py:227` `np.clip` is piecewise-linear ($C^0$), not $C^1$ smooth (`config.py:99`), and branch needs rebase from `5377f75` onto `ed776ef` before any future merge.
5. **Gallery-to-JSON parity (`PILOT_K2_SPEECH_GALLERY.md`):** **PASS.** All 24 gallery entries match `tau_g_speak_train_median = 0.0276` `SPOKE`/`ABSTAINED` tags, monotonic `Top-1..Worst-1` ordering, and `TEST_STORIES` membership.
