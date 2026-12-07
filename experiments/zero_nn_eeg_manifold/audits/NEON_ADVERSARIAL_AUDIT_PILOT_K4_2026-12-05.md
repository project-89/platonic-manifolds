# Verbatim Cold Adversarial Referee Audit — Pilot K4 (`Public-Only Grounding + Wave 3A M=2,048 C0 + De-Confounded 2x2 Ablation on Living Mind v0.5.6-dev @ 021ee48`)

- **Date:** 2026-12-05
- **Audited Artifacts:**
  - `platonic-manifolds/experiments/zero_nn_eeg_manifold/run_pilot_k4_public_grounding_scaled_c0_living_mind.py`
  - `platonic-manifolds/experiments/zero_nn_eeg_manifold/results_pilot_k4_public_grounding_scaled_c0_living_mind.json`
  - `platonic-manifolds/experiments/zero_nn_eeg_manifold/PILOT_K4_SPEECH_GALLERY.md`
  - Isolated read-only worktree `wt-living-mind-bci-k4` (`021ee480122f7c5a87a77e74a96217506718e6d0`, clean)
- **Round 1 Verdict:** `HOLD` (`1` P0 blocker `P0-1`: gallery misindexing on 15/18 entries; JSON metrics 100% uncorrupted + `4` P1 scientific caveats + `3` P2 notes)
- **Round 2 Final Verdict:** **`PASS WITH MINOR CAVEATS`** (`P0-1`, `P2-1`, and `P2-3` cleanly closed; `18/18` gallery parity verified with `max |recomputed - reported| = 0.00049` and `0/27` JSON metric drift; all `P1-1`–`P1-4` honest empirical bounds and null results preserved transparently in JSON and on the record)

---

## Round 2 (Final Sign-Off — Verbatim)

# Cold Adversarial Referee R2 Verification — Pilot K4 (`P0-1` Closure & Transparency Audit)

**Official R2 Verdict: `PASS WITH MINOR CAVEATS`**
- **`P0-1` Status: CLEANLY CLOSED.** Regenerated `PILOT_K4_SPEECH_GALLERY.md` achieves **`18/18` exact cosine, story, span, rank, and `g_speak` gate parity** under independent recomputation from disk, backed by a hard runtime parity guard (`run_pilot_k4_public_grounding_scaled_c0_living_mind.py:1896-1951`, `:2453-2466`).
- **`P2-1` & `P2-3` Status: CLOSED.** `P1-1` (Simpson's Paradox & non-independence) is now transparently quantified inside the sealed JSON artifact itself.
- **Preserved Scientific Record (`P1-1`–`P1-4`, `P2-2`):** All R1 scientific caveats remain on the record as honest Pilot K4 empirical boundaries and Pilot K5 design targets (zero overclaiming permitted).

---

## 1. Independent `18/18` Gallery Parity Verification (`P0-1` CLOSED)

Independently recomputed `WT103-0%-Overlap cos` directly from `PILOT_K4_SPEECH_GALLERY.md` (`Ground Truth` vs `K4 Causal LM w_story=0.10 Real`) against `PurePhysics50KAtlas`:

| Subject | Rank Label | Story & Span | Reported `cos` | **Recomputed `cos`** | `|Err|` | `g_speak` -> Gate (`tau=0.0824`) | Status |
|---|---|---|---:|---:|---:|---|---|
| UTS01 | Top-1 | `sweetaspie 20s-40s` | `+0.883` | `+0.8833` | `0.00025` | `0.135` -> SPOKE | **EXACT** |
| UTS01 | Top-2 | `sweetaspie 0s-20s` | `+0.824` | `+0.8243` | `0.00031` | `0.510` -> SPOKE | **EXACT** |
| UTS01 | Top-3 | `sweetaspie 100s-120s` | `+0.814` | `+0.8142` | `0.00016` | `0.152` -> SPOKE | **EXACT** |
| UTS01 | Median-1 | `myfathershands 120s-140s` | `+0.528` | `+0.5281` | `0.00010` | `0.161` -> SPOKE | **EXACT** |
| UTS01 | Median-2 | `againstthewind 240s-260s` | `+0.528` | `+0.5276` | `0.00040` | `0.054` -> ABSTAINED | **EXACT** |
| UTS01 | Worst-1 | `sweetaspie 60s-80s` | `+0.221` | `+0.2211` | `0.00013` | `0.041` -> ABSTAINED | **EXACT** |
| UTS02 | Top-1 | `myfathershands 160s-180s` | `+0.797` | `+0.7974` | `0.00040` | `0.000` -> ABSTAINED | **EXACT** |
| UTS02 | Top-2 | `myfathershands 200s-220s` | `+0.792` | `+0.7922` | `0.00019` | `0.514` -> SPOKE | **EXACT** |
| UTS02 | Top-3 | `againstthewind 280s-300s` | `+0.787` | `+0.7867` | `0.00033` | `0.000` -> ABSTAINED | **EXACT** |
| UTS02 | Median-1 | `thetiniestbouquet 80s-100s` | `+0.473` | `+0.4728` | `0.00022` | `0.312` -> SPOKE | **EXACT** |
| UTS02 | Median-2 | `sweetaspie 160s-180s` | `+0.471` | `+0.4713` | `0.00025` | `0.000` -> ABSTAINED | **EXACT** |
| UTS02 | Worst-1 | `sweetaspie 200s-220s` | `+0.134` | `+0.1336` | `0.00040` | `0.285` -> SPOKE | **EXACT** |
| UTS03 | Top-1 | `thetiniestbouquet 180s-200s` | `+0.805` | `+0.8047` | `0.00035` | `0.000` -> ABSTAINED | **EXACT** |
| UTS03 | Top-2 | `myfathershands 220s-240s` | `+0.793` | `+0.7927` | `0.00033` | `0.000` -> ABSTAINED | **EXACT** |
| UTS03 | Top-3 | `myfathershands 140s-160s` | `+0.792` | `+0.7917` | `0.00034` | `0.196` -> SPOKE | **EXACT** |
| UTS03 | Median-1 | `myfathershands 300s-320s` | `+0.526` | `+0.5256` | `0.00038` | `0.174` -> SPOKE | **EXACT** |
| UTS03 | Median-2 | `thetiniestbouquet 40s-60s` | `+0.525` | `+0.5250` | `0.00000` | `0.000` -> ABSTAINED | **EXACT** |
| UTS03 | Worst-1 | `myfathershands 0s-20s` | `+0.104` | `+0.1035` | `0.00049` | `0.000` -> ABSTAINED | **EXACT** |

- **Summary:** `18/18` EXACT (`max |recomputed - reported| = 0.00049`, strictly within 3-decimal rounding limit `0.0005`), `0/18` gate mismatches, `3/3` strictly monotonic `Top-1 >= Top-2 >= Top-3 >= Median-1 >= Median-2 >= Worst-1` rank ordering, and JSON `gallery_parity_self_check = {"n_entries_checked": 18, "max_abs_wt103_cos_err": 0.0}` verified in code (`:1923-1951`, `:2565-2566`).
- **Prose hygiene on regenerated gallery:** `0/126` bare `"?"`, `0/126` orphan BPE contraction fragments (`20/126` hanging-clause period endings remain tracked under `P2-2`).

---

## 2. R1 Bit-for-Bit Continuity & New Diagnostic Field Verification

### 2.1 Zero-Drift Continuity vs R1 — **VERIFIED (`0/27` drifts)**
- All 27 audited R1 anchor values across `train_oos_calibration`, per-subject arms (`UTS01/02/03`), telemetry (`g_speak_mean`), paired Wilcoxon (`causal_lm_nostory_vs_noc0_real`, `causal_lm_nostory_vs_static_c0_matched`, `causal_lm_real_vs_static_c0_withstory_matched`), and pooled `g_speak` abstention (`real_lift`, `sh_lift`, `did_boot_p_greater`) are **bit-for-bit identical** (`0` drift; `total_runtime_s = 1780.38`).

### 2.2 Verification of New JSON Diagnostic Fields — **ALL EXACT (`0.000000` error)**
1. **`within_subject_cmh_and_simpson_decomposition` (`P1-1` transparently surfaced):**
   - Independently recomputed all 4 metrics × 2 conditions + 3 DiD fields from per-subject JSON blocks (`max error = 0.000000`).
   - Exact Kitagawa algebraic identity (`kitagawa_within_lift + kitagawa_between_simpson_bias == naive_pooled_lift`) holds to `<= 0.0001` rounding across all 8 cells:
     - **WT103-0%:** Real `CMH=+0.0428`, `Kitagawa_within=+0.0415 + between=+0.0013 = +0.0428`; Shifted `CMH=+0.0523`, `Kitagawa_within=+0.0552 + between=-0.0154 = +0.0398`; **`CMH DiD = -0.0095`**, **`3-human mean DiD = -0.0142`**, **`Kitagawa Simpson DiD bias = +0.0167`**.
     - **Conv256:** Real `CMH=+0.0371`, `Kitagawa_within=+0.0350 + between=+0.0073 = +0.0423`; Shifted `CMH=+0.0505`, `Kitagawa_within=+0.0502 + between=-0.0097 = +0.0405`; **`CMH DiD = -0.0134`**, **`3-human mean DiD = -0.0156`**, **`Kitagawa Simpson DiD bias = +0.0170`**.
     - **d463:** Real `CMH=+0.0561`, `Kitagawa_within=+0.0532 + between=+0.0019 = +0.0551`; Shifted `CMH=+0.0772`, `Kitagawa_within=+0.0765 + between=-0.0133 = +0.0632`; **`CMH DiD = -0.0211`**, **`3-human mean DiD = -0.0238`**, **`Kitagawa Simpson DiD bias = +0.0152`**.
   - Explicit non-independence note verified in `pooled_3human_n198["voluntary_g_speak_abstention"]["within_subject_cmh_and_simpson_decomposition"]["note"]`.
2. **`public_h_peak_mean` (`P2-3` CLOSED):**
   - Verified in `run_pilot_k4...:579,627-630,678` and JSON:
     - `UTS01`: `static_c0_public_only = 0.4805` vs `causal_foldcore_public_only_real`: `public_h_peak_mean = 0.4801` (all-candidate `h_peak_mean = 0.6705`).
     - `UTS02`: `static_c0_public_only = 0.4783` vs `causal_foldcore_public_only_real`: `public_h_peak_mean = 0.4779` (`h_peak_mean = 0.7548`).
     - `UTS03`: `static_c0_public_only = 0.4598` vs `causal_foldcore_public_only_real`: `public_h_peak_mean = 0.4590` (`h_peak_mean = 0.7355`).
   - Confirms cleanly that FoldCore's `+6.6%` to `+24.3%` `g_speak` increase under `PublicOnly=True` arises from cold-page recall entering `v_topic_out` / `k_rec_anchor` / `homeostat` (`P1-2`), NOT from `public_h_peak_mean`.
3. **`causal_lm_nostory_vs_shifted_w010` (`P2-1` CLOSED with honest key naming):**
   - Exact `mean_diff == mean_cos(nostory_real) - mean_cos(shifted)` verified across all `3 humans x 3 spaces`.
   - Achieves `p < 0.05` on **9/9 `(subject x semantic space)` pairs**:
     - `UTS01`: WT103 `+0.0781 (p=0.00429)`, Conv256 `+0.0702 (p=0.00413)`, d463 `+0.0835 (p=0.00054)`, Stem5 `+0.0159 (p=0.00476)`
     - `UTS02`: WT103 `+0.0367 (p=0.04741)`, Conv256 `+0.0530 (p=0.01909)`, d463 `+0.0520 (p=0.01029)`
     - `UTS03`: WT103 `+0.0588 (p=0.03507)`, Conv256 `+0.0559 (p=0.00453)`, d463 `+0.0582 (p=0.02402)`
     - Pooled `n=198` (anti-conservative): WT103 `+0.0579 (p=0.00015)`, Conv256 `+0.0597 (p=0.000011)`, d463 `+0.0646 (p=0.000006)`.
   - Directly confirms R1's diagnosis that `w_story=0.10` double-counting caused the weakened per-subject `Real > Shifted` Wilcoxon p-values in `k4_causal_lm_real` (while transparently flagging via `_w010` that the shifted comparator ran with `w_story=0.10`).

---

## 3. Hygiene & Worktree Isolation — **VERIFIED CLEAN**
- `wt-living-mind-bci-k4`: clean working tree, detached HEAD at exact `021ee480122f7c5a87a77e74a96217506718e6d0`; `3/3` SHA256s (`config.py`, `organism.py`, `thought_n2.py`) match `worktree_provenance`.
- `living-mind/`: clean working tree on `main` at `b08a242e4ba5feb8752409ab9048e3e137058089`, matching `worktree_provenance["main_living_mind_head_sha"] = "b08a242"` and `main_living_mind_clean_note = true` (zero mutation from K4).
- `NaN` / `Inf` in JSON: **`0`**. Local path leaks across JSON, Gallery, and Script: **`0`**. Unused imports in script: **`0`**.
- *(Optional cosmetic note, non-blocking: `epistemic_tier` in JSON currently reads `"MEASURED (Audited Pending Cold Referee)"` — may be noted in documentation as R2-audited `PASS WITH MINOR CAVEATS` without needing another 30-min re-run.)*

---

## 4. Final Disposition Ledger

| ID | R1 Status | R2 Status | Preserved Record / Pilot K5 Target |
|---|---|---|---|
| **P0-1** | BLOCKER | **CLOSED** | `18/18` gallery parity verified (`max_err=0.00049`), runtime guard active. |
| **P2-1** | MINOR | **CLOSED** | `causal_lm_nostory_vs_shifted_w010` logged (`9/9` per-subject `p < 0.05`); K5 should add a dedicated `w_story=0.0` shifted arm. |
| **P2-3** | MINOR | **CLOSED** | `public_h_peak_mean` logged alongside `h_peak_mean`. |
| **P1-1** | CRITICAL | **DOCUMENTED & PRESERVED** | CMH/Kitagawa decomposition & non-independence note now embedded in JSON (`CMH DiD` negative in all 3 spaces). |
| **P1-2** | CRITICAL | **OPEN FOR K5** | `g_speak` Diff-in-Diff null (`9/9` positive `sh_lift` via raw-cosine manifold centrality + residual cold-page coupling into `v_topic_out`/`homeostat`). K5: evaluate abstention on null-adjusted `excess_cos_i` and decouple `homeostat`/`SO(12)_self` from cold pages. |
| **P1-3** | MAJOR | **OPEN FOR K5** | Wave 3A `M=2,048 StaticC0` drives `72%–144%` of null-adjusted `excess_cos` gain over `noC0`; `FoldCore + W_ep` does not beat matched `StaticC0`; `w_story=0.10` double-counts past drag. K5: drop `w_story` when `FoldCore` is active. |
| **P1-4** | MAJOR | **OPEN FOR K5** | Opposite-sign cross-subject `rms_u` calibration bias (`UTS01` 18-vs-24-story CV vs `UTS02/03` non-nested LOSO SVD + in-sample `W_lang`). K5: nest `basis_b` SVD inside LOSO / equalize cross-subject RMS calibration. |
| **P2-2** | MINOR | **OPEN FOR K5** | `20/126` hanging-clause endings + BPE stem attractors (`sample_attractor_clusters_first8[6]`). |

**Sign-off:** Pilot K4 is **APPROVED (`PASS WITH MINOR CAVEATS`)** as a reproducible, leak-free, honest empirical baseline with `P0-1` cleanly closed and all negative/null findings (`FoldCore vs StaticC0`, `g_speak` Diff-in-Diff null, Simpson reversal) preserved transparently on disk.

---

## Round 1 (Initial Cold Audit That Caught `P0-1` — Verbatim)

# Cold Adversarial Referee Audit — Pilot K4 (`Public-Only Grounding + Wave 3A M=2,048 C0 + De-Confounded 2x2 Ablation on Living Mind v0.5.6-dev @ 021ee48`)

**Strict Verdict: `HOLD`**
- **Reason for `HOLD` (not `PASS`):** Confirmed **1 P0 artifact-integrity blocker (`P0-1`)**: `PILOT_K4_SPEECH_GALLERY.md` is silently misindexed on **15 of 18 (83.3%) entries** due to a sorted-vs-unsorted `TEST_STORIES` mismatch in `write_k4_gallery` (`run_pilot_k4_public_grounding_scaled_c0_living_mind.py:2325-2335`, `:1806-1843`).
- **Scope note on JSON metrics:** All quantitative metrics inside `results_pilot_k4_public_grounding_scaled_c0_living_mind.json` ARE **100% aligned, zero-test-leakage, zero-NaN, zero-path-leak, and cleanly worktree-isolated** — however, **4 major P1 scientific caveats (`P1-1`–`P1-4`)** strictly bound what Pilot K4 proves: (1) Wave 3A `M=2,048` static public `C0` accounts for **72%–144%** of the null-adjusted `excess_cos` gain over `noC0`, while `FoldCore + W_ep` fails to beat matched `StaticC0` in either 2x2 cell; (2) voluntary `g_speak` abstention fails Diff-in-Diff (`p = 0.47–0.60` naive, **negative in all 3 spaces after removing Simpson's Paradox**); (3) pooled `n=198` violates cross-human stimulus independence and suffers Simpson inflation from opposite-sign cross-subject `rms_u` calibration biases; and (4) `PublicOnly=True` reduces warm-up drift but still leaks cold-page recall into `g_speak` via `v_topic_out`, `k_rec_anchor`, and `step_continuous_homeostat`.

---

## 0. Blocker & Caveat Ledger

| ID | Severity | Finding | Exact Location |
|---|---|---|---|
| **P0-1** | **P0 BLOCKER** | `PILOT_K4_SPEECH_GALLERY.md` misindexes **15/18 (83.3%)** segments (errors up to `0.4895` cosine; wrong story, wrong `cos`, wrong `g_speak` / `SPOKE`/`ABSTAINED` tag, wrong Top/Median/Worst rank) because `arms_raw` is in unsorted `TEST_STORIES` order while `per_seg_wt103_0pct` and `seg_g_speak` are in `sorted(TEST_STORIES)` order. JSON metrics are **unaffected**. | `run_pilot_k4_public_grounding_scaled_c0_living_mind.py:1468,1653,1806-1843,2209,2325-2335`; `PILOT_K4_SPEECH_GALLERY.md` |
| **P1-1** | **P1 CRITICAL** | **Simpson's Paradox & Non-Independence in Pooled `n=198`:** Pooling 3 humans sharing the exact same 66 GT segments (4 stories) violates independence AND injects `+11%–23%` positive Simpson inflation into pooled `real_lift` while *deflating* `sh_lift` (`UTS01` 77.3% coverage vs `UTS02` 37.9% / `UTS03` 42.4%). Removing cross-subject Simpson confounding (within-subject CMH or 3-human mean) makes **Diff-in-Diff NEGATIVE in all 3 spaces** (`-0.0094` WT103, `-0.0134` Conv256, `-0.0212` d463). | `run_pilot_k4...:1598,2338-2358`; JSON `pooled_3human_n198` (`L2997-3322`) |
| **P1-2** | **P1 CRITICAL** | **`g_speak` Diff-in-Diff Null + `9/9` Positive `sh_lift` + Residual Cold-Page Coupling:** `shifted_brain_control` achieves positive `sh_lift` on **9/9 `(subject x space)` pairs** (`+0.0297` to `+0.0844`, reaching `mw_p=0.039` on `UTS03 d463`). Root causes: (a) raw non-null-subtracted cosine rewards conversational-cone centrality (`||mean(C)||=0.378`, simulated `corr(g_spec*snr, <u, Tang_GT_cent>) = +0.3415, p=9.8e-29`); (b) same-story `T/2` shift preserves story-level centrality; (c) `organism.py:861-919` still feeds cold-contaminated `n_lit`, `h_peak`, `v_topic_out`, and `k_rec_anchor` into `homeostat` and `SO(12)_self`, inflating `g_speak_mean` by `+6.6%` to `+24.3%` over `StaticC0_Pub` even when `PublicOnly=True`. | `wt-living-mind-bci-k4/living_mind/organism.py:823-919`; `thought_n2.py:283,358-365,410-431`; JSON `L234-333,1189-1288,2148-2247` |
| **P1-3** | **P1 MAJOR** | **2x2 Attribution & `w_story=0.10` Double-Counting Drag:** Under Lean Edge 10c (`excess_cos = mean_cos - circ_null_mean`), **72.4% (WT103)**, **94.9% (Conv256)**, and **143.8% (d463)** of `k4_causal_lm_nostory_real`'s gain over `noC0` comes from Wave 3A `M=2,048 StaticC0`, NOT `FoldCore + W_ep`. Pure `FoldCore` (`CausalLM_nostory` vs `StaticC0`) is non-significant (`p=0.104–0.292`) and **77%–158%** of its small raw gain is `circ_null_mean` centroid drift (`excess_cos` delta `+0.0023 / +0.0005 / -0.0035`; 10-way drops). Adding `w_story=0.10` double-counts past story drag (`v_story_ema` built from `V_c0` at `:1676` where `cold_lit = 79%–87%`), hurting `CausalLM` by `-0.0135 / -0.0098 / -0.0179` across all 3 humans while leaving `StaticC0` flat (`+0.0002`), causing `CausalLM` to lose to matched `StaticC0_withstory` (`-0.0038 / -0.0028 / -0.0108`) and weakening per-subject `Real > Shifted` Wilcoxon p-values (`UTS01 0.020`, `UTS02 0.144`, `UTS03 0.079`). | `run_pilot_k4...:1656-1678`; JSON `L335-755,1290-1715,2249-2670,2999-3180` |
| **P1-4** | **P1 MAJOR** | **Opposite-Sign Cross-Subject `rms_u` Calibration Bias (Not Test Leakage, Internal Calibration Flaw):** For `UTS02`/`UTS03` (`:2087-2109`), the 8-fold LOSO loop computes `rms_u_cal_oos` using `basis_b` (SVD fit on ALL 8 `CAL_STORIES` incl. `hold_s`), `fb_mu`/`fb_sd`, and `s2["W_lang"]` (fit on `train24` which *includes* all 8 `CAL_STORIES`), biasing `rms_u_cal_oos` HIGH relative to unseen `TEST_STORIES`. Conversely, `UTS01`'s 4-fold `rms_u_oos` (`0.0647`, 18-story folds) is biased LOW vs the full 24-story Stage-2 model. Result: a **3.4x `g_speak` cliff** (`UTS01 0.2737` vs `UTS02 0.0802` in `StaticC0_Pub`) despite near-identical `h_peak` (`0.4805` vs `0.4783`) and `spec` (`1.275` vs `1.247`). | `run_pilot_k4...:1751-1785,2087-2110`; JSON `L133-135,234-258,1089-1090,1189-1213` |
| **P2-1** | **P2 MINOR** | Missing `k4_causal_lm_nostory_real` vs `k4_causal_lm_shifted` (and missing `w_story=0.0` shifted control arm) in `paired_wilcoxon` (`:2253-2260`). | `run_pilot_k4...:2217-2260` |
| **P2-2** | **P2 MINOR** | `22/126` (`17.5%`) gallery hypothesis lines still end on hanging function words before forced period (`:1113-1114`, e.g., `"only a."`, `"over the."`, `"not like I have."`), and BPE stems slip into `M=2,048` attractors (e.g., JSON `sample_attractor_clusters_first8[6] = ["res", "str", "unf", "satisfying", "condesc"]`). | `run_pilot_k4...:430-438,1113-1114`; JSON `L77-83` |
| **P2-3** | **P2 MINOR** | Telemetry logs `h_peak_mean` from `rec["peak_coherence"]` (all candidates including cold: `0.6705 / 0.7548 / 0.7355`) rather than `thought_peak_coh` (public-only peak), obscuring the public-only resonance trace in `causal_foldcore_public_only_real`. | `run_pilot_k4...:625`; `organism.py:843,948` |

---

## 1. Leakage, Causality, & Worktree Isolation

### 1.1 Zero `TEST_STORIES` Leakage — **VERIFIED CLEAN**
- Verified `TEST_STORIES = ["sweetaspie", "againstthewind", "myfathershands", "thetiniestbouquet"]` (`run_pilot_j1_cross_human_manifold_alignment.py:76`) has **empty intersection** with `train24` (24 stories) and `CAL_STORIES` (8 stories, strictly a subset of `train24`).
- `build_stage2_native_uts01_with_oos` (`run_pilot_k4...:1751-1785`) and `_fit_stage2_core` (`:1696-1748`): voxel selection (`select_train_voxels`, `run_pilot_f4c_tang_preregistered_clean.py:272-297`), voxel mean `mu_v`, SVD `V_ka`, `fa_mu`/`fa_sd`, `y_mu`, GCV ridge `W_lang`, and whitening `W_gold_256` are fit strictly on `train24` (and inside 4-fold `tr_fold` splits). Zero `TEST_STORIES` touch.
- `calibrate_k4_sensory_on_train_oos` (`:692-775`): fits `sensory_grounding_floor = 0.3295`, `sensory_grounding_ceil = 0.6780` on all 24 `train24` 4-fold OOS predictions, and `tau_g_speak_train_median = 0.0824` on `stories_sorted[:8]` (8 `train24` OOS stories) under exact `public_only=True, M=2048, preset="v056_default"`. Zero `TEST_STORIES` touch.
- Stage-1 full-cortex dual-Gram sync (`:2084-2115`): `basis_b`, `fb_mu`, `fb_sd`, `W_b2a`, and 8-fold LOSO `W_lo` use strictly `CAL_STORIES` and `UTS01` fMRI features (`s2["feat_a_std"]`), with zero `TEST_STORIES` and zero `UTS02`/`UTS03` language labels. (See **P1-4** above regarding the *internal* non-nested SVD/Stage-2 bias in `rms_u_cal_oos`, which does not leak `TEST_STORIES` but distorts cross-subject amplitude scaling.)
- `build_conv_public_attractors` (`:423-464`): strictly `UnifiedConvAtlas50K` (`k3_unified_conv_manifest.json`: `wt103_token_overlap_pct = 0.0`, `tang_8gram_collisions_post_filter = 0`).

### 1.2 Strict Read-Before-Write Causality — **VERIFIED CLEAN**
- `run_k4_living_mind_stream` (`:552-689`): deep-copies `template_org` per story (`:566`, zero cross-story state persistence); at every tick `t`, updates causal `u_ema` (`:590-596`), **reads first** via `org.tick_recall_persistent_c0(...)` (`:599-604`), and **writes strictly after** (`:629-644`, folding 5-TR windows via `org.dock.fold_episode` and updating `W_ep` via `step_centered_ep_and_oja`).
- `decode_story_set` (`:1656-1678`): resets `v_story_ema` per story (`:1656`); reads `v_story_causal` from strictly prior segments `tr_end <= i0` (`None` on first segment, `:1660-1664`) before decoding `[i0:i1]` (`:1665-1674`), and only updates `v_story_ema` afterward (`:1675-1677`).
- HRF features (`make_hrf_lagged_features`, `run_pilot_f1_tang_fmri_zero_nn.py:117-137`) use standard Tang/Huth forward BOLD lags `(1, 2, 3, 4)` TRs (`2–8s` physiological hemodynamic response delay; no future text leakage).

### 1.3 Worktree Isolation & Provenance — **VERIFIED CLEAN**
- `wt-living-mind-bci-k4`: clean working tree (`git status --short` empty), detached HEAD at `021ee480122f7c5a87a77e74a96217506718e6d0`.
- `living-mind/`: clean working tree on `main` at `f5fcfbd5ab5b5a139b7d65b8a76857e7e47bfbac` (zero mutation).
- Hard runtime guard (`run_pilot_k4...:71-82`) inserts `wt-living-mind-bci-k4` at `sys.path[0]` and verifies `"wt-living-mind-bci-k4" in str(Path(living_mind.__file__).resolve())`.
- All 3 file SHA256 hashes in `worktree_provenance` (`config.py`, `organism.py`, `thought_n2.py`) match disk identically (`3/3`).

---

## 2. De-Confounded 2x2 Ablation & Pooled `n=198` Statistical Rigor

### 2.1 Non-Independence of Pooled `n=198` (`P1-1`)
- `pooled_3human_n198` concatenates `3 humans x 66 segments = 198` rows and runs paired Wilcoxon, Mann-Whitney U, and i.i.d. row bootstrap (`:1598`, `:2338-2358`).
- **Violation:** All 3 subjects listen to the **exact same 66 GT segments** from the **exact same 4 test stories**, and consecutive 20s segments are temporally autocorrelated via HRF overlap, `u_ema`, `FoldCore`, `SO(12)_self`, and `v_story_ema`. Effective independent stimulus count is at most `n = 66` segments (`4` story clusters), NOT `198` i.i.d. draws. All pooled `n=198` p-values are therefore **anti-conservative**.
- Verified per-subject support for `k4_causal_lm_nostory_real > k4_noc0_real` (`WT103 / Conv256 / d463`):
  - **UTS01:** `+0.0299 (p=0.02478)` / `+0.0078 (p=0.19688)` / `+0.0379 (p=0.00282)`
  - **UTS02:** `+0.0031 (p=0.54957)` / `+0.0064 (p=0.27091)` / `+0.0125 (p=0.37108)` (**null** across all 3 cosine spaces; only `stem5_f1` `+0.0129, p=0.00995`)
  - **UTS03:** `+0.0291 (p=0.01394)` / `+0.0310 (p=0.01644)` / `+0.0187 (p=0.10070)`
  - **Pooled `n=198` (anti-conservative):** `+0.0207 (p=0.00841)` / `+0.0151 (p=0.01934)` / `+0.0230 (p=0.00710)` — matches JSON exactly.

### 2.2 Exact 2x2 Attribution: Wave 3A `M=2,048` `C0` vs `FoldCore + W_ep` (`P1-3`)

3-human mean across `n=198` (showing both raw `mean_cos` and Lean Edge 10c null-adjusted `excess_cos = mean_cos - circ_null_mean`):

| Space | Arm | `mean_cos` | `circ_null` | **`excess_cos`** | `circ_z` | `ws20` | `ws60` | `p60` | `10way` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **WT103-0%** | `k4_noc0_real` | `0.4973` | `0.4454` | `+0.0519` | `+4.23` | `0.720` | `0.658` | `0.604` | `0.180` |
| **WT103-0%** | `k4_static_c0_real` (`w=0`) | `0.5081` | `0.4501` | `+0.0581` | `+4.15` | `0.719` | `0.692` | `0.646` | **`0.225`** |
| **WT103-0%** | `k4_causal_lm_nostory_real` (`w=0`) | **`0.5180`** | `0.4576` | **`+0.0604`** | `+4.25` | **`0.731`** | `0.708` | **`0.663`** | `0.198` |
| **WT103-0%** | `k4_static_c0_withstory_real` (`w=.1`) | `0.5083` | `0.4491` | `+0.0591` | `+4.33` | `0.710` | **`0.742`** | **`0.663`** | `0.223` |
| **WT103-0%** | `k4_causal_lm_real` (`w=.1`) | `0.5045` | `0.4462` | `+0.0583` | **`+4.39`** | `0.694` | `0.700` | `0.632` | `0.216` |
| **WT103-0%** | `k4_causal_lm_shifted` | `0.4602` | `0.4621` | `-0.0019` | `-0.15` | `0.503` | `0.425` | `0.453` | `0.101` |
| **Conv256** | `k4_noc0_real` | `0.4951` | `0.4392` | `+0.0560` | `+3.97` | `0.737` | `0.658` | `0.660` | `0.204` |
| **Conv256** | `k4_static_c0_real` (`w=0`) | `0.5049` | `0.4389` | `+0.0660` | `+4.17` | `0.735` | **`0.683`** | `0.663` | `0.219` |
| **Conv256** | `k4_causal_lm_nostory_real` (`w=0`) | **`0.5102`** | `0.4436` | **`+0.0665`** | **`+4.31`** | **`0.745`** | `0.642` | `0.651` | `0.218` |
| **Conv256** | `k4_static_c0_withstory_real` (`w=.1`) | `0.5032` | `0.4390` | `+0.0642` | `+4.16` | `0.720` | **`0.683`** | **`0.683`** | **`0.230`** |
| **Conv256** | `k4_causal_lm_real` (`w=.1`) | `0.5004` | `0.4368` | `+0.0635` | `+4.30` | `0.718` | **`0.683`** | `0.637` | `0.206` |
| **d463** | `k4_noc0_real` | `0.3626` | `0.3091` | `+0.0536` | `+3.44` | `0.689` | `0.592` | `0.575` | `0.205` |
| **d463** | `k4_static_c0_real` (`w=0`) | `0.3796` | `0.3144` | **`+0.0651`** | **`+3.92`** | `0.706` | **`0.683`** | **`0.633`** | **`0.237`** |
| **d463** | `k4_causal_lm_nostory_real` (`w=0`) | **`0.3857`** | `0.3241` | `+0.0616` | `+3.72` | **`0.718`** | `0.583` | `0.581` | `0.210` |
| **d463** | `k4_static_c0_withstory_real` (`w=.1`) | `0.3786` | `0.3189` | `+0.0598` | `+3.57` | `0.690` | `0.625` | `0.614` | `0.225` |
| **d463** | `k4_causal_lm_real` (`w=.1`) | `0.3678` | `0.3143` | `+0.0536` | `+3.42` | `0.687` | `0.600` | `0.586` | `0.200` |

**Exact Attribution Decomposition (`noC0 -> StaticC0 -> CausalLM_nostory`):**
- **Wave 3A `M=2,048 StaticC0` (`StaticC0 - noC0`):**
  - WT103-0%: raw `+0.0107`, **`excess_cos` `+0.0061`** (`72.4%` of total `excess_cos` gain!), `10way` `+0.045`.
  - Conv256: raw `+0.0097`, **`excess_cos` `+0.0100`** (`94.9%` of total `excess_cos` gain!).
  - d463: raw `+0.0169`, **`excess_cos` `+0.0115`** (`143.8%` of total `excess_cos` gain!), `ws60` `+0.092`, `p60` `+0.058`.
- **Adding `FoldCore + W_ep` at `w_story=0.0` (`CausalLM_nostory - StaticC0`):**
  - WT103-0%: raw `+0.0099 (p=0.1043 NS)`, **`excess_cos` only `+0.0023`** (`76.5%` of the `+0.0100` raw lift is `+0.0076` `circ_null_mean` centroid drift!), `10way` **drops** `-0.027`.
  - Conv256: raw `+0.0053 (p=0.2918 NS)`, **`excess_cos` only `+0.0005`** (`90.6%` is `+0.0047` null drift!).
  - d463: raw `+0.0061 (p=0.1191 NS)`, **`excess_cos` DROPS `-0.0035`** (null drifts `+0.0097`; `ws60` `-0.100`, `p60` `-0.053`, `10way` `-0.027`!).
- **Adding `FoldCore + W_ep` at `w_story=0.10` (`CausalLM_real - StaticC0_withstory`):**
  - Negative across all 3 spaces on BOTH raw cosine (`-0.0038 p=0.614` WT103; `-0.0028 p=0.586` Conv256; `-0.0108 p=0.934` d463) AND `excess_cos` (`-0.0008 / -0.0006 / -0.0062`).
- **Why `w_story=0.10` hurt `FoldCore` while leaving `StaticC0` flat:** In `decode_story_set:1676`, `v_story_ema` is built from `V_c0[i0:i1]`, which in `FoldCore` ALREADY reflects `78.8%–87.1%` cold-page recall from prior 10s story windows. Adding `w_story=0.10` double-counts past-story drag while diluting instantaneous `w_loc` + `w_win` (`w_sum: 1.04 -> 1.14`), reducing `CausalLM` on **9/9 `(subject x space)` pairs** (`-0.0120` to `-0.0219`), whereas `StaticC0_withstory - StaticC0_nostory` is flat (`+0.0002 / -0.0017 / -0.0009`).

### 2.3 Why K4 `Real > Shifted` Per-Subject Wilcoxon Weakened vs K3 (`UTS01 p=0.020`, `UTS02 p=0.144`, `UTS03 p=0.079` vs K3 `0.004/0.005/0.023`)
1. **`w_story=0.10` double-counting loss on `k4_causal_lm_real`** shaved `-0.012` to `-0.016` off WT103 cosine on all 3 humans.
2. **Higher `shifted` baseline under `M=2,048` + `v056_default`:** WT103 `shifted mean_cos` rose from K3 to K4 on all 3 humans (`UTS01 0.4437 -> 0.4523`, `UTS02 0.4319 -> 0.4666 [+0.0347!]`, `UTS03 0.4523 -> 0.4616`), tracking a `+0.019` to `+0.031` jump in `circ_null_mean` as 8x denser public attractors pull shifted trajectories closer to central everyday vocabulary.
3. **Genuine `UTS02` real-signal drop in K4:** `UTS02` WT103 `excess_cos` dropped from `+0.0593 (z=+4.70)` in K3 to `+0.0430 (z=+3.70)` in K4 (`k4_causal_lm_real`), shrinking the Real-minus-Shifted WT103 gap from `+0.0805` (K3) to `+0.0244` (K4). Note that within-story `circ_z` vs 500 circular shifts remains strongly positive on all 3 humans (`UTS01 z=+5.18`, `UTS02 z=+3.70`, `UTS03 z=+4.29`, all `circ_p=0.002`).
4. **`k4_causal_lm_nostory_real` vs `k4_causal_lm_shifted`:** Not logged in `paired_wilcoxon` (`P2-1`), and no `w_story=0.0` shifted arm was decoded. Mean WT103 gaps widen by `26%–50%` on every subject (`UTS01 +0.0781` vs `+0.0618`; `UTS02 +0.0367` vs `+0.0244`; `UTS03 +0.0588` vs `+0.0468`; 3-human mean `+0.0579` vs `+0.0443`), with `circ_z = +5.32 / +3.18 / +4.26` (`circ_p = 0.002`), though exact Wilcoxon p-values cannot be verified without serialized per-segment vectors.

---

## 3. Voluntary `g_speak` Abstention (`PublicOnly=True`), Diff-in-Diff Null, & Simpson's Paradox

### 3.1 Warm-Up Reduction — Verified, But Incomplete
- TR-level `g_speak_time_spearman_r` (`PublicOnly=False -> PublicOnly=True`):
  - `UTS01`: `+0.3664 -> +0.1973` (`+0.2730` at 20s segment level; `StaticC0_Pub` is also `+0.1973` due to `u_ema` zero-start ramp & `SO(12)_self` initial clearing).
  - `UTS02`: `+0.2031 -> +0.0690` (`+0.1164` seg level).
  - `UTS03`: `+0.0959 -> +0.0354` (`+0.0330` seg level; `shifted` still `+0.1959` TR / `+0.2719` seg).
- **Residual Cold-Page Coupling (`P1-2`):** In `wt-living-mind-bci-k4/living_mind/organism.py:823-919`, `PublicOnly=True` excludes cold pages from `entity_grounding`, `thought_peak_coh`, and `thought_runner_margin`, **but NOT from** `n_lit` (`:861`), `step_continuous_homeostat(..., coherence_peak=h_peak)` (`:888`), `recalled_vec=v_topic_out` (`:907` -> `g_mono` & `topic_cont` clearing in `thought_n2.py:358-365,429`), or `k_rec_anchor` (`:893` -> `q_dir`/`risk_dir`). Consequently, adding FoldCore under `PublicOnly=True` still raises `g_speak_mean` by **`+13.5%` on UTS01** (`0.2737 -> 0.3107`), **`+24.3%` on UTS02** (`0.0802 -> 0.0997`), and **`+6.6%` on UTS03** (`0.1335 -> 0.1423`).

### 3.2 Simpson's Paradox Decomposition — **CONFIRMED & FLIPS DIFF-IN-DIFF NEGATIVE (`P1-1`, `P1-4`)**
At shared `tau_train = 0.0824`, coverage is severely unbalanced across humans due to the opposite-sign `rms_u` calibration flaw (`P1-4`):
- `UTS01`: **`77.3%` spoken (`51/66`)**, `g_speak_mean = 0.3107` — AND **highest** real accuracy (`WT103 0.5141`, `Conv256 0.5196`, `d463 0.3808`), **lowest** shifted WT103 (`0.4523`)!
- `UTS02`: **`37.9%` spoken (`25/66`)**, `g_speak_mean = 0.0997` — AND **lowest** real WT103/Conv256 (`0.4910`, `0.4868`)!
- `UTS03`: **`42.4%` spoken (`28/66`)**, `g_speak_mean = 0.1423` — AND **lowest** real d463 (`0.3541`)!

Exact decomposition comparing naive pooled lift vs between-subject Simpson shift vs within-subject Cochran-Mantel-Haenszel (`CMH`) harmonic-`n` weighted lift and unweighted 3-human mean:

| Space | Cond | Per-Subject Lifts `[U01, U02, U03]` | Naive Pooled Lift | Pure Between-Subject **Simpson Bias** | **Within-Subject CMH Lift** | 3-Human Unweighted Mean |
|---|---|---|---:|---:|---:|---:|
| **WT103-0%** | Real | `[+0.0188, +0.0912*, +0.0134]` | `+0.0427 (p=0.028)` | **`+0.0053` (+12.4%)** | `+0.0428` | `+0.0411` |
| **WT103-0%** | Shifted | `[+0.0829, +0.0534, +0.0297]` | `+0.0397 (p=0.092)` | **`-0.0046`** | **`+0.0522`** | **`+0.0553`** |
| **WT103-0%** | **DiD (R-S)** | `[-0.0641, +0.0378, -0.0163]` | `+0.0030 (p=0.471)` | **`+0.0099` net bias!** | **`-0.0094` (NEG!)** | **`-0.0142` (NEG!)** |
| **Conv256** | Real | `[+0.0040, +0.0810*, +0.0187]` | `+0.0423 (p=0.019)` | **`+0.0098` (+23.2%!)** | `+0.0371` | `+0.0346` |
| **Conv256** | Shifted | `[+0.0543, +0.0373, +0.0591]` | `+0.0405 (p=0.054)` | **`-0.0024`** | **`+0.0505`** | **`+0.0502`** |
| **Conv256** | **DiD (R-S)** | `[-0.0503, +0.0437, -0.0404]` | `+0.0018 (p=0.482)` | **`+0.0122` net bias!** | **`-0.0134` (NEG!)** | **`-0.0156` (NEG!)** |
| **d463** | Real | `[+0.0168, +0.0807*, +0.0607]` | `+0.0552 (p=0.009)` | **`+0.0060` (+10.9%)** | `+0.0561` | `+0.0527` |
| **d463** | Shifted | `[+0.0714, +0.0736, +0.0844*]` | `+0.0633 (p=0.009)` | **`-0.0023`** | **`+0.0773`** | **`+0.0765`** |
| **d463** | **DiD (R-S)** | `[-0.0546, +0.0071, -0.0237]` | `-0.0081 (p=0.601)` | **`+0.0083` net bias!** | **`-0.0212` (NEG!)** | **`-0.0238` (NEG!)** |

*(Asterisks mark per-subject `mw_p < 0.05`: Real is significant ONLY on `UTS02`, while Shifted reaches `mw_p = 0.0392, rho = +0.2588, p = 0.0359` on `UTS03 d463`!)*

- **Takeaway:** Pooled raw `real_lift` (`p = 0.009–0.028`) is inflated `+11%–23%` by Simpson's Paradox (UTS01 supplies `49.0%` of spoken segments vs `16.0%` of abstained segments) AND driven solely by `UTS02` (`UTS01` & `UTS03` are null on WT103/Conv256). Worse, because Simpson bias flips sign on `shifted`, **removing the cross-subject Simpson confound pushes Diff-in-Diff NEGATIVE in all 3 spaces (`-0.0094 / -0.0134 / -0.0212`)**.

### 3.3 Root-Cause Diagnosis of `9/9` Positive `sh_lift`
Why does `g_speak` predict higher raw cosine on a half-story shifted brain control (`+0.030` to `+0.084` on all 9 subject×space pairs) even under `PublicOnly=True` + `w_spec=0.65`?
1. **Un-centered raw cosine rewards conversational-cone centrality:** Direct audit of the `M=2,048` attractors yields `||mean(C)|| = 0.3781`, `mean_pairwise_cos = +0.1425`, `max_offdiag = 0.9568`, while `TEST_STORIES` GT segments sit tightly around a shared everyday-narrative centroid (`cos_to_global_GT_cent = 0.752–0.824`; even brain-severed `k4_severed_voice` scores `mean_cos = 0.556` WT103!). Simulating 1,000 noisy varying-SNR conversational trajectories against the exact K4 `M=2,048` attractors gives **`Spearman(g_spec * snr, <u, Tang_GT_cent>) = +0.3415 (p = 9.81e-29)`**. High-`g_speak` segments (high amplitude + crisp attraction to the conversational cone) steer decoding toward mainstream everyday words that score higher raw cosine against *any* story segment, whereas low-`g_speak` segments drift into peripheral WritingPrompts fantasy/sci-fi vocabulary (`"orcs"`, `"goblins"`, `"skeletons"`, `"knight"`, `"gas lamps"`). Because `eval_g_speak_abstention_with_bootstrap_did` evaluates raw `cos(hyp_i, gt_i)` instead of per-segment `excess_cos_i` or 2-way rank, **manifold centrality creates a free `+0.04–0.08` lift on both Real and Shifted**.
2. **Same-story `T/2` shift preserves story identity:** `myfathershands` (`0.8208`) and `thetiniestbouquet` (`0.8240`) have higher narrative centrality than `sweetaspie` (`0.7524`), adding within-subject cross-story variance shared by Real and Shifted.

---

## 4. Prose Quality, Gallery Parity (`P0-1`), NaN/Inf, & Hygiene

### 4.1 `P0-1`: Exact Proof of `PILOT_K4_SPEECH_GALLERY.md` Corruption (Closed in R2)
Independent recomputation of `WT103-0%-Overlap cos` directly from R1 `PILOT_K4_SPEECH_GALLERY.md` (`Ground Truth` vs `K4 Causal LM w_story=0.10 Real`) confirmed **15/18 entries were scrambled** — ONLY the 3 `thetiniestbouquet` entries (4th in both unsorted `TEST_STORIES` and `sorted(TEST_STORIES)`) matched:

| Subject | Rank Label | Printed Story & Span | Reported `cos` | **Actual `cos`** | Error | Status |
|---|---|---|---:|---:|---:|---|
| UTS01 | Top-1 | `myfathershands 60s-80s` | `+0.883` | `+0.6347` | `-0.2483` | **MISALIGNED** |
| UTS01 | Top-2 | `myfathershands 40s-60s` | `+0.824` | `+0.7880` | `-0.0360` | **MISALIGNED** |
| UTS01 | Top-3 | `myfathershands 140s-160s` | `+0.814` | `+0.6226` | `-0.1914` | **MISALIGNED** |
| UTS01 | Median-1 | `againstthewind 160s-180s` | `+0.528` | `+0.4840` | `-0.0440` | **MISALIGNED** |
| UTS01 | Median-2 | `sweetaspie 240s-260s` | `+0.528` | `+0.3585` | `-0.1695` | **MISALIGNED** |
| UTS01 | Worst-1 | `myfathershands 100s-120s` | `+0.221` | `+0.6270` | `+0.4060` | **MISALIGNED** |
| UTS02 | Top-1 | `againstthewind 200s-220s` | `+0.797` | `+0.3231` | `-0.4739` | **MISALIGNED** |
| UTS02 | Top-2 | `againstthewind 240s-260s` | `+0.792` | `+0.4249` | `-0.3671` | **MISALIGNED** |
| UTS02 | Top-3 | `sweetaspie 280s-300s` | `+0.787` | `+0.4205` | `-0.3665` | **MISALIGNED** |
| UTS02 | Median-1 | `thetiniestbouquet 80s-100s` | `+0.473` | `+0.4728` | `-0.0002` | EXACT |
| UTS02 | Median-2 | `myfathershands 200s-220s` | `+0.471` | **`+0.7922`** | `+0.3212` | **MISALIGNED** (true Top-2!) |
| UTS02 | Worst-1 | `myfathershands 240s-260s` | `+0.134` | `+0.4622` | `+0.3282` | **MISALIGNED** |
| UTS03 | Top-1 | `thetiniestbouquet 180s-200s` | `+0.805` | `+0.8047` | `-0.0003` | EXACT |
| UTS03 | Top-2 | `againstthewind 260s-280s` | `+0.793` | `+0.4556` | `-0.3374` | **MISALIGNED** |
| UTS03 | Top-3 | `againstthewind 180s-200s` | `+0.792` | `+0.3025` | `-0.4895` | **MISALIGNED** |
| UTS03 | Median-1 | `myfathershands 0s-20s` | `+0.526` | **`+0.1035`** | `-0.4225` | **MISALIGNED** (true Worst-1!) |
| UTS03 | Median-2 | `thetiniestbouquet 40s-60s` | `+0.525` | `+0.5250` | `+0.0000` | EXACT |
| UTS03 | Worst-1 | `againstthewind 40s-60s` | `+0.104` | `+0.5796` | `+0.4756` | **MISALIGNED** |

- **Exact Bug:** `decode_story_set` (`:1653`) iterates unsorted `TEST_STORIES = ["sweetaspie", "againstthewind", "myfathershands", "thetiniestbouquet"]`, whereas `evaluate_arm` (`:1468`) and `seg_gs_real` (`:2209`) iterate `sorted(TEST_STORIES)`. `gallery_data` (`:2325-2335`) mixed unsorted `arms_raw` with sorted `per_seg_wt103_0pct` and `seg_g_speak`. All JSON stats (`arms`, `paired_wilcoxon`, `voluntary_g_speak_abstention`, `pooled_3human_n198`) consistently used `sorted(TEST_STORIES)` and were **uncorrupted**.

### 4.2 Prose, NaN/Inf, Unused Imports, & Path Hygiene — **PASS (with P2 notes)**
- **Bare `"?"` in gallery hyps:** `0 / 126` (K3 P1-5 cleanly fixed).
- **Orphan BPE contraction fragments** (`" n"`, `" na"`, `" gon"`, `" ll"`, `" ve"`, `" re"`, `" d"`, `" s"`, `" t"`, `" m"`): `0 / 126` in gallery (cleanly fixed).
- **Profanity:** `0` across all `21` `(subject x arm)` runs. **Wiki clichés:** `0` across all primary arms (`1` hit `"county"` each in `UTS02 noC0` & `UTS02 shifted`). **`det_verb_glitches`:** `0.000` in `20/21` runs (`0.0152` = 1 segment in `UTS02 k4_causal_lm_nostory_real`).
- **NaN/Inf in JSON:** `0`. **Local path leaks:** `0` across script, JSON, and gallery. **Unused imports:** `0`. **`legacy_uncalibrated` `sensory_specificity_weight`:** accurately `0.0`.
- **P2 notes:** `22/126` (`17.5%`) gallery lines ended on truncated clauses (`"only a."`, `"over the."`, `"not like I have."`), and `build_conv_public_attractors` admits BPE stems (`["res", "str", "unf", "satisfying", "condesc"]`).

---

## 5. Required Actions to Clear `HOLD` (and Design Fixes for Pilot K5)
1. **Immediate (clears `P0-1` — COMPLETED IN R2):** Sort `arms_raw` by `(r["story"], r["seg_idx"])` before building `gallery_data` (or pass `sorted(TEST_STORIES)` to `decode_story_set`), regenerate `PILOT_K4_SPEECH_GALLERY.md`, and assert `|recomputed_cos - reported_cos| < 1e-3` on all 18 entries.
2. **Epistemic framing for Pilot K4:** Report Pilot K4's three clean, honest scientific findings verbatim without overclaiming:
   - Wave 3A `M=2,048` static public `C0` (`c0_lit_only_inhibition=True`) cleanly improves null-adjusted decoding over `noC0` (`72%–144%` of the `excess_cos` gain).
   - De-confounded `FoldCore + W_ep` does **not** yet beat matched `StaticC0` (`p = 0.104–0.292` at `w_story=0.0`, mostly null-centroid drift; negative at `w_story=0.10` due to `FoldCore + v_story_ema` double-counting).
   - `PublicOnly=True` reduces warm-up `time_rho` on all 3 humans, but voluntary `g_speak` abstention yields a **strict Diff-in-Diff null** (`p = 0.47–0.60` naive; negative `-0.009` to `-0.021` within-subject after removing Simpson's Paradox).
3. **Pilot K5 upgrades:** (a) drop `w_story` when `FoldCore` is active; (b) nest `basis_b` SVD inside LOSO (or match cross-subject RMS via online causal running-RMS/per-subject `tau`) to eliminate `P1-4` and Simpson's Paradox; (c) evaluate `g_speak` abstention on **null-adjusted `excess_cos_i`** / within-story 2-way rank (zeroing centrality-driven `sh_lift`); (d) also pass `thought_peak_coh` to `step_continuous_homeostat` and decouple `v_topic_out` cold bias from `SO(12)_self` if true Lean Edge 9c independence is claimed.
