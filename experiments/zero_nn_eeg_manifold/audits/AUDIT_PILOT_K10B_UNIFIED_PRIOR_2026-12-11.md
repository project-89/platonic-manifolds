# Cold Adversarial Scientific Audit Archive — Pilot K10b (`Edge 27a–27c`)

- **Date:** `2026-12-11`
- **Scope:**
  - `experiments/zero_nn_eeg_manifold/unified_brain_prior.py`
  - `experiments/zero_nn_eeg_manifold/run_pilot_k10b_unified_brain_prior_diffusion.py`
  - `experiments/zero_nn_eeg_manifold/results_pilot_k10b_unified_brain_prior_diffusion.json`
  - `experiments/zero_nn_eeg_manifold/prebuilt_manifolds/unified_zero_nn_brain_prior_v1.npz`
- **Lean Companion:** `wt-foundation-bci-k6 @ 0d1a5c32b` (`Foundation/Rung0_Substrate/ZeroNNUnifiedBrainPriorAndPolarityRandomizationLaws.lean`, R2 `APPROVED`, `0 sorry`, `0` custom axioms, `spine_law_strict 2/2`)
- **Referee Session:** Fresh read-only `Cold Adversarial Referee K10b`
- **Final Outcome:** Round 1 `NEEDS_REVISION` (`1 P0`, `5 P1`, `5 P2`) → **Round 2 `APPROVED` (`0 P0`, `0 P1`, `1` cosmetic `P2` wording nit resolved prior to commit)**

---

## Round 1 — Verbatim Cold Adversarial Scientific Referee Report

# Cold Adversarial Scientific Referee Report — Pilot K10b (`Edge 27a–27c`)

**Verdict:** **`NEEDS_REVISION`** (`1 P0`, `5 P1`, `5 P2`)

Pilot K10b is architecturally clean on the core anti-leakage boundaries (**ZERO Muse 2 leakage** into `unified_zero_nn_brain_prior_v1.npz`, **ZERO Tang sealed-test-story leakage** in Part A, **strictly causal** `l2.prequential_causal_online_scores`, **zero oracle symmetrization** in CLR episodes, **exact K10 CLR latch parity**, **exact `Edge 23` skeleton invariance `< 3e-16`**, and **all 3 null controls `< 5%`** under blind polarity `pi`). However, our line-by-line + numerical audit identified **1 fatal statistical inference blocker (P0)** and **5 substantive scientific/methodology/reporting flaws (P1)** that must be resolved before approval.

---

### P0 — Fatal Statistical / Scientific Blockers

#### P0-1. Monte Carlo Pseudo-Replication in Part B `paired_600ep_speedup_wilcoxon_holm6` (`p = 10^-8 .. 10^-80` from `n = 46–60` single-subject windows)
- **Citations:**
  - `wt-platonic-bci-k6/experiments/zero_nn_eeg_manifold/run_pilot_k10b_unified_brain_prior_diffusion.py:542-557, 771-815`
  - `wt-platonic-bci-k6/experiments/zero_nn_eeg_manifold/results_pilot_k10b_unified_brain_prior_diffusion.json:304-389, 550-635`
- **Issue:** Part B resamples `n = 600` closed-loop episodes (`33,600` to `67,200` draws with replacement) from fixed empirical margin pools of only **`n = 46` (`k4LivingEMA`, `MuseOnlyk4`)**, **`n = 56` (`ZeroShot`)**, and **`n = 60` (`K10Base`)** real 2-second Muse 2 windows from a **single human (`N = 1`)**, then runs a paired Wilcoxon test with `n = 600` reporting `p_holm_family6_2s = 3.09e-28` (`r=4`) / `1.15e-39` (`r=8`) for `k4 vs K10Base`, `9.92e-08` / `2.90e-23` for `ZeroShot vs K10Base`, and `2.64e-70` / `4.60e-80` for `k4 vs MuseOnlyk4`.
- **Numerical proof of severity:** On the **actual underlying real Muse 2 windows**:
  - `ZeroShot_k0` (`45/56 = 80.36%`) vs `K10Base` (`46/60 = 76.67%`) is a `+3.69%` difference (Fisher exact `p = 0.658`), well inside finite-window binomial noise — yet Monte Carlo oversampling inflates it to **`p_holm6 = 9.92e-08` (`r=4`) and `2.90e-23` (`r=8`)**.
  - `Prior_k4_EMA` (`38/46 = 82.61%`) vs `MuseOnly_k4_EMA` (`33/46 = 71.74%`): exact paired McNemar on the 46 real windows is `n10 = 6, n01 = 1` (`p_2s = 0.125`, `p_1s = 0.0625`), whereas paired stratified bootstrap **AUC** lift *is* genuinely significant (`+0.1647`, 95% CI `[+0.0586, +0.2911]`).
  - Meanwhile, on **PhysioNet `S001–S020`** — where **`N = 20` independent humans** actually exist — Part B reports NO paired 20-human inferential test against a matched `WithinSubject_k4_NoPrior` control!
- **Minimal Fix:**
  1. Rename/label `paired_600ep_speedup_wilcoxon_holm6` explicitly as `mc_simulator_conditional_wilcoxon_holm6_given_fixed_pools` with a disclosure that it measures Monte Carlo simulator precision conditional on the empirical pools (NOT `N = 600` independent EEG trials).
  2. Add genuine **real-window (`n = 46`) uncertainty** for Muse 2: paired McNemar (`Prior_k4` vs `MuseOnly_k4`) + 4,000-draw stratified window-level bootstrap 95% CIs on `AUC` and `p_bal` (and propagated outer-bootstrap CI on CLR commit rate / ticks!).
  3. Add a genuine **`N = 20` independent-human paired Wilcoxon (+ Holm)** test on PhysioNet 20-human LOSO (`EO/EC` & `Rest_vs_MI`) comparing `UnifiedPrior_LOSO_k4` against matched `WithinSubject_k4_NoPrior` (same `k=4` anchors, `alpha=0`, identical causal protocol).

---

### P1 — Significant Methodology, Physics, Fairness, or Reporting Flaws

#### P1-1. Undisclosed Label-Conditioned `interleaved_4s_blocks` Ordering & Hidden `Edge 25a` Dwell-Time Collapse in `LivingCausalEMA`
- **Citations:**
  - `wt-platonic-bci-k6/experiments/zero_nn_eeg_manifold/run_pilot_k10b_unified_brain_prior_diffusion.py:668-680, 685-707, 759-764`
  - `wt-platonic-bci-k6/experiments/zero_nn_eeg_manifold/results_pilot_k10b_unified_brain_prior_diffusion.json` (`0` occurrences of `interleav`, `dwell`, or `contiguous`)
- **Issue:** Every `LivingCausalEMA` evaluation in Part B (`k=0`, `k=2,4,8`, `MuseOnly_k4`, AND all 20 PhysioNet humans) feeds synthetically constructed **label-conditioned 4s alternating blocks** (`[EO, EO, EC, EC, ...]`) into `l2.prequential_causal_online_scores` (`alpha_ema = 0.08`), with **zero disclosure** in the JSON receipt.
  - **Audit sensitivity check on live Muse 2:**
    - Under **50 label-blind random permutations** (physically matching blind randomized polarity `pi_{j,t} ~ Uniform({-1, +1})`): `k=4 LivingEMA` achieves `p_bal = 0.8313 ± 0.0461` (`AUC = 0.9288 ± 0.0276`; `causal_run`: `p_bal = 0.8578 ± 0.0269`) and `k=0 ZeroShot` achieves `p_bal = 0.7900 ± 0.0369` (`AUC = 0.8635 ± 0.0316`) — confirming the speedup **is genuinely real under `pi ~ Uniform({-1, +1})`** (hence P1, not P0).
    - **HOWEVER**, on **true chronological contiguous blocks (`EO -> EC`)**, the ungated EMA suffers severe `Edge 25a` dwell-time erasure: `k=0` collapses `0.8036 -> 0.5714` (`AUC 0.6594`), and `k=4` collapses `0.8261 -> 0.6522` (`AUC 0.7637` — *worse* than `StaticFrozenControl`'s `0.6739` / `0.9584`!). Even reversing interleaving (`EC-first` vs `EO-first`) shifts `k=4` `p_pos/p_neg` from `0.9565/0.6957` (`p_bal=0.8261`) to `0.8261/0.8696` (`p_bal=0.8478`) because `prequential_causal_online_scores` initializes `ema_s = s_c[0]` at `t = 0`.
  - Omitting chronological/random controls directly contravenes `Pilot K8`'s own protocol standard (`run_pilot_k8_phase_space_eeg_living_mind_coupling.py:189`).
- **Minimal Fix:** Replace deterministic label-conditioned `interleaved_4s_blocks` with (a) **label-blind random stream orderings** (averaged over `>= 20` random seeds, matching the physical `pi ~ Uniform({-1, +1})` probe protocol!) as the primary closed-loop stream, AND (b) explicitly report **chronological contiguous (`EO->EC` and `EC->EO`)** controls + a `stream_order_disclosure` field in `results_pilot_k10b_unified_brain_prior_diffusion.json` documenting the `Edge 25a` dwell-time boundary!

#### P1-2. Modality 2 (`Broderick ds004408`) `64 Hz` Nyquist Violation Corrupting `low_gamma (30–44 Hz)` and Violating `Edge 27b` Unbiasedness
- **Citations:**
  - `wt-platonic-bci-k6/experiments/zero_nn_eeg_manifold/unified_brain_prior.py:532-561`
  - `wt-platonic-bci-k6/experiments/zero_nn_eeg_manifold/results_pilot_k10b_unified_brain_prior_diffusion.json:158, 164, 179, 185, 200, 206`
- **Issue:** `build_unified_zero_nn_brain_prior` loads `broderick_ds004408_clean64` (already downsampled to **`fs = 64.0 Hz`**, Nyquist **`= 32.0 Hz`**), upsamples it 2× to `128 Hz` via `signal.resample_poly(X4_b_raw, 2, 1)`, and extracts `360D` features whose 5th band is **`low_gamma = (30.0, 44.0) Hz`** (`86%` strictly above the `32 Hz` Nyquist limit!).
- **Verified numerical impact:**
  - All 4 channels' `low_gamma` relative log-bandpower in `eeg_mu_brod` drop to `-2.94 .. -3.88` vs `-0.17 .. -0.88` in `eeg_mu_phys` — a **`3.21σ–3.85σ` systematic bias** (`dims 4, 9, 14, 19`).
  - Because `rel_band = log_p - mean(log_p)` subtracts the 5-band mean, this **also shifts ALL 4 sub-Nyquist bands (`delta–beta`) upward by `+0.7` to `+1.1`**, and contaminates `low_gamma` correlation, dipole, and `(β, γ)`/`(α, β, γ)` chiral plaquette features.
  - This directly violates `Edge 27b` Part 1's unbiasedness precondition (`ZeroNNUnifiedBrainPriorAndPolarityRandomizationLaws.lean:25-26`), inflates `eeg_sd_fused / eeg_sd_phys` up to `1.64×`, and causes `fused` stats to **underperform `phys_only` static AUC at EVERY `k ∈ {2, 4, 8}`** (`0.8384 vs 0.8528`, `0.9584 vs 0.9603`, `0.8560 vs 0.8698`).
- **Minimal Fix:** Either (a) extract Modality 2 from raw `512 Hz` Broderick `.eeg` files (present under `cache/hd_eeg/broderick_ds004408/`), OR (b) mask `Edge 27b` Broderick fusion strictly to sub-Nyquist (`< 30 Hz`) coordinates that do not depend on `low_gamma` (keeping `low_gamma`-coupled dims anchored to PhysioNet `160 Hz` / `80 Hz`-Nyquist statistics, and logging the `32 Hz` Nyquist mask in `meta_json`).

#### P1-3. Material Docstring / Metadata Overclaim on Modality 3 Contents in `unified_zero_nn_brain_prior_v1.npz`
- **Citations:**
  - `wt-platonic-bci-k6/experiments/zero_nn_eeg_manifold/unified_brain_prior.py:20-23, 274-276`
  - `wt-platonic-bci-k6/experiments/zero_nn_eeg_manifold/run_pilot_k10b_unified_brain_prior_diffusion.py:351-355, 389-405`
- **Issue:** `unified_brain_prior.py:20-23, 274-276` states that Modality 3 compiles a *"16D Wiener-weighted Wave 14A semantic manifold aligned across UTS01, UTS02, UTS03 via exact O(16) Procrustes + Edge 27b precision-fused multi-human prior"* into `fmri_V_top4_cal`, `fmri_z_pop_prior`, and `fmri_foldcore_anchors`.
  - In reality (`run_pilot_k10b:354, 389-405`):
    1. **ZERO `O(16)` Procrustes alignment** across `UTS01/UTS02/UTS03` exists anywhere in the script;
    2. The 3-human `W` matrices (`preds_te_3h[sn], _, y_mu_shared8 = ...`) are **discarded** and never stored in the `.npz` (only summary metrics in `meta_json`);
    3. `fmri_V_top4_cal`, `fmri_z_pop_prior`, and `fmri_foldcore_anchors` are computed **solely from stimulus text embeddings `S_2048` on `CAL_STORIES` weighted by `UTS01`-only `w_sqrt`**, and `fmri_z_pop_prior` is bit-identical to `fmri_V_top4_cal[0]` (`max abs diff = 4.44e-16`)!
- **Minimal Fix:** Either genuinely compile and store the `Edge 27b` 3-human precision-fused `CAL_STORIES` OOS fMRI predictions / `O(16)` Procrustes consensus basis into the `.npz`, OR accurately update `unified_brain_prior.py:20-23, 274-276` and `meta_json` to state that `fmri_V_top4_cal` and `fmri_foldcore_anchors` are the `UTS01`-Wiener-weighted `Wave 14A` stimulus manifold anchors while `UTS01–03` precision fusion is validated out-of-sample in `fmri_meta` (and drop redundant `fmri_z_pop_prior == V_top4_cal[0]` or populate it genuinely).

#### P1-4. Factually Wrong Calibration Budget Label for `K10_SingleSession_Baseline_Muse2`
- **Citations:**
  - `wt-platonic-bci-k6/experiments/zero_nn_eeg_manifold/run_pilot_k10b_unified_brain_prior_diffusion.py:881`
  - `wt-platonic-bci-k6/experiments/zero_nn_eeg_manifold/results_pilot_k10b_unified_brain_prior_diffusion.json:230, 476`
  - Cross-checked against `wt-platonic-bci-k6/experiments/zero_nn_eeg_manifold/run_pilot_k9_anchor_gated_realtime_sync_and_steering.py:1158-1165`
- **Issue:** `calibration_budget_note` claims `"Chronological 50/50 within-session split (n_eval=60)"`. In reality, `k9._eval_muse2_real_sentences_vs_words` builds `muse_eo_margins` (`n_eo=30, n_ec=30, total=60`) via **5-fold chronological blocked CV (`80% train = 24 windows = 48s/class`, `20% test = 6 windows = 12s/class` per fold, zero guard gap at fold boundaries)**. (Correcting this is both factually required and actually *strengthens* K10b's scientific comparison, since the baseline used `48s/class` — 6× more labeled Muse data than `k=4`'s `8s/class`!)
- **Minimal Fix:** Update line 881 to `"5-fold chronological blocked CV within session (80% train = 48s/class per fold, pooled n_eval=60, no fold-edge guard gap)"`.

#### P1-5. Missing Holm-Bonferroni Correction (and Conditional-Pool Disclosure) on Part C's Two Paired 24-Segment Ticks-to-Lock Tests
- **Citations:**
  - `wt-platonic-bci-k6/experiments/zero_nn_eeg_manifold/run_pilot_k10b_unified_brain_prior_diffusion.py:1042-1051, 1147-1148`
  - `wt-platonic-bci-k6/experiments/zero_nn_eeg_manifold/results_pilot_k10b_unified_brain_prior_diffusion.json:744-769`
- **Issue:** While Part B (`holm6`) and Part C WT-103 excess (`holm3`) apply exact Holm-Bonferroni correction (all verified to `0.000e+00` error), Part C's two paired 24-segment ticks-to-lock tests (`base_minus_k4_living_ema: p = 0.006915` and `base_minus_zeroshot_k0: p = 0.072204`) report only raw uncorrected `p_wilcoxon_2s`. Under Holm-2, `k4` remains significant (`p_holm_family2_2s = 0.013831`) and `ZeroShot k0` remains non-significant (`0.072204`). Additionally, because the 24 segments' ticks are driven by resampling from the same fixed `n = 46/56/60` Muse 2 margin pools, this test should carry the same conditional-pool disclosure as P0-1.
- **Minimal Fix:** Apply `k8.holm_bonferroni(...)` to `{pw_seg_ticks_k4, pw_seg_ticks_zs}` (`p_holm_family2_2s`) and note conditional pool resampling in `protocol_disclosure`.

---

### P2 — Minor Technical / Hygiene Nits

1. **P2-1 (`w_sqrt` subtle provenance in Part A 4-fold CV, `run_pilot_k10b:275-289, 322, 346`):** `w_sqrt` (16-mode Wiener diagonal metric weight) is fit on `UTS01 train24` (strictly disjoint from `sealed_test4`, so zero test leakage), which overlaps `shared_train8` (`vf` folds). Empirically harmless (`UTS02` actually obtained the lowest CV MSE `0.03676` vs `UTS01 0.03722`, `UTS03 0.03725`; weights `[0.3320, 0.3362, 0.3317]`), but fitting `w_sqrt` strictly on the 16 non-shared `train24 \ shared_train8` stories hermetically decouples it from the 4-fold CV inside `shared_train8`.
2. **P2-2 (Whole-recording `detrend`/`sosfiltfilt`/`hilbert` before `cal`/`te` slicing, `run_pilot_k10b:657-663`):** Inherited from `h2v2`/`l2`/`g4v2`, `rest_eo` and `rest_ec` are linearly detrended and zero-phase filtered as 60s runs before slicing `cal_i` and `te_i` (with a 2s guard gap). Our audit verified **zero inflation**: splitting raw 128 Hz EEG *before* filtering gives `k=4 LivingEMA AUC=0.9490, p_bal=0.8043`, and completely isolated per-2s-window extraction gives `AUC=0.9263, p_bal=0.8478` (and static control jumps `0.6739 -> 0.8043`). Worth noting briefly or switching to per-window causal filtering for real-time parity with `muse_studio/`.
3. **P2-3 (Unused imports, dead runtime context, and duplicated JSON block):**
   - `h2v3` is imported unused in `unified_brain_prior.py:52` and `run_pilot_k10b:80`.
   - `Z_te_dr_66`, `Z_te_dr_tr_stream`, `Z_te_sync_tr_stream`, and `V_top4_cal` are populated in `runtime_ctx` (`run_pilot_k10b:506-510`) and never used in Part B or Part C.
   - `tang_3human_edge27b_precision_fusion` is duplicated verbatim in `results_pilot_k10b.json:54-88` and `96-130`.
4. **P2-4 (Vacuous check, stale docstring, and minor telemetry asymmetry):**
   - `run_pilot_k10b:176`: `Vn < 0.8 * D2 / 1.2` (`0.35 < 0.3333`) is `False`, so the ternary vacuously checks `True` (line 178 performs the real check with `Vn_small = 0.10`); remove dead line 176.
   - `run_pilot_k10b:963`: Part C docstring says `UnifiedPrior_Edge16c_AdaptiveEB_k4` instead of `UnifiedPrior_Edge16c_LivingCausalEMA_k4` and omits `ZeroShot_k0`.
   - `run_pilot_k10b:1091-1092`: `LivingMind_Wave14A_ZeroNN` `ppl_g`/`kl_g` interpolate batch-level `tel_h` and `tel_sev` by `flk`, whereas `FrozenGPT2` computes exact per-segment means of the gated subset.
   - `results_pilot_k10b.json:441-457, 687-703`: `FailClosed_PureWhiteNoise_Control` omits `"passes_lt_5pct_kill_condition": true` (present on the other two null controls; `_check` at line 874 did enforce it).
5. **P2-5 (`mean_subj_precision_given_commit` 0-commit convention on `PhysioNet Rest_vs_MI`, `run_pilot_k10b:600, 839`):** `_simulate_clr_episodes_raw_arrays` returns `pr = 0.0` if a subject has 0 commits across all episodes, which is averaged directly into `mean_subj_precision_given_commit`; note explicitly whether precision is averaged over all 20 subjects (0-imputed) or over committing subjects only.

---

### Summary Verification Checklist (Round 1)

| Audit Axis | Status | Key Verification Evidence |
|---|---|---|
| 1. Zero Muse 2 leakage into `unified_zero_nn_brain_prior_v1.npz` | **PASS** | `build_unified_zero_nn_brain_prior` (`unified_brain_prior.py:358-636`) touches only PhysioNet, Broderick, Tang train, Kunz; completes before `way_dir` is opened (`run_pilot_k10b:1176-1185`). |
| 1b. BioSemi-128 coordinate convention (`_nearest_biosemi128_muse_indices`) | **PASS** | Negative-`Theta` left-hemisphere convention maps cleanly via `(sin θ cos φ, sin θ sin φ, cos θ)` to exact canonical MNE Muse rim `[D24 (119), C30 (93), C8 (71), B14 (45)]` + `Fpz = C17 (80)` (`cos = 0.961–0.999`). |
| 1c. Modality 2 & Modality 3 prior fidelity | **FAIL (P1-2, P1-3)** | Broderick `64 Hz` (`32 Hz` Nyquist) upsampled into `30–44 Hz` `low_gamma` (`3.85σ` bias); Modality 3 `.npz` arrays are `UTS01`-weighted stimulus `S_2048` SVD/anchors, not `O(16)` Procrustes multi-human fMRI. |
| 2. Zero Tang sealed-test-story leakage (`Part A`) | **PASS** *(P2-1 nuance)* | `shared_train8 == CAL_STORIES` strictly disjoint from `sealed_test4`; `basis`, `y_mu_tr`, `W`, `s2_full`, `w_sqrt` never touch `sealed_test4` (`w_sqrt` overlaps `shared_train8` in CV -> P2-1). |
| 3. Causal integrity of `Living Causal Online EMA` & `Edge 16c` (`Part B`) | **CONDITIONAL (P1-1)** | `l2.prequential_causal_online_scores` strictly causal (zero `t`/`>t`/`y_eval` leak); 2s guard gap & PhysioNet 20-human LOSO strictly clean; **but** undisclosed label-conditioned 4s interleaving hides `Edge 25a` dwell collapse (`0.826 -> 0.652` contiguous) -> P1-1. |
| 4. Statistical & simulation integrity (`Part B` & `Part C`) | **FAIL (P0-1, P1-4, P1-5)** | Zero oracle symmetrization, single-trial graded readout on identical `m_obs`, exact K10 CLR params, exact `holm6`/`holm3` (`err = 0.0`), all 3 null controls `< 5%` under blind `pi`; **but** `n=600` Monte Carlo pseudo-replication on `n=46–60` single-subject windows (**P0-1**), wrong K10Base `50/50` budget label (**P1-4**), and missing Holm-2 on Part C ticks (**P1-5**). |
| 5. Part C hybrid disclosure, `Edge 23` skeleton KL, & honesty of negatives | **PASS** *(P2-4 nit)* | Explicit hybrid disclosure, `max_skeleton_kl <= 2.83e-16 < 1e-10`, strict fail-closed gating, honest reporting of underpowered `n=24` p-values, GPT-2 PPL tradeoff, `k=8` EMA drop, and `Rest_vs_MI` weakness. |
| 6. Code hygiene & repo standards | **PASS** *(P2-3/P2-4 nits)* | `0` `torch`/`transformers`, `0` bare `assert`, `0` `MKN-4`, `0` `CGAT`, `0` workstation absolute paths or usernames in code or JSON receipt. |

---

## Round 2 — Verbatim Cold Adversarial Scientific Referee Report

# Cold Adversarial Scientific Referee Report — Pilot K10b (Round 2 Re-Audit)

**Verdict:** **`APPROVED`** (`0 P0`, `0 P1`, `1` non-blocking cosmetic `P2` wording nit)

Every Round 1 finding (`P0-1`, `P1-1`–`P1-5`, and `P2-1`–`P2-5`) has been cleanly closed at the root with **zero regressions** and independently verified against the source code, `prebuilt_manifolds/unified_zero_nn_brain_prior_v1.npz`, raw native `512 Hz` Broderick `.eeg` files, and `results_pilot_k10b_unified_brain_prior_diffusion.json`.

---

### Round 1 Closure Verification

| R1 ID | Status | Independent Round 2 Audit Evidence |
|---|---|---|
| **P0-1** (Monte Carlo pseudo-replication + missing finite-sample / `N=20` inference) | **CLOSED** | 1. `paired_600ep_speedup_wilcoxon_holm6` renamed to `mc_simulator_conditional_wilcoxon_holm6_given_fixed_pools` with explicit `inference_scope_disclosure` (`run_pilot_k10b:959-965`, `results_pilot_k10b.json:398-399, 830-831`).<br>2. Genuine real-window (`n=46`, `N=1`) inference added (`muse2_real_window_level_inference`, `run_pilot_k10b:974-1029`): exact paired McNemar (`perm0: 11W/1L, p = 0.006348` verified `0.00e+00` error vs `scipy.stats.binomtest`; 20-perm median `p = 0.0391`), 1,000-draw paired stratified window bootstrap (`AUC +0.160`, 95% CI `[+0.0529, +0.2873]`; `p_bal +0.1515`, CI `[+0.0217, +0.3043]` at `r=4`), and 200-draw outer bootstrap propagated directly through the CLR latch (`Prior_k4 vs MuseOnly_k4` commit rate `[+0.0395, +0.9500]` at `r=4`, `[-0.0005, +0.9803]` at `r=8`; `Prior_k4 vs K10Base` honestly exposes wide single-human CIs crossing zero: `[-0.4107, +0.7513]` / `[-0.5115, +0.8705]`).<br>3. Genuine **`N = 20` independent-human** paired Wilcoxon + Holm-4 added (`physionet_N20_independent_human_paired_inference`, `run_pilot_k10b:1082-1103`) comparing strictly-LOSO `UnifiedPrior_LOSO_k4` against matched `WithinSubj_NoPrior_k4` (`alpha=0`, identical `k=4`, 2s guard gap, identical label-blind streams & CLR seeds): **4/4 pass Holm-4** at both `r=4` (`p_holm4 = 0.00118, 0.01754, 0.00118, 0.00067`) and `r=8` (`0.00890, 0.01754, 0.00972, 0.00067`), all verified exact to `0.000e+00`. |
| **P1-1** (Undisclosed label-conditioned interleaving & `Edge 25a` dwell collapse) | **CLOSED** | `_interleave_pair_blocks` completely removed (`0` hits in codebase). All primary Living Causal EMA evaluations use label-blind `rng.permutation` streams (`20` on Muse 2, `10` per human on PhysioNet) pooled via `ep % n_st` (`run_pilot_k10b:643-649, 769-838, 905-916`). Explicit `stream_order_and_edge25a_dwell_disclosure` + chronological contiguous controls (`EO->EC` and `EC->EO`) reported in JSON for both `k=0` (`0.5893 / 0.7143`) and `k=4` (`0.6522 / 0.7391` vs order-invariant Static Control `0.6739`, `results_pilot_k10b.json:132, 141-153`). |
| **P1-2** (Broderick `64 Hz` Nyquist violation on `low_gamma 30–44 Hz`) | **CLOSED** | `unified_brain_prior.py:520-548` reads native `512 Hz` BrainVision `<f4` `.eeg` files (`sub-001` runs `1,4,8,12` + `sub-002` runs `1,2,4,6`). Independently verified format: `bytes % (128*4) == 0`, exact match to `h2:996` / `k8:762`, `corr(resample_poly(raw_b[:,0], 1, 8), clean64[:,0]) = 1.000000`, and `512->128 Hz` `low_gamma [30-44 Hz]` PSD = `5.77e13` (vs `2.67e12` stopband roll-off in R1). Stored NPZ `low_gamma` z-shifts vs PhysioNet dropped from `3.21σ–3.85σ` to `[0.5154, 1.7844, 1.0370, 0.5007]` (`max = 1.7844 < 2.5` fail-closed check; median 360D z-shift `= 0.3732`, `nyquist_strictly_above_low_gamma = true`). |
| **P1-3** (Modality 3 `.npz` docstring/array mismatch) | **CLOSED** | Genuine 3-human `O(16)` Procrustes (`UTS02, UTS03 -> UTS01` on `shared_train8` OOS fMRI) + `Edge 27b` precision-fused arrays are now compiled and stored in `unified_zero_nn_brain_prior_v1.npz` (`run_pilot_k10b:385-432`, `unified_brain_prior.py:21-26, 275-278`): verified `fmri_3human_procrustes_Q (3,16,16)` orthogonality `<= 8.88e-16` (`Q[0]=I`, `det(Q[1])=+1`, `det(Q[2])=-1`), `fmri_3human_fused_V4 (4,16)` orthogonality `1.33e-15` (distinct from `fmri_stimulus_V_top4_cal`: `max diff = 1.57`), `fmri_3human_fused_foldcore_anchors (48,16)` unit row norms (`2.22e-16`), and redundant `fmri_z_pop_prior` removed. Sealed-4 precision fusion strictly beats all 3 humans on both MSE (`0.03775 < 0.03922`) and cosine (`0.1264 > 0.0926`). |
| **P1-4** (Wrong `K10Base` calibration budget note) | **CLOSED** | Updated to exact `"5-fold chronological blocked CV within session (80% train = 48s/class per fold, pooled n_eval=60, no fold-edge guard gap)"` (`run_pilot_k10b:1141`, `results_pilot_k10b.json:247, 679`). |
| **P1-5** (Missing Holm-2 + conditional scope on Part C ticks) | **CLOSED** | `paired_24seg_ticks_reduction_holm2` added (`run_pilot_k10b:1340-1345, 1447-1450`, `results_pilot_k10b.json:1132-1161`), verified `0.000e+00` error (`k4`: `p_holm2 = 0.003993`; `ZeroShot k0`: `p_holm2 = 0.028268`), with explicit conditional-pool disclosure in `protocol_disclosure` (`results_pilot_k10b.json:1096`). |
| **P2-1** (`w_sqrt` CV overlap) | **CLOSED** | `w_sqrt_3h` fit strictly on `non_shared_train16 = train24 \ shared_train8` (`run_pilot_k10b:308-321`), fail-closed disjoint from both `shared_train8` and `sealed_test4`. |
| **P2-2** (Continuous filtering disclosure) | **CLOSED** | Explicit `filtering_note` added to Part B JSON (`run_pilot_k10b:1201-1205`, `results_pilot_k10b.json:133`). |
| **P2-3** (Unused imports / dead context / duplicate JSON) | **CLOSED** | Verified `0` unused imports in both `.py` files (`h2v3` & `signal` removed), dead `runtime_ctx` keys removed (`run_pilot_k10b:571-577`), duplicate `tang_3human_edge27b_precision_fusion` JSON key removed. |
| **P2-4** (Vacuous check / stale docstring / telemetry note / WN kill flag) | **CLOSED** | Vacuous line removed (`run_pilot_k10b:176-178`), Part C docstring aligned (`1241-1250`), `ppl_telemetry_note` added to both Part C adapters (`1419-1423`), and `"passes_lt_5pct_kill_condition": true` added to `FailClosed_PureWhiteNoise_Control` (`1130`, `results_pilot_k10b.json:658, 1090`). |
| **P2-5** (`PhysioNet` 0-commit precision reporting) | **CLOSED** | `n_committing_humans`, `mean_subj_precision_all20_zero_imputed`, and `mean_subj_precision_among_committing` reported on all PhysioNet arms (`run_pilot_k10b:1059-1077`), cleanly capturing `19/20` (`r=4`) and `18/20` (`r=8`) committing subjects in `WithinSubj_NoPrior_k4_rest_vs_imagery`. |

---

### Remaining Non-Blocking Cosmetic Nit (`0 P0`, `0 P1`, `1 P2`)

- **P2-R2-1 (Minor wording precision on PhysioNet permutation count):** `wt-platonic-bci-k6/experiments/zero_nn_eeg_manifold/run_pilot_k10b_unified_brain_prior_diffusion.py:882, 1195` (and `results_pilot_k10b_unified_brain_prior_diffusion.json:132`) write `"20 label-blind random stream permutations"` generically, whereas Muse 2 uses `20` random stream orders (`:777, 803`) and PhysioNet uses `10` per subject (`:905`, `200` total subject-stream realizations). Non-blocking; can be tightened opportunistically (`"20 on Muse 2, 10 per PhysioNet human"`). *(Resolved prior to commit.)*

---

### Final Verification Matrix

| Check | Result |
|---|---|
| Zero Muse 2 leakage into `unified_zero_nn_brain_prior_v1.npz` | **PASS** |
| Zero Tang `sealed_test4` leakage & hermetic `non_shared_train16` `w_sqrt_3h` | **PASS** |
| All Holm families (`Holm-2`, `Holm-3 × 2`, `Holm-4 × 2`, `Holm-6 × 2`) & exact McNemar | **PASS** (`max_err = 0.000e+00`) |
| All 3 fail-closed null controls (`Shuf50`, `SingleWord`, `WhiteNoise`) `< 5%` at `r=4` & `r=8` | **PASS** (`r=4`: `3.83% / 1.17% / 3.17%`; `r=8`: `1.43% / 1.33% / 0.00%`) |
| Part C `Edge 23` skeleton KL invariance (`< 1e-10`) & honest reporting of `n=24` nulls / PPL tradeoffs | **PASS** (`max_skeleton_kl <= 4.665e-16`) |
| Code hygiene (`0 torch/transformers`, `0 bare assert`, `0 MKN-4`, `0 CGAT`, `0 host paths`, `0 unused imports`, clean NPZ `meta_json`) | **PASS** |

**Round 2 Final Verdict: `APPROVED`.**
