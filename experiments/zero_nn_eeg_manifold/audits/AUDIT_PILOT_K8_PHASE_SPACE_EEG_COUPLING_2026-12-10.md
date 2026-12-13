# Cold Adversarial Referee Audit Archive — Pilot K8 (`Edge 24a–24d`)

- **Experiment:** Pilot K8 — Real Human EEG ↔ Living Mind Phase-Space Coupling (`Edge 24`)
- **Lean Foundation Commit:** `375818c51` (`wt-foundation-bci-k6`, branch `exp/lean-bci-k6-asymmetric-bridge`, `Foundation/Rung0_Substrate/ZeroNNPhaseSpaceBrainManifoldCouplingLaws.lean`)
- **Audited Script:** `wt-platonic-bci-k6/experiments/zero_nn_eeg_manifold/run_pilot_k8_phase_space_eeg_living_mind_coupling.py`
- **Audited Receipt:** `wt-platonic-bci-k6/experiments/zero_nn_eeg_manifold/results_pilot_k8_phase_space_eeg_living_mind_coupling.json`
- **Referee Progression:** Round 1 (`NEEDS_REVISION`) → Round 2 (`NEEDS_REVISION`, 1 surgical `P0-1b` + 3 `P2`s) → Round 3 (**`APPROVED`**, `0 P0 · 0 P1 · 0 P2`)
- **Archival Policy:** Full verbatim independent Cold Adversarial Referee reports preserved below; absolute local host path prefixes scrubbed to repository-relative paths only.

---

## Verbatim Independent Referee Delivery — Round 1 (`2026-12-11T05:11:09Z`)

# Cold Adversarial Referee Report — Pilot K8 (`Edge 24a–24d`)

**Audited Artifacts:**
- Script: `wt-platonic-bci-k6/experiments/zero_nn_eeg_manifold/run_pilot_k8_phase_space_eeg_living_mind_coupling.py` (2,344 lines)
- Receipt: `wt-platonic-bci-k6/experiments/zero_nn_eeg_manifold/results_pilot_k8_phase_space_eeg_living_mind_coupling.json` (6,512 lines)
- Lean Reference: `wt-foundation-bci-k6/Foundation/Rung0_Substrate/ZeroNNPhaseSpaceBrainManifoldCouplingLaws.lean` (`375818c51`)

---

## VERDICT: `NEEDS_REVISION`

Pilot K8 passes all Zero-NN / Zero-MKN-4 / Zero-CGAT / Zero-Host-Path hygiene checks and implements a clean, leak-free Part 0 + Part A1–A3 LOCO pipeline. However, **Part B and Part C contain three blocking `P0` methodological/causality/oracle flaws** — all confirmed by direct read-only ablation on the cached datasets — plus five serious `P1` statistical/bug/framing flaws that prevent approval in its current form.

---

## P0 — Blocking Methodological, Leakage, Oracle & Misleading-Claim Flaws

### P0-1. Part B3 Drift Stress Test (`lines 1858–1990`): Undisclosed Oracle Drift Plane (`u_orth`), Whole-Subject Future-Mean Leakage, Dead `CLR` Variables, and Failed `clrDrift > 0` Criterion
1. **Oracle Drift-Plane Leakage (`lines 1889–1893, 1923–1927, 1935, 1944`):**
   - The drift injector rotates real 528-D (`64ch`) / 128-D (`muse_4ch`) EEG descriptors inside a random 2D plane `span(w_hat, u_orth)`.
   - The "unsupervised" living tracker (`Living Phase-Tracked Canonical CLR Bridge`) is **directly handed the simulator's secret orthogonal vector `u_orth`** (`w_live = cos(theta_hat) * w_hat + sin(theta_hat) * u_orth`; `p_u = np.dot(xc, u_orth)`), reducing a blind 528-D/128-D subspace-tracking problem to a 1-DOF scalar angle inside an oracle-known 2D plane — completely undisclosed in code or JSON.
   - *Read-only ablation receipt (`muse_4ch`, `severe_drift_pi`):* Replacing oracle `u_orth` with a different orthogonal vector collapses Living AUC from **`0.8552` → `0.6554` (`-0.200`)**. By contrast, a genuinely blind 1D Oja principal-axis tracker (zero knowledge of `u_orth`) achieves `0.7710` vs Frozen `0.5528` on the same interleaved stream — proving the oracle shortcut is both fatal and unnecessary.
2. **Whole-Subject Future-Mean Leakage (`line 1897`):**
   - `Xs = (X_ps_by_s[si] - X_ps_by_s[si].mean(axis=0, keepdims=True)) / sd` subtracts each held-out test subject's global mean across **all 56 future EO+EC windows** *before* tick `t = 0`. Replacing this with causal train-only centering (`mu_raw`) drops `muse_4ch` severe-drift Living AUC `0.8552 → 0.8462` and exposes real inter-subject offsets.
3. **Dead `CLR` Coupling State & Direct Violation of Claimed `clrDrift > 0` Survival (`lines 1915–1916, 1955–1969`):**
   - `K_live` and `K_frz` are updated on lines 1960–1961 and **never used in `sc_liv_clr` or emitted to JSON** (pure dead variables). Instead, lines 1968–1969 evaluate `clr_drift_canonical(0.15, 6.92, cos_end, 1.2)` post-hoc using the oracle true drift angle `theta_t = omega_step * (T_seq - 1)`.
   - At `K = 1.2, r = 6.92`, `R_0(1.2) = 0.512782` and `2K/r = 0.346821`, giving supercritical threshold `c_crit = 0.676351`. Because achieved `end_cos_living` falls **below `0.676351` in 3 of 4 nonzero-drift regimes**, `canonical_clr_drift_living_at_end` is **NEGATIVE** (`64ch severe_drift_pi`: `c = 0.6503 → clrDrift = -0.00200`; `muse_4ch moderate_drift_pi2`: `c = 0.5665 → -0.00845`; `muse_4ch severe_drift_pi`: `c = 0.3564 → -0.02461`), directly contradicting the docstring claim (`verifying Edge 24b Frozen collapse vs Living CLR survival (clrDrift > 0 vs < 0)`). Under canonical `CLR` at `r = 6.92, K = 1.2`, the living bridge is pruned too.
   - Moreover, on `muse_4ch`, the noisy `atan2` phase tracker *degrades* AUC at `zero_drift` (`0.9139` vs Frozen `0.9328` and EMA-only `0.9425`) and loses to EMA-only even at `moderate_drift_pi2` (`0.8818` vs `0.8974`).
   - *Fix:* Replace oracle `u_orth` with a genuinely blind subspace/rotation tracker (e.g., causal Oja / Givens / streaming PCA initialized at `w_hat`, OR explicitly label a 2D-plane control as `KNOWN_DRIFT_PLANE_ORACLE` alongside a blind tracker), remove line 1897 test-mean leakage, actually couple `K_live(t)` into the bridge (or honestly label it post-hoc telemetry), and either verify supercritical `r` from the Lean inequality `r > 2K / (c* R_0(K))` or honestly report subcritical failure.

---

### P0-2. Label-Conditioned `EO, EC, EO, EC` Alternation in B1, B3 Clean `EO_vs_EC`, and B3 Drift + Misnamed `CLR` (`lines 1537–1549, 1803–1820, 1900`)
1. **Using Ground-Truth Test Class Labels to Order the Online Stream:**
   - Despite comments stating `(zero labels!)` and `without peeking at class!`, B1 (`inter_te = zip(eo_blocks[fold], ec_blocks[fold])`), B3 clean `EO_vs_EC` (`inter = [k, half + k]`), and B3 drift (`inter = [k, half + k]`) use the **test class labels** to force deterministic 1-by-1 `EO, EC, EO, EC` alternation.
   - Analytically, strict 1-by-1 alternation pulls `mu_live` toward the *opposite* class immediately before every single prediction (steady-state contrast boost factor `1 + λ/(2 - λ)`), artificially inflating AUC. Conversely, in real chronological order (`R01` continuous EO → `R02` continuous EC, or Muse 2 `rest_eo` → `rest_ec`), a fast EMA (`λ = 0.15`, `τ ≈ 6.7` windows = 13s) absorbs the class state itself and collapses.
   - *Read-only ablation receipts (exact code vs label-blind random vs real chronological order):*
     * **B1 (`Real Muse 2 EO/EC`):** Frozen = `0.8978`; code's label-alternated CLR = **`0.9167`**; real chronological blocked = **`0.8978`** (0 gain); 200 label-blind random orders = `0.9102 ± 0.0084`.
     * **B3 `64ch EO_vs_EC`:** Frozen = `0.9645` mean / `0.8806` pooled; code's label-alternated CLR = `0.9645` mean / `0.9794` pooled; label-blind random = **`0.9533` mean (`-0.0112` worse than frozen!)** / `0.9679` pooled; **real chronological `R01 → R02` = `0.7297` mean / `0.7404` pooled (`-0.235` collapse!)**.
     * **B3 `muse_4ch EO_vs_EC`:** Frozen = `0.9328` mean / `0.8403` pooled; code's label-alternated CLR = `0.9341` mean / `0.9493` pooled; label-blind random = **`0.9207` mean (`-0.0121` worse than frozen!)** / `0.9368` pooled; **real chronological `R01 → R02` = `0.7049` mean / `0.7115` pooled (`-0.228` collapse!)**.
     * **B3 Drift (`muse_4ch severe_drift_pi`):** Real chronological `R01 → R02` collapses Living AUC from `0.8552` → **`0.5086`** (pure chance).
2. **False `CLR` Naming in B1 & B3 Clean CV (`lines 1537–1550, 1803–1820`):**
   - Neither B1 nor B3 `clean_5fold_cross_subject` ever calls `clr_drift_canonical` or updates `K` or `w_vec` (`dK/dt = 0`!). The arm named `LivingMind_PhaseSpace_CLR` is solely a scalar feature-mean EMA (`mu_live = (1 - λ) mu_live + λ x_i`).
   - *Fix:* Evaluate on true chronological order AND/OR label-blind random/block-realistic protocols (averaged across seeds) with explicit failure-mode disclosure when class dwell time exceeds EMA τ; either genuinely couple canonical `CLR` (`dK/dt != 0`) or rename the arm accurately (`LivingMind_PhaseSpace_CausalMeanEMA`).

---

### P0-3. Part C1 (`lines 2018–2143`): Non-Causal `signal.hilbert` Drive, Median-CAR Mean Cancellation, Unreported 78% RLS Signal Cannibalization, Misleading `diverged: false` at `3.18×10^10`, and Wrong Delayed-Loop Pole
1. **Non-Causal EEG Input Drive (`line 2076`):** `s_raw = signal.hilbert(X_bp_4.mean(axis=1))` computes a global FFT Hilbert transform across the entire ~181s chapter *before* slicing `[:4096]`, leaking 117s of future EEG into `s_seg` — inexplicable when the script already implements strictly causal `causal_complex_phase_space_bank`.
2. **Median-CAR Cancellation & Broken `open_loop_env_r = -0.0814` (`lines 2076, 2088`):** `X_bp_4` already had median-CAR subtracted across its 4 channels; taking `X_bp_4.mean(axis=1)` cancels the common signal and leaves only the small `mean - median` residual (std drops from `~0.90`/ch to `0.3338`). Line 2088 then correlates nonnegative `|u_open|` with zero-mean `[1, 8] Hz` oscillating `env_bp`, producing physically meaningless `open_loop_env_r = -0.0814`.
3. **Unreported Closed-Loop RLS Endogeneity Failure at Zero Delay (`lines 2052–2058`, JSON `6121–6169`):**
   - Because real `0.5–10 Hz` EEG `s_t` is strongly autocorrelated with `u_t`, regressing `y_t = s_t + g u_t` onto `u_t` without an instrumental probe/dither is severely biased: at `strong_runaway_1.15` (`true g = 1.1548 + 0.4784j`), RLS converges to **`g_hat = 7.4869 + 0.2837j`** (`|g_hat - g| = 6.335`, **507% error!**). It prevents blowup solely by **over-damping and subtracting ~78% of the human EEG signal itself** (`rms_ratio_vs_open = 0.224`, `corr_with_open_mag = 0.5139` — *worse* than uncut `0.8744` at `subcritical_0.95`!). At `delay = 12` (`187.5 ms`), RLS recovers (`|g_hat - g| = 0.181`, `corr = 0.8995`) only because `187.5 ms` decorrelates `s_t` from `u_{t-12}`. Leaving this 507% gain-ID bias / 78% signal destruction undocumented in stdout/JSON is scientifically misleading.
4. **Misleading `diverged: false` During a `3.18×10^10` Blowup (`line 2133`, JSON `6267–6271`):**
   - At `mismatch_frac_of_lean_margin = 1.05` (`|a + b(g - g_hat)| = 1.006 > 1`), `u` explodes to `max|u| = 3.181e+10` (`rms_ratio = 2.782e+09`, `corr = -0.010`), yet the JSON reports `"diverged": false` solely because `cap = 1e12` was not hit within 4,096 ticks, while omitting `rms_ratio_vs_open` from `imperfect_sweep`.
5. **Incorrect Delayed-Loop Pole Label (`line 2095`, JSON `6176, 6197, 6218`):** Reports zero-delay `|a + bg|` (`0.9504, 1.0516, 1.1550`) under `human_erp_delay_187ms`, whereas the true spectral radius of `z^13 - a z^12 - b g = 0` is `0.9650, 1.0103, 1.0371`.
6. **Unfulfilled Docstring Claim (`line 35`):** Claims C1 tests "real Broderick & real Muse 2 streams" — Muse 2 is never run in C1.

---

## P1 — Serious Statistical, Algorithmic, Framing & Hygiene Flaws

### P1-1. Missing Holm–Bonferroni Corrections (B3) & Missing Significance Tests / Confound Disclosures (B2, C2a)
- **B3 Clean CV (`lines 1834–1848`):** 12 paired Wilcoxon tests (4 montage×task cells × 3 arm pairs) report ONLY raw unadjusted `p_wilcoxon_2s` (no Holm–Bonferroni). Notably, `muse_4ch Rest_vs_MI` (`PhaseSpace_vs_StaticSnap: p = 0.0484`; `PhaseSpace_vs_StaticEMA: p = 0.0206`) fails 12-test family-wise Holm (though surviving within-task 3-test Holm).
- **B3 Drift Stress Test (`line 1971`):** 6 paired Wilcoxon tests across 2 montages × 3 drift levels report raw `p_wilcoxon_2s` only, no Holm correction.
- **B2 (`lines 1601–1715`):** Within-session `Living_PhaseSpace_CLR_Unsup` lacks `p_perm_1s`; all 6 cross-session pairs and aggregate means (`0.2604–0.2875` vs `0.25` chance) lack permutation `p`-values and CIs.
- **C2a (`real_muse2_passive_vs_active_acoustic_halo`, `lines 2148–2179`):** Compares 3 **separate, non-randomized single-subject recording sessions** (`passive_canonical`, `active_halo_open_loop`, `active_halo_closed_loop`) with **zero `p`-values**, **zero session-confound caveat** (electrode placement, impedance, drowsiness/alpha drift, non-randomized order), and omits the `4-word Fisher F-ratio` promised in the comment on line 2158. Direct Mann–Whitney audit shows: `open_loop` 10 Hz alpha is *lower* than passive (`-0.0153`, `p = 0.125`), `closed_loop` vs passive alpha is marginal (`+0.0051`, `p = 0.045`, non-significant after correcting for 6 tests), and all alpha-PLV comparisons are null (`p = 0.096–0.342`).

### P1-2. Unmatched DOFs in Part B (`lines 1436–1505`) & Dual-GCV Nullspace `df_base` Bug (`line 574`) Explaining `B1 Static_EMA_Bank = 0.3622`
- Unlike Part A (exact `12 C` DOF match across EMA, FIR, Observer, CLR), Part B does **not** match DOFs or feature classes: on `muse_4ch`, `Static_Snapshot_Cov = 10`, `Static_EMA_Bank = 64` (univariate per-channel log-power only, no inter-channel coupling), while `LivingMind_PhaseSpace_Observer/CLR = 128` (32 band log-powers + 48 real PLV + 48 chiral `Im(H)`!). On `64ch`: `72` vs `1024` vs `528`.
- **Root cause of `B1 Static_EMA_Bank = 0.3622` (twofold):**
  1. *Real physics:* 16 unrotated low-pass EMAs (`alphas ∈ [0.02, 0.70]` at `256 Hz`) are all dominated by `1/f` delta/theta and fail to isolate 10 Hz alpha reactivity (`Ridge(a=100)` still scores `0.4222`).
  2. *Bug in `fit_gcv_ridge_dual_or_primal` (`line 574`):* `df_base = max(int(n_consumed_df), int(np.sum(~act)))`. Because `X_ema` (`N_tr = 48, D = 64`) is rank-deficient (`n_null_ev = 8`), line 574 wrongly inflates consumed degrees of freedom from `1` to `8` (zero eigenvalues of `X X^T` have hat-matrix weight `0/(0+a) = 0`, NOT `1`!), distorting GCV into pinning `best_a = 1e6` (grid ceiling) and dropping AUC from `0.4222 → 0.3622`. Fix: `df_base = int(n_consumed_df)`.

### P1-3. Zero-Initialized `lfilter` Warm-Start Bug Creating `420×` Transient Spike (`lines 459–464, 788–791`)
- Both `ema_abs = signal.lfilter([0.005], [1.0, -0.995], np.abs(X_bp), axis=0)` and `v_ema = signal.lfilter([0.004], [1.0, -0.996], x2, axis=0)` use default `zi = 0` rather than initializing filter state from `warm` / `v_init`.
- Consequently, `warm` / `v_init` is used ONLY at `t = 0`; at `t = 1`, the denominator drops ~200–250×:
  * `X_bp_4` slams against the `±5.0` clip across `t = 1..9+` (`[1.151, 5.0, 5.0, ...]`);
  * `CLR X_norm` spikes to **`420.0`** at `t = 1` (`[0.36, 420.0, 15.80, 11.19, 9.14, 7.93]`), blasting the IIR oscillator bank and integrating into `K_cur` from `t = 0` (persisting beyond the 5s crop `t = 320` and likely contributing to `LivingMind_PhaseSpace_CLR` losing to `LivingMind_PhaseSpace_Observer` on 3/4 montages in A1, e.g. `muse_4ch` 6W/18L `p = 0.0093`).
- Note: `warm` (`[:128]` = `2.0s`) and `v_init` (`[:64]` = `1.0s`) strictly precede `[320 : T - 320]` (`5.0s..T-5.0s`), so this is a filter-initialization bug, not future leakage. Fix: initialize `lfilter` with `zi` scaled to `warm` / `v_init`.

### P1-4. Part C2b Real Broderick Evoked Interferometry (`lines 2181–2289`): Complete Null, Bipolar N1/P2 Cancellation, Trivial Constant-50 Check, and Conceptual Mismatch with `Edge 24d`
- All 4 montages produce null onset (`128ch t = -0.66, p = 0.501`; `32ch t = -0.02, p = 0.985`; `16ch t = +0.90, p = 0.367`; `muse_4ch t = +0.935, p = 0.349`) and null N400 (`p = 0.187–0.987`) probes, even though Part A1 gets `r = +0.070` (`24/24` positive) on the exact same data.
- Causes: (i) averaging bipolar `0.5–10 Hz` EEG over `[100..250 ms]` (`np.mean(X_bp[+6:+16], axis=0)`) cancels negative N1 against positive P2; (ii) index-pairing `hi_pts[k]` with `lo_pts[k]` pairs epochs tens of seconds apart on a rigid 0.5s grid; (iii) unregularized 128D `v_dir = mean(D_tr)` is noise-dominated.
- `D_drifted = 0.5 * ((H_mat + 50.0) - (L_mat + 50.0))` (`lines 2207–2210`) merely checks floating-point subtraction of an identical constant `50.0` (not time-varying drift).
- Conceptually, per Lean's own Hard Boundary (`ZeroNNPhaseSpaceBrainManifoldCouplingLaws.lean` lines 120–121), `Edge 24d` requires **bilinear state-dependent probing `g u θ`**; passive speech-onset contrasts test an additive stimulus-evoked potential `g u` (zero Fisher gain on an independent latent state `θ`).

### P1-5. Misleading `sub001_*` Keys Holding `sub-002` Data, Stale Docstrings, and Apples-to-Oranges Stdout Table
- **Dead/misleading cache keys (`lines 1173–1175, 1182, 1209, 2070–2073, 2188, 2192, 2243`):** `part_c_cache` stores `sub-002` data under keys `sub001_env_runs`, `sub001_onset_runs`, `sub001_bp_by_montage`, `sub001_surp_events`, and line 2070 comment reads `Use real Broderick sub-001 Chapter 1` while actually reading `sub-002`.
- **Stale docstrings contradicting actual execution:**
  * Module docstring (`lines 15–23, 35`): claims `< 1e-8` FD tolerance (code uses `1e-7`, actual `max_24a_fd_err = 3.14e-8`), `16-tap Causal FIR TRF` (code uses `12`-tap stride-2), `sub-001 12 ch + sub-002 6 ch` / `18 chapters` / `sub-001 <-> sub-002` / `A3 sub-001` (code uses `sub-002 x12 + sub-004 x6 + sub-005 x6 = 24 chapters`, 3 pairs = 18 pairs, `A3 sub-002`), and C1 on Muse 2 (absent).
  * Function docstrings: line 974 (`sub-001 -> sub-002`), line 1377 (`2048-dim` vs actual `1536-dim`), line 1721 (`R04/R08/R12` vs actual code line 1754 `R04/R06/R08/R10`, mixing Task 2 + Task 4).
- **Apples-to-oranges B3 stdout print (`lines 1850–1856`):** Prints `mean_subject_auc` for `Snap`, `EMA`, `PhaseSpace`, alongside `pooled_online_auc` for `LivingCLR(online)` on the same line labeled `20-human mean AUC` (obscuring that `mean_subject_auc` for `EO_vs_EC` is identical: `0.9645` vs `0.9645`, `p = 0.861` on `64ch`; `0.9341` vs `0.9328`, `p = 0.711` on `muse_4ch`).

---

## P2 — Minor Polish & Honest-Null Reporting Notes

1. **Preserve Honest Nulls Explicitly in Any Summary/Writeup (No Overclaiming):**
   - **A1:** Against matched-DOF `Static_EMA_Bank` and `Causal_FIR_TRF`, neither `LivingMind_PhaseSpace_Observer` nor `LivingMind_PhaseSpace_CLR` reaches statistical significance on any montage (`p_holm >= 0.295` everywhere); significant wins occur only against 12×-smaller-DOF `Static_Snapshot` on `16ch/32ch/128ch` (`muse_4ch` vs Snapshot `p_holm = 0.138`).
   - **A2 (Cross-Human Sync):** Complete null across all 4 montages and all 5 arms (`mean_cca1_r ∈ [-0.042, +0.010]`, `0–1/18` sig = 5% null rate).
   - **A3 (`surp_pure_causal_resid`):** Complete null at `128ch` (`0/12` sig for Observer/CLR/FIR, `mean_r = 0.0086, mean_z = 0.165`), confirming raw surprisal tracking (`0.115`) is overwhelmingly driven by `word_onset_rhythm` (`0.109`), and noting `surp_pure_causal_resid` does not yet jointly regress out acoustic envelope / word duration.
   - **B2 (Muse 2 4-word):** All within-session (`0.20–0.30`, `p = 0.25–0.75`) and cross-session (`0.260–0.288` vs `0.25` chance) arms are at chance, with `Living_PhaseSpace_CLR_Prequential` (`0.2604`) lowest.
2. **External HuggingFace Tokenizer Cache (`line 1037`):** `os.path.expanduser("~/.cache/huggingface/hub/models--gpt2/snapshots/*/tokenizer.json")` avoids workstation path/username leaks, but creates an external cache dependency rather than a repo-local vocab lookup.
3. **Target `sosfiltfilt` & Offline Resampling Disclosure (`lines 763, 767`):** `env_bp = signal.sosfiltfilt(sos_e, env_broad)` is applied to the ground-truth stimulus target (not EEG) independently per chapter (no cross-chapter leakage), and verified `clean64` matches per-channel DC-median removal + symmetric `resample_poly(1, 8)` with zero pre-slice cross-channel mixing; document both explicitly as standard offline stimulus/decimation preprocessing.
4. **Dead locals:** Remove unused `K_live`, `K_frz` (if not coupled) and unused `env_bands8` return (`line 1146`).

---

## VERIFIED STRENGTHS

1. **Zero-NN / Zero-MKN-4 / Zero-CGAT / Zero-Host-Path Hygiene (100% Clean):** Confirmed zero neural-network imports/code, zero `MKN-4`, zero retired `CGAT`, zero bare `assert` (`_check` fail-closed helper used everywhere), and zero absolute workstation path or username leaks across both `.py` and `.json` (and verified all 3 helpers imported from `run_pilot_h2_hd_eeg_to_muse_manifold.py` are pure geometry / TextGrid / EDF+ parsers).
2. **Exact Part 0 Lean `Edge 24a–24d` Startup Gate (`lines 185–368`):** Every conjunct of `ZeroNNPhaseSpaceBrainManifoldCouplingLaws.lean` @ `375818c51` (covariant contraction, static-EMA phase lag, Riccati `alpha*`, `Bessel.R0` via overflow-safe `ive`, Adler lock + Lyapunov descent + canonical `clrDrift`, closed-loop runaway/efference-copy/margin, and differential Fisher accumulation) is verified numerically to `2.2e-16 .. 6.1e-12` (`3.14e-8` FD).
3. **Leak-Free Part A Architecture & Honest `sub-001` Forensic Audit:**
   - `subset_strict_causal_bandpass_64hz` slices `ch_idx` strictly BEFORE subset-isolated median-CAR and strictly causal `sosfilt` (verified `clean64` has no pre-slice CAR mixing).
   - `_eval_loco_speech_multi_target` implements exact fold-isolated sufficient-statistics GCV ridge (`mu_x, var_x, mu_y, XtX_z, Xty_z, yty_c` strictly excluding test chapter `te`) with exact 1,000-shift FFT circular-shift nulls (`>= 10s`) and two-sided Wilcoxon–Holm across 24 real chapters.
   - `forensic_sub001_alignment_audit` gives a sound, reproducible, honestly disclosed physical justification for excluding `sub-001` (exact-integer `+7.9..+23.3s` excess durations without trigger markers vs consistent `+3.3..+5.2s` trailing pad on `sub-002/004/005`), and A3's causal `mu_prev` deconfounding honestly exposes word-onset confounding.
   - `causal_living_clr_phase_space` strictly evolves `K_traj[t]` from `<= t - 1`, normalizes `K_norm` across bands (`axis=1`) only (zero temporal leakage), and genuinely executes canonical `clr_drift_canonical` (`frac_dK_dt_nonzero = 0.99995`).
4. **Honest Muse 2 Fixture Hygiene & Strict Prequential Causality in B2:** Synthetic `muse_autosave_core4_*.npz` fixtures are cleanly excluded and logged; `Living_PhaseSpace_CLR_Prequential` strictly predicts `y_dst[t]` *before* updating `A_mat, B_mat, mu_q, var_q`; near-chance 4-word accuracies are reported candidly.
5. **Genuine Un-Interleaved PhysioNet `Rest_vs_MI` Signal (`B3`):** On `Rest_vs_MI` (where natural PhysioNet trial ordering is preserved without label-conditioned reordering), `LivingMind_PhaseSpace_Observer` beats `Static_EMA_Bank` on both `64ch` (`+0.0399`, 16W/4L, `p = 0.00059`) and `muse_4ch` (`+0.0268`, 16W/4L, `p = 0.0206`), and causal online centering further raises both `mean_subject_auc` (`p = 0.00048` on `64ch`, `p = 0.0094` on `muse_4ch`) and `pooled_online_auc` (`0.7010 → 0.7460` on `64ch`, `0.7323 → 0.7832` on `muse_4ch`) — pending Holm correction, matched DOFs, and accurate naming.
6. **Explicit Epistemic Labeling in C1 (`HYBRID REAL-EEG + SIMULATED FEEDBACK LOOP`)** and clean machine-precision (`~1–3e-15`) verification of exact efference-copy (`g_hat = g`) under both `0 ms` and `187.5 ms` ERP delay.

---

## Verbatim Independent Referee Delivery — Round 2 (`2026-12-11T05:35:52Z`)

# Round-2 Cold Adversarial Referee Report — Pilot K8 (`Edge 24a–24d`)

**Audited Artifacts (Freshly Regenerated):**
- Script: `wt-platonic-bci-k6/experiments/zero_nn_eeg_manifold/run_pilot_k8_phase_space_eeg_living_mind_coupling.py` (2,648 lines)
- Receipt: `wt-platonic-bci-k6/experiments/zero_nn_eeg_manifold/results_pilot_k8_phase_space_eeg_living_mind_coupling.json` (7,233 lines)

---

## ROUND-2 VERDICT: `NEEDS_REVISION` (1 Single Remaining Surgical `P0` Defect; All Other Round-1 `P0`/`P1` Items Verified CLOSED!)

Every Round-1 finding in **Part 0, Part A, Part B1, Part B2, Part B3 Clean CV, Part C1, and Part C2** (`P0-2`, `P0-3`, `P1-1..P1-5`) has been cleanly, thoroughly, and verifiably closed — AND the full-space $SO(D)$ blind Oja tracker in Part B3 Drift genuinely eliminates oracle `u_orth` and future-mean leakage.

However, Round-2 line-by-line inspection + read-only white-noise testing caught **one newly introduced `P0` defect inside the Part B3 Blind Drift `CLR` coupling update (`lines 2085–2087`)** that would be immediately fatal under hostile peer review. Fix this single item cleanly and Pilot K8 is ready for `APPROVED`.

---

## Remaining `P0` — Blocking Defect (1 Item Only)

### P0-1b. Part B3 Blind Drift (`lines 2085–2087, 2142–2147, 2160–2161`): Apples-to-Oranges & White-Noise-Tautological `live_K_blind_oja_end` vs `live_K_frz_end`

Look at `lines 2085–2087`:
```python
c_blind = float(np.clip(np.dot(w_live, w_prev), -1.0, 1.0))
K_live = float(np.clip(K_live + 0.15 * float(clr_drift_canonical(0.20, 6.92, c_blind, K_live)), 0.05, 4.0))
K_frz = float(np.clip(K_frz + 0.15 * float(clr_drift_canonical(0.20, 6.92, math.cos(theta_t), K_frz)), 0.05, 4.0))
```

**Why this is a blocking `P0` flaw (verified by direct read-only test):**
1. **`c_blind = dot(w_live, w_prev)` is a tautological step-size invariant, NOT brain-manifold alignment:**
   - Because `eta_oja = 0.04` is small, `dot(w_live, w_prev) ≈ 1 - O(eta_oja^2)` **no matter what the input is**.
   - *Direct read-only white-noise test (exact lines 2076–2086 on `N(0, I_128)` white Gaussian noise):* `min c_blind = 0.994531`, `mean c_blind = 0.999122`, **`K_live_end = 0.8139`** (identical to the reported real-EEG `live_K_blind_oja_end = 0.8106`, even when `end_cos_blind_oja_posthoc = -0.3311` is *anti-aligned* on `muse_4ch severe_drift_pi`!).
2. **Apples-to-oranges asymmetry against `K_frz`:**
   - `K_live` (`0.7825 / 0.8106`) is driven by step-to-step self-dot-product `dot(w_t, w_{t-1})`, whereas `K_frz` (`0.3654`) is driven by the **oracle** true drift cosine `math.cos(theta_t)`.
   - If the *same* `c_blind = dot(w_t, w_{t-1})` formula were applied to the Frozen bridge (`w_t ≡ w_hat`), it would yield `c_blind ≡ 1.0000` and **`K_frz_end = 0.8145` (HIGHER than `K_live_end = 0.7825`!)**.
   - Presenting `live_K_frz_end = 0.3654` next to `live_K_blind_oja_end = 0.8106` (and printing `K_end=0.37` vs `K_end=0.78` as `CLR` survival) therefore compares two completely incompatible quantities, one of which reinforces identically on pure white noise.
3. **Geometric explanation of why post-hoc `end_cos_blind_oja_posthoc` was `0.0576` (and all 6 `canonical_clr_drift_*_living` were negative) despite `AUC = 0.8807`:**
   - Verified directly on `64ch S001`: ridge hyperplane `w_hat` has small cosine with the subject's dominant EO/EC variance eigenmode `v_pc1` (`|<v_pc1, w_hat>| = 0.0900`), yet `AUC(v_pc1) = 1.0000`!
   - Under full-$SO(D)$ `severe_pi` rotation, blind Oja genuinely locks onto the rotated dominant cortical manifold axis `v_pc1(theta_end)` to **`|<w_live, v_pc1(theta_end)>| = 0.8960`** (`AUC = 0.9923`, well above `c_crit = 0.6037` at `r = 6.92, K = 0.60`!), whereas comparing `w_live` against `w_hat(theta_end)` gives only `0.1042` merely because Oja tracks `v_pc1`, not ridge-whitened `w_hat`!

**Exact Surgical Fix Required for `APPROVED`:**
1. **Symmetric blind observable for `K_live` AND `K_frz`:** Compute the **EXACT SAME** data-coupled blind alignment observable `c_data(w, xc)` for BOTH `w_hat` (Frozen) and `w_live` (Blind Oja) — e.g., variance-capture / cosine alignment against the centered data stream `xc` (or causal normalized Rayleigh/explained-variance alignment `|dot(xc, w)| / ||xc||` scaled against the initial training alignment baseline, OR causal sign-consistent projection coherence on `xc`), AND assert in a quick sanity check / receipt field that on pure isotropic white noise `K_live` is **pruned** (`K_end < K_init`, `clrDrift < 0`), NOT reinforced!
2. **Symmetric post-hoc `Edge 24b` manifold-angle telemetry:** Report BOTH:
   - alignment to rotated ridge `w_hat(theta_end)` (explaining honestly why Oja converges toward `v_pc1` rather than ridge `w_hat`), AND
   - alignment to the rotated dominant cortical EO/EC manifold eigenmode `v_pc1(theta_end)` (computed identically for Frozen `v_pc1(0)` vs Blind Oja `w_live`), where `K_frz_posthoc` and `K_live_posthoc` use the **same** ground-truth alignment formula!

---

## P2 — Minor Polish Items (Quick Sweeps Alongside `P0-1b`)

1. **Dead cache key + 2-word docstring artifact (`lines 52, 1215, 1224`):** `part_c_cache["sub002_surp_events"]` is still populated in Part A (`lines 1215, 1224`) but never read in Part C after removing the N400 differential probe from C2b; remove it and drop `& N400` from docstring `line 52` (N400 lives in Part A3).
2. **C1 `Causal_Dither_IV_RLS` parameter transparency (`lines 2259, 2327, 2589`):** Add `"dither_sigma": 0.30` and `"open_loop_cal_ticks": 256` (`4.0s`) explicitly to `c1_hybrid_real_eeg_closed_loop_efference_copy` in the JSON receipt, and tighten `"tiny known white instrumental dither probe"` in `rls_endogeneity_note` to state the exact `sigma = 0.30` amplitude + `4.0s` open-loop calibration handoff.
3. **B2 pooled permutation independence note (`line 1767`):** Add a 1-line note on `cross_session_summary` clarifying that pooling all 6 ordered pairs (`480` trials) reuses each 80-trial destination session twice (does not change any conclusion since all PhaseSpace/CLR arms are null `p = 0.116–0.310`).

---

## VERIFIED ROUND-2 CLOSURES (All Confirmed Clean Line-by-Line)

- **Hygiene (100% Clean):** `0` host-path/username leaks, `0` `CGAT`, `0` bare `assert`, `0` `MKN-4` code, `0` neural networks, `0` stale `sub001_*` cache keys, `0` non-causal `signal.hilbert` in C1.
- **Part 0 (`verify_edge24_lean_laws`):** Exact Lean `Edge 24a–24d` residuals `< 1e-11` alg / `3.14e-8 < 1e-7` FD (docstring now matches `1e-7`).
- **Part A (`P1-3` Warm-Start & `P1-5` Keys/Docstrings CLOSED):** `_causal_ema_warm_started` verified mathematically (`lfilter_zi` scaled to `warm_vec`) and empirically (`max_X_norm_t1_to_10` dropped from `420.0` → **`2.35–3.00`** across all 4 montages); `sub002_*` keys and docstrings cleanly aligned; honest A1/A2/A3 receipts preserved.
- **Part B1 & B3 Clean (`P0-2`, `P1-1`, `P1-2`, `P1-5` CLOSED):**
  - ALL label-conditioned `EO, EC` alternation completely eliminated.
  - Exact matched-DOF `Static_EMA_Bank_8` vs `PhaseSpace_BandOnly_8` (`32D` on `muse_4ch`, `512D` on `64ch`) added, and dual-GCV `df_base = int(n_consumed_df)` bug fixed (`line 585`) — yielding a genuine family-wise Holm-surviving matched-DOF win on `64ch Rest_vs_MI` (`+0.0399`, `18W/2L`, `p_wilcoxon = 0.00102`, **`p_holm_family16_2s = 0.0132`**).
  - `LivingMind_PhaseSpace_CausalMeanEMA` (`mean_abs_dK_dt = 0.0`) cleanly separated from genuine `LivingMind_PhaseSpace_CLR` (`mean_abs_dK_dt = 0.0155–0.0175`, strictly causal `_apply_causal_clr_band_weights`, memory layout verified C-order exact).
  - True chronological `R01 → R02` dwell-time collapse (`-0.191`, `p_holm16 = 9.16e-5`) honestly exposed alongside 10-seed label-blind random order (`pooled = 0.9662` / `0.9302`); family-wise Holm16 (clean) and Holm6 (drift) implemented cleanly; stdout strictly apples-to-apples.
- **Part B2 (`P1-1` CLOSED):** 1,000-shuffle `p_perm_1s` added to every within-session arm (with genuine `clr_drift_canonical` on `CLR_Unsup`), every cross-session pair arm, and pooled summary; synthetic `muse_autosave_core4` fixtures excluded.
- **Part B3 Full-$SO(D)$ Blind Rotation & Oja Tracker (`P0-1` Core CLOSED):** Verified `_rot_full_sod_vec` preserves inner products to `1.11e-15` and rotates all `D` dimensions (`|<w, w_r> - cos(theta)| = 5.55e-17`) with zero oracle `u_orth`, zero future-mean leak (`Xs = (eo_ps_X[si] - mu_raw) / sd`), and genuine Holm-surviving blind Oja AUC recovery under severe drift (`64ch`: `0.5805 → 0.8807`, `p_holm6 = 2.29e-5`; `muse_4ch`: `0.5162 → 0.7096`, `p_holm6 = 1.31e-3`) alongside honest chronological dwell-failure disclosure. *(Pending only `P0-1b` symmetric `K_live` / `K_frz` fix above!)*
- **Part C1 (`P0-3` CLOSED):** Strictly causal `causal_complex_phase_space_bank` TP9 drives on **both** Broderick `sub-002` (4 Hz) and real Muse 2 `rest_ec` (10 Hz, sliced strictly past `[:128]` warmup); exact delayed polynomial spectral radius (`1.0371` / `1.0422`); honest `unstable_blowup: true` + `rms_ratio` on `1.05x` margin sweep; honest Naive RLS endogeneity failure paired with verified strictly-causal, mathematically unbiased `Causal_Dither_IV_RLS` (`g_err = 0.068, corr = 0.9348` Broderick `0 ms`; `g_err = 0.053, corr = 0.9891` Muse 2 `0 ms`; `g_err = 0.029, corr = 0.9745` Muse 2 `187.5 ms`).
- **Part C2 (`P1-1` & `P1-4` CLOSED):** C2a adds 6-test MWU+Holm, 4-word Fisher F-ratio, and explicit non-randomized single-subject session-confound caveat; C2b replaces bipolar-cancelling mean with adjacent N1-P2 contrast + realistic time-varying linear ramp drift (`748x` suppression) + explicit Lean `Edge 24d` Hard Boundary note while honestly reporting the real single-trial null.

---

## Verbatim Independent Referee Delivery — Round 3 (`2026-12-11T06:28:47Z`)

# Round-3 Cold Adversarial Referee Report — Pilot K8 (`Edge 24a–24d`)

**Audited Artifacts (Freshly Regenerated):**
- Script: `wt-platonic-bci-k6/experiments/zero_nn_eeg_manifold/run_pilot_k8_phase_space_eeg_living_mind_coupling.py` (2,711 lines)
- Receipt: `wt-platonic-bci-k6/experiments/zero_nn_eeg_manifold/results_pilot_k8_phase_space_eeg_living_mind_coupling.json` (7,281 lines)

---

## FINAL ROUND-3 VERDICT: `APPROVED`

Every `P0`, `P1`, and `P2` finding from Rounds 1 and 2 has been cleanly closed and independently verified against both the script and the regenerated JSON receipt, with zero regressions and zero remaining blocking or serious defects.

---

## Round-3 Verification Summary

### 1. `P0-1b` Verified CLOSED — Symmetric Rayleigh-CLR Observable, Fail-Closed White-Noise Control & Symmetric Post-Hoc Telemetry (`lines 2014–2233`)
- **Strict Symmetry (`lines 2014–2018, 2122–2127`):** The tautological `dot(w_live, w_prev)` and asymmetric oracle `cos(theta_t)` updates are completely gone. Both Frozen (`w_hat`) and Blind Oja (`w_live`) now feed the exact same data-coupled blind observable `_c_rayleigh_sym(w, xc) = tanh(((xc·w)^2 / ||xc||^2 - 1/D) / (2/D))` into canonical `clr_drift_canonical(0.20, 6.92, c, K)`.
- **Independent 50-Seed White-Noise Negative Control Verification:** Beyond the script's fail-closed `_check(K_wn_f < 0.50 and K_wn_l < 0.50)` (`64ch`: `0.3516` / `0.3455`; `muse_4ch`: `0.3455` / `0.3488`), independent read-only testing across **50 random `N(0, I_D)` seeds** confirmed 100% pruning below `K_init = 0.60` for both arms:
  - `D = 128` (50/50 seeds): `K_frz = 0.3463 [max 0.3819]`, `K_oja = 0.3493 [max 0.3949]` (`all < 0.50: True`).
  - `D = 528` (50/50 seeds): `K_frz = 0.3487 [max 0.3799]`, `K_oja = 0.3524 [max 0.3919]` (`all < 0.50: True`).
- **Real-EEG Full-$SO(D)$ Blind Drift Receipts (Zero Oracle `u_orth`, Zero Test-Mean Leak, Exact `Holm-6` verified to `0.000e+00`):**
  - `64ch severe_drift_pi`: Frozen `AUC = 0.4351` (`sym_K = 0.4564`, `|v_pc1| = 0.0932`, `clr = -0.02933`) vs Blind Oja+CLR `AUC = 0.8659` (`+0.4308`, `18W/2L`, `p_wilcoxon = 9.54e-6`, `p_holm_family6 = 4.77e-5`, `sym_K = 0.7635`, `|v_pc1| = 0.8464`, `clr = +0.01394 > 0`).
  - `muse_4ch severe_drift_pi`: Frozen `AUC = 0.4889` (`sym_K = 0.3987`, `|v_pc1| = 0.1275`, `clr = -0.02736`) vs Blind Oja+CLR `AUC = 0.7337` (`+0.2448`, `20W/0L`, `p_wilcoxon = 1.91e-6`, `p_holm_family6 = 1.14e-5`, `sym_K = 0.5664`, honestly subcritical `|v_pc1| = 0.5924`, `clr = -0.00065`).
  - Both signed/unsigned `v_pc1` cosines and rotated ridge cosines are reported symmetrically post-hoc (never fed back into the online loop), and chronological `R01 → R02` single-class dwell failure (`0.6405` / `0.4705`) remains explicitly logged.

### 2. `P2-1`, `P2-2`, `P2-3` Verified CLOSED
- **`P2-1`:** Dead `part_c_cache["sub002_surp_events"]` removed (`0` occurrences) and stale `& N400` removed from docstring `line 52`.
- **`P2-2`:** `dither_sigma: 0.3`, `open_loop_cal_ticks: 256`, and `open_loop_cal_sec: 4.0` explicitly logged in `c1_hybrid_real_eeg_closed_loop_efference_copy`, and `rls_endogeneity_note` accurately specifies the 4.0s open-loop active probe calibration (`sigma = 0.30`).
- **`P2-3`:** `pooled_independence_note` explicitly logged in `b2_real_muse2_cross_session_drift`.

### 3. Full End-to-End Hygiene & Epistemic Integrity Check
- `0` host-path/username leaks, `0` `CGAT`, `0` bare `assert`, `0` neural networks, `0` `MKN-4` code, `0` label-conditioned EO/EC interleaving, `0` stale `sub001_*` cache keys, `0` non-causal `signal.hilbert` in C1.
- Every honest negative / failure mode across Parts A, B, and C (A1 matched-DOF parity, A2 cross-human null, A3 `128ch` pure-semantic residual null, B2 4-word Muse 2 chance, B3 56s chronological dwell collapse, B3 `muse_4ch` subcritical `|v_pc1| = 0.5924`, C1 Naive RLS zero-delay endogeneity failure, C2a non-randomized session confound + null PLV, C2b single-trial N1-P2 null + Lean `Edge 24d` Hard Boundary) is candidly preserved in the JSON receipt.

*(Two non-blocking micro-typos in internal code comments only, safe to leave or touch up opportunistically: docstring `line 1786` writes `20 label-blind random orders` for B3 clean where the code/JSON runs and accurately names `10seed`; internal docstring `line 2298` still uses the word `tiny` while the JSON receipt accurately logs `dither_sigma = 0.30` + `4.0s` calibration.)*

**Pilot K8 is `APPROVED` for archival and synthesis.**

