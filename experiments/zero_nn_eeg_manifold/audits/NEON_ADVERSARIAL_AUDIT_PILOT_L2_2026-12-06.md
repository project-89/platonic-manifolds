# Independent Cold Adversarial Referee Audit — Pilot L2 (`Non-Abelian Gauge Curvature + Online Causal Burg EEG`)

- **Date:** 2026-12-06
- **Audited Artifacts (Read Directly From Disk & Independently Recomputed):**
  - `platonic-manifolds/experiments/zero_nn_eeg_manifold/run_pilot_l2_gauge_curvature_and_causal_burg_eeg.py` (1,270 lines)
  - `platonic-manifolds/experiments/zero_nn_eeg_manifold/results_pilot_l2_gauge_curvature_and_causal_burg_eeg.json` (1,521 lines)
  - Lean 4 references in `foundation/Foundation/Rung0_Substrate/`:
    - `GaugeCoherenceCapitalAndMetriplecticDynamics.lean` (L288–305)
    - `ChiralGaugeCrystalStabilityAndHolonomyPrecision.lean` (L168–179, L224–225, L269–270)
    - `UnifiedGaugeMetriplecticAscent.lean` (L228–231)
    - `CausalBurgShermanMorrison.lean` (L158–178, L578–586)
    - `ScaleInvariantActiveProbingLaws.lean`
- **Verdict:** **`APPROVE WITH CAVEATS`** (`0 P0 · 6 P1 · 5 P2`)

---

## Executive Summary (Verbatim)

- **P0 (Blockers): 0** — Strictly pure-physics zero-NN/zero-backprop (0 ML/NN imports transitively); zero spatial CAR leakage; zero test/future label leakage across Parts 1, 1B, 2, 2B, 3, 3B, 3C; core Lean 4 `su(2)_L ⊕ su(2)_R`, Yang–Mills gauge capital, Cayley `SO(4)`, plaquette/group-commutator, and cumulative `smUpdate` definitions match the Lean 4 source verbatim; all 8 Holm–Bonferroni tables and exact binomial/McNemar counts independently verified to exact match; 0 NaNs/Infs; 0 local path leaks; `foundation/` and `living-mind/` untouched by Pilot L2.
- **P1 (Major Caveats): 6** (must be stated plainly alongside any claim or ledger entry; P1-1 self-check/docstring mismatch should be patched in any follow-up pass).
- **P2 (Minor Polish): 5**.

---

## 8-Vector Forensic Audit Summary

### Vector 1 — Zero NN / Zero Backprop / Zero ML Imports: **PASS**
- Direct imports: stdlib (`json`, `math`, `sys`, `time`, `pathlib`, `typing`), `numpy`, `scipy.stats`, and local zero-NN physics modules.
- Transitive `sys.modules` audit upon importing `run_pilot_l2_gauge_curvature_and_causal_burg_eeg`: **0 banned ML/NN packages** (`torch`, `sklearn`, `tensorflow`, `keras`, `jax`, `mne`, `xgboost`, `lightgbm`, `transformers`, etc. all absent). Strictly linear algebra (`eigh`, `solve`, `einsum`, ridge GCV, Mahalanobis whitening, prototypes, nonparametric statistics).

### Vector 2 — Exact Bit-for-Bit Fidelity to Lean 4 Definitions & Self-Checks: **PASS ON CORE PRIMITIVES / P1-1 ON FORGETTING SELF-CHECK**
- **Verified verbatim matches:**
  - `SELF_DUAL_SU2_4` (L98–105) == `UnifiedGaugeMetriplecticAscent.lean` L228–231 (`selfDualSU2_4`).
  - `ANTI_SELF_DUAL_SU2_4` (L108–115) == `ChiralGaugeCrystalStabilityAndHolonomyPrecision.lean` L168–171 (`antiSelfDualSU2_4`).
  - `su2_chiral_coords_4d` (L118–125) == `su2LCoord`, `su2RCoord` (L174–179: `frobInner / 4`).
  - `gauge_family_invariants` (L128–156) == `gaugeGram`, `gaugeCurvature` (`∑_{a<b} = (1/2)∑_{a,b}` by skew/antisymmetry of `[Ω_a, Ω_b]`), `participationRatio`, `normalizedGaugeCapital` (`GaugeCoherenceCapitalAndMetriplecticDynamics.lean` L288–305).
  - `plaquetteDefect` (`log1p(‖R_a R_b R_c - I‖_F²)`, L382–383) and `groupCommCurv` (`log1p((1/2)∑_{a,b}‖[R_a, R_b]‖_F²)`, L384–391) match `ChiralGaugeCrystalStabilityAndHolonomyPrecision.lean` L224–225, L269–270 (applied to 3 band Cayley rotations `R_{b,τ} ∈ SO(4)`).
  - `cayley_so` (L159–163): `(I + Ω)^{-1}(I - Ω) = (I - Ω)(I + Ω)^{-1} ∈ SO(4)`.
  - `sm_update_exact` (L166–181, `tau=1.0`) and `causal_burg_stream_innovations` (`gamma=1.0`, L203–215) match `CausalBurgShermanMorrison.lean` `smUpdate` (L158–161), `causal_burg_logDet_telescoping_info_gain` (L578), and `causalBurgTangentForce` (L176–178).
- **MISMATCH FLAGGED (see P1-1):** `run_lean_self_checks_l2` (`causal_burg_forgetting_sm_inverse_err`, L454–461) tests the **old decaying-ridge formula** `sm_update_exact(P_fg / gam, z)` (`S_fg = gam * S_fg + z zᵀ`), NOT the stationary ridge-floored `S_prev = eps0*I + G` dense `np.linalg.solve` (`O(D³)`) branch actually executed in `causal_burg_stream_innovations` (`gamma < 1.0`, L216–235). Moreover, `CausalBurgShermanMorrison.lean` contains **zero** forgetting-factor (`gamma`) theorems.

### Vector 3 — Part 1 (20-Human PhysioNet 4ch LOSO): **ZERO LEAKAGE / P1-6 ON L/R MI DEGRADATION**
- Subset-strict referencing verified: `obs_idx = [42, 24, 28, 43]` (`T9..`, `Af7.`, `Af8.`, `T10.`) and `fpz_idx = 22` (`Fpz.`), sliced BEFORE `X_sub - X_fpz` (zero spatial CAR leak from the other 59 channels).
- Strict 20-fold LOSO verified (`eval_20human_loso_binary_strict`, L585–603): held-out `s_te` never enters `w_u`, `mu_g`, or `sd_g`.
- All 2 Part 1 Holm tables (`holm_bonferroni_gauge_auc`, `holm_bonferroni_scale_inv_online_acc`) independently recomputed: **exact match**, and **0/16** comparisons survive `p_Holm < 0.05` (best: `rest_vs_imagery` `p_Holm = 0.30464`).
- **Flagged (P1-6):** On `imagined_left_vs_right_hand`, adding gauge chiral features causes a large degradation (`0.5829 → 0.5039`, `-0.0791`, 3 wins / 16 losses, one-sided `p_greater = 0.99995` ⇒ two-sided `p ≈ 0.0001` harm; `gauge_chiral_only` drops to `0.4426`).

### Vector 4 — Part 1B (20-Human `Causal Burg` Transition Detector): **ZERO LEAKAGE / P1-5 CONFOUNDS**
- `Xeo4` and `Xec4` filtered completely separately (`apply_subset_strict_reference_and_filter` on `R01` and `R02` independently; edge windows `k=0` and last dropped) ⇒ **zero cross-splice filter ringing**.
- `mu_tr, sd_tr` computed strictly from the 19 training subjects (`u != s_te`), and `I_sm[t]` computed strictly BEFORE updating `P` / `G`.
- **Independent null & real-EEG EO-only controls run by referee:**
  - *Stationary zero-transition null (`n1=28, N=56, D=360`, correlated single state, 100 reps):*
    - `gamma=1.0`: `ratio_onset_over_pre = 0.9511` (`< 1`, conservative!), `AUROC = 0.5185 ± 0.0788`, **`onset > settled` = `100.0%` false-positive rate!**
    - `gamma=0.90`: `ratio_onset_over_pre = 0.9853`, `AUROC = 0.4294 ± 0.1384` (conservative!), `onset > settled` = `56.0%`.
  - *Real PhysioNet uninterrupted EO-only control (`R01` split at midpoint `n1=14`, 20 humans, ZERO transition):*
    - `gamma=1.0`: `mid/pre = 0.963x` (`6/20`, `p_pre = 0.9513`), `AUROC = 0.4900`, **`mid > late` = `14/20`, `p_set = 0.01479` (false positive from monotonic `1/t` decay!)**.
    - `gamma=0.90`: `mid/pre = 0.978x` (`6/20`, `p_pre = 0.9232`), `AUROC = 0.4658`, `mid > late` = `12/20`, `p_set = 0.31076` (clean null).
  - **Conclusion:** Part 1B's `onset > pre` and `AUROC` gains are genuine and conservative, BUT `wilcoxon_p_onset_gt_settled = 1e-6` under `gamma=1.0` is confounded by `1/t` decay, and both Part 1B and Part 2B splice two separate recording runs (`R01`+`R02` / `rest_eo`+`rest_ec`) rather than a single continuous transition.

### Vector 5 — Part 2 & Part 2B (Live Muse 2 EO/EC & Causal Burg): **ZERO LEAKAGE / P1-2 & P1-3 CAVEATS**
- `w_gen_u, mu_p, sd_p` fit strictly on 20 PhysioNet humans (ZERO Muse samples/labels touched).
- `prequential_causal_online_scores` (L538–556) strictly causal: `sum_x` and `ema_s` update strictly AFTER scoring `t` (`n_meo = 28, n_mec = 28, N = 56`; `interleaved_4s_blocks` uses all 56 windows).
- `few_shot_edge16c` (L921–940) verified: exact 1-window (2s) guard gap (`gap = 2` indices, 0 overlap; `k=2 → 4 cal / 50 test`, `k=4 → 8 cal / 46 test`, `k=8 → 16 cal / 38 test`), `mu_c, sd_c` strictly from `cal_i`.
- **Cold zero-shot & ordering asymmetry flagged (P1-2, P1-3):**
  - Cold `threshold = 0.0` online accuracy STILL fails on `native` (`0.5179`, `p = 0.44693` for `raw_4ch_b5_dip`, `scale_inv_base_no_gauge`, `scale_inv_plus_gauge_chiral`, `raw_4ch_b5_dip_plus_gauge`); **0/10** arms survive Holm (`best = subset_car|gauge_chiral_only` `0.6786`, `p = 0.00523`, `p_Holm = 0.052274`).
  - Diagnostic on `native|scale_inv_plus_gauge_chiral`: EO cold scores average `+1.2058` (`96.4% >= 0`), EC average `+2.6182` (`100.0% >= 0`) ⇒ 55/56 predicted as EC! This positive domain offset directly causes the `+21.4%` prequential ordering gap (`ec_then_eo` `0.7857` [EO `78.6%`, EC `78.6%`] vs `eo_then_ec` `0.5714` [EO `28.6%`, EC `85.7%`]).
- **Part 2B (`Live Muse 2 Causal Burg`):** Single-subject `N=56`, only `47` candidate onset locations (`min possible exact_onset_location_p = 1/48 = 0.0208`); all 4 tests are statistically null (`p = 0.1250–0.6042`, `EC→EO` AUROC `0.3403` / `0.4792`).

### Vector 6 — Part 3 (`Muse 2 4-Word combined_240`): **ZERO LEAKAGE / P1-4 BASELINE-COLLAPSE NUANCE**
- `combined_240` verified: 3 balanced sessions (`canonical`, `halo_closed`, `halo_open`, 80 trials each, 20 per word).
- `GoldilocksWhitener`, `_raw_goldilocks_transform`, and class centroids fit strictly inside `tr` for both 5-fold CV and 3-session LOSO; each trial filtered/sliced independently (`zero` leakage).
- All 4 Holm–Bonferroni tables (`5fold_cv`, `leave_one_session_out`, `mcnemar_5fold_vs_raw4`, `mcnemar_loso_vs_raw4`) independently recomputed from raw `hits`, `n10`, `n01`: **100% exact match**, and `hits(cand) - hits(raw4) == n10 - n01` verified for every pair.
- **Sharp nuance flagged (P1-4):** `subset_car|gauge_chiral_only` (`75/240 = 31.25%`) and `subset_car|scale_inv_plus_gauge_chiral` (`69/240 = 28.75%`) beat `subset_car|raw_4ch_b5_dip` in Holm-corrected McNemar LOSO (`p_Holm = 0.01734` and `0.03659`), **largely because `subset_car|raw_4ch_b5_dip` collapsed 4.58% BELOW 25% chance (`49/240 = 20.42%`, `-11` hits below 60)**! Against 25% chance, **0/10 LOSO arms survive Holm** (`subset_car|gauge_chiral_only` raw `p = 0.01694`, `p_Holm = 0.16939` NS; `scale_inv_plus_gauge_chiral` raw `p = 0.10376`, `p_Holm = 0.93388` NS).

### Vector 7 — Part 3B (`17-Page Story`) & Part 3C (`16m Continuous Story Causal Burg`): **ZERO LEAKAGE / HONEST NULLS**
- Part 3B: True BLE monotonic unwrapped timestamp interpolation (`np.interp`), strict LOO `GoldilocksWhitener` on 16 train pages, 1,000 label permutations, full Holm across 10 arms. Honest complete null (best `native|raw_4ch_b5_dip = 0.5798`, `p = 0.18681`, all 10 `p_Holm = 1.0`; all gauge arms `< 0.44`).
- Part 3C: `Z_cont` standardized strictly on 20 PhysioNet humans (zero story future statistics); honest complete null (`gamma=1.0`: `p = 0.8212`; `gamma=0.90`: `p = 0.5405`). Note `16/16` adjacent pages switch sectors (`page_sectors = [0,1,4,5,3,2,6,7,0,1,5,3,2,4,7,6,0]`), so `page_turn` and `sector_switch` are identical event sets.

### Vector 8 — Numerical Hygiene, Path Leaks & Repo Isolation: **PASS**
- **0 NaNs, 0 Infs** across the entire 1,521-line JSON receipt.
- **0 local path leaks** in either `.py` or `.json`.
- **Repo isolation verified:** `foundation/` and `living-mind/` untouched by Pilot L2.

---

## CLASSIFIED FINDINGS

### P0 — Blockers
*None (0 P0 findings).*

### P1 — Major Caveats
1. **[P1-1] Forgetting-Factor Self-Check / Code / Lean-Claim Triple Mismatch (`run_lean_self_checks_l2` L454–461 vs `causal_burg_stream_innovations` L216–235 & Docstring L19–22):** `causal_burg_forgetting_sm_inverse_err` tests the retired decaying-ridge formula `sm_update_exact(P_fg / gam, z)` (`S_fg = gam*S_fg + z zᵀ`), NOT the executed stationary `S_prev = eps0*I + G` dense `O(D³)` `np.linalg.solve` branch (independently verified by referee to `1.14e-12`), and `CausalBurgShermanMorrison.lean` proves cumulative `γ=1.0` only.
2. **[P1-2] Docstring Overclaim on Solving Cold Zero-Shot `0.50` Threshold Failure + Per-Channel Gain Invariance Discovery:** 0/10 arms survive Holm (`p_Holm < 0.05`) on cold `threshold = 0.0` Muse 2 accuracy; `native` spectral arms remain `0.5179` (`p = 0.44693`, 55/56 predicted EC). Direct test confirms `raw_4ch_b5_dip` is already global-gain invariant (`5.56e-11`); under **per-channel** electrode gain scaling `[1, 2.5, 0.3, 4]`, BOTH `b5` (`2.53`) and `s_base` (`2.96`, broken by `rel_spat`) fail, whereas **`g_chiral` (`6.22e-13`) and `dip` (`3.46e-11`) are strictly per-channel gain invariant** — explaining why only `subset_car|gauge_chiral_only` achieved nominal cold accuracy (`0.6786`, `p=0.00523`, `p_Holm=0.05227`).
3. **[P1-3] Large `eo_then_ec` vs `ec_then_eo` Ordering Asymmetry in Part 2 Prequential Causal Online Adaptation:** Positive domain offset (`EO +1.21`, `EC +2.62`) creates a `+21.4%` ordering gap (`ec_then_eo` `0.7857` vs `eo_then_ec` `0.5714`); only `interleaved_4s_blocks` (`0.7500` running center, `0.8036` EMA) cleanly isolates zero-label adaptation without start-state bias.
4. **[P1-4] Part 3 `4-Word` Paired McNemar LOSO Holm Hit Driven Largely by Below-Chance Baseline (`20.42%`) + Within-Session Mixing in 5-Fold CV:** `subset_car|raw_4ch_b5_dip` collapsed to `49/240 = 20.42%` (`-11` hits below 25% chance), driving `42%` of `gauge_chiral_only`'s `+26`-hit McNemar edge (`75` vs `49`, `p_Holm = 0.01734`) and `55%` of `scale_inv_plus_gauge_chiral`'s `+20`-hit edge (`69` vs `49`, `p_Holm = 0.03659`). Against 25% chance, 0/10 LOSO arms survive Holm (`gauge_chiral_only` `p_Holm = 0.16939`). On 5-fold CV, `native|scale_inv_plus_gauge_chiral` (`34.58%`) survives chance Holm (`p_Holm = 0.00580`) but fails McNemar Holm vs `raw_4ch_b5_dip` (`p_Holm = 0.30362`).
5. **[P1-5] Part 1B / Part 2B `Causal Burg`: `gamma=1.0` `onset > settled` Confounded by `1/t` Decay + Spliced-Run vs Continuous-Stream Caveat:** Under `gamma=1.0`, `wilcoxon_p_onset_gt_settled = 1e-6` is confounded by `1/t` decay (`100%` FP in stationary null; `p = 0.01479` FP on real uninterrupted EO-only `R01`), whereas `onset > pre` and `AUROC` are unbiased/conservative (`EO-only p_pre > 0.92`, `AUROC = 0.466–0.490`). Both Part 1B and Part 2B splice two separate runs (`R01`+`R02` / `rest_eo`+`rest_ec`), while Part 2B (`N=56`) and continuous Part 3C (16m story) are null.
6. **[P1-6] Part 1 `imagined_left_vs_right_hand` Severe Degradation from Gauge Features Obscured by One-Sided Wilcoxon:** Adding gauge chiral features drops cross-subject L/R MI AUC from `0.5829 → 0.5039` (`-0.0791`, 3 wins / 16 losses, one-sided `p_greater = 0.99995` ⇒ two-sided `p ≈ 0.0001` harm; `gauge_chiral_only = 0.4426`).

### P2 — Minor Polish
1. **[P2-1]** Acausal zero-phase `sosfiltfilt` upstream of Causal Burg (qualify as causal Burg recursion on zero-phase bandpassed windows).
2. **[P2-2]** Docstring dimension (`dip_4 = 84D`, `scale_inv_base = 179D`) and Lean citation notes.
3. **[P2-3]** Unused `rng_mb` in Part 2B; 1,000 shifts with replacement from 470 unique shifts in Part 3C; `16/16` page turns = sector switches.
4. **[P2-4]** Degenerate `tr_g <= 1e-12` returns `pr_g = 1.0` vs Lean `0`; unused `f_norm`.
5. **[P2-5]** Self-check rounding to `0.0` instead of scientific notation.

---

## INDEPENDENTLY VERIFIED KEY NUMBERS (Direct from JSON Receipt)

- **Part 1 — 20-Human PhysioNet 4ch (`fpz`) Strict LOSO (`mean_within_subject_auc` / `online_single_window_acc`):**
  - `eo_vs_ec`: `raw_4ch_b5_dip` `0.9640 / 0.7259`, `scale_inv_base` `0.9555 / 0.7304`, `scale_inv+gauge` `0.9636 / 0.7241`, `gauge_only` `0.8963 / 0.7500` (`20/20 > 0.5`).
  - `rest_vs_imagery_all4runs`: `raw` `0.7330 / 0.6679`, `scale_inv+gauge` `0.7474 / 0.6658` (`p=0.03808`, `p_Holm=0.30464` NS), `gauge_only` `0.7141 / 0.6400`.
  - `imagined_left_vs_right_hand`: `raw` `0.5546`, `scale_inv_base` `0.5829`, `scale_inv+gauge` `0.5039` (`-0.0791`, 3/16), `gauge_only` `0.4426`.
  - `imagined_fists_vs_feet`: `raw` `0.5464`, `scale_inv_base` `0.5598`, `scale_inv+gauge` `0.5429`, `gauge_only` `0.5195`.
- **Part 1B — 20-Human Unlabeled `Causal Burg` Transition Detector (`R01`+`R02` spliced):**
  - `gamma=1.0`: `EO→EC` `1.199x` (`19/20`, `p_pre=2e-6`, `AUROC=0.8174`); `EC→EO` `1.063x` (`16/20`, `p_pre=0.000845`, `AUROC=0.7271`).
  - `gamma=0.90` (stationary `eps0*I+G`): `EO→EC` `1.159x` (`20/20`, `p_pre=1e-6`, `AUROC=0.8354`); `EC→EO` `1.046x` (`16/20`, `p_pre=0.003195`, `AUROC=0.7566`).
- **Part 2 — Live Muse 2 EO/EC (`N=56`):**
  - `native` cold ZS (`AUC / online_acc @ 0.0 / offline_med_acc`): `raw` `0.7755 / 0.5179 / 0.7143`; `scale_inv_base` `0.8508 / 0.5179 / 0.6786`; `scale_inv+gauge` **`0.8801 / 0.5179 / 0.8214`**; `gauge_only` `0.7538 / 0.5714 / 0.6786`.
  - `native|scale_inv+gauge` prequential zero-label (`running_center` / `ema`): `eo_then_ec` `0.5714 / 0.6071`; `ec_then_eo` `0.7857 / 0.7143`; `interleaved_4s_blocks` `0.7500 / 0.8036`; few-shot `k=4` prior-shrunk `AUC = 0.9603` (vs `0.8053` Muse-only).
  - `subset_car|gauge_only` cold ZS: `AUC=0.7793`, `online_acc=0.6786` (`p=0.00523`, `p_Holm=0.052274`).
- **Part 2B — Live Muse 2 `Causal Burg` (`N=56`, NULL):** `gamma=0.90` `EO→EC` `1.059x` (`p=0.1250`, `AUROC=0.7639`), `EC→EO` `1.010x` (`p=0.3542`, `AUROC=0.4792`).
- **Part 3 — Muse 2 4-Word (`n=240`) & 17-Page Story (`n=17`) & 16m Continuous Burg:**
  - `native` 5fCV: `raw` `28.75%`, `scale_inv+gauge` `34.58%` (`83/240`, `p=0.00058`, `p_Holm=0.00580`; McNemar `p_Holm=0.30362` NS).
  - `native` LOSO-3Sess: `raw` `25.00%`, `scale_inv+gauge` `27.92%` (`p_Holm=1.0`).
  - `subset_car` LOSO-3Sess: `raw` `20.42%` (below chance), `gauge_only` `31.25%` (`75/240`, raw `p=0.01694`, `p_Holm=0.16939` NS; McNemar vs raw4 `p_Holm=0.01734`), `scale_inv+gauge` `28.75%` (`p_Holm=0.93388` NS; McNemar `p_Holm=0.03659`).
  - `17-Page Story`: ALL 10 arms `p_Holm = 1.0`. `16m Continuous Burg`: `gamma=1.0` `p=0.8212`, `gamma=0.90` `p=0.5405` (null).
