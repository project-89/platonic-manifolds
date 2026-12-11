# Verbatim Cold Adversarial Audit — Pilot K9 (`Edge 25`: Anchor-Gated Real-Time Brain ↔ Living Mind Sync & Steering)

- **Target Script:** `experiments/zero_nn_eeg_manifold/run_pilot_k9_anchor_gated_realtime_sync_and_steering.py`
- **Target Receipt:** `experiments/zero_nn_eeg_manifold/results_pilot_k9_anchor_gated_realtime_sync_and_steering.json`
- **Target Gallery:** `experiments/zero_nn_eeg_manifold/PILOT_K9_REALTIME_SYNC_GALLERY.md`
- **Matched Lean 4 Module:** `Foundation/Rung0_Substrate/ZeroNNAnchorGatedRealtimeSyncLaws.lean` (worktree `wt-foundation-bci-k6 @ e41b37b39`, independently audited `APPROVED` in `AUDIT_LEAN_K9_EDGE25_ANCHOR_SYNC_2026-12-10.md`)
- **Audit Progression:** Round 1 (`NEEDS_REVISION`: 4 `P0`, 4 `P1`, 3 `P2`) → Round 2 (**`APPROVED`**: 0 `P0`, 0 `P1`, 3 `P2` non-blocking text notes; `P2-A` & `P2-B` synced prior to commit)
- **Note on Scrubbing:** Verbatim Cold Adversarial Referee reports below with only workstation-local absolute path prefixes normalized to repository-relative paths.

---

## Cold Adversarial Referee Report — Round 1 (Verbatim)

# Cold Adversarial Referee Report — Pilot K9 (`Edge 25a–25d`)

## Verdict: **`NEEDS_REVISION`**

I audited all three artifacts line by line (`run_pilot_k9_anchor_gated_realtime_sync_and_steering.py`, `results_pilot_k9_anchor_gated_realtime_sync_and_steering.json`, `PILOT_K9_REALTIME_SYNC_GALLERY.md`), cross-checked Part 0 against `ZeroNNAnchorGatedRealtimeSyncLaws.lean` @ `e41b37b39`, verified all four Holm–Bonferroni families to `0.000e+00`, and executed targeted read-only mathematical/empirical diagnostics against the real datasets.

Code hygiene (Zero-NN, Zero-`MKN-4`, Zero-`CGAT`, Zero-host-path, Zero-bare-`assert`) and Part A1's core 56s dwell-collapse fix are genuinely strong. **However, four blocking `P0` defects and four serious `P1` defects invalidate Parts B1, C1, and D as currently executed and must be fixed before Pilot K9 can be accepted.**

---

## P0 — Blocking Methodological, Leakage, Scale-Collapse & Misleading-Claim Flaws

### `P0-1` — Part D Test-Label Threshold Leakage (`thr = 0.5 * (median(pos) + median(neg))`) & Unshuffled "Shuffled Null" Failure
- **Where:** `run_pilot_k9_...py` lines `2123–2131` (leaked threshold) and lines `48, 1146, 1176–1190, 2105` (unshuffled control).
- **Flaw:**
  1. Line `2126` computes `thr = float(0.5 * (np.median(pos) + np.median(neg)))` using the **held-out test labels `y == 1` and `y == 0`** on the exact same held-out trials `(pos, neg)` used to compute `bits_pos`, `bits_neg`, and `p_emp`. That leaks test-set class medians directly into `p_emp` and the `T`-round binary error curve.
  2. Lines `48`, `1146`, and `2105` describe `HardBoundary_Real_Muse2_4ch_SingleWord_Null` as a **`"p ≈ 0.50 real shuffled Muse 2 single-word Hard Boundary control"`**, yet lines `1176–1190` **NEVER SHUFFLE** the labels (`yb_w = (y_w_can >= 2)` on the real `n = 40` test split).
- **Verified Empirical Damage:**
  - On `HardBoundary_Real_Muse2_4ch_SingleWord_Null` (`n = 40`, `20 pos / 20 neg`, raw `AUC = 0.5550`, `mean(pos) = -0.1755` vs `mean(neg) = -0.1828`), the threshold-free `empirical_graded_score_err` at `T = 12` stays at pure chance (**`0.4870`**).
  - Yet leaking the test medians (`median(pos) = -0.0542`, `median(neg) = -0.2936` $\Rightarrow$ `thr_leak = -0.1739`) inflates `single_clause_p_emp` from **`0.5500`** (causal train-median `thr = -0.00012` or `thr = 0.0`) to **`0.6000`**, collapsing `T = 12` binary error to **`0.3545`** (`bhattacharyya_factor = 0.9798`, `expected_llr = 0.0811 nats`) — directly violating the zero-SNR Hard Boundary test.
  - On `Real_Live_Muse2_4ch_EO_EC_Resonance` (`n = 60`), test-median leakage similarly inflates `p_emp` from `0.7667` (causal fold-train median / `thr = 0.0`) to `0.7833`.
- **Required Fix:** Compute every threshold **strictly causally on training folds/calibration data** (or fixed prior `thr = 0.0` for centered ridge/cosine scores) — never touch test `y` to pick `thr`. For `HardBoundary_Real_Muse2_4ch_SingleWord_Null`, actually permute/shuffle labels (or average over deterministic permutations) so it genuinely tests `Edge 25d`'s `p = 0.50` Hard Boundary (and report the unshuffled Muse 2 single-word binary arm separately with a causal threshold).

### `P0-2` — Part C1 Scale-Mismatched Kabsch Offset (`+ ml_s`) Sabotages `SentenceAnchor_Gated_CLR_M24`, Causing `Ungated_FastEMA_Ablation` to Double Its Alignment & Beat It on Live Generation
- **Where:** `run_pilot_k9_...py` lines `1771–1773`, `1804–1829`; JSON lines `2243–2439`; Gallery lines `13–47`.
- **Flaw:** `Z_cal_brain` (`predict_a(s) * w_sqrt`) is a **ridge-shrunk** brain prediction, whereas `Z_cal_lang` (`(S_2048[s] - y_mu) * w_sqrt`) is the **unshrunk** language target (typically 3–5× larger norm). Greedy A-optimal selection picks 24 high-leverage extreme outlier anchors in `cal_L_sent` whose unshrunk mean `ml_s` is non-zero (`||ml_s|| = 0.0625`, `21.5%` of unshrunk `L_sent` row norm, which is $\mathcal{O}(100\%)$ of the shrunk brain trajectory norm!). Adding `+ ml_s` directly onto `(Z_te_drifted - mb_s) @ Q_sent_est` injects a **massive constant outlier bias vector** into every TR of `Z_te_sent_sync`.
- **Smoking-Gun Evidence in JSON & Gallery:**
  - `SentenceAnchor_Gated_CLR_M24` collapses to `mean_cos = 0.2492`, `clr_K_end = 0.4992` (pruned below `K_init = 0.60`), the **lowest** raw `wt103_0pct_overlap_cos_mean = 0.5977` of all 6 arms, and `WT103 2-way AUC = 0.5305` — **statistically indistinguishable from `Frozen_Drifted_150deg` (`0.5303`, `33` wins / `33` losses, `p = 0.786`)** and beaten by BOTH `WordAnchor_ShortTR_M24` (`0.5615`) and `Ungated_FastEMA_Ablation` (`0.5818`).
  - In `PILOT_K9_REALTIME_SYNC_GALLERY.md`, `SentenceAnchor_Gated_CLR_M24` is visibly pulled toward the exact same constant `+ ml_s` outlier direction across unrelated stories (`"My hostessieur de la Tour de France."` in `thetiniestbouquet`, `"The hostessieur de la Tour de France."` in `againstthewind`, `"colour of the topological properties"` in `thetiniestbouquet`, `"colour of the topology"` in `againstthewind`).
  - When `Ungated_FastEMA_Ablation` subtracts its running mean `m_ema` from `Z_te_sent_sync`, it **accidentally cancels that broken `+ ml_s` bias**, doubling `mean_cos` (`0.2492 -> 0.5006`), jumping `clr_K_end` (`0.4992 -> 3.1604`), restoring `wt103_cos` (`0.5977 -> 0.7229`), and jumping `WT103 2-way AUC` (`0.5305 -> 0.5818`, nearly catching `Oracle = 0.6028`)!
- **Required Fix:** Do NOT add unshrunk outlier-anchor language mean `+ ml_s` to ridge-shrunk brain residuals. Either apply scale-matched Umeyama centering / estimate `mb_s` on the centered calibration cloud and omit unshrunk `+ ml_s` (since `Z_te_true` and `E_tok_r16` are already centered at `y_mu`), or scale `ml_s` to the brain-prediction norm / zero-mean balanced anchor set — then re-verify that `SentenceAnchor` genuinely beats `Frozen_Drifted` and `WordAnchor` without relying on `Ungated_FastEMA` to scrub a constant DC bug.

### `P0-3` — Part B1 Degenerate `+ ml_u` Scale Collapse Produces a Bogus `mean_true_cos = 0.8486` Mirage & Constant `[2, 2, 2, 2, 2]` Predictions
- **Where:** `run_pilot_k9_...py` lines `993–999`, `1042–1055`; JSON lines `522–543`, `568–589`, `616–637`, `662–683`.
- **Flaw:** Exact same scale-mismatch bug in Part B1 cross-session `AnchorGated_O4_Procrustes`!
  - Verified numerically: the 5 unit sentence embeddings `S_emb4` in `Z_pca_16[:, :4]` are strongly non-centered (`||ml_u|| = 0.848632`, mean cosine of `ml_u_hat` to `S_emb4` = **`0.848632`**).
  - With `N = 10` training trials in `D = 256` features, GCV ridge hits `best_alpha = 100000.0`, shrinking `mean||U_te - mb_u||` to **`0.000693`** (**1,225× smaller** than `||ml_u|| = 0.848632`).
  - Line `1053` (`U_te = (U_te - mb_u) @ Q_sync + ml_u`) completely swamps the EEG prediction with `+ ml_u`, collapsing all 5 held-out test predictions onto the **same constant vector `ml_u_hat`** (minimum pairwise cosine among the 5 synced test predictions = **`0.999998`**!), predicting `[2, 2, 2, 2, 2]` on every trial!
  - As a result, all 8 cross-session `AnchorGated_O4_Procrustes` entries report a **totally artifactual `mean_true_cos = 0.8486`/`0.8487`** alongside `acc_5way = 0.2`, `pairwise_2way_auc = 0.5`, `p_perm = 1.0`.
- **Required Fix:** Center `S_emb4` to zero mean (`S_emb4 = _unit_rows(S_raw - S_raw.mean(0))`) OR evaluate `(U_te - mb_u) @ Q_sync` directly against centered `S_emb4 - ml_u` (or apply Umeyama scale matching `s * (U_te - mb_u) @ Q_sync + ml_u`).

### `P0-4` — Part C1 `clr_K_end` Is an Oracle Ground-Truth Diagnostic Labeled as Live CLR, AND Zero Live `CLR` (`dK/dt != 0`) Runs During C1/C2 Steering
- **Where:** `run_pilot_k9_...py` lines `1831–1847`, `1906`, `1913–1923`, `2069–2071`; JSON lines `2243–2269`.
- **Flaw:**
  1. Unlike Part A (which uses the strictly blind `_c_rayleigh_sym`), Part C1's `_mean_cos_and_clr` feeds `cos_v = np.sum(U_hat * U_tr, axis=1)` into `_clr_drift_canonical`, where `U_tr` is the **oracle undrifted ground-truth test trajectory `Z_te_cat_true`**. Yet the JSON field is named simply `"clr_K_end"` with zero `"oracle_posthoc_"` disclosure — a reader will naturally mistake it for a blind online CLR coupling.
  2. Furthermore, the arm is named `"SentenceAnchor_Gated_CLR_M24"`, yet **ZERO live `CLR` (`dK/dt != 0`) actually executes during Part C1 or Part C2 steering**: `Z_te_sent_sync` is a 100% static offline affine transform fit once on `CAL_STORIES` and passed with fixed `kappa = 2.0` to `k7_voice.generate_segments_batched`.
- **Required Fix:** Explicitly relabel any `U_tr`-driven CLR diagnostic as `oracle_posthoc_clr_K_end` AND implement genuine **blind** online `CLR` coupling `K(t)` (`dK/dt != 0`, e.g., blind Rayleigh/coherence-capital observable modulating live steering gain `kappa(t)` or fail-closed gating when drifted `K(t)` prunes!) during C1 steering — comparing live `dK/dt != 0` against a frozen-gain baseline control!

---

## P1 — Serious Statistical, Experimental-Design & Labeling Flaws

### `P1-1` — Part A2 `"Full-SO(D) 180° Drift"` Degenerates Algebraically to `-I_D` (Zero Coordinate Mixing)
- **Where:** `run_pilot_k9_...py` lines `166–182`, `734`.
- **Flaw:** For even dimensions (`D = 528`, `D = 128`), `_full_so_rotation_matrix(D, math.pi, rng)` builds `B = -I_D`, so `U @ B @ U.T = -I_D` (`||Q_secret - (-I_D)||_max = 8.88e-16` for `D=128`, `1.78e-15` for `D=528`). The random orthonormal basis `U` cancels identically — it is only a trivial sign flip `-Z_te + mu_offset` (explaining why `Frozen_Clean + Frozen_Drift180 = 1.0000` identically on both montages).
- **Additional Diagnostic Finding:** Testing genuine coordinate-mixing `150°` and `90°` `SO(D)` rotations on `muse_4ch` confirms `AnchorGated_k2` still recovers (`0.7695` at `150°`, `0.7641` at `90°` raw score without `* K`), **but** a `PureAnchorCentroid` baseline (`u_tgt = m1 - m0`, ignoring `w_prior` entirely) achieves **`0.7762`**, slightly beating `AnchorGated_k2` (`0.7615` at `180°`, `0.7695` at `150°`, `0.7641` at `90°`) because a rank-2 Givens rotation `R(u_src -> u_tgt)` leaves the `(D - 2)`-dimensional orthogonal complement `w_perp` in the unrotated pre-drift basis.
- **Required Fix:** Include genuine non-central full-`SO(D)` rotation (`150°` or `120°`, or Haar-random `Q ∈ SO(D)`) alongside `180°` (candidly noting `-I_D` antipodal inversion), and add a `PureAnchorCentroid` ablation to separate prior-rotation value from empirical anchor-centroid estimation.

### `P1-2` — Part A Chronological Order Artifact from Multiplying Binary Scores by Time-Varying `K(t)` (`sc[t] = dot(xc, w) * K(t)`)
- **Where:** `run_pilot_k9_...py` lines `673, 689, 714, 727, 760, 783`.
- **Flaw:** Because `R01 (EO, y=0, t=0..27)` always precedes `R02 (EC, y=1, t=28..55)`, multiplying `dot(xc, w)` by monotonically growing `K_ag(t)` inflates ROC AUC purely from temporal gain monotonicity (`K(late EC) > K(early EO)`).
- **Verified Magnitude (`muse_4ch` A2, `k = 2`):**
  - Gain-invariant raw score `dot(xc, w_ag)`: **`0.7615`**
  - Forward `EO -> EC` with `* K_ag(t)`: **`0.7849`** (`+0.0234` order boost — exact match to JSON!)
  - Reversed `EC -> EO` with `* K_ag(t)`: **`0.7362`** (`-0.0253` order penalty — **`0.0487` order-reversal asymmetry**!)
  - On clean `Ungated_FastEMA_CLR`, `* K_u(t)` similarly shifts AUC from `0.6868` (still a large genuine dwell collapse from `0.8872`!) down to `0.6484`.
- **Required Fix:** Compute ROC AUC on the gain-invariant signed coordinate `dot(xc, w)` (reporting live `K(t)` separately as the coupling/gating observable) AND counterbalance both block orders (`EO -> EC` and `EC -> EO`).

### `P1-3` — Part C1 `c1_paired` Omits Key Pairwise Tests (`UngatedFastEMA` / `WordAnchor` / `Oracle` vs `FrozenDrifted` & `Severed`)
- **Where:** `run_pilot_k9_...py` lines `1937–1956`.
- **Flaw:** `c1_paired` tests only `SentenceAnchor` against other arms plus `FrozenDrifted_vs_Severed`, omitting `UngatedFastEMA_vs_FrozenDrifted`, `UngatedFastEMA_vs_Severed`, `WordAnchor_vs_FrozenDrifted`, and `Oracle_vs_FrozenDrifted` — even though `Ungated_FastEMA_Ablation` (`0.5818`) and `WordAnchor_ShortTR_M24` (`0.5615`) outperformed `SentenceAnchor` (`0.5305`).
- **Required Fix:** Include all primary paired comparisons vs `FrozenDrifted` and `Severed` inside the C1 Holm family.

### `P1-4` — Part D Subject-Pooling & Unlabeled `Broderick sub-002`-Only Subset
- **Where:** `run_pilot_k9_...py` lines `863–868`, `1495–1507`, `2108–2158`.
- **Flaw:**
  1. PhysioNet Part D pools all 20 humans' raw scores into one global array (`n = 960` / `2320`) with a single threshold and i.i.d. resampling across subjects (conflating inter-subject baseline shifts with within-subject sequential confirmation; note single-clause pooled `muse_4ch` EO/EC AUC drops to `0.826` vs `0.887` per-subject mean).
  2. `Real_Broderick_128ch_Speech_Match` (`n = 830`, `AUC = 0.5313`) uses **only `sub-002` (12 chapters)** without documenting that `sub-004` & `sub-005` were excluded (whereas Part B2 across all 24 chapters gave `0.4892` 2-way AUC).
- **Required Fix:** Compute Part D sequential confirmation per subject (with strictly causal thresholds) and average/report across subjects, and explicitly label `Broderick` Part D as `sub-002` (or include all 24 chapters across all 3 subjects).

---

## P2 — Minor Polish & Documentation Consistency

1. **`P2-1` — Stale Docstring `beam = 6` vs Actual `beam_width = 2`:** Line `1730` of `run_pilot_k9_...py` says `beam = 6`, whereas lines `35, 1920, 2020, 2190` and `PILOT_K9_REALTIME_SYNC_GALLERY.md` correctly state/execute `beam_width = 2`.
2. **`P2-2` — Part C1 `CAL_STORIES ⊂ train24` In-Sample Calibration Predictions:** `CAL_STORIES` (8 stories) is 100% disjoint from `TEST_STORIES` (4 stories, zero test leakage), **but** `CAL_STORIES ⊂ train24`, so line `1771` (`Z_cal_brain = s2_full["predict_a"](s)`) evaluates `s2_full` **in-sample** on its own training stories. Using the out-of-sample 8-fold CV predictions already computed on lines `1754–1761` makes calibration anchors genuinely out-of-sample.
3. **`P2-3` — Minor Completeness Items:**
   - Part 0 can add 2 explicit checks for `Edge 25a` pure unanchored zero-erasure (`gate ≡ False`) and `Edge 25d` `p = 0.5` hard boundary (`gap == 0`, `bh == 1`, `LLR == 0`).
   - Part C2 gallery omits `Broderick_EEG_128ch_CrossChapterShifted_Null` (which is present in JSON).
   - Part B2 JSON applies `p_holm_family12_2s` only to `r = 8` (`r = 4, 16, 64` have unadjusted p-values only); explicitly mark `r = 8` as the pre-registered primary rank in JSON metadata.

---

## VERIFIED STRENGTHS (Confirmed Clean — Preserve During Revision)

1. **Zero-NN / Zero-`MKN-4` / Zero-`CGAT` / Zero-Host-Path Hygiene (100% Clean):** Regex scan across all three files confirms zero neural networks, zero SGD/backprop, zero `MKN-4` in generator or evaluator, zero retired `CGAT`, zero bare `assert` (uses fail-closed `_check`), zero `/Users/`, `/home/`, or workstation username leaks, and strict exclusion of synthetic `muse_autosave_core4`.
2. **Exact Lean `Edge 25a–25d` Startup Gate (Part 0):** All algebraic (`<= 2.84e-14`) and finite-difference (`1.48e-11`) checks genuinely match `ZeroNNAnchorGatedRealtimeSyncLaws.lean` @ `e41b37b39` without circularity.
3. **Exact Runtime `Edge 23/25c` Fiber-Gauge Conservation:** `max_skeleton_kl <= 3.67e-16` and `edge23d_uniform_ceiling_holds = true` across all 11 live `Wave 14A` steering arms (`66` Tang segments + `24` Broderick segments).
4. **Exact Holm–Bonferroni Arithmetic:** Independently verified to `0.000e+00` residual across all 4 families (Part A family-14, Part B2 family-12, Part C1 family-5, Part C2 family-4).
5. **Part A1 Core Dwell-Collapse Fix & Causality Verified:** `eval_mask` (`48` unanchored windows/human: `eo_idx[4:]`, `ec_idx[4:]`) is 100% disjoint from `k_anc ∈ {1, 2, 4}` anchors; `_anchor_gated_sync_direction_and_baseline` (including the `dot(w_hat, u_tgt) > 0` branch) is 100% causal (uses zero oracle `Q_secret`, `mu_offset`, or test trials); `N(0, I_D)` white-noise CLR prunes fail-closed to `0.05 < 0.50` on both `64ch` and `muse_4ch`; `mean_sym_live_K_end` on real drifted EEG is genuinely higher for `AnchorGated` (`1.79–1.99` / `0.46–1.12`) than `Frozen` (`0.24` / `0.23`); and `Ungated_FastEMA_CLR` dwell collapse is genuinely large even without `* K`.
6. **Part B2 & Part C2 Clean Causality & Candid Null Reporting:** `Z_pca_64` is fit strictly on `Wave 14A` open vocabulary (`clean_open_ids`), preprocessing is strictly subset-isolated and causal (`subset_strict_causal_bandpass_64hz`), all LOCO scalers/deconfounders are fit strictly on training chapters, and honest nulls/dips (`Rest_vs_MI` `-0.018` / `-0.060`, Broderick B2 `0.47–0.51`, Broderick C2 `p_holm = 0.712–0.878`, unedited verbatim gallery misses) are preserved candidly.
7. **Gallery–JSON Run Consistency:** Both files were generated atomically in the same run (`beam=2`, exact verbatim quotes and `WT-103` excess values consistent with the JSON receipt).

---

## Cold Adversarial Referee Report — Round 2 (Verbatim)

# Round-2 Cold Adversarial Verification Report — Pilot K9 (`Edge 25a–25d`)

## Verdict: **`APPROVED`** (`0 P0`, `0 P1`, `3 P2`)

I audited every line of the regenerated script (`2,381` lines), JSON receipt (`3,252` lines, `672.0s`), and unedited gallery (`84` lines, atomic timestamp `Dec 11 01:55`), verified all four Holm–Bonferroni families independently to `0.000e+00`, re-ran hygiene regex scans across all three artifacts, and verified the `Q_150` matrix norms, Part B1 prediction diversity, Part A counterbalanced symmetry, and Part D Bhattacharyya compliance directly against the generated JSON.

**All four Round-1 `P0` flaws (`P0-1..4`), all four Round-1 `P1` flaws (`P1-1..4`), and all Round-1 `P2` items (`P2-1..3`) are cleanly and verifiably closed with zero regressions and zero overclaims.**

---

## Verification Ledger of Every Round-1 Closure

| R1 ID | Status | Verified Line-Level & Numerical Proof |
|---|---|---|
| **`P0-1`** | **CLOSED** | Zero test-label threshold fitting anywhere in Part D (`_eval_single_pool_closed_loop`, lines `2048–2093`, strictly evaluates pre-centered causal `margin > 0.0`). Training-fold/calibration thresholds strictly fit on training folds (`_fit_ridge_binary_clf` lines `462–472`, Muse 2 EO/EC lines `1157–1163` giving `p_1 = 0.7667`, PhysioNet lines `674/681/701/732`, Muse 2 single-word lines `1174–1179` giving `p_1 = 0.5500` — exact match to R1 independent causal check!). True 50-permutation shuffled control (`HardBoundary_Shuffled_50Perm_Muse2_SingleWord_p050`, lines `2175–2192`) achieves `p_1 = 0.4970`, `AUC = 0.4890`, `BinErr(T=12) = 0.6081`, `Graded(T=12) = 0.5325`. |
| **`P0-2` & `P2-2`** | **CLOSED** | `_fit_umeyama_rigid` (lines `214–231`) replaces unshrunk `+ ml` with scale-matched `(X - mb) @ Q + s_scale * ml` (`s_scale = 0.0279 / 0.0559 / 0.0620`). Strictly 8-fold OOS CV predictions `oos_by_story` (lines `1665–1674, 1684, 1797`) replace in-sample `s2_full["predict_a"]` across BOTH primary `r = 16` steering AND all 5 ranks `r ∈ {4, 8, 16, 32, 64}` in `edge25b_fixed_M48_rank_scaling_and_blindspot_sweep`. The R1 constant-offset pathology is gone: `SentenceAnchor_AOpt_LiveCLR_M48` reaches `oracle_posthoc_cos = +0.3603`, `WT103 2w = 0.5543`, `CV256 2w = 0.5669`; `Ungated_FastEMA_Ablation` now cleanly isolates `Edge 25a` dwell erasure (`cos` drops `+0.3603 -> +0.2879`, `WT103 2w` drops `0.5543 -> 0.4939`, `CV256 2w` drops `0.5669 -> 0.5131`, `boot95_ci = [+0.00108, +0.02813]`); `AOpt` beats `Clustered` at every rank `r ∈ {4, 8, 16, 32, 64}` and on live generation (`0.5543` vs `0.5198`, `boot95_ci = [+0.00097, +0.04002]`). |
| **`P0-3`** | **CLOSED** | Part B1 zero-mean centers `S_raw` before unit normalization (`lines 1003–1010`, `||S_emb4.mean(0)|| = 0.1072` vs R1 `0.8486`), uses `_fit_umeyama_rigid` (`lines 1051–1055`), and enforces fail-closed `min_pred_pairwise_cos < 0.95` (`line 1120`; actual values across all 8 cross-session Umeyama evals span `[-0.9893, -0.4026]`, zero `[2,2,2,2,2]` collapse, zero `0.8486` mirage, honest chance-level `2w = 0.475–0.650`). |
| **`P0-4`** | **CLOSED** | Strictly blind online subspace Rayleigh `CLR` (`_run_blind_subspace_clr`, lines `1736–1760`) fits `V_top4` solely from `CAL_STORIES` (`L_cal_all`, zero `U_tr` or test labels), passes fail-closed `N(0, I_16)` white-noise pruning (`K_wn = 0.0500, kappa = 0.0`), prunes `Frozen_Drifted_LiveCLR_FailClosed` to `K_b = 0.0500 -> kappa = 0.0` (preserving uncorrupted `W14A_PPL = 254.6` vs `516.15` static gain), and sustains `SentenceAnchor_AOpt_LiveCLR_M48` at `K_b = 1.0477 -> kappa = 2.0`. All post-hoc `U_tr` metrics are explicitly prefixed `oracle_posthoc_` (`lines 1777–1779`). |
| **`P1-1` & `P1-2`** | **CLOSED** | Primary Part A2 drift is genuine coordinate-mixing `150°` full-`SO(D)` rotation (`line 748` verifies `||Q_150 - (-I_D)||_F / sqrt(D) = 0.5176 > 0.50`, `||Q_150 - diag(Q_150)||_F / sqrt(D) = 0.5000 > 0.35`, orthogonality `< 1e-10`; antipodal `180° = -I_D` is separated into `a2_antipodal_180deg_minus_I_reference`). `PureAnchorCentroid_k2` ablation is included and candidly reported (`0.8861` vs `0.8718` `64ch`, `p_holm = 0.096`; `0.7762` vs `0.7695` `muse_4ch`, `p_holm = 0.995`). All Part A ROC AUCs use strictly gain-invariant `dot(xc, w)` (`_eval_stream_gain_invariant`, lines `546–578`, verified `fwd == rev` to 4 decimals on all non-EMA arms) counterbalanced across both `EO->EC` and `EC->EO` orders. |
| **`P1-3`** | **CLOSED** | Full 9-comparison Holm–Bonferroni matrix (`p_holm_family9_2s`, lines `1883–1914`) verified to `0.000e+00`, candidly confirming C1 `n = 66` prose deltas stay exploratory (`p_holm >= 0.3228`). |
| **`P1-4`** | **CLOSED** | Part D runs strictly within-subject across all 20 PhysioNet humans (`EO/EC` and `Rest_MI`, both `muse_4ch` and `64ch`) and all 3 Broderick humans (`24` chapters, `1,670` held-out trials, candidly dropping to `AUC = 0.4793` `128ch` / `0.4425` `muse_4ch`, `p_1 = 0.4977 / 0.4679`), with `frac_subjects_within_bh_bound = 1.0` across every source and every `T ∈ {1, 2, 4, 8, 12}`. |
| **`P2-1` & `P2-3`** | **CLOSED** | Stale `beam = 6` docstring removed (`beam = 2` everywhere); Part 0 explicitly checks unanchored `gate ≡ False` (`lines 296–306`) and `Edge 25d p = 0.5` (`lines 433–445`); Gallery includes `Broderick_EEG_128ch_CrossChapterShifted_Null`; Part B2 tags `preregistered_primary_rank = 8` and `is_preregistered_primary_rank`. |

---

## Independent Numerical & Hygiene Verification Summary
- **Hygiene Regex Scan:** `0` `/Users/`, `0` `/home/`, `0` usernames, `0` bare `assert`, `0` `MKN-4` code uses, `0` retired `CGAT` code uses, `0` neural-network imports across script, JSON, and gallery.
- **Holm–Bonferroni Arithmetic (All 4 Families):**
  - Part A (`family16`, `m = 16`): `max_err = 0.000e+00`
  - Part B2 (`family12`, `m = 12`): `max_err = 0.000e+00`
  - Part C1 (`family9`, `m = 9`): `max_err = 0.000e+00`
  - Part C2 (`family4`, `m = 4`): `max_err = 0.000e+00`
- **Runtime `Edge 23/25c` Fiber-Gauge Conservation:** `max_skeleton_kl <= 3.674e-16` and `edge23d_uniform_ceiling_holds = true` on all `13` live `Wave 14A` arms (`8` C1 + `5` C2).
- **Part D Bhattacharyya Compliance:** `100%` satisfied across every single-pool and per-subject source for all `T ∈ {1, 2, 4, 8, 12}`.

---

## Remaining `P2` Minor Polish Notes (Non-Blocking; Fix Text/Prose Before Commit/Paper)

1. **`P2-A` — Stale `||Q - (-I_D)||_max > 0.5` Formula in `rotation_note` & Docstrings (Non-Blocking Text Fix):**
   - Script lines `25`, `586`, `869` and JSON lines `141`, `354` say `"verified ||Q - (-I_D)||_max > 0.5"`, whereas actual `||Q_150 - (-I_D)||_max` is `0.1505–0.1849` (`D=128`) and `0.1340` (`D=528`)! The actual executed guard on line `748` is strictly stronger and verified exact: `||Q_150 - (-I_D)||_F / sqrt(D) = 0.5176 > 0.50` and `||Q_150 - diag(Q_150)||_F / sqrt(D) = 0.5000 > 0.35`. Update those 3 script strings (and the 2 matching `rotation_note` metadata fields in JSON/paper text — no computational rerun needed since line `748` already passed identically!).
2. **`P2-B` — Minor Docstring Threshold Typo on Line `984`:**
   - Line `984` states `||S_emb4.mean(0)|| < 0.05`, whereas line `1010` enforces `< 0.20` and JSON line `477` reports `0.1072` (expected after row-renormalization of 5 centered vectors). Align line `984` to `< 0.20`.
3. **`P2-C` — Accurate Prose Framing Notes for Paper/Summary:**
   - In Part C1, `_run_blind_subspace_clr` runs strictly blindly (zero labels, zero `U_tr`) over the unsupervised `TEST_STORIES` stream `X_cat` to set the batch scalar `kappa` for `k7_voice.generate_segments_batched`; describe this accurately as **stream-level blind subspace `CLR` gating** (not TR-by-TR per-segment `kappa(t)` modulation).
   - Preserve the candid empirical nuances visible in JSON: (i) on 2s-TR fMRI (`Tang UTS01`), 1-TR (`2s`, already HRF-integrated) `WordAnchor_ShortTR_M48` matched/slightly edged 5-TR (`10s`) `SentenceAnchor_AOpt_LiveCLR_M48` on `oracle_posthoc_cos` (`0.4012` vs `0.3603`) and `WT103 2w` (`0.5727` vs `0.5543`, `p = 0.957`) while `SentenceAnchor` achieved far stronger blind subspace `CLR` survival (`K_b = 1.0477` vs `0.1152`), and (ii) C1 `n = 66` prose differences are directional/exploratory (`p_holm_family9_2s >= 0.3228`), while Part A's 20-human dwell-fix and `150°` `SO(D)` drift recovery (`p_holm_family16_2s = 3.05e-5` to `9.69e-4`) and Part D's strictly causal per-subject `Edge 25d` contraction + `p ≈ 0.50` shuffled hard boundary are rock-solid confirmatory results.

**Final Decision:** **`APPROVED`** (with the 2-line `P2-A/B` metadata text sync recommended prior to final git commit).

---
