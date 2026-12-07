# Independent Cold Adversarial Referee Audit — Pilot K5

*Archived verbatim from independent cold adversarial subagent audit (`2026-12-05`). Zero local machine paths; raw sealed receipts preserved unmodified.*

## Overall Verdict: **PASS WITH MINOR CAVEATS** (for execution hygiene & auditability; **H1 FAILED** and **H2 NULL** scientifically)
- **Findings Count:** **0 P0 Blockers** | **7 P1 Methodological / Scientific Caveats & Honest Negatives** | **6 P2 Minor Notes**
- **Audited Artifacts (verified directly on disk):**
  - `wt-living-mind-bci-k5` (`exp/bci-k5-coherence-capital` @ `cdbdb13`, clean; diff vs `2b2739b`: 3 files, `+516/-22`; SHA-256 of `config.py`, `organism.py`, `thought_n2.py` match `worktree_provenance` 3/3)
  - `living-mind/` (`main` @ `ac38806`, clean and untouched)
  - `platonic-manifolds/experiments/zero_nn_eeg_manifold/run_pilot_k5_coherence_capital_living_mind.py`
  - `platonic-manifolds/experiments/zero_nn_eeg_manifold/results_pilot_k5_coherence_capital_living_mind.json` (`0` NaN/Inf, `0` local path leaks)
  - `platonic-manifolds/experiments/zero_nn_eeg_manifold/PILOT_K5_SPEECH_GALLERY.md` (`0` local path leaks, `18/18` independently recomputed cosine parity exact to 3dp)

---

## P0 Gate Verification Summary (0 Blockers)

1. **Zero-Test-Leakage & Split Integrity — PASS:**
   - Verified `28` stories total: `4` `TEST_STORIES` (`sweetaspie`, `againstthewind`, `myfathershands`, `thetiniestbouquet`), `24` `train24`, `8` `CAL_STORIES` with `TEST_STORIES ∩ CAL_STORIES = ∅` and `CAL_STORIES ⊂ train24`.
   - `build_stage2_native_uts01_with_oos` (`run_pilot_k5_coherence_capital_living_mind.py:1978–2011, 2322`) fits `select_train_voxels`, `mu_v`, `V_ka`, `fa_mu`/`fa_sd`, `y_mu`, `W_lang`, `W_gold_256`, and 8-fold CV OOS RMS strictly inside `train24`.
   - `s2_lco[hold_s]` (`:2379–2381`) excludes both `TEST_STORIES` and `hold_s`; `UTS02`/`UTS03` nested 8-fold LOSO (`:2413–2435`) nests `basis_lo`, `mu_lo`/`sd_lo`, `W_lo`, and `s2_lco[hold_s]` excluding `hold_s` for `rms_u_b`/`rms_256_b` and `sub_cal_tau_k5`.
   - `calibrate_k5_on_train_oos` (`:816–912`) uses only the first 6 sorted `train24` OOS stories; `build_conv_public_attractors` (`:508–562`) uses only `0.0%`-WT-103 `UnifiedConvAtlas50K` (zero Tang); `compute_three_human_triangle_holonomy` (`:402–462`) uses only `CAL_STORIES`.
   - Strict causality verified: online running-RMS homothety (`:682–695`) accumulates only `t' <= t`; `run_k5_living_mind_stream` (`:705–764`) reads `tick_recall_persistent_c0` strictly before appending/folding (`t' < t`); `organism.py` (`:1077–1288`) reads `_cc_m2`/`_cc_precision` strictly before post-read update.
2. **Worktree Isolation, Default Backward Compatibility & AST Purity — PASS:**
   - All 9 new `UnifiedSpineConfig` fields (`wt-living-mind-bci-k5/living_mind/config.py:254–262`) default to off/zero (`sensory_isolate_cold_bath=False`, `sensory_center_public_keys=False`, `sensory_coherence_capital_p=0.0`, `cold_refractory_pages=0`, plus inert hyperparams). Under defaults, `tick_recall_persistent_c0` executes bit-identically to `2b2739b`, and legacy `LMBODY02` config JSON without the 9 fields deserializes cleanly via `from_canonical_json()`.
   - Edge 9d cold-bath isolation in `organism.py` verified: `tests/test_bci_k5_coherence_capital_grounding.py` passes `4/4`, confirming exact `0.0` cold-page leak into `n_lit`, `g_speak`, `entity_grounding`, `public_h_peak`, `cc_pr_win`, `cc_nu_norm`, `v_topic_public`, `h_bar_hom`, and `s_self`.
   - AST scan confirms zero neural networks/LLMs/forbidden ML libraries, zero Lean `sorry`, zero prompt words, zero NaN/Inf, zero local machine path leaks.
3. **Independent Gallery Parity & Hygiene — PASS:**
   - Re-embedded all `18/18` `(Ground Truth, K5 Full Coherence-Capital)` pairs from `PILOT_K5_SPEECH_GALLERY.md` directly against `PurePhysics50KAtlas`: `18/18` match displayed 3dp `WT103-0% cos` exactly (max raw rounding delta `0.000482`), `0/18` gate label mismatches vs locked `tau=0.0422`, and `write_k5_gallery` (`:2052–2093`) genuinely enforces cross-arm `(story, seg_idx, gt_text)` identity and `< 1e-6` cosine parity (`max_abs_wt103_cos_err = 0.0`).
   - Prose hygiene on `k5_cc_foldcore_real`: `DetVG = 0.0000` (`0/198` segs), `Prof = 0` (`0/1,188` across all arms), `Wiki = 0` on UTS01 & UTS03 and `2` benign hits (`county`, `species`) on UTS02; `PPL = 23.35–25.13`.

---

## P1 Methodological / Scientific Caveats & Honest Negatives

### P1-1 — H1 (`g_speak` Voluntary Abstention DiD): **K5 Coherence-Capital DECISIVELY FAILED** (and underperformed K4 Legacy)
- Across pooled `n=198` (`K5 SharedTau`, `tau=0.0422`, coverage `54.0%` Real / `54.5%` Shifted), **6 of 7 headline metrics have NEGATIVE Real-minus-Shifted CMH DiD** (and the 7th is noise):
  - `wt103_excess`: `CMH_R = +0.0120`, `CMH_S = +0.0246`, **`CMH_DiD = -0.0126`** (pooled boot `p = 0.6990`); native `UTS01` real lift is negative (`-0.0033`, `mw_p = 0.2561`).
  - `conv256_excess`: `CMH_R = +0.0249`, `CMH_S = +0.0274`, **`CMH_DiD = -0.0025`** (`p = 0.5582`).
  - `d463_excess`: `CMH_R = +0.0108`, `CMH_S = +0.0243`, **`CMH_DiD = -0.0135`** (`p = 0.7194`).
  - `wt103_idrate`: `CMH_R = +0.0243`, `CMH_S = +0.0645`, **`CMH_DiD = -0.0402`** (`p = 0.7470`); native `UTS01` real lift is negative (`-0.0515`, `mw_p = 0.6484`).
  - `conv256_idrate`: `CMH_R = +0.0518`, `CMH_S = +0.0497`, **`CMH_DiD = +0.0021`** (`p = 0.4928`).
  - `d463_idrate`: `CMH_R = +0.0123`, `CMH_S = +0.0608`, **`CMH_DiD = -0.0485`** (`p = 0.7774`).
  - `wt103_0pct`: `CMH_R = +0.0641`, `CMH_S = +0.0718`, **`CMH_DiD = -0.0077`** (`p = 0.5942`).
- Subject-local OOS threshold (`K5 SubCal CMH`) remains completely null: `wt103_excess CMH_DiD = -0.0033`, `conv256_excess = +0.0075`, `d463_excess = +0.0042`, `wt103_idrate = -0.0095`, `conv256_idrate = +0.0241`, `d463_idrate = -0.0046`, `wt103_0pct = +0.0083` (no subject reaches `did_boot_p_greater < 0.18` on any metric).
- **Worse than K4 Legacy on real-brain selectivity:** Replacing K4's `h_peak_g` with K5's `h_excess_g * pr_sat * nov_sat * ru_factor` **degraded** real-brain excess/idrate lift across the board (`wt103_excess CMH_R`: `+0.0341 -> +0.0120`; `d463_excess CMH_R`: `+0.0541 -> +0.0108`; `wt103_idrate CMH_R`: `+0.0758 -> +0.0243`; `d463_idrate CMH_R`: `+0.1394 -> +0.0123`, where K4 Legacy achieved `d463_idrate CMH_DiD = +0.0870`, boot `p = 0.0666`) while inflating raw `wt103_0pct` on **both** real (`+0.0082 -> +0.0641`) and shifted (`+0.0392 -> +0.0718`)!

### P1-2 — H2 (Denoised Refractory PoE `FoldCore` vs `StaticC0` vs `Centered StaticC0` vs `noC0`): **FoldCore is Strictly Neutral; `C0` vs `noC0` is Non-Significant; Cone-Centering Penalty is Raw-Cosine Only**
- **`cc_foldcore_real` vs `matched_static_c0_real` (`n=198`):** Strictly **NULL**. `152/198` segments are exact ties (`76.8%` identical decodes because `cold_alpha_mean` is only `0.0279–0.0379`!). Pooled `wt103_excess`: `diff = +0.0000`, `26W/20L/152T`, `p = 0.4143`; `wt103_0pct`: `+0.0008`, `p = 0.5602`; `wt103_idrate`: `-0.0014`, `p = 0.6899`; `conv256_excess`: `+0.0012`, `p = 0.1869`; `d463_excess`: `+0.0023`, `p = 0.1159`. Only `stem5_f1` is borderline (`+0.0022`, `11W/5L/182T`, `p = 0.0516`).
- **Novelty gating (`i_sm_fold_thresh = 0.20`) was effectively a no-op:** `n_cold_windows_skipped_low_ism == 0.0` across every story and every subject (`cc_i_sm_norm_mean ~ 0.37–0.38`), so `100%` of 5-TR windows (`33.25/story`) were folded unconditionally.
- **`matched_static_c0_real` vs `centered_static_c0_real` (`n=198`):** Uncentered `StaticC0` beats `Centered StaticC0` on **raw cosine** (`wt103_0pct`: `+0.0130`, `p = 0.0132`; `conv256`: `+0.0118`, `p = 0.0211`; `d463`: `+0.0159`, `p = 0.0084`) and `d463_excess` (`+0.0068`, `p = 0.0486`), **BUT NOT on null-adjusted `WT103` or `Conv256` specificity**: `wt103_excess` `+0.0023` (`p = 0.2736`), `wt103_idrate` `+0.0062` (`p = 0.5998`), `conv256_excess` `-0.0016` (`p = 0.5713`; on UTS03 `Centered StaticC0` actually had higher `conv256_excess` `+0.0664` vs `+0.0568`!). Thus, the claimed `GoC 1b` distortion is mostly a raw-cosine/centroid shift rather than a significant loss of within-story WT-103/Conv256 discriminability.
- **`C0` (`FoldCore` or `StaticC0`) vs stateless `noC0` (`n=198`):** **Non-significant** across every primary metric (`cc_foldcore_vs_noc0_real`: `wt103_0pct` `+0.0089` `p = 0.1580`, `wt103_excess` `+0.0044` `p = 0.2214`, `wt103_idrate` `+0.0029` `p = 0.4870`, `conv256_excess` `+0.0078` `p = 0.1385`, `d463_excess` `+0.0068` `p = 0.2380`; `matched_static_c0_vs_noc0_real`: `wt103_excess` `+0.0043` `p = 0.1690`, `conv256_excess` `+0.0066` `p = 0.1795`). Only UTS01 `d463_excess` (`p = 0.0171`) and UTS02 `stem5_f1` (`p = 0.0052`) reach nominal `p < 0.05`. Note also `n=198` pools 3 humans over the same 66 GT segments (non-independent replicates).

### P1-3 — `FoldCore` vs `StaticC0` Comparison Confounds Cold Arbitration with Online `W_ep + U_oja` Plasticity
- In `run_k5_living_mind_stream` (`:745–760`), `step_centered_ep_and_oja(org.state, cfg, prev_win_vec, u_win)` runs **only** when `use_causal_foldcore=True`. That updates **both** `state.W_ep` (shrinking `||W_ep||_F` from `2.3208` to `1.8410–2.0679`) **and** `state.U_oja` (`wt-living-mind-bci-k5/living_mind/learning.py:74–77`), both of which are read by `step_smooth_thought_and_self_monologue` (`thought_n2.py:383, 460`).
- Consequently, `edge9d_max_abs_ent_ground_diff_foldcore_vs_static = 0.0` proves Edge 9d isolation of public `C0` and `entity_grounding`, whereas `foldcore_plus_wep_vs_static_g_speak_max_abs_diff = 0.1218` (UTS01), `0.0751` (UTS02), `0.0860` (UTS03) is driven by **`W_ep` AND `U_oja` updates** (not `W_ep` alone as the JSON key implies). This is honestly logged without overclaiming `0.0` on `g_speak`, but it means `cc_foldcore_real` vs `matched_static_c0_real` is not strictly a 1-factor cold-archive ablation.

### P1-4 — H3 (`Real > Shifted`, Cross-Body Homothety & 3-Human Triangle Holonomy): Strong Signal Overall, with Specific Caveats
- **Real > Shifted (`w_story=0.0` matched):** Strongly confirmed on pooled `n=198` (`wt103_0pct` `+0.0497` `p = 0.00146`; `wt103_excess` `+0.0563` `p < 1e-5`; `wt103_idrate` `+0.1412` `p < 1e-5`; `conv256_excess` `+0.0615` `p < 1e-5`; `d463_excess` `+0.0518` `p = 0.000002`) and on circular-shift tests in every subject (`WT103 circ_z = +4.37` UTS01, `+3.44` UTS02, `+3.75` UTS03; all `circ_p = 0.0020`, floor of 500 draws). **Honest per-subject caveats:** `UTS03` raw `wt103_0pct` paired Wilcoxon is borderline (`+0.0430`, `p = 0.0679`), `UTS03` raw `conv256` (`p = 0.0833`) and raw `d463` (`p = 0.3402`) miss `0.05` (whereas null-adjusted `UTS03` `wt103_excess p = 0.00056`, `conv256_excess p = 0.01657`, `d463_excess p = 0.02705` all pass cleanly); `UTS02` raw `d463` is borderline (`p = 0.0555`, `d463_excess p = 0.01119`); `stem5_f1` is null on UTS02 (`p = 0.459`), UTS03 (`p = 0.459`), and pooled (`p = 0.1059`).
- **Cross-body homothety (`P1-4` cure):** Verified genuinely fixed! `amp_hom_rms = 1.0668` (UTS01), `0.9549` (UTS02), `1.0141` (UTS03); `SharedTau` real coverage = `53.0%`, `57.6%`, `51.5%` (tight `6.1pp` spread across all 3 humans). Kitagawa between-subject Simpson bias is `< 0.0015` across all 10 real-brain metrics and all cosine/excess metrics (minor nuance: reaches `-0.0032` on shifted `wt103_idrate` and `0.0043` on `d463_idrate` DiD, so not strictly `< 0.002` on every shifted `idrate` metric, though practically negligible).
- **3-Human Triangle Holonomy (`compute_three_human_triangle_holonomy`, `:402–462`):** Formula `tr_defect = 1 - tr(H)/d = ||H - I||_F^2/(2d)` and `frob_defect = sqrt(tr_defect)` (`0.6283` -> `0.7927`, `0.7129` -> `0.8443`, reduction `0.0845`) is algebraically exact, **but:** (i) uses only a **single** deterministic cross-story shift `(N//3, 2N//3)` with no permutation distribution, z-score, or p-value; (ii) `pairwise_procrustes_mean_cos` (`0.280–0.303`) and `real_trace_holonomy_defect = 0.6283` are computed **in-sample** on `CAL_STORIES` (where even independent Gaussian `N=2000, d=64` gets `0.151` cos and `0.895` defect, and temporally autocorrelated shifted fMRI drops to `0.7129` in-sample!). Do not overclaim `0.6283` vs `0.7129` as a strong significance certificate without multi-shift permutation p-values and out-of-sample cross-human evaluation.

### P1-5 — `UTS03` Time Drift Persisted Under K5 (`t_rho = +0.2177` TR-level / `+0.241` seg-level)
- Although stationary nematic crowding eliminated the `O(1/t)` decay from `cc_nu_norm` (`UTS01` `t_rho = -0.1112`, `UTS02` `-0.0023`), `UTS03` still exhibits `+0.2177` (`+0.241` segment-level) upward `g_speak` drift across stories (while `UTS03` `centered_static_c0_ablation_real` dropped to `-0.0345`).

### P1-6 — One-Sided Row-Only Centering in `_eval_space` (`:1497–1499`) Leaks Ground-Truth Centroid Typicality
- `_eval_space` computes `exc_s[i] = M[i, i] - mean(M[i, j!=i])` and `idr_s[i] = mean(M[i, i] > M[i, j!=i])` (row-centering only). Because `G` has a tight story cone (`||mean(G_wt)|| = 0.795–0.840`), `r = +0.74 to +0.86` of shifted `exc_s[i]` variance is purely ground-truth typicality `<c_s, G[i] - g_bar_s>`! Double-centering (`M - row_mean - col_mean + grand_mean`) is required to eliminate both decode-centroid and GT-typicality bias.

### P1-7 — `self._cc_precision` Matrix Is Dead Compute & Unit Test Docstring Misleads on SM Inverse Check
- After commit `02f4671` replaced Sherman–Morrison novelty with stationary nematic crowding (`self._cc_m2`), `self._cc_precision` (`128x128` matrix updated via rank-1 SM every tick at `organism.py:1081–1082, 1284–1286`) feeds **only** unused telemetry key `cc_i_sm_raw` (which isn't even recorded in `run_k5_living_mind_stream` telemetry!).
- Worse, `test_bci_k5_coherence_capital_grounding.py:10–11, 102` names and documents `test_k5_improper_reflection_o_d_equivariance_and_sm_precision_exactness` as verifying `CausalBurgSM Sherman-Morrison precision matrix exactness (< 1e-11 vs direct inverse)`, yet the test body **never computes a direct matrix inverse or asserts SM precision exactness**!

---

## P2 Minor Notes

1. **BPE Stem Leakage Filter Incomplete (`K4 P2-2`):** `build_conv_public_attractors` (`:518–523`) filters `starts_with_space & len>=4 & isalpha & islower`, claiming "zero BPE stems," yet `sample_attractor_clusters_first8[1]` in the JSON immediately contains GPT-2 space-prefixed BPE stems `["overse", "execution", "pursu", "onlook", "hoard"]`.
2. **Proof Manifest Intentionally Out-of-Sync on Experimental Worktree:** Running `pytest wt-living-mind-bci-k5/tests/test_unified_spine.py` yields `45 passed, 1 failed` (`test_proof_manifest_integrity_and_zero_physics_drift` fails on expected `config.py`/`organism.py` SHA-256 drift vs `v0.6.1-dev` manifest). Expected on an experimental worktree, mandatory to sync before any upstream merge.
3. **Minor Non-Default Behavioral Change for K4 Legacy Flag:** `organism.py:1181` changes `step_continuous_homeostat(..., coherence_peak=hom_peak_in)` to use public peak whenever `sensory_grounding_public_only=True` (even when `sensory_isolate_cold_bath=False`). Default `UnifiedSpineConfig()` is untouched, but non-default K4 mode differs slightly from `2b2739b`.
4. **`to_canonical_json()` Schema Growth:** Adding 9 new fields to `UnifiedSpineConfig` changes the canonical JSON string emitted by default `UnifiedSpineConfig().to_canonical_json()`. Old `LMBODY02` JSON still loads cleanly (`from_canonical_json` verified `True`), but downstream Rust `LMBODY02` / config-hash tests should be verified on rebase.
5. **Minor Gallery Ending Artifacts:** Model-generated periods bypass the mid-clause trimmer (`:1245`), leaving occasional clipped clauses in `PILOT_K5_SPEECH_GALLERY.md` (e.g., L111 `"out of the cockpit, I'm not."`, L162 `"the appointment with Mr."`).
6. **`UTS01` Calibration Overlap:** `calibrate_k5_on_train_oos` uses the first 6 sorted `train24` stories (`adollshouse`..`forgettingfear`, 1 of which — `forgettingfear` — is in `CAL_STORIES`), strictly zero `TEST_STORIES` overlap.

---

## Forensic Diagnosis of the Positive Shifted-Control `g_speak` Lift (`CMH_sh > 0`)

**Verdict: ZERO code/indexing bug — 100% explained by three compounding geometric & experimental-design mechanisms, reproduced bit-for-bit on disk (`UTS01` shifted decoded & decomposed across all 3 spaces, matching JSON to 4 decimal places).**

1. **Mechanism 1 — Anti-Cone Inflation in `h_excess_g` (`wt-living-mind-bci-k5/living_mind/organism.py:1154–1155`) Drives Massive Shifted Raw-Cosine & Centroid Lift (`CMH_sh = +0.0718` on `wt103_0pct`):**
   - `h_excess_g = max(h_peak_g - float(np.mean(h_ground_arr)), 0.0) = max_k <k_k - mu_K, q>` subtracts `<mu_K, q>` where `||mu_K|| = 0.3792`.
   - When shifted brain cue `q` points **away from `mu_K`** (`<mu_K, q> < 0`), subtracting `<mu_K, q>` **inflates** `h_excess_g` and `g_speak`. Direct 3-subject measurement confirms `g_speak_sh` correlates **negatively** with attractor-cone alignment `<V_c0_sh, mu_K_hat>` (`rho = -0.356` UTS01, `-0.384` UTS02, `-0.263` UTS03), **positively** with `amp_s` (`rho = +0.505, +0.597, +0.457`), and **positively** with raw similarity to Tang stories `G_cv` (`cont_diag_s` lift `+0.1171, +0.1946, +0.1221`, `rho = +0.229, +0.302, +0.307`) because Tang personal-narrative prose sits on the opposite side of `mu_K` from rare/abstract open-class attractors.
   - Result: high `g_speak_sh` selects shifted decodes with higher story-centroid alignment `alpha_i = <H_sh[i], c_s>` (`alpha` lift `+0.0092` WT103, `+0.0338` Conv256, `+0.0479` d463 on UTS01), directly generating `+0.0718` CMH raw-cosine lift (`+0.0338` UTS01, `+0.0981` UTS02, `+0.0839` UTS03) even on mismatched brain activity.

2. **Mechanism 2 — One-Sided Row-Only Centering in `_eval_space` (`run_pilot_k5_coherence_capital_living_mind.py:1497–1499`) Leaks GT Typicality (~33%–44% of `row_exc` lift and ~50% of `row_idr` lift):**
   - Exact algebraic identity:
     $$\text{row\_exc}(i) = M_{ii} - \frac{1}{n-1}\sum_{j\ne i} M_{ij} = \frac{n}{n-1}\Big[\underbrace{\alpha_i \cdot \mathrm{typ}_s(i)}_{\text{Term 1}} + \underbrace{(H_i^\perp)^\top (G_i - \bar{g}_s)}_{\text{Term 2}}\Big]$$
     where $\mathrm{typ}_s(i) = \langle \hat{c}_s, G_i - \bar{g}_s\rangle$ explains `r = +0.74 to +0.86` of shifted `row_exc` variance.
   - On the fixed `T//2` shift, `g_speak_sh` correlates positively with `typ_wt[i]` in **all 3 subjects** (`rho = +0.185` UTS01, `+0.122` UTS02, `+0.164` UTS03).
   - Direct exact decomposition of decoded `UTS01 k5_cc_foldcore_shifted`:
     - **WT-103:** `row_exc` lift = `+0.0283` (`rho = +0.116`) = **Term 1 `+0.0124` (44%)** + Term 2 `+0.0158`. Double-centering (`M_dc`) cuts Spearman `rho` from `+0.116 -> +0.018` and cuts `idrate` lift in half (`row_idr +0.0929 -> col_idr +0.0298`, `dbl_idr +0.0469`).
     - **Conv256:** `row_exc` lift = `+0.0510` = **Term 1 `+0.0219` (43%)** + Term 2 `+0.0292`; double-centering drops lift to `+0.0284` (`rho +0.190 -> +0.103`).
     - **d463:** `row_exc` lift = `+0.0344` = **Term 1 `+0.0113` (33%)** + Term 2 `+0.0231`; double-centering drops `idrate` lift from `+0.0816 -> +0.0438` and `rho` from `+0.120 -> +0.061`.

3. **Mechanism 3 — Single Deterministic Shift (`T//2`) Replicated 3x Across Correlated Synced Humans (`run_pilot_k5_coherence_capital_living_mind.py:2522`):**
   - Holding `UTS01` `H_sh` and `g_speak_sh >= tau` fixed and resampling **500 random within-story circular shifts of `G`**: the mean shifted `row_exc` lift collapses to **`-0.0022` (SD `0.0318`)** on WT-103 (`p = 0.168`), **`-0.0035` (SD `0.0329`)** on Conv256 (`p = 0.046`), and **`-0.0022` (SD `0.0294`)** on d463 (`p = 0.110`), and mean `dbl_exc` lift collapses to `-0.0014` to `-0.0019`!
   - Thus the remaining Term 2 residual (`+0.0158` on WT-103) is an ordinary `~+1 SD` finite-sample noise draw (`n=66`) of the single fixed shift `T//2` — which then **replicated across all 3 subjects** because `UTS01`, `UTS02`, and `UTS03` share the exact same 4 stories, the exact same `T//2` shift, and Stage-1 alignment into `UTS01`'s space (verified directly: continuous `mean_cont_exc_s` on `myfathershands` is `+0.0864 / +0.0912 / +0.0928` and on `thetiniestbouquet` is `-0.0835 / -0.0709 / -0.1150` across UTS01/UTS02/UTS03!).
   - **Remediation for future pilots:** (1) Evaluate shifted abstention null over **multi-shift ensembles** (not 1 fixed `T//2` shift), (2) use **double-centered** per-segment excess/idrate, and (3) remove anti-cone inflation from `h_excess_g`.

---

## Upstream `living-mind` Handoff Assessment (`wt-living-mind-bci-k5` -> `living-mind` `main` `ac38806`)

### Ready / Valuable to Upstream (after rebasing onto `v0.6.4-dev`, removing dead `_cc_precision`, and syncing `FOUNDATION_PROOF_MANIFEST.json`)
1. **Opt-in Edge 9d Cold-Bath Isolation (`sensory_isolate_cold_bath`, `v_topic_public`, `public_h_peak`, `runner_up_contrast`):** Clean, strictly `O(D)`-equivariant (including `det(Q) = -1`), bit-exact backward compatible when `False`, and provably achieves exact `0.0` cold-page leak into `C0`, `homeostat`, `entity_grounding`, `SO(12)_self`, and `g_speak`.
2. **Dormant Post-Homeostat Cold Arbitration Scaffolding (`cold_refractory_pages`, PoE disagreement veto `-log Z`):** Architecturally clean and verified by unit tests (`det(Q)=-1` equivariant, refractory horizon & PoE conflict veto work as specified), **provided it is kept opt-in (`default=False/0`) and documented transparently as empirically neutral (`p=0.414`, `152/198` ties) on Tang 20s fMRI decoding**.
3. **Methodology Artifacts (in `platonic-manifolds`, not `living-mind` core):** Strictly nested 8-fold LOSO + causal online running-RMS homothety (`amp_rms = 0.955–1.067`, coverage `51.5–57.6%`), CMH/Kitagawa Simpson decomposition, and the P0 gallery parity self-check guard are genuinely high-value permanent wins.

### Do NOT Upstream As-Is / Keep Experimental (Failed, Null, or Dead Code)
1. **Coherence-Capital `g_speak` Grounding Formula (`sensory_coherence_capital_p > 0` with `h_excess_g = h_peak_g - mean(h)`):** **DO NOT promote or claim as an improvement.** It failed H1 DiD (`-0.0126` on `wt103_excess`, `-0.0402` on `wt103_idrate`), introduced anti-cone bias (`rho = -0.36`), and degraded real-brain selectivity relative to K4 Legacy.
2. **Hard Public-Key Cone Centering (`sensory_center_public_keys=True`):** Keep opt-in/experimental only; showed no benefit and degraded raw cosine (`p=0.013`) and `d463_excess` (`p=0.049`).
3. **Dead `self._cc_precision` / Sherman–Morrison Tracker (`sensory_sm_eps0`, `cc_i_sm_raw`):** Strip dead `O(D^2)` per-tick matrix updates (and fix the misleading test name/docstring in `test_bci_k5_coherence_capital_grounding.py`) before any upstream PR; retain only `self._cc_m2` if stationary nematic crowding is kept as optional telemetry.
4. **Pre-Merge Requirements:** Rebase from `2b2739b` (`v0.6.1-dev`) onto `ac38806` (`v0.6.4-dev`), regenerate `FOUNDATION_PROOF_MANIFEST.json`, and verify Python/Rust `LMBODY02` canonical config JSON round-tripping across all 46+ `test_unified_spine.py` tests.
