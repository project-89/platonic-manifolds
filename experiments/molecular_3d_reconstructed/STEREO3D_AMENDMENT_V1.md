# M3D-22 (`stereo3d01`) — Outcome-Blind Protocol Amendment V1 (Pre-Run Audit R1 Fixes)

- **Date:** `2026-12-20`
- **Epistemic Status:** Strictly **outcome-blind** amendment issued AFTER Astra Pre-Run Audit R1 (`NO-GO`; `STEREO3D_REVIEW_R1.md`) and **BEFORE** regenerating the replacement cohort, locking Commit 2, or running any GPU / held-out predictive evaluation.
- **Preserved Commit 1 Lock:** `c53ba9f873a1ec99c2efc719b526f6b76de49668` (`STEREO3D_PROTOCOL.md`, `stereo3d_sources.json`, `stereo3d_inputs.sha256`, `lean/Stereo3DSpectral.lean` remain completely untouched).
- **Preserved Superseded R1 Outcome-Blind Cohort:** Archived verbatim in `results/molecular_3d_reconstructed/stereo3d01/r1_superseded_outcome_blind/` (`cohort_lock.json` `43277aaa...`, `cohort_bundle.npz` `e49700dd...`).
- **Additional Pinned Exclusion Sources:** `experiments/molecular_3d_reconstructed/stereo3d_amendment_sources.json`.

---

## 1. Comprehensive Historical & Development-Shard Exclusion Universe (Fixes P0.1)

The exclusion universe is rebuilt programmatically BEFORE scanning untouched shards `044..093` from **all four** sources combined:
1. **Complete `M2D L1–L9` historical exclusion loader** (`experiments/molecular_2d_cross_generalization/prepare.py:load_all_historical_exclusions`, verified to reproduce `125,652` historical connectivity keys and `78,068` historical scaffolds from the archived M2D corpus plus `results/molecular_2d_minimal_pairs/`, `results/molecular_2d_positions/`, and `results/molecular_2d_wording/panel/pairs.json`). All historical scaffolds with `>= 2` rings are canonicalized (stereo-stripped) into `excl_multiring`.
2. **Complete `M2D-L16`** (`results/molecular_2d_cross_generalization/fresh_pairs.json`, all raw + standardized-parent `ik14`, stereo-stripped `flat_smi`, and multiring `>= 2` Murcko scaffolds).
3. **Complete `M3D-01..M3D-21` structures & multiring scaffolds** (`HIST_COHORT`, `ORI_PANEL`, `fullfield01/b1_cohort_d1.json.gz`, `fullfield01/b2_cohort_d1.json.gz`, `HYDR_FREESOLV`, `HYDR_EXTERNAL`, `CONTRASTS_PANEL`, `C2` ChEMBL, `D1_PANEL`, `D2_PANEL`, `D3_PANEL` — extracting ALL raw `ik14`, standardized-parent `std_ik14`, stereo-stripped `flat_smi`, AND multiring `>= 2` Murcko scaffolds).
4. **Complete Development-Shard Connectivity Keys (`shard_001.parquet`, `shard_002.parquet`, `shard_003.parquet`, `shard_043.parquet`):** Every downloaded development shard is verified against its pinned SHA-256 in `stereo3d_amendment_sources.json`, and the `ik14` (`InchiToInchiKey(inchi)[:14]`) of **every** row across all `4,000,000` development-shard records is excluded unconditionally.

The resulting historical key + multiring scaffold manifest is frozen to `results/molecular_3d_reconstructed/stereo3d01/exclusion_universe.json.gz` (plus exact SHA-256 of the development-shard `ik14` set logged in `cohort_lock.json`), guaranteeing **zero** historical connectivity, standardized-parent, multiring Murcko scaffold, or development-shard crossings across all `7` splits.

---

## 2. Updated Mining Stopping Rule & Retained-Graph Structural Allocation (Fixes P1.4)

1. **Post-Exclusion Stopping Rule:** Scan untouched shards `shard_044.parquet..shard_093.parquet` sequentially (verifying every shard SHA-256 against `stereo3d_sources.json`), excluding any row matching `excl_ik14` (from `inchi` + `flat_smi`) or `excl_multiring`, until the **post-exclusion** candidate pools satisfy:
   - `A_pairs_clean >= 950`, `B_pairs_clean >= 300`, `C_pairs_clean >= 700`,
   - `A_E_clean >= 1,800`, `A_Z_clean >= 1,800`, `C_R_clean >= 900`, `C_S_clean >= 900`,
   OR all `50` shards are scanned.
2. **Deterministic Candidate Caps (Prior to Allocation):** After full exclusion enrichment (`ik14`, `std_ik14`, `flat_smi`, `multiring`), retain all post-exclusion `A_pairs`, up to `5,000` `B_pairs`, `4,500` `C_pairs`, `7,000` each of `A_anchor_E`/`A_anchor_Z`, and `4,000` each of `C_anchor_R`/`C_anchor_S`, ordered strictly by domain-separated `SHA-256(salt | flat_smi)`.
3. **Bridge-Free Sequential `ECFP4 < 0.40` Allocation & Retained-Graph Component Guarantee:**
   - Single-linkage union-find across all raw acyclic `CH=CH` alkene candidates chains homologous aliphatic series into one giant component. To prevent calibration/test percolation while preserving exact `ECFP4 < 0.40` disjointness on the **retained 7-split graph**:
     - Select `N_cal_A = 200` Cohort A calibration pairs sequentially (`forbid_b_motif=True`, `min_self_ecfp_disjoint=True`), shattering aliphatic chains into singleton calibration components.
     - Filter remaining `A_pairs` strictly against `A_cal` (`ECFP4 < 0.40` + zero key/multiring overlap) and select `N_test_A = 300` held-out pairs (`min_self_ecfp_disjoint=True` pass first, then deterministic fill from remaining cal-disjoint candidates up to `300`).
     - Sequentially filter and allocate `B_test = 180` (round-robin stratified across the 5 `(ring_size, ring_dist)` cells, `min_self_ecfp_disjoint=True` pass first), `A_anchor = 2,400` (`1,200 E + 1,200 Z`), `C_cal = 180` (`min_self_ecfp_disjoint=True`), `C_test = 240` (`min_self_ecfp_disjoint=True`), and `C_anchor = 1,200` (`600 R + 600 S`), strictly excluding any candidate with `ECFP4 >= 0.40` or exact-key/multiring overlap against every previously allocated split.
   - Run final joint union-find (`build_joint_components`) across **all 4,700 retained molecules across all 7 splits** and assert **zero** cross-split component sharing, **zero** historical/dev-shard overlap, and `max cross-split ECFP4 < 0.40` across all `21` split pairs.
4. **Conformer Diversity & Attrition Logging (P2):** Log both aggregate attrition and near-duplicate conformer rates (`max |D3_a - D3_b| < 1e-4 Å` across the `6` conformer pairs per molecule) across all splits in `cohort_lock.json`, framing the protocol transparently as `K_conf = 4` independently seeded converged MMFF94 draws.

---

## 3. Exact Spectral Operator, Feature Enumeration & Comparator Specifications (Fixes P1.1, P1.3, P2)

1. **`Spec3D_BurgHeat` Exact 76-Feature Enumeration:** For each $\sigma \in \{2.0, 3.5, 6.0\}\text{ \AA}$ (`20` features/$\sigma$ = `60`): `3` Laplacian eigenvalue moments (`lambda_2`, `mean`, `max`), `2` resolvent diagonal moments (`mean`, `std`), `3` normalized heat traces $\frac{1}{n}\operatorname{Tr}(\exp(-\beta L_{3D}))$ ($\beta \in \{0.2, 0.5, 1.5\}$), and `3 × 4 = 12` resolvent shell moments (`mean, min, max, std` for `d_2D = 3, 4, >=5`), plus `16` Debye scattering bins $S(q)$ (`q ∈ [0.5, 8.0]`) = **`76` total features**.
2. **Matched Symmetric Degree Normalization Across All Spectral Arms:** `burg_resolvent_even3`, `cc_phalf_even3`, and `static_eigh_even3` all operate on the matched symmetric normalized anchor coupling $K_{\mathrm{norm}} = D_A^{-1/2} K_A D_A^{-1/2}$ and query vector $k_q = d_q^{-1/2} K_{q,A} D_A^{-1/2}$ (matching `SpectralLoheNystromDuality.lean` Thms 3.6–3.8).
3. **Complete Comparator Coverage & Enforcement:**
   - `cc_phalf_even3` logs exact finite-width `D = 256` spherical Coherence Capital diagnostics (`finite256_width`, `finite256_rank`, `finite256_pr`, `finite256_energy_retained`, `finite256_gram_corr`).
   - `static_eigh_even3` enforces rank adequacy (`width == min(256, N_A)` and `min_top_eval > 1e-12`; hard failure otherwise).
   - `direct_ridge_all5` includes all 5 channels (`Blind_2D` = `AP + TT + path_hist + moments`, `R3D_EffRes`, `Spec3D_BurgHeat`, `Shape3D_Fold`, `Chiral3D_Clifford`), each scaled on anchors to equal per-channel mean-square energy before concatenation.
4. **G6 Matched-Horizon Dual Certification & `1e-12` Simplex Conservation (Fixes P1.1):**
   - Both `living_richness_all5` and `shadow_initial_gradient` integrate over the exact matched horizon `T = 256 × 0.5 = 128.0` (removing the artificial `1e-9` cutoff for non-negative shadow flow `p >= 0.0`).
   - Certification requires exact horizon completion (`|t_done - 128.0| <= 1e-9`), `max_simplex_err <= 1e-12` on **BOTH** coarse (`256`) and `2x`-refined (`512`) resolutions, `refine_dx_inf <= 1e-4`, and `refine_dE <= 1e-7`.
   - Gate `G6` requires **BOTH** `living_traj["certified"]` AND `shadow_traj["certified"]` to hold (otherwise `G6` is invalidated / `FAIL`).
5. **Calibration Fold Isolation & G1 Component-Blocked Sensitivity (P2):**
   - `calibrate_and_score_binary` recomputes feature scale `feat_scale_f` strictly inside each training fold during grouped 5-fold OOF `c_rms` estimation (and mirrors it identically across all `9,999` permutations).
   - `G1` uses the non-saturating finite-sample Rademacher ridge margin & negative MSE permutation tests (`p_perm_margin`, `p_perm_mse`) and reports component-blocked Rademacher (`p_perm_margin_comp_blocked`, `p_perm_mse_comp_blocked`) plus sign-only permutation diagnostics (`p_perm_ind_diag`, `p_perm_ass_diag`) alongside.

---

## 4. GPU On-Device Parity, Scored-Position Cancellation Denominator & Secondary Ring Prompt (Fixes P1.2 & P2)

1. **Unified On-Device Scoring Path (`stereo3d_gpu.py`):** Baselines, familiar text-only oracles, and all 257-level intervention grid batches execute through ONE shared on-device `batch_size = 60` scoring function (`_score_logits_on_device`), eliminating CPU-vs-GPU BF16 reduction drift and guaranteeing `<= 1e-6` zero-dose parity.
2. **Scored Prediction Positions Only:** Routed interventions and cancellation counts iterate strictly over scored post-colon prediction positions `t in [colon + 1 .. T - 2]` (`range(pb_len, min(t_end, T - 1))`), excluding the unscored terminal token `T - 1`.
3. **Suffix-Only Sensitivity (`__suf`):** Record `suffix_mean_lp` (`k >= div_k`, from the first divergent token onward) alongside `full_mean_lp` and `first_div_lp` for every baseline, oracle, and dose-response curve.
4. **Secondary Heterocycle-Accurate Ring Prompt:** Update secondary (non-gating) `RING_NEU` to `"A saturated ring carries two substituents.\nRelative to the ring plane:"` (`pb_len = 15` on both Qwen2.5-7B and OLMo-2-1124-7B) and `rg3` to `" Across the saturated ring framework, ..."`, verified for `0` BPE drift, `0` 2-gram/3-gram overlap, and matched dual-tokenizer branch indices `[0, 12, 6, 0]` (`rg3` branch index changed from `8` to `6`).

---

## 5. Round 2 Audit Addendum (Outcome-Blind Pre-Run Corrections — `2026-12-20`)

Following Astra Pre-Run Audit R2 (`STEREO3D_REVIEW_R2.md`; R2 outcome-blind receipts preserved verbatim under `results/molecular_3d_reconstructed/stereo3d01/r2_superseded_outcome_blind/`):
1. **Unconditional SMILES Fallback for Null-`inchi` Development Shards (Fixes R2 P0.1):** Development shard `shard_003.parquet` contains `995,822` rows with null `inchi` values and valid `SMILES`. `build_complete_exclusion_universe()` now reads both `inchi` and `SMILES` across all four development shards (`001, 002, 003, 043`), deriving `ik14` (`MolToInchiKey`) and standardized-parent `ik14` directly from `SMILES` whenever `inchi` is null or invalid, and logging exact `n_from_inchi`, `n_from_smiles_fallback`, and `n_unparseable_smiles` per development shard in `cohort_lock.json`.
2. **Complete Pre-Stopping Exclusions & Single Candidate-Cap Set (Fixes R2 P1.4):** `_scan_smiles_chunk` computes exact RDKit `ik14`, `std_ik14`, `flat_smi`, and `multiring` for every eligible candidate and enforces all exclusions **before** adding candidates to `pool_A/B/C` or evaluating stopping thresholds (`post_scan_excl == 0`). Redundant secondary slice caps (`6000/4000/3500`) are removed so only the single documented deterministic candidate cap set (`all A_pairs`, `5000 B_pairs`, `7000 A_E`, `7000 A_Z`, `4500 C_pairs`, `4000 C_R`, `4000 C_S`) applies.
3. **Diagnostic Clarifications (R2 P2):** `cc_phalf_even3`'s `finite256_*` diagnostic explicitly represents a normalized top-256 spectral truncation onto the unit sphere $S^{255}$; `_score_text_oracle` additionally reports `mean_suf_margin` (and per-set `suf_margin`) from the archived `__suf` oracle log-probabilities.

---

## 6. Round 3 Surgical Mechanical Fix (Outcome-Blind — `2026-12-20`)

Following Astra Pre-Run Audit R3 (`STEREO3D_REVIEW_R3.md`; R3 outcome-blind receipts preserved verbatim under `results/molecular_3d_reconstructed/stereo3d01/r3_superseded_outcome_blind/`):
1. **Unconditional Standardized-Parent Exclusion Across All Development Shards (Fixes R3 P0.1):** In `_dev_shard_ik14_chunk`, `_standardize_parent_ik14` is moved **outside** `if not got:` so every mixture, salt, or charged development-shard record across `shard_001.parquet`, `shard_002.parquet`, `shard_003.parquet`, and `shard_043.parquet` contributes its standardized-parent `ik14` unconditionally regardless of whether raw `InChI` conversion succeeded (with `Chem.MolFromInchi` fallback if SMILES parsing fails). Exact `n_parent_added` and `n_parent_unresolved` counts are logged per development shard in `cohort_lock.json`, and an independent mechanical post-build check confirms **0** raw, standardized-parent, flat-SMILES, and multiring-scaffold intersections across all `4,700` retained molecules before locking Commit 2.


