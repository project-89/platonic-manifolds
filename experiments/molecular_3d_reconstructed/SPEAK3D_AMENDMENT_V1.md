# M3D-25 (`speak3d01`) — Pre-Execution Amendment V1 (Outcome-Blind Provenance, Cohort & Protocol Alignment)

**Date:** 2026-12-21  
**Stage:** Strictly **outcome-blind, pre-Commit-2, pre-GPU-execution** (zero held-out GPU evaluations run; superseded R1 cohort preserved untouched in `results/molecular_3d_reconstructed/speak3d01/r1_rejected_pre_audit/`)  
**Parent Commit 1b:** `e78dd66edff09ff9919e3c7219cd3552231e6c25`  
**Independent Pre-Run Audit R1:** `experiments/molecular_3d_reconstructed/SPEAK3D_REVIEW_R1.md` (`REVISE BEFORE COMMIT 2`, `2 P0 / 5 P1 / 5 P2` — all resolved below)

---

## 1. Shard Provenance & Complete Cross-Program Exclusion Universe (P0-1 & P2)

During pre-mining provenance verification immediately after locking Commit 1b (`e78dd66`), inspection of `experiments/molecular_3d_reconstructed/ring3d_amendment_sources.json` and `results/molecular_3d_reconstructed/ring3d01/cohort_lock.json` showed that `shard_094.parquet..shard_124.parquet` (`31` shards) had already been scanned by `M3D-23-AMEND-V1` (`ring3d01`):

- `shard_001..003, 043` (`4` shards): permanent development exclusions (`4,275,222` base development `ik14` keys, yielding `4,292,903` combined M3D-22 baseline `ik14` keys, plus `215` extra raw-SMILES `ik14` keys and `1,480,782` dev multiring scaffolds; total final exclusion union `4,312,080` `ik14` keys and `1,492,080` multiring scaffolds).
- `shard_044..068` (`25` shards): scanned by `M3D-22` (`stereo3d01`) for single-site 3D alkenes, rings, and chiral pairs.
- `shard_069..124` (`56` shards): scanned by `M3D-23` (`ring3d01`, including `M3D-23-AMEND-V1`) for single-site 3D alkenes, rings, and chiral pairs.
- **`shard_004..042` (`39` shards, `39,000,000` records, pinned in `speak3d_amendment_sources.json`):** previously scanned ONLY by `M3D-24` (`multisite01`) for multi-site molecules (`>= 2` simultaneous stereocenters/ring sites), by `M2D-L16..L19B` (`020..041`) for planar 2D benzene/pyridine positional isomers, and by earlier `M2D-L7..L9` planar 2D benzene scans (`004..006, 010, 012..017, 019`). **`shard_004..042` have NEVER been scanned for single-site 3D alkenes (`A_cal`), single-site 3D saturated 5/6-rings (`B_test`), or single-stereocenter 3D chiral pairs (`C_cal`, `C_test`).**

**Locked Exclusion Enforcement (resolving R1 P0-1):**
1. Evaluation shards are locked to `shard_004.parquet..shard_042.parquet` (`39` shards, exact pinned SHA-256 digests).
2. `speak3d_cohort.py` enforces exact connectivity/scaffold exclusion (`4,312,080` `InChIKey-14` + parent `InChIKey-14` keys, `1,492,080` multi-ring Bemis–Murcko scaffolds, `36,013` stereo-stripped `flat_smi` strings) AND stereo-blind `ECFP4 < 0.40` (Morgan radius 2, 2048-bit, `includeChirality=False`) across the complete **`36,013`-molecule** prior/spent fingerprint reference union (excluding development-shard singletons by `ik14` + multiring scaffold rather than 4.3M-way Tanimoto):
   - all `4,275,222` base development `ik14` keys (`4,292,903` combined baseline) + `215` extra raw-SMILES `ik14` + `1,480,782` dev multiring scaffolds (`shard_001..003, 043`),
   - all `26,349` prior/spent flat SMILES from `M2D-L1..L16` and `M3D-01..M3D-23` (including `M3D-23 r1_rejected_pre_audit`),
   - all `1,565` retained molecules from `M3D-24` (`results/molecular_3d_reconstructed/multisite01/cohort_lock.json`), and
   - **all `8,100` retained molecules from `M2D-L18` (`6,300` records, `broader_cohort.json` SHA-256 `8759cdc0...`) and `M2D-L19B` (`1,800` records, `l19_broader_fresh_cohort.json` SHA-256 `1fd1d9ce...`; `8,099` net new beyond 1 historical overlap -> `36,013` total reference fingerprints),** verified against `results/molecular_2d_wording_blind_v2/bundle_lock.json` and `results/molecular_2d_broader_scaffolds/bundle_lock.json` and sealed in `results/molecular_3d_reconstructed/speak3d01/m2d_l18_l19b_excl.json.gz` (SHA-256 pinned in `speak3d_amendment_sources.json`).

---

## 2. Exact `rdCIPLabeler` Cohort C Classification & 3D Coordinate Revalidation (P0-2)

To eliminate legacy `FindMolChiralCenters` CIP reversals and reject 3-coordinate pyramidal sulfoxides (`[S@](=O)`, incompatible with the 4-ligand Clifford determinant and 4-ligand prompts) and multi-stereogenic molecules with unspecified centers (e.g., `XODQDHCSIWMHFA`), `speak3d_cohort.py` enforces on BOTH 2D input and post-optimization 3D conformers (`K = 4` `ETKDGv3 + MMFF94` + exact `C_test_mirror` reflection):
1. `len(Chem.FindPotentialStereo(mol)) == 1`, with that unique potential stereo element being `Atom_Tetrahedral` and `Specified` (rejecting ANY additional assigned or unspecified potential stereocenters or stereo double bonds).
2. Genuine 4-coordinate tetrahedral geometry at the stereocenter (`len(list(mol_h.GetAtomWithIdx(center_idx).GetNeighbors())) == 4` after `Chem.AddHs`, rejecting 3-coordinate pyramidal centers).
3. Exact IUPAC/CIP `(R)/(S)` labeling via `rdCIPLabeler.AssignCIPLabels` (exact M3D-24 `assign_exact_cip` criterion) matching on 2D input, all `K = 4` independent 3D conformers after `Chem.AssignStereochemistryFrom3D`, and exact opposite `(R)/(S)` label on all `K = 4` reflected `C_test_mirror` conformers.
4. Cohort A `E/Z` labels are likewise cross-verified with `rdCIPLabeler.AssignCIPLabels`.

---

## 3. Outcome-Blind Calibration Supply Ladder Amendment (P1-1)

Natural PubChem supply of single-site acyclic `CH=CH` alkene `E/Z` pairs with **strictly zero nonaromatic rings anywhere in the molecule** across all `39` shards (`004..042`) after full cross-program `ECFP4 < 0.40` exclusion (including `L18` + `L19B` + `M3D-24`) is well below `180` pairs. Strictly outcome-blindly before rebuilding:
- **`A_cal` (calibration-only, ZERO confirmatory hypothesis tests run on `A_cal`):** authorized natural-supply ladder **`(180, 150, 120, 90, 60)`** independent structural components (`1` pair/component, zero nonaromatic rings anywhere).
- **`B_test` (confirmatory ring test split):** authorized balanced 5-cell ladder **`(36, 30, 24)`** pairs/cell (`180 -> 150 -> 120` independent components, exact `60`-mol tiles, all `>= 120 > 100` component floor). `C_cal = 120` and `C_test = 180` remain unchanged.

---

## 4. Fail-Closed GPU Active Preflight (P1-2 & Pre-Scoring CUDA BF16 Calibration)

`speak3d_gpu.py:run_strict_active_preflight` aborts (`RuntimeError`) on any violation of:
- `zero_alpha_err == 0.0`, `pre_assist_err == 0.0`, `post_assist_shift > 0.0`, `header_w_max == 0.0`, `const_online_max_norm_err <= 1e-5`,
- **60/60 full-batch cached-vs-uncached free-gen parity** for BOTH `dyn_post_only` AND `const_post_only` across `[-1.0, -0.25, 0.0, +0.25, +1.0, +1.5]` tiled to `BATCH_SIZE = 60`, calibrated against each model's measured **native unhooked (`s = 0`) BF16 GEMV-vs-GEMM cache noise floor** (`base_unhooked_cache_logit_diff`; e.g., `0.3125` = ~2.5 BF16 ULPs at logit ~28 on `Qwen2.5-7B-Instruct` CUDA BF16 vs `0.0` on `OLMo-2-1124-7B-Instruct`): step-1 cached-vs-uncached max logit diff across all 60 rows must satisfy `<= max(0.75, 2.5 * base_unhooked_cache_logit_diff + 0.25)` AND **zero non-tie token mismatches (`0/60`)** (any token flip whose top-2 margin exceeds `cache_logit_tol` aborts immediately; raw & non-tie counts and logit diffs are logged verbatim in `gpu_meta.json`), and
- **Active FC `_forward_tail` vs direct full-forward hook parity (`max_diff <= 1e-5`, verified exact `0.000000` on CUDA BF16 across both Qwen and OLMo-2)** across all `60` doses on both ring and chiral atlases, matching the exact `B=1` routing slice while asserting `0.0` pre-cut batch spread across all 60 rows. (Zero molecules, doses, prompts, parsers, or scoring paths were altered by this pre-scoring preflight calibration.)

---

## 5. Exact Secondary Living-vs-Static Ladder Scope & `Chiral3D_Clifford` Specification (P1-3 & P1-5)

1. **Exact `Chiral3D_Clifford` Readout (P1-5):** Correcting the shorthand `tau = 3.0` wording in Commit 1b §3, the locked extractor (`stereo3d_physics.py:286`, identical to `M3D-22`/`M3D-23`) computes `6` Burg-resolvent spectral shifts — `CHIRAL_TAU_SHIFTS = (8.0, 16.0, 30.0, 60.0)` with nuclear charge `Z` and `CHIRAL_TAU_Z2_SHIFTS = (16.0, 30.0)` with `Z^2` (`tau = lam_max(A_bond) + shift`) — yielding `6 x 3 = 18` reflection-odd features (`[s_log4, s_log6, s_sign]`), followed by calibration-only uncentered linear ridge (`center=False`, `lam = 0.05`, preserving exact reflection antisymmetry `f(-x) = -f(x)` to `<= 1e-12`).
2. **Distinguished Shrinkage Controls & End-to-End Scope (P1-3):** The secondary living-vs-static ladder distinguishes:
   - `living_clr`: paired-loss scale-invariant living CLR ODE (`dK/dt != 0`, 256 nominal / 512 refined certification),
   - `static_uniform`: frozen initial state (`x = ones`, `dK/dt = 0`, `lam = 1.0`),
   - `static_live_lambda_matched`: uniform channel weights matching `living_clr`'s **exact realized final shrinkage ratio** `x_0 / sum(a_c x_c)`,
   - `static_loocv_uniform`: uniform channel weights with calibration-LOOCV-optimal `lambda` on paired PRESS,
   - `kta_static`: nonnegative kernel-target alignment matching `living_clr`'s realized shrinkage ratio,
   - `shadow_initial_gradient`: frozen initial predictive gradient `c_pred0` + identical live richness barrier,
   - `direct_single_channel`: 100% weight on direct physical channel with calibration-LOOCV `lambda`,
   - negative controls: `shuffled_cal` and `permuted_final_weights`.
   
   **Exact stage coverage:**
   - **Molecular (`A_cal -> B_test`, `C_cal -> C_test`) & Wording-Blind FC (`ring_fc`, `chiral_fc_ind`):** ALL `9` ladder arms (`living_clr` through `permuted_final_weights`).
   - **Primary Open & Direct Free Gen (`ring_open`, `ring_direct` OLMo-2, `chiral_open_ind` Qwen):** ALL `6` non-degenerate ladder arms (`living_clr`, `static_uniform`, `static_live_lambda_matched`, `static_loocv_uniform`, `kta_static`, `shadow_initial_gradient`) alongside `nb_live`/`chiral_live` direct single-channel arms. (`shuffled_cal` and `permuted_final_weights` stop at molecular + FC.)

---

## 6. Reassignment Inference Qualification, Screen Erratum & Custody Polish (P1-4 & P2)

1. **Reassignment Inference Qualification (P1-4):** Commit 1b's paired component sign-flip test on `live - mean(reassign_0..3)` is preserved unchanged inside `p_raw` as an **assumption-dependent paired contrast** (explicitly noting that `reassign_0..3` permute molecule-level doses across components, so joint exchangeability and exact symmetry of a single binary realization minus a 4-replicate average are approximate rather than distribution-free). Alongside it, `speak3d_analyze.py` reports single-realization per-replicate paired sign-flip p-values `perm_vs_reassign_r` (`r = 0..3`, where `live` and `reassign_r` are matched single realizations) and `max_r p_r`, in addition to the locked `live > max(reassign_0..3)` hygiene gate and exact finite-sample Bernoulli-KL upper-tail bounds.
2. **Screen Erratum (P2):** Under Screen Amendment V1 (`c_full > ±0.02` & `fdiv_c > ±0.25`), `OLMo-2-Instruct` passes **`0/6`** chiral FC slots (not `1/6`; closest `c_neg_fdiv = -0.234375`). Recipient eligibility (`Qwen-Instruct` ONLY for `G4`) is unchanged.
3. **Locked Primary Parser & Sensitivity Diagnostics (P2):** Commit 1a `speak3d_parser.py` remains 100% locked for all primary confirmatory scoring; `speak3d_analyze.py` logs non-gating secondary counts of spaced `"counter clockwise"` and trailing negation phrases across all generated transcripts.
4. **Custody & Complete CIs (P2):** `export_doses_bundle()` executes with `compute_test_metrics=False` (never reads `B_test__y` or `C_test__y` or computes held-out molecular metrics). `speak3d_analyze.py` synchronizes nested `G4`/`G5` `p_raw` with top-level `holm6` mirror-audit overrides and reports 9,999-draw component-cluster bootstrap 95% CIs across all evaluated arms and living-vs-static contrasts.
5. **Unchanged Commit 1a/1b Core:** Prompts, parsers, `oracle_screen_receipt.json`, `lean/Speak3DClosure.lean` (`9/9` theorems), `alpha` values, eligible recipients, and Holm-6 `G1`–`G6` confirmatory decision rules remain 100% unchanged from Commit 1b (`e78dd66`).
