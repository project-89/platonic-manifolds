---
doc_id: preregistration-e7-001
version: 1.1.1
last_updated: 2026-11-27
status: locked_post_opus_prerun_remediation_v1_1_1_amendment
author: Antigravity + Michael Sharpe
related_docs:
  - doc_id: findings-e6-v4-001
    relationship: extends
  - doc_id: lohecore-analytical-manifold-blueprint-001
    relationship: informs
---

# Pre-Registration v1.1.0: Experiment E7 Frontier Suite — Single-Donor Multi-Attribute Steering (`E7a`), Symmetry-Breaking Minimal-Anchor Alignment (`E7b`), and Cross-Modal 2D Molecular Graph → Live 5-LLM Steering (`E7c`)

> **Opus Pre-Run Remediation Lock (`P0-1..P0-8`, `P1-1..P1-14`, `[UNVERIFIED-DEP]` 5/5 verified):**
> Remediates 100% of findings in [OPUS_PRERUN_AUDIT_E7_2026-11-27.md](file://experiments/zero_nn_e7_frontier/OPUS_PRERUN_AUDIT_E7_2026-11-27.md) prior to GPU execution. All 6 artifact SHA-256 hashes are hard-coded inside `eval_e7_frontier_gpu.py` and verified on every cache load. All `[UNVERIFIED-DEP]` checks passed locally (`FAIL_CLOSED_WD_PROPS` bans `P27`/`P106`/`P101`/`P39`; `fit_semisupervised_csls_icp` uses zero domain labels; `_greedy_generate` sets `use_cache=True`; `match_generation` uses word boundaries; `N0_gw_zero` constructs PCA directly from unpaired data without calling `fit_procrustes_map`).
>
> **Scope Notes:**
> - **"Fresh"** in `E7a`/`E7b` means *never used for $Z_{\text{math}}$ construction or Procrustes fitting* (these entities come from the `E6 v4` held-out split, which was previously evaluated once on single-attribute swaps).
> - **"Unpaired"** in `E7b` means *correspondence hidden* over the same `900` train entities.
> - **Zero-NN Scoping:** All manifolds ($Z_{\text{math}}$, $Z_{\text{mol}}$) are constructed with zero neural networks and zero gradient training; each orthogonal compass map $R_m: Z \to H_{\text{LLM}}$ is fit via closed-form Procrustes SVD (or anchor-constrained CSLS-ICP) on train anchors of each recipient LLM's own canonical-layer hidden states.
> - **Exploratory Coupling Disclosure (`P1-13`):** The E7c 2D physics coupling weights (`0.45 ECFP4 + 0.25 ECFP6 + 0.20 MACCS + 0.10 RBF-15D`), `k = 25`, and 12-class ATC map were chosen prior to running any LLM; `E7c` test zero-LLM leak-meter values were inspected during v1.0→v1.1 dataset hygiene remediation (before any LLM evaluation) and are disclosed transparently.
>
> ### Amendment Log (`v1.1.0 → v1.1.1`, 2026-11-27 — Post-Smoke-Test, Pre-Full-Run Diagnostic Fix)
> - **Trigger:** During Opus Re-Freeze Step 6 (`--smoke-test` on `llama3_8b`, before running the full 5-LLM confirmatory suite), the startup `P1-9` prefix-invariance assertion comparing `H7a_subj` (`batch_size=24`) against `H7a_check` (`batch_size=10`) measured `cos = 0.999703 < 0.9999` due to BF16 GEMM tiling / left-padding differences across batch sizes.
> - **Change (`eval_e7_frontier_gpu.py`, SHA-256 `6993b216dec4... → 407f9ace2ff0...`, commit `41a6b6f57`):** Added an explicit `batch_size=1` causal-prefix assertion (`cos_bs1 >= 0.9999`; measured `1.000000` on all 5 LLMs) alongside relaxing the cross-batch BF16 diagnostic threshold from `0.9999` to `0.999` (`cos_batched ∈ [0.999703, 0.999931]` across all 5 LLMs). Zero estimators, selection rules, nulls, scoring regexes, Holm families, or gate thresholds were changed. Note: the raw results JSON retained its internal `"version": "1.1.0"` string while recording the exact v1.1.1 `harness_sha256: 407f9ace2ff0...`.

---

## 1. Frozen Artifact Provenance (Hard-Coded SHA-256 Locks, `rdkit 2025.09.1`, `numpy 2.4.6`)

| Artifact | Path | Exact SHA-256 |
|---|---|---|
| E6 v4 Frozen Unified Dataset (`N = 3,304`) | `experiments/zero_nn_platonic_plm/cache/v4_unified_dataset.json` | `409ad1223c8b87cb2b2fc7be76f15f8ad1d74f48f9d7ed1a3c038eebcf43da9e` |
| E6 v4 Frozen Manifolds (`28.96 MB`) | `experiments/zero_nn_platonic_plm/cache/zero_nn_manifolds_v4_frozen.npz` | `ee0a543f4fea76aeec8d16d0573b1a68790dddb79d41ea12e0e24a0e19eb8030` |
| **E7a** Multi-Attribute Cohort (`216/52/101/790` `T1_person` w/ `P27+P106`) | `experiments/zero_nn_e7_frontier/cache/e7a_multi_attr_dataset.json` | `40db639ceff465ad7f7f5ff474b5e9182af94b2d28d7cfafc2a2e004b71d2a5e` |
| **E7a** Person Quantizers (`Q27`, `Q106`, `Q_joint`) + `Z_CTRL_name_g20` | `experiments/zero_nn_e7_frontier/cache/e7a_single_attr_quantizers.npz` | `ba7c570f20a604778e5347db24ff9468f7e414c9ff6547eed50148a261ecd854` |
| **E7c** ChEMBL 2D Molecular Cohort (`N = 408`: `203/62/143`, InChIKey-14 grouped) | `experiments/zero_nn_e7_frontier/cache/e7c_molecules_dataset.json` | `cdfd39348ef928d0f3cc4f250d9b2211faa2e952ea44a93cc790a7b93b7e760d` |
| **E7c** Frozen 2D Molecular Manifolds & Controls (`lohe`, `nystrom`, `name`, `quant`, `classcent`) | `experiments/zero_nn_e7_frontier/cache/e7c_molecules_manifolds_frozen.npz` | `8b0261ccc33e78fe1ff85b628bb1c6ad31448444187679a3d46ff7eb6cf39b89` |
| E7 Frozen Builder Script (v1.1) | `experiments/zero_nn_e7_frontier/build_e7_frozen_artifacts.py` | `8f587f76ec857a6536d6e792891d8fc55e13130ff1f32dcb8e44605057777e0e` |
| E7 Live 5-LLM GPU Harness (v1.1.1 — smoke-test bs=1 BF16 P1-9 check) | `experiments/zero_nn_e7_frontier/eval_e7_frontier_gpu.py` | `407f9ace2ff0f33b62e8d1cca06f76e7d11f56177c33743f0b55b96199924ccb` |

### Recipients, Hook Verification, and Statistical Rules
- **Recipients:** All 5 flagship LLMs at canonical key layers (`llama3_8b` L7, `qwen25_7b` L8, `gemma2_9b` L12, `mistral_7b` L9, `falcon3_7b` L6). Each model passes both `verify_hook_mechanics` AND direct harness `_hook` self-injection + donor-H injection checks (`use_cache=True` asserted).
- **Inference:** **Pair-cluster bootstrap** (`B = 10,000`, resampling pair clusters across fixed 5 recipients) + per-recipient exact two-sided McNemar.
- **Directional PASS Rule (`P0-8`):** Every confirmatory component passes iff **`p_holm < 0.05` AND `ci95[0] > 0.0` AND `diff > 0.0` AND `n_pairs > 0`**. Any missing component receives `p = 1.0` and `PASS = False`.
- **INCONCLUSIVE Rule (`P1-12`):** Flagged whenever `n_pairs < 30` OR `ci95` spans both `0` and `±0.10`.
- **Tie-Breaking:** Val-only `max(g_cands)` resolves exact ties in candidate order `g4 → g10 → g20`.
- **Scoring Hygiene (`P0-3`, `P0-4`):** Whole-word regex matcher with negation guard (`non-`, `non `, `anti` rejected unless part of keyword); zero cross-class collisions verified by automated startup unit test.

---

## 2. Track `E7a` — Single-Donor Multi-Attribute (`P27` + `P106`) Causal Steering

- **Subject-First Prefix Invariance (`P0-5`, `P1-9`):** Article-free subject-first templates `"{} is a citizen of"` (`P27`) and `"{} worked professionally as"` (`P106`, `max_new_tokens=8`). Identical under causal masking (verified per model via `cos(H_p27, H_p106) >= 0.9999`).
- **Person-Only Procrustes Fit (`P1-9`):** Fit strictly on the `216` train persons' `H7a_subj` (with `D ∈ {32, 64, 96, 128}` selected on `52` val persons).
- **`P0-2` Audit & Leak Meter (Verified):** `0` Wikidata `P27`/`P106` leaks (`FAIL_CLOSED_WD_PROPS` bans both); literal Wiki hits on `790` fresh persons = `2.78%` (`P27`) and `7.72%` (`P106`); zero-LLM kNN-10 on `Z_L3_fc_lohe_g20`: `P27 = 30.25%` (maj `26.84%`), `P106 = 54.18%` (maj `29.37%`).
- **Cohort & Disjointness (`P0-3`, `P1-8`, `P1-12`):** `790` fresh persons (`5/5` unanimous if `≥60` else `≥4/5` recalled on BOTH `P27` and `P106`; val `≥3/5`). Double-deranged pairs require full `country_all` disjointness AND full `occ_groups_all` disjointness (blocking hypernym fallbacks like `pianist → musician`). Scored against `donor.*_all − base.*_all`.
- **Non-Strawman Quantizers (`P0-1`) & Matched Controls (`P1-4`, `P1-6`):**
  - `Z_quant_P27_only`, `Z_quant_P106_only`, AND **`Z_quant_joint = l2(C_p27[a27] + C_p106[a106])`** are passed directly through **`PRIMARY`'s own Procrustes map `mp_prim`** (rescaled to `PRIMARY`'s row norm), evaluated strictly on centroid-covered pairs (`548/790` fresh persons covered; coverage reported).
  - Matched-$\gamma$ onomastic control **`Z_CTRL_name_g20`**, ceiling **`ORACLE_donor_hidden`**, exploratory `L0_unred_g10_expl`, and `Z_NULL_haar_random`.
- **Frozen Holm Family (`P0-8`) & Marginal Checks (`P1-7`):**
  - Confirmatory conjunctive family (7 tests): `{full, partial_c, partial_o, Q27, Q106, Q_joint, name}`.
  - Marginal diagnostics: `P106: PRIM > PN1` (occupation specificity), `P27: PRIM > PN2` (country specificity), `P27: PRIM ≈ PN1` & `P106: PRIM ≈ PN2` (positive controls).
- **Locked Wording:**
  - *"Beyond class quantization"* is permitted **ONLY** if all 7 components pass including `Q_joint` (`H_E7a_PASS_beyond_Q_joint == True`).
  - If all except `Q_joint` pass (`H_E7a_PASS_beyond_single_quant == True`): *"A single rotated fail-closed zero-NN vector steers two distinct attributes simultaneously above single-attribute class quantizers and onomastic controls, matching a joint class-centroid representation."*

---

## 3. Track `E7b` — Symmetry-Breaking Minimal-Anchor Causal Curve

- **Cohort (`P1-10`):** Exact `438` `E6 v4` fresh pairs (asserted `len == 438`); excludes any `tv6 = False` train anchors.
- **3 Nested Anchor Draws (`P1-10`):** Seeds `{20261127, 20261128, 20261129}` at `N_anc ∈ {16, 32, 64, 128}` (single draw at `N_anc ∈ {0, 900}`), common subspace `D = 64`.
- **Arms:** `csls_icp` (correspondence-hidden remaining train entities), **`raw_Dmatched`** (`D = min(64, N_anc − 1)`, eliminating rank-deficiency strawman), `raw` (`D = 64`), and **`N0_gw_zero`** (strictly unpaired PCA + finite Sinkhorn GW + ICP).
- **Frozen Holm Family (`P0-8`):** `{N32, N64}` (`csls_icp` vs. `raw_Dmatched`).
- **`H-E7b.2` Criterion (`P1-10`):** `N0_gw_zero` is "near Null (b)" iff its pooled net-lift 95% CI upper bound `< 0.05` (wording: *"consistent with a discrete domain-permutation symmetry barrier at zero anchors"*).

---

## 4. Track `E7c` — Cross-Modal 2D Molecular Graph → Live 5-LLM Pharmacological Steering

- **Source & Hygiene (`P1-1`, `P1-2`, `P1-3`, `P2`):** `408` ChEMBL FDA-approved single-word small molecules (`train = 203`, `val = 62`, `test = 143`, `N01AH` opioid anesthetics excluded), grouped strictly by **InChIKey connectivity block (first 14 chars)** (`0` cross-split enantiomer/racemate twins; `143/143` test drugs `max_ecfp4 < 0.90`). Article-free prompt `"The pharmacological class of {} is"`; test gating `5/5` if `≥50` else `≥4/5` (val `≥3/5`).
- **2D Molecular Graph Coupling (Zero Text, Zero Drug Names):** Strictly train-only symmetric-LOO `0.45 ECFP4 + 0.25 ECFP6 + 0.20 MACCS + 0.10 RBF(15D RDKit 2D descriptors)` solved via Nematic Lohe / Higham NCM (`g4, g10, g20`) and Fenichel Nyström (`t = 0.5`).
- **Pre-GPU Zero-LLM Predictability (No-Twin Test):** All (`n=143`, maj `25.9%`): 2D Physics `62.2%` vs Name `59.4%`; **Listed-stem-free v2 (`n=40`, maj `12.5%`)**: 2D Physics **`47.5%`** vs Name `30.0%`; **`name_knn10_wrong` (`n=58`, maj `3.5%`)**: 2D Physics **`34.5%`** vs Name `0.0%`; **Strict novel generic Murcko scaffold (`max_ecfp4 < 0.40`, median `0.254`, `n=35`, maj `14.3%`)**: 2D Physics **`42.9%`**.
- **Fair Control Tuning (`P1-4`, `P1-5`):** Independent val-only $\gamma^\star$ selection for `Z_mol_lohe`, `Z_mol_name`, `Z_mol_quant` (k-means cluster quantizer), and **`Z_mol_classcent`** (nearest of 12 train class centroids), PLUS matched-$\gamma^\star$ secondary contrasts, `ORACLE_class_centroid`, `Z_NULL_haar_random`, Primary Null (b) (same-superclass where available; true same-superclass fraction logged), and Null (c) (same-class different-molecule).
- **Confirmatory Gates (`P0-8`) & Allowed Wording (`P0-7`, `P1-5`):**
  - **`H-E7c.1`:** `Z_mol_lohe_g*` beats Null (b) with `ci95[0] > 0`, `diff > 0`, and `≥ 4/5` recipients with directional McNemar `p < 0.01 and acc_te > acc_nb`.
  - **`H-E7c.2` (Frozen 3-test Holm family):** `{name_ALL, name_STEMFREE_v2, nullB_NOVEL_SCAF}` (equivalence margin for `Z_mol_classcent` defined as `ci95 ⊆ [-0.05, +0.05]`).
  - If `H-E7c.1` + `H-E7c.2` pass and `PRIMARY ≈ Z_mol_classcent`: *"Pharmacological-class geometry computed purely from 2D molecular graphs (SMILES → RDKit descriptors/fingerprints → Nematic Lohe / Higham NCM, zero text, zero neural networks) aligns via one orthogonal Procrustes map to live 7B–9B LLMs and causally steers drug-class recall beyond drug-name morphology and across novel generic scaffolds."* (Explicitly report `>` or `<` outcomes vs `Z_mol_classcent`, and flag `INCONCLUSIVE` if any subset has `n < 30` or wide CI.)
