---
doc_id: preregistration-e6-v4-001
version: 1.0.0
last_updated: 2026-11-26
status: locked_before_gpu_eval
author: Antigravity + User (remediating Claude Opus 4.7 Adversarial Review)
---

# Pre-Registration: Experiment E6 v4 — Strictly Inductive, Fail-Closed Zero-NN World-Graph Geometry → Live 5-LLM Causal Verification

> **Temporal Lock:** Written and SHA-256-locked **before** provisioning `e6-v4-gpu` or running ANY evaluation on the brand-new `FRESH_DISJOINT` CounterFact cohort. Prior runs (`v1`, `v2`, `v3`) on the legacy 388-item test set are permanently classified as **exploratory diagnostics only** and will NOT be combined with `v4` confirmatory endpoints.

---

## 1. Frozen Artifact Provenance (SHA-256)

All manifolds, coupling graphs, vocabularies, IDFs, banlists, k-means quantizers, and solver baths are fit **exclusively** on `train_shared` (`N = 900`, indices `0..899`) with symmetric leave-one-out train coordinates and convergence-logged frozen-bath query settling. Zero `val_shared`, `legacy_test`, or `fresh_test` data enters any vocabulary, IDF, banlist, k-NN graph, or bath.

| Artifact | Path | Exact SHA-256 |
|---|---|---|
| Frozen Unified Dataset (`N = 3,304`) | `experiments/zero_nn_platonic_plm/cache/v4_unified_dataset.json` | `409ad1223c8b87cb2b2fc7be76f15f8ad1d74f48f9d7ed1a3c038eebcf43da9e` |
| Frozen Zero-NN Manifolds & Controls (`28.96 MB`) | `experiments/zero_nn_platonic_plm/cache/zero_nn_manifolds_v4_frozen.npz` | `ee0a543f4fea76aeec8d16d0573b1a68790dddb79d41ea12e0e24a0e19eb8030` |
| Provenance & Leak-Meter Log | `experiments/zero_nn_platonic_plm/cache/v4_frozen_provenance.json` | Verified programmatically before execution |
| Live 5-LLM GPU Verification Harness | `experiments/zero_nn_platonic_plm/eval_e6_v4_gpu.py` | `7a1b0d549c586d459446c4706185c115611b7213d7e83f9422ef098cf512df4f` |
| Frozen Manifold Builder | `experiments/zero_nn_platonic_plm/build_e6_v4_manifolds.py` | `03c20853610f6dd8549ceb7f0af9bd7a61e127a9d307a16058a53df5f61b7942` |
| Step 0 Forensics & Fail-Closed Redactor | `experiments/zero_nn_platonic_plm/run_e6_step0_forensics.py` | `a71bb4938425e6414b8e03041e75a17d1a1963f9e00996f56a4f42aa8ba65248` |
| Shared E1 Procrustes / Hook / McNemar Harness | `experiments/platonic_centroid_causal/run_platonic_centroid_causal.py` | `b8f3535cfb527ba35e172328eb98fc4ea5cc103311ce4ea0bc3371a8f947ca6a` |

### Cohort Composition (`N = 3,304`)
- `train_shared`: `900` (from E1 `clean_dataset.json`)
- `val_shared`: `241` (used **strictly** for selecting `D*` and global `gamma*`)
- `legacy_test`: `388` (frozen reference only; **excluded** from v4 confirmatory inference)
- `FRESH_DISJOINT` (`v4_split == "fresh_test"`): **`1,775`** brand-new CounterFact entities, strictly disjoint in both **subject string** and **Wikidata QID** from all `7,062` E1 items and all `2,108` legacy E6 entities:
  - **Domains (4):** `D2_countries` (`821`), `D4_languages` (`376`), `D3_cities` (`364`), `D6_professions` (`214`) *(CounterFact exhausted `D1_capitals` and `D5_products` in the legacy pool; noted explicitly).*
  - **Entity Types (all 3):** `T1_person` (`1,008`), `T3_org_product` (`471`), `T2_place` (`296`).
  - **Wikipedia / Wikidata coverage:** `1,761 / 1,775` (`99.2%`) for both.
  - **Independent non-circular leak check on `FRESH_DISJOINT`:**
    - `wd_target_label_hits = 0 / 1,775 (0.0%)`
    - `wd_entities_with_unlabeled_qid = 0 / 1,775 (0.0%)`
    - `wiki_target_word_hits = 159 / 1,775 (8.96%)` *(strictly from rare test-only objects absent from the train-only banlist, because test answers are forbidden in banlist construction).*
  - **Pre-GPU Zero-LLM Leak Meter on `FRESH_DISJOINT` (`DomMaj = 16.5%`):**
    - `L0_unredacted_fused`: `kNN10_inD = 47.9%`, `Ridge = 41.7%`
    - `L3_failclosed_fused`: `kNN10_inD = 27.8%`, `Ridge = 23.7%`
    - `L4_failclosed_wd_only` (zero text): `kNN10_inD = 19.8%`, `Ridge = 16.3%`
    - `L5_name_only`: `kNN10_inD = 21.4%`, `Ridge = 17.7%`

---

## 2. Mathematical Framing Commitment (Opus Finding A7)

Step 0 offline forensics verified empirically that random-init **Nematic Lohe ODE** is equivalent to Higham's convex **Nearest Low-Rank Correlation Matrix (water-filling spectral manifold)** (`CKA = 0.9991`, `Gram r = 0.9991`, `CKA vs waterfill = 0.9602`, `98.19%` variance in top-256 $K$ eigenspace). Accordingly:
- `Z_L3_fc_lohe_g*` is formally framed as the **continuous-time coupled-oscillator (Nematic Lohe) solver for Higham's Nearest Low-Rank Correlation Matrix spectral coupling manifold** — NEVER as an independent non-spectral physics phenomenon.
- Legacy hypothesis `H-E6.3` ("Lohe beats spectral math") is **retired**.

---

## 3. Recipients, Pipeline, and Pre-Declared Hyperparameter Selection

- **All 5 Flagship Recipients (canonical key layers from E1):**
  - `llama3_8b` (`L7`), `qwen25_7b` (`L8`), `gemma2_9b` (`L12`), `mistral_7b` (`L9`), `falcon3_7b` (`L6`).
  - `verify_hook_mechanics` (3-part identity/permutation/readback gate) MUST pass on all 5 recipients.
  - Any fresh item failing `locate_subject_last_token` boundary check on any tokenizer is excluded globally (`all5_tok_valid`).
- **Injection Geometry:** `centered_shell` is the **primary** transport pipeline; `global_s` is logged as secondary only.
- **Per-Arm `D*` Selection (Val-Only):** For every arm, `D*` is selected exclusively on `val_shared` (`val_pairs`) from `{32, 64, 96, 128, 192, 256}` clamped to `min(Z.shape[1], n_train - 1)` (fixing the v3 `Z_coarse` D-grid bug so `Z_coarse` fits cleanly at `D = 9`).
- **Primary Filter Selection (`gamma*`, Val-Only):**
  - Candidate grid: `gamma ∈ {4.0, 10.0, 20.0}` (`Z_L3_fc_lohe_g4`, `Z_L3_fc_lohe_g10`, `Z_L3_fc_lohe_g20`).
  - **Pre-declared selection rule:** `PRIMARY = argmax_{g ∈ {4, 10, 20}} mean_{m ∈ 5 LLMs} val_acc(m, g)`.
  - `Z_CTRL_quant` uses the matching `gamma*` (`Z_CTRL_quant_g*`).
  - Zero peeking at `fresh_test` accuracies is permitted for selecting `D*` or `gamma*`.

---

## 4. Arms, Nulls, and Pre-Registered Endpoints

### Arms (all mapped via identical `train_shared`-only `fit_procrustes_map`)
1. **`PRIMARY` (`Z_L3_fc_lohe_g*`)** — Strictly inductive, fail-closed fused Wikipedia + Wikidata manifold via Nematic Lohe / Higham NCM solver (`gamma*` selected on `val_shared`).
2. **`Z_L3_fc_nystrom_t05`** — Strictly inductive symmetric-LOO Fenichel diffusion Nyström (`t = 0.5`) on the same fail-closed graph.
3. **`Z_L0_unred_lohe_g10`** — Unredacted matched-config upper bound.
4. **`Z_L4_fc_wd_lohe_g10`** — Strictly inductive fail-closed **Wikidata-only** manifold (zero Wikipedia text, 74 banned properties, 0 unlabeled QIDs).
5. **`Z_CTRL_name_lohe_g10`** — Onomastic control (character 3–5-grams of subject name only).
6. **`Z_CTRL_coarse_9d`** — Coarse 9-D domain + entity-type indicator (`D ≤ 9`).
7. **`Z_CTRL_quant_g*`** — Train-fit per-domain k-means quantized `PRIMARY` (`k = # distinct train objects per domain`) — class-level control.
8. **`ORACLE_object_centroid`** — Train-only recipient `H_B` mean per `(domain, object)` — answer-class ceiling.
9. **`Z_NULL_haar_random`** — Matched-dimension Haar random sphere null.

### Three Mandatory Nulls
- **Null (a):** Global random permutation of donor vectors (legacy reference).
- **Null (b) — PRIMARY NULL:** **Same-domain (same-relation where available), different-object donor** (`object(k) ∉ {object(base), object(donor)}`), mapped through the exact same Procrustes map.
- **Null (c) — Class-vs-Entity Diagnostic:** **Same-object, different-entity donor** (`object(k) == object(donor)` and `k ≠ donor`, `k ≠ base`). If `PRIMARY ≈ Null (c)`, causal steering is answer-class-level rather than individual-entity-level.

### Endpoints & Pass Gates
- **E1 (Primary Confirmatory Endpoint):** Pooled swap accuracy of `PRIMARY` minus **Null (b)** across all 5 recipients on `fresh_pairs` (all 5/5 recalled `FRESH_DISJOINT` deranged pairs).
  - Inference: Hierarchical cluster bootstrap (`B = 10,000`, resampling pair clusters jointly across all 5 recipients) + exact two-sided McNemar per recipient.
  - **PASS Gate:** Pooled 95% CI lower bound `> 0.0` **AND** `≥ 4 / 5` individual recipients with exact McNemar `p < 0.01`.
- **E2 (Mechanism Decomposition — Holm-Bonferroni corrected):** Paired hierarchical bootstrap differences (`B = 10,000`):
  - `PRIMARY − Z_CTRL_name_lohe_g10`
  - `PRIMARY − Z_CTRL_coarse_9d`
  - `PRIMARY − Z_CTRL_quant_g*`
  - `PRIMARY − ORACLE_object_centroid`
  - `PRIMARY − Null (c)` (on the subset of pairs possessing a same-object different-entity peer).
- **E3 (Live Causal Out-of-Domain & Cross-Type Transfer — Holm-Bonferroni corrected):**
  - **Causal LORFO:** Leave-one-domain-out Procrustes map evaluated on held-out domain fresh pairs vs. Null (b).
  - **Causal LOTO (3-way entity type):** Leave-one-entity-type-out Procrustes map evaluated on held-out entity-type fresh pairs vs. Null (b).
  - **Explicit Pre-Registered Prediction:** Based on v3 offline LOTO (`ProcCos = 0.018`), we **explicitly predict that causal LOTO will be near Null (b) ($\approx$ null)**, confirming that a single orthogonal map from an analytical world graph does NOT extrapolate blindly across disjoint entity ontologies (`person` / `place` / `org_product`).
- **E4 (Strict Verified Dark Memory vs. Unknown Contrast Set `U` — Secondary, Holm-Bonferroni corrected):**
  - **Verified DM:** Fresh items missed by recipient `m`, recalled by `≥ 3` other LLMs, AND verified in `m` by E1's exact criteria (`dm_para | dm_icl | dm_rank`, where `dm_rank` requires `#1` raw log-prob AND `#1` subject-lifted PMI AND `PMI ≥ 0.5 nats` vs. up to 49 train distractors; `dm_icl` uses 5-shot train demos).
  - **Contrast Set `U`:** Up to `200` fresh items missed by **0 of 5 LLMs** (unknown to all 5 models).
  - Compared against object-mismatched shuffle AND `Z_NULL_haar_random`.
  - **Pre-declared Interpretation Rule:** If `unlock(U) ≈ unlock(DM)` (or `unlock(DM)` does not materially exceed `unlock(U)`), the effect is external answer-class transfer, and the wording **"dark memory unlocking" MUST BE DROPPED**.
- **E5 (Leakage Ladder):** Report causal accuracy (vs. Null (b)) side-by-side with the pre-GPU zero-LLM leak-meter score across `L0_unredacted`, `PRIMARY (L3_failclosed)`, `L3_nystrom_t05`, `L4_wd_only`, `Z_name`, `Z_coarse`, `Z_quant`, and `Z_random_null`.
- **Full Logging:** Save decoded generation text for EVERY swap trial per recipient (`v4_eval_<model>.json`), and report all arms with zero post-hoc exclusions.

---

## 5. Locked Allowed-Wording Matrix (Opus Step 2)

1. **If E1 passes AND `PRIMARY > Z_quant` (`p_holm < 0.05`) AND `PRIMARY > Z_name` (`p_holm < 0.05`) AND `PRIMARY > Z_coarse` (`p_holm < 0.05`):**
   > *"Inductive, fail-closed zero-NN world-graph geometry causally steers factual recall in 7B–9B LLMs beyond answer-class quantization, onomastic, and coarse domain controls."*
2. **If E1 passes AND `PRIMARY > Z_name` and `> Z_coarse`, BUT `PRIMARY ≈ Z_quant` (or `PRIMARY ≈ Null (c)`):**
   > *"Answer-class relational geometry recoverable from fail-closed redacted world-graph structure causally steers factual recall in 7B–9B LLMs."* (No claim of entity-specific causal steering beyond class level.)
3. **If `PRIMARY ≈ Z_name`:**
   > Wording MUST attribute the causal effect to **onomastic / morphological structure**.
4. **If E1 fails:**
   > Report null cleanly without post-hoc rescue.
5. **Always:** Describe Nematic Lohe strictly as a **coupled-oscillator solver equivalent to Higham's convex Nearest Low-Rank Correlation Matrix / spectral coupling manifold** (`CKA = 0.9991`).
