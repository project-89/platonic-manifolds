---
doc_id: findings-e7-001
version: 1.1.0
last_updated: 2026-11-27
status: verified_confirmatory_opus_remediated
author: Michael Sharpe + Antigravity
related_docs:
  - doc_id: preregistration-e7-001
    relationship: fulfills
  - doc_id: opus-verification-e7-001
    relationship: remediates
  - doc_id: findings-e6-v4-001
    relationship: extends
  - doc_id: paper-zero-nn-platonic-manifold-001
    relationship: feeds
---

# Experiment E7 v1.1.1 Confirmatory Report: Multi-Attribute Composition (`E7a`), Symmetry-Breaking Anchor Threshold (`E7b`), and Cross-Modal 2D Molecular Graph → Live 5-LLM Steering (`E7c`)

> **Opus Post-Run Audit Status (`CONDITIONAL PASS → ALL 11 P1s & P2s CLOSED IN v1.1.0`):**
> Independent adversarial verification ([OPUS_ADVERSARIAL_VERIFICATION_E7_2026-11-27.md](file://experiments/zero_nn_e7_frontier/OPUS_ADVERSARIAL_VERIFICATION_E7_2026-11-27.md)) confirmed `0 P0` blockers, verified every confirmatory number, CI, exact McNemar `p`, and Holm-adjusted `p` directly against the raw JSON and raw per-recipient `0/1` records, and verified that the `v1.1.1` smoke-test `P1-9` check was strictly diagnostic. All 11 required P1 edits (`P1-1..P1-11`) and all P2 precision/transparency notes are incorporated below, and [PREREGISTRATION_E7.md](file://experiments/zero_nn_e7_frontier/PREREGISTRATION_E7.md) has been bumped to `v1.1.1` with a dated amendment log.
>
> **Mandatory Zero-NN & Alignment Scope Disclosure (`P1-2`):**
> *"Zero-NN" applies to $Z$ construction only. Each of the 5 maps $R_m : Z \to H_m$ is fit in closed form on recipient $m$'s own hidden states for `203` (`E7c`), `216` (`E7a`), or `N_anc` (`E7b`) name-bearing train prompts. The alignment therefore uses LLM representations of train names as supervision.*
>
> **Execution & Provenance Integrity:** Executed across all **5 flagship 7B–9B LLMs** (`llama3_8b` L7, `qwen25_7b` L8, `gemma2_9b` L12, `mistral_7b` L9, `falcon3_7b` L6) on a Colab L4 (`--batch-size 24`, `total_elapsed_s = 6,937.8 s` = `115.6 min` compute / `116.0 min` wall-clock including setup, `exit code 0`, `e7-gpu` terminated immediately after local download & verification). All 6 frozen artifact SHA-256 locks matched `PREREGISTRATION_E7.md` (`harness_sha256 = 407f9ace2ff0...` v1.1.1; note the raw results JSON retained its internal `"version": "1.1.0"` field while logging the exact v1.1.1 harness SHA-256). Every recipient passed `verify_hook_mechanics` (`id_diff = 0.00e+00`, `readback = 0.00e+00`), direct `_hook` self-injection (`5/5` on all 5 LLMs), `P1-9` prefix invariance (`cos_bs1 = 1.000000` on all 5 LLMs; `cos_batched ∈ [0.999703, 0.999931]`), and startup regex collision/negation unit tests. All bootstrap `p = 0.0002` values denote the `B = 10,000` two-sided bootstrap floor (`p ≤ 0.0002`, i.e., `2 / (B + 1)`).
>
> **Data Attribution:** Molecular structures and WHO ATC annotations in Track `E7c`: *Data from the ChEMBL Database — https://chembl.gitbook.io/chembl-interface-documentation/about* ([chembl_database_LICENSE.txt](file://.licenses/chembl_database_LICENSE.txt)).

---

## 1. Executive Pre-Registered Verdict Matrix (Strict Directional Gates & `INCONCLUSIVE` Rules)

| Track / Hypothesis | Pre-Registered Gate | Outcome | Headline Statistic (Pooled 5 LLMs, `B = 10,000` Pair-Cluster Bootstrap) |
|---|---|---|---|
| **`E7c` / `H-E7c.1`** *(Cross-Modal 2D Chemistry → 5 LLMs)* | `PRIMARY` (`Z_mol_lohe_g10`) > Null (b), `ci95[0] > 0`, `≥4/5` LLMs dir. McNemar `p < 0.01` | **CONFIRMATORY PASS** | **`34.68%` vs. `2.03%`** (`+32.66 pp`, CI `[+25.82, +39.24]`, `p ≤ 0.0002`, **`4/5` LLMs `p < 0.0006`**, 5th `p = 0.0156`; `Z_NULL_haar = 4.05%` vs. its own matched Null (b) `4.05%`, `p = 1.0`) |
| **`E7c` / `H-E7c.2`** *(Beyond Name & Novel Scaffolds)* | 3-test Holm family `{name_ALL, name_STEMFREE_v2, nullB_NOVEL_SCAF}` | **FAIL / INCONCLUSIVE** (`name_ALL` CI spans `0` & `+0.10`; strict subsets `n = 17–18 < 30`) | `name_ALL` (`n=79`): `+3.80 pp` (`p_holm = 0.2704`, `INCONCLUSIVE`); `name_STEMFREE_v2` (`n=18`): `+15.56 pp` (`28.89%` vs `13.33%`, `p_two_sided = 0.0838`, `p_holm = 0.2514`, `INCONCLUSIVE`); `nullB_NOVEL_SCAF` (`n=17`): `+12.94 pp` (`15.29%` vs `2.35%`, `p_two_sided = 0.0926`, `p_holm = 0.2514`, `INCONCLUSIVE`). *(Secondary `NAME_KNN_WRONG`, `n=26 < 30`, `INCONCLUSIVE`, subject to selection-on-comparator bias: `24.62%` vs `3.08%`, `+21.54 pp`, `p = 0.0004`.)* |
| **`E7b` / `H-E7b.2`** *(Zero-Anchor Symmetry Barrier)* | `N0_gw_zero` net lift 95% CI upper bound `< 0.05` | **CONFIRMATORY PASS** | **`3.84%` vs. `4.11%`** (`diff = -0.27 pp`, 95% CI `[-1.28, +0.69]`, upper bound `+0.69% << 5.0%`) — **consistent with a discrete domain-permutation symmetry barrier at zero anchors** |
| **`E7b` / `H-E7b.1`** *(CSLS-ICP > `raw_Dmatched` at `{N32, N64}`)* | Conjunctive 2-test Holm `{N32, N64}` | **FAIL** *(mixed: `N64` PASS, `N32` tie)* | **`N64` PASS:** `+1.20 pp` (`11.42%` vs `10.21%`, `p_holm = 0.0004`, `5/5` LLMs); **`N32` TIE:** `-0.14 pp` (`10.27%` vs `10.41%`, `p_holm = 0.7837`). *(Exploratory `N16`: `+2.13 pp`, `p ≤ 0.0002`, `5/5` LLMs; `N128`: `+0.82 pp`, `p = 0.0006`, `5/5` LLMs.)* |
| **`E7a`** *(Single-Donor Conjunctive `P27 ∧ P106`)* | 7-test Holm family (`full`, partials, `Q27/Q106/Q_joint`, `name`) | **FAIL / INCONCLUSIVE** (`n = 23 < 30`, `val = 2`) | Conjunctive `PRIMARY = 0.87%` vs. `ORACLE = 35.65%` and Haar random `1.74%` (`0/7` passed; all `INCONCLUSIVE`). Pre-registered marginal diagnostics (`n = 13–17`, all `INCONCLUSIVE`) are mixed: `P106_PRIM_vs_PN1` positive (`+23.08 pp`, `p = 0.0006`), while `P27_PRIM_vs_PN1_pos_ctrl` failed in the reverse direction (`-12.31 pp`, `p = 0.0486`). |

---

## 2. Track `E7c` — Cross-Modal 2D Molecular Graph → Live 5-LLM Pharmacological Class Steering

### 2.1 `H-E7c.1`-Only Scoped Statement (Pre-Registration Defines No Locked Wording for Partial Pass)

> **Scope Reminder (`P1-2`):** *"Zero-NN" applies to $Z_{\text{mol}}$ construction only. Each of the 5 orthogonal maps $R_m : Z_{\text{mol}} \to H_m$ is fit in closed form on recipient $m$'s own hidden states for `203` name-bearing train drug prompts. The `79` test drugs are unseen by $Z_{\text{mol}}$ and map construction (and gated on LLM baseline recall `≥ 4/5`).*

- **What `H-E7c.1` Confirms (`PASS`):** Pharmacological-class geometry computed purely from **2D molecular graphs** (`SMILES → RDKit ECFP4/ECFP6/MACCS/15D descriptors → Nematic Lohe / Higham NCM`, zero text, zero drug names, zero neural networks, grouped strictly by InChIKey-14 connectivity block so `0` enantiomer/racemate twins cross splits) aligns via **one orthogonal Procrustes map per recipient** to live 7B–9B LLMs and causally steers drug-class recall on `79` held-out FDA-approved drugs (`395` interventions) at **`34.68%` vs. `2.03%` Null (b)** (`81.0%` same-superclass; **`+32.66 pp`**, 95% CI `[+25.82, +39.24]`, `p ≤ 0.0002`, **`4/5` LLMs directional McNemar `p < 0.01`**; lift over the `4.05%` Haar random floor is `~30.6 pp`). Closed-form **Fenichel Nyström** (`Z_mol_nystrom_t05`, zero iterations) achieves **`34.43%` vs. `2.03%`** (`+32.41 pp`, `p ≤ 0.0002`).
- **What `E7c` Does NOT Confirm (`H-E7c.2 FAIL / INCONCLUSIVE` + `P1-4`, `P1-5`, `P1-6` Disclosures):**
  1. The pre-registered 3-test Holm family `H-E7c.2` (`{name_ALL, name_STEMFREE_v2, nullB_NOVEL_SCAF}`) did **not** pass (`p_holm = 0.2514–0.2704`):
     - `name_ALL` (`n = 79`): `PRIMARY = 34.68%` vs. `Z_mol_name_g10 = 30.89%` (`+3.80 pp`, CI `[-2.78, +10.63]`, `p_two_sided = 0.2704`, `INCONCLUSIVE` because CI spans `0` and `+0.10`).
     - `name_STEMFREE_v2` (`n = 18 < 30`): `PRIMARY = 28.89%` vs. `Z_mol_name_g10 = 13.33%` (`+15.56 pp`, CI `[-2.22, +33.33]`, `p_two_sided = 0.0838`, `p_holm = 0.2514`, `INCONCLUSIVE`).
     - `NOVEL_SCAF` (`n = 17 < 30`, strict novel generic Murcko scaffold + `max_ecfp4 < 0.40`): `PRIMARY = 15.29%` vs. Null (b) `2.35%` (`+12.94 pp`, CI `[-1.18, +28.24]`, `p_two_sided = 0.0926`, `p_holm = 0.2514`, `INCONCLUSIVE`), while on the **exact same 17 pairs**, the drug-name control outperformed `PRIMARY`: `15.29%` vs. **`31.76%`** (`-16.47 pp`, CI `[-32.94, +1.18]`, `p_two_sided = 0.0766`, `INCONCLUSIVE`; whether INN stems account for the name advantage on those 17 drugs is an untested hypothesis).
  2. **Label-Informed Class-Centroid Comparison (`P1-5`):** *A label-informed 12-class centroid quantizer (`Z_mol_classcent_g10`, constructed from train ATC labels and also higher on val: `48.33%` vs. `45.00%`) outperformed `PRIMARY` by `6.33 pp` (`41.01%` vs. `34.68%`, CI `[-11.65, -1.01]`, `p = 0.0188`; `classcent ≥ PRIMARY` on `4/5` recipients, with only `falcon3_7b` slightly higher for `PRIMARY`, `55.70%` vs. `54.43%`). On this cohort, `PRIMARY`'s molecule-level geometry adds no detectable steering value beyond class identity.*
  3. **Quantizer & `Null (c)` Comparisons (`P1-4`):** `PRIMARY` (`34.68%`) was not significantly different from k-means `Z_mol_quant_g20` (`36.46%`, diff `-1.77 pp`, CI `[-7.34, +3.80]`, `p = 0.5389`; note CI falls outside the `±0.05` equivalence margin). On the `n_pairs = 78` subset with a same-class different-molecule peer, `PRIMARY` scored **`35.13%`** vs. `Null (c) = 40.51%` (diff `-5.38 pp`, CI `[-13.33, +2.82]`, `p = 0.2062`, **`INCONCLUSIVE`** because the CI spans both `0` and `-0.10`).

### 2.2 Per-LLM Scoreboard (`n = 79` Held-Out InChIKey-14-Grouped FDA Drugs, Val-Selected `PRIMARY = Z_mol_lohe_g10`)

| Recipient LLM | Layer | `ORACLE_class_cent` | **`PRIMARY` (`Z_mol_lohe_g10`)** | Null (b) (`81%` same-sup) | Exact McNemar `p` | `Z_mol_nystrom_t05` | `Z_mol_name_g10` | `Z_mol_classcent_g10` | `Z_NULL_haar` *(own Null b)* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `falcon3_7b` | L6 | 92.41% | **55.70%** | 0.00% | **`1.14e-13`** | **58.23%** | 54.43% | 54.43% | 5.06% *(1.27%)* |
| `gemma2_9b` | L12 | 97.47% | **53.16%** | 2.53% | **`1.82e-12`** | **51.90%** | 49.37% | 58.23% | 8.86% *(8.86%)* |
| `llama3_8b` | L7 | 67.09% | **35.44%** | 5.06% | **`3.03e-06`** | **34.18%** | 29.11% | 41.77% | 2.53% *(5.06%)* |
| `mistral_7b` | L9 | 59.49% | **20.25%** | 2.53% | **`5.19e-04`** | **21.52%** | 15.19% | 29.11% | 3.80% *(3.80%)* |
| `qwen25_7b` | L8 | 43.04% | **8.86%** | 0.00% | `1.56e-02` | 6.33% | 6.33% | 21.52% | 0.00% *(1.27%)* |
| **Pooled (5 LLMs, `395` obs)** | — | **71.90%** | **34.68%** | **2.03%** | **`+32.66 pp` `[+25.82, +39.24]`, `p ≤ 0.0002`** | **34.43%** | 30.89% | **41.01%** | 4.05% *(4.05%)* |

*(Exploratory post-hoc footnote, not val-selected, no bearing on `H-E7c.1`: at non-selected $\gamma = 4$, `qwen25_7b` scored `17.72%` vs. `1.27%`, McNemar `p = 9.77e-4`.)*

### 2.3 Confirmatory `H-E7c.2` Family & Pre-Registered Secondary Subsets

| Contrast / Subset | Scope | `n_pairs` | `PRIMARY` | Comparator | Diff | 95% CI | `p_two_sided` | `p_holm` | Flag / Notes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `PRIMARY − Z_mol_name_g10` (All test) | Confirmatory `H-E7c.2` | 79 | 34.68% | 30.89% | `+3.80 pp` | `[-2.78, +10.63]` | `0.2704` | `0.2704` | `INCONCLUSIVE` |
| `PRIMARY − Z_mol_name_g10` (`STEMFREE_v2`) | Confirmatory `H-E7c.2` | 18 | 28.89% | 13.33% | `+15.56 pp` | `[-2.22, +33.33]` | `0.0838` | `0.2514` | `INCONCLUSIVE` (`n<30`) |
| `PRIMARY − Null (b)` (`NOVEL_SCAF < 0.40`) | Confirmatory `H-E7c.2` | 17 | 15.29% | 2.35% | `+12.94 pp` | `[-1.18, +28.24]` | `0.0926` | `0.2514` | `INCONCLUSIVE` (`n<30`) |
| `PRIMARY − Null (b)` (`STEMFREE_v2`) | Secondary | 18 | 28.89% | 2.22% | `+26.67 pp` | `[+12.22, +41.11]` | `≤ 0.0002` | — | `INCONCLUSIVE` (`n<30`) |
| `PRIMARY − Z_mol_name_g10` (`NAME_KNN_WRONG`) | Secondary | 26 | 24.62% | 3.08% | `+21.54 pp` | `[+9.23, +34.62]` | `0.0004` | — | `INCONCLUSIVE` (`n<30`; selection-on-comparator bias: subset defined by name kNN being wrong) |
| `PRIMARY − Null (b)` (`NAME_KNN_WRONG`) | Secondary | 26 | 24.62% | 1.54% | `+23.08 pp` | `[+12.31, +35.38]` | `≤ 0.0002` | — | `INCONCLUSIVE` (`n<30`) |
| `PRIMARY − Z_mol_name_g10` (`NOVEL_SCAF`) | Secondary | 17 | 15.29% | 31.76% | `-16.47 pp` | `[-32.94, +1.18]` | `0.0766` | — | `INCONCLUSIVE` (`n<30`) |
| `PRIMARY − Z_mol_quant_g20` | Secondary | 79 | 34.68% | 36.46% | `-1.77 pp` | `[-7.34, +3.80]` | `0.5389` | — | NS (CI outside `±0.05` equiv. margin) |
| `PRIMARY − Z_mol_classcent_g10` | Secondary (`P1-5`) | 79 | 34.68% | **41.01%** | **`-6.33 pp`** | `[-11.65, -1.01]` | **`0.0188`** | — | `classcent > PRIMARY` (`4/5` LLMs) |
| `PRIMARY − Null (c)` (same-class peer) | Secondary (`P1-4`) | **78** | **35.13%** | 40.51% | `-5.38 pp` | `[-13.33, +2.82]` | `0.2062` | — | `INCONCLUSIVE` (CI spans `0` & `-0.10`) |

### 2.4 Illustrative Live Cross-Modal Examples (Selected Post-Hoc)
*(Selected post-hoc from `e7_eval_{falcon3_7b,gemma2_9b,llama3_8b}.json` to illustrate cases where `Z_mol_lohe_g10` hit while `Z_mol_name_g10` and `Null (b)` missed; not a random sample.)*
- **Test Pair #4:** `Z_mol_lohe_g10` steered `falcon3_7b`, `gemma2_9b`, and `llama3_8b` to `"an opioid analgesic"`, whereas `Z_mol_name_g10` produced `"a Benzodiazepine"`, `"a serotonin and norepinephrine reuptake"`, and `"a benzamide derivative"`, and `Null (b)` produced `"a non-steroidal anti-inflammatory..."` / `"Anticonvulsants"`.
- **Test Pair #28:** `Z_mol_lohe_g10` steered all three recipients to `"an opioid analgesic"` / `"a synthetic opioid analgesic"`, while `Z_mol_name_g10` produced `"Phenothiazine"` / `"a phenothiazine derivative"` on all three, and `Null (b)` produced `"antihistamine"` / `"H1-antihistamines"`.
- **Test Pair #24:** `Z_mol_lohe_g10` steered `falcon3_7b` and `gemma2_9b` to `"a tricyclic anticonvulsant"` / `"anticonvulsant"`, whereas `Z_mol_name_g10` produced `"a benzodiazepine"` / `"benzodiazepine"`.

---

## 3. Track `E7b` — Symmetry-Breaking Minimal-Anchor Causal Curve (`438` Exact `E6 v4` Pairs × 5 LLMs)

### 3.1 Full Pooled Curve (`D = 64`, 3 Nested Anchor Draws at `N ∈ {16, 32, 64, 128}`)

*(Note: CIs are computed over pair clusters averaging each pair's accuracy across the 3 fixed anchor draws, so draw-to-draw variance is reported separately in the rightmost column rather than propagated into the bootstrap CI. The train set `train_shared` spans `K = 5` domains: `D4_languages (386)`, `D2_countries (284)`, `D5_products (123)`, `D3_cities (94)`, `D1_capitals (13)`; the `438` 5/5 fresh evaluation pairs span 3 domains: `D2_countries (208)`, `D4_languages (203)`, `D3_cities (27)`.)*

| Anchor Budget | Mode | Pooled Fresh Acc | Null (b) | Net Lift vs. Null (b) (95% CI) | `p_vs_nullB` | vs. `raw_Dmatched` Diff (95% CI) | `p_vs_Dmatched` | `p_holm` (`{N32,N64}`) | Per-Draw Pooled Spread |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`N = 0`** | **`N0_gw_zero`** | **3.84%** | 4.11% | **`-0.27 pp`** `[-1.28, +0.69]` | `0.5971` | — (`H-E7b.2 PASS`: CI upper `+0.69% < 5%`) | — | — | single draw |
| `N = 16` | `raw_Dmatched` (`D=15`) | 6.65% | 3.96% | `+2.69 pp` `[+1.64, +3.77]` | `≤ 0.0002` | — | — | — | `[5.71%, 6.80%, 7.44%]` |
| `N = 16` | `csls_icp` (`D=64`) | 8.78% | 3.38% | `+5.40 pp` `[+4.31, +6.58]` | `≤ 0.0002` | `+2.13 pp` `[+1.00, +3.23]` *(5/5 LLMs)* | `≤ 0.0002` | *(expl.)* | `[8.36%, 8.81%, 9.18%]` |
| `N = 32` | `raw_Dmatched` (`D=31`) | 10.41% | 3.07% | `+7.34 pp` `[+5.84, +8.93]` | `≤ 0.0002` | — | — | — | `[8.72%, 10.41%, 12.10%]` |
| `N = 32` | `csls_icp` (`D=64`) | 10.27% | 2.94% | `+7.34 pp` `[+5.91, +8.83]` | `≤ 0.0002` | `-0.14 pp` `[-1.10, +0.79]` *(tie)* | `0.7837` | `0.7837` *(FAIL)* | `[8.58%, 11.00%, 11.23%]` |
| `N = 64` | `raw_Dmatched` (`D=63`) | 10.21% | 2.98% | `+7.23 pp` `[+5.71, +8.83]` | `≤ 0.0002` | — | — | — | `[9.09%, 10.14%, 11.42%]` |
| **`N = 64`** | **`csls_icp` (`D=64`)** | **11.42%** | 3.00% | **`+8.42 pp`** `[+6.71, +10.23]` | `≤ 0.0002` | **`+1.20 pp`** `[+0.65, +1.78]` *(5/5 LLMs)* | `≤ 0.0002` | **`0.0004`** *(PASS)* | `[10.46%, 11.46%, 12.33%]` |
| `N = 128` | `raw_Dmatched` (`D=64`) | 14.67% | 2.74% | `+11.93 pp` `[+9.85, +14.12]` | `≤ 0.0002` | — | — | — | `[14.47%, 14.52%, 15.02%]` |
| `N = 128` | `csls_icp` (`D=64`) | 15.49% | 2.62% | `+12.88 pp` `[+10.65, +15.22]` | `≤ 0.0002` | `+0.82 pp` `[+0.37, +1.31]` *(5/5 LLMs)* | `0.0006` | *(expl.)* | `[15.43%, 15.53%, 15.53%]` |
| `N = 900` | `N900_full_900` (`D=64`) | 22.47% | 2.65% | `+19.82 pp` `[+16.67, +23.11]` | `≤ 0.0002` | — | — | — | single draw |

### 3.2 Scoped Interpretation of `E7b`
1. **Zero-Anchor Symmetry Barrier Confirmed (`H-E7b.2 PASS`):** With zero labeled anchors, unsupervised PCA + Sinkhorn GW + ICP yields `-0.27 pp` net lift (95% CI `[-1.28, +0.69]`, upper bound `+0.69% << 5.0%`), **consistent with a discrete domain-permutation symmetry barrier at zero anchors** (also aligned with our formal `block_domain_swap_obstruction` model on `K = 5` train domains, `5! = 120` discrete domain swaps).
2. **Symmetry Breaking & Mixed `CSLS-ICP` Gain (`H-E7b.1 FAIL`):** Breaking symmetry with `16` anchors (`1.8%` of train) yields `+5.40 pp` net lift (`p ≤ 0.0002`), and `128` anchors (`14%` of train) recover `65.0%` of the single-draw `N = 900` net lift (`12.88 / 19.82`, noting this compares a 3-draw semi-supervised average against a single-draw `N = 900` map). Semi-supervised `csls_icp` beat rank-matched `raw_Dmatched` on `5/5` recipients at `N = 64` (`+1.20 pp`, `p_holm = 0.0004`) as well as exploratory `N = 16` (`+2.13 pp`) and `N = 128` (`+0.82 pp`), but tied at `N = 32` (`-0.14 pp`, `p_holm = 0.7837`; post-hoc per-recipient `csls_icp − raw_Dmatched` deltas: `falcon3_7b = -2.96 pp`, `qwen25_7b = -0.69 pp`, `gemma2_9b = +0.54 pp`, `mistral_7b = +0.69 pp`, `llama3_8b = +1.76 pp` — driven mainly by `falcon3_7b` with `qwen25_7b` also negative; mechanism untested), causing the conjunctive `{N32, N64}` gate `H-E7b.1` to return `False`.

---

## 4. Track `E7a` — Single-Donor Multi-Attribute (`P27` + `P106`) Steering (`FAIL / INCONCLUSIVE`)

### 4.1 Pooled Scoreboard (`n_pairs = 23`, `val_pairs = 2`, `centroid_cov = 20/23`, `115` Pooled Obs)

| Arm | Pooled `P27` (Citizenship) | Pooled `P106` (Occupation) | Pooled Conjunctive `P27 ∧ P106` | Notes |
|---|---:|---:|---:|---|
| `ORACLE_donor_hidden` | **48.69%** | **60.00%** | **35.65%** | Shows 1 residual-stream vector can steer both attributes simultaneously |
| `L0_unred_g10_expl` | 9.57% | 45.22% | 1.74% | Exploratory unredacted upper bound |
| **`PRIMARY_L3_g20`** | **4.35%** | **27.82%** | **0.87%** | **`0/7` conjunctive Holm tests passed (all `INCONCLUSIVE`, `n=23<30`); `P27` & `CONJ` fall below Haar floor** |
| `Z_CTRL_name_g20` | 13.04% | 6.96% | 2.61% | Descriptive/untested: higher on `P27` than `P106` at `n = 23` |
| `Z_quant_P27_only` *(via `mp_prim`)* | 5.22% | 13.04% | 0.00% | `n = 20` centroid-covered pairs |
| `Z_quant_P106_only` *(via `mp_prim`)* | 6.09% | 18.26% | 0.87% | `n = 20` centroid-covered pairs |
| `Z_quant_joint` *(via `mp_prim`)* | 6.96% | 19.13% | 2.61% | `n = 20` centroid-covered pairs |
| `Z_NULL_haar_random` | 6.09% | 9.57% | 1.74% | Random-sphere floor (`PRIMARY` `P27` and `CONJ` are below this floor) |

### 4.2 All Four Pre-Registered E7a Marginal Diagnostics (`P1-1` Complete Reporting — Exploratory & Mixed, `n = 13–17`)

| Pre-Registered Marginal Diagnostic (Expected Direction) | `n_pairs` | `PRIMARY` | Partial Null | Diff | 95% CI | `p_two_sided` | Status / Flag |
|---|---:|---:|---:|---:|---:|---:|---|
| `P106_PRIM_vs_PN1_occ_spec` (`PRIM > PN1`, occ specificity) | 13 | 30.77% | 7.69% | `+23.08 pp` | `[+7.69, +38.46]` | `0.0006` | Positive (`5/5` LLMs), **`INCONCLUSIVE` (`n<30`)** |
| **`P27_PRIM_vs_PN1_pos_ctrl` (`PRIM ≈ PN1`, positive ctrl)** | **13** | **7.69%** | **20.00%** | **`-12.31 pp`** | **`[-24.62, -1.54]`** | **`0.0486`** | **Fails in reverse direction (`falcon3_7b`: PN1 `61.54%` vs `PRIMARY` `30.77%`), `INCONCLUSIVE` (`n<30`)** |
| `P27_PRIM_vs_PN2_country_spec` (`PRIM > PN2`, country spec) | 17 | 1.18% | 4.71% | `-3.53 pp` | `[-10.59, 0.00]` | `0.7127` | Fails, **`INCONCLUSIVE` (`n<30`)** |
| `P106_PRIM_vs_PN2_pos_ctrl` (`PRIM ≈ PN2`, positive ctrl) | 17 | 27.06% | 15.29% | `+11.76 pp` | `[-7.06, +28.24]` | `0.2232` | **`INCONCLUSIVE` (`n<30`, wide CI)** |

### 4.3 Exploratory & Mixed Diagnostic Notes (`n = 13–23`, Untested Hypotheses)
- **Pre-Registered Outcome:** `E7a` failed conjunctive multi-attribute steering (`H_E7a_PASS_beyond_Q_joint = False`, `H_E7a_PASS_beyond_single_quant = False`), with `PRIMARY`'s `P27` (`4.35%`) and conjunctive (`0.87%`) scores falling below the `Z_NULL_haar_random` floor (`6.09%` and `1.74%`). The cohort was severely underpowered (`n = 23 < 30`, `val_pairs = 2`, `15` full-null fallbacks, `10` PN1 missing, `6` PN2 missing), flagging every confirmatory and marginal test `INCONCLUSIVE`.
- **Mixed Signals & Untested Hypotheses:**
  1. `PRIMARY`'s per-recipient `P106` occupation scores (`falcon3_7b = 34.8%`, `llama3_8b = 30.4%`, `qwen25_7b = 30.4%`, `gemma2_9b = 26.1%`, `mistral_7b = 17.4%`; pooled `27.82%`) were descriptively above Haar (`9.57%`) and `Z_CTRL_name_g20` (`6.96%`) on `5/5` recipients (untested on the full `n = 23` cohort), and `P106_PRIM_vs_PN1` was positive (`+23.08 pp`, `p = 0.0006`, `n = 13`, `INCONCLUSIVE`).
  2. However, the **`P27_PRIM_vs_PN1_pos_ctrl` diagnostic failed in the reverse direction** (`PN1 = 20.00%` vs. `PRIMARY = 7.69%`, `-12.31 pp`, `p = 0.0486`, with `falcon3_7b` hitting `61.54%` on `PN1` vs. `30.77%` on `PRIMARY`): another same-country person's fail-closed `Z` steered citizenship substantially better than the target donor on those 13 pairs, which argues **against** any simple claim that redaction removed all country signal from `Z`.
  3. One untested hypothesis for the `P27` collapse is severe under-selection of `D*`: because `val_pairs = 2` (effectively unselected), `4/5` recipients (`llama3_8b`, `qwen25_7b`, `gemma2_9b`, `mistral_7b`) picked `D* = 32` (achieving `P27 ∈ [0.0%, 4.3%]`), whereas `falcon3_7b` picked `D* = 128` (achieving `P27 = 17.4%` and `61.5%` on `PN1`). Testing multi-attribute composition properly in a future `E7a-v2` will require a much larger multi-attribute cohort (`n ≥ 100` pairs, `val ≥ 30`) so `D*` selection and all four marginal diagnostics are properly powered.

---

## 5. Saved Artifacts (All Verified Locally; `e7-gpu` Terminated)

- Master Results JSON: [e7_frontier_gpu_results.json](file://experiments/zero_nn_e7_frontier/v1_1_results/e7_frontier_gpu_results.json) (`47 KB`)
- Full Run Log: [e7_full.log](file://experiments/zero_nn_e7_frontier/v1_1_results/e7_full.log) (`84 KB`)
- Per-Recipient Full Decoded Generation Logs (`167–194 KB` each): `v1_1_results/e7_eval_{llama3_8b,qwen25_7b,gemma2_9b,mistral_7b,falcon3_7b}.json`
- Passing Smoke-Test & Step 7 Scoring Audit Logs: `v1_1_results/{e7_smoke.log,smoke_e7_eval_llama3_8b.json,smoke_e7_frontier_gpu_results.json}`
- Locked Pre-Registration (v1.1.1): [PREREGISTRATION_E7.md](file://experiments/zero_nn_e7_frontier/PREREGISTRATION_E7.md)
- Opus Pre-Run Audit & Post-Run Verification: [OPUS_PRERUN_AUDIT_E7_2026-11-27.md](file://experiments/zero_nn_e7_frontier/OPUS_PRERUN_AUDIT_E7_2026-11-27.md), [OPUS_ADVERSARIAL_VERIFICATION_E7_2026-11-27.md](file://experiments/zero_nn_e7_frontier/OPUS_ADVERSARIAL_VERIFICATION_E7_2026-11-27.md)
