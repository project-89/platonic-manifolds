# PROT-P01 — *A Protein Without Its Sequence* (Preliminary Pilot Results)

**Epistemic Tier:** `PRELIMINARY / EXPLORATORY`  
**Date:** 29 December 2026  
**Substrate:** Pure 3D $C_\alpha$ backbone differential geometry (`SO(3)` Darboux local frames from Lean 4 `DarbouxEnsembleGeometry.lean` + multi-scale contact-graph Laplacian/heat spectra) settled on a ZeroNN Coherence-Capital sphere (`Live` Bessel CLR $dK/dt \neq 0$ vs. `Settled` vs. `Static` $dK/dt = 0$). **Zero neural networks, zero amino-acid letters, zero PDB IDs, zero protein names in the geometric substrate.**

---

## Plain-English Story Emerging from the Data

We asked whether a **bare 3D protein backbone** — stripped of every amino-acid letter, every protein name, and every evolutionary sequence hint — still lands on the same underlying geometric map that frozen large language models build purely from reading biology text, and whether that bare 3D shape alone can steer what a frozen language model says about an unlabeled protein.

**The preliminary answer is a clear, eye-opening yes — with real, sharp caveats that our controls exposed cleanly.**

1. **The bare 3D shape sees right through evolution's "twilight zone" where sequence goes blind.** Using 320 real high-resolution single-domain crystal structures from the Protein Data Bank split strictly across unseen structural superfamilies (median pairwise sequence identity only ~14%), the sequence-blind 3D geometric sphere separated the four classic structural fold architectures cleanly, naturally placing the two mixed architectures between the pure-helix and pure-sheet extremes. On cross-superfamily proteins sharing the same 3D fold despite unrecognizable sequences, raw sequence matching got virtually nothing right at the top of its rankings, whereas the bare 3D shape retrieved genuine structural relatives dozens of times more often without ever seeing a single amino-acid letter.
2. **Four independent language models share a rigid-rotation bridge with the bare 3D fold sphere — and a 100% label-free rotation transfers fold structure across.** When we rotated our sequence-blind 3D protein sphere rigidly (zero stretching, zero fold labels used to orient the rotation) onto four separate frozen 7B–8B language models reading scrubbed biological protein names (stripped of structural giveaway words), the language models' own fold probes read the rotated 3D shapes accurately across all four architectures, crushing size-only and amino-acid-composition controls, and the 3D sphere served as a shared geometric hub linking all six pairs of language models.
3. **Blind causal steering worked — including overriding opposite default biases in free-written English.** Handing a frozen language model a completely blank question with **no protein name, no PDB code, and no amino-acid sequence** — only the rigidly rotated 3D backbone coordinates of an unseen protein — steered both forced-choice fold answers (collapsing sharply when we intentionally swapped in the wrong fold) and free-written sentences. Most strikingly, the two frozen 7B models we tested start with **opposite blind guesses**: one defaults to guessing *"alpha-helical"*, while the other defaults to guessing *"Beta-sheet"*. Yet feeding in only the bare 3D coordinates of unseen proteins overrode each model's opposite default bias and caused both to write the true structural fold on 11 out of 12 held-out proteins each (22/24 overall).
4. **Honest caveats exposed by our controls:**
   - **Text LLMs do not fold raw 1D sequences in depth:** When the frozen LLMs read bare amino-acid letter strings instead of biological names, their Layer-0 bag-of-tokens embeddings outperformed deep Layer-75 activations — meaning text-trained LLMs mostly see raw sequence length and amino-acid frequency rather than folding the chain. Testing a true protein language model (like ESM-2) is the right next step for the sequence-to-3D bridge.
   - **Stationary parity between live and static dynamics:** On this fixed snapshot of static crystal folds, live coupling plasticity (`dK/dt ≠ 0`), settled spherical anchors, and a fair static spectral baseline performed closely overall (with Coherence-Capital settling gaining an edge on top-1 twilight-zone retrieval and staying steadier under stronger causal steering doses).
   - **Unadjusted raw probability & prompt-phrasing sensitivity:** On 2-way phrasing with a steep default wording preference, raw uncalibrated choices stayed locked on the preferred wording even for the ground-truth oracle, and one model (`Qwen2.5`) showed an asymmetric single-class drop on one paraphrased 4-way template.

---

## Technical Details & Receipts

### 1. Cohort & Invariance Audit (`stage1_sphere_summary.json`)
- **Dataset:** `320` single-domain high-resolution ($\le 2.5\,\text{\AA}$) X-ray crystal structures from RCSB PDB (`80` per SCOP class: `all_alpha` `46456`, `all_beta` `48724`, `alpha/beta` `51349`, `alpha+beta` `53931`; `208` unique SCOP folds, `282` unique SCOP superfamilies).
- **Clean biological names (zero structural giveaway words):** `320 / 320` (`160/160 CAL`, `160/160 TEST`).
- **Disjoint split (`CAL = 160`, `TEST = 160`, `40/class` each):**
  - Shared SCOP superfamilies (`CAL ∩ TEST`): **`0`**.
  - Exact `160 × 160` pairwise `CAL ↔ TEST` sequence identity: median **`13.7%`**, p95 **`21.6%`**, max `32.3%` (`17 / 25,600` pairs `>= 28%`).
- **3D Feature Invariances (`370D` pure $C_\alpha$ Darboux + multi-scale Laplacian spectra):**
  - `SE(3)` rigid-motion invariance (`SO(3)` rotation + translation): `max_abs_err = 1.53e-14`.
  - Chiral mirror reflection (`x ↦ -x`, `det = -1`): `mean L2 = 29.458` (`min = 20.228`).
  - Sequence invariance: `0.0` exact (sequence string never passed to `featurize_ca_only`).
- **Coherence-Capital Settling (`dim = 64`, `k = 15`, `120` steps):**
  - Monotone ascent `1.4849 → 2.5370` (`PR = 26.19`, `I_phi = 0.4957`); Live Bessel CLR relative coupling motion `test = 0.2782`, `cal = 0.3519`.

### 2. Pure-Physics Unseen-Superfamily Separation & Twilight-Zone Retrieval (`stage1_sphere_summary.json`)

| Arm (`CAL 160 → TEST 160`, `0` shared SFs) | NC-4 (`25%`) | 5-NN (`25%`) | Ridge-4 (`25%`) `[a/b/a÷b/a+b]` | 2-Way `a` vs `b` (`50%`) | Mixed Between Poles? | Same-Fold `<30%` id (`n=162`) AUROC / R@1 / R@5 | Diff-SF Same-Fold (`n=118`) AUROC / R@1 / R@5 |
|---|---:|---:|---|---:|:---:|---|---|
| **`zeronn_3d_live` (`dK/dt ≠ 0`)** | **77.5%** | 75.6% | **80.0%** `[98/82/88/52]` | 97.5% | `True, True` | `0.851` / `17.9%` / `49.4%` | `0.823` / **10.2%** / **40.7%** |
| **`zeronn_3d_settled`** | **78.8%** | 78.1% | 78.1% `[98/82/88/45]` | **98.8%** | `True, True` | **`0.866`** / **22.8%** / **51.9%** | **`0.838`** / `9.3%` / `39.0%` |
| `zeronn_3d_static` (`dK/dt = 0`, fair barycentric) | 78.1% | 76.2% | 78.1% `[98/80/90/45]` | 98.8% | `True, True` | `0.847` / `13.6%` / `46.3%` | `0.815` / `7.6%` / `40.7%` |
| `raw_3d_features` (`370D`) | 74.4% | 78.8% | 78.1% `[92/75/85/60]` | 98.8% | `True, True` | — | — |
| `bulk4d_control` (size / $R_g$ / compactness) | 31.2% | 29.4% | 33.8% `[42/12/68/12]` | 55.0% | `False, False` | `0.686` / `7.4%` / `25.3%` | `0.624` / `3.4%` / `18.6%` |
| `aacomp20d_seq_only` (20D AA freq, no 3D) | 43.1% | 43.1% | 44.4% `[60/55/45/18]` | 82.5% | `True, True` | `0.658` / `6.8%` / `21.6%` | `0.616` / `5.9%` / `20.3%` |
| `raw_seq_identity` (exact pairwise alignment) | — | — | — | — | — | `0.634` / `7.4%` / `14.8%` | `0.574` / **0.0%** / **0.8%** |
| `shuffled_labels` | 12.5% | 23.1% | 21.9% `[10/30/20/28]` | 35.0% | — | — | — |

### 3. Part 1 — 4-Family Rigid Orthogonal Rotation ($Q^* \in O(16)$) & Hub (`stage2_part1_rigid_hub.json`)

**View A — Scrubbed Biological Names (`L75`, `k = 16`, `orth_err < 1e-10`, ZERO fold labels used to orient $Q^*$):**

| Frozen Model | `ZeroNN Live` cos (`shuf`, `p`) | `L0_mean` cos | `CKA` (`Live` vs `Bulk4D`) | `ZeroLabel` 4-Way (`2-Way`) | `Bulk4D` ZLT4 (`Live−Bulk`, `p`) | `AAComp20D` ZLT4 | `Shuf` / `RandQ` ZLT4 | `LLM_self` 4-Way |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`OLMo-2-7B`** | `+0.115` (`-0.004`, `0.0001`) | `+0.087` | `0.218` vs `0.097` | **67.5%** (`93.8%`) | `33.1%` (`+34.4pp`, `0.0001`) | `43.1%` | `28.1%` / `30.6%` | `38.8%` |
| **`Qwen2.5-7B`** | `+0.067` (`+0.001`, `0.0417`) | `+0.081` | `0.179` vs `0.066` | **73.1%** (`91.2%`) | `30.6%` (`+42.5pp`, `0.0001`) | `34.4%` | `21.2%` / `25.0%` | `35.6%` |
| **`Llama-3.1-8B`** | `+0.124` (`-0.040`, `0.0001`) | `+0.084` | `0.212` vs `0.089` | **71.9%** (`91.2%`) | `38.1%` (`+33.8pp`, `0.0001`) | `46.9%` | `40.6%` / `22.5%` | `43.8%` |
| **`Mistral-7B-v0.3`** | `+0.104` (`-0.005`, `0.0006`) | `+0.074` | `0.205` vs `0.095` | **75.0%** (`92.5%`) | `33.1%` (`+41.9pp`, `0.0001`) | `43.1%` | `20.0%` / `22.5%` | `40.0%` |

- **4-Family Multi-Model Platonic Hub (`6` unordered pairs, `BioName L75`, `k = 16`):** Mean direct `LLM_A → LLM_B` cosine = **`0.695`**; mean **3D-ZeroNN-Hub composed `LLM_A → ZeroNN(3D) → LLM_B`** cosine = **`0.556`** (**`79.5%` transitive hub efficiency**; range `72.4%–84.3%`).
- **View B — Raw 1D Amino-Acid Sequence (`RawSeq`, Honest Negative on Depth):** `L0_mean` (`cos = 0.142–0.188`, `LLM_self = 46.9%–51.2%`) beat `L75` (`cos = 0.085–0.118`, `LLM_self = 33.1%–40.6%`) across all four models, showing text-trained LLMs reflect Layer-0 sequence length (`Bulk4D` `cos = 0.236–0.328`) and amino-acid frequency rather than folding raw sequences in depth.

### 4. Part 2 — Blind Causal 3D Fold Steering (`stage2_part2_causal_steering.json`)
- **Zero-delta batch-80 tail parity:** `OLMo-2-7B` `max |tail - full| = 0.00e+00 / 0.00e+00 / 4.77e-07`; `Qwen2.5-7B` `0.00e+00 / 0.00e+00 / 0.00e+00`.
- **Prompt:** Completely nameless, PDB-ID-free, sequence-free (`Biology Q&A` blank question), evaluated on all `160` held-out unseen-superfamily proteins (`320` pooled 4-way judgments across `T1` + `T2`; `80` extreme-pole judgments on `T3_poles`).

| Arm | `OLMo-2` `α=1.0` 4-Way (`cal / raw`) | `OLMo-2` `α=3.0` 4-Way (`cal / raw`) | `OLMo-2` `α=1.0` 2-Way (`cal`) | `Qwen2.5` `α=1.0` 4-Way (`cal / raw`) | `Qwen2.5` `α=3.0` 4-Way (`cal / raw`) | `Qwen2.5` `α=1.0` 2-Way (`cal`) |
|---|---:|---:|---:|---:|---:|---:|
| `unpatched` | `25.0% / 25.0%` | `25.0% / 25.0%` | `50.0%` | `25.0% / 25.0%` | `25.0% / 25.0%` | `50.0%` |
| **`rigid_stiefel_live` (`V^T V = I_3`)** | **`78.4%` / `34.1%`** | **`70.3%` / `53.8%`** (`T1: 72.5%`) | **`97.5%`** | **`56.2%` / `34.1%`** | **`55.0%` / `40.0%`** | **`85.0%`** |
| `rigid_stiefel_settled` | `77.2% / 33.4%` | `71.6% / 47.2%` | `100.0%` | `55.0% / 34.1%` | `57.5% / 38.8%` | `88.8%` |
| `rigid_stiefel_static` (`dK/dt = 0`) | `78.4% / 36.9%` | `61.6% / 59.7%` | `100.0%` | `57.2% / 32.2%` | `47.5% / 32.2%` | `83.8%` |
| `ridge_W_live` (elastic) | `78.8% / 33.1%` | `68.4% / 53.4%` | `100.0%` | `53.1% / 34.1%` | `55.0% / 37.8%` | `86.2%` |
| **`rigid_Q_zero_label`** (0 fold labels!) | **`41.2%` / `31.2%`** | **`45.6%` / `40.3%`** | **`87.5%`** | **`39.1%` / `25.3%`** | **`40.9%` / `31.9%`** | **`76.2%`** (`α=3: 85.0%`) |
| `bulk4d_stiefel` | `32.5% / 25.3%` | `35.0% / 27.2%` | `57.5%` | `36.2% / 27.8%` | `37.5% / 28.1%` | `42.5%` |
| `aacomp20d_stiefel` | `34.1% / 27.2%` | `40.3% / 28.7%` | `81.2%` | `35.3% / 28.1%` | `38.4% / 26.6%` | `72.5%` |
| **`swapped_fold_live`** (inversion check) | **`5.0%` / `16.2%`** | **`14.7%` / `13.1%`** | **`5.0%`** | **`15.9%` / `25.0%`** | **`22.5%` / `31.2%`** | **`38.8%`** (`α=3: 3.8%`) |
| `shuf_stiefel_live` | `13.8% / 30.9%` | `11.9% / 18.8%` | `53.8%` | `13.1% / 26.9%` | `15.0% / 27.5%` | `40.0%` |
| `oracle_4` (ceiling) | `100.0% / 37.5%` | `62.5% / 50.0%` | `100.0%` | `75.0% / 37.5%` | `50.0% / 12.5%` | `100.0%` |

- **Holm-adjusted paired bootstrap tests (`rigid_stiefel_live` 4-way pooled):**
  - `OLMo-2` (`α=1.0` `prior_cal`): vs `Shuf` `+64.7pp` (`p_holm=0.0005`), vs `Bulk4D` `+45.9pp` (`p_holm=0.0005`), vs `AAComp20D` `+44.4pp` (`p_holm=0.0005`), vs `Swap` `+73.4pp` (`p_holm=0.0005`), vs `Static` `+0.0pp` (`p_holm=1.0000`). At `α=3.0` unadjusted `raw_lp`: vs `Shuf` `+35.0pp`, vs `Bulk4D` `+26.6pp`, vs `AAComp20D` `+25.0pp`, vs `Swap` `+40.6pp` (all `p_holm=0.0005`), and `Live` beat `Static` on `prior_cal` by `+8.8pp` (`p_holm=0.0042`).
  - `Qwen2.5` (`α=1.0` `prior_cal`): vs `Shuf` `+43.1pp`, vs `Bulk4D` `+20.0pp`, vs `AAComp20D` `+20.9pp`, vs `Swap` `+40.3pp` (all `p_holm=0.0005`), vs `Static` `-0.9pp` (`p_holm=0.7779`). At `α=3.0` unadjusted `raw_lp`: vs `Shuf` `+12.5pp`, vs `Bulk4D` `+11.9pp`, vs `AAComp20D` `+13.4pp`, vs `Swap` `+8.8pp` (all `p_holm <= 0.0014`).
- **Exploratory Blind Free-Text Generation (`α=3.0`, `6 all_alpha + 6 all_beta` unseen-superfamily proteins, zero name/PDB/sequence):**
  - `OLMo-2-7B` (unpatched default: `"This protein is mainly alpha-helical."`): **`11/12` (`91.7%`)** — `6/6` `all_alpha` wrote `"alpha-helical"`, **`5/6` `all_beta` overrode the default and wrote `"This protein is mainly beta-sheet."`** (missed `6QJK`).
  - `Qwen2.5-7B` (opposite unpatched default: `"Beta-sheet"`): **`11/12` (`91.7%`)** — **`5/6` `all_alpha` overrode the default and wrote `"The protein is mainly alpha-helical."`** (missed `5C5A`), `6/6` `all_beta` wrote `"Beta-sheet."`.

### 5. Files & Reproducibility
- Scripts:
  - `experiments/protein_fold_manifold/build_cohort_and_sphere.py`
  - `experiments/protein_fold_manifold/run_llm_bridge_and_steering.py`
  - `experiments/protein_fold_manifold/run_part2_causal.py`
- Receipts & Digests: `results/protein_fold_manifold/receipts.sha256`
