# Findings & Run Ledger: Section 6 Resolution Scaling, Confound Audit, and Paired CI Analysis

- **Date:** 2026-12-10
- **Epistemic Status:** **Exploratory Follow-Up** (not pre-registered prior to Section 5 `E6 v4`; every script, receipt, unfavorable contrast, and negative control is pinned below and cross-checked by `papers/the_platonic_manifold/reproduce.py`).
- **Companion Paper:** `papers/the_platonic_manifold/main.tex` (v1.1.0, Section 6)

---

## 1. Pinned Artifacts & SHA-256 Provenance

| Artifact | Script | SHA-256 (12-char) | Scope |
|---|---|---|---|
| `results/results_zero_nn_scaling_laws_300m.json` | `experiments/exp_zero_nn_scaling_laws.py` | `7bd8c8537190` | Strictly nested `1M -> 300M` (2:1 Non-Wiki / WT-103) × `D ∈ {32..1024}` static alignment (Spectral SVD `p=1/2`, Hard-Whitening `p=0`, Zero-SVD Coherence Capital `CC_dirJW`) |
| `results/results_table5_paired_ci_audit.json` | `experiments/exp_table5_paired_ci_audit.py` | `ff6db8c50bdf` | Per-item ranks, entity-clustered bootstrap SE & 95% CIs (`B=5,000`), exact McNemar p-values, 5-seed SVD & split audits, piecewise log-log error slopes, + `1B` multi-domain comparison |
| `results/results_nonwiki_200m_confound_audit.json` | `experiments/exp_nonwiki_confound_audit.py` | `3a23850e0327` | Strictly `0%`-Wikipedia `199.4M` ablation, WT-103 subject overlap audit, Raw/Log1p Count SVD baselines, protocol-matched `d_proj=192` check vs. 335M `BGE/E5`, Zero-LLM Ridge leak meter, energy exponent fit |
| `results/results_zero_nn_scaling_steering_5llm.json` | `experiments/eval_zero_nn_scaling_steering_gpu.py` (via `run_step4_colab_gpu.sh`) | `d98b95690115` | Live 5-LLM causal steering across `437` unanimous fresh pairs (`2,185` interventions/arm, `49` arms, `B=10,000` pair bootstrap, 16-way Holm & 11-way Null(c) Holm) on NVIDIA L4 (`CUDA` hook-verified `id_diff = 0.00e+00`) |
| `atlases/atlas_v2_1b_multidomain/benchmark_receipt.json` | `experiments/build_platonic_atlas_v2.py` + `eval_atlas_v2_benchmark.py` | (tracked in `manifest.json`) | `1,000,051,935`-token six-pillar multi-domain atlas (`z_spec_d512/768`, `z_cc_d512`, `100K`-episode `FoldCore` vault) |
| `results/results_model_size_ladder_gpu.json` | `experiments/eval_model_size_ladder_gpu.py` (via `run_model_size_ladder_colab.sh`) | `9c5bb8b48b27` | 10-model neural parameter-size ladder (`Pythia 70M -> 6.9B` + `Qwen2.5 0.5B -> 7B`, locked `d_proj = 192`, `ell = floor(0.25 L)`) against fixed Zero-NN (`300M`, `200M 0%-Wiki`, `1B`, `1B CC`) and neural anchors + live `Qwen2.5` causal steering (`n = 274` / `432` unanimous pairs) on NVIDIA L4 (`2,090s`) |
| `results/results_mode_l2_clifford_clr_denoising.json` | `experiments/exp_mode_l2_clifford_clr_denoising.py` | `6308ad918e4f` | **Negative result (static global PPMI):** Wilson-staple `CliffordCLR` denoising underperformed `STATIC_BASE` across all static retrieval metrics (including vs. shuffled negative control); Wave 30 Inverse-Entropy PoE won `20/20` docs on Val PPL (`p = 1.9e-6`) |

---

## 2. Empirical Scaling Shape (Front-Loaded Concave Curve, Not a Single-Slope Power Law)

All retrieval scores are evaluated **strictly among held-out items only**:
- `GPT-2 wte`: `2,000` held-out frequent words locked at `T = 1M` (`8,000` train anchors, `d_proj = min(D, 768)`).
- Pretrained embedders (`OpenAI-3-large`, `Gemini-001`, `BGE-large`, `E5-large`): `600` held-out sentences from disjoint `corpus.jsonl` (`1,400` train anchors, `d_proj = min(D, 512)`).
- Five frozen 7B–9B LLMs (`Llama-3.1-8B L7`, `Falcon3-7B L6`, `Gemma-2-9B L12`, `Mistral-7B L9`, `Qwen2.5-7B L8`): `388` held-out `E6 v4` entities (`900` train anchors, `1,940` total observations, `d_proj = 256` in Table 5 and `d_proj = 192` in Table 6).

### 2.1 Per-Scale Summary With Entity-Clustered SEs (`results_table5_paired_ci_audit.json`)

| Corpus Scale | `GPT-2` `D=768` T1 / T10 | `OAI-3` `D=512` T1 / T10 | `5-LLM Unred` `D=1024` T1 / T10 | `5-LLM Blind` `D=1024` T1 / T10 | `5-LLM Unred` `D=768` T1 / T10 | `5-LLM Blind` `D=768` T1 / T10 |
|---|---:|---:|---:|---:|---:|---:|
| `1M` | `40.95±1.10 / 70.80±1.02` | `79.33 / 97.17` | `34.33±1.82 / 77.68±1.62` | `20.82±1.51 / 60.72±1.98` | `32.01±1.81 / 76.70±1.63` | `20.46±1.47 / 59.59±1.96` |
| `5M` | `71.85±1.01 / 92.85±0.58` | `90.33 / 100.00` | `36.24±1.84 / 80.93±1.53` | `23.51±1.55 / 66.91±1.86` | `35.57±1.83 / 79.95±1.53` | `22.06±1.53 / 65.31±1.85` |
| `20M` | `87.25±0.75 / 98.40±0.28` | `93.83 / 100.00` | `37.73±1.89 / 82.73±1.45` | `24.90±1.62 / 66.86±1.89` | `36.65±1.84 / 80.88±1.51` | `23.20±1.55 / 65.52±1.87` |
| `50M` | `90.80±0.65 / 99.25±0.19` | `95.33 / 99.83` | `38.04±1.86 / 82.37±1.48` | `24.85±1.60 / 67.11±1.91` | `37.84±1.84 / 82.01±1.48` | `24.48±1.60 / 66.70±1.88` |
| `100M` | `91.80±0.61 / 99.35±0.18` | `96.67 / 100.00` | `38.25±1.87 / 82.53±1.45` | `26.34±1.69 / 67.73±1.91` | `38.40±1.86 / 82.22±1.50` | `25.41±1.65 / 67.01±1.91` |
| `300M` | `92.75±0.58 / 99.65±0.13` | `95.17 / 100.00` | `40.62±1.86 / 83.04±1.43` | `25.72±1.68 / 67.68±1.87` | `38.97±1.84 / 83.20±1.40` | `25.10±1.65 / 66.80±1.88` |
| `200M 0%-Wiki` | `93.20±0.56 / 99.55±0.15` | `94.83 / 100.00` | `39.23±1.88 / 82.73±1.44` | `25.62±1.66 / 66.08±1.95` | `38.92±1.86 / 81.86±1.44` | `25.05±1.67 / 65.52±1.92` |
| `1B Multi-Dom` | `93.45±0.55 / 99.45±0.17` | `96.50 / 100.00` | — | — | `40.57±1.91 / 83.09±1.44` | `26.96±1.69 / 66.24±1.91` |

### 2.2 Paired Cluster-Bootstrap Contrasts (`B = 5,000`, Clustering Over the `388` Entities for 5-LLM)

| Contrast | Metric | Start -> End | Diff (pp) | 95% CI (pp) | `p_boot` |
|---|---|---:|---:|---:|---:|
| `300M vs 1M` | `GPT-2` `D=768` T1 / T10 | `40.95 -> 92.75` / `70.80 -> 99.65` | `+51.80` / `+28.85` | `[+49.50, +54.10]` / `[+26.85, +30.80]` | `0.0004` / `0.0004` |
| `300M vs 1M` | `OAI-3` `D=512` T1 | `79.33 -> 95.17` | `+15.83` | `[+12.33, +19.17]` | `0.0004` |
| `300M vs 1M` | `5-LLM Unred` `D=1024` T1 / T10 | `34.33 -> 40.62` / `77.68 -> 83.04` | `+6.29` / `+5.36` | `[+3.56, +9.12]` / `[+2.99, +7.73]` | `0.0004` / `0.0004` |
| `300M vs 1M` | `5-LLM Blind` `D=1024` T1 / T10 | `20.82 -> 25.72` / `60.72 -> 67.68` | `+4.90` / `+6.96` | `[+2.32, +7.58]` / `[+4.02, +9.85]` | `0.0012` / `0.0004` |
| `300M vs 20M` | `GPT-2` `D=768` T1 / T10 | `87.25 -> 92.75` / `98.40 -> 99.65` | `+5.50` / `+1.25` | `[+4.20, +6.85]` / `[+0.70, +1.80]` | `0.0004` / `0.0004` |
| `300M vs 20M` | `5-LLM Unred` `D=1024` T1 / T10 | `37.73 -> 40.62` / `82.73 -> 83.04` | `+2.89` / `+0.31` | `[+1.08, +4.74]` / `[-1.08, +1.70]` | `0.0028` / `0.6927` (ns) |
| `300M vs 20M` | `5-LLM Blind` `D=1024` T1 / T10 | `24.90 -> 25.72` / `66.86 -> 67.68` | `+0.82` / `+0.82` | `[-1.19, +2.78]` / `[-1.08, +2.73]` | `0.4319` / `0.4159` (ns) |
| `1B vs 300M` | `5-LLM Unred` `D=768` T1 | `38.97 -> 40.57` | `+1.60` | `[-0.05, +3.20]` | `0.0612` |
| `1B vs 300M` | `5-LLM Blind` `D=768` T1 | `25.10 -> 26.96` | `+1.86` | `[+0.41, +3.35]` | `0.0200` |

### 2.3 Piecewise Log-Log Error Slopes & 5-Seed Variance

- **`GPT-2` Top-1 log-log error slope (`d log(1 - acc) / d log T`):**
  - `1M -> 5M`: `-0.460`
  - `5M -> 20M`: `-0.571`
  - `20M -> 50M`: `-0.356`
  - `50M -> 100M`: `-0.166`
  - `100M -> 300M`: `-0.112`
  - Clearly concave and front-loaded (NOT a single-slope power law).
- **5-seed SVD stability (`{42, 101, 202, 303, 404}` at `300M`):** `GPT-2 T1` std = `0.251 pp` (`T10` `0.076 pp`); `5-LLM Unred D=1024 T1` std = `0.530 pp` (`T10` `0.182 pp`); `5-LLM Blind D=1024 T1` std = `0.380 pp` (`T10` `0.265 pp`).
- **5-seed train/test split stability at `300M`:** `GPT-2 T1` std = `0.44 pp`; `OAI T10` = `100.00% ± 0.00%` (`600/600` across all 5 splits); `5-LLM Unred T1` std = `0.90 pp` (`T10` `1.85 pp`); `5-LLM Blind T1` std = `0.78 pp` (`T10` `1.78 pp`).

---

## 3. Strictly `0%`-Wikipedia Confound Audit (`results_nonwiki_200m_confound_audit.json`)

1. **WT-103 overlap:** Only `43/1,775` (`2.42%`) fresh CounterFact entities (`15/388 = 3.87%` legacy test) match any WT-103 article title; `66.03%` never appear once in WT-103; subject-to-object lexical overlap is `0.00%`.
2. **`0%`-Wikipedia parity at matched `T = 199.4M` (`D = 1024`):** `GPT-2` `99.45%` (`D=768`: `99.55%`) vs. `99.60%` Mixed; `OpenAI-3-large` `100.00%` vs. `100.00%`; `5-LLM Unred` `39.23 / 82.73%` vs. `40.21 / 82.58%`; `5-LLM Blind` `25.62 / 66.08%` vs. `25.83 / 67.06%`; `SubjOnly` `25.31 / 64.07%` vs. `26.60 / 65.57%`.
3. **Count-SVD baselines (`D=256`, `0%`-Wiki):** Raw-Count SVD `51.18%` / `37.16%`; `log(1+C)` SVD `66.29%` / `53.56%`; Zero-SVD `CC_dirJW` `72.63%` / `60.77%`; Shifted-PPMI SVD `76.13%` / `60.98%`.
4. **Protocol-matched `d_proj = 192` vs. 335M neural embedders (`BGE-large` `35.5/78.6`, `E5-large` `37.0/80.4`):** `300M Mixed D=768` = `37.47 / 82.01%`; `199.4M 0%-Wiki D=768` = `37.37 / 81.44%`.
5. **Zero-LLM Ridge leak meter (`fresh_1775`):** Exact tie between `300M Mixed` and `199.4M 0%-Wiki` (`30.70%` vs. `30.70%` unredacted `D=768`; `22.59%` vs. `22.59%` blindfolded `D=256`; `20.79%` vs. `20.45%` `SubjOnly`).
6. **Singular-value energy decay (`199.4M` Non-Wiki, `k = 8..512`):** `alpha_E = 0.5983` (`0.60`, `R^2 = 0.9809`; sample `300M` `0.7067`), confirming the model-reality gap relative to Lean Module 22's stylized `1/k^2` inverse-square envelope.

---

## 4. Live 5-LLM Causal Steering Scaling (`results_zero_nn_scaling_steering_5llm.json`)

- **Runtime & Hook Verification:** Executed on NVIDIA L4 (`23.7 GB` VRAM, `transformers 5.24.1`, `torch 2.14.1+cu130`); `465` unanimous 5/5 recalled fresh entities -> `437` deranged swap pairs (`383` with same-object peers, `2,185` live causal interventions/arm). All 5 models passed 3-part runtime hook verification (`id_diff = 0.00e+00`, `next_layer_readback_diff = 0.00e+00`).
- **Dominant Lever (`D: 32 -> 768` at `300M`):** Unredacted steering climbs `+25.08 pp` (`20.69% -> 45.77%`, `79.8%` of `57.39%` `ORACLE_donor_hidden` self-swap reference; `ORACLE_object_centroid` = `60.37%`); blindfolded steering climbs `+15.42 pp` (`12.91% -> 28.33%`, saturating past `D=512`: `28.28%`).
- **Front-Loaded Corpus Lift (`T: 1M -> 300M` at `D=256`):** Spectral unredacted `32.22% -> 38.22%` (`+6.00 pp`, CI `[+3.75, +8.24]`, `p_h16 < 0.0032`); blindfolded `14.55% -> 24.85%` (`+10.30 pp`, CI `[+7.64, +13.00]`, `p_h16 < 0.0032`); Zero-SVD `CC_dirJW` tracks closely (`38.63%` unredacted, `25.03%` blindfolded, `43.53%` at `D=512`).
- **Honest Unfavorable / Null Contrasts:**
  - `spec_300M_D256_unred` (`38.22%`) trails curated `REF_E6v4_L0_unred_g10` (`48.56%`) by `-10.34 pp` (`p_h16 < 0.0032`); blindfolded `spec_300M_D256_red` (`24.85%`) ties `REF_E6v4_L3_blind_g20` (`24.30%`, `p = 0.72`).
  - Exploratory fusion `FUSED_300M_plus_E6v4_unred` reaches `51.58%` (`89.9%` of self-swap, `+3.02 pp` vs. `REF_L0`, `p_h16 < 0.0032`).
  - `CTRL_HardWhite_300M` (unweighted truncated SVD `p=0.0`) ties/edges out `p=0.5` (`38.85%` vs. `38.22%`, `p_h16 = 0.799`; `44.58%` vs. `43.71%`, `p_h16 = 0.409`).
  - Continuous `300M` coordinates beat pre-Procrustes k-means quantization (`+7.14 pp` unredacted `p_h16 < 0.0032`; `+5.81 pp` blindfolded `p_h16 = 0.0064`), but **none of the 11 Null(c) same-object different-entity peer contrasts survive 11-way Holm correction** (best: `spec_300M_D512_unred` `+3.76 pp`, raw `p = 0.0258`, `p_h11 = 0.284`; `FUSED_unred` `+3.29 pp`, raw `p = 0.0426`, `p_h11 = 0.426`).

---

## 5. Completed GPU Neural Model-Size Ladder (`results_model_size_ladder_gpu.json`, `sha256:9c5bb8b48b27`)

Executed on NVIDIA L4 (`23.7 GB` VRAM, `2,089.8 s`, locked `d_proj = 192` across all 10 models, strictly pre-specified `ell = floor(0.25 * n_layers)`):

### 5.1 Static Alignment (`E6 v4` `388` Held-Out Entities & `S2K` `600` Scientific Sentences, Locked `d_proj = 192`)

| Model (`ell/L`, `d`) | `E6` `1B` U (T1/T10) | `E6` `0%`-Wiki (T1/T10) | `E6` `1B` Blind (T1/T10) | `E6` `1B` CC (T10) | `E6` Cross-Fam NN (T1/T10) | `S2K` Last-Tok (`1B` / `OAI` T10) | `S2K` Mean-Pool (`1B` / `OAI` T10) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Pythia-70M` (`1/6`, `512`) | `13.1 / 44.6` | `12.6 / 43.8` | `6.4 / 28.1` | `43.0` | `30.9 / 66.5` | `72.5 / 74.2` | `99.7 / 100.0` |
| `Pythia-160M` (`3/12`, `768`) | `14.4 / 49.0` | `14.9 / 49.0` | `6.7 / 32.0` | `47.7` | `51.8 / 85.3` | `67.3 / 69.8` | `91.5 / 95.0` |
| `Pythia-410M` (`6/24`, `1024`) | `20.4 / 57.5` | `17.5 / 55.9` | `8.8 / 39.7` | `55.9` | `62.6 / 91.2` | `97.0 / 99.2` | `90.5 / 95.8` |
| `Pythia-1B` (`4/16`, `2048`) | `21.4 / 60.0` | `21.1 / 60.6` | `10.6 / 41.5` | `59.0` | `56.2 / 82.2` | `97.8 / 100.0` | `86.3 / 94.8` |
| `Pythia-2.8B` (`8/32`, `2560`) | `32.0 / 73.5` | `29.9 / 70.1` | `17.0 / 55.1` | `70.1` | `54.9 / 90.2` | `55.8 / 62.5` | `88.3 / 95.5` |
| **`Pythia-6.9B`** (`8/32`, `4096`) | **`31.2 / 71.1`** | **`30.1 / 70.6`** | **`18.6 / 53.9`** | **`68.6`** | **`61.6 / 87.6`** | **`95.8 / 99.8`** | `90.5 / 97.0` |
| `Qwen2.5-0.5B` (`6/24`, `896`) | `27.8 / 74.0` | `26.0 / 71.4` | `15.5 / 50.8` | `68.3` | `86.3 / 99.2` | `85.7 / 95.8` | `71.8 / 82.2` |
| `Qwen2.5-1.5B` (`7/28`, `1536`) | `32.0 / 73.2` | `30.4 / 74.5` | `16.8 / 55.7` | `72.7` | `87.1 / 99.5` | `90.0 / 97.8` | `55.7 / 68.2` |
| `Qwen2.5-3B` (`9/36`, `2048`) | `25.8 / 69.8` | `24.7 / 69.3` | `13.9 / 50.5` | `65.7` | `91.0 / 100.0` | `92.5 / 98.2` | `79.2 / 86.7` |
| **`Qwen2.5-7B`** (`7/28`, `3584`) | `28.9 / 70.9` | `27.3 / 69.1` | `16.5 / 53.4` | `67.8` | `83.8 / 99.5` | `89.7 / 99.2` | `55.2 / 65.7` |

- **Pythia `6.9B vs 70M` paired `E6` contrasts (`n = 388`):** `0%`-Wiki `+17.53/+26.80 pp` (`ρ = 1.000`, `p = 2.87e-21`); `1B` Unred `+18.04/+26.55 pp` (`p = 5.09e-21`); `1B` Blindfolded `+12.11/+25.77 pp` (`ρ_T1 = 1.000`, `p = 2.85e-20`); `1B` Zero-SVD CC `+14.43/+25.52 pp` (`p = 5.72e-19`); Cross-Family `Qwen2.5-7B` `+30.67/+21.13 pp` (`p = 1.07e-14`).
- **Qwen2.5 `7B vs 0.5B` paired `E6` contrasts:** Statistically flat (`p >= 0.22`) — `18T`-pretrained `0.5B` is already plateau-saturated at `71–74%`.
- **`S2K` Pooling-Protocol Reversal:** Naive uniform mean-pooling drops with depth against both Zero-NN (`-9.17 pp` T10 in Pythia; `-16.67 pp` in Qwen) and `OpenAI` (`-3.00 pp` / `-16.50 pp`), whereas causal **last-token** pooling rises strongly (`Pythia 70M -> 6.9B`: `72.5% -> 95.8%` Zero-NN `1B`, `74.2% -> 99.8%` `OpenAI`, with one isolated `2.8B L8` sink outlier).

### 5.2 Live `Qwen2.5` Causal Steering Ladder (`n = 274` Unanimous 4-Size Pairs, Locked `d_proj = 192`)

| Recipient | `ORACLE` Self-Swap | `ORACLE` Obj-Centroid | `ZeroNN 1B` Unred | `ZeroNN 0%`-Wiki `200M` | `ZeroNN 1B` Blindfolded | `ZeroNN 1B` CC (`0`-SVD) | `E6 v4` `L3` Blind | `Haar` Null |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Qwen2.5-0.5B` (`L6`) | `36.13%` | `68.25%` | `41.61%` (`115%`) | `38.32%` (`p=7.1e-29`) | **`18.25%`** (`p=1.3e-10`) | `39.78%` | `14.60%` | `2.55%` |
| `Qwen2.5-1.5B` (`L7`) | `36.86%` | `65.69%` | `48.91%` (`133%`) | `45.26%` (`p=3.8e-37`) | **`23.36%`** (`p=4.1e-12`) | `47.08%` | `20.07%` | `1.82%` |
| `Qwen2.5-3B` (`L9`) | `42.70%` | `66.42%` | `49.27%` (`115%`) | `44.89%` (`p=3.0e-36`) | **`24.45%`** (`p=2.7e-17`) | `46.35%` | `24.09%` | `2.55%` |
| **`Qwen2.5-7B`** (`L7`) | **`44.89%`** | `54.38%` | **`44.89%`** (`100%`) | **`42.70%`** (`p=2.4e-35`) | **`27.37%`** (`p=4.2e-18`) | `43.07%` | `18.98%` | `1.82%` |

- **Paired `7B vs 0.5B` (`n = 274`):** `ORACLE_donor_hidden` `+8.76 pp` (`p = 0.0138`); `ZeroNN_1B_D768_red` **`+9.12 pp`** (CI `[+4.74, +13.87]`, `p = 2.47e-4`); `ZeroNN_300M_D768_red` **`+6.57 pp`** (`p = 0.0039`); `ORACLE_object_centroid` **`-13.87 pp`** (`p = 1.32e-4`).
- **Paired `7B vs 1.5B` on `unanimous_ge1p5` (`n = 432`):** `ZeroNN_1B_D768_unred` drops `-6.25 pp` (`46.30% -> 40.05%`, `p = 0.0050`) mirroring `ORACLE_object_centroid` dropping `-7.41 pp` (`61.34% -> 53.94%`, `p = 0.0022`).

