# Paper 08 — Zero-NN Neural-to-Language Manifold Alignment, Brain-Field Reconstruction & 4D Chiral Gauge EEG

**Lean 4 Formalization:** `project-89/Foundation` (`3` modules, **`69` kernel-verified theorems**, `0 sorry`, `[propext, Classical.choice, Quot.sound]`):
- `Foundation/Rung0_Substrate/ZeroNNBCIFailureEdgeTheorems.lean` (`35` thms, `Edges 1–7`)
- `Foundation/Rung0_Substrate/ZeroNNBCISpeechAndCouplingLaws.lean` (`16` thms, `Edges 8–11`)
- `Foundation/Rung0_Substrate/ZeroNNBrainFieldReconstructionLaws.lean` (`18` thms, `Edges 12–17`)

**Evidence Tier:** `PRELIMINARY / EXPLORATORY` — empirical results retain the receipt-declared tier; three conditional AI model audits (Opus R3, Neon R3, Neon Pilot L2) have open P1 must-fix items and are not human peer review; no closure/Round-4 audit exists.

**Retained Experiment & Audit Archive:** [`../../experiments/zero_nn_eeg_manifold/README.md`](../../experiments/zero_nn_eeg_manifold/README.md) (`Pilots A–L2` scope: `52` scripts, `5` speech galleries, `48` JSON files in the current checkout; earlier archive copy cited `45` JSON receipts; the `audits/` folder contains `44` Markdown files: `28` A–L2-scope files [`25` AI model-audit reports + `3` briefs] and `16` later K6–K10 / Paper 09 audit files; the folder also contains `8` later scripts and `7` later JSON files)

## Headline Results (`PRELIMINARY / EXPLORATORY`; conditional AI model audits, not human peer review)

| Track & Benchmark | Frozen Receipt | Key Preliminary Metric (AI model audits, not human peer review) | Honest Wall / Caveat |
|---|---|---|---|
| **Intracortical Inner Speech** (`Kunz T12`, `100` held-out) | `results_pilot_i2_kunz_articulatory_manifold_v2.json` | Strictly causal online **`WER = 0.4889`**, `16` exact (`9` novel exact missed by neural `RuxyTrace E2E`), **`CC50K` 4-way `52/100`** (`p = 6.58e-9`) | Same-day 2-block LOBO privacy firewall (`F3c`: `AUROC = 0.7711`, `1/33` leaks) |
| **Whole-Brain fMRI & Zero-Label Cross-Human Sync** (`Tang`, `3` humans) | `results_pilot_f4c*`, `results_pilot_j1*` | Native `UTS01` **`2-way = 75.86%`**, **`4-way = 52.47%`** (`z = 12.26`); zero-label `UTS01 → UTS02/03` **`67.5%–70.0%`** (`z = 7.76–10.13`) | Requires shared unlabeled calibration stories disjoint from 4 sealed test stories |
| **Brain-to-Voice `Living Mind`** (`3` humans, `N = 198`) | `results_pilot_k3..k5*` | **`2-way = 71.3%–73.8%`** (`60s` up to `77.4%`), `10-way = 21.5%`, `p = 0.00146 / 7.1e-5` vs shifted; triangle holonomy `-0.0845` | `stem5_f1 = 0.025–0.029` (gist, not verbatim); `K5 H1` FoldCore vs static `C0` null (`p = 0.560`); `K5 H2` CMH `g_speak` null vs shifted |
| **Scalp EEG Sensor Scaling & Brain-Field Reconstruction** (`20` humans + `128ch`) | `results_pilot_h2_v3*`, `results_pilot_g4_v2*`, `results_pilot_l1*` | `16ch` earcup+arch headphones match `64ch` cap on MI (`F/F 0.626/0.688` vs `0.617/0.655`); `L1` 64ch LOSO `4ch→60ch` **`Harm 0.125 → Sym Wave 0.260`** (`p = 0.0164`); `Edge 13` **`+2.69..+9.31 dB`** (`0.092%` MSE match); `128ch` **`R² = 0.369 → 0.858`** | Broderick `128ch` passive speech null (`2-way = 0.500`); `Edge 16a` DPI (`min p_Holm = 0.584`); `Edge 17c` lagged `wPLI = 0.8898` trap |
| **4D Chiral $\mathfrak{su}(2)_L \oplus \mathfrak{su}(2)_R$ Gauge EEG & Causal Burg** (`20` humans → Muse 2) | `results_pilot_l2*` | Live Muse 2 `EO/EC` zero-shot **`AUC = 0.8801`** (vs `0.7755`), causal zero-label interleaved online **`80.4%`**, `k=4` prior-shrunk **`AUC = 0.9603`**; unlabeled `EO→EC` **`20/20` humans (`AUROC = 0.835`)** | `+21.4%` start-order asymmetry; global gauge harms L/R MI (`0.583 → 0.504`); Muse 4-word LOSO (`0/10` Holm) & 17-page story (`p_Holm = 1.0`) null |

## Quickstart Verification (`< 2 s` CPU)

```bash
cd platonic-manifolds
python papers/08_zero_nn_neural_language_manifold/reproduce.py
```

## Contents
- `MANUSCRIPT.md` — Full paper manuscript with 6-tier epistemic ledger, 69-theorem Lean 4 table, verified metrics, and equal-footing honest negatives.
- `references.bib` — BibTeX bibliography.
- `reproduce.py` — Fast (`< 2 s`) pure-NumPy checker auditing live Lean algebraic identities (`Edges 12–17` + $\mathfrak{su}(2)_L \oplus \mathfrak{su}(2)_R$) and a full SHA-256 inventory of `13` JSON receipts. Exact headline numeric assertions execute on `9/13` receipts (`F3c, I2, F4c, J1, K5, H2 v3, G4 v2, L1, L2`); the other `4` (`H1 v2, K3, K4, H2b`) are inventoried/hash-checked only and are not loaded or asserted. Recorded expected digests exist for `8/13` receipts (from the Paper 09 receipt manifest); the other `5` print `expected digest not recorded; hash comparison not available`, and the script does not claim `13/13` verified hashes.
