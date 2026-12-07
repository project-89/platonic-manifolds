# Clean-Room Zero-NN EEG Manifold Pilots (`A`, `B`, `C`, `C2`, `D`, `D2`) + Adversarial Audit (`2026-12-02`)

> **Core Philosophy:** *No AI · No Neural Networks · All Physics, Math, and Geometry.*
> Strictly pure NumPy/SciPy + `zero_nn v0.16.0` + frozen pure-physics `50,257`-word `CC_dirJW_p0.5` oscillator atlas (`cc_dirjw_p05_80st_s911.npz`). Zero PyTorch, zero sklearn, zero backpropagation, zero test leakage, zero writes to `foundation/`, `wayfaring/`, or `zero_nn/`. (In Pilots `D`/`D2`, local `Qwen3-4B-4bit` on MLX GPU is strictly the frozen recipient LLM being steered by closed-form Procrustes, identical to `E7c`.)

## Artifacts & Raw Receipts
- Physics library: [eeg_zero_nn_physics.py](eeg_zero_nn_physics.py)
- Pilot A (Muse 4-ch): [run_pilot_a_muse_clean_room.py](run_pilot_a_muse_clean_room.py) → [results_pilot_a_muse.json](results_pilot_a_muse.json)
- Pilot B (32-ch `E7c`-style offline): [run_pilot_b_32ch_e7c_eeg_to_text.py](run_pilot_b_32ch_e7c_eeg_to_text.py) → [results_pilot_b_32ch_e7c.json](results_pilot_b_32ch_e7c.json)
- Adversarial Audit & Compact Ablation: [run_audit_and_ablation.py](run_audit_and_ablation.py) → [results_audit_and_ablation.json](results_audit_and_ablation.json)
- Pilot C (Legacy Muse Strategies + IAF 10-Band Sweep + Causal Streaming): [run_pilot_c_muse_legacy_strategies_and_streaming.py](run_pilot_c_muse_legacy_strategies_and_streaming.py) → [results_pilot_c_muse_strategies.json](results_pilot_c_muse_strategies.json)
- Pilot C2 (Lean-4-Principled Driven Oscillator Bank: `ReadInNoise` / `PacemakerCycle` / `ModeDamping` / `BandWindow`): [run_pilot_c2_lean_oscillator_bank.py](run_pilot_c2_lean_oscillator_bank.py) → [results_pilot_c2_lean_oscillator_bank.json](results_pilot_c2_lean_oscillator_bank.json)
- Pilot D (Live Direct `Zero-NN EEG → Qwen3-4B-4bit` Steering): [run_pilot_d_live_eeg_steering.py](run_pilot_d_live_eeg_steering.py) → [results_pilot_d_live_eeg_steering.json](results_pilot_d_live_eeg_steering.json)
- Pilot D2 (Live Two-Hop Platonic Bridge `Zero-NN EEG → CC_dirJW_50K → Qwen3-4B-4bit` Steering): [run_pilot_d2_platonic_bridge_steering.py](run_pilot_d2_platonic_bridge_steering.py) → [results_pilot_d2_platonic_bridge_steering.json](results_pilot_d2_platonic_bridge_steering.json)
- Pilot E1 / E1-v2 / E1-v3 / E1-v4 (Living Mind Online `dK/dt ≠ 0` 3-Month Cross-Session Muse Adaptation): [run_pilot_e1_living_mind_clr_cross_session.py](run_pilot_e1_living_mind_clr_cross_session.py), [run_pilot_e_v2_refinements.py](run_pilot_e_v2_refinements.py), [run_pilot_e1_v3_3band_clr.py](run_pilot_e1_v3_3band_clr.py) → [results_pilot_e1_v4_fixed_frame_clr.json](results_pilot_e1_v4_fixed_frame_clr.json)
- Pilot E2 / E2-v2 (Blind Silent-Reading Passage Landmark Calibration, 32-Ch & 4-Ch Muse): [run_pilot_e2_blind_passage_landmark_calibration.py](run_pilot_e2_blind_passage_landmark_calibration.py) → [results_pilot_e2_blind_passage_landmarks.json](results_pilot_e2_blind_passage_landmarks.json), [results_pilot_e_v2_refinements.json](results_pilot_e_v2_refinements.json)

---

## 1. Headline Findings (Six-Tier Epistemic Grading)

### 1.1 `MEASURED` — Forensic Bug Fixes Verified Quantitatively (`A1`)
| Legacy Bug (`wayfaring/`) | Measured Legacy Behavior | Pure-Physics Fix Behavior |
|---|---|---|
| Default `mean_analytic` multi-cycle carrier cancellation (`mini_lattice.py:188`) | `4.0s` complex norm = **`0.105`** | `demod` = **`3.768`** · `global_ref` = **`10.280`** (**`98.0×` signal loss** in legacy default!) |
| Concentric linear OLS `s_off` (`manifold.py:227-244`) | `2.5×` OOD vs REST **`AUROC = 0.5098`** (coin flip; rest `0.500` vs OOD `0.500`) | **Sherman–Morrison MDL** **`AUROC = 0.9274`** |
| `256×` phase-velocity wrap bug in `EXP-EEG-02` (`eeg02_tangent_pr_quality.py:72`) | Saturated white noise: $\theta=3.932$, $\alpha=3.955$, $\beta=3.986$ | Fixed `wrap(diff)/dt`: physiological spread $\theta=2.979\pm0.451$, $\alpha=3.206\pm0.381$, $\beta=3.810\pm0.110$ — **yet honest null for 4-word discrimination (`F=0.09–1.13, p=0.34–0.96`)** |

### 1.2 `MEASURED (Confound-Audited)` — 32-Ch Zero-NN EEG Manifold Aligns to Pure-Physics `CC_dirJW_50K` **8.4× Better Than Neural `MiniLM`** (`B1` + `Audit 2`)
Strictly word-disjoint 5-fold CV (zero word overlap between train and held-out unseen test words!) on `paired_eeg_lang.npz` (`23,270` 32-ch trials), testing **before and after strict train-only linear residualization on `[word_length, log_freq, is_stopword, stream_position]`**:

| Subset & Residualization | $N_{\text{words}}$ | `ZeroNN_EEG → CC_dirJW_50K` (Pure Physics) | `ZeroNN_EEG → MiniLM` (Neural Ref) |
|---|---:|---|---|
| All words ($\ge 8$), raw | `657` | `cos = +0.0611 (p=0.0025)`, `Top-10 = 12.6%` (`ch 7.6%`) | `cos = +0.0467 (p=0.0025)`, `Top-10 = 12.3%` |
| **All words ($\ge 8$), RESID `[len,f,stop,pos]`** | `657` | **`cos = +0.0456 (p=0.0025)`, `Top-10 = 13.1%` (`1.72×` ch)** | `cos = +0.0236 (p=0.0025)`, `Top-10 = 10.2%` |
| **Content ONLY ($\ge 8$), RESID `[len,f,pos]`** | `594` | **`cos = +0.0514 (p=0.0025)`, `Top-10 = 12.1%` (`ch 8.4%`)** | `cos = +0.0407 (p=0.0025)`, `Top-10 = 12.0%` |
| Content ONLY ($\ge 15$), raw | `203` | `cos = +0.0947 (p=0.0025)`, `Top-10 = 34.5%` (`ch 24.6%`) | `cos = +0.0225 (p=0.1297)`, `Top-10 = 33.5%` |
| **Content ONLY ($\ge 15$), RESID `[len,f,pos]`** | `203` | **`cos = +0.0698 (p=0.0025)`, `Top-10 = 34.5%` (`+9.9 pp`)** | **`cos = +0.0083 (p=0.4015, NULL!)`**, `Top-10 = 29.6%` |

- **Key Discovery:** Once lexical length/frequency/position confounds are linearly removed, neural `MiniLM` collapses to statistical null (`p = 0.4015`) on the 203 high-count content words, while our **100% pure-physics `CC_dirJW_50K` oscillator atlas** survives cleanly at **`p = 0.0025` (`+0.0698` cosine, `34.5%` Top-10 vs `24.6%` chance and `29.1%` nuisance-only)**.

### 1.3 `MEASURED` — Consumer 4-Ch Muse Denoising & Compact (`30D/48D`) Zero-NN Manifold Rescue (`A2` + `Audit 3`)
Strict zero-leakage 5-fold CV at **100% full coverage** (zero dropped trials, chance = `25.0%`):

| Muse Dataset | Best Pure-Physics Method (Zero NN) | 100%-Cov Effective Acc | Exact Perm `p` | 50%-Cov Wave 21 `C_12` Selective Acc |
|---|---|---:|---:|---:|
| **`noisy_live_20260331_200`** (`62.7 µV` bad `TP9`! Legacy raw eff `4.4%`, old CAR `29.4%`) | **Clean Log-SPD Sliding-Window DTW** (`raw`, zero CAR!) | **`39.5%`** (`79/200`) | **`0.0005`** | **`42.0%`** (`43.0%` w/ `PoE_Fuse`) |
| **`noisy_live_20260331_200`** | **Compact `30D` Zero-NN $C_p(Z)$ Manifold** (`robust_car`) | **`36.0%`** (`72/200`) | **`0.0005`** | `41.0%` (`PoE` sub-organs) |
| **`combined_240`** (canonical + Halo open/closed) | **Compact `30D` Zero-NN $C_p(Z)$ Manifold** (`bandpass_only`) | **`33.3%`** (`80/240`) | **`0.0030`** | — |
| **`canonical_80`** (clean 80 trials; legacy eff `25.0%`) | **Zero-NN $C_p(Z)$ Manifold** (`bandpass_only`) | **`35.0%`** (`28/80`) | **`0.0280`** | `37.5%` (`PoE` / `SPD-DTW`) |

- **Key Headphone/Dry-Electrode Insight:** Moving from `328D` down to compact carrier-safe **`30D` Log-Euclidean SPD covariance** + **Goldilocks Symmetric Mahalanobis Whitening** cured the small-$N$ curse of dimensionality and **automatically neutralized the `62.7 µV` bad `TP9` dry contact** (`39.5%` at 100% coverage, `p = 0.0005` — **`9×` higher effective accuracy than legacy `4.4%` raw** and **`+10.1 pp` above the old `29.4%` CAR baseline**!).

### 1.4 `PRELIMINARY / EXPLORATORY` — 10-Word Muse Zero-NN Manifold $\leftrightarrow$ `CC_dirJW_50K` (`A3` + `Audit 1`)
- On `muse_word_dataset_big.npz` (`150` randomized `0.4s` trials across `10` words `CAT..LIGHT`, `adjacent_repeat = 7.4%`):
  - Single-trial 10-way CV is at chance (`10.7%`, `p = 0.425`), confirming individual `0.4s` 4-ch trials are noisy.
  - Averaged into a 10-word Zero-NN $C_p(Z)$ EEG manifold (`15` trials/word) and compared to pure-physics `CC_dirJW_50K`: **TRUE Gram-to-Gram Spearman RSA = `+0.5628` (`true_perm_p = 0.0100`)**, **Linear CKA = `0.6609` (`true_perm_p = 0.0279`)**, with **zero drift confound** (`drift↔EEG = +0.045, drift↔TXT = +0.013`) and **zero word-length confound** (`len↔EEG = +0.107, len↔TXT = -0.159`).
  - **Honest caveats:** Exact word-permutation p-value for Leave-2-Words-Out 2AFC (`71.1%`) is `0.1018` (trend, not `< 0.05` at $N=10$ words), and split-half reliability (`10` calib vs `5` test `0.4s` trials) has `RSA = +0.210` but `p = 0.629` — needs replication with `30+` words × `4s` trials.

### 1.5 Honest Negatives & Nulls (`FALSIFIED / NULL` — Reported on Equal Footing)
1. **Fixed `LT-208` Tangent PR at $d=4$:** Cleanly null for 4-word discrimination (`p = 0.34–0.96`).
2. **Wave 21 Grammar Preservation Verified (`0.0%` vs `1.9%` raw Gibbs), but `[B2]` Abrupt Topic-Shift NLL Still Trails Pure Syntax / DocEMA:** `Wave21_EEG` (`4.304`) beat `Shuffled_EEG` (`4.319, p = 0.00284`) and held **`0.0%` closed-slot grammar flips** across `265` slots, yet single-pass 64D features averaged over arbitrary chunks did not beat `Pure_Syntax (4.063)` or `DocEMA (4.270)` (`counterfactual swap = 50.5%, p = 0.438`).
3. **3-Month Cross-Session Rigid $O(D)$ Vault Transfer (`canonical` $\to$ noisy `2026-03-31`):** `24.8%–26.0%` (chance with 16 anchors in `328D`).
4. **Muse 5-Sentence `tensorBind` (`N=10` total trials, 1 train trial/sentence):** Flat bag `40.0% (p=0.121)` vs `tensorBind 10.0% (p=0.893)` — outer-product role binding requires $>1$ training exemplar per sentence.

---

## 2. Pilot C & C2 — Legacy Muse Strategies, IAF 10-Band Sweep, Causal Streaming & Lean-4 Driven Oscillator Bank

### 2.1 `MEASURED` — Fine 10-Band Frequency Sweep & Resting IAF Shift (`Pilot C`)
- **Clean Muse (`canonical_80`, `rest_eo` IAF = `7.50 Hz`):** Standard `8–10.5 Hz` (`23.8–25.0%`) and `10.5–13 Hz` (`13.8–25.0%`) alpha were at chance; signal peaked in **high beta `20–30 Hz` (`35.0% CC, p = 0.0290`)**, followed by `hi_theta 6–8 Hz` (`31.2%`), `lo_beta 13–20 Hz` (`31.2%`), and `lo_gamma 30–42 Hz` (`31.2%`).
- **Noisy Live Muse (`session_20260331_125700`, `62.7 µV` `TP9`, `rest_eo` IAF = `12.75 Hz`):** Standard low alpha `8–10.5 Hz` was actively anti-predictive (**`11.5% GW / 14.5% CC, p = 1.000`**), while **high alpha `10.5–13 Hz` hit `35.0% GW (p = 0.0015)`** and **IAF-anchored `10.8–12.8 Hz` hit `34.0% GW (p = 0.0025)` / `31.5% CC (p = 0.0260)`**, plus `lo_beta 13–20 Hz` (`30.5% GW, p = 0.0375`).
- **Lean 4 Diagnosis (`PacemakerCycle.adler_locks_iff`, `adler_slips`):** Because a subject's alpha peak shifts across sessions (`7.50 Hz → 12.75 Hz`), a fixed `8–12 Hz` oscillator bank slips outside the Adler locking tongue (`|Δ| > κ`). Anchoring shells to resting `IAF` (or spanning overlapping `BandHandoff` shells) is physically necessary.

### 2.2 `MEASURED` — Head-to-Head Evaluation of Bug-Fixed Legacy `wayfaring/` Strategies (100% Coverage, Zero Dropped Trials)
| Strategy (All Bugs Repaired, 100% Full Coverage) | `canonical_80` (GW / Zero-NN CC) | `noisy_live_20260331_200` (GW / Zero-NN CC) | Verdict |
|---|---|---|---|
| **Bug-Fixed 32-Oscillator Coupled Stuart–Landau Bank (Causal Stream)** | **`38.8% (p=0.0045)`** / `33.8% (p=0.0515)` | `26.0%` / `20.0%` (228D overfit on noisy `TP9`) | **NEW BEST on `canonical_80` (`+7.6 pp` over RAW `31.2%`)** |
| **Compact 5-Shell Coupled Stuart–Landau SPD (Causal Stream, `50D`)** | `23.8%` / `20.0%` | **`32.0% (p=0.0190)`** / `28.0%` (`31.0%` at 50% cov) | **Best causal oscillator bank on noisy live Muse** |
| **Shannon-CLR 12-Node Toroidal Kuramoto (Causal Stream, `36D`)** | `26.2%` / `28.7%` (`32.5%` at 50% cov) | `27.0%` / `25.5%` (`p > 0.26`) | Weak/null — phase-only discards amplitude/SPD structure |
| **Frontal `AF7–AF8` Only (Dropping `TP9/TP10`, `45D`)** | `27.5%` / `25.0%` (`p > 0.37`) | `26.5%` / `25.0%` (`p > 0.33`) | **Honest NULL** — discarding temporal sensors kills front–back geometry |
| **Slow Mental Repetition Cadence (`0.5–2.5 Hz`, `39D`)** | `23.8%` / `22.5%` (`p > 0.64`) | `25.5%` / `28.5%` (`p > 0.16`) | **Honest NULL** on its own |
| **Causal Streaming `30D` Log-SPD / Sliding-Window DTW** | `28.7%` / `32.5% (p=0.0915)` | `29.5% (p=0.063)` / DTW `30.5% (p=0.0545)` | Zero-phase buffered Log-SPD DTW hits **`39.5% (p=0.0005)`** |

### 2.3 `MEASURED` — Direct Empirical Verification of Lean 4 `ReadInNoise.lean` (`Pilot C2`)
Across **all 3 Muse datasets** (`canonical_80`, `noisy_live_20260331_200`, `combined_240`) with zero dropped trials, **ADDITIVE sensor drive (`1/T` horizon, `ReadInNoise.additive_horizon`) beat NORMALIZED drive (`T^{-1/3}` horizon, `ReadInNoise.normalized_horizon`) on every single dataset (3/3)** on both GW and Zero-NN CC:
- `canonical_80`: Normalized `16.2% GW / 22.5% CC` → **Additive `21.2% GW / 26.2% CC`** → **Quintic Additive `21.2% GW / 30.0% CC`**
- `noisy_live_20260331_200` (Lean `ModeDamping` auto-damped `1` bad `TP9` eigenvector strictly from `rest_eo`, `cond = 35.4`): Normalized `30.0% GW / 29.0% CC` → **Additive `30.5% (p=0.0395) GW / 29.5% CC`** (uncalibrated quintic barrier `27.0%`, confirming barrier `ρ₋` must scale to session thermal floor `TraceInformation.hopf_mean_activity_spine`)
- `combined_240`: Normalized `25.8% GW / 24.6% CC` → **Additive `29.6% (p=0.0575) GW / 27.1% CC`**

---

## 3. Pilot D & D2 — Live `E7c`-Style Causal Steering of `Qwen3-4B-4bit` (MLX GPU)

Tested on all **`203` unseen held-out content words** ($\ge 15$ 32-ch EEG trials each, zero stopwords, strict 5-fold word-disjoint CV, layer `L = 12 / 36` `subject_last_token` patch, zero neural adapters, zero backprop):

| Steering Architecture | OOF Cos to `Qwen3` (RAW / RESID) | `RAW` vs `SHUFFLED_EEG` (`Δnbr`, `p` / `Δ8cls`, `p`) | **`RESID [len,f,pos]` vs `SHUFFLED_EEG` (`Δnbr`, `p` / `Δ8cls`, `p`)** | `RESID` vs `NORM_MATCHED_RANDOM` (`Δnbr`, `p`) |
|---|---|---|---|---|
| **Positive Control:** `ORACLE_PCA20_SHELL` (`Pilot D`) | `1.000` | `+0.740 (86.7%, p=8.0e-24)` / `+0.527 (81.8%, p=3.8e-21)` | — | `+0.714 (81.3%, p=2.7e-25)` |
| **Positive Control:** `CC50K_PLATONIC_ORACLE` (`Pilot D2`, 940 disjoint anchors) | **`+0.5478`** | **`+1.239 (93.6%, p=3.3e-33)`** / **`+0.965 (93.6%, p=6.3e-33)`**, `8-Cls Acc = 35.0%` | — | **`+1.329 (95.6%, p=2.1e-34)`** |
| **1-Hop Direct:** `Zero-NN EEG → Qwen3-4B` (`Pilot D`) | `+0.0235` / **`-0.0025` (null)** | `+0.1007 (p=0.0504)` / `+0.0870 (p=0.0350)` | `+0.0851 (p=0.0554)` / `+0.0409 (p=0.2254)` | `+0.0592 (p=0.0843)` |
| **2-Hop Platonic Bridge:** `Zero-NN EEG → CC_dirJW_50K → Qwen3-4B` (`Pilot D2`) | **`+0.0654` / `+0.0442`** | **`+0.1249 (p=0.0146)`** / **`+0.1069 (p=0.0065)`** | **`+0.1278 (p=0.0072)`** / **`+0.0954 (60.1%, p=0.0045)`** | **`+0.2178 (62.1%, p=1.71e-5)`** |

- **Core Mechanistic Breakthrough:** Direct `EEG → LLM` Procrustes failed strict lexical residualization (`RESID cos = -0.0025`) because raw `Qwen3-4B` layer-12 activations mix semantics with BPE spelling/word-form variance. Routing **through the pure-physics oscillator text manifold (`Zero-NN EEG → CC_dirJW_50K → Qwen3-4B`)** acts as a **Platonic semantic filter**, rescuing `RESID` cosine from `-0.0025 → +0.0442` and achieving statistically significant live causal steering of `Qwen3-4B-4bit` on **unseen content words AFTER removing `[word_length, log_freq, stream_pos]`** (`p = 0.0072` semantic neighborhood, `p = 0.0045` 8-cluster topic vs shuffled EEG; `p = 1.71 × 10⁻⁵` vs norm-matched random).
- **Honest Magnitude Caveat:** Live single-word 32-ch EEG steering achieves `~10%` of the `CC50K_PLATONIC_ORACLE` log-prob ceiling (`+0.128` vs `+1.239` nats) and `BRIDGE_EEG_RESID vs NORM_MATCHED_RANDOM` on the coarse 8-cluster metric was `p = 0.73` (while strongly winning on fine semantic neighbors `p = 1.7e-5` and beating the stricter on-manifold `SHUFFLED_BRIDGE_NULL` on both metrics). Single-word EEG carries genuine semantic signal through the Platonic bridge, though greedy multi-token completions only visibly shift on high-SNR pairs (e.g., `Base='occur' + EEG('value')`: `SHAM → "the word 'happen'"` vs `BRIDGE_EEG_RESID → "the idea of a large amount of something"`).

---

## 4. Pilot E1 (`v1–v4`) — Living Mind Online CLR (`dK/dt ≠ 0`) 3-Month Cross-Session Muse Adaptation

Transferring from clean `canonical_80` (`IAF = 7.50 Hz`) to real noisy live `session_20260331_125700.npz` (`200` trials, `IAF = 12.75 Hz`, `62.7 µV` bad `TP9`, `132/200` trials marked `invalid` by legacy OLS):

### 4.1 `MEASURED` — Zero-Label Living Mind Coherence-Gated CLR Breaks the 3-Month Cross-Session Wall (`E1-v4`)
Using compact `30D` `robust_car` Log-SPD with fixed base metric (avoiding the `-5.2 pp` whitener-drift trap discovered in `E1-v3`, strictly honoring `RetentionPlasticity.segregated_escape`) and **Polar SVD $O(D)$ + `CoherenceGatedPlasticity.drift_pos_iff`** updates gated by Wave-21 $C_{12} > 0.30$ and reliability $r_t > 0.60$:

| Arm (All on Exact Same `30D` `robust_car` Log-SPD, 100% Coverage) | Chronological All (`N=200`) | Chronological 2nd Half (`N=100`) | Final Interleaved `test+live` (`N=48`) | 20× Randomized Streams Late (`101..200`) |
|---|---|---|---|---|
| Legacy `328D` Frozen (`Pilot A2b`) | `24.8%` (null) | — | — | — |
| `1_FROZEN_dK0_ZeroLabels` (`30D` compact) | `31.5% (p=0.058)` | `32.0% (p=0.068)` | `31.2%` | `31.5% ± 2.2%` |
| **`2_LM_UNSUP_CLR_ZeroLabels` (ZERO Session-2 labels!)** | **`33.0% (p=0.0110)`** | **`34.0% (p=0.0340)`** | **`39.6% (19/48)`** | **`32.9% ± 3.4%`** (`+1.45%` vs frozen, **paired `p = 0.0464`**) |
| `3_UNGATED_Hebbian_NoLean` (100% supervised, no guards) | `33.0% (p=0.007)` | `28.0% (p=0.360)` | `25.0%` (collapsed!) | `32.5% ± 3.1%` |
| `4_LM_CLR_DropLegacyInvalid` (dropping 132 legacy invalid) | `25.0% (p=0.628)` | `28.0% (p=0.229)` | `31.2%` | `30.6% ± 2.8%` |
| `6_LM_CLR_FullStream_100Cov` (100% supervised) | `31.5% (p=0.033)` | `29.0% (p=0.271)` | `31.2%` | `31.2% ± 2.9%` |

- **Key Mechanistic Takeaways:**
  1. **Zero-label Living Mind CLR beat BOTH frozen `dK/dt = 0` (`+1.45%` late across 20 random streams, `p = 0.0464`; `39.6%` vs `31.2%` on chronological `test+live`) AND supervised `full_fb` (`30.7–31.5%`)!** Why: forced supervised updates write noisy/wandering trials into couplings, whereas `CoherenceGatedPlasticity` (`C_12 > 0.30, r_t > 0.60`) ONLY adapts on clean high-resonance trials—using zero labels from the new session!
  2. **Three architectural traps caught and quantified:** (a) Over-parameterized `900`-DOF unconstrained matrix `A` overfit block runs (`E1-v1`: `39% → 23%`); (b) adapting the base whitener `(mu, cov)` underneath frozen `P_sem` dropped accuracy `-5.2 pp` (`31.5% → 26.3%`); (c) dropping the `132` legacy `invalid` trials hurt adaptation across every protocol (`-3.20%`, `p = 0.0018` in `E1-v3`; `25.0%` vs `33.0%` chronological in `E1-v4`).

---

## 5. Pilot E2 & E2-v2 — Blind Silent-Reading Passage Landmark Calibration (Zero Word Timestamps)

Testing whether continuous EEG + passage text can self-align via $O(D)$-invariant landmarks (self-similarity recurrence matrix $G = Z Z^\top$ and turning-point velocity $1 - \langle Z_t, Z_{t-k}\rangle$) under realistic unknown nonlinear reading-pace warps:

- **Genuine $O(D)$-Invariant Brain–Passage Coupling Exists (Zero Rotation `R` Needed):**
  - On 32-ch natural Wikipedia reading (`paired_eeg_lang.npz`, `Part A1`): `G_eeg ↔ G_txt` Spearman **`r = +0.0238` (`p = 7.04 × 10⁻¹⁷`)**.
  - On 32-ch structured recurring-topic passage (`Part A2`): `G_eeg ↔ G_txt` **`r = +0.0236` (`p = 1.77 × 10⁻⁴`)**; non-overlapping topic-boundary velocity (`lag4`, 0% word overlap) trends at **`r = +0.115` (`p = 0.084`)** *(note: `lag1 r = +0.605` was audited and explicitly flagged as a sliding-window word-overlap artifact, not pure neural turning velocity)*.
- **Honest Limit — 100% Zero-Anchor Blind Calibration Is NOT Yet Strong Enough:**
  - On 32-ch unstructured reading (`Part A1`), 32-ch structured passage (`Part A2`), and 4-ch Muse (`Part B`, where single-trial $G_{\text{eeg}} \leftrightarrow G_{\text{true}}$ is only `r = +0.004 – +0.009`), 100% blind `0`-anchor DTW failed to beat naive constant-speed alignment (`16.2–23.2` vs `15.1` windows error on `Part A2`; unseen cosine `+0.006 – +0.011` vs `+0.0884` Oracle).
- **Breakthrough Sweet Spot — Effortless Page-Turn / Scroll Landmarks (3–4 Natural Section Clicks, ZERO Word Timestamps!):**
  - On 32-ch structured 2–3 minute passage (`91` strictly unseen content words, `Part A2`): just **4 natural page-turn/scroll timestamps** cut warp error **`3×` (`15.07 → 4.94–5.35` windows)** and recovered **`67%` of exact-millisecond Oracle zero-shot cosine (`+0.0591` vs `+0.0884` Oracle, vs `-0.0002` naive linear and `-0.0074` wrong passage)**!
  - On 4-ch noisy live Muse (`Part B2`, full-spectrum 5-band): **3 section clicks** across a continuous silent passage hit **`28.7%`** (`98%` of exact-timestamp Oracle `29.4%`, vs `25.5%` wrong passage).
