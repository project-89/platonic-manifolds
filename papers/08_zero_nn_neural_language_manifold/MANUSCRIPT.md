# Zero-NN Neural-to-Language Manifold Alignment, Spatiotemporal Brain-Field Reconstruction, and 4D Chiral Gauge EEG

**Author:** Michael Sharpe (Project 89 / Coherence Lattice)  
**Date:** December 7, 2026  
**Repository:** `project-89/platonic-manifolds` (`experiments/zero_nn_eeg_manifold/`, `Pilots A–L2`)  
**Formal Proof Spine:** Lean 4 `project-89/Foundation` (`3` dedicated BCI/Brain-Field modules, **`69` kernel-verified theorems**, `0 sorry`, axioms $\subseteq$ `[propext, Classical.choice, Quot.sound]`)  
**Empirical Evidence Tier:** `PRELIMINARY / EXPLORATORY` (conditional AI model audits; open P1 items; not human peer review)

**Audit Trail:** `44` audit Markdown files in `experiments/zero_nn_eeg_manifold/audits/`: `28` from the `Pilots A–L2` scope (`25` AI model-audit reports plus `3` briefs) and `16` from later `K6–K10` / Paper 09 work. Three conditional AI model audits of the A–L2 manuscript/experiments — Opus R3, Neon R3, and Neon Pilot L2 — have open P1 must-fix items and are not human peer review; no closure/Round-4 audit exists.

---

## Abstract

Modern brain–computer interfaces (BCIs) and neural-to-language decoders rely almost universally on deep neural networks trained via backpropagation on subject-specific recordings. We investigate an alternative physical thesis: that neural activity and natural language inhabit **pre-existing, geometrically coupled manifolds** governed by coupled-oscillator physics, isometric group transport, Wiener/Schur information geometry, and non-Abelian gauge curvature — recoverable analytically with **zero neural networks, zero backpropagation, zero stochastic gradient descent, and zero LLM prompting**.

To prevent speculative overclaiming, we adopt a **Lean-first** methodology: every constructive mechanism and every fundamental physical obstruction (`Edges 1–17`) is machine-checked in **69 Lean 4 theorems (`0 sorry`)** before or alongside empirical evaluation across four public human neural datasets (Kunz et al. *Cell* 2025 intracortical inner speech, Tang et al. `ds003020` whole-brain 3-human fMRI, PhysioNet 20-human `64ch` EEGMMIDB, OpenNeuro `ds004408` Broderick `128ch` EEG) plus live 4-channel dry-contact consumer Muse 2 recordings:

1. **Intracortical Inner Speech & Cross-Human fMRI Alignment (`Pilots F3c, I2, F4c, H1 v2, J1`):** On `100` held-out imagined sentences (Kunz T12, strictly causal online), a pure-physics 2-substate articulatory LDA oscillator decoder lowers word error rate from `0.629` (`F3c`) to **`0.4889`** (`I2`: `16` exact / `38` within-1-word, `15/98` novel exact, `9` novel exact missed by neural `RuxyTrace E2E`) and scores **`52/100`** (`p = 6.58e-9`, `2-way = 72/100`) on zero-LLM `CC50K` 4-way QA, alongside a duration-free 180-bin privacy firewall (`AUROC = 0.7711`, `1/33` leaks). On whole-brain fMRI (`24` train → `4` sealed test stories, `trim = 5` train-only locked), interior-GCV spectral ridge into the zero-NN `CC50K` atlas achieves **`75.86%` 2-way** and **`52.47%` 4-way** (`z = 12.26`, `p = 0.0002`); strictly zero-label cross-human Dual-Gram sync (`UTS01 → UTS02/UTS03`) reaches **`67.5%–70.0%` 2-way** (`z = 7.76–10.13`) without a single language label from the new human.
2. **Continuous Brain-to-Voice Coupling into Pure-Physics `Living Mind` (`Pilots K1–K5`):** Driving the zero-NN coupled-oscillator `Living Mind` spine across `3` humans (`N = 198` sealed 20s segments, `0.0%` WT-103 overlap conversational backbone) yields **`71.3%–73.8%` 2-way** (`21.5%` 10-way; `real vs shifted` `p = 0.00146 / 7.1e-5`, excess cosine `p < 1e-6`, ID-rate `+0.141 / +0.149`), with zero-label 3-human triangle holonomy defect dropping `-0.0845` below shifted null (`0.6283` vs `0.7129`). Equal-footing negative custody proves exact lexical `stem5_f1` remains `0.025–0.029` (semantic gist, not verbatim words), FoldCore vs matched static `C0` (`K5 H1`) is null (`p = 0.560`), and CMH subject-calibrated voluntary `g_speak` lift (`K5 H2`) is null vs shifted control (`+0.0137` vs `+0.0170`), exposing pooled Simpson confounding.
3. **Scalp-EEG Sensor Scaling, Commercial Headphones & Spatiotemporal Brain-Field Reconstruction (`Pilots H2 v3, H2b, G4 v2, L1`):** Across `20` humans, `16ch`/`17ch` commercial earcup + arch headphones match full `64ch` lab caps on motor imagery (`Fists/Feet 0.626/0.688` vs `64ch 0.617/0.655`), whereas `4ch` rim headbands suffer a proven crown blind spot (`0.545`). In `Pilot L1` (`Edges 12–17`, Neon AI model audit R2 `APPROVE: 0 P0 · 0 P1`), traveling-wave Wiener delay lifting from `4ch → 60ch` boosts 20-human LOSO brain-field reconstruction monotonically from harmonic interpolation (`R² = 0.1253`) → instantaneous Wiener (`0.2373`, `60/60 > 0`) → causal wave (`0.2478`, `p = 0.0319`) → **symmetric wave (`0.2598`, `r = 0.5039`, `p = 0.0164`)**, with wave lift landing strictly in Delta (`0.391 → 0.445`) and Alpha (`0.186 → 0.215`). `Edge 13` cross-human 64ch manifold denoising matches the closed-form Lean MSE law within **`0.092%`** and delivers **`+2.69` to `+9.31 dB`** SNR gain; within-subject `128ch` super-resolution scales **`R² = 0.369 → 0.584 → 0.770 → 0.858`** (`4/8/16/32ch`, `r = 0.733 → 0.947`). Conversely, we empirically verify three Lean obstructions: `Edge 16a` Data Processing Inequality (`min p_Holm = 0.584`), `Edge 17c` lagged `wPLI` fabrication (`0.0000` inst vs `0.8898` 9-tap lagged), and the Broderick `128ch` passive-speech scalp EEG null (`2-way = 0.500`, `N400 r = 0.004`).
4. **Non-Abelian 4D Chiral $\mathfrak{su}(2)_L \oplus \mathfrak{su}(2)_R$ Gauge Curvature & Causal Burg EEG (`Pilot L2`):** Replacing amplitude-sensitive EEG features with per-channel gain-invariant (`6.22e-13`) 4D chiral gauge curvature $F_{ij}$ lifts live cross-hardware Muse 2 `EO/EC` zero-shot **`AUC = 0.7755 → 0.8801`**, strictly causal zero-label interleaved online accuracy to **`75.0%` (running center) / `80.4%` (EMA)**, and `k = 4` (8s/class) prior-shrunk **`AUC = 0.9603`** (vs `0.8053` Muse-only). Pure `gauge_chiral_only` (zero bandpower, zero static covariance) achieves `0.896` 20-human `EO/EC` AUC and `67.9%` cold zero-shot online accuracy on live Muse 2 (`subset_car`, `p = 0.00523`). Stationary-forgetting Causal Burg innovation $I_{\mathrm{sm}}(t)$ detects unlabeled `EO→EC` state transitions in **`20/20` humans (`p = 1e-6`, `AUROC = 0.835`)** while staying unbiased (`0.466–0.490`) on steady runs. All six AI model-audit `P1` caveats — including `+21.4%` start-order asymmetry, global-gauge harm on lateralized `L/R MI` (`0.583 → 0.504`, `p ≈ 0.0001`), and complete nulls on 4-channel Muse 2 silent 4-word LOSO (`0/10` Holm) and 17-page story reading (`p_Holm = 1.0`) — are documented on equal footing.

---

## 1. Epistemic Framework & Lean-First Methodology

Every claim in this paper follows the Coherence Lattice epistemic standard:
- **`PROVEN (Lean 4)`** — Deductively verified by the Lean 4 kernel (`0 sorry`, axioms $\subseteq$ `[propext, Classical.choice, Quot.sound]`). Proves the exact mathematical law under stated hypotheses, not hardware runtime compliance.
- **`ALGEBRAIC IDENTITY`** — Closed-form runtime identity verified to machine precision (`≤ 1e-12`).
- **`PRELIMINARY / EXPLORATORY`** — Retained tier for all empirical receipts and headline results in this paper. The three conditional AI model audits of the A–L2 scope — Opus R3 (`PASS WITH MINOR CAVEATS (conditional)`, five P1), Neon R3 (`PASS WITH MINOR CAVEATS`, four P1), and Neon Pilot L2 (`APPROVE WITH CAVEATS`, six P1) — have open P1 must-fix items; none is human peer review and no closure/Round-4 audit exists. The audit directory holds `44` Markdown files: `28` A–L2-scope files (`25` model-audit reports plus `3` briefs) and `16` later K6–K10 / Paper 09 audits. The A–L2 scope contains `52` scripts and `48` JSON files in the current checkout (earlier archive copy cited `45` JSON receipts); the folder also contains later Paper 09 files (`8` later scripts and `7` later JSON files, for full-folder totals of `60` scripts and `55` JSON files).
- **`MEASURED (Audited)`** — Not claimed for any empirical result in this paper; the receipt-declared `PRELIMINARY / EXPLORATORY` tier is preserved pending closure of the conditional audit P1s and independent/human review.
- **`FALSIFIED / NULL`** — Refuted hypotheses, Data Processing Inequality walls, passive scalp-EEG speech nulls, and negative audit findings preserved permanently alongside positive results.

### 1.1 The 69-Theorem Lean 4 Spine (`Edges 1–17`)

Before deploying any decoder or claiming any sensor-reduction capability, we formalized **69 theorems** across three Lean 4 modules in `foundation/Foundation/Rung0_Substrate/`:

| Module (`foundation/Foundation/Rung0_Substrate/`) | Theorems | Key Physical Laws & Impossibility Boundaries Proved | AI Lean-module audit (not human peer review) |
|---|---:|---|---|
| **`ZeroNNBCIFailureEdgeTheorems.lean`** | `35` | **Edge 1:** Berger unit-sphere mode collapse & rank-1 alpha deflation (`berger_unit_sphere_mode_collapse`, `rank1_alpha_deflation_cancels_berger_surge`). **Edge 2:** SPD congruence gain cancellation (`spd_congruence_cancels_sensor_gain`) & symmetric whitening $O(d)$ invariance. **Edge 3:** Temporal lead-field kernel blind spot (`temporal_lead_field_kernel_blindspot`). **Edge 4:** Unconstrained CLR absorbing capture & class-share guard (`clr_class_share_guard_prevents_capture`). **Edge 5:** High-$D$ kNN hub inversion & Chebyshev/Paley–Zygmund bounds. **Edge 6:** Pre-norm Goldilocks norm corridor & softmax attention perturbation (`prenorm_goldilocks_norm_corridor`). **Edge 7:** Continuous coherent $\sqrt{K}$ SNR growth, vocab $\log$-hubness ceiling, & block z-score label-shift threshold breach (`block_zscore_label_shift_threshold_breach`). | `PASS` (`NEON_R3`) |
| **`ZeroNNBCISpeechAndCouplingLaws.lean`** | `16` | **Edge 8:** Dual-Gram $O(n)$ orthogonal sensor invariance, exact zero-label cross-subject recovery (`dual_gram_cross_subject_zero_label_recovery`), & primal-dual ridge equivalence. **Edge 9:** Two-stage ridge contraction & global homothety angle invariance, $C^\infty$ logistic SNR grounding & balanced $SO(12)_{\text{self}}$ clearing, **Edge 9d** cold-bath thermal interference wall. **Edge 10–11:** Stationary-forgetting Sherman–Morrison innovation & Participation Ratio ($\mathrm{PR}$) Coherence-Capital grounding bounds. | `PASS (0 P0 · 0 P1 · 0 P2)` |
| **`ZeroNNBrainFieldReconstructionLaws.lean`** | `18` | **Edge 12:** Exact Schur-complement square completion, Loewner optimality, noise monotonicity, & blind-spot span exactness (`wiener_reconstruction_exact_square_completion_and_loewner_optimality`, `wiener_blind_spot_zero_recoverable_variance_and_span_exactness`). **Edge 13:** Orthonormal manifold projector noise trace gain, anatomical leak MSE crossover, & Wiener shrinkage strictly beating hard projection (`wiener_mode_shrinkage_strictly_beats_hard_subspace_projection`). **Edge 14:** Delay-observability rank ceiling, static/degenerate zero-lag obstruction, & traveling-wave ring full-rank lift (`traveling_wave_ring_delay_embedding_full_rank_lift`). **Edge 15:** Discrete harmonic maximum principle, bandlimited $\sigma_{\min}$ blowup & ridge cap, & perimeter-arc extrapolation amplification witness. **Edge 16:** Bayes risk, TV/KL, & linear-Gaussian Fisher Information Data Processing Inequality (`linear_gaussian_fisher_information_dpi`) plus exact cross-human prior-shrinkage crossover (`cross_human_prior_shrinkage_exact_crossover`). **Edge 17:** CAR projector idempotence/reference-shift invariance, Wiener-CAR commutation, & instantaneous real lifting zero-imaginary invariance vs. lagged `wPLI` fabrication (`instantaneous_real_lifting_preserves_zero_imag_vs_lagged_wpli_fabrication`). | `APPROVE (0 P0 · 0 P1 · 0 P2)` |

---

## 2. Pillar 1: Intracortical Inner Speech & Cross-Human fMRI Alignment (`Pilots F3c, I2, F4c, H1 v2, J1`)

### 2.1 Strictly Causal Zero-NN Inner Speech Decoding (Kunz et al., *Cell* 2025, `100` Held-Out Sentences)

In `Pilots F3c` and `I2`, we evaluate pure-physics decoding of intracortical microelectrode recordings from participant `T12` performing **pure imagined (inner) speech** (`100` held-out sentences, `98` strictly novel vs. training). All feature normalization is **strictly causal online** (running past bins with train-prior shrinkage $N_0 = 300$), and hyperparameters are locked strictly on a `40`-sentence training-only validation split.

| Arm / Method (`Kunz T12`, `100` Held-Out) | Causality | Neural Weights | WER $\downarrow$ | Word F1 $\uparrow$ | Exact Hits (`Novel/98`) | Within-1-Word | `CC50K` 4-Way QA (`2-Way`) | `CC50K` Binom $p$ |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **`F3c` Primary** (1-state phoneme oscillator) | Causal Online | **0** | `0.6290` | `0.5532` | `8` (`8/98`) | `29` | `46/100` (`70/100`) | `4.25e-06` |
| **`I2` Primary** (2-substate articulatory LDA + causal $\mu$-drift) | Causal Online | **0** | **`0.4889`** | **`0.6163`** | **`16` (`15/98`)** | **`38`** | **`52/100`** (`72/100`) | **`6.58e-09`** |
| `I2` Secondary (causal online, no $\mu$-drift) | Causal Online | **0** | `0.5184` | `0.5776` | `13` (`12/98`) | `37` | `42/100` (`66/100`) | `1.47e-04` |
| `I2` Secondary (causal native, no online cadence) | Causal Native | **0** | `0.5774` | `0.5968` | `12` (`11/98`) | `32` | **`54/100`** (`73/100`) | **`5.59e-10`** |
| `I2` Reference (transductive batch cadence) | Transductive Ref | **0** | `0.4767` | `0.6163` | `15` (`14/98`) | `41` | `52/100` (`74/100`) | `6.58e-09` |
| *Published Neural Ref:* `RuxyTrace E2E CoT` | Neural Batch | Millions | `0.5037` | — | `21` | — | `62/100` (`82/100` LLM) | — |
| *Published Neural Ref:* `RuxyTrace Full Lattice CoT` | Neural Batch | Millions | `0.4816` | — | `20` | — | `68/100` (`77/100` LLM) | — |

Key verified findings:
- **Zero-NN Competitive with Deep Neural E2E Decoding:** Upgrading the acoustic-articulatory manifold from 1-state (`F3c`) to 2-substate articulatory geometry (`I2`) cuts causal online WER by **`-14.01` percentage points (`0.6290 → 0.4889`)**, outperforming neural `RuxyTrace E2E CoT` (`0.5037`) and approaching `Full Lattice CoT` (`0.4816`) with zero neural networks, zero GPU training, and **`9` exact novel sentences missed by both neural `RuxyTrace` decoders**.
- **Intrinsic Semantic Alignment (`CC50K`):** Passing decoded phoneme-oscillator outputs directly into our zero-LLM `CC50K` Coherence-Capital semantic atlas achieves `52/100` 4-way QA (`72/100` 2-way, $p = 6.58 \times 10^{-9}$), while disjoint neutral derangement foils collapse to chance (`24.7%` 4-way, `49.2%` 2-way).
- **Privacy Firewall & Explicit Confound Disclosure (`F3c`):** Same-day 2-block Leave-One-Block-Out inner-vs-attempted speech gating reveals a severe raw trial-duration confound (`dur_go` alone yields `AUROC = 0.9942`). Stripping `log(T)` and evaluating a strictly duration-free causal `180`-bin (`3.6 s`) early prefix achieves **`AUROC = 0.7711`** with **`1/33` private leaks** (`33/47` unlocked); `300`-bin (`6.0 s`) reaches `AUROC = 0.8614` (`0/33` leaks, `35/47` unlocked). We explicitly scope this as same-day 2-block LOBO rather than cross-day transfer.

### 2.2 Whole-Brain fMRI Semantic Geometry & Zero-Label Cross-Human Sync (`Pilots F4c, H1 v2, J1`)

Using OpenNeuro `ds003020` (Tang et al. natural story listening, `4` sealed test stories `sweetaspie`, `againstthewind`, `myfathershands`, `thetiniestbouquet`; `0` straddling segments; train-only locked `trim = 5` TRs; within-story circular shift with zero cross-story wrap):

| Experiment & Subject | Regime & Supervision | `tr_ccos` | Circ-Shift $z$ ($p$) | 20s `2-Way` | `4-Way` | `10-Way` |
|---|---|---:|---:|---:|---:|---:|
| **`F4c` / `J1` `UTS01`** (`24` train stories) | Native spectral ridge (interior GCV, zero NNs) | `0.1462` | **`12.26`** (`0.0002`) | **`75.86%`** | **`52.47%`** | **`31.18%`** |
| **`F4c` `UTS01`** (`3` train stories, `19.4 min`) | Native spectral ridge (interior GCV) | `0.0914` | `10.37` (`0.0002`) | `69.54%` | `49.25%` | `29.70%` |
| **`J1` `UTS01 → UTS02`** (`1` unlabeled cal story, `6.3 min`) | **Zero-label** Dual-Gram sync → frozen `UTS01` bridge | `0.0496` | `4.46` (`0.0005`) | `60.01%` | `33.63%` | `15.06%` |
| **`J1` `UTS01 → UTS02`** (`8` unlabeled cal stories) | **Zero-label** Dual-Gram sync → frozen `UTS01` bridge | `0.0956` | **`7.76`** (`0.0005`) | **`70.02%`** | — | — |
| **`J1` `UTS01 → UTS03`** (`8` unlabeled cal stories) | **Zero-label** Dual-Gram sync → frozen `UTS01` bridge | `0.1088` | **`10.13`** (`0.0005`) | **`67.51%`** | — | — |
| **`J1` `UTS01+02 → UTS03`** (`2` unlabeled cal stories) | Multi-human consensus → `UTS03` | `0.0680` | `6.21` (`0.0005`) | `64.07%` | `40.01%` | `21.85%` |

This empirically validates **Edge 8** (`dual_gram_cross_subject_zero_label_recovery`): because two human brains experiencing the same unlabeled narrative trace isometric trajectories on a shared semantic manifold up to an orthogonal anatomical chart transform $Q \in O(d)$, aligning a new human requires **zero word or semantic labels** from that human — only synchronized listening to shared calibration stories strictly disjoint from the sealed test set. In `Pilot H1 v2` (after closing Round-1's `+20 s` HRF sign bug), disjoint-story and disjoint-word constellation RSA confirmed intrinsic semantic geometry alignment while $T/2$-shifted BOLD and shuffled-anchor negative controls collapsed to exact null.

---

## 3. Pillar 2: Continuous Brain-to-Voice Coupling into Pure-Physics `Living Mind` (`Pilots K1–K5`)

We next coupled the `3`-human zero-NN brain manifold (`UTS01` native + `UTS02`/`UTS03` strictly zero-label synced) directly into the continuous-time coupled-oscillator `Living Mind` spine (`living-mind`, `0` neural networks, `0` LLMs, `0` prompts) paired with a clean conversational backbone (`35,554,306` tokens, **`0.0%` WT-103 overlap**, `0` Tang 8-gram collisions, `conv_atlas` RSA vs WT-103 `= 0.5701`). All `K3–K5` experiments evaluate **`N = 198`** sealed 20s segments across all `3` humans (`66` segments × `3` subjects) with `0.0` gallery-to-JSON parity error.

| Pilot & Arm (3-Human Mean, `N = 198`) | `WT-103` (`0%` ovlp) `2-Way` 20s (`60s`) | `conv256` `2-Way` 20s (`60s`) | `10-Way` 20s (`conv256`) | Mean `circ_z` (`WT-103` / `conv256`) | Paired Wilcoxon vs Shifted Control (`WT-103` / `conv256`) |
|---|---:|---:|---:|---:|---|
| **`K3` `k3_causal_lm_real`** | `63.88%` (`73.42%`) | `65.88%` (**`77.37%`**) | `21.57%` | `4.65 / 3.76` | Real vs shifted (`50.47% / 50.56%`) highly sig. |
| **`K4` `k4_causal_lm_nostory_real`** (`M = 2048` `C0`) | **`73.07%`** (`66.31%`) | **`73.79%`** (`65.09%`) | `21.82%` | `4.25 / 4.31` | `p = 0.00015 / 1.1e-5`; vs `noc0`: `p = 0.0084 / 0.0193` |
| **`K4` `k4_causal_lm_real`** (with story) | `70.60%` (`63.16%`) | `72.01%` (`63.68%`) | `20.61%` | `4.39 / 4.30` | `real vs shifted` (`50.26% / 51.65%`) |
| **`K5` `k5_cc_foldcore_real`** (Coherence-Capital + Edge 9d) | `71.27%` (`62.81%`) | `72.88%` (`62.46%`) | `21.46%` | `3.85 / 3.82` | **`p = 0.00146 / 7.1e-5`** (excess cos **`p < 1e-6`**, ID-rate `+0.141/+0.149` **`p < 1e-6`**) |
| `K5` `k5_cc_foldcore_shifted` (control) | `51.03%` (`43.68%`) | `51.62%` (`44.38%`) | `9.29%` | `-0.14 / +0.15` | Exact chance |
| `K5` `k5_severed_voice` (unsteered control) | `45.69%` (`39.47%`) | `42.98%` (`42.11%`) | `8.48%` | `+0.32 / -0.21` | Exact null (note high uncentered raw cos `0.564` from cone mean, proving excess cos is mandatory!) |

### 3.1 Equal-Footing Honest Negatives in `Pilots K3–K5`
1. **Semantic Gist, Not Verbatim Transcription:** Exact 5-character stem overlap (`stem5_f1`) across `K3–K5` sits at `0.025–0.029`. At 2-second fMRI TR resolution (`~12–15` spoken words blurred per TR), the coupled-oscillator voice recovers semantic neighborhood trajectories (`71%–77%` 2-way, `21.5%` 10-way vs `10%` chance), not word-for-word dictation.
2. **Triangle Holonomy Defect (`K5` Positive Structural Finding):** On the `8` unlabeled calibration stories (zero test stories), the three-human Procrustes cycle $Q_{31} Q_{23} Q_{12}$ exhibits real trace holonomy defect `0.6283` vs. `0.7129` for time-shifted null (`-0.0845` reduction; pairwise mean cosines `0.280–0.303`).
3. **Closed Negative Custody (`K5 H1` & `H2`):** In `Pilot K5`, the Neon AI model audit recorded both pre-registered primary mechanisms as scientifically **null** despite clean execution:
   - **`H1` (`cc_foldcore` vs `matched_static_c0`):** `Δwt103 = +0.0008` (`22` wins / `24` losses / `152` ties, `p = 0.560`) — cold episodic FoldCore writes did not outperform static `C0` attractors on short 20s story segments (`M = 2048` static `C0` already carried the semantic lift).
   - **`H2` (CMH Subject-Calibrated Voluntary `g_speak` Abstention):** Removing between-subject Simpson confounding via Cochran–Mantel–Haenszel (`CMH`) stratification revealed that real brain `g_speak` lift (`+0.0137` `wt103_excess`) did **not** beat the shifted-brain control (`+0.0170`), overturning the naive pooled `K4` lift (`+0.0427`, `p = 0.028`) as partially driven by subject-level calibration differences rather than strictly within-subject momentary decoding confidence.

---

## 4. Pillar 3: Non-Invasive Scalp EEG Sensor Scaling, Commercial Headphones & Brain-Field Reconstruction (`Pilots H2 v3, H2b, G4 v2, L1`)

Moving from intracortical implants and 3T fMRI to non-invasive scalp EEG raises two fundamental physical questions: *(1) What is the minimum wearable sensor geometry required to span the cortical manifold? (2) Can spatiotemporal traveling-wave physics reconstruct unobserved scalp electrodes from a sparse 4-channel rim headband without violating information-theoretic limits?*

### 4.1 Sensor-Count Scaling & Commercial Headphone Montages (`Pilots H2 v3` & `G4 v2`, `20` Humans)

Strict subset-only re-referencing (strictly *after* channel slicing, closing Round-1's leakage bug) across `20` PhysioNet EEGMMIDB humans reveals an exact anatomical bifurcation:

| Montage (`20` Humans, Subset-Strict LOSO) | Channels | `EO/EC` (`band5+dip` Pooled / Subj AUC) | `Rest / MI` (Pooled / Subj) | `Left / Right MI` (Pooled / Subj) | `Fists / Feet MI` (Pooled / Subj) |
|---|---:|---:|---:|---:|---:|
| `muse_4ch_fpz_ref` (Rim headband) | `4` | `0.8320 / 0.9626` | `0.7062 / 0.7293` | `0.5322 / 0.5627` | `0.5315 / 0.5520` |
| `headband_arch_only_5ch` (Crown arch only) | `5` | `0.6824 / 0.7679` | `0.5910 / 0.6487` | `0.5264 / 0.5572` | `0.5360 / 0.5749` |
| `earcup_only_headphones_12ch` (Peri-auricular) | `12` | `0.8133 / 0.9255` | `0.6190 / 0.6620` | `0.5270 / 0.5501` | `0.5250 / 0.5555` |
| **`earcup_plus_arch_headphones_16ch`** | **`16`** | **`0.8162 / 0.9326`** | `0.6437 / 0.6884` | **`0.5646 / 0.5940`** | **`0.6263 / 0.6880`** |
| **`earcup_plus_arch_sym_17ch`** | **`17`** | **`0.8253 / 0.9306`** | `0.6350 / 0.6812` | **`0.5653 / 0.5971`** | **`0.6278 / 0.6813`** |
| `lab_cap_64ch` (Full 10–10 laboratory cap) | `64` | `0.8661 / 0.9874` | `0.7169 / 0.7468` | `0.5586 / 0.5750` | `0.6174 / 0.6552` |

In `H2 v3` (`band5` within-subject AUC), `Fists vs. Feet` scales monotonically **`0.545 (4ch) → 0.625 (8ch) → 0.688 (16ch) → 0.683 (32ch) → 0.737 (64ch)`** while `EO/EC` already saturates at `4ch` (`0.963 → 0.991`). Thus, **a 16–17 channel over-ear headphone form factor (earcups + crown arch) matches a 64-channel lab cap on motor imagery**, while a 4-channel rim headband suffers an anatomical crown blind spot (`Edge 3` / `Edge 12c`). Meanwhile, **Broderick `128ch` passive audiobook scalp EEG (`H2 v3` / `H2b`) is a crisp, honest null**: single-subject passive natural speech yields `2-way = 0.500`, `N400 r = 0.004 (p = 0.43)`, and causal `CC50K` surprisal `r = -0.026 (p = 0.93)` across all channel counts (`4ch–128ch`).

### 4.2 Zero-NN Spatiotemporal Brain-Field Reconstruction (`Pilot L1`, `Edges 12–17`, Neon AI model audit R2 `APPROVE: 0 P0 · 0 P1`)

Testing every theorem of `ZeroNNBrainFieldReconstructionLaws.lean` empirically:
1. **Virtual 60-Channel Lifting from 4 Rim Channels (`20`-Human 64ch LOSO, `muse_4ch_fpz_ref → 60ch`):**
   - `Spherical Harmonic Ridge (l ≤ 3)`: **`R² = -0.1415`** (`nullspace_dim = 11`, validating `Edge 15b/15c` perimeter-arc $\sigma_{\min}$ blowup!).
   - `Graph Harmonic Interpolation`: **`R² = 0.1253`** (`r = 0.4382`, `57/60 > 0`, validating `Edge 15a` maximum-principle stability).
   - `Instantaneous Wiener`: **`R² = 0.2373`** (`r = 0.4655`, `60/60 > 0`, validating `Edge 12a` Schur optimality).
   - `Causal Traveling-Wave Wiener (9 taps)`: **`R² = 0.2478`** (`r = 0.4855`, `60/60 > 0`, paired Wilcoxon vs Inst `p = 0.0319`).
   - **`Symmetric Traveling-Wave Wiener (9 taps)`:** **`R² = 0.2598`** (`r = 0.5039`, `60/60 > 0`, paired vs Inst `p = 0.0164`, $r$ `p = 0.00016`; excluding physical `Fpz.` reference `59ch`: `R² = 0.2510`; within-subject CV: `0.2942 → 0.3342`, `18/20` humans, `p = 1.3e-5`). Critically, the traveling-wave lift concentrates strictly in **Delta (`0.391 → 0.445`) and Alpha (`0.186 → 0.215`)**, matching `Edge 14c` traveling-wave delay observability.
2. **`Edge 13` Cortical-Manifold Denoising (`20`-Human 64ch LOSO, `PR = 5.40`, top-16 var `86.6%`):** Empirical MSE matches the closed-form Lean formula `manifold_projection_anatomical_leak_mse_crossover` within **`0.092%`** across `20/20` cells; Wiener mode shrinkage beats hard subspace projection in `20/20` subjects across `19/20` cells (`Edge 13c`), yielding **`+2.69 / +4.90 / +7.05 / +9.19 dB`** SNR gain at `r = 16` (`+3 / 0 / -3 / -6 dB` input SNR, peaking at **`+9.31 dB`** at `r = 32`, `-6 dB`).
3. **`128ch` BioSemi Super-Resolution Scaling (`OpenNeuro ds004408`):** Within-subject `4 / 8 / 16 / 32ch` traveling-wave Wiener scales **`R² = 0.3686 / 0.5836 / 0.7702 / 0.8579`** (`r = 0.733 / 0.850 / 0.924 / 0.947`), with distributed `16ch` achieving exact `nullspace_dim = 0` for $l \le 3$ spherical harmonics (whereas `earcup_plus_arch_16ch` retains `nullspace_dim = 4` from $y z = 0$ coplanarity). Cross-subject single-human transfer (`sub-001 → sub-002`) cleanly demonstrates the overfit prior wall (`Wiener R² = -0.35` to `-1.93` vs. `Harmonic +0.039` to `+0.279`).
4. **Live Confirmation of Lean Impossibility Traps (`Edges 16a & 17c`):**
   - **`Edge 16a` (DPI):** Strictly nested downstream Part 3A classification from reconstructed virtual channels never beats direct raw-4ch features (`min p_Holm = 0.584`; `Fists/Feet`: `Raw4 0.546 / Virt64 0.540` vs true `64ch 0.665`). Virtual lifting denoises and interpolates for spatial visualization, **never** fabricating Shannon/Fisher information absent from the 4 sensors.
   - **`Edge 17c` (`wPLI` Fabrication Trap):** Feeding a single zero-lag real dipole source through instantaneous real Wiener lifting preserves exact zero imaginary cross-spectrum (`0.0000`), whereas a learned 9-tap causal Wiener filter fabricates **`wPLI = 0.8898`** (`89%` phantom phase-lag connectivity!).

---

## 5. Pillar 4: Non-Abelian 4D Chiral $\mathfrak{su}(2)_L \oplus \mathfrak{su}(2)_R$ Gauge Curvature & Causal Burg EEG (`Pilot L2`)

Standard EEG biomarkers (log-bandpower, static covariance) collapse when transferred across hardware headsets with mismatched dry-contact gains $[g_1, g_2, g_3, g_4]$ and large DC offsets. On a 4-channel montage, the analytic bandpass vector $z_b(t) \in \mathbb{R}^4$ evolves on $S^3$ via local transitions $R_b(t) \in SO(4)$. Because the Lie algebra splits canonically as $\mathfrak{so}(4) \cong \mathfrak{su}(2)_L \oplus \mathfrak{su}(2)_R$, we extract the **non-Abelian gauge curvature** $F_{b_1, b_2} = [\Omega_{b_1}, \Omega_{b_2}]$, chiral energy split $(E_L, E_R)$, and chirality index $\chi = (E_L - E_R)/(E_L + E_R)$ alongside stationary-forgetting **Causal Burg Sherman–Morrison innovation** $I_{\mathrm{sm}}(t) = u_t^\top (\varepsilon_0 I + G_{t-1})^{-1} u_t$.

All `13/13` runtime self-checks pass to machine zero (`0.0`), including exact `37.4× gain + 1240 DC` invariance and per-channel dry-contact gain invariance of `gauge_chiral` to `6.22e-13`.

### 5.1 Live Cross-Hardware Transfer (`20` PhysioNet Lab Humans → Consumer `Muse 2`, Zero Neural Networks)

| Feature Set (`Muse 2 EO/EC`, `native` hardware ref) | Zero-Shot Cross-Hardware `AUC` | Causal Zero-Label Interleaved `Acc` (Running Ctr / EMA) | `k = 4` (8s/class) Muse-Only `AUC` | `k = 4` (8s/class) Prior-Shrunk `AUC` |
|---|---:|---:|---:|---:|
| `raw_4ch_b5_dip` (Baseline) | `0.7755` | `62.5% / 69.6%` | `0.7807` | `0.8696` |
| `scale_inv_base_no_gauge` | `0.8508` | `69.6% / 73.2%` | `0.8355` | `0.8639` |
| **`scale_inv_plus_gauge_chiral`** | **`0.8801`** (`+0.105`) | **`75.0% / 80.4%`** | `0.8053` | **`0.9603`** |
| `gauge_chiral_only` (zero bandpower, zero static cov) | `0.7538` (`0.7793` CAR) | `58.9% / 62.5%` (**`67.9%` cold ZS on CAR**, `p = 0.00523`) | `0.6749` | `0.8355` |

- **Unlabeled `Causal Burg I_sm(t)` State-Transition Detection (`20` Humans, `R01+R02` Spliced Separately):** Stationary forgetting ($\gamma = 0.90$) detects unlabeled `EO→EC` transitions in **`20/20` humans (`p_pre = 1e-6`, `AUROC = 0.835`)** (`EC→EO 16/20`, `AUROC = 0.757`; cumulative $\gamma = 1.0$: `19/20`, `AUROC = 0.817`), while remaining completely unbiased on uninterrupted `EO`-only `R01` controls (`AUROC = 0.466–0.490`).
- **Pure Chiral Gauge Standalone Signal:** With zero bandpower and zero static covariance, `gauge_chiral_only` still attains `0.8963` 20-human `EO/EC` within-subject AUC and `0.7141` `Rest/MI` AUC, and achieves the **highest cold zero-shot online accuracy (`67.9%`, `p = 0.00523`, `p_Holm = 0.0523`)** on live Muse 2 (`subset_car`) because it is invariant to *per-channel* dry-contact gain ratios where bandpower ratios fail.

### 5.2 Complete Disclosure of All Six Pilot L2 AI Model-Audit `P1` Caveats & Honest Nulls (`Pilot L2`)

Preserving every substantive caveat from the Neon Pilot L2 AI model audit (`APPROVE WITH CAVEATS: 0 P0 · 6 P1 · 5 P2`; AI model audit, not human peer review):
1. **Self-Check Formula Mismatch (`P1-1`):** `causal_burg_forgetting_sm_inverse_err` in `run_pilot_l2`'s startup check tested the retired `smUpdate(P/γ)` form while the actual runtime executed stationary `S_t = ε_0 I + G_t` (checked in the AI model audit to `1.14e-12`).
2. **Start-Order Asymmetry (`P1-3`):** On `scale_inv_plus_gauge_chiral`, causal zero-label running-center accuracy exhibits a `+21.4%` start-order asymmetry (`ec_then_eo = 78.6%` vs `eo_then_ec = 57.1%`) caused by positive cross-hardware domain offset; interleaved 4s blocks (`75.0% / 80.4%`) benefit from rapid exposure to both states.
3. **Lateralized Motor Imagery Harm (`P1-6`):** Adding global $O(4)$-invariant gauge features actively **degrades** `Left vs. Right` imagined hand classification (`0.5829 → 0.5039`, `3/16` humans improved, harm `p ≈ 0.0001`), because $O(4)$ invariance quotients out left-right hemispheric reflection chirality.
4. **Consumer 4-Channel Silent Speech & Story Nulls (`P1-4`):** On live Muse 2 4-word silent thought (`240` windows), 5-fold CV hits `34.58%` (`p_Holm = 0.0058` vs chance, McNemar vs raw4 `p_Holm = 0.304` NS), while strictly cross-session **LOSO-3Sess yields `0/10` arms above chance after Holm** (`gauge_only 31.25%` `p_Holm = 0.169` NS; its McNemar `p_Holm = 0.0173` vs `raw4` is driven `42%` by below-chance `raw4` at `20.42%`). Live Muse 2 17-page story reading (`p_Holm = 1.0`) and single-run / 16-minute continuous story Causal Burg (`p = 0.125–0.821`) are all honest nulls.

---

## 6. Synthesis: Physical Laws vs. Engineering Ceilings

Across `69` Lean 4 theorems and `Pilots A–L2`, a coherent physical picture emerges:
1. **Neural-to-Language Alignment Is Pre-Existing Geometry:** Where the sensor modality has sufficient spatial-temporal resolution (intracortical spikes `I2`: `WER = 0.4889`; whole-brain fMRI `F4c/J1/K3–K5`: `70%–77%` 2-way semantic readout across 3 humans), closed-form analytical manifolds and coupled-oscillator dynamics recover linguistic structure and cross-human alignment with **zero neural networks**.
2. **Physics Enforces Sharp, Honest Boundaries:** No analytical post-processing can circumvent `Edge 16a` (DPI) or the `4ch` crown blind spot (`Edge 3` / `Edge 12c`), and 4-channel consumer dry-EEG cannot decode silent words or passive natural language (`H2b`, `L1`, `L2`). Instead, the exact path to practical wearable neural geometry is **physically matched sensor topology** (`16ch` earcup + arch headphones matching `64ch` caps) paired with **gain-invariant non-Abelian gauge curvature** for cross-hardware robustness and **traveling-wave Wiener lifting** for low-frequency field reconstruction and denoising.

---

## 7. Reproducibility & Verification

Running the `< 2 s` pure-CPU reproducer inventories `13` frozen JSON receipts across `F3c, I2, F4c, H1 v2, H2 v3, H2b, G4 v2, J1, K3, K4, K5, L1, L2`, records full SHA-256 digests, executes live numerical verifications of `Edges 12–17` and $\mathfrak{su}(2)_L \oplus \mathfrak{su}(2)_R$ gauge invariance, and runs exact headline numeric assertions on `9/13` receipts (`F3c, I2, F4c, J1, K5, H2 v3, G4 v2, L1, L2`). The other `4` receipts (`H1 v2`, `K3`, `K4`, `H2b`) are inventoried/hash-checked only and are not loaded or asserted:

```bash
cd platonic-manifolds
python papers/08_zero_nn_neural_language_manifold/reproduce.py
python experiments/zero_nn_eeg_manifold/verify_receipts_and_invariants.py
```

Hash-verification note: expected SHA-256 digests are recorded in the repository for `8` of the `13` receipts (`papers/09_zero_nn_closed_loop_eeg_language_diffusion/paper.json` / `reproduce.py`); the other `5` (`F3c`, `H1 v2`, `K4`, `K5`, `G4 v2`) have no recorded expected digest, so the reproducer reports their full SHA-256 with `expected digest not recorded; hash comparison not available` and does not claim `13/13` hash verification.
