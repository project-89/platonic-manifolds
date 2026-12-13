# Zero-NN Brain-to-Language Manifold Geometry: Vertical-Gauge Fluent Generation, 4-Modality EEG Prior Transfer, and Closed-Loop Phase-Space Text Diffusion

**Author:** Michael Sharpe (Project 89 / Coherence Lattice)  
**Date:** December 13, 2026  
**Status:** Self-Contained Working Manuscript (Ready to Polish for Preprint)  
**Repository:** `project-89/platonic-manifolds` (`experiments/zero_nn_eeg_manifold/`, `Pilots A–L2` and `K6–K10c`)  
**Lean 4 Formal Spine:** `project-89/Foundation` (`9` Rung-0 BCI/Brain-Language modules covering **`Edges 1–27`**, **`152` formal theorems/lemmas** [`69` in `Edges 1–17` + `83` in `Edges 18–27`], `0 sorry`, axioms $\subseteq$ `[propext, Classical.choice, Quot.sound]`)  
**Audit Trail:** `41` verbatim independent Cold Adversarial Audit reports preserved in `experiments/zero_nn_eeg_manifold/audits/`  
**Portable Brain Prior Artifact:** `experiments/zero_nn_eeg_manifold/prebuilt_manifolds/unified_zero_nn_brain_prior_v1.npz` (`102.8 KB`, `zero_muse2_data_baked_in = True`)

---

## Abstract

Contemporary brain–computer interfaces (BCIs) and neural-to-language decoders rely overwhelmingly on deep neural networks trained via backpropagation on large subject-specific corpora, yielding opaque black boxes that break under hardware swaps, sensor drift, and non-stationary noise. We present a self-contained physical, mathematical, and empirical investigation of an alternative thesis: **neural activity and natural language share pre-existing, geometrically coupled manifolds** recoverable analytically through coupled-oscillator dynamics, non-Abelian gauge invariants, Wiener/Schur information geometry, and Legendre vertical-gauge transport — with **zero neural networks, zero backpropagation, and zero stochastic gradient descent** anywhere in the brain prior, coupler, oscillator, synchronization tracker, phase-space diffusion controller, or crystallization latch.

Every constructive law and every physical obstruction is first formalized in Lean 4 (**`Edges 1–27`**, `152` machine-checked theorems/lemmas across `9` modules, `0 sorry`) and then evaluated across four public human neural datasets — Kunz et al. (*Cell* 2025) intracortical inner speech, Tang et al. (`ds003020`) 3-human whole-brain story fMRI, PhysioNet 20-human `64ch` EEGMMIDB, and OpenNeuro `ds004408` Broderick `128ch` natural-speech EEG — plus live 4-channel dry-contact consumer Muse 2 recordings:

1. **Intracortical Inner Speech & Cross-Human Semantic Alignment (`Pilots I2, F4c, J1, K6`):** Coupling our pure-physics 2-substate articulatory decoder with the zero-NN `Wave 14A` coupled-oscillator language engine lowers strictly causal online word error rate on `100` held-out imagined sentences (`Kunz T12`) to **`WER = 0.4619`** (`Word F1 = 0.6293`, **`20/98` novel exact**, `42/100` within-1-word, zero-LLM `CC50K` 4-way QA **`54/100`**, $p = 5.59 \times 10^{-10}$), outperforming published neural baselines (`RuxyTrace E2E CoT` `0.5037`, `Full Lattice CoT` `0.4816`) with zero neural weights. On 3-human whole-brain fMRI (`4` sealed test stories), native zero-NN decoding reaches **`75.86%` 2-way** (`52.47%` 4-way, $z = 12.26$), and strictly **zero-label** Dual-Gram alignment (`Edge 8`) transfers across unseen humans at **`67.5%–70.0%` 2-way** ($z = 7.76–10.13$).
2. **Multi-Fiber Vertical-Gauge Fluent Brain-to-Voice (`Pilot K7`, `Edge 23`):** Naive global semantic tilting breaks grammar (`extPPL = 1041.6`). Partitioning the vocabulary into a frozen closed-class syntactic skeleton (`Fiber 0`, pointwise invariant $q(v) = p(v)$) plus `128` open-class vertical fibers governed by an exact Legendre KL-budget solver slashes 3-human (`N = 198`) external perplexity **19×–30×** (`1041.6 → 34.1–54.8`, median `26.0–38.8`, `0.000–0.005` syntax glitches, `max_skeleton_kl = 2.78e-16`) while retaining **`69.1%–72.5%` 3-human mean 2-way (`71.7%–76.6%` pooled)** vs. `50.2%–50.4%` shifted brain control.
3. **4D Chiral Gauge EEG, Parity-Odd Lateralization Cure & Real-Time Drift Sync (`Pilots L1, L2, K6, K8, K9`, `Edges 12–17, 22, 24–25`):** Gain- and DC-invariant (`< 2e-11`) 4D chiral $\mathfrak{su}(2)_L \oplus \mathfrak{su}(2)_R$ gauge curvature lifts live cross-hardware Muse 2 `EO/EC` zero-shot **`AUC = 0.7755 → 0.8801`**, causal online `80.4%`, and `k = 4` (8s/class) **`AUC = 0.9603`**; `Edge 22` proves why $SO(4)$-even invariants harmed lateralized motor imagery and cures `20`-human `Left/Right MI` (`0.5039 → 0.5874`, $p_{\mathrm{Holm}} = 0.0017–0.0172$) via parity-odd currents. Anchor-gated dual-timescale `CLR` (`Edge 25`) cures `56s` dwell-time erasure (`0.747 → 0.962` on `64ch`; `0.685 → 0.896` on `4ch`) and recovers from catastrophic coordinate-mixing **`150°` full-$SO(D)$ drift + `2σ` offset** (`0.108 → 0.962` `64ch`; `0.193 → 0.845` `4ch`).
4. **Portable 4-Modality Zero-NN Brain Prior, Closed-Loop Phase-Space Diffusion & Swappable Verbalizers (`Pilots K10, K10b, K10c`, `Edges 26–27`):** Compiling PhysioNet `20`-human HD-EEG, Broderick native `512 Hz` `128ch` speech EEG, 3-human Procrustes-aligned Tang fMRI, and Kunz T12 into a single **`102.8 KB` zero-Muse-leak prior** lifts live Muse 2 `k = 4` (`8s/class`) balanced accuracy from `0.6989` (Muse-only) to **`0.8467` (`AUC = 0.9416`)** (real-window McNemar median $p = 0.0391$), drives closed-loop blind `CLR` crystallization to **`94.2%` commit rate at `97.7%` precision** (vs. `26.5%` static frozen `dK/dt = 0` control and `3.2%` [`r = 4`] / `0.0%` [`r = 8`] pure white noise), passes **`4/4` Holm-4** paired tests across `N = 20` independent PhysioNet humans, and locks **`24/24` (`100%`)** unseen-story diffusion trajectories in `9.25` ticks (vs. `18/24`, `11.38` ticks baseline, $p_{\mathrm{Holm2}} = 0.0040$). Swapping quarantined pure-NumPy frozen static (`dK/dt = 0`) verbalizers confirms exact `Edge 23d` perplexity scaling (`467.5` `Wave 14A` → `111.1` `GPT-2 124M` → **`78.9 / 58.6`** `Qwen2.5-0.5B BOS`) while uncovering an essential geometric wall: over-sharp instruction/code-heavy LLMs (`Qwen2.5 no-BOS`, base `12.1 PPL`) collapse into memorized STEM/LeetCode attractors (`WT-103 2w = 0.5326`), whereas 100% Zero-NN **`Wave 14A`** retains the strongest semantic fidelity (`0.6504`, $p_{\mathrm{Holm3}} = 0.0060$).

All negative results, passive scalp-EEG semantic speech nulls, hybrid simulation boundaries, and finite-sample limits are documented on equal footing in Section 6.

---

## 1. Epistemic Contract & Lean-First Formal Spine (`Edges 1–27`)

### 1.1 Standing Philosophy & Six-Tier Evidence Classification

Every mechanism in the brain-side and coupling pipeline is constructed analytically from coupled-oscillator physics on living lattices ($dK/dt \neq 0$, governed by canonical `Spine.clr` and Coherence Capital $C = I_\phi \cdot \rho$) with **zero neural networks, zero backpropagation, and zero learned gradient weights**. Frozen open-weights language models (`GPT-2 124M`, `Qwen2.5-0.5B`) appear **strictly in Section 5.3 as quarantined static ($dK/dt = 0$) fluency readout harnesses** loaded via pure-NumPy `safetensors` (`zero torch/transformers`) solely to test the Lean `Edge 23d` perplexity scaling law.

Every claim in this manuscript declares one of four explicit operational evidence tiers:
- **`PROVEN (Lean 4)`** — Machine-checked by the Lean 4 kernel (`0 sorry`, axioms $\subseteq$ `[propext, Classical.choice, Quot.sound]`). Proves the mathematical law under stated hypotheses, not hardware runtime compliance.
- **`ALGEBRAIC IDENTITY`** — Runtime invariant verified to float64 precision ($\le 10^{-11}$).
- **`MEASURED (Audited)`** — Reproducible empirical measurement on real human neural recordings with frozen JSON receipts and archived verbatim independent Cold Adversarial Audits.
- **`HYBRID SIMULATION (Disclosed)`** — Closed-loop evaluations pairing real human EEG votes with real out-of-sample Tang fMRI semantic target vectors; explicitly distinguished from live blind EEG-to-open-text decoding.
- **`FALSIFIED / NULL`** — Refuted hypotheses, passive scalp-EEG semantic nulls, and negative audit outcomes preserved permanently on equal footing.

### 1.2 The 9-Module, 152-Statement Lean 4 Formal Spine (`Edges 1–27`)

Prior to running empirical pilots, we formalized both the constructive mechanisms and the fundamental information-theoretic obstructions across nine Lean 4 modules in `foundation/Foundation/Rung0_Substrate/` (`0 sorry`, `0` custom axioms):

| Lean 4 Module (`Foundation/Rung0_Substrate/`) | Edges | Formal Stmts | Core Mathematical Laws & Obstructions Proved | Audit Status |
|---|---:|---:|---|---|
| **`ZeroNNBCIFailureEdgeTheorems.lean`** | `1–7` | `35` | Berger unit-sphere mode collapse; SPD congruence sensor-gain cancellation; lead-field kernel blind spot; unconstrained `CLR` capture & class-share guard; high-$D$ kNN hubness; pre-norm Goldilocks corridor; block z-score label-shift threshold breach. | `PASS (R3)` |
| **`ZeroNNBCISpeechAndCouplingLaws.lean`** | `8–11` | `16` | Dual-Gram $O(n)$ orthogonal invariance & exact zero-label cross-human recovery (`Edge 8`); global homothety angle invariance & **Edge 9d** cold-bath thermal interference wall; stationary-forgetting Sherman–Morrison innovation & $\mathrm{PR}$ Coherence-Capital bounds. | `PASS (0 P0/P1/P2)` |
| **`ZeroNNBrainFieldReconstructionLaws.lean`** | `12–17` | `18` | Exact Schur-complement Wiener optimality & blind-spot span (`Edge 12`); orthonormal manifold denoising & Wiener-vs-hard-projection dominance (`Edge 13`); traveling-wave delay-embedding rank lift (`Edge 14`); discrete harmonic max principle (`Edge 15`); **Edge 16a** Fisher DPI & **Edge 16c** exact cross-human prior-shrinkage crossover; **Edge 17c** CAR invariance & lagged `wPLI` fabrication trap. | `APPROVED (0 P0/P1/P2)` |
| **`ZeroNNAsymmetricBrainLanguageLaws.lean`** | `18–22` | `22` | Asymmetric cross-modal split-Wiener dominance (`Edge 18a`); syntactic zero-tax invariance (`Edge 18b`); multi-human pooling semantic mode unlock (`Edge 18c`); exact PoE temperature/floor bounds (`Edge 19–21`); **Edge 22** $SO(4)$-even chiral parity invariance & bilateral parity-odd lateralization currents (`bilateral_parity_odd_lateralization_currents_in_so4`). | `APPROVED (R2)` |
| **`ZeroNNFiberGaugeFluencyLaws.lean`** | `23` | `4` | Multi-fiber vertical gauge conservation & pointwise frozen skeleton identity $q(v) = p(v)$ (`Edge 23a`); Pythagorean multi-fiber KL chain rule with exact zero skeleton tax (`Edge 23b`); Legendre KL-budgeted existence, uniqueness, optimality & single-step PPL ceiling (`Edge 23c`); autoregressive sequence perplexity ceiling $\mathrm{PPL}(q) \le e^\kappa\,\mathrm{PPL}(p)$ (`Edge 23d`). | `APPROVED (R2)` |
| **`ZeroNNPhaseSpaceBrainManifoldCouplingLaws.lean`** | `24` | `5` | Coupled phase-space observer contraction & dynamic SNR gain (`Edge 24a`); canonical `CLR` coupling survival over frozen bridges (`Edge 24b`); bidirectional closed-loop reafferent-cut stability & echo elimination (`Edge 24c`); active perturbational interferometry Fisher gain over passive EEG (`Edge 24d`). | `APPROVED (R2)` |
| **`ZeroNNAnchorGatedRealtimeSyncLaws.lean`** | `25` | `4` | Anchor-gated dual-timescale sync vs. ungated fast-EMA dwell erasure (`Edge 25a`); sentence-anchor Procrustes identifiability & A-optimal SNR law (`Edge 25b`); synced fiber-gauge steering efficiency & misalignment tax (`Edge 25c`); closed-loop clause-anchor confirmation Bhattacharyya contraction (`Edge 25d`). | `APPROVED (R2)` |
| **`ZeroNNClosedLoopPhaseDiffusionLaws.lean`** | `26` | `41` | Open-loop echo divergence vs. damped closed-loop spherical phase diffusion (`Edge 26a`); multi-axis union-bound convergence ceiling (`Edge 26b`); strictly blind canonical `CLR` crystallization latch fail-closed survival vs. supercritical locking (`Edge 26c`); personal FoldCore anisotropic whitening dominance over stateless frozen readout (`Edge 26d`). | `APPROVED (R2)` |
| **`ZeroNNUnifiedBrainPriorAndPolarityRandomizationLaws.lean`** | `27` | `7` | Blind randomized probe-polarity ($\pi_{j,t} \sim \mathrm{Unif}(\{-1,+1\})$) exact bias annihilation & unbiased second-moment statistic (`Edge 27a`); inverse-variance precision fusion strict variance reduction across modalities (`Edge 27b`); strict `CLR` trajectory monotonicity & diffusion speedup under improved single-round accuracy (`Edge 27c`). | `APPROVED (R2)` |
| **Total Formal Spine** | **`1–27`** | **`152`** | **`0 sorry` · `0` custom Lean axioms · verified against `AXIOM_ALLOWLIST.txt`** | **All Cold-Audited** |

---

## 2. Pillar I: Foundational Neural-Manifold Alignment & Non-Invasive EEG Physics

To make this manuscript fully self-contained, we synthesize the strongest verified results spanning invasive inner speech, whole-brain fMRI, and non-invasive scalp EEG — incorporating the new `Pilot K6` pure-physics `Wave 14A` and `Edge 22` parity upgrades atop the Paper 08 baseline (`sharpe2026paper08`).

### 2.1 Strictly Causal Zero-NN Intracortical Inner Speech (`Kunz T12`, `Pilots I2 & K6`)

On `100` held-out imagined (pure inner speech) sentences from participant `T12` (`98` strictly novel vs. training; `Kunz et al., Cell 2025`), all feature centering is strictly causal online (running past bins with train-prior shrinkage $N_0 = 300$), and all hyperparameters are locked on a disjoint `40`-sentence training-only validation split. Upgrading `Pilot I2`'s 2-substate articulatory LDA oscillator decoder with a validation-locked convex Product-of-Experts (`lam_w14a = 0.30`) into our pure-physics `Wave 14A` coupled-oscillator language engine (`Pilot K6 Part B`, **zero neural weights, zero LLM prompts**) yields a new zero-NN state of the art:

| Arm / Method (`Kunz T12`, `100` Held-Out Imagined Sentences) | Causality | Neural Weights | LM PPL | WER $\downarrow$ | Word F1 $\uparrow$ | Exact (`Novel/98`) | Within-1-Word | `CC50K` 4-Way QA (`2-Way`) | `CC50K` Binom $p$ |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `I2` Primary (2-substate articulatory LDA + train-360 LM) | Causal Online | **0** | `16.64` | `0.4889` | `0.6163` | `16` (`15/98`) | `38` | `52/100` (`72/100`) | `6.58e-09` |
| **`K6` `Wave 14A` Convex PoE (val-locked `λ = 0.30`)** | **Causal Online** | **0** | **`11.11`** | **`0.4619`** | **`0.6293`** | **`21` (`20/98`)** | **`42`** | **`54/100` (`74/100`)** | **`5.59e-10`** |
| `K6` `Wave 14A` Only (zero Kunz LM, `ε = 0.02`) | Causal Online | **0** | `15.26` | `0.5135` | `0.5895` | `14` (`14/98`) | `40` | `49/100` (`68/100`) | `1.99e-07` |
| `K6` Negative Control (shuffled `Wave 14A` prior) | Causal Online | **0** | `233.28` | — | — | (`3/98`) | — | — | Null collapse |
| *Published Neural Ref:* `RuxyTrace E2E CoT` | Neural Batch | Millions | — | `0.5037` | — | `21` | — | `62/100` (`82/100` LLM) | — |
| *Published Neural Ref:* `RuxyTrace Full Lattice CoT` | Neural Batch | Millions | — | `0.4816` | — | `20` | — | `68/100` (`77/100` LLM) | — |

Key verified result: **zero-NN articulatory geometry + pure-physics `Wave 14A` PoE cuts causal online WER to `0.4619`** (`-2.70` percentage points below `I2`, `-4.18` pp below neural `RuxyTrace E2E CoT`, and `-1.97` pp below neural `Full Lattice CoT`) while improving zero-LLM semantic QA to `54/100` 4-way (`74/100` 2-way, neutral derangement null `24.3% / 49.2%`).

### 2.2 Whole-Brain Semantic Geometry & Zero-Label Cross-Human Sync (`Tang ds003020`, `Pilots F4c & J1`)

On OpenNeuro `ds003020` (`4` sealed test stories `sweetaspie`, `againstthewind`, `myfathershands`, `thetiniestbouquet`; `0` straddling segments; train-only locked `trim = 5` TRs; within-story circular shift with zero cross-story wrap):
- **Native `UTS01` (`24` train stories, interior-GCV spectral ridge into zero-NN `CC50K`):** **`75.86%` 2-way**, **`52.47%` 4-way**, **`31.18%` 10-way** (`tr_ccos = 0.1462`, circ-shift $z = 12.26$, $p = 0.0002$).
- **Strictly Zero-Label Cross-Human Sync (`Edge 8`, `Pilot J1`):** Aligning unseen humans `UTS02` and `UTS03` onto `UTS01`'s frozen semantic bridge using **zero word or semantic labels** from the new human (only `8` shared unlabeled calibration stories disjoint from test) achieves **`70.02%` 2-way** ($z = 7.76$) on `UTS02` and **`67.51%` 2-way** ($z = 10.13$) on `UTS03` — directly validating that independent human brains trace isometric semantic trajectories up to an orthogonal anatomical chart transform $Q \in O(d)$.

### 2.3 Non-Invasive Scalp EEG: Traveling-Wave Lifting, 4D Chiral Gauge & `Edge 22` Parity Cure (`Pilots L1, L2, K6`)

Moving from invasive arrays and 3T fMRI to dry non-invasive scalp EEG across `20` PhysioNet EEGMMIDB humans, `128ch` Broderick EEG, and live `4ch` consumer Muse 2 recordings reveals three crisp physical laws:

1. **Sensor Scaling & Traveling-Wave Brain-Field Reconstruction (`Pilots H2 v3 & L1`, `Edges 12–17`):**
   - `16ch`/`17ch` commercial earcup + arch headphone layouts match full `64ch` laboratory caps on motor imagery (`Fists/Feet` `0.626/0.688` vs. `64ch` `0.617/0.655`), whereas `4ch` rim headbands suffer a proven crown blind spot (`0.545`).
   - Traveling-wave Wiener delay lifting (`4ch → 60ch` LOSO across `20` humans) boosts brain-field reconstruction monotonically from harmonic interpolation (`R² = 0.1253`) → instantaneous Wiener (`0.2373`, `60/60` electrodes $> 0$) → causal wave (`0.2478`, $p = 0.0319$) → **symmetric wave (`0.2598`, $r = 0.5039$, $p = 0.0164$)**; cross-human `Edge 13` manifold denoising matches the closed-form Lean MSE law within **`0.092%`** (`+2.69` to `+9.31 dB` SNR gain); within-subject `128ch` super-resolution scales **`R² = 0.369 → 0.584 → 0.770 → 0.858`** (`4/8/16/32ch`).
2. **4D Chiral $\mathfrak{su}(2)_L \oplus \mathfrak{su}(2)_R$ Gauge Curvature & Cross-Hardware Muse 2 Transfer (`Pilot L2`):**
   - Replacing amplitude-dependent features with `360D` hardware-gain and DC-offset invariant (`err ≤ 2e-11` under `37×` gain + `1240 µV` DC shift) 4D chiral gauge curvature $F_{ij}$ lifts live cross-hardware Muse 2 `EO/EC` zero-shot **`AUC = 0.7755 → 0.8801`**, strictly causal zero-label interleaved online accuracy to **`80.4%`**, and `k = 4` (`8s/class`) prior-shrunk **`AUC = 0.9603`** (vs. `0.8053` Muse-only), while stationary-forgetting Causal Burg innovation detects unlabeled `EO→EC` transitions in **`20/20` humans (`AUROC = 0.835`, $p = 10^{-6}$)**.
3. **Resolving the Lateralized Motor-Imagery Paradox (`Edge 22`, `Pilot K6 Part C`):**
   - In `Pilot L2`, adding global 4D chiral gauge curvature *harmed* `20`-human lateralized `Left vs. Right Hand` motor imagery (`0.5829 → 0.5039`), an honest negative preserved in Paper 08.
   - Lean **`Edge 22`** explains the exact group-theoretic cause: an improper bilateral hemisphere swap $P_{LR} \in O(4) \setminus SO(4)$ ($\det P_{LR} = -1$) exchanges the chiral sectors $\mathfrak{su}(2)_L \leftrightarrow \mathfrak{su}(2)_R$, making symmetric $SO(4)$-even invariants **strictly blind to left–right lateralization** (`edge22a_so4_even_chiral_only = 0.4511`, `P_LR_inv_err = 0.0`).
   - Restoring exact parity-odd lateralization currents (`P_LR_flip_err = 0.0`) inside a parity-split dual-GCV manifold cures the drop cleanly while further improving `EO/EC`:

| Feature Representation (`20` Humans, `4ch` Rim LOSO, `Pilot K6 Part C`) | Dim | `EO / EC` Subj AUC | `Rest / MI` Subj AUC | **`Left / Right MI` Subj AUC** | Holm-Corrected $p$ (`L/R MI` vs. `L2`) |
|---|---:|---:|---:|---:|---:|
| `scale_inv_base_no_gauge` (no gauge) | `179` | `0.9555` | `0.7363` | `0.5829` | — |
| `L2_scale_inv_plus_gauge_chiral` (even-dominated) | `360` | `0.9636` | `0.7474` | `0.5039` *(blind!)* | Reference |
| `edge22a_so4_even_chiral_only` (strictly $P_{LR}$-even) | `85` | `0.6484` | `0.6282` | `0.4511` | — |
| `edge22c_so4_odd_plus_symlag` (strictly $P_{LR}$-odd) | `120` | `0.6203` | `0.5664` | **`0.5807`** | `p_Holm = 0.0028` vs. even-only |
| `scale_inv_plus_edge22c_odd` | `299` | `0.9536` | — | **`0.5818`** | **`p_Holm = 0.00171`** |
| **`edge22_parity_split_dual_gcv` (even + odd split)** | **`427`** | **`0.9675`** | — | **`0.5874`** | **`p_Holm = 0.01716`** |

---

## 3. Pillar II: Vertical-Gauge Fluent Brain-to-Voice Generation (`Pilots K6 & K7`, `Edge 23`)

A central barrier in early pure-physics brain-to-voice decoding (`Pilots K3–K6`) was the **fluency–fidelity tradeoff**: applying a global semantic energy tilt $\exp(\beta\,e_{\text{brain}}(v))$ across the entire vocabulary produced strong semantic grounding (`73.44%` 3-human mean 2-way, `79.30%` 3-human pooled in `K6`) at the cost of shattered grammatical prose (`ext_mkn4_ppl = 1041.64`, median `799.43`).

### 3.1 Exact Multi-Fiber Vertical Gauge Conservation (`Edge 23a–23d`)

Lean module `ZeroNNFiberGaugeFluencyLaws.lean` (`Edge 23`) proves that semantic steering and syntactic fluency can be **geometrically decoupled** by decomposing the token distribution $p(v)$ over a fiber bundle $\pi: \mathcal{V} \to \mathcal{F}$ consisting of a frozen closed-class syntactic skeleton (`Fiber 0`: determiners, auxiliaries, prepositions, pronouns, punctuation) and `128` open-class vertical syntactic fibers (`cid128` spectral clusters):
$$q_\beta(v) \;=\; p(\pi(v)) \cdot \frac{p(v \mid \pi(v))\,\exp(\beta\,e_{\text{brain}}(v))}{\sum_{u \in \pi^{-1}(\pi(v))} p(u \mid \pi(v))\,\exp(\beta\,e_{\text{brain}}(u))}, \qquad e_{\text{brain}}|_{\text{Fiber } 0} \equiv 0.$$

Four exact theorems hold identically at every autoregressive slot:
1. **Pointwise Frozen Syntactic Skeleton (`Edge 23a`):** $q_\beta(v) = p(v)$ identically for every closed-class token $v \in \text{Fiber } 0$, and every fiber marginal mass $Q(f) = P(f)$ is exactly conserved.
2. **Pythagorean KL Decomposition (`Edge 23b`):** $D_{\mathrm{KL}}(q_\beta \| p) = D_{\mathrm{KL}}(Q \| P) + \sum_f P(f)\,D_{\mathrm{KL}}(q_\beta(\cdot|f) \| p(\cdot|f))$, with the skeleton term $D_{\mathrm{KL}}(Q \| P) \equiv 0$.
3. **Legendre KL-Budget Existence & Optimality (`Edge 23c`):** Given any per-slot fluency budget $\kappa > 0$, there is a unique inverse temperature $\beta^*(\kappa) \ge 0$ maximizing expected brain energy subject to $D_{\mathrm{KL}}(q \| p) \le \kappa$.
4. **Uniform Autoregressive Perplexity Ceiling (`Edge 23d`):** Across an entire generated trajectory of length $L$, the expected cross-entropy perplexity obeys the exact multiplicative bound:
$$\mathrm{PPL}_{\mathrm{CE}}(q, p) \;\le\; e^{\kappa}\,\mathrm{PPL}(p).$$

### 3.2 Empirical Breakthrough Across 3 Humans (`Pilot K7`, `N = 198` Sealed Segments)

Evaluating bit-identical `Wave 14A` pure-physics generation across all `3` Tang humans (`UTS01` native + `UTS02`/`UTS03` strictly zero-label synced; `N = 198` sealed 20s segments; `0.0%` WT-103 overlap; `Edge 20b/c` Strike Depression `u = 0.65, α = 0.12`):

| Arm (`Pilot K7`, 3-Human Mean & Pooled, `N = 198`, Zero NNs) | `WT-103 2w` (3h Mean) | `WT-103 2w` (3h Pooled) | `ext_mkn4_ppl` Mean (Median) | Syntax Glitches | `max_skeleton_kl` | `max_fiber_marg_err` |
|---|---:|---:|---:|---:|---:|---:|
| `k6_baseline_global_tilt_b3p2` (unconstrained tilt) | `0.7344` | `0.7930` | `1041.64` (`799.43`) | `0.0202` | — | — |
| `k7_fiber128_kl_k1p0_beam6` (`κ = 1.0`, `128` fibers) | `0.6906` | `0.7166` | **`34.14` (`26.01`)** | **`0.0000`** | `< 1e-15` | `< 1e-15` |
| **`k7_fiber128_kl_k2p0_beam6` (`κ = 2.0`, `128` fibers)** | **`0.7051`** | **`0.7324`** | **`54.77` (`38.83`)** | **`0.0051`** (`0.0` pooled) | **`2.78e-16`** | **`4.44e-16`** |
| `k7_fiber128_kl_k3p5_beam6` (`κ = 3.5`, `128` fibers) | `0.7245` | `0.7655` | `100.86` (`79.82`) | `0.0152` | `< 1e-15` | `< 1e-15` |
| `k7_shifted_brain_f128_k2p0_beam6` (time-shifted control) | `0.5038` | `0.4900` | `55.40` (`42.50`) | `0.0101` | `< 1e-15` | `< 1e-15` |
| `k7_severed_voice_beam6` (unsteered prior control) | `0.4918` | `0.4918` | `16.07` (`16.75`) | `0.0000` | `0.0` | `0.0` |

**Headline result:** `Edge 23` multi-fiber vertical gauge cuts external perplexity **19×–30×** (`1041.6 → 34.1–54.8`) and eliminates deterministic syntax glitches (`0.000–0.005`), holding `max_skeleton_kl = 2.78e-16` while preserving `70.5%–72.5%` 3-human mean (`73.2%–76.6%` pooled) 2-way semantic fidelity (`50.4%` shifted control). Honest note: `stem5_f1` remains `0.048` (semantic gist, not verbatim transcription), and `Wave 14A`'s own internal expected CE perplexity (`~254` severed → `~367–467` steered) directly sets the `Edge 23d` multiplicative base ceiling — motivating Section 5.3's verbalizer swap.

---

## 4. Pillar III: Phase-Space EEG Coupling & Anchor-Gated Real-Time Sync (`Pilots K8 & K9`, `Edges 24–25`)

To bring non-invasive EEG into real-time interaction with the Living Mind oscillator manifold, three dynamical pathologies must be solved analytically: (i) static snapshot loss of phase dynamics, (ii) closed-loop reafferent echo & endogeneity bias, and (iii) online drift vs. dwell-time erasure.

### 4.1 Phase-Space Observer Coupling & Efference-Copy Echo Cancellation (`Pilot K8`, `Edge 24`)

1. **Dynamic Phase-Space Gain on Live Muse 2:** Feeding 4-channel consumer Muse 2 `EO/EC` into a coupled complex oscillator phase-space observer lifts ROC AUC from **`0.8178` (`Static_Snapshot_Cov`) → `0.8978` (`LivingMind_PhaseSpace_Observer`) / `0.9044` (`±0.008`, 20-seed label-blind `LivingMind_PhaseSpace_CLR`)**.
2. **Forensic OpenNeuro `ds004408` Alignment Audit:** Forensic timestamp auditing exposed why naive Broderick `sub-001` TRFs fail (`r = -0.009`): `sub-001` EEG files carry exact-integer truncated durations with variable `+7.9s` to `+23.3s` excess over audio, whereas `sub-002/004/005` maintain consistent `+3.3s..+5.2s` offsets (`sub-002` `6/6` positive runs, `r = +0.063`).
3. **Closed-Loop Reafferent Cut (`Edge 24c–24d`):** On hybrid real-EEG drives (`4 Hz` Broderick `sub-002 TP9` and `10 Hz` Muse 2 `TP9`) with simulated closed-loop feedback gain $g$, naive zero-delay recursive least squares suffers severe closed-loop endogeneity bias; inserting `4.0 s` (`256` ticks) of open-loop instrumental white dither ($\sigma = 0.30$) enters the `Edge 24c` stability corridor cleanly before closing the loop and eliminates reafferent echo even at zero delay.

### 4.2 Anchor-Gated Dual-Timescale Sync & Catastrophic `150°` Drift Recovery (`Pilot K9`, `Edge 25`)

Ungated fast online EMA trackers suffer **`Edge 25a` dwell-time erasure**: whenever a user holds one cognitive state for tens of seconds, an ungated fast tracker mistakes the user's sustained intent for baseline drift and subtracts it out. Conversely, frozen bridges collapse completely when the headset is reseated or rotates.

Across all **`20` PhysioNet humans** under counterbalanced `56 s` chronological dwell blocks (`EO→EC` and `EC→EO`) AND under genuine coordinate-mixing **`150°` full-$SO(D)$ drift + `2σ` offset**:

| Condition (`20` PhysioNet Humans, Counterbalanced `56 s` Dwell, `Pilot K9 Part A`) | Montage | Frozen Phase-Space | Ungated FastEMA / BlindOja `CLR` | **Anchor-Gated Dual-Timescale `CLR`** |
|---|---|---:|---:|---:|
| Clean `56 s` chronological dwell (`EO↔EC`) | `64ch` | `0.9483` | `0.7474` *(dwell erasure!)* | **`0.9615`** (`k = 2`) |
| Clean `56 s` chronological dwell (`EO↔EC`) | `4ch` rim | `0.8872` | `0.6850` *(dwell erasure!)* | **`0.8962`** (`k = 2`) |
| **Catastrophic `150°` full-$SO(D)$ drift + `2σ` offset** | `64ch` | `0.1082` *(collapsed)* | `0.3836` | **`0.8718` (`k = 2`) / `0.9616` (`k = 4`)** |
| **Catastrophic `150°` full-$SO(D)$ drift + `2σ` offset** | `4ch` rim | `0.1931` *(collapsed)* | `0.3853` | **`0.7695` (`k = 2`) / `0.8451` (`k = 4`)** |

On live `Wave 14A` fiber-gauge steering under `150°` drift (`Pilot K9 Part C`, `66` sealed Tang segments):
- **Fail-Closed Safety:** `Frozen_Drifted_LiveCLR_FailClosed` detects drift blindly (`c_blind` subcritical), drops coupling $\kappa_{\mathrm{eff}} \to 0$, and falls back cleanly to uncorrupted prose (`254.6` expected CE PPL, `0.0` skeleton KL, `0.5026` severed) instead of emitting drifted garbage (`516.2` PPL static gain).
- **A-Optimal Anchor Recovery (`Edge 25b`):** `48` A-optimal sentence/word anchors (`cond = 639.9` vs. `2713.4` clustered) restore live semantic steering to **`0.5543–0.5727`** (`conv256 0.5669–0.5781`, vs. `0.6028 / 0.6091` undrifted ceiling and `0.5198` clustered).
- **Honest Null Disclosure (`K9 Part B1`):** Direct within-session 5-sentence reading on a single `4ch` Muse 2 session (`2` reps × `5` sentences) remained underpowered (`5-way acc = 0.40`, `2-way = 0.675`, permutation $p = 0.106–0.268$).

---

## 5. Pillar IV: Closed-Loop "Reading-as-Writing" Diffusion, 4-Modality Brain Prior & Swappable Verbalizers (`Pilots K10, K10b, K10c`)

The central UX and physics insight of our later arc is that **continuous open-loop streaming of noisy scalp EEG into text fails both physically and experientially**: reading your own misdecoded words immediately perturbs your scalp signal, creating runaway cognitive echo chambers. Instead, we formulate non-invasive brain-to-language generation as **two-timescale closed-loop phase-space text diffusion** ("Reading-as-Writing"):
1. **Fast inner phase settling (`Wave 30` on $S^{15}$):** A calm draft phrase (or single glowing word at the cursor in Phase 4) sits stationary on screen while the user reads it and provides sequential feedback ticks.
2. **Blind randomized probe polarity (`Edge 27a`):** Each probe flips polarity $\pi_{j,t} \sim \mathrm{Unif}(\{-1, +1\})$, mathematically annihilating *any* constant classifier threshold offset ($\mathbb{E}[\pi_{j,t}\,v_t] = 0$ identically at chance $p = 0.50$).
3. **Strictly blind canonical `CLR` crystallization latch (`Edge 26c`):** Accumulating the unbiased U-statistic $c_t = \frac{1}{r}\sum_j \frac{S_{j,t}^2 - t}{t(t-1)}$ (or spherical $S^3$ order-parameter U-statistic in Phase 4) drives the living coupling $K_{t+1} = \mathrm{clamp}(K_t + \eta_K[\tilde{c}_t R_0(K_t) - 2K_t/r_c])$. On noise or unaligned streams, $\mathbb{E}[c_t] = 0$, $K_t$ stays subcritical, and the draft **never commits**; on genuine resonance, $K_t$ crosses $K_{\mathrm{lock}}$, crystallizing the text and advancing the cursor.

### 5.1 Fail-Closed Blind `CLR` Latch & Polarity Randomization (`Pilot K10`, `Edge 26`)

| Source & Rank (`Pilot K10 Part B`, Blind Randomized Polarity $\pi_{j,t}$) | Single-Round $p_{\mathrm{bal}}$ | Static `T = 6` False Commits | **Living `CLR` Commit Rate** | **Living `CLR` Precision \| Commit** | **Living `CLR` False Commits** | Mean Ticks to Lock |
|---|---:|---:|---:|---:|---:|---:|
| Real Live Muse 2 `4ch EO/EC` (`r = 4`) | `0.7667` | `0.3217` | **`0.7367`** | **`0.9095`** | **`0.0667`** | `9.88` |
| Real Live Muse 2 `4ch EO/EC` (`r = 8`) | `0.7667` | `0.4867` | **`0.8450`** | **`0.8166`** | `0.1550` | `9.84` |
| PhysioNet `20`-Human `4ch` (`r = 4`, per-subj) | — | `0.3958` | `0.5667` | **`0.7591`** | — | — |
| PhysioNet `20`-Human `64ch` (`r = 4`, per-subj) | — | `0.2963` | `0.6862` | **`0.7831`** | — | — |
| **Hard Boundary: 50-Perm Shuffled Muse 2 (`p ≈ 0.50`, `r = 4`)** | `0.4886` | **`0.8970`** *(catastrophic)* | `0.0437` | — | **`0.0300`** | — |
| **Hard Boundary: 50-Perm Shuffled Muse 2 (`p ≈ 0.50`, `r = 8`)** | `0.4886` | **`0.9823`** *(catastrophic)* | `0.0193` | — | **`0.0137`** | — |
| *Diagnostic:* Raw Unrandomized Shuffled (`π ≡ +1`, no flip) | `0.4886` | — | — | — | **`0.1740`** *(bias leak!)* | — |

This empirically proves both sides of **`Edge 26c` & `Edge 27a`**: blind `CLR` slashes shuffled-noise false commits from `89.7%–98.2%` down to `1.4%–3.0%` (and `3.2%` at `r = 4` / `0.0%` at `r = 8` on pure white noise), while omitting polarity randomization (`π ≡ +1`) leaks `17.4%` false commits from raw classifier threshold bias.

### 5.2 Unified 4-Modality Zero-NN Brain Prior (`102.8 KB`) & Closed-Loop Speedup (`Pilot K10b`, `Edge 27`)

We compiled four heterogeneous public neural modalities into a single portable, strictly **zero-Muse-leak** artifact (`prebuilt_manifolds/unified_zero_nn_brain_prior_v1.npz`, **`102.8 KB`**):
1. **Modality 1:** PhysioNet `20`-human `64ch → 4ch` rim HD-EEG (`1,120` windows, `360D` chiral gauge + `4` canonical axes + `L1` causal `4→64` Wiener lift).
2. **Modality 2:** Broderick `ds004408` native **`512 Hz`** `128ch → 4ch` natural-speech EEG (`64 Hz` post-resample Nyquist strictly above `44 Hz` low-gamma; fused via `Edge 27b` inverse-variance precision fusion).
3. **Modality 3:** 3-human `O(16)` Procrustes-aligned + `Edge 27b` precision-fused Tang fMRI semantic subspace (`fmri_3human_fused_V4`, `48` A-optimal FoldCore anchors, strictly excluding the `4` sealed test stories).
4. **Modality 4:** Kunz `T12` `16D` orthogonalized inner-speech articulatory/semantic reference basis.

Verified algebraic invariants: **`0.0`** roundtrip reload error, **`1.96e-11`** invariance under `37×` hardware gain + `500 µV` DC offset, and **`4.66e-15`** invariance under improper $O(360)$ coordinate rotations (`Gate 18`).

#### Cross-Hardware Live Muse 2 & `N = 20` Independent-Human Speedup (`Pilot K10b Part B`, `r = 4`)

| Cohort & Arm (Label-Blind Random Stream Permutations; Zero Muse 2 in Prior) | Single-Round AUC | Single-Round $p_{\mathrm{bal}}$ | `CLR` Commit Rate | `CLR` Precision \| Commit | False Commits | Capped Ticks |
|---|---:|---:|---:|---:|---:|---:|
| **Live Muse 2 (`4ch`, `n = 46–60`, `20` random perms):** | | | | | | |
| `K10_SingleSession_Baseline` (`48s/class`, no prior) | `0.8311` | `0.7667` | `0.6983` | `0.9332` | `0.0467` | `11.10` |
| `MuseOnly_NoPrior_LivingCausalEMA_k4` (`8s/class`) | `0.7830` | `0.6989` | `0.4183` | `0.8207` | `0.0750` | `12.40` |
| `UnifiedPrior_ZeroShot_CausalOnline_k0` (**`0s` cal!**) | `0.8620` | `0.7937` | `0.8050` | `0.9358` | `0.0517` | `10.54` |
| **`UnifiedPrior_Edge16c_LivingCausalEMA_k4` (`8s/class`)** | **`0.9416`** | **`0.8467`** | **`0.9417`** | **`0.9770`** | **`0.0217`** | **`9.54`** |
| *Static Control:* `UnifiedPrior_Edge16c_StaticFrozen_k4` (`dK/dt = 0`) | `0.9584` | `0.6739` | `0.2650` *(stalled!)* | `0.7484` | `0.0667` | `13.03` |
| *Safety Control:* `FailClosed_PureWhiteNoise` (`r = 4` / `r = 8`) | `0.4872` / `0.4899` | `0.5051` / `0.4894` | `0.0350` / **`0.0000`** | — | **`0.0317` / `0.0000`** | `13.86` / `14.00` |
| **`N = 20` Independent PhysioNet Humans (`4ch` LOSO, `r = 4`):** | | | | | | |
| `EO/EC` Within-Subject No-Prior (`k = 4`) | `0.9404` | `0.8742` | `0.9158` | `0.9623` | — | `9.63` |
| **`EO/EC` Unified Prior (`Edge 16c` + Living EMA)** | **`0.9589`** | **`0.9009`** | **`0.9458`** | **`0.9830`** | — | **`9.41`** |
| `Rest/MI` Within-Subject No-Prior (`k = 4`) | `0.6868` | `0.6440` | `0.2742` | `0.5531` | — | `12.83` |
| **`Rest/MI` Unified Prior (`Edge 16c` + Living EMA)** | **`0.7383`** | **`0.6889`** | **`0.3921`** | **`0.7165`** | — | **`12.31`** |

Three rigorous statistical conclusions stand out:
1. **Genuine Living-Lattice Separation (`dK/dt ≠ 0` vs. Frozen `dK/dt = 0`):** On live Muse 2 (`k = 4`), the static frozen control retains high rank-order AUC (`0.9584`) yet stalls catastrophically at `26.5%` commits (`p_bal = 0.6739`) due to cross-hardware threshold drift, whereas Living Causal EMA (`d(center)/dt ≠ 0`) unlocks **`94.2%` commits at `97.7%` precision**.
2. **Real-Window Muse 2 Inference (`n = 46` held-out windows):** `UnifiedPrior (k = 4)` beats `MuseOnly (k = 4)` decisively on real window-level bootstrap (`ΔAUC = +0.160`, 95% CI `[+0.053, +0.287]`, `99.5% > 0`) and exact McNemar test (median `p = 0.0391` across 20 random stream orders; `8.05` vs. `1.25` discordant wins).
3. **`N = 20` Independent Humans (`4/4` Holm-4 Pass at Both `r = 4` and `r = 8`):** Across `20` independent PhysioNet humans, the Unified Prior beats within-subject `k = 4` on **`4/4` pre-registered Holm-4 paired Wilcoxon endpoints** at `r = 4` (`EO/EC` faster ticks `16–2–2`, $p_{\mathrm{Holm4}} = 0.00118$; `EO/EC` higher AUC `15–4–1`, $p_{\mathrm{Holm4}} = 0.0175$; `EO/EC` higher cosine `17–3–0`, $p_{\mathrm{Holm4}} = 0.00118$; `Rest/MI` higher AUC `17–3–0`, $p_{\mathrm{Holm4}} = 0.00067$) and again **`4/4`** at `r = 8` ($p_{\mathrm{Holm4}} \le 0.0175$).

#### End-to-End Closed-Loop Text Diffusion Speedup (`Pilot K10b Part C`, `24` Unseen Tang Segments — Hybrid Simulation)

Pairing real OOS Tang `UTS01` semantic targets (`24` unseen segments across all `4` sealed test stories) with real `4ch` Muse 2 `EO/EC` blind-polarity feedback ticks (`Wave 14A` Zero-NN renderer):
- **`K10_SingleSession_Baseline` (`48s/class`):** `18/24` (`75.0%`) CLR-locked, `10.50` ticks among locked (`11.38` capped), `cos@5 = 0.7366`, `cos@lock = 0.9467`.
- **`UnifiedPrior_ZeroShot_k0` (`0s` cal!):** **`22/24` (`91.7%`)** locked, `9.32` ticks (`9.71` capped, `-1.67` ticks vs. baseline, $p_{\mathrm{Holm2}} = 0.0283$), `cos@5 = 0.7906`.
- **`UnifiedPrior_Edge16c_LivingCausalEMA_k4` (`8s/class`):** **`24/24` (`100.0%`)** locked, **`9.25` ticks** (`-2.13` ticks vs. baseline, 95% CI `[+1.04, +3.17]`, **`p_Holm2 = 0.0040`**), `cos@5 = 0.8203`, `cos@lock = 0.9650`.
- *Static Frozen Control (`k = 4`, `dK/dt = 0`):* Only `9/24` (`37.5%`) locked (`12.42` capped ticks, `cos@5 = 0.5457`).

### 5.3 Swappable Static Verbalizer Scaling & The Sharp-Prior Attractor Wall (`Pilot K10c`, `Edge 23d`)

Because the brain diffusion trajectory lives purely on the invariant 16D manifold $S^{15}$, any language generator can be docked as a swappable `ReadoutAdapter` coupled strictly via `Edge 23` 128-fiber vertical gauge conservation. In `Pilot K10c`, we evaluated **three verbalizers on the exact same `24` bit-identical `K10b` trajectories** (`zero torch/transformers`; pure-NumPy `BF16 → f32` `safetensors` for `Qwen2.5-0.5B`, verified KV-cache vs. full-prefill max error `5.66e-5`, `15,291 / 16,174 = 94.54%` exact open-class fiber overlap with `Wave 14A`):

| Verbalizer (`UnifiedPrior k = 4`, `24/24` Locked, `T = 9.25`) | `WT-103 2w` (Excess) | `conv256 2w` | `expected_ce_ppl` (vs. Severed) | `realized_gen_ppl` | `max_skeleton_kl` | `p_Holm3` vs. Severed |
|---|---:|---:|---:|---:|---:|---:|
| **`Wave 14A` Zero-NN (`κ = 2.0`, 0 NN)** | **`0.6504` (`+0.0373`)** | **`0.6051`** | `467.47` (`253.89`) | `24.78` | `4.67e-16` | **`0.0060`** |
| `FrozenGPT2_124M` (`BOS`, `dK/dt = 0`, `κ = 2.0`) | `0.6014` (`+0.0167`) | `0.5815` | `111.06` (`45.98`) | `10.38` | `2.76e-16` | `0.6517` |
| **`FrozenQwen25_0p5B` (`BOS`, `dK/dt = 0`, `κ = 2.0`)** | `0.6069` (`+0.0197`) | `0.5707` | **`78.88`** (`26.00`, `-29%`) | `10.41` | `2.26e-16` | `0.4800` |
| **`FrozenQwen25_0p5B` (`BOS`, `dK/dt = 0`, `κ = 1.0`)** | `0.5924` (`+0.0174`) | `0.5670` | **`58.59`** (`26.00`, `-47%`) | **`7.21`** | `2.66e-16` | `0.5944` |
| *Ablation:* `FrozenQwen25_0p5B` (`no-BOS`, `κ = 2.0`) | `0.5326` (`+0.0093`) | `0.4891` | `33.44` (`12.11`) | `5.84` | `2.15e-16` | `1.0000` |
| *Ablation:* `FrozenQwen25_0p5B` (`no-BOS`, `κ = 1.0`) | `0.5127` (`-0.0010`) | `0.4728` | `20.12` (`12.11`) | `4.35` | `2.16e-16` | `1.0000` |

**Two critical geometric discoveries:**
1. **Exact `Edge 23d` Perplexity Scaling:** Every verbalizer obeys $\mathrm{PPL}(q) \le e^\kappa\,\mathrm{PPL}(p)$ with `max_skeleton_kl ≤ 4.7e-16`; swapping `GPT-2 124M` → `Qwen2.5-0.5B (BOS)` lowers perplexity by **29%–47%** (`111.1 → 78.9 / 58.6`, crossing our `< 80 PPL` target) while matching/edging `GPT-2` semantically (`0.6069` vs. `0.6014`, monotone progression `Severed 0.5163 → K10Base 0.5290 → ZeroShot 0.5688 → k4 0.6069`).
2. **The Over-Sharp Pretraining Attractor Wall (Honest Finding):** Unedited verbatim outputs from `PILOT_K10C_VERBALIZER_GALLERY.md` reveal why `Qwen2.5 no-BOS` (`12.1` base PPL) collapses semantically (`0.5326`): an overly sharp, code/STEM-heavy frozen LLM locks into memorized boilerplate attractors (*"I am trying to create a function in Python..."*, *"We are given an array asteroids of integers..."*) that resist bounded-KL brain steering. Meanwhile, 100% Zero-NN **`Wave 14A`** remains the strongest semantic decoder (`0.6504`, only Holm-3 winner on `n = 24`, $p_{\mathrm{Holm3}} = 0.0060$). **Implication:** Lowering pure-physics prose perplexity without STEM/code attractor collapse (`Language 4`) is strictly superior to bolting onto heavily code-skewed frozen LLMs.

### 5.4 Phase 4 Real-Time Implementation (`Muse Studio`)

To transition from offline evaluation to live human-in-the-loop experiments, we built a zero-CDN, pure-Python local workbench (`experiments/zero_nn_eeg_manifold/muse_studio/`) loading `unified_zero_nn_brain_prior_v1.npz` in `< 25 ms`:
- **Hardware Clock-Drift Notch Physics:** Live Muse 2 Bluetooth LSL streams drift off nominal `256.0 Hz` (e.g., `258.6 Hz`), mis-centering fixed narrow `60 Hz` notches on dry behind-the-ear sensors (`TP9`, `TP10`). Tracking live `actual_fs` with a `Q = 10` pre-notch cleanly rejects `220 µV` `60 Hz` mains hum (`TP9/TP10 → 24–26 µV GOOD`) while preserving `3.98e-13` `37×` gain + `500 µV` DC invariance.
- **24-Beat Story-Beat Manifold Calibration (~84s):** Presents `24` short 4–6 word story beats forming a zero-mean isotropic orthogonal frame (`±e_0..±e_3`, condition number `1.0`) on `fmri_3human_fused_V4`, analytically fitting an orthonormal `Edge 16c` projector $M_{\text{you}}: \mathbb{R}^{360} \to \mathbb{R}^4 \hookrightarrow S^{15}$ with live leave-one-beat-out 2-way AUC vs. `200`-permutation shuffled null.
- **Word-by-Word Trajectory Cursor:** Mirrors natural typing — Word 0 opens with the widest grammatical cone (`t_min = 6, K_lock = 2.05`), and each locked word narrows the prefix-conditioned next-word cone while carrying geodesic trajectory momentum (`t_min = 4, K_lock = 1.75`, verified `0/20` false locks on white noise via spherical $S^3$ U-statistic). Caching `p_clean(prefix)` once per locked word enables live `< 10 ms/tick` CPU word-by-word steering across all four swappable verbalizers (`Fast Manifold`, `Wave 14A` `6.6 ms`, `GPT-2 124M` `6.7 ms`, `Qwen2.5-0.5B` `8.4 ms`; `6/6` automated tests passing).

---

## 6. Equal-Footing Honest Negatives, Scope Boundaries & Open Questions

Preserving negative results and scope limits is mandatory for scientific integrity:

1. **Hybrid Simulation Disclosure (`K10, K10b, K10c`):** Closed-loop text diffusion benchmarks pair **real unseen Tang fMRI target vectors** (representing privately held semantic intent) with **real `4ch` Muse 2 `EO/EC` blind-polarity feedback votes** (`1D` warmer/colder scalar while `CLR` stays strictly blind to target). They prove closed-loop trajectory amplification and `Edge 23d` fluency scaling, **not** blind open-vocabulary `4ch` Muse 2 thought decoding.
2. **Passive Scalp-EEG Semantic Speech Nulls (`H2b, L1, L2, K9`):** Passive open-loop scalp EEG continues to show null direct semantic decoding at `4ch`–`128ch`: Broderick `128ch` passive speech `2-way = 0.500` (`N400 r = 0.004`), Muse 2 silent 4-word LOSO (`0/10` Holm), Muse 2 17-page story reading (`p_Holm = 1.0`), and `K9` single-sitting 5-sentence reading (`p = 0.106–0.268`).
3. **Information-Theoretic Obstructions (`Edges 16a, 17c`):** Super-resolving `4ch → 64ch` cannot create Fisher information absent from the `4ch` rim (`Edge 16a` DPI: `min p_Holm = 0.584`), and multi-tap lagged linear lifting fabricates artificial `wPLI` (`0.0000` inst → `0.8898` 9-tap, `Edge 17c`).
4. **Finite-Sample & Single-Human Scope (`K10b, K10c`):** While `K10b`'s gain over `8s` Muse-only is statistically strong on real held-out windows (McNemar median $p = 0.0391$) and replicated across `N = 20` independent PhysioNet humans (`4/4` Holm-4), the Muse 2 cohort itself is `N = 1` human (`46–60` windows), leaving wide error bars against the `48s` single-session baseline until multi-sitting reseated Phase 4 data are collected. Likewise, `K10c`'s `n = 24` segment cross-adapter differences are underpowered (`p_Holm4 ≥ 0.456`).
5. **Chronological Dwell-Time & Blink-Outlier Scope Limits (`K10, K10b`):** On un-alternated contiguous chronological blocks (`EO→EC`), ungated living EMA exhibits honest `Edge 25a` dwell degradation (`p_bal = 0.589–0.739`), proving why anchor-gating (`K9`) or randomized probe polarity (`K10/K10b`) is required in continuous use. Similarly, `K10 Part C` showed linear FoldCore whitening degrades raw broadband RMS under unrejected blink outliers (`0.710 → 0.592`), confirming blink gating must precede anisotropic whitening.
6. **Semantic Gist vs. Verbatim Dictation (`K3–K7, K10c`):** Even at 3T fMRI resolution (`2s` TR), continuous zero-NN brain-to-voice recovers semantic trajectories (`70.5%–76.6%` 2-way) rather than verbatim words (`stem5_f1 = 0.03–0.05`). High verbatim accuracy (`WER = 0.4619`) currently requires intracortical microelectrode resolution (`Kunz T12`).

---

## 7. Next Experimental Gates (Phase 4 Live Human Protocol)

With the formal spine (`Edges 1–27`), portable `102.8 KB` 4-modality zero-NN prior, verbalizer swap harness, and real-time `Muse Studio` workbench all verified and committed, three concrete falsifiable experiments remain to complete a journal-ready submission:
1. **Multi-Sitting Cross-Reseat Muse 2 Collection (`4–5` sittings):** Narrow live `N = 1` Muse 2 `95%` confidence intervals below `±5%` across independent headband reseats and multi-day drift.
2. **Live Story-Beat 4-Axis Semantic Alignment Audit:** Quantify the true bits/second of non-invasive `4ch` semantic alignment (vs. arousal/valence/N400 surprise) using `Muse Studio`'s `24`-beat LOO 2-way AUC vs. `200`-permutation null.
3. **Pure-Physics Low-PPL Prose Swap (`Language 4`):** Replace frozen `Qwen2.5-0.5B` with the pure-physics low-PPL (`< 60`) Coherence Lattice prose engine (`0` neural weights, zero STEM/code attractor collapse) to combine `Wave 14A`'s semantic controllability (`0.650+`) with sub-`80` fluency.

---

## 8. Reproducibility & Pinned Artifacts

Running `python papers/09_zero_nn_closed_loop_eeg_language_diffusion/reproduce.py` executes in `< 2 s` on CPU with zero external downloads and verifies:
1. Live algebraic identities for `Edges 22–27` (`SO(4)` parity split, `Edge 23` multi-fiber vertical gauge skeleton conservation `< 1e-14`, `Edge 24` reafferent cut, `Edge 26` spherical U-statistic unbiasedness, `Edge 27` inverse-variance precision fusion & blind polarity bias annihilation).
2. Integrity and zero-Muse-leak metadata of `experiments/zero_nn_eeg_manifold/prebuilt_manifolds/unified_zero_nn_brain_prior_v1.npz`.
3. SHA-256 digests and exact headline metrics across all `12` pinned JSON receipts (`I2, F4c, J1, L1, L2, K6, K7, K8, K9, K10, K10b, K10c`).
