# Brain-to-Language Decoding Without Neural Networks: What Closed-Form Geometry Recovers, and Where It Stops

**Author:** Michael Sharpe (Project 89 / Coherence Lattice)  
**Date:** December 14, 2026  
**Version:** Preprint Draft v0.4.0 (editorial and visual overhaul following R1/R2 independent scientific audits and narrative review; held from public portal pending owner release)  
**Repository:** `project-89/platonic-manifolds` (`experiments/zero_nn_eeg_manifold/`)  
**Formal Companion:** `project-89/Foundation` (9 Lean 4 modules, Edges 1–27: 103 named theorems / 170 public declarations, 0 `sorry`, 0 custom axioms; full ledger in Appendix A.2)  
**Portable Brain Prior:** `experiments/zero_nn_eeg_manifold/prebuilt_manifolds/unified_zero_nn_brain_prior_v1.npz` (105,300 bytes / 102.8 KB; zero Muse 2 data included)  
**Audit Archive:** 40 completed independent audit reports archived in `experiments/zero_nn_eeg_manifold/audits/` and `audits/` (details in Appendix A.4)

---

## Abstract

Modern brain-to-text decoders rely on deep neural networks trained on large subject-specific corpora. How much of brain-to-language decoding can instead be recovered with closed-form geometry — ridge regression, linear discriminant analysis, orthogonal Procrustes alignment, and coupled-oscillator dynamics — using zero neural networks, zero backpropagation, and zero gradient descent, and where does that geometry stop?

Across four public human datasets and live four-channel scalp recordings, the answer splits cleanly by signal quality. Where neural signals are rich, closed-form methods go far. On intracortical motor-cortex inner speech (100 held-out sentences), a two-substate articulatory decoder paired with our pure-physics coupled-oscillator language engine (Wave 14A) reaches 0.462 strictly causal online word error rate and 54% zero-LLM four-way semantic accuracy ($p = 5.59 \times 10^{-10}$; directional vs. 0.489 baseline, $p = 0.063$–$0.105$; higher error than published 0.14–0.33 deep RNNs). On whole-brain 3T fMRI (3 humans, 4 sealed stories), spectral ridge reaches 75.9% native two-way accuracy, orthogonal Procrustes transfers across unseen humans without word labels (66.0%–74.2%, time-shifted control 51.1%), and freezing function words under a KL budget cuts three-human external perplexity 19–30× (1041.6 to 34.1–54.8) at 69.1%–70.5% mean (71.7%–73.2% pooled) accuracy — matched by a two-class ablation.

Where signals are skull-blurred, passive scalp EEG carries no decodable semantics across 4–128 channels (45%–55%), and rotation-invariant gauge features erase left-versus-right motor imagery because bilateral hemisphere exchange is a proper $SO(4)$ rotation (repaired via parity-odd currents from 0.504 to 0.587, tying the 0.583 no-gauge baseline). We therefore redesign four-channel scalp EEG as a one-bit-per-tick confirm-to-commit loop. **[HYBRID / MC SIMULATION, N=1 pools]:** Offline resampling of 46–60 real Muse 2 eyes-open/closed windows paired with unseen fMRI targets drives a blind commit latch to 94.2% commits at 97.7% precision (0%–3.2% white noise) and locks 24/24 trajectories in 9.25 ticks (simulator-conditional $p_{\mathrm{Holm2}} = 0.0040$; adaptive centering drives the gain over a 0.958-AUC fixed-threshold control stalling at 26.5%). Exploratory swaps onto frozen GPT-2 and Qwen2.5-0.5B ($n = 24$) show null steering against severed controls ($p = 0.48$–$0.65$), whereas zero-NN Wave 14A clears zero (0.650, $p_{\mathrm{Holm3}} = 0.0060$). No live closed-loop human session has been run yet.

### Results at a Glance

| Regime & Evidence Tier | Dataset & Scope | Main Finding | Key Control, Ablation, or Boundary |
|---|---|---|---|
| **Invasive inner speech** · *MEASURED (Audited)* | Kunz et al. T12 microelectrodes (100 held-out imagined sentences, $N = 1$) | 0.4619 causal online WER; 20/98 novel exact; 54/100 zero-LLM 4-way QA ($p = 5.59 \times 10^{-10}$) | Directional vs. 0.4889 base (Wilcoxon $p = 0.105$, McNemar $p = 0.063$); published deep RNNs reach 0.14–0.33 WER |
| **Whole-brain fMRI & zero-label sync** · *MEASURED (Audited)* | Tang et al. 3T fMRI (3 humans, 4 sealed test stories) | 75.86% native 2-way ($z = 12.24$); zero-label cross-human sync 74.17% / 66.00% via 8 unlabeled stories | Shifted calibration negative control collapses to 51.09% / 51.18% |
| **Syntax-preserving text steering** · *PROVEN (Lean 4) + MEASURED* | Tang et al. 3 humans ($N = 198$ segments, 0% WikiText-103 overlap) | Freezing function words cuts external perplexity 19–30× (1041.6 → 34.1–54.8) at 69.1%–70.5% mean (71.7%–73.2% pooled) 2-way | Two word classes match 128 (52.3 vs. 54.8 PPL); still 2–3× rougher than unsteered 16.1; semantic gist, not verbatim (`stem5_f1` 0.048 < severed 0.068) |
| **Passive scalp EEG & $SO(4)$ symmetry** · *PROVEN (Lean 4) + MEASURED* | Broderick 128ch, PhysioNet 20-human 64ch, consumer 4ch Muse 2 | Passive semantic speech = chance (45%–55%); eyes open/closed transfers at 0.880 zero-shot AUC (0.960 at $k = 4$); $P_{LR}$-odd repair lifts L/R MI 0.504 → 0.587 ($p_{\mathrm{Holm}} = 0.017$) | Repair ties no-gauge baseline (0.583, $p_{\mathrm{Holm}} = 1.0$) and drops Fists/Feet (0.560 → 0.511); under 150° drift, plain centroid beats adaptive CLR at $k = 2$ (0.886 vs. 0.872) |
| **Confirm-to-commit loop** · *PRELIMINARY / HYBRID MC SIMULATION* | 102.8 KB zero-Muse prior + 46–60 real Muse 2 windows ($N = 1$) + 24 unseen fMRI targets | Lifts real-window Muse $k = 4$ $p_{\mathrm{bal}}$ 0.699 → 0.847 (McNemar $p = 0.0063$); simulated commits 94.2% at 97.7% precision; 24/24 locks in 9.25 ticks ($p_{\mathrm{Holm2}} = 0.0040$) | Offline Monte Carlo resampling of $N = 1$ pools (no live human loop yet); PhysioNet alone matches fused prior (0.862 vs. 0.862); adaptive centering beats fixed-threshold static (AUC 0.958, commits 26.5%) |
| **Frozen-LLM readout swap** · *PRELIMINARY / EXPLORATORY ($n = 24$)* | Same 24 simulated trajectories via Wave 14A, GPT-2 124M, Qwen2.5-0.5B | Only zero-NN Wave 14A clears Holm-3 against own severed control (0.650, $p_{\mathrm{Holm3}} = 0.0060$); all adapters hold skeleton KL $\le 4.7 \times 10^{-16}$ | Frozen GPT-2 and Qwen2.5 show null steering ($p = 0.48$–$0.65$) and code boilerplate even with BOS; frozen receipt predates 4 committed code fixes |

---

## 1. Introduction

### 1.1 The Question

Progress in brain-to-text decoding has been driven almost entirely by deep neural networks. Intracortical recurrent neural networks now transcribe attempted and imagined speech from motor cortex at 14%–33% word error rates [willett2023speech; kunz2025inner], non-invasive transformers align magnetoencephalography (MEG) to natural speech perception [defossez2023decoding], and pretrained language models reconstruct continuous semantic narratives from functional MRI [tang2023semantic]. Yet end-to-end neural decoders are brittle across hardware changes and electrode drift, opaque about which mathematical properties of the brain signal carry information, and difficult to separate from the prior knowledge of the neural network itself.

This study asks a simpler, sharper question: **how far can closed-form physics and geometry take brain-to-text decoding without any neural networks, and where does that approach break down?**

Our motivation connects two lines of prior work. First, representational alignment research in both neuroscience and machine learning — from functional hyperalignment [haxby2011hyperalignment] and the Shared Response Model [chen2015srm] to the Platonic Representation Hypothesis [huh2024platonic] — suggests that different brains and language models often sample a shared low-dimensional geometric manifold fixed up to an orthogonal transformation. Second, Riemannian covariance geometry [barachant2012multiclass] and non-Abelian Lohe coupled-oscillator dynamics [lohe2009nonabelian] provide closed-form algebraic tools for tracking spatial curvature, phase synchronization, and adaptive coupling on curved manifolds without gradient-based training.

Rather than optimizing a single benchmark, we walk down a **neural signal-quality ladder** — from intracortical microelectrodes, to whole-brain 3T fMRI, to high-density and four-channel dry-contact scalp EEG — testing at every rung what closed-form geometry recovers, where simple ablations outperform complex adaptive rules, and where physical obstructions force a redesign of the human–machine loop.

### 1.2 Terminology and Scope

To keep the claims unambiguous for readers outside our project, we define five core terms upfront:

- **Zero neural networks ("zero-NN"):** Zero neural architectures, zero backpropagation, and zero stochastic gradient descent appear anywhere in our brain prior, decoder, alignment map, oscillator language engine, or commit latch. Zero-NN does *not* mean zero fitted parameters: closed-form ridge regression, linear discriminant analysis (LDA), orthogonal Procrustes rotations, and corpus n-gram / co-occurrence statistics are all estimated analytically from training data strictly disjoint from held-out test sets. Frozen open-weights language models (GPT-2 124M [radford2019gpt2] and Qwen2.5-0.5B [qwen2024qwen25]) appear solely in Section 5.3 as static ($dK/dt = 0$) readout controls.
- **Brain-to-text decoding:** Every language generation experiment in this paper outputs written text tokens rather than synthesized audio waveforms.
- **Wave 14A:** Our pure-physics coupled-oscillator language engine built over closed-form corpus statistics and geometric phase-space steering, with zero neural weights.
- **Coherence-Linked Resonance (CLR):** Our adaptive coupling rule ($dK/dt \neq 0$) driven by a coherence order parameter, always evaluated head-to-head against static ($dK/dt = 0$) controls and simpler non-CLR baselines such as plain anchor centroids and causal mean-centering.
- **Eyes open versus eyes closed:** A standard macroscopic visual-alpha EEG state contrast (8–12 Hz occipital rhythm) used throughout Sections 4 and 5 as a high-SNR non-semantic control task and as the empirical binary feedback signal in our offline closed-loop simulations.
- **Confirm-to-commit text refinement:** A slow, iterative closed-loop protocol in which a draft phrase sits on screen while the user reads it and supplies sequential binary scalp feedback ticks to steer and lock a vector on a 16-dimensional hypersphere ($S^{15}$). Although our repository calls this *phase-space text diffusion* by analogy to iterative refinement, it is not a neural score-based diffusion model.

Every claim in this paper carries an explicit evidence tier from a six-tier scale (`PROVEN (Lean 4)`, `ALGEBRAIC IDENTITY`, `MEASURED (Audited)`, `PRELIMINARY / EXPLORATORY`, `HYPOTHESIS`, and `FALSIFIED / RETIRED`; defined in Appendix A.1). Every constructive law and physical obstruction was formalized first in Lean 4 across nine Rung-0 modules (`Edges 1–27`, 103 named theorems / 170 public declarations, 0 `sorry`, 0 custom axioms [sharpe2026foundation]), then tested empirically with SHA-256-pinned receipts. Figure 1 maps the entire argument — separating measurements on real human recordings (top row, solid borders) from our offline hybrid Monte Carlo closed-loop simulation (bottom row, dashed borders).

![Figure 1 — Overview: Descent Down the Neural Signal-Quality Ladder and the Hybrid Confirm-to-Commit Redesign](figures/fig1_signal_ladder_and_hybrid_architecture.png)
*Figure 1. Architectural overview of the study. (A) Real human recordings across descending signal quality: intracortical microelectrodes (Section 2.1), whole-brain 3T fMRI with syntax-frozen semantic steering (Sections 2.2–3), and passive scalp EEG from 4 to 128 channels (Section 4), where passive semantic decoding collapses to chance and symmetry obstructions appear. (B) The resulting redesign pivot: an offline hybrid Monte Carlo confirm-to-commit loop (Section 5, dashed borders) coupling real unseen fMRI semantic target vectors with resampled one-bit-per-tick four-channel Muse 2 eyes-open/closed windows. No live closed-loop human session has been completed yet.*

---

## 2. Rich Signals: Closed-Form Decoding and Cross-Human Alignment

We begin at the top of the signal-quality ladder, where recording bandwidth is high enough to separate linguistic content from background noise.

### 2.1 Intracortical Inner Speech (Kunz et al., Participant T12) [`MEASURED (Audited)`]

Kunz et al. [kunz2025inner] recorded intracortical motor-cortex spiking activity during imagined (pure inner) speech from participant T12. On 100 held-out imagined sentences (98 strictly novel relative to training), we test whether a purely analytical pipeline — zero neural networks, strictly causal online feature centering using only past time bins with training-prior shrinkage ($N_0 = 300$), and all hyperparameters locked on a disjoint 40-sentence validation split — can transcribe inner speech directly.

The acoustic-articulatory front end models each phoneme with a two-substate linear discriminant oscillator. Pairing that decoder with a validation-locked convex Product-of-Experts ($\lambda = 0.30$) combining the in-domain training language model and our zero-NN `Wave 14A` coupled-oscillator language engine lowers strictly causal online word error rate from 0.4889 to **0.4619** (Table 1; Figure 2A–B).

| Arm / Method (Kunz T12, 100 Held-Out Imagined Sentences) | Causality | Neural Weights | LM PPL | WER $\downarrow$ | Word F1 $\uparrow$ | Exact (Novel / 98) | Within 1 Word | Zero-LLM 4-Way QA (2-Way) | Binom $p$ (4-Way QA) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| Articulatory LDA + training-360 LM (baseline) | Causal online | 0 | 16.64 | 0.4889 | 0.6163 | 16 (15/98) | 38 | 52/100 (72/100) | $6.58 \times 10^{-9}$ |
| **Articulatory LDA + Wave 14A Convex PoE ($\lambda = 0.30$)** | **Causal online** | **0** | **11.11** | **0.4619** | **0.6293** | **21 (20/98)** | **42** | **54/100 (74/100)** | **$5.59 \times 10^{-10}$** |
| Articulatory LDA + Wave 14A Only (no task LM, $\varepsilon = 0.02$) | Causal online | 0 | 15.26 | 0.5135 | 0.5895 | 14 (14/98) | 40 | 49/100 (68/100) | $1.99 \times 10^{-7}$ |
| Negative Control: Shuffled Wave 14A prior | Causal online | 0 | 233.28 | 0.7346 | 0.3725 | 3 (3/98) | 15 | 38/100 (67/100) | $2.75 \times 10^{-3}$ |
| *Published neural benchmark:* Kunz et al. (2025) 50-word deep RNNs* [kunz2025inner] | Multi-session neural | Deep RNN + 5-gram/LLM | — | *0.14–0.33* | — | — | — | — | — |

*\*Protocol note: Published Kunz et al. (2025) deep recurrent decoders report 14%–33% WER on the 50-word vocabulary (and 26%–54% on the 125,000-word vocabulary) across participants using multi-session neural training and large language-model rescoring, rather than single-pass causal closed-form decoding. An unpublished internal 7B neural comparison (`RuxyTrace`) evaluated under a separate LLM-judged QA metric is documented in Appendix A.3.*

Three details matter for interpreting Table 1:

1. **Clear gap below deep RNNs, strong semantic recovery above chance:** Closed-form linear-discriminant geometry recovers 20/98 novel sentences verbatim, 42/100 within one word, and 54/100 on a zero-LLM four-way semantic comprehension test ($p = 5.59 \times 10^{-10}$; neutral derangement null 24.3% four-way / 49.2% two-way). At the same time, its 46.2% WER remains substantially higher than Kunz et al.'s published 14%–33% deep RNN range, illustrating what deep nonlinear sequence modeling adds when high-SNR spiking data are plentiful.
2. **Paired language-engine improvement is directional, not significant:** Adding `Wave 14A` lowers point-estimate WER by 2.70 percentage points (19 edit-distance wins vs. 7 losses; 6 vs. 1 discordant exact matches), but does not reach statistical significance at $\alpha = 0.05$ (one-sided paired Wilcoxon $p = 0.1048$ [wilcoxon1945]; exact McNemar $p = 0.0625$ [mcnemar1947]). Both `Wave 14A` arms decisively beat the shuffled-LM negative control (Wilcoxon $p < 10^{-4}$, McNemar $p \le 4.9 \times 10^{-4}$).
3. **The articulatory front end carries genuine semantic signal on its own:** Even when the language prior is destroyed by shuffling (WER 0.7346), zero-LLM four-way QA remains significantly above the 25% chance floor (38/100, $p = 0.0027$), confirming that semantic recovery does not come solely from language-model guessing.

### 2.2 Whole-Brain 3T fMRI and Zero-Label Cross-Human Sync (Tang et al.) [`MEASURED (Audited)`]

Stepping down from invasive microelectrodes to non-invasive whole-brain 3T fMRI (OpenNeuro `ds003020` [tang2023semantic]), we evaluate three humans listening to natural stories across four strictly sealed test stories (`sweetaspie`, `againstthewind`, `myfathershands`, `thetiniestbouquet`; zero straddling segments; train-only hemodynamic trim of 5 TRs; within-story circular-shift null with zero cross-story wrap):

- **Native decoding (participant UTS01, 24 training stories):** Interior-GCV spectral ridge regression into our closed-form `CC50K` semantic space reaches **75.86% two-way**, **52.47% four-way**, and **31.18% ten-way** segment identification (mean trace cosine 0.1462; $z = 12.238$, $p = 0.0002$ floor over 5,000 circular shifts; $z = 12.257$, $p = 0.0005$ floor over 2,000 shifts).
- **Zero-label cross-human alignment (`Edge 7a/7b`):** Extending functional hyperalignment [haxby2011hyperalignment] and the Shared Response Model [chen2015srm], orthogonal Procrustes / Dual-Gram alignment [umeyama1991] rotates unseen participants `UTS02` and `UTS03` directly onto `UTS01`'s frozen semantic bridge using **zero word or semantic labels** from the new person — only 8 shared unlabeled calibration stories disjoint from the test set. Syncing into the frozen ridge bridge yields **74.17%** two-way accuracy on `UTS02` ($z = 7.565$) and **66.00%** on `UTS03` ($z = 8.425$). Double-rigid Procrustes yields **71.02%** ($z = 6.820$) and **71.99%** ($z = 8.160$), and full-cortex alignment across all 94,251–95,556 voxels (`conv256` backbone) yields **70.02%** ($z = 7.764$) and **67.51%** ($z = 10.129$) relative to 74.50% native `UTS01` ($z = 12.676$).
- **Time-shifted calibration control:** Breaking the temporal alignment across those same 8 calibration stories collapses cross-human transfer immediately to chance: **51.09%** ($z = 0.632$) on `UTS02` and **51.18%** ($z = 1.585$) on `UTS03` (Figure 2C).

![Figure 2 — Rich Neural Signals: Closed-Form Decoding and Cross-Human Alignment](figures/fig2_rich_signal_decoding_and_alignment.png)
*Figure 2. Rich neural signal regimes (`MEASURED (Audited)`). (A) Kunz T12 intracortical inner speech word error rate (lower is better) alongside the published Kunz et al. (2025) 50-word deep RNN band (0.14–0.33, different multi-session neural protocol). (B) Zero-LLM four-way semantic QA on the same 100 sentences (higher is better), showing that the shuffled-LM control still retains 38% accuracy via the articulatory decoder. (C) Tang 3T fMRI native decoding and zero-label cross-human Procrustes transfer across 4 sealed test stories versus the time-shifted calibration null.*

---

## 3. Syntax-Preserving Semantic Steering

Decoding a semantic vector from 3T fMRI is only half the problem: turning that vector into readable prose without a neural language model exposes a sharp failure mode. When we tilt token probabilities globally by $\exp(\beta\,e_{\mathrm{brain}}(v))$ inside `Wave 14A`, three-human semantic accuracy is strong (73.44% three-human mean / 79.30% pooled two-way), but syntax collapses: external 4-gram modified Kneser–Ney perplexity (`ext_mkn4_ppl`) explodes to **1041.64** (median 799.43). Content words crowd out determiners, prepositions, and auxiliaries.

### 3.1 Freezing Function Words Under a KL Budget (`Edge 23`) [`PROVEN (Lean 4)`]

The geometric remedy is to split syntax from semantics via a fiber bundle $\pi: \mathcal{V} \to \mathcal{F}$ over the vocabulary. All closed-class function words — determiners, auxiliaries, prepositions, pronouns, and punctuation — form a **frozen syntactic skeleton** (`Fiber 0`, zero brain energy $e_{\mathrm{brain}}|_{\text{Fiber } 0} \equiv 0$). Brain energy acts strictly vertically inside open-class content fibers while preserving every fiber's total probability mass $P(f)$:

$$q_\beta(v) \;=\; p(\pi(v)) \cdot \frac{p(v \mid \pi(v))\,\exp(\beta\,e_{\mathrm{brain}}(v))}{\sum_{u \in \pi^{-1}(\pi(v))} p(u \mid \pi(v))\,\exp(\beta\,e_{\mathrm{brain}}(u))}, \qquad e_{\mathrm{brain}}|_{\text{Fiber } 0} \equiv 0.$$

Our Lean 4 module `ZeroNNFiberGaugeFluencyLaws.lean` verifies four elementary but load-bearing consequences (`Edge 23a–23d`):
1. **Pointwise skeleton invariance (`Edge 23a`):** Every closed-class token satisfies $q_\beta(v) = p(v)$ identically, and every fiber marginal $Q(f) = P(f)$ is conserved.
2. **Pythagorean KL decomposition (`Edge 23b`):** $D_{\mathrm{KL}}(q_\beta \| p) = D_{\mathrm{KL}}(Q \| P) + \sum_f P(f)\,D_{\mathrm{KL}}(q_\beta(\cdot|f) \| p(\cdot|f))$, with zero skeleton tax ($D_{\mathrm{KL}}(Q \| P) \equiv 0$).
3. **Unique Legendre KL-budget solver (`Edge 23c`):** For any feasible budget $0 < \kappa < \kappa_{\max}$ on a non-degenerate fiber, a unique temperature $\beta^*(\kappa) > 0$ attains $D_{\mathrm{KL}}(q_{\beta^*} \| p) = \kappa$ and maximizes expected brain alignment $\mathbb{E}_q[e_{\mathrm{brain}}]$ among all fiber-marginal-conserving distributions within budget $\kappa$.
4. **Exact autoregressive cross-entropy ceiling (`Edge 23d`):** Across a generated sequence of length $L$ with per-slot budget $D_{\mathrm{KL}}(q_t \| p_t) \le \kappa$,

$$\exp\!\left(\frac{1}{L}\sum_{t=1}^L \mathrm{CE}(q_t, p_t)\right) \;\le\; \exp\!\left(\frac{1}{L}\sum_{t=1}^L H(q_t)\right) \cdot e^{\kappa}.$$

### 3.2 Two Surprises in the Data and the Proof [`MEASURED (Audited)`]

We evaluated bit-identical pure-physics `Wave 14A` generation across all 3 Tang humans (`UTS01` native plus zero-label synced `UTS02` and `UTS03`; $N = 198$ sealed 20-second segments; 0.0% WikiText-103 overlap [merity2016wikitext]; Strike Depression $u = 0.65, \alpha = 0.12$). Table 2 and Figure 3 summarize the frontier.

| Arm (3 Humans, $N = 198$ Sealed Segments, Zero Neural Networks) | 2-Way Semantic (3h Mean) | 2-Way Semantic (3h Pooled) | External PPL Mean (Median) | Lexical `stem5_f1` | Syntax Glitches | Max Skeleton KL |
|---|---:|---:|---:|---:|---:|---:|
| Unconstrained global tilt ($\beta = 3.2$) | 0.7344 | 0.7930 | 1041.64 (799.43) | — | 0.0202 | — |
| 128 word classes, $\kappa = 1.0$ | 0.6906 | 0.7166 | **34.14 (26.01)** | — | 0.0000 | $< 10^{-15}$ |
| **2 word classes — ablation, $\kappa = 2.0$** | **0.7130** | **0.7734** | **52.32** | 0.0519 | 0.0253 | $< 10^{-15}$ |
| **128 word classes, $\kappa = 2.0$** | **0.7051** | **0.7324** | **54.77 (38.83)** | 0.0477 | 0.0051 | **$2.78 \times 10^{-16}$** |
| 128 word classes, $\kappa = 3.5$ | 0.7245 | 0.7655 | 100.86 (79.82) | — | 0.0152 | $< 10^{-15}$ |
| Time-shifted brain control ($\kappa = 2.0$, 128 classes) | 0.5038 | 0.4900 | 55.40 (42.50) | — | 0.0101 | $< 10^{-15}$ |
| Unsteered prior control (severed voice, $\kappa = 0$) | 0.4918 | 0.4918 | 16.07 (16.75) | **0.0683** | 0.0000 | 0.0 |

At $\kappa = 1.0$–$2.0$, vertical-gauge transport cuts external perplexity **19–30×** (from 1041.6 down to 34.1–54.8, `max_skeleton_kl` = $2.78 \times 10^{-16}$, `max_fiber_marg_err` = $4.44 \times 10^{-16}$) while holding 69.1%–70.5% three-human mean (71.7%–73.2% pooled) semantic accuracy against the 50.4% shifted-brain control. Yet the results also delivered **two illuminating detective beats**:

- **Beat #1 — Two word classes match 128:** Our 2-class ablation (frozen function words plus a single open content class) reaches 52.32 external perplexity and 71.30% mean (77.34% pooled) semantic accuracy at $\kappa = 2.0$ (and 33.28 vs. 34.14 at $\kappa = 1.0$), showing no advantage for fine-grained 128-class stratification. Almost the entire fluency rescue comes simply from **freezing function words**. Even then, steered perplexity (34–55) remains 2–3× rougher than the unsteered prior (16.1), deterministic syntax-glitch counts do not differ significantly from global tilt ($p_{\mathrm{Holm}} = 1.0$, 3/66 segments differ), and lexical stem overlap (`stem5_f1` = 0.0477–0.0519) lies *below* the unsteered floor (0.0683), confirming that 3T fMRI steering recovers **semantic gist rather than verbatim wording**. (Internal expected cross-entropy perplexity of the severed prior under beam search is 196.37, versus 253.89 under Section 5.3's greedy horizon.)
- **Beat #2 — What the KL budget guarantees, and does not:** During formal verification and audit review, we caught a subtle mathematical trap in `Edge 23d`. Because $\mathrm{CE}(q, p) = H(q) + D_{\mathrm{KL}}(q \| p)$, the proven trajectory ceiling scales relative to the **steered entropy $H(q_t)$** — *not* the unsteered prior perplexity $\mathrm{PPL}(p_t) = \exp(H(p_t))$. Whenever brain energy flattens a sharp prior — for instance, $p = (0.99, 0.01)$ tilted with energy $E = (0, 1)$ and $\beta = \ln 99$ to uniform $q = (0.50, 0.50)$ ($\kappa = 1.614$) — the realized cross-entropy perplexity is **10.0504**, violating the naive prior-relative extrapolation $e^\kappa\,\mathrm{PPL}(p) = 5.3146$ while matching the proven steered-entropy bound $e^\kappa \exp(H(q)) = 10.0504$ with equality (Figure 3B; checked numerically in `reproduce.py`). Bounding per-slot KL therefore caps divergence from the prior, but cannot prevent perplexity inflation whenever brain steering flattens an otherwise confident next-token distribution.

![Figure 3 — Syntax-Preserving Semantic Steering: Fluency–Fidelity Tradeoff and Exact KL Ceiling](figures/fig3_syntax_preserving_steering_pareto.png)
*Figure 3. Syntax-preserving semantic steering (`PROVEN (Lean 4) + MEASURED (Audited)`). (A) Three-human ($N = 198$) external fluency perplexity versus two-way semantic accuracy: freezing function words cuts perplexity 19–30× (still 2–3× above the unsteered 16.1 prior), and two word classes match 128 across every KL budget. (B) What the KL budget guarantees and does not: the proven ceiling tracks steered entropy $H(q_\beta)$ rather than prior perplexity $\mathrm{PPL}(p)$, illustrated by the exact two-token witness ($10.05 > 5.31$).*

---

## 4. Poor Signals: Passive Scalp-EEG Nulls, Symmetry Obstructions, and Drift

Moving down from 3T fMRI to non-invasive scalp EEG — PhysioNet 20-human 64-channel EEGMMIDB [schalk2004bci2000; goldberger2000physionet], OpenNeuro `ds004408` Broderick 128-channel natural-speech EEG [broderick2018electrophysiological], and live 4-channel dry-contact consumer Muse 2 recordings streamed via Lab Streaming Layer [kothe2025lsl] — changes the physics abruptly. Skull volume conduction smears cortical dipoles across centimeters, and dry consumer contacts introduce large gain, offset, and seating drift.

### 4.1 Passive Scalp EEG Carries No Decodable Semantics [`MEASURED (Audited)` + `FALSIFIED / RETIRED`]

Before designing any closed-loop interface, we tested whether our closed-form geometry could decode passive semantic speech directly from scalp EEG. **Every passive scalp-EEG semantic hypothesis failed at chance from 4 to 128 channels** (Figure 4A):

- **Broderick 128-channel natural speech:** Within-run semantic trajectory decoding scores **0.4999** two-way (`N400` correlation $r = 0.0042$), and direct surprisal decoding yields $r = -0.0259$ ($p = 0.925$; top-vs-bottom quartile AUC 0.470). Forensic timestamp auditing further uncovered an undocumented dataset quirk: Broderick `sub-001` EEG files carry exact-integer truncated durations producing variable $+7.9\text{ s}$ to $+23.3\text{ s}$ alignment drift relative to audio ($r = -0.009$), whereas `sub-002/004/005` hold consistent $+3.3\text{ s}$ to $+5.27\text{ s}$ offsets (`sub-002` recovers 6/6 positive acoustic envelope runs at $r = +0.063$).
- **Consumer 4-channel Muse 2 silent language tasks:** Silent four-word leave-one-session-out decoding clears 0/10 Holm-corrected comparisons (single-word pool balanced accuracy 0.550, precision 0.071); 17-page silent story reading yields $p_{\mathrm{Holm}} = 1.0$; and within-session five-sentence reading (2 repetitions × 5 sentences) remains underpowered and null across sessions (Session 1 static 0.40 five-way / 0.675 two-way, $p = 0.106$–$0.268$; LivingMind 0.30 / 0.55; Session 2 static 0.20 / 0.45).

These scalp nulls align with Défossez et al. [defossez2023decoding], who showed that non-invasive speech decoding succeeds substantially better with MEG than with scalp EEG. Two additional formal obstructions bound what spatial filtering can recover from a sparse headband:

- **No free Fisher information from super-resolution (`Edges 12–16`):** Across 20 PhysioNet humans, traveling-wave Wiener delay lifting from 4 rim channels to 60 unobserved scalp electrodes improves raw waveform reconstruction monotonically — from graph harmonic interpolation ($R^2 = 0.1253$) to instantaneous Wiener (0.2373, 60/60 electrodes $> 0$), causal wave (0.2478, $p = 0.0319$), and symmetric wave (**0.2598**, $r = 0.5039$, $p = 0.0164$). Within-subject 128-channel super-resolution on Broderick `sub-001` scales from $R^2 = 0.3686$ (4ch) to 0.5836 (8ch), 0.7702 (16ch), and 0.8579 (32ch), though cross-subject transfer (`sub-001 → sub-002`) is negative ($R^2 = -0.43$ to $-1.93$), and cross-human manifold denoising (`Edge 13`) matches the Lean closed-form MSE law within 0.092% (+1.23 to +9.32 dB SNR gain). Yet by the Data Processing Inequality (`Edge 16a`), linearly reconstructing unobserved scalp channels adds zero Fisher information for downstream classification (minimum $p_{\mathrm{Holm}} = 0.584$). On motor imagery (imagined fists vs. feet), 16 channels capture most of 64-channel cap performance (band-power AUC 0.6883 vs. 0.7373; offline balanced accuracy 0.6350 vs. 0.6533), whereas the 4-channel rim suffers a physical crown blind spot (0.5336 / 0.5450).
- **Lagged lifting fabricates phase coupling (`Edge 17c`):** Multi-tap temporal delay lifting creates artificial weighted phase-lag index (`wPLI` rising from 0.0000 instantaneous to 0.8898 at 9 taps), warning against naive time-delay connectivity metrics.

### 4.2 Macroscopic State Transfer and the $SO(4)$ Hemisphere-Swap Detective Story [`PROVEN (Lean 4) + MEASURED (Audited)`]

Passive scalp EEG *does* carry a robust macroscopic signal when the task modulates large-scale cortical synchrony: **eyes open versus eyes closed** (8–12 Hz visual alpha). Replacing amplitude-sensitive features with a 360-dimensional gain- and DC-offset-invariant (error $\le 2 \times 10^{-11}$ under 37× gain and 1,240 µV DC shift) four-dimensional chiral $\mathfrak{su}(2)_L \oplus \mathfrak{su}(2)_R$ gauge curvature lifts live cross-hardware Muse 2 zero-shot AUC from **0.7755 to 0.8801**, strictly causal zero-label interleaved online accuracy to **80.36%** (with a chronological start-order asymmetry: $+21.4$ percentage points for running centering [78.57% closed→open vs. 57.14% open→closed] and $+10.7$ pp for EMA [71.43% vs. 60.71%]), and four-shot ($k = 4$, 8 s/class) prior-shrunk AUC to **0.9603** (versus 0.8053 Muse-only). Stationary-forgetting Causal Burg innovation detects unlabeled transitions in 20/20 PhysioNet humans (open→closed, AUROC 0.835, $p = 10^{-6}$) and 16/20 (closed→open).

Then came an unexpected negative result preserved from our earlier work [sharpe2026paper08]: adding those same global chiral gauge features to 20-human four-channel motor imagery **collapsed Left-versus-Right Hand classification from 0.5829 down to 0.5039** (chance). Why would a representation that boosted cross-hardware alpha detection destroy lateralized motor imagery?

Lean `Edge 22` (`ZeroNNAsymmetricBrainLanguageLaws.lean`) gave the exact group-theoretic answer. Across the four-channel headband rim `(TP9=0, AF7=1, AF8=2, TP10=3)`, exchanging left and right hemispheres simultaneously is the permutation $P_{LR} = (0 \leftrightarrow 3)(1 \leftrightarrow 2)$ — a **product of two disjoint transpositions**. Its determinant is $(-1)^2 = +1$, making bilateral hemisphere exchange a **proper rotation in $SO(4)$**, not a mirror reflection. Every $SO(4)$-invariant chiral scalar — self-dual energy $E_L$, anti-self-dual energy $E_R$, and chiral asymmetry $\chi = E_L - E_R$ — is therefore identically unchanged by swapping left and right hemispheres (only an improper single-pair swap $R_{12} = (1 \leftrightarrow 2)$ with $\det R_{12} = -1$ exchanges $\mathfrak{su}(2)_L \leftrightarrow \mathfrak{su}(2)_R$ and flips $\chi \to -\chi$).

Adding exact **$P_{LR}$-odd lateralization currents** $(\Omega_{03}, \Omega_{12}, \Omega_{01}^2 - \Omega_{23}^2)$ inside a parity-split dual-GCV manifold (`flip_err = 0.0`) repairs the lost Left/Right Hand signal immediately (0.5039 → **0.5874**, $p_{\mathrm{Holm}} = 0.0172$ vs. global gauge [holm1979]; Table 3, Figure 4B). Yet the full table reveals three candid nuances:
1. The parity-split repair recovers what global gauge broke, but **does not outperform the simpler no-gauge baseline** (0.5874 vs. 0.5829, $p_{\mathrm{Holm}} = 1.0$).
2. On the medial-lateral `Fists vs. Feet` task, parity-split actually drops below the no-gauge baseline (0.5598 → 0.5108), and `Eyes Open / Closed` (0.9675 vs. 0.9636, $p_{\mathrm{Holm}} = 0.963$) is statistically flat.
3. Purely $SO(4)$-even chiral features score **0.4511** on Left/Right Hand (only 6/20 humans above 0.50) — systematically *below* chance rather than sitting at 0.500, an anti-correlation puzzle that remains open.

| Feature Representation (20 Humans, 4ch Rim LOSO) | Dim | Eyes Open / Closed AUC | Rest / MI AUC | **Left / Right Hand AUC** | Fists / Feet AUC | Holm $p$ (Left / Right) |
|---|---:|---:|---:|---:|---:|---|
| No-gauge scale-invariant baseline | 179 | 0.9555 | 0.7363 | 0.5829 | 0.5598 | Ref (no-gauge) |
| Rotation-invariant chiral gauge (even-dominated) | 360 | 0.9636 | 0.7474 | 0.5039 *(erased)* | 0.5429 | Ref (global gauge) |
| Strictly $SO(4)$-even chiral only | 85 | 0.6484 | 0.6282 | 0.4511 *(6/20 > 0.5)* | 0.4879 | Below chance |
| Strictly $P_{LR}$-odd currents + symmetric lags | 120 | 0.6203 | 0.5664 | 0.5807 | 0.5148 | 0.0028 vs. even-only |
| No-gauge base + $P_{LR}$-odd currents | 299 | 0.9536 | 0.7287 | 0.5818 | 0.5605 | 0.0017 vs. global gauge |
| **Parity-split dual-GCV (even + odd)** | **427** | **0.9675** | 0.7438 | **0.5874** | 0.5108 *(drops)* | 0.0172 vs. gauge; **1.0 vs. no-gauge** |

### 4.3 Real-Time Phase-Space Tracking, Dwell Erasure, and 150° Drift [`MEASURED (Audited)`]

Real-time scalp interfaces face three dynamical hazards (`Edges 24–25`): static snapshots ignore temporal phase velocity, naive feedback loops suffer reafferent echo and endogeneity bias, and fast online trackers erase sustained user intent during long dwells while frozen bridges collapse if the headset rotates.

On live four-channel Muse 2 eyes-open/closed recordings, feeding signals into a coupled complex oscillator phase-space observer raises ROC AUC from **0.8178** (static snapshot covariance) to **0.8978**, and to **0.9044 $\pm$ 0.008** across 20 seeds of label-blind `CLR` (`Edge 24`). Crucially, however, a static-coupling **`CausalMeanEMA` control (`mean |dK/dt| = 0.0`) achieves the exact same 0.9044 AUC**, isolating causal temporal centering rather than adaptive coupling plasticity as the driver of the 0.8978 → 0.9044 edge. In hybrid closed-loop echo tests driving simulated feedback gain $g$ from real Broderick `sub-002` (4 Hz) and Muse 2 (10 Hz) `TP9` recordings, 4.0 seconds (256 ticks) of open-loop white dither ($\sigma = 0.30$) enters the `Edge 24c` stability corridor before closing the loop and eliminates zero-delay reafferent blowup.

To test long dwells against severe headset drift simultaneously, we evaluated all 20 PhysioNet humans under counterbalanced 56-second chronological dwell blocks (`open→closed` and `closed→open`) both cleanly and after a coordinate-mixing **150° full-$SO(D)$ rotation plus 2$\sigma$ offset** (Table 4; Figure 4C).

| Condition (20 PhysioNet Humans, Counterbalanced 56 s Dwell) | Montage | Frozen Bridge | Ungated Fast Tracker | **Plain Anchor Centroid ($k = 2$, no CLR)** | **Anchor-Gated Dual-Timescale CLR** |
|---|---|---:|---:|---:|---:|
| Clean 56 s chronological dwell (eyes open ↔ closed) | 64ch cap | 0.9483 | 0.7474 *(dwell erasure)* | — | 0.9615 ($k = 2$; $p_{\mathrm{Holm}} = 1.0$ vs. frozen) |
| Clean 56 s chronological dwell (eyes open ↔ closed) | 4ch rim | 0.8872 | 0.6850 *(dwell erasure)* | — | 0.8962 ($k = 2$; $p_{\mathrm{Holm}} = 1.0$ vs. frozen) |
| **150° full-$SO(D)$ drift + 2$\sigma$ offset** | 64ch cap | 0.1082 *(inverted)* | 0.3836 | **0.8861** *(beats CLR $k=2$)* | 0.8718 ($k = 2$) / **0.9616** ($k = 4$) |
| **150° full-$SO(D)$ drift + 2$\sigma$ offset** | 4ch rim | 0.1931 *(inverted)* | 0.3853 | **0.7762** *(beats CLR $k=2$)* | 0.7695 ($k = 2$) / **0.8451** ($k = 4$) |

Here lies **Detective Beat #3**: on clean 56-second dwells, ungated fast trackers absorb sustained state into the running baseline (0.7474 / 0.6850), whereas anchor-gating avoids erasure and matches frozen performance ($p_{\mathrm{Holm}} = 1.0$). Under 150° drift, frozen bridges invert decision polarity (AUC 0.1082 / 0.1931 — near-mirror sign flip rather than random noise), while anchor-gated re-sync restores accuracy (0.9616 / 0.8451 at $k = 4$). **Yet at $k = 2$, the simpler plain anchor centroid (no CLR update) beats adaptive CLR on both montages** (0.8861 vs. 0.8718 on 64ch, 2 wins / 10 losses, raw $p = 0.012$, $p_{\mathrm{Holm}} = 0.096$; 0.7762 vs. 0.7695 on 4ch) — and no $k = 4$ plain-centroid baseline was logged in the receipt. Similarly, when applying 150° drift to 66 sealed Tang fMRI segments rendered by `Wave 14A`, blind fail-closed drift detection cleanly collapses $\kappa_{\mathrm{eff}} \to 0$ back to unsteered prose (254.6 expected CE PPL, 0.0 skeleton KL, 0.5026 severed vs. 516.2 drifted tilt; oracle ceiling 628.77), while 48 A-optimal anchors (condition number 639.9 vs. 2713.4 clustered) raise two-way scores to 0.5543 (`SentenceAnchor`) and 0.5727 (`WordAnchor`; `conv256` 0.5669–0.5781 vs. 0.6028–0.6091 undrifted and 0.5198 clustered), but neither recovery reaches statistical significance ($p = 0.101$ vs. severed; $p = 0.224$ and $0.2335$ vs. frozen-drifted).

![Figure 4 — Scalp EEG Limits: Passive Semantic Nulls, SO(4) Symmetry Obstruction, and Drift Re-Synchronization](figures/fig4_scalp_eeg_limits_and_drift_sync.png)
*Figure 4. Scalp EEG limits and re-synchronization (`MEASURED (Audited)`). (A) Passive semantic speech hypotheses across 4 to 128 channels cluster near chance, contrasted against the 0.880 zero-shot eyes-open/closed positive control. (B) Zoomed 20-human motor-imagery AUCs ($\pm 1$ SE): $SO(4)$-invariant gauge features erase Left/Right Hand decoding, $P_{LR}$-odd currents repair it ($p_{\mathrm{Holm}} = 0.017$ vs. gauge; $p_{\mathrm{Holm}} = 1.0$ vs. no-gauge), while dropping Fists/Feet. (C) 150° headset drift recovery across 20 humans: frozen bridges invert polarity (0.11/0.19), while simpler plain anchor centroids (amber) beat adaptive CLR at $k = 2$.*

---

## 5. Redesign: Confirm-to-Commit Loop (Simulated) and Exploratory LLM Swap

> **Mandatory Scope Disclosure (`[HYBRID / MC SIMULATION, N=1 pools]`):** Every closed-loop commit rate, precision, false-commit rate, and 24-segment trajectory lock metric in Sections 5.1–5.3 comes from **offline Monte Carlo resampling of fixed $N = 1$ Muse 2 eyes-open/closed window pools (46–60 windows)** paired with real out-of-sample Tang fMRI semantic target vectors (plus $N = 20$ independent PhysioNet LOSO pools where noted). **No live human closed-loop EEG-to-text session has been completed yet.** All 24-segment trajectory p-values are **simulator-conditional** given those fixed Muse pools, not independent-trial human inference.

### 5.1 Changing the Question: From Passive Decoding to One-Bit Confirm-to-Commit [`PRELIMINARY / EXPLORATORY`]

Section 4 rules out open-loop semantic thought decoding from passive four-channel scalp EEG. Even if passive streaming partially worked, showing noisy decoded words live creates a cognitive echo chamber: reading a wrong word immediately perturbs the user's scalp activity.

We therefore invert the interface into **two-timescale confirm-to-commit text refinement** ("reading-as-writing", Figure 1B). A calm draft phrase sits stationary on screen while the user reads it and supplies a slow binary confirmation signal ($\le 1$ bit per tick — here supplied empirically by real eyes-open/closed four-channel windows). Three closed-form laws govern the loop (`Edges 26–27`):

1. **Randomized probe polarity (`Edge 27a`):** Each probe flips polarity $\pi_{j,t} \sim \mathrm{Unif}(\{-1, +1\})$ independently, annihilating any static classifier threshold offset ($\mathbb{E}[\pi_{j,t}\,v_t] = 0$ identically at chance $p = 0.50$).
2. **Unbiased spherical U-statistic:** Across $t$ ticks and probe rank $r$, $c_t = \frac{1}{r}\sum_j (S_{j,t}^2 - t)/[t(t-1)]$ (or its $S^3$ vector analogue) has exact expectation zero under chance or unaligned noise.
3. **Fail-closed blind commit latch (`Edge 26c`):** Driving adaptive coupling $K_{t+1} = \mathrm{clamp}(K_t + \eta_K[\tilde{c}_t R_0(K_t) - 2K_t/r_c])$ keeps $K_t$ subcritical in expectation on noise while crystallizing once real confirmation accumulates, without ever seeing the target text.

Offline Monte Carlo verification confirms both sides of the fail-closed boundary (Table 5). Without polarity randomization ($\pi \equiv +1$), raw classifier bias leaks 19.13% ($r = 4$) and 17.40% ($r = 8$) false commits on shuffled data. With blind randomized polarity, the commit latch suppresses 50-permutation shuffled false commits from 89.7%–98.2% (static fixed-horizon readout) down to **1.37%–3.00%** (1.17% / 0.33% on pure white noise), rejects the null real Muse 2 single-word pool (0.55 balanced accuracy, 0.071 precision), and locks real four-channel Muse 2 eyes-open/closed pools at 73.7% commits / 91.0% precision ($r = 4$, 9.88 ticks). Separately, unrejected eye-blink outliers showed that linear FoldCore whitening degrades broadband RMS (0.710 → 0.592), establishing that blink gating must precede whitening.

| Source & Rank (Offline MC, Blind Randomized Polarity $\pi_{j,t}$) | Single-Round $p_{\mathrm{bal}}$ | Static $T=6$ False Commits | Blind Latch Commit Rate | Precision \| Commit | False Commits | Mean Ticks to Lock |
|---|---:|---:|---:|---:|---:|---:|
| Real Muse 2 4ch eyes open/closed ($r = 4$) | 0.7667 | 0.3217 | 0.7367 | 0.9095 | 0.0667 | 9.88 |
| Real Muse 2 4ch eyes open/closed ($r = 8$) | 0.7667 | 0.4867 | 0.8450 | 0.8166 | 0.1550 | 9.84 |
| PhysioNet 20-human 4ch ($r = 4$, per subject) | — | 0.3958 | 0.5667 | 0.7591 | — | — |
| PhysioNet 20-human 64ch ($r = 4$, per subject) | — | 0.2963 | 0.6862 | 0.7831 | — | — |
| **Hard boundary: 50-perm shuffled Muse 2 ($r = 4$)** | 0.517 | 0.8970 | 0.0437 | — | **0.0300** | — |
| **Hard boundary: 50-perm shuffled Muse 2 ($r = 8$)** | 0.502 | 0.9823 | 0.0193 | — | **0.0137** | — |
| **Hard boundary: Pure white noise ($r = 4$ / $r = 8$)** | 0.4886 ($r=8$) | — | — | — | **0.0117 / 0.0033** | — |
| **Null task: Real Muse 2 single-word pool** | 0.55 | — | — | 0.071 | — | Null |
| *Ablation:* Unrandomized shuffled ($\pi \equiv +1$, $r = 4$ / $r = 8$) | — | — | — | — | **0.1913 / 0.1740** *(bias leak)* | — |

### 5.2 Portable 102.8 KB Brain Prior and Simulated Trajectory Speedup [`PRELIMINARY / EXPLORATORY`]

To cut per-user calibration time on a new four-channel headset from 48 seconds/class down to 0–8 seconds/class, we compiled four public neural datasets into a single portable, strictly **zero-Muse-leak** artifact (`unified_zero_nn_brain_prior_v1.npz`, **105,300 bytes / 102.8 KB**): (1) 20-human PhysioNet 64ch→4ch EEG (1,120 windows, 360D chiral gauge, 4 canonical axes, and causal 4→64 Wiener lift); (2) Broderick 512 Hz 128ch→4ch speech EEG fused via inverse-variance precision weighting (`Edge 27b`, $n = 2$ subjects `sub-001` and `sub-002`, noting `sub-001`'s Section 4.1 timestamp quirk); (3) 3-human $O(16)$ Procrustes-aligned Tang fMRI semantic subspace (`V4`, 48 A-optimal anchors, strictly excluding the 4 sealed test stories); and (4) an inert 16D Kunz reference slot (does not feed EEG classification). Algebraic invariances (`ALGEBRAIC IDENTITY`) hold to 0.0 roundtrip reload error, $1.96 \times 10^{-11}$ under 37× gain plus 500 µV DC shift, and $4.66 \times 10^{-15}$ under improper $O(360)$ rotations.

| Cohort & Arm (Offline MC on Real Windows; Zero Muse 2 in Prior, $r = 4$) | Single-Round AUC | Single-Round $p_{\mathrm{bal}}$ | Simulated Commit Rate | Precision \| Commit | False Commits | Capped Ticks |
|---|---:|---:|---:|---:|---:|---:|
| **Live Muse 2 (4ch, 46–60 fixed pools, 20 stream orders):** | | | | | | |
| Single-session baseline (48 s/class, no prior) | 0.8311 | 0.7667 | 0.6983 | 0.9332 | 0.0467 | 11.10 |
| Muse-only adaptive EMA ($k = 4$, 8 s/class, no prior) | 0.7830 | 0.6989 | 0.4183 | 0.8207 | 0.0750 | 12.40 |
| *Ablation:* PhysioNet-only zero-shot ($k = 0$, no Broderick) | 0.8619 | 0.7955 | — | — | — | — |
| Unified prior zero-shot causal online ($k = 0$, 0 s cal) | 0.8620 | 0.7937 | 0.8050 | 0.9358 | 0.0517 | 10.54 |
| **Unified prior + adaptive centering ($k = 4$, 8 s/class)** | **0.9416** | **0.8467** | **0.9417** | **0.9770** | **0.0217** | **9.54** |
| *Fixed-threshold static control:* Unified prior frozen ($k = 4$, 1 order) | **0.9584** | 0.6739 | 0.2650 | 0.7484 | 0.0667 | 13.03 |
| *Safety control:* Pure white noise ($r = 4$ / $r = 8$) | 0.4872 / 0.4899 | 0.5051 / 0.4894 | 0.0350 / 0.0000 | — | **0.0317 / 0.0000** | 13.86 / 14.00 |
| **20 Independent PhysioNet Humans (4ch LOSO, $r = 4$):** | | | | | | |
| Eyes open/closed: within-subject no-prior ($k = 4$) | 0.9404 | 0.8742 | 0.9158 | 0.9623 | — | 9.63 |
| Eyes open/closed: unified prior + adaptive EMA ($k = 4$) | 0.9589 | 0.9009 | 0.9458 | 0.9830 | — | 9.41 |
| Rest / MI: within-subject no-prior ($k = 4$) | 0.6868 | 0.6440 | 0.2742 | 0.5531 | — | 12.83 |
| Rest / MI: unified prior + adaptive EMA ($k = 4$) | 0.7383 | 0.6889 | 0.3921 | 0.7165 | — | 12.31 |

Four diagnostics clarify exactly what the data show (Table 6; Figure 5A–B):

1. **Real-window transfer gain on Muse 2 ($n = 46$ held-out windows):** Adding the 102.8 KB prior lifts 8 s/class real-window balanced accuracy from 0.6989 to **0.8467** (AUC 0.7830 → 0.9416; window-level bootstrap $\Delta\text{AUC} = +0.160$, 95% CI $[+0.053, +0.287]$, 99.5% $> 0$; exact McNemar $p = 0.0063$ on `perm0`, descriptive median across 20 random stream orders $p = 0.0391$, mean discordant wins 8.05 vs. 1.25).
2. **PhysioNet carries the EEG transfer:** The `PhysioNetOnly` ablation achieves 0.8619 zero-shot AUC (0.7955 $p_{\mathrm{bal}}$) — virtually identical to the four-modality fused prior (0.8620 / 0.7937; and 0.8528 vs. 0.8496 at static $k = 2$). Broderick ($n = 2$) adds negligible EEG transfer accuracy; Tang fMRI contributes the 16D semantic target subspace.
3. **Adaptive centering — not higher AUC — unlocks blind commits:** On live Muse 2 ($k = 4$), the fixed-threshold static control actually reaches a **higher rank-order AUC (0.9584 on 1 order vs. 0.9416 across 20 orders)**, yet stalls at **26.5% commits** ($p_{\mathrm{bal}} = 0.6739$) because cross-hardware mean shift offsets its fixed decision threshold. The leap from 26.5% to 94.2% commits is therefore specifically an **adaptive causal centering versus fixed-threshold effect** (Figure 5A). On contiguous un-alternated chronological blocks (`open→closed`), ungated EMA still experiences Section 4.3 dwell degradation ($p_{\mathrm{bal}} = 0.589$–$0.739$).
4. **Independent-human validation ($N = 20$ PhysioNet):** Across 20 unseen humans, the prior beats within-subject $k = 4$ on **4/4 Holm-4** paired Wilcoxon endpoints at both $r = 4$ and $r = 8$: eyes open/closed faster ticks (16–2–2, $p_{\mathrm{Holm4}} = 0.00118$, median effect $+0.09$ ticks), higher AUC (15–4–1, $p_{\mathrm{Holm4}} = 0.0175$, median effect $+0.0066$ AUC), higher cosine (17–3–0, $p_{\mathrm{Holm4}} = 0.00118$), and Rest/MI higher AUC (17–3–0, $p_{\mathrm{Holm4}} = 0.00067$; noting that the two AUC endpoints are rank-independent and identical across $r = 4$ and $r = 8$). The effects are statistically consistent across subjects, though modest in absolute size.

Pairing the same Muse 2 feedback pools with **24 unseen Tang fMRI target segments** across all 4 sealed test stories yields monotonic simulated lock speedup (Figure 5B): fixed-threshold static locks **9/24** (37.5%, 12.42 capped ticks, $\cos@5 = 0.5457$); the 48 s/class single-session baseline locks **18/24** (75.0%, 10.50 locked / 11.38 capped ticks, $\cos@5 = 0.7366$, $\cos@\text{lock} = 0.9467$); zero-shot prior locks **22/24** (91.7%, 9.32 / 9.71 ticks, simulator-conditional $p_{\mathrm{Holm2}} = 0.0283$, $\cos@5 = 0.7906$); and prior + adaptive centering ($k = 4$) locks **24/24 (100%)** in **9.25 ticks** ($-2.13$ ticks vs. baseline, 95% CI $[+1.04, +3.17]$, simulator-conditional $p_{\mathrm{Holm2}} = 0.0040$, $\cos@5 = 0.8203$, $\cos@\text{lock} = 0.9650$).

### 5.3 Exploratory Static Verbalizer Swap (`GPT-2` and `Qwen2.5-0.5B`) [`PRELIMINARY / EXPLORATORY`]

Because the confirm-to-commit trajectory lives on the invariant 16-dimensional hypersphere $S^{15}$, any language model can be docked as a swappable readout adapter via vertical-gauge transport. To test whether a stronger pretrained language prior could retain brain controllability while improving prose fluency, we rendered the **24 simulated trajectories** from Section 5.2 through pure-NumPy static ($dK/dt = 0$, zero PyTorch/Transformers) harnesses for `GPT-2 124M` (50,257 vocab, 128 open-class fibers) and `Qwen2.5-0.5B` (151,936 vocab, 70 populated open-class fibers plus frozen skeleton, 15,291/16,174 = 94.54% exact surface-word overlap; `BF16→f32` KV-cache vs. full-prefill max error $5.66 \times 10^{-5}$). *(Provenance note: the immutable frozen receipt summarized in Table 7 and Figure 5C predates four committed post-audit code fixes — exact `Edge 23d` $H(q_t)$ checks, matched common external fluency scoring, bit-exact per-segment starter indexing, and blind boilerplate scoring — awaiting re-execution once local Hugging Face caches are restored; see Appendix A.4.)*

| Verbalizer ($k = 4$ Adaptive, 24 Simulated Trajectories, 4 Stories) | WT-103 2-Way (Excess) | `conv256` 2-Way | Self-Tokenizer Expected CE PPL (Severed)* | Self Realized Gen PPL* | Max Skeleton KL | $p_{\mathrm{Holm3}}$ vs. Own Severed |
|---|---:|---:|---:|---:|---:|---:|
| **Wave 14A Zero-NN ($\kappa = 2.0$, 0 NN, 50K vocab)** | **0.6504 (+0.0373)** | **0.6051** | 467.47 (253.89) | 24.78 | $4.67 \times 10^{-16}$ | **0.0060** *(only sig. arm)* |
| Frozen GPT-2 124M (BOS, $\kappa = 2.0$, 50K vocab) | 0.6014 (+0.0167) | 0.5815 | 111.06 (45.98) | 10.38 | $2.76 \times 10^{-16}$ | **0.6517** *(null)* |
| Frozen Qwen2.5-0.5B (BOS, $\kappa = 2.0$, 152K vocab) | 0.6069 (+0.0197) | 0.5707 | 78.88 (26.00) | 10.41 | $2.26 \times 10^{-16}$ | **0.4800** *(null)* |
| Frozen Qwen2.5-0.5B (BOS, $\kappa = 1.0$, 152K vocab) | 0.5924 (+0.0174) | 0.5670 | 58.59 (26.00) | 7.21 | $2.66 \times 10^{-16}$ | **0.5944** *(null)* |
| *Ablation:* Frozen Qwen2.5-0.5B (no-BOS, $\kappa = 2.0$, 152K) | 0.5326 (+0.0093) | 0.4891 | 33.44 (12.11) | 5.84 | $2.15 \times 10^{-16}$ | 1.0000 *(null)* |
| *Ablation:* Frozen Qwen2.5-0.5B (no-BOS, $\kappa = 1.0$, 152K) | 0.5127 (−0.0010) | 0.4728 | 20.12 (12.11) | 4.35 | $2.16 \times 10^{-16}$ | 1.0000 *(null)* |

*\*Cross-tokenizer caveat: Self-tokenizer perplexities are evaluated under different vocabularies (50,257 vs. 151,936 tokens) and are not directly comparable across models until re-run with a common post-cleanup external fluency scorer.*

This small exploratory test ($n = 24$) produced three instructive negative findings (Figure 5C):
1. **Frozen LLMs resisted vertical-gauge steering:** Every adapter respected exact skeleton conservation (`max_skeleton_kl` $\le 4.7 \times 10^{-16}$), yet **neither frozen GPT-2 nor frozen Qwen2.5-0.5B cleared statistical significance against its own severed control** ($p_{\mathrm{Holm3}} = 0.48$–$0.65$). Only 100% zero-NN `Wave 14A` cleared zero ($+0.0336$ paired segment cosine excess, 95% bootstrap CI $[+0.0152, +0.0513]$, $p_{\mathrm{Holm3}} = 0.0060$).
2. **No significant cross-adapter dominance at $n = 24$:** Direct pairwise `Wave 14A` vs. `Qwen2.5 BOS` is non-significant ($p_{\mathrm{Holm4}} = 0.4558$), the single highest raw cell in the grid is `GPT-2 ZeroShot k0` (0.6667), and progression across calibration arms is non-monotone (`GPT-2`: 0.5435 → 0.5815 → 0.6667 → 0.6014; `Qwen κ=1`: 0.5163 → 0.5000 → 0.5254 → 0.5924).
3. **STEM and code boilerplate persisted even under BOS priming:** Unedited generations show `Qwen2.5-0.5B` (15.94 unsteered English prose PPL; 12.11 no-BOS severed CE PPL) collapsing into memorized Python and coding-problem templates (*"I am trying to create a function in Python..."*, *"We are given an array asteroids of integers..."*) **both without BOS and with BOS priming** (`BOS vs. no-BOS` $p_{\mathrm{Holm4}} = 1.0$, median difference $-0.0009$). Sharp pretrained priors fight modest per-slot KL budgets, motivating a dedicated pure-physics low-perplexity prose generator free of code-template attractors.

![Figure 5 — Confirm-to-Commit Loop Simulation and Exploratory Frozen-LLM Readout Swap](figures/fig5_confirm_to_commit_and_llm_swap.png)
*Figure 5. Offline confirm-to-commit simulation and exploratory verbalizer swap (`[HYBRID / MC SIMULATION, N=1 pools]`). (A) Single-round real-window AUC versus simulated commit rate: the fixed-threshold static control achieves 0.958 AUC yet stalls at 26.5% commits, whereas causal mean-centering lifts commits to 94.2% at 97.7% precision while pure white noise stays at 0%–3.5%. (B) Simulated locks across 24 unseen Tang story segments (9/24 → 24/24 in 9.25 ticks, simulator-conditional $p_{\mathrm{Holm2}} = 0.0040$). (C) Exploratory readout swap ($n = 24$): paired steered-minus-severed cosine excess with 95% bootstrap CIs — only zero-NN `Wave 14A` clears zero ($p_{\mathrm{Holm3}} = 0.0060$).*

---

## 6. Discussion and Open Frontiers

### 6.1 The Unifying Empirical Lesson: The Constraint Does the Work

Stepping back from individual benchmarks, one pattern recurs across every regime of this study — and it is arguably our most useful scientific finding. Whenever we compared a sophisticated adaptive or finely stratified mechanism against a simpler geometric constraint, **the structural constraint carried nearly all of the gain**:

1. **Syntax-preserving steering (Section 3):** Stratifying the open vocabulary into 128 vertical fibers did not outperform a 2-class ablation (54.77 vs. 52.32 external perplexity; 70.5% vs. 71.3% semantic accuracy). Simply **freezing function words** did the work.
2. **150° headset drift recovery (Section 4.3):** Under severe coordinate rotation and 56-second dwell blocks, plain anchor centroids (`k = 2`, zero CLR dynamics) outperformed anchor-gated adaptive `CLR` on both 64-channel (0.8861 vs. 0.8718) and 4-channel (0.7762 vs. 0.7695) montages.
3. **Real-time Muse 2 tracking and blind commits (Sections 4.3 & 5.2):** Static-coupling causal mean-centering (`|dK/dt| = 0`) tied adaptive `CLR` on single-round Muse 2 AUC (0.9044 vs. 0.9044) and drove the massive commit-rate jump from 26.5% (fixed-threshold static control at 0.9584 AUC) to 94.2% (adaptive centering at 0.9416 AUC).
4. **Cross-hardware brain prior transfer (Section 5.2):** PhysioNet 20-human EEG alone matched the four-modality fused prior on Muse 2 zero-shot AUC (0.8619 vs. 0.8620).

For a research program rooted in coupled-oscillator physics, this is a productive corrective rather than a disappointment. It separates genuine geometric necessities — frozen syntactic skeletons, parity-odd symmetry channels, orthogonal anchor frames, polarity randomization, and causal mean-centering — from adaptive coupling dynamics whose empirical advantage over simpler baselines has not yet been demonstrated in these datasets.

### 6.2 What Elementary Machine-Checked Proofs Actually Buy

Our formal companion (`project-89/Foundation`, Appendix A.2) verifies 103 named theorems (170 public declarations) across 9 Lean 4 modules with zero `sorry` and zero custom axioms. We want to be candid about what that formalization is and is not. Individually, these theorems are **elementary structural identities** — the determinant of two transpositions, $\mathrm{CE}(q, p) = H(q) + D_{\mathrm{KL}}(q \| p)$, Schur-complement optimality, or zero expectation under symmetric sign flips — not deep new mathematics, nor does a formal proof certify that Python software implements a theorem without bugs.

Their real scientific value showed up as a **diagnostic microscope during experimentation**:
- `Edge 22` explained immediately why rotation-invariant 4D chiral gauge features erased Left-versus-Right Hand motor imagery (because bilateral exchange lies inside $SO(4)$) and pinned down the exact parity-odd currents needed to recover it.
- Formalizing and auditing `Edge 23d` prevented us from overclaiming a prior-relative perplexity bound that fails on sharp priors ($10.05 > 5.31$ on a two-token witness).
- `Edge 27a` isolated why unrandomized polarity leaked 17%–19% false commits on shuffled EEG and verified exact bias cancellation before building our live Phase 4 software prototype.

### 6.3 Consolidated Limits and Phase 4 Live Human Gates [`HYPOTHESIS`]

Four hard boundaries define the exact limits of our current evidence: (i) **no live human closed-loop EEG-to-text session has been run yet** (Section 5 relies on offline Monte Carlo resampling of $N = 1$ Muse 2 pools paired with unseen fMRI targets); (ii) **passive scalp EEG shows zero decodable semantics** from 4 to 128 channels; (iii) **3T fMRI decoding recovers semantic gist rather than verbatim wording**, while low verbatim word error rate (0.462) still requires intracortical microelectrodes; and (iv) **small-$n$ exploratory verbalizer swaps** ($n = 24$, 4 stories) leave cross-tokenizer fluency comparisons open until re-executed with a common external scorer.

To prepare for live multi-sitting testing, we built and regression-tested an exploratory local Python workbench (`Muse Studio`, summarized in Appendix A.5). Three concrete falsifiable Phase 4 gates will determine whether the confirm-to-commit architecture translates from offline simulation to live human use:

1. **Multi-sitting reseated live Muse 2 sessions (4–5 independent sittings):** Replace offline Monte Carlo pool resampling with live human-in-the-loop sessions across independent headband reseats, narrowing $N = 1$ confidence intervals below $\pm 5\%$ and testing whether real users can steer words deliberately without echo loops.
2. **Live four-axis story-beat alignment audit:** Measure empirical information rate (bits/sec) of non-invasive four-channel alignment using strictly fold-refitted leave-one-out and leave-one-sitting-out cross-validation against identical-estimator permutation nulls.
3. **Common-scorer verbalizer re-run and pure-physics prose readout:** Re-execute the patched verbalizer swap once local model caches are restored, and test whether a pure-physics low-perplexity prose engine ($< 60$ external perplexity, zero neural weights) eliminates the code-boilerplate attractors seen in frozen `Qwen2.5-0.5B`.

---

## Appendix A. Provenance, Formal Spine, Methods, Audit Archive, and Reproducibility

### A.1 Six-Tier Evidence Scale and Internal Pilot-to-Section Map

Every claim in this manuscript follows the ecosystem six-tier evidence scale:
1. **`PROVEN (Lean 4)`** — Deductively verified by the Lean 4 kernel (`0 sorry`, axioms $\subseteq$ `[propext, Classical.choice, Quot.sound]`). Proves the stated theorem under its explicit premises, not runtime software compliance.
2. **`ALGEBRAIC IDENTITY`** — Closed-form identity verified numerically at runtime ($\le 10^{-11}$ in float64).
3. **`MEASURED (Audited)`** — Reproducible empirical measurement on real human neural recordings with SHA-256-pinned JSON receipts and verbatim independent audits.
4. **`PRELIMINARY / EXPLORATORY`** — Offline `[HYBRID / MC SIMULATION, N=1 pools]` closed-loop evaluations, small-$n$ verbalizer swaps ($n = 24$), and exploratory live engineering prototypes.
5. **`HYPOTHESIS`** — Falsifiable future experimental gates (Section 6.3).
6. **`FALSIFIED / RETIRED`** — Refuted hypotheses, passive scalp-EEG semantic nulls, and negative controls preserved permanently on equal footing.

| Manuscript Section | Internal Pilot IDs | Pinned JSON Receipt(s) in `experiments/zero_nn_eeg_manifold/` |
|---|---|---|
| Section 2.1 (Kunz T12 inner speech) | Pilots `I2`, `K6` (Part B) | `results_pilot_i2_kunz_articulatory_manifold_v2.json`, `results_pilot_k6_wave14a_asymmetric_brain_language.json` |
| Section 2.2 (Tang fMRI & 0-label sync) | Pilots `F4c`, `J1`, `K3` | `results_pilot_f4c_tang_preregistered_clean.json`, `results_pilot_j1_cross_human_manifold_alignment.json`, `results_pilot_k3_unified_conv_causal_living_mind.json` |
| Section 3 (Vertical-gauge steering) | Pilot `K7` (`Edge 23`) | `results_pilot_k7_fiber_gauge_fluent_brain_voice.json` |
| Section 4.1 (Passive scalp nulls & super-res) | Pilots `H2 v3`, `H2b`, `L1` | `results_pilot_h2_v3_audited_final.json`, `results_pilot_h2b_broderick_n400_surprisal.json`, `results_pilot_l1_zero_nn_brain_field_reconstruction.json` |
| Section 4.2 (4D chiral gauge & `Edge 22`) | Pilots `L2`, `K6` (Part C) | `results_pilot_l2_gauge_curvature_and_causal_burg_eeg.json`, `results_pilot_k6_wave14a_asymmetric_brain_language.json` |
| Section 4.3 (Phase-space & 150° drift sync) | Pilots `K8`, `K9` (`Edges 24–25`) | `results_pilot_k8_phase_space_eeg_living_mind_coupling.json`, `results_pilot_k9_anchor_gated_realtime_sync_and_steering.json` |
| Section 5.1 (Fail-closed blind commit latch) | Pilot `K10` (`Edge 26`) | `results_pilot_k10_phase_space_closed_loop_diffusion.json` |
| Section 5.2 (102.8 KB prior & 24-seg speedup) | Pilot `K10b` (`Edge 27`) | `results_pilot_k10b_unified_brain_prior_diffusion.json`, `prebuilt_manifolds/unified_zero_nn_brain_prior_v1.npz` |
| Section 5.3 (Exploratory LLM readout swap) | Pilot `K10c` | `results_pilot_k10c_larger_verbalizer_swap.json` |

### A.2 Complete 9-Module Lean 4 Formal Spine Ledger (`Edges 1–27`)

All nine modules live in `foundation/Foundation/Rung0_Substrate/` (`project-89/Foundation`, `0 sorry`, `0` custom axioms, `#print axioms` independently swept across all 170 public declarations verifying membership in `[propext, Classical.choice, Quot.sound]` [sharpe2026foundation]). We report both exact statement counts: **103** named `theorem` declarations (Rule A: 69 in `Edges 1–17` + 34 in `Edges 18–27`) and **170** total public `theorem` + `lemma` declarations (Rule B: 87 in `Edges 1–17` + 83 in `Edges 18–27`, excluding private helpers).

| Lean 4 Module (`Foundation/Rung0_Substrate/`) | Edges | Named `theorem` | Public `thm+lem` | Core Mathematical Laws & Obstructions Proved | Audit Status |
|---|---:|---:|---:|---|---|
| `ZeroNNBCIFailureEdgeTheorems.lean` | 1–6 | 35 | 35 | Six Failure-Edge families: Berger unit-sphere mode collapse; SPD congruence sensor-gain cancellation; temporal lead-field kernel blind spot; unconstrained CLR absorbing capture & class-share guard; high-$D$ kNN hubness inversion; pre-norm Goldilocks corridor & block z-score threshold breach. | `PASS WITH MINOR CAVEATS` (R3 conditional)* |
| `ZeroNNBCISpeechAndCouplingLaws.lean` | 7–11 | 16 | 16 | Dual-Gram $O(n)$ invariance & exact zero-label cross-human recovery (`Edge 7a/7b`); hub-discounting specificity & smooth SNR gate (`Edge 8`); two-stage ridge contraction & homothety angle invariance (`Edge 9a–9c`); causal FoldCore autocorrelation saturation & refractory gate (`Edge 10`); ordered-trajectory dominance over bag-of-segments (`Edge 11`). *(Sherman–Morrison lives in `CausalBurgShermanMorrison.lean`.)* | `PASS` (0 P0/P1/P2) |
| `ZeroNNBrainFieldReconstructionLaws.lean` | 12–17 | 18 | 36 | Exact Schur-complement Wiener Loewner optimality & blind-spot span (`Edge 12`); orthonormal manifold denoising & Wiener-vs-hard-projection dominance (`Edge 13`); traveling-wave delay-embedding full-rank lift (`Edge 14`); discrete harmonic max principle (`Edge 15`); Fisher/Bayes DPI (`Edge 16a`) & cross-human prior-shrinkage crossover (`Edge 16c`); CAR invariance & lagged `wPLI` fabrication trap (`Edge 17c`). | `APPROVED` (0 P0/P1/P2) |
| `ZeroNNAsymmetricBrainLanguageLaws.lean` | 18–22 | 15 | 22 | Asymmetric cross-modal split-Wiener dominance (`Edge 18a`); syntactic zero-tax invariance (`Edge 18b`); multi-human pooling semantic mode unlock (`Edge 18c`); PoE temperature/floor bounds (`Edges 19–21`); **Edge 22** proper bilateral swap $P_{LR} \in SO(4)$ ($\det = +1$) chiral invariance (`bilateral_swap_in_so4_annihilates_chiral_energies`) & $P_{LR}$-odd lateralization currents (`bilateral_parity_odd_lateralization_currents_in_so4`). | `APPROVED` (R2) |
| `ZeroNNFiberGaugeFluencyLaws.lean` | 23 | 4 | 4 | Multi-fiber vertical gauge conservation & pointwise frozen skeleton identity $q(v) = p(v)$ (`Edge 23a`); Pythagorean multi-fiber KL chain rule with exact zero skeleton tax (`Edge 23b`); Legendre KL-budgeted existence, uniqueness & constrained optimality over fiber-marginal-conserving $q$ (`Edge 23c`); autoregressive trajectory ceiling $\exp(\overline{\mathrm{CE}}(q_t, p_t)) \le \exp(\overline{H}(q_t))\,e^\kappa$ (`Edge 23d`). | `APPROVED` (R2) |
| `ZeroNNPhaseSpaceBrainManifoldCouplingLaws.lean` | 24 | 4 | 5 | Coupled phase-space observer contraction & dynamic SNR gain (`Edge 24a`); canonical CLR coupling survival over frozen bridges (`Edge 24b`); bidirectional closed-loop reafferent-cut stability & echo elimination (`Edge 24c`); active perturbational interferometry Fisher gain over passive EEG (`Edge 24d`). | `APPROVED` (R2) |
| `ZeroNNAnchorGatedRealtimeSyncLaws.lean` | 25 | 4 | 4 | Anchor-gated dual-timescale sync vs. ungated fast-EMA dwell erasure (`Edge 25a`); sentence-anchor Procrustes identifiability & A-optimal SNR law (`Edge 25b`); synced fiber-gauge steering efficiency & misalignment tax (`Edge 25c`); closed-loop clause-anchor confirmation Bhattacharyya contraction (`Edge 25d`). | `APPROVED` (R2) |
| `ZeroNNClosedLoopPhaseDiffusionLaws.lean` | 26 | 4 | 41 | Open-loop echo divergence vs. damped closed-loop spherical phase diffusion (`Edge 26a`); multi-axis union-bound convergence ceiling (`Edge 26b`); blind canonical CLR crystallization latch fail-closed survival vs. supercritical locking (`Edge 26c`); personal FoldCore anisotropic whitening dominance over stateless frozen readout (`Edge 26d`). | `APPROVED` (R2) |
| `ZeroNNUnifiedBrainPriorAndPolarityRandomizationLaws.lean` | 27 | 3 | 7 | Blind randomized probe polarity ($\pi_{j,t} \sim \mathrm{Unif}(\{-1,+1\})$) exact bias annihilation & unbiased second-moment statistic (`Edge 27a`); inverse-variance precision fusion strict variance reduction (`Edge 27b`); mean-field CLR trajectory monotonicity & diffusion speedup under higher single-round accuracy (`Edge 27c`). | `APPROVED` (R2) |
| **Total Formal Spine** | **1–27** | **103** | **170** | **0 `sorry` · 0 custom axioms · all 170 public declarations verified in `[propext, Classical.choice, Quot.sound]`** | **All Cold-Audited** |

*\*Audit note on `Edges 1–6`: Independent R3 review issued `PASS WITH MINOR CAVEATS (conditional)` requesting five documentation/ledger updates before external citation; no subsequent closure re-audit was run on `Edges 1–6` specifically, while `foundation@main` builds cleanly with zero warnings.*

### A.3 Unpublished In-House Neural Comparison Note (Kunz T12)

During internal benchmarking on the 100 held-out Kunz T12 sentences (Section 2.1), we also compared against two unpublished internal `Qwen2.5-7B-Instruct` (~7B parameter) batch rescoring pipelines (`RuxyTrace E2E CoT` and `RuxyTrace Full Lattice CoT`, local untracked summary): they scored 0.5037 and 0.4816 WER (21 and 20 exact matches) and 62/100 and 68/100 on an LLM-judged four-way QA metric (82/100 and 77/100 two-way). Because those baselines are unpublished and use a different LLM-judged QA scorer than our zero-LLM `CC50K` evaluator, we exclude them from Figure 2 and compare primarily against published Kunz et al. (2025) deep RNNs [kunz2025inner].

### A.4 Independent Cold Adversarial Audit Archive

All empirical and formal claims in this preprint have undergone multi-round independent cold adversarial auditing across providers. Forty completed audit reports across 44 `.md` files (excluding 3 prompt briefs and 1 self-declared incomplete early log) are permanently preserved in `experiments/zero_nn_eeg_manifold/audits/`, with Paper 09's four primary manuscript/code audit reports also archived directly inside `audits/`:

- **Paper 09 Manuscript & Lean-to-Receipt Fidelity (`Claude Opus 5.5`):** R1 (`REVISE`, 2 P0, 12 P1, 8 P2) → remediated in v0.2.0 → R2 (`PASS WITH MINOR NOTES`, **0 P0 · 0 P1 · 6 P2**), remediated in v0.2.1.
- **Pilot K10c & Phase 4 Muse Studio Code Audits (`Codex GPT-6.3 Astra`):** R1 (`K10c REVISE / Studio REJECT`) → remediated → R2 (`K10c REVISE` [0 P0 · 5 P1 · 2 P2] / `Studio HOLD` [2 P0 · 8 P1 · 2 P2]). All seven reachable R2 code defects (`K2, M2, M4, M5, M8, M9, M10`) were patched immediately post-R2 and locked into the regression suite (`test_phase4_diffusion_studio.py`, 7/7 passing); `Pilot K10c`'s immutable frozen JSON receipt predates those code fixes and awaits re-execution once local Hugging Face caches are restored.
- **Editorial & Narrative Critique (`Claude Fable 5.2`):** Read-only readability critique of v0.3.0 motivating the v0.4.0 signal-quality restructure, conceptual Figure 1, single-metric uncertainty figures, and prose overhaul while preserving every audited caveat and receipt verbatim.

### A.5 Exploratory Phase 4 Engineering Prototype (`Muse Studio`) [`PRELIMINARY / EXPLORATORY`]

To prepare for live multi-sitting human testing (Section 6.3), we implemented a zero-CDN local Python workbench (`experiments/zero_nn_eeg_manifold/muse_studio/`) loading `unified_zero_nn_brain_prior_v1.npz`. This is an exploratory real-time software prototype, not a pinned human study. Following R1 and R2 code audits and post-R2 hardening (`test_phase4_diffusion_studio.py`, 7/7 passing), its verified engineering safeguards include:

- **Clock-drift-adaptive notch and strict contact/timestamp gating:** Live sampling-rate tracking with a $Q = 10$ 60 Hz notch handles Bluetooth LSL clock drift (258.6 Hz; $3.98 \times 10^{-13}$ invariance under 37× gain + DC shift); strictly monotonic source-timestamp ingestion, sample-index freshness gating ($\ge 1.8$ s new samples per tick), non-overlapping 2.0 s windows, and strict 4/4 non-flatline electrode gating reject stale buffers, duplicate timestamp chunks, and loose ear contacts (`TP9`/`TP10`).
- **Single-EMA centering and full-pipeline noise safety:** Replacing cascaded double-EMA phase-lag overshoot yields non-positive lag covariance on stationary noise; independent R2 testing verified 0/100 white-noise false locks at sentence start and 3-word prefix ($\le 2.95\%$ 95% upper bound) and 0/100 pink-noise false locks at sentence start (1/100 at 3-word prefix), while crystallizing real Muse 2 replay.
- **Leak-free story-beat calibration and source isolation:** A designed zero-mean isotropic four-axis calibration frame (24 short story beats, $\mathbf{1}^\top A = 0, A^\top A = 6 I_4$, labeled explicitly as a coordinate convention rather than intrinsic semantic poles) evaluates personal alignment via strictly fold-refitted LOO / LOSO cross-validation plus identical-estimator GCV within-sitting permutation nulls (reducing a 24-beat Gaussian counterexample from leaked 0.905, $p = 0.0000$, to 0.625, $p = 0.069$–$0.095$), isolates demo files (`phase4_demo_*`), and resets probe state on every source transition.
- **Concurrency and undo hygiene:** Generation counters and worker cancel tokens block stale async commits across pause, reset, disconnect, and manual Enter; reversible snapshots synchronize in-memory state and persisted JSON logs on word and sentence undo; involuntary probes require $\ge 1.9$ s post-presentation EEG (client-ack UI latency remains a known prototype limitation); and $\kappa_{\mathrm{eff}} = 0$ enforces exact zero steering with same-snapshot Hugging Face asset preflighting.

### A.6 Fast Self-Contained Verification (`< 1 s` CPU)

Running the two scripts below from `platonic-manifolds/` requires zero external downloads and completes in under two seconds on CPU:

```bash
python3 papers/09_zero_nn_closed_loop_eeg_language_diffusion/reproduce.py
python3 papers/09_zero_nn_closed_loop_eeg_language_diffusion/generate_figures.py
```

`reproduce.py` audits: (1) live numerical identities for Lean `Edges 22–27` (including proper $P_{LR} \in SO(4)$ vs. improper $R_{12}$ and the two-token `Edge 23d` counterexample); (2) exact byte size (105,300 B), 64-character SHA-256 digest, `zero_muse2_data_baked_in = True`, and `V4` orthonormality ($1.33 \times 10^{-15}$) of `unified_zero_nn_brain_prior_v1.npz`; (3) exact 64-character SHA-256 digests and headline metric assertions across all 15 pinned JSON receipts (matching `paper.json`); and (4) presence and non-emptiness of all five 300-DPI publication figures generated by `generate_figures.py`.

---

## References

- **[barachant2012multiclass]** Barachant, A., Bonnet, S., Congedo, M., & Jutten, C. (2012). Multiclass brain–computer interface classification by Riemannian geometry. *IEEE Transactions on Biomedical Engineering*, 59(4), 920–928. doi:10.1109/TBME.2011.2172210
- **[broderick2018electrophysiological]** Broderick, M. P., Anderson, A. J., Di Liberto, G. M., Crosse, M. J., & Lalor, E. C. (2018). Electrophysiological correlates of semantic dissimilarity reflect the comprehension of natural, narrative speech. *Current Biology*, 28(5), 803–809 (OpenNeuro `ds004408`). doi:10.1016/j.cub.2018.01.080
- **[chen2015srm]** Chen, P.-H., Chen, J., Yeshurun, Y., Hasson, U., Haxby, J., & Ramadge, P. J. (2015). A reduced-dimension fMRI shared response model. *Advances in Neural Information Processing Systems (NeurIPS)*, 28 (arXiv:1511.03298).
- **[defossez2023decoding]** Défossez, A., Caucheteux, C., Rapin, J., Kabeli, O., & King, J.-R. (2023). Decoding speech perception from non-invasive brain recordings. *Nature Machine Intelligence*, 5, 1097–1107. doi:10.1038/s42256-023-00714-5
- **[goldberger2000physionet]** Goldberger, A. L., Amaral, L. A. N., Glass, L., Hausdorff, J. M., Ivanov, P. Ch., Mark, R. G., Mietus, J. E., Moody, G. B., Peng, C.-K., & Stanley, H. E. (2000). PhysioBank, PhysioToolkit, and PhysioNet: components of a new research resource for complex physiologic signals. *Circulation*, 101(23), e215–e220. doi:10.1161/01.CIR.101.23.e215
- **[haxby2011hyperalignment]** Haxby, J. V., Guntupalli, J. S., Connolly, A. C., Halchenko, Y. O., Conroy, B. R., Gobbini, M. I., Hanke, M., & Ramadge, P. J. (2011). A common, high-dimensional model of the representational space in human ventral temporal cortex. *Neuron*, 72(2), 404–416. doi:10.1016/j.neuron.2011.06.014
- **[holm1979]** Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics*, 6(2), 65–70.
- **[huh2024platonic]** Huh, M., Cheung, B., Wang, T., & Isola, P. (2024). The Platonic Representation Hypothesis. *arXiv preprint arXiv:2405.07987*.
- **[kothe2025lsl]** Kothe, C., Shirazi, S. Y., Stenner, T., Medine, D., Boulay, C., Grivich, M. I., Artoni, F., Mullen, T., Delorme, A., & Makeig, S. (2025). The Lab Streaming Layer for synchronized multimodal recording. *Imaging Neuroscience*, 3. doi:10.1162/IMAG.a.136
- **[kunz2025inner]** Kunz, E. M., Abramovich Krasa, B., Kamdar, F., Avansino, D. T., Hahn, N., Yoon, S., Singh, A., Nason-Tomaszewski, S. R., Card, N. S., Jude, J. J., Jacques, B. G., Bechefsky, P. H., Iacobacci, C., Hochberg, L. R., Rubin, D. B., Williams, Z. M., Brandman, D. M., Stavisky, S. D., AuYong, N., Pandarinath, C., Druckmann, S., Henderson, J. M., & Willett, F. R. (2025). Inner speech in motor cortex and implications for speech neuroprostheses. *Cell*, 188(17), 4658–4673.e17. doi:10.1016/j.cell.2025.06.015
- **[lohe2009nonabelian]** Lohe, M. A. (2009). Non-Abelian Kuramoto models and synchronization. *Journal of Physics A: Mathematical and Theoretical*, 42(39), 395101. doi:10.1088/1751-8113/42/39/395101
- **[mcnemar1947]** McNemar, Q. (1947). Note on the sampling error of the difference between correlated proportions or percentages. *Psychometrika*, 12(2), 153–157.
- **[merity2016wikitext]** Merity, S., Xiong, C., Bradbury, J., & Socher, R. (2017). Pointer sentinel mixture models (*WikiText-103*). *International Conference on Learning Representations (ICLR)*.
- **[qwen2024qwen25]** Qwen Team (2024). Qwen2.5 Technical Report. *arXiv preprint arXiv:2412.15115*. (Used strictly offline as a quarantined static $dK/dt = 0$ readout harness.)
- **[radford2019gpt2]** Radford, A., Wu, J., Child, R., Luan, D., Amodei, D., & Sutskever, I. (2019). Language models are unsupervised multitask learners. *OpenAI technical report*. (Used strictly offline as a quarantined static $dK/dt = 0$ readout harness.)
- **[schalk2004bci2000]** Schalk, G., McFarland, D. J., Hinterberger, T., Birbaumer, N., & Wolpaw, J. R. (2004). BCI2000: a general-purpose brain-computer interface (BCI) system (PhysioNet EEGMMIDB). *IEEE Transactions on Biomedical Engineering*, 51(6), 1034–1043. doi:10.1109/TBME.2004.827072
- **[sharpe2026foundation]** Sharpe, M. (2026). Coherence Lattice Lean 4 Formal Spine (`project-89/Foundation`, Rung-0 BCI/Brain-Language Edges 1–27, 103 named theorems / 170 public declarations, 0 `sorry`, 0 custom axioms).
- **[sharpe2026paper08]** Sharpe, M. (2026). Zero-NN Neural-to-Language Manifold Alignment, Spatiotemporal Brain-Field Reconstruction, and 4D Chiral Gauge EEG. *Coherence Lattice Paper 08*, `project-89/platonic-manifolds`.
- **[tang2023semantic]** Tang, J., LeBel, A., Jain, S., & Huth, A. G. (2023). Semantic reconstruction of continuous language from non-invasive brain recordings. *Nature Neuroscience*, 26, 858–866 (OpenNeuro `ds003020`). doi:10.1038/s41593-023-01304-9
- **[umeyama1991]** Umeyama, S. (1991). Least-squares estimation of transformation parameters between two point patterns. *IEEE Transactions on Pattern Analysis and Machine Intelligence*, 13(4), 376–380. doi:10.1109/34.88573
- **[wilcoxon1945]** Wilcoxon, F. (1945). Individual comparisons by ranking methods. *Biometrics Bulletin*, 1(6), 80–83.
- **[willett2023speech]** Willett, F. R., Kunz, E. M., Fan, C., Avansino, D. T., Wilson, G. H., Choi, E. Y., Kamdar, F., Glasser, M. F., Hochberg, L. R., Druckmann, S., Shenoy, K. V., & Henderson, J. M. (2023). A high-performance speech neuroprosthesis. *Nature*, 620, 1031–1036. doi:10.1038/s41586-023-06377-x
