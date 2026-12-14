# Zero-NN Brain-to-Language Manifold Geometry: Vertical-Gauge Fluent Generation, Multi-Modality EEG Prior Transfer, and Closed-Loop Phase-Space Text Diffusion

**Author:** Michael Sharpe (Project 89 / Coherence Lattice)  
**Date:** December 13, 2026  
**Status:** Working Draft (`v0.2.1` · R2 Cold-Audited `PASS WITH MINOR NOTES` (`0 P0 · 0 P1`) · Pre-Figure Polish — no generated figures yet; held from public portal pending owner review & figures)  
**Repository:** `project-89/platonic-manifolds` (`experiments/zero_nn_eeg_manifold/`, `Pilots A–L2` and `K6–K10c`)  
**Lean 4 Formal Spine:** `project-89/Foundation` (`9` Rung-0 BCI/Brain-Language modules covering **`Edges 1–27`**: **`103` named `theorem` declarations** / **`170` total public `theorem`/`lemma` declarations**, `0 sorry`, `0` custom axioms, `#print axioms` $\subseteq$ `[propext, Classical.choice, Quot.sound]` independently verified across all `170` public declarations)  
**Audit Trail:** `40` completed independent Cold Adversarial Audit reports across `44` `.md` files preserved in `experiments/zero_nn_eeg_manifold/audits/` (excluding `3` prompt briefs and `1` self-declared incomplete early log; including R1 & R2 audits of Paper 09 by Claude Opus 5.5 [`R2: PASS WITH MINOR NOTES, 0 P0 / 0 P1`] and R1 & R2 audits of Pilot K10c + Muse Studio by Codex GPT-6.3 Astra [`R2: K10c REVISE / Studio HOLD`, with reachable `K2/M2/M4/M5/M8/M9/M10` code defects patched post-R2], also archived in [`audits/`](audits/))  
**Portable Brain Prior Artifact:** `experiments/zero_nn_eeg_manifold/prebuilt_manifolds/unified_zero_nn_brain_prior_v1.npz` (`105,300` bytes / `102.8 KB`, `zero_muse2_data_baked_in = True`)

---

## Abstract

Contemporary brain–computer interfaces (BCIs) and neural-to-language decoders rely overwhelmingly on deep neural networks trained via backpropagation on large subject-specific corpora, yielding opaque black boxes that break under hardware swaps, sensor drift, and non-stationary noise. Building on the Platonic Representation Hypothesis [huh2024platonic], non-Abelian Lohe coupled-oscillator geometry [lohe2009nonabelian], and Riemannian BCI decoding [barachant2012multiclass], we present a self-contained physical, mathematical, and empirical investigation of an alternative thesis: **neural activity and natural language share pre-existing, geometrically coupled manifolds** recoverable analytically through coupled-oscillator dynamics, non-Abelian gauge invariants, Wiener/Schur information geometry, and Legendre vertical-gauge transport — with **zero neural networks, zero backpropagation, and zero stochastic gradient descent** anywhere in the brain prior, coupler, oscillator, synchronization tracker, phase-space diffusion controller, or crystallization latch.

Every constructive law and every physical obstruction is first formalized in Lean 4 (**`Edges 1–27`**, **`103` named `theorem` declarations** / **`170` total public `theorem`/`lemma` declarations** across `9` Rung-0 modules, `0 sorry`, `0` custom axioms [sharpe2026foundation]) and then evaluated across four public human neural datasets — Kunz et al. intracortical inner speech [kunz2025inner], Tang et al. (`ds003020`) 3-human whole-brain story fMRI [tang2023semantic], PhysioNet 20-human `64ch` EEGMMIDB [schalk2004bci2000; goldberger2000physionet], and OpenNeuro `ds004408` Broderick `128ch` natural-speech EEG [broderick2018electrophysiological] — plus live 4-channel dry-contact consumer Muse 2 recordings via LSL [kothe2025lsl]:

1. **Intracortical Inner Speech & Cross-Human Semantic Alignment (`Pilots I2, F4c, J1, K3, K6`):** Coupling our pure-physics 2-substate articulatory decoder with the zero-NN `Wave 14A` coupled-oscillator language engine lowers strictly causal online word error rate on `100` held-out imagined sentences (`Kunz T12`) from `0.4889` (`I2`) to **`WER = 0.4619`** (`Word F1 = 0.6293`, **`20/98` novel exact**, `42/100` within-1-word, zero-LLM `CC50K` 4-way QA **`54/100`**, $p = 5.59 \times 10^{-10}$; paired improvement over `I2` is directional but not statistically significant at $\alpha = 0.05$, Wilcoxon $p = 0.1048$, McNemar $p = 0.0625$, while an unpublished in-house 7B neural reference reaches higher LLM-scored QA `62–68/100` at `WER = 0.4816–0.5037`). On 3-human whole-brain fMRI (`4` sealed test stories), native zero-NN decoding reaches **`75.86%` 2-way** (`52.47%` 4-way, `F4c` $z = 12.238$, $p = 0.0002$ floor; `J1` $z = 12.257$, $p = 0.0005$ floor), and strictly **zero-label** Dual-Gram alignment (`Edge 7a/7b`) transfers across unseen humans at **`74.17%`** (`UTS02`, $z = 7.565$) and **`66.00%`** (`UTS03`, $z = 8.425$) in `J1` (double-rigid `71.02% / 71.99%`; shifted calibration control `51.09% / 51.18%`; full-cortex `conv256` `K3` `70.02% / 67.51%`).
2. **Multi-Fiber Vertical-Gauge Fluent Brain-to-Voice (`Pilot K7`, `Edge 23`):** Naive global semantic tilting breaks grammar (`extPPL = 1041.64`). Partitioning the vocabulary into a frozen closed-class syntactic skeleton (`Fiber 0`, pointwise invariant $q(v) = p(v)$) plus open-class vertical fibers governed by an exact Legendre KL-budget solver (`Edge 23a–23d`, where `Edge 23d` proves $\exp(\overline{\mathrm{CE}}(q_t, p_t)) \le \exp(\overline{H}(q_t))\,e^\kappa$) cuts 3-human (`N = 198`) external perplexity **19×–30×** (`1041.64 → 34.14–54.77`, median `26.01–38.83`, `max_skeleton_kl = 2.78e-16`) while retaining **`69.06%–70.51%` 3-human mean 2-way (`71.66%–73.24%` pooled)** vs. `50.38%` shifted brain control (or up to `72.45%` mean / `76.55%` pooled at $\kappa = 3.5$, `extPPL = 100.86`; a 2-fiber ablation matches 128-fiber fluency at `52.32` vs. `54.77`).
3. **4D Chiral Gauge EEG, Parity-Odd Lateralization Recovery & Real-Time Drift Sync (`Pilots H2 v3, H2b, L1, L2, K6, K8, K9`, `Edges 12–17, 22, 24–25`):** Gain- and DC-invariant (`< 2e-11`) 4D chiral $\mathfrak{su}(2)_L \oplus \mathfrak{su}(2)_R$ gauge curvature lifts live cross-hardware Muse 2 `EO/EC` zero-shot **`AUC = 0.7755 → 0.8801`**, interleaved online `80.4%` (with chronological start-order asymmetry: `+21.4 pp` for running-center `78.6%` vs. `57.1%`, `+10.7 pp` for EMA `71.4%` vs. `60.7%`), and `k = 4` (`8s/class`) **`AUC = 0.9603`**. Lean `Edge 22` proves why the bilateral hemisphere swap $P_{LR} = (0\leftrightarrow 3)(1\leftrightarrow 2)$ is **proper** ($\det P_{LR} = +1 \in SO(4)$), leaving $E_L, E_R, \chi$ strictly invariant, and recovers the `20`-human `Left/Right MI` accuracy lost by global even-chiral features (`0.5039 → 0.5874`, $p_{\mathrm{Holm}} = 0.0172$ vs. `L2`; $p_{\mathrm{Holm}} = 1.0$ vs. no-gauge `0.5829`, while `Fists/Feet` drops `0.5598 → 0.5108`) via $P_{LR}$-odd currents. Anchor-gated dual-timescale `CLR` (`Edge 25`) prevents `56 s` dwell-time erasure (`0.7474 → 0.9615` `64ch`; `0.6850 → 0.8962` `4ch`) and recovers from `150°` full-$SO(D)$ drift + `2σ` offset (`0.1082 → 0.8718 / 0.9616` `64ch`; `0.1931 → 0.7695 / 0.8451` `4ch`), though at `k = 2` a simpler no-CLR `PureAnchorCentroid_k2` baseline scores slightly higher (`0.8861` `64ch`, `0.7762` `4ch`).
4. **Portable Zero-NN Brain Prior, Closed-Loop Phase-Space Diffusion & Exploratory Verbalizer Swap (`Pilots K10, K10b, K10c`, `Edges 26–27`):** Compiling PhysioNet `20`-human HD-EEG, Broderick `n = 2` speech EEG, 3-human Tang fMRI, and a Kunz reference slot into a **`102.8 KB` zero-Muse-leak prior** lifts live Muse 2 `k = 4` (`8s/class`) real-window balanced accuracy from `0.6989` (Muse-only) to **`0.8467` (`AUC = 0.9416`, `perm0` McNemar $p = 0.0063$; PhysioNet-only matches fused zero-shot `0.8619` vs. `0.8620`)**. **`[HYBRID / MC SIMULATION, N=1 pools]`:** Offline Monte Carlo resampling of the fixed $N = 1$ Muse 2 pools (`n = 46–60` windows) drives blind-polarity `CLR` crystallization to **`94.2%` commit rate at `97.7%` precision** (vs. `26.5%` fixed-threshold static control whose rank-order AUC is `0.9584`, and `3.17%` [`r = 4`] / `0.0%` [`r = 8`] pure white noise), passes **`4/4` Holm-4** paired tests across `N = 20` independent PhysioNet humans, and locks **`24/24` (`100%`)** hybrid unseen-story diffusion trajectories in `9.25` ticks (vs. `18/24`, `11.38` ticks baseline; simulator-conditional $p_{\mathrm{Holm2}} = 0.0040$). Exploratory pure-NumPy static ($dK/dt = 0$) verbalizer swaps (`Pilot K10c`, `n = 24`, `4` stories) hold `max_skeleton_kl ≤ 4.7e-16` but reveal **null semantic steering on frozen GPT-2 and Qwen2.5-0.5B vs. their own severed controls** ($p_{\mathrm{Holm3}} = 0.48–0.65$) and STEM/code boilerplate attractors **even with BOS priming** (`BOS vs no-BOS` $p_{\mathrm{Holm4}} = 1.0$), whereas 100% Zero-NN **`Wave 14A`** is the only arm significantly above its severed control (`0.6504`, $p_{\mathrm{Holm3}} = 0.0060$; `Wave 14A vs Qwen` $p_{\mathrm{Holm4}} = 0.456$).

All negative results, passive scalp-EEG semantic speech nulls, competing baselines, simulation boundaries, and finite-sample limits are documented on equal footing throughout and consolidated in Section 6.

---

## 1. Epistemic Contract & Lean-First Formal Spine (`Edges 1–27`)

### 1.1 Standing Philosophy & Six-Tier Evidence Classification

Every mechanism in the brain-side and coupling pipeline is constructed analytically from coupled-oscillator physics on living lattices ($dK/dt \neq 0$, governed by canonical `Spine.clr` and Coherence Capital $C = I_\phi \cdot \rho$) with **zero neural networks, zero backpropagation, and zero learned gradient weights**. Frozen open-weights language models (`GPT-2 124M` [radford2019gpt2], `Qwen2.5-0.5B` [qwen2024qwen25]) appear **strictly in Section 5.3 as quarantined static ($dK/dt = 0$) fluency readout harnesses** loaded via pure-NumPy `safetensors` (`zero torch/transformers`).

Every claim in this manuscript declares one of the ecosystem's **Six-Tier Evidence Classifications**:
1. **`PROVEN (Lean 4)`** — Deductively verified by the Lean 4 kernel (`0 sorry`, axioms $\subseteq$ `[propext, Classical.choice, Quot.sound]`). Proves the stated mathematical theorem under its explicit premises, not hardware or software runtime compliance.
2. **`ALGEBRAIC IDENTITY`** — Closed-form mathematical identity verified numerically at runtime ($\le 10^{-11}$ in float64).
3. **`MEASURED (Audited)`** — Reproducible empirical measurement on real human neural recordings with SHA-256-pinned JSON receipts and archived verbatim independent Cold Adversarial Audits.
4. **`PRELIMINARY / EXPLORATORY`** — Reproducible early findings, offline **`[HYBRID / MC SIMULATION, N=1 pools]`** closed-loop evaluations pairing real human EEG votes with real out-of-sample Tang fMRI semantic target vectors, small-$n$ verbalizer swaps (`K10c`, `n = 24`), and exploratory live engineering prototypes (`Muse Studio`).
5. **`HYPOTHESIS`** — Falsifiable theoretical or experimental proposals with explicit kill conditions (e.g., Phase 4 live multi-sitting human gates in Section 7).
6. **`FALSIFIED / RETIRED`** — Refuted hypotheses, passive scalp-EEG semantic nulls, and negative controls preserved permanently on equal footing.

### 1.2 The 9-Module Lean 4 Formal Spine (`Edges 1–27`: `103` Theorems / `170` Public Declarations)

To eliminate ambiguity in formal statement counts, we report **both** exact consistent counts across all nine Lean 4 modules in `foundation/Foundation/Rung0_Substrate/` (`foundation@main`, `0 sorry`, `0` custom axioms, `#print axioms` independently swept over all **`170` public declarations** [sharpe2026foundation]):
- **Consistent Rule A (`theorem` keyword only):** **`103`** named `theorem` declarations (`69` in `Edges 1–17` + `34` in `Edges 18–27`).
- **Consistent Rule B (all public `theorem` + `lemma` declarations):** **`170`** public statements (`87` in `Edges 1–17` + `83` in `Edges 18–27`; excluding private helpers).

| Lean 4 Module (`Foundation/Rung0_Substrate/`) | Edges | Named `theorem` | Public `thm+lem` | Core Mathematical Laws & Obstructions Proved (from Module Headers) | Audit Status |
|---|---:|---:|---:|---|---|
| **`ZeroNNBCIFailureEdgeTheorems.lean`** | `1–6` | `35` | `35` | Six Failure-Edge families: Berger unit-sphere mode collapse; SPD congruence sensor-gain cancellation; temporal lead-field kernel blind spot; unconstrained `CLR` absorbing capture & class-share guard; high-$D$ kNN hubness inversion; pre-norm Goldilocks norm corridor & block z-score label-shift threshold breach. | `PASS WITH MINOR CAVEATS (R3 conditional)` |
| **`ZeroNNBCISpeechAndCouplingLaws.lean`** | `7–11` | `16` | `16` | Dual-Gram $O(n)$ invariance & exact zero-label cross-human recovery (`Edge 7a/7b`); hub-discounting specificity & smooth sigmoid SNR gate (`Edge 8`); two-stage ridge contraction & homothety angle invariance (`Edge 9a–9c`); causal FoldCore autocorrelation saturation & refractory gate (`Edge 10`); ordered-trajectory dominance over bag-of-segments (`Edge 11`). *(Sherman–Morrison lives in `CausalBurgShermanMorrison.lean`.)* | `PASS (0 P0/P1/P2)` |
| **`ZeroNNBrainFieldReconstructionLaws.lean`** | `12–17` | `18` | `36` | Exact Schur-complement Wiener Loewner optimality & blind-spot span (`Edge 12`); orthonormal manifold denoising & Wiener-vs-hard-projection dominance (`Edge 13`); traveling-wave delay-embedding full-rank lift (`Edge 14`); discrete harmonic max principle (`Edge 15`); Fisher/Bayes DPI (`Edge 16a`) & cross-human prior-shrinkage crossover (`Edge 16c`); CAR invariance & lagged `wPLI` fabrication trap (`Edge 17c`). | `APPROVED (0 P0/P1/P2)` |
| **`ZeroNNAsymmetricBrainLanguageLaws.lean`** | `18–22` | `15` | `22` | Asymmetric cross-modal split-Wiener dominance (`Edge 18a`); syntactic zero-tax invariance (`Edge 18b`); multi-human pooling semantic mode unlock (`Edge 18c`); PoE temperature/floor bounds (`Edges 19–21`); **Edge 22** proper bilateral swap $P_{LR} \in SO(4)$ ($\det = +1$) chiral invariance (`bilateral_swap_in_so4_annihilates_chiral_energies`) & $P_{LR}$-odd lateralization currents (`bilateral_parity_odd_lateralization_currents_in_so4`). | `APPROVED (R2)` |
| **`ZeroNNFiberGaugeFluencyLaws.lean`** | `23` | `4` | `4` | Multi-fiber vertical gauge conservation & pointwise frozen skeleton identity $q(v) = p(v)$ (`Edge 23a`); Pythagorean multi-fiber KL chain rule with exact zero skeleton tax (`Edge 23b`); Legendre KL-budgeted existence, uniqueness & constrained optimality over fiber-marginal-conserving $q$ (`Edge 23c`); autoregressive trajectory ceiling $\exp(\overline{\mathrm{CE}}(q_t,p_t)) \le \exp(\overline{H}(q_t))\,e^\kappa$ (`Edge 23d`). | `APPROVED (R2)` |
| **`ZeroNNPhaseSpaceBrainManifoldCouplingLaws.lean`** | `24` | `4` | `5` | Coupled phase-space observer contraction & dynamic SNR gain (`Edge 24a`); canonical `CLR` coupling survival over frozen bridges (`Edge 24b`); bidirectional closed-loop reafferent-cut stability & echo elimination (`Edge 24c`); active perturbational interferometry Fisher gain over passive EEG (`Edge 24d`). | `APPROVED (R2)` |
| **`ZeroNNAnchorGatedRealtimeSyncLaws.lean`** | `25` | `4` | `4` | Anchor-gated dual-timescale sync vs. ungated fast-EMA dwell erasure (`Edge 25a`); sentence-anchor Procrustes identifiability & A-optimal SNR law (`Edge 25b`); synced fiber-gauge steering efficiency & misalignment tax (`Edge 25c`); closed-loop clause-anchor confirmation Bhattacharyya contraction (`Edge 25d`). | `APPROVED (R2)` |
| **`ZeroNNClosedLoopPhaseDiffusionLaws.lean`** | `26` | `4` | `41` | Open-loop echo divergence vs. damped closed-loop spherical phase diffusion (`Edge 26a`); multi-axis union-bound convergence ceiling (`Edge 26b`); blind canonical `CLR` crystallization latch fail-closed survival vs. supercritical locking (`Edge 26c`); personal FoldCore anisotropic whitening dominance over stateless frozen readout (`Edge 26d`). | `APPROVED (R2)` |
| **`ZeroNNUnifiedBrainPriorAndPolarityRandomizationLaws.lean`** | `27` | `3` | `7` | Blind randomized probe polarity ($\pi_{j,t} \sim \mathrm{Unif}(\{-1,+1\})$) exact bias annihilation & unbiased second-moment statistic (`Edge 27a`); inverse-variance precision fusion strict variance reduction (`Edge 27b`); mean-field `CLR` trajectory monotonicity & diffusion speedup under higher single-round accuracy (`Edge 27c`). | `APPROVED (R2)` |
| **Total Formal Spine** | **`1–27`** | **`103`** | **`170`** | **`0 sorry` · `0` custom axioms · all `170` public decls verified in `[propext, Classical.choice, Quot.sound]`** | **All Cold-Audited** |

*(Audit note on `Edges 1–6`: Opus 5.5 R3 issued `PASS WITH MINOR CAVEATS (conditional)` requesting five P1 documentation/ledger updates before external citation; no subsequent closure re-audit was run on `Edges 1–6` specifically, while `foundation@main` builds cleanly with zero warnings.)*

---

## 2. Pillar I: Foundational Neural-Manifold Alignment & Non-Invasive EEG Physics

To make this manuscript self-contained, we synthesize the verified empirical anchors spanning invasive inner speech, whole-brain fMRI, and non-invasive scalp EEG — incorporating the `Pilot K6` pure-physics `Wave 14A` and `Edge 22` parity upgrades atop the Paper 08 baseline [sharpe2026paper08].

### 2.1 Strictly Causal Zero-NN Intracortical Inner Speech (`Kunz T12`, `Pilots I2 & K6`) [`MEASURED (Audited)`]

On `100` held-out imagined (pure inner speech) sentences from participant `T12` (`98` strictly novel vs. training [kunz2025inner]), all feature centering is strictly causal online (running past bins with train-prior shrinkage $N_0 = 300$), and all hyperparameters are locked on a disjoint `40`-sentence training-only validation split. Combining `Pilot I2`'s 2-substate articulatory LDA oscillator decoder with a validation-locked convex Product-of-Experts (`lam_w14a = 0.30`) into our pure-physics `Wave 14A` coupled-oscillator language engine (`Pilot K6 Part B`, **zero neural weights, zero LLM prompts**) yields the lowest strictly causal zero-NN WER tested to date, alongside explicit paired tests [wilcoxon1945; mcnemar1947] and full controls:

| Arm / Method (`Kunz T12`, `100` Held-Out Imagined Sentences) | Causality | Neural Weights | LM PPL | WER $\downarrow$ | Word F1 $\uparrow$ | Exact (`Novel/98`) | Within-1-Word | `CC50K` 4-Way QA (`2-Way`) | `CC50K` Binom $p$ |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `I2` Primary (2-substate articulatory LDA + train-360 LM) | Causal Online | **0** | `16.64` | `0.4889` | `0.6163` | `16` (`15/98`) | `38` | `52/100` (`72/100`) | `6.58e-09` |
| **`K6` `Wave 14A` Convex PoE (val-locked `λ = 0.30`)** | **Causal Online** | **0** | **`11.11`** | **`0.4619`** | **`0.6293`** | **`21` (`20/98`)** | **`42`** | **`54/100` (`74/100`)** | **`5.59e-10`** |
| `K6` `Wave 14A` Only (zero Kunz LM, `ε = 0.02`) | Causal Online | **0** | `15.26` | `0.5135` | `0.5895` | `14` (`14/98`) | `40` | `49/100` (`68/100`) | `1.99e-07` |
| `K6` Negative Control (shuffled `Wave 14A` prior) | Causal Online | **0** | `233.28` | `0.7346` | `0.3725` | `3` (`3/98`) | `15` | `38/100` (`67/100`) | `2.75e-03` |
| *In-house Neural Ref (unpublished):* `RuxyTrace E2E CoT` (`Qwen2.5-7B`) | Neural Batch | `~7B` | — | `0.5037` | — | `21` | — | `62/100` (`82/100` LLM-QA) | — |
| *In-house Neural Ref (unpublished):* `RuxyTrace Full Lattice CoT` (`Qwen2.5-7B`) | Neural Batch | `~7B` | — | `0.4816` | — | `20` | — | `68/100` (`77/100` LLM-QA) | — |

**Verified findings and honest caveats:**
- Point-estimate WER drops by `-2.70` percentage points from `I2` (`0.4889`) to `K6` PoE (`0.4619`; `19` edit-distance wins vs. `7` losses; `6` vs. `1` discordant exact-match wins), with neutral derangement QA null `24.3% / 49.2%`. However, the paired `K6 PoE vs I2` improvement is **not statistically significant at $\alpha = 0.05$** (one-sided paired Wilcoxon edit-distance $p = 0.1048$; exact McNemar $p = 0.0625$). Both `K6` PoE and `Wave 14A`-only strongly beat the shuffled-LM negative control (Wilcoxon $p < 10^{-4}$, McNemar $p \le 4.9 \times 10^{-4}$).
- The shuffled-LM negative control degrades WER sharply (`0.7346`) yet still retains above-chance semantic QA (`38/100`, $p = 0.0027$), confirming that substantial word-level semantic signal is already carried by the pure-physics articulatory decoder itself.
- The `RuxyTrace` baselines are **unpublished in-house `Qwen2.5-7B-Instruct` pipelines** (`~7B` weights, local untracked summary); `K6` PoE achieves lower WER than both, while both neural references score higher on LLM-judged QA (`62` and `68` vs. `54`, evaluated by a different LLM-QA metric).

### 2.2 Whole-Brain Semantic Geometry & Zero-Label Cross-Human Sync (`Tang ds003020`, `Pilots F4c, J1 & K3`) [`MEASURED (Audited)`]

On OpenNeuro `ds003020` [tang2023semantic] (`4` sealed test stories `sweetaspie`, `againstthewind`, `myfathershands`, `thetiniestbouquet`; `0` straddling segments; train-only locked `trim = 5` TRs; within-story circular shift with zero cross-story wrap):
- **Native `UTS01` (`24` train stories, interior-GCV spectral ridge into zero-NN `CC50K`):** **`75.86%` 2-way**, **`52.47%` 4-way**, **`31.18%` 10-way** (`tr_ccos = 0.1462`; in `F4c` with `5,000` shift draws: $z = 12.238$, $p = 0.0002$ floor; in `J1` with `2,000` shift draws: $z = 12.257$, $p = 0.0005$ floor).
- **Strictly Zero-Label Cross-Human Sync (`Edge 7a/7b`, `Pilot J1` & `Pilot K3`):** Aligning unseen humans `UTS02` and `UTS03` onto `UTS01`'s frozen semantic bridge using **zero word or semantic labels** from the new human (only `8` shared unlabeled calibration stories disjoint from test, via orthogonal Procrustes / Dual-Gram alignment [umeyama1991]):
  - **`Pilot J1` (`CC50K` ridge, `8` unlabeled cal stories):** `stage1_sync_to_frozen_main_ridge` reaches **`74.17%` 2-way** ($z = 7.565$) on `UTS02` and **`66.00%` 2-way** ($z = 8.425$) on `UTS03`; `stage1_double_rigid_procrustes` reaches **`71.02%`** ($z = 6.820$) on `UTS02` and **`71.99%`** ($z = 8.160$) on `UTS03`. The time-shifted calibration negative control collapses to chance: **`51.09%`** ($z = 0.632$) on `UTS02` and **`51.18%`** ($z = 1.585$) on `UTS03`.
  - **`Pilot K3` (full-cortex `94,251–95,556` voxels, unified `conv256` backbone, `8` unlabeled cal stories):** raw continuous `stage3` check reaches **`70.02%` 2-way** ($z = 7.764$) on `UTS02` and **`67.51%` 2-way** ($z = 10.129$) on `UTS03` (vs. `74.50%`, $z = 12.676$ native `UTS01`).

### 2.3 Non-Invasive Scalp EEG: Traveling-Wave Lifting, 4D Chiral Gauge & `Edge 22` Parity Recovery (`Pilots H2 v3, H2b, L1, L2, K6`) [`MEASURED (Audited)`]

Across `20` PhysioNet EEGMMIDB humans [schalk2004bci2000; goldberger2000physionet], `128ch` Broderick EEG [broderick2018electrophysiological], and live `4ch` consumer Muse 2 recordings [kothe2025lsl]:

1. **Sensor Scaling & Traveling-Wave Brain-Field Reconstruction (`Pilots H2 v3 & L1`, `Edges 12–17`):**
   - On PhysioNet `20`-human motor imagery (`H2 v3`, `imagined_fists_vs_feet`), `16ch` layouts recover most of full `64ch` laboratory performance (`band5` mean within-subject AUC `0.6883` vs. `64ch` `0.7373`; `bucket_free` offline balanced acc `0.6350` vs. `64ch` `0.6533`), whereas `4ch` rim headbands suffer the proven crown blind spot (`band5` AUC `0.5336`, `bucket_free` `0.5450`).
   - Traveling-wave Wiener delay lifting (`L1`, `4ch → 60ch` LOSO across `20` humans) improves unobserved electrode reconstruction monotonically from graph harmonic interpolation (`R² = 0.1253`) → instantaneous Wiener (`0.2373`, `60/60` electrodes $> 0$) → causal wave (`0.2478`, $p = 0.0319$) → **symmetric wave (`0.2598`, $r = 0.5039$, $p = 0.0164$)**. Cross-human `Edge 13` manifold denoising matches the closed-form Lean MSE law within **`0.092%`** across positive-gain regimes (`+1.23` to `+9.32 dB` SNR gain). Within-subject `128ch` super-resolution on Broderick `sub-001` (`n = 1` subject; cross-subject `sub-001 → sub-002` Wiener $R^2$ is negative, `-0.43` to `-1.93`) scales **`R² = 0.3686 → 0.5836 → 0.7702 → 0.8579`** (`4/8/16/32ch`).
2. **4D Chiral $\mathfrak{su}(2)_L \oplus \mathfrak{su}(2)_R$ Gauge Curvature & Cross-Hardware Muse 2 Transfer (`Pilot L2`):**
   - Replacing amplitude-dependent features with `360D` hardware-gain and DC-offset invariant (`err ≤ 2e-11` under `37×` gain + `1240 µV` DC shift) 4D chiral gauge curvature $F_{ij}$ lifts live cross-hardware Muse 2 `EO/EC` zero-shot **`AUC = 0.7755 → 0.8801`**, strictly causal zero-label interleaved online accuracy to **`80.36%`** (noting chronological start-order asymmetry flagged in the `L2` audit: `+21.4 pp` on `causal_running_center` [`78.57%` `EC→EO` vs. `57.14%` `EO→EC`] and `+10.7 pp` on `causal_ema_drift_tracker` [`71.43%` vs. `60.71%`]), and `k = 4` (`8s/class`) prior-shrunk **`AUC = 0.9603`** (vs. `0.8053` Muse-only). Stationary-forgetting Causal Burg innovation detects unlabeled transitions in **`20/20` humans (`EO→EC`, `AUROC = 0.835`, $p = 10^{-6}$)** and **`16/20` humans (`EC→EO`)**.
3. **Resolving the Lateralized Motor-Imagery Paradox (`Edge 22`, `Pilot K6 Part C`):**
   - In `Pilot L2`, adding global 4D chiral gauge curvature degraded `20`-human lateralized `Left vs. Right Hand` motor imagery (`0.5829 → 0.5039`), an honest negative preserved in Paper 08 [sharpe2026paper08].
   - **Exact Lean `Edge 22` group geometry (`bilateral_swap_in_so4_annihilates_chiral_energies` & `bilateral_parity_odd_lateralization_currents_in_so4`):** Across the 4-channel rim `(TP9=0, AF7=1, AF8=2, TP10=3)`, the bilateral left–right hemisphere swap $P_{LR} = (0\leftrightarrow 3)(1\leftrightarrow 2)$ is a **proper rotation** ($\det P_{LR} = +1$, $P_{LR} \in SO(4)$), NOT an improper reflection! Because $P_{LR} \in SO(4)$, it **preserves** the self-dual energy $E_L$, the anti-self-dual energy $E_R$, and the chiral asymmetry $\chi = E_L - E_R$ identically (by contrast, only an improper single-pair swap $R_{12} = (1\leftrightarrow 2)$ with $\det R_{12} = -1 \in O(4)\setminus SO(4)$ exchanges $\mathfrak{su}(2)_L \leftrightarrow \mathfrak{su}(2)_R$ and flips $\chi \to -\chi$). Every $SO(4)$-invariant gauge scalar is therefore structurally blind to bilateral hemisphere swaps.
   - Incorporating exact **$P_{LR}$-odd lateralization currents** $(\Omega_{03}, \Omega_{12}, \Omega_{01}^2 - \Omega_{23}^2)$ inside a parity-split dual-GCV manifold (`P_LR_flip_err = 0.0`) recovers the `Left/Right MI` accuracy lost by `L2`'s global even-chiral features (`0.5039 → 0.5874`, $p_{\mathrm{Holm}} = 0.0172$ vs. `L2` [holm1979]), while **not** outperforming the `scale_inv_base_no_gauge` baseline (`0.5829`, $p_{\mathrm{Holm}} = 1.0$) and showing trade-offs on `Rest/MI` and `Fists/Feet`:

| Feature Representation (`20` Humans, `4ch` Rim LOSO, `Pilot K6 Part C`) | Dim | `EO / EC` AUC | `Rest / MI` AUC | **`Left / Right MI` AUC** | `Fists / Feet` AUC | Holm $p$ (`L/R MI`) |
|---|---:|---:|---:|---:|---:|---|
| `scale_inv_base_no_gauge` (no gauge baseline) | `179` | `0.9555` | `0.7363` | `0.5829` | `0.5598` | Ref (no-gauge) |
| `L2_scale_inv_plus_gauge_chiral` (even-dominated) | `360` | `0.9636` | `0.7474` | `0.5039` *(degraded)* | `0.5429` | Ref (`L2`) |
| `edge22a_so4_even_chiral_only` (strictly $P_{LR}$-even) | `85` | `0.6484` | `0.6282` | `0.4511` *(`6/20 > 0.5`)* | `0.4879` | Below chance |
| `edge22c_so4_odd_plus_symlag` (strictly $P_{LR}$-odd) | `120` | `0.6203` | `0.5664` | `0.5807` | `0.5148` | `0.0028` vs. even-only |
| `scale_inv_plus_edge22c_odd` | `299` | `0.9536` | `0.7287` | `0.5818` | `0.5605` | `0.00171` vs. `L2` |
| **`edge22_parity_split_dual_gcv` (even + odd split)** | **`427`** | **`0.9675`** | `0.7438` | **`0.5874`** | `0.5108` *(drops)* | `0.01716` vs. `L2`; **`1.0` vs. no-gauge** |

*(Honest note: `EO/EC` for `parity_split` vs. `L2` is `0.9675` vs. `0.9636`, $p_{\mathrm{Holm}} = 0.963$, not a significant gain; `even_chiral_only` scores `0.4511` [`6/20` above chance], systematically below chance rather than strictly `0.50`; and `Fists/Feet` drops from `0.5598` to `0.5108` under `parity_split`.)*

---

## 3. Pillar II: Vertical-Gauge Fluent Brain-to-Voice Generation (`Pilots K6 & K7`, `Edge 23`) [`MEASURED (Audited)`]

A central barrier in early pure-physics brain-to-voice decoding (`Pilots K3–K6`) was the **fluency–fidelity tradeoff**: applying a global semantic energy tilt $\exp(\beta\,e_{\text{brain}}(v))$ across the entire vocabulary produced strong semantic grounding (`73.44%` 3-human mean 2-way, `79.30%` 3-human pooled in `K6`) at the cost of shattered grammatical prose (`ext_mkn4_ppl = 1041.64`, median `799.43`).

### 3.1 Exact Multi-Fiber Vertical Gauge Conservation (`Edge 23a–23d`) [`PROVEN (Lean 4)`]

Lean module `ZeroNNFiberGaugeFluencyLaws.lean` (`Edge 23`) formalizes how semantic steering and syntactic fluency can be **geometrically decoupled** by partitioning the vocabulary over a fiber bundle $\pi: \mathcal{V} \to \mathcal{F}$ consisting of a frozen closed-class syntactic skeleton (`Fiber 0`: determiners, auxiliaries, prepositions, pronouns, punctuation) and open-class vertical syntactic fibers:
$$q_\beta(v) \;=\; p(\pi(v)) \cdot \frac{p(v \mid \pi(v))\,\exp(\beta\,e_{\text{brain}}(v))}{\sum_{u \in \pi^{-1}(\pi(v))} p(u \mid \pi(v))\,\exp(\beta\,e_{\text{brain}}(u))}, \qquad e_{\text{brain}}|_{\text{Fiber } 0} \equiv 0.$$

The four Lean theorems prove exact per-slot and trajectory laws (stated verbatim with full hypotheses):
1. **Pointwise Frozen Syntactic Skeleton (`Edge 23a`, per-slot):** $q_\beta(v) = p(v)$ identically for every closed-class token $v \in \text{Fiber } 0$, and every fiber marginal mass $Q(f) = P(f)$ is conserved exactly.
2. **Pythagorean KL Decomposition (`Edge 23b`, per-slot):** $D_{\mathrm{KL}}(q_\beta \| p) = D_{\mathrm{KL}}(Q \| P) + \sum_f P(f)\,D_{\mathrm{KL}}(q_\beta(\cdot|f) \| p(\cdot|f))$, with the skeleton tax $D_{\mathrm{KL}}(Q \| P) \equiv 0$.
3. **Legendre KL-Budget Existence, Uniqueness & Constrained Optimality (`Edge 23c`, per-slot):** Whenever $0 < \kappa < \kappa_{\max}$ and at least one non-skeleton fiber contains a distinct-energy token pair with positive prior mass, there exists a unique $\beta^*(\kappa) > 0$ attaining $D_{\mathrm{KL}}(q_{\beta^*} \| p) = \kappa$ and uniquely maximizing $\mathbb{E}_q[e_{\text{brain}}]$ **among all fiber-marginal-conserving distributions $q$** satisfying $D_{\mathrm{KL}}(q \| p) \le \kappa$.
4. **Autoregressive Trajectory Cross-Entropy Ceiling (`Edge 23d`, trajectory-level):** Across a generated sequence of length $L$ with per-slot budget $D_{\mathrm{KL}}(q_t \| p_t) \le \kappa$, Lean (`autoregressive_sequence_kl_budget_perplexity_ceiling`) proves:
$$\exp\!\left(\frac{1}{L}\sum_{t=1}^L \mathrm{CE}(q_t, p_t)\right) \;\le\; \exp\!\left(\frac{1}{L}\sum_{t=1}^L H(q_t)\right) \cdot e^{\kappa}.$$
   *Critical mathematical precision (verified in `reproduce.py`):* The bound is relative to the **tilted entropy $H(q_t)$**, NOT the unsteered prior perplexity $\mathrm{PPL}(p_t) = \exp(H(p_t))$. If brain energy flattens a sharp prior — e.g., $p = (0.99, 0.01)$, $E = (0, 1)$, $\beta = \ln 99 \implies q = (0.5, 0.5)$, $\kappa = D_{\mathrm{KL}} = 1.614$ — then $\mathrm{PPL}_{\mathrm{CE}}(q, p) = 10.0504 > e^\kappa\,\mathrm{PPL}(p) = 5.3146$, whereas Lean's exact bound $e^\kappa \exp(H(q)) = 10.0504$ holds with equality. Any empirical comparison of $\mathrm{PPL}_{\mathrm{CE}}(q, p)$ against $e^\kappa\,\mathrm{PPL}_{\text{severed}}$ is therefore an empirical observation rather than a consequence of `Edge 23d`.

### 3.2 Empirical Results Across 3 Humans (`Pilot K7`, `N = 198` Sealed Segments)

Evaluating bit-identical `Wave 14A` pure-physics generation across all `3` Tang humans (`UTS01` native + `UTS02`/`UTS03` strictly zero-label synced; `N = 198` = `3 × 66` sealed 20s segments; `0.0%` WikiText-103 overlap [merity2016wikitext]; `Edge 20b/c` Strike Depression `u = 0.65, α = 0.12`):

| Arm (`Pilot K7`, 3-Human Mean & Pooled, `N = 198`, Zero NNs) | `WT-103 2w` (3h Mean) | `WT-103 2w` (3h Pooled) | `ext_mkn4_ppl` Mean (Median) | `stem5_f1` | Syntax Glitches | `max_skeleton_kl` |
|---|---:|---:|---:|---:|---:|---:|
| `k6_baseline_global_tilt_b3p2` (unconstrained tilt) | `0.7344` | `0.7930` | `1041.64` (`799.43`) | — | `0.0202` | — |
| `k7_fiber128_kl_k1p0_beam6` (`κ = 1.0`, `128` fibers) | `0.6906` | `0.7166` | **`34.14` (`26.01`)** | — | `0.0000` | `< 1e-15` |
| `k7_fiber2_kl_k2p0_beam6` (`κ = 2.0`, **`2`-fiber ablation**) | `0.7130` | `0.7734` | **`52.32`** | `0.0519` | `0.0253` | `< 1e-15` |
| **`k7_fiber128_kl_k2p0_beam6` (`κ = 2.0`, `128` fibers)** | **`0.7051`** | **`0.7324`** | **`54.77` (`38.83`)** | `0.0477` | `0.0051` | **`2.78e-16`** |
| `k7_fiber128_kl_k3p5_beam6` (`κ = 3.5`, `128` fibers) | `0.7245` | `0.7655` | `100.86` (`79.82`) | — | `0.0152` | `< 1e-15` |
| `k7_shifted_brain_f128_k2p0_beam6` (time-shifted control) | `0.5038` | `0.4900` | `55.40` (`42.50`) | — | `0.0101` | `< 1e-15` |
| `k7_severed_voice_beam6` (unsteered prior control) | `0.4918` | `0.4918` | `16.07` (`16.75`) | **`0.0683`** | `0.0000` | `0.0` |

**Verified findings and honest caveats:**
- Within the **`34.14–54.77`** external perplexity band (`κ = 1.0–2.0`, a **19×–30×** drop from `1041.64`), `128`-fiber vertical gauge retains **`69.06%–70.51%` 3-human mean 2-way (`71.66%–73.24%` pooled)** vs. `50.38%` shifted control (`max_skeleton_kl = 2.78e-16`, `max_fiber_marg_err = 4.44e-16`). Pushing to `κ = 3.5` reaches `72.45%` mean (`76.55%` pooled) at `ext_mkn4_ppl = 100.86`.
- **Important ablations and negative checks:** (i) The simpler **`2`-fiber ablation** (`Fiber 0` frozen skeleton + single open-class fiber: `ext_mkn4_ppl = 52.32`, `WT-103 2w = 0.7130`; `33.28` vs. `34.14` at `κ = 1.0`) matches `128`-fiber fluency and semantics (no significant advantage for 128 over 2 fibers), showing that the dominant fluency gain comes from **freezing `Fiber 0`**; (ii) deterministic syntax-glitch reduction vs. baseline is not statistically significant (`p_Holm = 1.0`, only `3/66` segments differ); (iii) lexical overlap `stem5_f1` for steered arms (`0.0477–0.0519`) lies **below** the unsteered severed floor (`0.0683`), confirming semantic gist recovery rather than verbatim transcription; and (iv) `K7`'s severed internal `expected_ce_ppl` is `196.37` (vs. `253.89` in `K9/K10c`'s greedy/different horizon).

---

## 4. Pillar III: Phase-Space EEG Coupling & Anchor-Gated Real-Time Sync (`Pilots K8 & K9`, `Edges 24–25`)

To bring non-invasive EEG into real-time interaction with the Living Mind oscillator manifold, three dynamical pathologies must be addressed analytically: (i) static snapshot loss of phase dynamics, (ii) closed-loop reafferent echo and endogeneity bias, and (iii) online drift vs. dwell-time erasure.

### 4.1 Phase-Space Observer Coupling & Efference-Copy Echo Cancellation (`Pilot K8`, `Edge 24`)

1. **Dynamic Phase-Space Gain & Static-Coupling Control on Live Muse 2 [`MEASURED (Audited)`]:** Feeding 4-channel consumer Muse 2 `EO/EC` into a coupled complex oscillator phase-space observer lifts ROC AUC from **`0.8178` (`Static_Snapshot_Cov`) → `0.8978` (`LivingMind_PhaseSpace_Observer`) / `0.9044` (`±0.008`, 20-seed label-blind `LivingMind_PhaseSpace_CLR`)**. *Honest control disclosure:* `CausalMeanEMA` (with `mean |dK/dt| = 0.0`, adaptive causal mean-centering without living coupling dynamics) achieves the **same `0.9044` AUC** as `LivingMind_PhaseSpace_CLR`, isolating causal temporal centering rather than coupling plasticity alone as the primary driver of the `0.8978 → 0.9044` edge.
2. **Forensic OpenNeuro `ds004408` Alignment Audit [`MEASURED (Audited)`]:** Forensic timestamp auditing exposed why naive Broderick `sub-001` TRFs fail (`r = -0.009`): `sub-001` EEG files carry exact-integer truncated durations with variable `+7.9 s` to `+23.3 s` excess over audio, whereas `sub-002/004/005` maintain consistent `+3.3 s` to **`+5.27 s`** offsets (`sub-002` `6/6` positive runs, `r = +0.063`).
3. **Closed-Loop Reafferent Cut (`Edge 24c–24d`) [`PRELIMINARY / EXPLORATORY` (hybrid)]:** On real-EEG drives (`4 Hz` Broderick `sub-002 TP9` and `10 Hz` Muse 2 `TP9`) with simulated closed-loop feedback gain $g$, naive zero-delay recursive least squares suffers closed-loop endogeneity bias; inserting `4.0 s` (`256` ticks) of open-loop instrumental white dither ($\sigma = 0.30$) enters the `Edge 24c` stability corridor before closing the loop and suppresses reafferent echo even at zero delay.

### 4.2 Anchor-Gated Dual-Timescale Sync & Catastrophic `150°` Drift Recovery (`Pilot K9`, `Edge 25`)

Ungated fast online EMA trackers suffer **`Edge 25a` dwell-time erasure**: whenever a user holds one cognitive state for tens of seconds, an ungated fast tracker absorbs the sustained intent into its running baseline. Conversely, frozen bridges collapse when the headset is reseated or rotates.

Across all **`20` PhysioNet humans** under counterbalanced `56 s` chronological dwell blocks (`EO→EC` and `EC→EO`) AND under coordinate-mixing **`150°` full-$SO(D)$ drift + `2σ` offset** [`MEASURED (Audited)`]:

| Condition (`20` PhysioNet Humans, Counterbalanced `56 s` Dwell, `Pilot K9 Part A`) | Montage | Frozen Phase-Space | Ungated FastEMA / BlindOja `CLR` | **`PureAnchorCentroid_k2` (no CLR)** | **Anchor-Gated Dual-Timescale `CLR`** |
|---|---|---:|---:|---:|---:|
| Clean `56 s` chronological dwell (`EO↔EC`) | `64ch` | `0.9483` | `0.7474` *(dwell erasure)* | — | `0.9615` (`k = 2`; `p_Holm = 1.0` vs. Frozen) |
| Clean `56 s` chronological dwell (`EO↔EC`) | `4ch` rim | `0.8872` | `0.6850` *(dwell erasure)* | — | `0.8962` (`k = 2`; `p_Holm = 1.0` vs. Frozen) |
| **Catastrophic `150°` full-$SO(D)$ drift + `2σ` offset** | `64ch` | `0.1082` *(collapsed)* | `0.3836` | **`0.8861`** *(beats `CLR k2`)* | `0.8718` (`k = 2`) / **`0.9616`** (`k = 4`) |
| **Catastrophic `150°` full-$SO(D)$ drift + `2σ` offset** | `4ch` rim | `0.1931` *(collapsed)* | `0.3853` | **`0.7762`** *(beats `CLR k2`)* | `0.7695` (`k = 2`) / **`0.8451`** (`k = 4`) |

**Key controls and honest caveats in `Pilot K9`:**
- **Simpler baseline wins at `k = 2` under `150°` drift:** `PureAnchorCentroid_k2` (no `CLR` coupling update) outperforms `AnchorGated_DualTimescale_CLR_k2` at both `64ch` (`0.8861` vs. `0.8718`, `2` wins / `10` losses, raw $p = 0.012$, $p_{\mathrm{Holm}} = 0.096$) and `4ch` (`0.7762` vs. `0.7695`). On clean dwell, `AnchorGated` vs. `Frozen` is indistinguishable ($p_{\mathrm{Holm}} = 1.0$ at both montages); the advantage of anchor-gating is specifically preventing dwell erasure relative to ungated trackers while enabling recovery under severe drift (`k = 4` reaches `0.9616` / `0.8451`).
- **`K9 Part C` (`Wave 14A` steering under `150°` drift, `66` sealed Tang segments):** `Frozen_Drifted_LiveCLR_FailClosed` detects drift blindly and drops $\kappa_{\mathrm{eff}} \to 0$, returning to unsteered prose (`254.6` expected CE PPL, `0.0` skeleton KL, `0.5026` severed) rather than tilted drifted output (`516.2` expected CE PPL — noting that expected CE PPL measures divergence from the prior rather than intrinsic prose quality, as the oracle undrifted ceiling itself scores `628.77`). With `48` A-optimal anchors (`cond = 639.9` vs. `2713.4` clustered), `SentenceAnchor` reaches `0.5543` and **`WordAnchor`** reaches `0.5727` (`conv256 0.5669–0.5781`, vs. `0.6028 / 0.6091` undrifted ceiling and `0.5198` clustered), **but neither is statistically significant**: `SentenceAnchor` gives $p = 0.101$ vs. severed and $p = 0.224$ vs. frozen-drifted, while `WordAnchor` gives $p = 0.2335$ vs. frozen-drifted (not tested against severed).
- **`K9 Part B1` (honest null disclosure):** Direct within-session 5-sentence reading on `4ch` Muse 2 (`2` reps × `5` sentences) remained underpowered across all sessions and arms: Session 1 static scored `0.40` 5-way / `0.675` 2-way ($p = 0.106–0.268$), Session 1 LivingMind scored `0.30 / 0.55`, and Session 2 scored `0.20 / 0.45`.

---

## 5. Pillar IV: Closed-Loop "Reading-as-Writing" Diffusion, Portable Brain Prior & Exploratory Verbalizer Swap (`Pilots K10, K10b, K10c`)

> **Mandatory Simulation Disclosure (`[HYBRID / MC SIMULATION, N=1 pools]`):** Every closed-loop commit rate, precision, false-commit rate, and `24/24` trajectory lock metric in Sections 5.1–5.3 comes from **offline Monte Carlo resampling of fixed $N = 1$ Muse 2 empirical window pools (`n = 46–60` windows)** paired with real unseen Tang fMRI target vectors (and `N = 20` PhysioNet LOSO pools where noted). No live human closed-loop EEG-to-text session has been completed yet (Section 7). All Part C p-values are **simulator-conditional** given the fixed $N = 1$ Muse window pools, not independent-trial inference.

The UX and dynamical hypothesis motivating this architecture is that **continuous open-loop streaming of noisy scalp EEG into text creates unstable cognitive echo loops**: reading misdecoded words perturbs the user's scalp EEG immediately. Instead, we formulate non-invasive brain-to-language interaction as **two-timescale closed-loop phase-space text diffusion** ("Reading-as-Writing"):
1. **Fast inner phase settling (`Wave 30` on $S^{15}$):** A calm draft phrase (or single word at the cursor in Phase 4) sits stationary on screen while the user reads it and provides sequential feedback ticks.
2. **Blind randomized probe polarity (`Edge 27a`):** Each probe flips polarity $\pi_{j,t} \sim \mathrm{Unif}(\{-1, +1\})$, mathematically annihilating *any* constant classifier threshold offset ($\mathbb{E}[\pi_{j,t}\,v_t] = 0$ identically at chance $p = 0.50$).
3. **Blind canonical `CLR` crystallization latch (`Edge 26c`):** Accumulating the unbiased U-statistic $c_t = \frac{1}{r}\sum_j \frac{S_{j,t}^2 - t}{t(t-1)}$ (or spherical $S^3$ order-parameter U-statistic) drives $K_{t+1} = \mathrm{clamp}(K_t + \eta_K[\tilde{c}_t R_0(K_t) - 2K_t/r_c])$. On pure chance or unaligned streams, $\mathbb{E}[c_t] = 0$, keeping $K_t$ subcritical in expectation (`Edge 26c` / `Edge 27c` mean-field analysis) and suppressing false commits to `~0–3%` (not strictly zero due to finite-sample tail fluctuations).

### 5.1 Fail-Closed Blind `CLR` Latch & Polarity Randomization (`Pilot K10`, `Edge 26`) `[HYBRID / MC SIMULATION, N=1 pools]`

| Source & Rank (`Pilot K10 Part B`, Blind Randomized Polarity $\pi_{j,t}$, Offline MC) | Single-Round $p_{\mathrm{bal}}$ | Static `T = 6` False Commits | Living `CLR` Commit Rate | Living `CLR` Precision \| Commit | Living `CLR` False Commits | Mean Ticks to Lock |
|---|---:|---:|---:|---:|---:|---:|
| Real Muse 2 Pool `4ch EO/EC` (`r = 4`) | `0.7667` | `0.3217` | `0.7367` | `0.9095` | `0.0667` | `9.88` |
| Real Muse 2 Pool `4ch EO/EC` (`r = 8`) | `0.7667` | `0.4867` | `0.8450` | `0.8166` | `0.1550` | `9.84` |
| PhysioNet `20`-Human `4ch` (`r = 4`, per-subj) | — | `0.3958` | `0.5667` | `0.7591` | — | — |
| PhysioNet `20`-Human `64ch` (`r = 4`, per-subj) | — | `0.2963` | `0.6862` | `0.7831` | — | — |
| **Hard Boundary: 50-Perm Shuffled Muse 2 (`r = 4`)** | `0.517` | `0.8970` | `0.0437` | — | **`0.0300`** | — |
| **Hard Boundary: 50-Perm Shuffled Muse 2 (`r = 8`)** | `0.502` | `0.9823` | `0.0193` | — | **`0.0137`** | — |
| **Hard Boundary: Pure White Noise (`K10`, `r = 4` / `r = 8`)** | `0.4886` (`r=8`) | — | — | — | **`0.0117` / `0.0033`** | — |
| **Honest Negative: Real Muse 2 Single-Word Pool** | `0.55` | — | — | `0.071` | — | Null |
| *Diagnostic:* Raw Unrandomized Shuffled (`π ≡ +1`, `r = 4` / `r = 8`) | — | — | — | — | **`0.1913` / `0.1740`** *(bias leak)* | — |

This empirically tests both sides of **`Edge 26c` & `Edge 27a`** under offline resampling: blind `CLR` cuts shuffled-noise false commits from `89.7%–98.2%` down to `1.37%–3.00%` (`1.17%` at `r = 4` and `0.33%` at `r = 8` on pure white noise in `K10`), while omitting polarity randomization (`π ≡ +1`) leaks `19.13%` (`r = 4`) / `17.40%` (`r = 8`) false commits from raw classifier threshold bias. The real Muse 2 single-word control remains at chance (`p_bal = 0.55`, precision `0.071`), confirming fail-closed rejection on null scalp tasks.

### 5.2 Portable Zero-NN Brain Prior (`102.8 KB`) & Closed-Loop Speedup (`Pilot K10b`, `Edge 27`)

We packaged four public neural assets into a single portable, strictly **zero-Muse-leak** artifact (`prebuilt_manifolds/unified_zero_nn_brain_prior_v1.npz`, **`105,300` bytes / `102.8 KB`**):
1. **PhysioNet `20`-human `64ch → 4ch` rim HD-EEG** (`1,120` windows, `360D` chiral gauge + `4` canonical axes + `L1` causal `4→64` Wiener lift).
2. **Broderick `ds004408` native `512 Hz` `128ch → 4ch` speech EEG** (`64 Hz` post-resample Nyquist above `44 Hz` low-gamma; fused via `Edge 27b` inverse-variance precision fusion — **honest scope: `n = 2` subjects `sub-001` & `sub-002`, including `sub-001` flagged in `K8`'s timestamp audit**).
3. **3-human `O(16)` Procrustes-aligned + `Edge 27b` precision-fused Tang fMRI semantic subspace** (`fmri_3human_fused_V4`, `48` A-optimal FoldCore anchors, strictly excluding the `4` sealed test stories).
4. **Kunz `T12` `16D` orthogonalized reference slot** (inert benchmark slot ONLY — does not feed EEG classification).

Verified algebraic invariants (`ALGEBRAIC IDENTITY`): **`0.0`** roundtrip reload error, **`1.956e-11`** invariance under `37×` hardware gain + `500 µV` DC offset, and **`4.663e-15`** invariance under improper $O(360)$ coordinate rotations (`Gate 18`).

#### Cross-Hardware Live Muse 2 & `N = 20` Independent-Human Speedup (`Pilot K10b Part B`, `r = 4`) `[HYBRID / MC SIMULATION, N=1 pools]`

| Cohort & Arm (Offline MC on Real Windows; Zero Muse 2 in Prior) | Single-Round AUC | Single-Round $p_{\mathrm{bal}}$ | `CLR` Commit Rate | `CLR` Precision \| Commit | False Commits | Capped Ticks |
|---|---:|---:|---:|---:|---:|---:|
| **Live Muse 2 (`4ch`, `n = 46–60` fixed pools, `20` random perms):** | | | | | | |
| `K10_SingleSession_Baseline` (`48s/class`, no prior) | `0.8311` | `0.7667` | `0.6983` | `0.9332` | `0.0467` | `11.10` |
| `MuseOnly_NoPrior_LivingCausalEMA_k4` (`8s/class`) | `0.7830` | `0.6989` | `0.4183` | `0.8207` | `0.0750` | `12.40` |
| *Ablation:* `PhysioNetOnly_ZeroShot_k0` (`0s` cal, no Broderick) | `0.8619` | `0.7955` | — | — | — | — |
| `UnifiedPrior_ZeroShot_CausalOnline_k0` (`0s` cal) | `0.8620` | `0.7937` | `0.8050` | `0.9358` | `0.0517` | `10.54` |
| **`UnifiedPrior_Edge16c_LivingCausalEMA_k4` (`8s/class`, adaptive centering)** | **`0.9416`** | **`0.8467`** | **`0.9417`** | **`0.9770`** | **`0.0217`** | **`9.54`** |
| *Fixed-Threshold Static Control:* `UnifiedPrior_Edge16c_StaticFrozen_k4` (`1` order) | **`0.9584`** | `0.6739` | `0.2650` | `0.7484` | `0.0667` | `13.03` |
| *Safety Control:* `FailClosed_PureWhiteNoise` (`r = 4` / `r = 8`) | `0.4872` / `0.4899` | `0.5051` / `0.4894` | `0.0350` / `0.0000` | — | **`0.0317` / `0.0000`** | `13.86` / `14.00` |
| **`N = 20` Independent PhysioNet Humans (`4ch` LOSO, `r = 4`):** | | | | | | |
| `EO/EC` Within-Subject No-Prior (`k = 4`) | `0.9404` | `0.8742` | `0.9158` | `0.9623` | — | `9.63` |
| `EO/EC` Unified Prior (`Edge 16c` + Living EMA) | `0.9589` | `0.9009` | `0.9458` | `0.9830` | — | `9.41` |
| `Rest/MI` Within-Subject No-Prior (`k = 4`) | `0.6868` | `0.6440` | `0.2742` | `0.5531` | — | `12.83` |
| `Rest/MI` Unified Prior (`Edge 16c` + Living EMA) | `0.7383` | `0.6889` | `0.3921` | `0.7165` | — | `12.31` |

**Verified statistical conclusions and critical control disclosures:**
1. **Modality Ablation (Honest Attribution):** On Muse 2 EEG transfer, **PhysioNet `20`-human HD-EEG carries essentially the entire EEG prior gain**: `PhysioNetOnly` zero-shot reaches `p_bal = 0.7955 / AUC = 0.8619` vs. fused `0.7937 / 0.8620`, and at static `k = 2` `PhysioNetOnly` scores `0.8528` vs. fused `0.8496`. Broderick (`n = 2`) adds negligible EEG transfer accuracy, while Tang fMRI supplies the `16D` semantic target subspace and Kunz is an inert benchmark slot.
2. **Adaptive Causal Centering vs. Fixed-Threshold Control:** On live Muse 2 (`k = 4`), the static control achieves a **higher rank-order AUC (`0.9584` on `1` stream order vs. `0.9416` across `20` orders)** yet stalls at `26.5%` commits (`p_bal = 0.6739`) because its fixed threshold suffers cross-hardware mean shift. The `26.5% → 94.2%` jump is therefore specifically an **adaptive causal mean-centering (`d(center)/dt ≠ 0`) vs. fixed-threshold separation**, not a demonstration that dynamic coupling weights beat static coupling weights at equal centering.
3. **Real-Window Muse 2 Inference (`n = 46` held-out windows):** `UnifiedPrior (k = 4)` beats `MuseOnly (k = 4)` on real window-level bootstrap (`ΔAUC = +0.160`, 95% CI `[+0.053, +0.287]`, `99.5% > 0`) and exact McNemar test on `perm0` (**`p = 0.0063`**; descriptive median across `20` random stream orders = `0.0391`, mean discordant wins `8.05` vs. `1.25`).
4. **`N = 20` Independent Humans (`4/4` Holm-4 Pass at `r = 4` and `r = 8`, Modest Effect Sizes):** Across `20` independent PhysioNet humans, the prior beats within-subject `k = 4` on **`4/4` Holm-4 paired Wilcoxon endpoints** at `r = 4` (`EO/EC` faster ticks `16–2–2`, $p_{\mathrm{Holm4}} = 0.00118$, **median effect `+0.09` ticks**; `EO/EC` higher AUC `15–4–1`, $p_{\mathrm{Holm4}} = 0.0175$, **median effect `+0.0066` AUC**; `EO/EC` higher cosine `17–3–0`, $p_{\mathrm{Holm4}} = 0.00118$; `Rest/MI` higher AUC `17–3–0`, $p_{\mathrm{Holm4}} = 0.00067$). At `r = 8`, all `4/4` again pass ($p_{\mathrm{Holm4}} \le 0.0175$), noting that `2` of the `4` endpoints (`EO/EC` AUC `0.0175` and `Rest/MI` AUC `0.00067`) are rank-independent and therefore identical by construction.

#### End-to-End Closed-Loop Text Diffusion (`Pilot K10b Part C`, `24` Unseen Tang Segments) `[HYBRID / MC SIMULATION, N=1 pools]`

Pairing real OOS Tang `UTS01` semantic targets (`24` unseen segments across all `4` sealed test stories) with offline resampled `4ch` Muse 2 `EO/EC` blind-polarity feedback ticks (`Wave 14A` Zero-NN renderer; **all p-values below are simulator-conditional given the fixed $N = 1$ Muse pools**):
- **`K10_SingleSession_Baseline` (`48s/class`):** `18/24` (`75.0%`) CLR-locked, `10.50` ticks among locked (`11.38` capped), `cos@5 = 0.7366`, `cos@lock = 0.9467`.
- **`UnifiedPrior_ZeroShot_k0` (`0s` cal):** `22/24` (`91.7%`) locked, `9.32` ticks (`9.71` capped, `-1.67` ticks vs. baseline, simulator-conditional $p_{\mathrm{Holm2}} = 0.0283$), `cos@5 = 0.7906`.
- **`UnifiedPrior_Edge16c_LivingCausalEMA_k4` (`8s/class`):** `24/24` (`100.0%`) locked, `9.25` ticks (`-2.13` ticks vs. baseline, 95% CI `[+1.04, +3.17]`, simulator-conditional $p_{\mathrm{Holm2}} = 0.0040$), `cos@5 = 0.8203`, `cos@lock = 0.9650`.
- *Fixed-Threshold Static Control (`k = 4`):* `9/24` (`37.5%`) locked (`12.42` capped ticks, `cos@5 = 0.5457`).

### 5.3 Exploratory Static Verbalizer Swap & The Sharp-Prior Attractor Wall (`Pilot K10c`) `[PRELIMINARY / EXPLORATORY · HYBRID / MC SIMULATION, N=1 pools]`

*(Audited R1 & R2 by Codex GPT-6.3 Astra: verdict `REVISE` [`0 P0 · 5 P1 · 2 P2` in R2]; code fixes for exact `Edge 23d` $H(q_t)$ checks, matched common external fluency scoring, bit-exact per-segment starter indexing [`K2`], and blind boilerplate rubrics have been committed in `run_pilot_k10c_larger_verbalizer_swap.py`, while the immutable frozen receipt `results_pilot_k10c_larger_verbalizer_swap.json` reported below awaits re-execution once local Hugging Face caches are restored.)*

Because the diffusion trajectory lives on the invariant 16D manifold $S^{15}$, any language generator can be docked as a swappable `ReadoutAdapter` via vertical-gauge transport (`128` open-class fibers on `Wave 14A`/`GPT-2` [50K vocab]; **`70` populated open-class fibers + `1` frozen skeleton** on `Qwen2.5-0.5B` [152K vocab], `15,291 / 16,174 = 94.54%` exact open-class surface-word overlap). In `Pilot K10c`, we rendered the **same `24` bit-identical `K10b` hybrid trajectories** across `4` stories using quarantined pure-NumPy static (`dK/dt = 0`, `zero torch/transformers`) harnesses (`Qwen2.5-0.5B BF16 → f32` verified KV-cache vs. full-prefill max error `5.66e-5`):

| Verbalizer (`UnifiedPrior k = 4`, `24` Hybrid Trajectories, `4` Stories) | `WT-103 2w` (Excess) | `conv256 2w` | Self-Tokenizer `expected_ce_ppl` (Severed)* | Self `realized_gen_ppl`* | `max_skeleton_kl` | `p_Holm3` vs. Own Severed |
|---|---:|---:|---:|---:|---:|---:|
| **`Wave 14A` Zero-NN (`κ = 2.0`, 0 NN, 50K vocab)** | **`0.6504` (`+0.0373`)** | **`0.6051`** | `467.47` (`253.89`) | `24.78` | `4.67e-16` | **`0.0060`** *(only sig. arm)* |
| `FrozenGPT2_124M` (`BOS`, `dK/dt = 0`, `κ = 2.0`, 50K vocab) | `0.6014` (`+0.0167`) | `0.5815` | `111.06` (`45.98`) | `10.38` | `2.76e-16` | **`0.6517`** *(null)* |
| `FrozenQwen25_0p5B` (`BOS`, `dK/dt = 0`, `κ = 2.0`, 152K vocab) | `0.6069` (`+0.0197`) | `0.5707` | `78.88` (`26.00`) | `10.41` | `2.26e-16` | **`0.4800`** *(null)* |
| `FrozenQwen25_0p5B` (`BOS`, `dK/dt = 0`, `κ = 1.0`, 152K vocab) | `0.5924` (`+0.0174`) | `0.5670` | `58.59` (`26.00`) | `7.21` | `2.66e-16` | **`0.5944`** *(null)* |
| *Ablation:* `FrozenQwen25_0p5B` (`no-BOS`, `κ = 2.0`, 152K vocab) | `0.5326` (`+0.0093`) | `0.4891` | `33.44` (`12.11`) | `5.84` | `2.15e-16` | `1.0000` *(null)* |
| *Ablation:* `FrozenQwen25_0p5B` (`no-BOS`, `κ = 1.0`, 152K vocab) | `0.5127` (`-0.0010`) | `0.4728` | `20.12` (`12.11`) | `4.35` | `2.16e-16` | `1.0000` *(null)* |

*\*Cross-tokenizer comparability caveat:* Each model's `expected_ce_ppl` and `realized_gen_ppl` are scored under **its own tokenizer and vocabulary (`50,257` vs. `151,936` tokens)** and are therefore **not directly comparable across tokenizers**; a common post-cleanup external fluency scorer (analogous to `K7`'s `ext_mkn4_ppl`) is required before claiming cross-model perplexity ratios.

**Four honest exploratory findings from `Pilot K10c`:**
1. **Null Semantic Steering on Frozen LLMs (`p_Holm3 = 0.48–0.65`):** Although every verbalizer obeys exact skeleton conservation (`max_skeleton_kl ≤ 4.7e-16`), **neither frozen `GPT-2 124M` nor frozen `Qwen2.5-0.5B` achieves statistically significant brain steering over its own severed control** at `n = 24` (`GPT-2 p_Holm3 = 0.6517`; `Qwen BOS p_Holm3 = 0.4800` at $\kappa = 2$, `0.5944` at $\kappa = 1$). Only 100% Zero-NN **`Wave 14A`** clears Holm-3 against its severed control (`0.6504`, $p_{\mathrm{Holm3}} = 0.0060$).
2. **No Significant Cross-Adapter Dominance (`n = 24`, `4` stories):** Pairwise `Wave 14A vs. Qwen2.5 BOS` is non-significant (`p_Holm4 = 0.4558`), the single highest raw 2-way cell in `K10c` is `GPT-2 ZeroShot k0` (`0.6667`), and progression across arms is non-monotone (`GPT-2`: `0.5435 → 0.5815 → 0.6667 → 0.6014`; `Qwen κ=1`: `0.5163 → 0.5000 → 0.5254 → 0.5924`).
3. **STEM / Code Attractor Contamination Persists Even with BOS Priming:** Unedited outputs in `PILOT_K10C_VERBALIZER_GALLERY.md` show that `Qwen2.5-0.5B` (`15.94` unsteered English prose base PPL; `12.11` no-BOS severed self-CE PPL) emits memorized Python/LeetCode boilerplate (*"I am trying to create a function in Python..."*, *"We are given an array asteroids of integers..."*) **both without BOS AND under BOS priming** (`BOS vs. no-BOS` $p_{\mathrm{Holm4}} = 1.0$, median difference `-0.0009`), reflecting code-skewed base pretraining rather than a prompt-only artifact.
4. **Motivation for Pure-Physics Low-PPL Prose (`Language 4`):** Combining `Wave 14A`'s verified brain controllability (`0.6504`) with low external prose perplexity without code/STEM attractor contamination remains an open physics engineering objective.

### 5.4 Phase 4 Exploratory Real-Time Engineering Prototype (`Muse Studio`) [`PRELIMINARY / EXPLORATORY`]

To prepare for live human-in-the-loop multi-sitting data collection (Section 7), we built a zero-CDN local Python workbench (`experiments/zero_nn_eeg_manifold/muse_studio/`) loading `unified_zero_nn_brain_prior_v1.npz`. *(Scope note: this section describes an exploratory real-time software prototype, not a pinned empirical human study. Independently audited in R1 [`REJECT`] and R2 [`HOLD`, confirming `0/100` white-noise false locks at sentence start and 3-word prefix, `0/100` pink-noise at sentence start / `1/100` at 3-word prefix, and Gaussian calibration LOO dropping `0.905 → 0.625`, while catching reachable defects `M2/M4/M5/M8/M9/M10` that were immediately patched post-R2 and locked into the 7-test regression suite `test_phase4_diffusion_studio.py`; live human semantic control and hardware validation remain open until Phase 4):*
- **Clock-Drift-Adaptive Notch & Strict Contact/Timestamp Gating (`M4`):** Live `actual_fs` tracking with a `Q = 10` `60 Hz` notch handles Bluetooth LSL drift (`258.6 Hz`, `3.98e-13` `37×` gain + DC invariance); strictly monotonic source-timestamp ingestion, monotonic sample-index freshness gating (`>= 1.8 s` new samples per tick), non-overlapping `2.0 s` windows, and strict 4/4 non-flatline/non-bad electrode gating reject stale buffers, repeated timestamp chunks, and disconnected ears (`TP9`/`TP10`).
- **Single-EMA Causal Centering & Full-Pipeline Noise Safety (`M3`):** Eliminating cascaded double-EMA phase-lag overshoot yields non-positive lag covariance on stationary noise; independent R2 testing confirmed `0/100` white-noise false locks at sentence start and 3-word prefix (`<= 2.95%` 95% upper bound) and `0/100` pink-noise at sentence start (`1/100` at 3-word prefix), while still crystallizing real Muse 2 replay (`2` words in verification).
- **Leak-Free Story-Beat Calibration & Source Isolation (`M1, M2, M5, M11`):** A designed zero-mean isotropic 4-axis calibration frame (`24` short story beats, $\mathbf{1}^\top A = 0, A^\top A = 6 I_4$, explicitly labeled as a designed coordinate convention rather than intrinsic SVD pole semantics) evaluates personal `Edge 16c` alignment via strictly fold-refitted LOO / LOSO CV plus identical-estimator GCV within-sitting permutation nulls (`0.625`, $p = 0.069–0.095$ on Codex's 24-beat Gaussian counterexample, down from leaked `0.905`, $p = 0.0000$), isolates demo files (`phase4_demo_*`), and resets write/probe state on every `connect()` source transition.
- **Synchronized Probes, Transparent Coupling & Concurrency Hygiene (`M6–M10`):** Generation counters + worker cancel tokens block stale async commits across pause, reset, disconnect, and manual Enter; reversible snapshots restore both in-memory state and persisted JSON write logs on word and sentence-boundary undo; involuntary probes require `>= 1.9 s` post-presentation EEG (`agreement_acc`, `DEMO_REPLAY_DIAGNOSTIC` labeled; UI client-ack latency remains a known prototype limitation); and `kappa_eff = 0` enforces exact zero steering with same-snapshot HF asset preflighting.

---

## 6. Equal-Footing Honest Negatives, Scope Boundaries & Open Questions

Preserving negative results and scope limits is mandatory for scientific integrity:

1. **Hybrid / Monte Carlo Simulation Boundary (`K10, K10b, K10c`):** Closed-loop text diffusion benchmarks pair **real unseen Tang fMRI target vectors** with offline Monte Carlo resampling of fixed $N = 1$ **`4ch` Muse 2 `EO/EC` blind-polarity pools** (`n = 46–60` windows). All Part C p-values are simulator-conditional given those fixed pools. These results test closed-loop trajectory amplification under real `4ch` binary SNR, **not** blind open-vocabulary `4ch` Muse 2 thought decoding.
2. **Passive Scalp-EEG Semantic Speech Nulls (`H2 v3, H2b, L1, L2, K9`):** Passive open-loop scalp EEG remains at chance for direct semantic speech decoding across `4ch`–`128ch`: Broderick `128ch` passive speech `within_run_seg_2way = 0.4999` (`N400 r = 0.0042` in `H2 v3`; `H2b` surprisal `r = -0.0259`, $p = 0.925$), Muse 2 silent 4-word LOSO (`0/10` Holm), Muse 2 17-page story reading ($p_{\mathrm{Holm}} = 1.0$), and `K9` single-sitting 5-sentence reading (Session 1 static `0.40 / 0.675`, $p = 0.106–0.268$; LivingMind `0.30 / 0.55`; Session 2 `0.20 / 0.45`).
3. **Competing Baselines & Null Gains (`K6, K7, K8, K9, K10b, K10c`):**
   - `K6` Kunz PoE vs. `I2`: Wilcoxon $p = 0.1048$, McNemar $p = 0.0625$ (not significant at $\alpha = 0.05$).
   - `K6` `Edge 22` parity-split vs. no-gauge baseline: $p_{\mathrm{Holm}} = 1.0$ (`0.5874` vs. `0.5829`); `EO/EC` vs. `L2` $p_{\mathrm{Holm}} = 0.963$; `Fists/Feet` drops `0.5598 → 0.5108`.
   - `K7` 2-fiber ablation matches 128-fiber (`52.32` vs. `54.77` PPL); `stem5_f1` lies below severed (`0.0477` vs. `0.0683`); syntax-glitch diff vs. baseline $p_{\mathrm{Holm}} = 1.0$.
   - `K8` `CausalMeanEMA` (`mean |dK/dt| = 0.0`) ties `LivingMind_PhaseSpace_CLR` (`0.9044`).
   - `K9` `PureAnchorCentroid_k2` (no CLR) beats `AnchorGated_CLR_k2` under `150°` drift (`0.8861` vs. `0.8718` `64ch`; `0.7762` vs. `0.7695` `4ch`), clean-dwell vs. frozen $p_{\mathrm{Holm}} = 1.0$, and Part C anchor recovery is non-significant ($p = 0.101 / 0.224$).
   - `K10b` PhysioNet-only matches 4-modality fused zero-shot (`0.8619` vs. `0.8620`); fixed-threshold static control has higher rank-order AUC (`0.9584 > 0.9416`); `N = 20` median effects are small (`+0.0066` AUC, `+0.09` ticks).
   - `K10c` frozen `GPT-2` & `Qwen2.5-0.5B` show null semantic steering vs. severed ($p_{\mathrm{Holm3}} = 0.48–0.65$), `Wave 14A vs. Qwen` $p_{\mathrm{Holm4}} = 0.456$, and `BOS`-primed `Qwen2.5` also exhibits STEM/code boilerplate attractors (`BOS vs. no-BOS` $p_{\mathrm{Holm4}} = 1.0$).
4. **Information-Theoretic Obstructions (`Edges 16a, 17c`):** Super-resolving `4ch → 64ch` creates no Fisher information absent from the `4ch` rim (`Edge 16a` DPI: `min p_Holm = 0.584`), and multi-tap lagged linear lifting fabricates artificial `wPLI` (`0.0000` instantaneous → `0.8898` 9-tap, `Edge 17c`).
5. **Finite-Sample, Chronological Dwell & Blink-Outlier Scope Limits (`K10, K10b`):** The Muse 2 cohort is `N = 1` human (`46–60` windows), leaving wide error bars against the `48 s` baseline until multi-sitting reseated Phase 4 data are collected. On contiguous un-alternated chronological blocks (`EO→EC`), ungated living EMA shows `Edge 25a` dwell degradation (`p_bal = 0.589–0.739`), and `K10 Part C` showed linear FoldCore whitening degrades broadband RMS under unrejected blink outliers (`0.710 → 0.592`), confirming blink gating must precede whitening.
6. **Semantic Gist vs. Verbatim Dictation (`K3–K7, K10c`):** At 3T fMRI resolution (`2 s` TR), zero-NN brain-to-voice recovers semantic trajectories (`69.1%–72.5%` 3-human mean / `71.7%–76.6%` pooled 2-way across $\kappa = 1.0–3.5$) rather than verbatim words (`stem5_f1 ≤ 0.061` across all beam arms, still below the severed `0.0683` floor). Low verbatim WER (`0.4619`) currently requires intracortical microelectrode resolution (`Kunz T12`).

---

## 7. Next Experimental Gates (Phase 4 Live Human Protocol) [`HYPOTHESIS`]

Three concrete falsifiable experimental gates remain before preparing a peer-reviewed journal submission with publication figures:
1. **Multi-Sitting Cross-Reseat Muse 2 Collection (`4–5` independent sittings):** Narrow live `N = 1` Muse 2 `95%` confidence intervals below `±5%` across independent headband reseats and multi-day drift, and run live closed-loop human-in-the-loop sessions (replacing offline MC pool resampling).
2. **Live Story-Beat 4-Axis Semantic Alignment Audit:** Quantify empirical information rate (bits/sec) of non-invasive `4ch` alignment (vs. arousal/valence/N400 surprise) using `Muse Studio`'s leak-free fold-refitted LOO / multi-sitting LOSO AUC vs. full-pipeline permutation nulls.
3. **Pure-Physics Low-PPL Prose Swap (`Language 4`) & Common External Fluency Scorer:** Re-run `K10c` with its patched common external fluency scorer once caches are restored, and replace frozen `Qwen2.5-0.5B` with a pure-physics low-PPL (`< 60`) prose engine (`0` neural weights, free of STEM/code boilerplate attractors).

---

## 8. Reproducibility & Pinned Artifacts

Running `python3 papers/09_zero_nn_closed_loop_eeg_language_diffusion/reproduce.py` executes in `< 0.1 s` on CPU with zero external downloads and verifies:
1. **Live algebraic self-checks (`Edges 22–27`):** Exact proper bilateral swap $P_{LR} \in SO(4)$ ($\det = +1$, preserving $E_L, E_R, \chi$ and flipping odd currents) vs. improper single-pair swap $R_{12}$ ($\det = -1$); `Edge 23a–23d` frozen skeleton conservation (`< 1e-15`), Pythagorean KL (`< 1e-14`), exact Lean `Edge 23d` $H(q_t)$ bound, and the `p = (0.99, 0.01)` counterexample refuting the naive $\mathrm{PPL}(p)$ misstatement; `Edge 24c` reafferent-cut stability; `Edge 25a/25b` dwell decay & isotropic frame conditioning; `Edge 26` spherical $S^3$ U-statistic unbiasedness; and `Edge 27a/27b` polarity bias annihilation & precision fusion dominance.
2. **Exact 64-character SHA-256 & byte size (`105,300` bytes)**, `zero_muse2_data_baked_in = True`, and `V4` orthonormality (`1.33e-15`) of `experiments/zero_nn_eeg_manifold/prebuilt_manifolds/unified_zero_nn_brain_prior_v1.npz`.
3. **Exact 64-character SHA-256 digests AND headline metric assertions across all `15` pinned JSON receipts** (`I2, F4c, J1, K3, H2 v3, H2b, L1, L2, K6, K7, K8, K9, K10, K10b, K10c`), matching [`paper.json`](paper.json).

---

## References

- **[barachant2012multiclass]** Barachant, A., Bonnet, S., Congedo, M., & Jutten, C. (2012). Multiclass brain–computer interface classification by Riemannian geometry. *IEEE Transactions on Biomedical Engineering*, 59(4), 920–928. `doi:10.1109/TBME.2011.2172210`
- **[broderick2018electrophysiological]** Broderick, M. P., Anderson, A. J., Di Liberto, G. M., Crosse, M. J., & Lalor, E. C. (2018). Electrophysiological correlates of semantic dissimilarity reflect the comprehension of natural, narrative speech. *Current Biology*, 28(5), 803–809 (OpenNeuro `ds004408`). `doi:10.1016/j.cub.2018.01.080`
- **[goldberger2000physionet]** Goldberger, A. L., Amaral, L. A. N., Glass, L., Hausdorff, J. M., Ivanov, P. Ch., Mark, R. G., Mietus, J. E., Moody, G. B., Peng, C.-K., & Stanley, H. E. (2000). PhysioBank, PhysioToolkit, and PhysioNet: components of a new research resource for complex physiologic signals. *Circulation*, 101(23), e215–e220. `doi:10.1161/01.CIR.101.23.e215`
- **[holm1979]** Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics*, 6(2), 65–70.
- **[huh2024platonic]** Huh, M., Cheung, B., Wang, T., & Isola, P. (2024). The Platonic Representation Hypothesis. *arXiv preprint arXiv:2405.07987*.
- **[kothe2025lsl]** Kothe, C., Shirazi, S. Y., Stenner, T., Medine, D., Boulay, C., Grivich, M. I., Artoni, F., Mullen, T., Delorme, A., & Makeig, S. (2025). The Lab Streaming Layer for synchronized multimodal recording. *Imaging Neuroscience*, 3. `doi:10.1162/IMAG.a.136`
- **[kunz2025inner]** Kunz, E. M., Abramovich Krasa, B., Kamdar, F., Avansino, D. T., Hahn, N., Yoon, S., Singh, A., Nason-Tomaszewski, S. R., Card, N. S., Jude, J. J., Jacques, B. G., Bechefsky, P. H., Iacobacci, C., Hochberg, L. R., Rubin, D. B., Williams, Z. M., Brandman, D. M., Stavisky, S. D., AuYong, N., Pandarinath, C., Druckmann, S., Henderson, J. M., & Willett, F. R. (2025). Inner speech in motor cortex and implications for speech neuroprostheses. *Cell*, 188(17), 4658–4673.e17. `doi:10.1016/j.cell.2025.06.015`
- **[lohe2009nonabelian]** Lohe, M. A. (2009). Non-Abelian Kuramoto models and synchronization. *Journal of Physics A: Mathematical and Theoretical*, 42(39), 395101. `doi:10.1088/1751-8113/42/39/395101`
- **[mcnemar1947]** McNemar, Q. (1947). Note on the sampling error of the difference between correlated proportions or percentages. *Psychometrika*, 12(2), 153–157.
- **[merity2016wikitext]** Merity, S., Xiong, C., Bradbury, J., & Socher, R. (2017). Pointer sentinel mixture models (*WikiText-103*). *ICLR 2017*.
- **[qwen2024qwen25]** Qwen Team (2024). Qwen2.5 Technical Report. *arXiv preprint arXiv:2412.15115*. (Used strictly offline as a quarantined frozen static $dK/dt = 0$ verbalizer harness.)
- **[radford2019gpt2]** Radford, A., Wu, J., Child, R., Luan, D., Amodei, D., & Sutskever, I. (2019). Language models are unsupervised multitask learners. *OpenAI technical report*. (Used strictly offline as a quarantined frozen static $dK/dt = 0$ verbalizer harness.)
- **[schalk2004bci2000]** Schalk, G., McFarland, D. J., Hinterberger, T., Birbaumer, N., & Wolpaw, J. R. (2004). BCI2000: a general-purpose brain-computer interface (BCI) system (PhysioNet EEGMMIDB). *IEEE Transactions on Biomedical Engineering*, 51(6), 1034–1043. `doi:10.1109/TBME.2004.827072`
- **[sharpe2026foundation]** Sharpe, M. (2026). Coherence Lattice Lean 4 Formal Spine (`project-89/Foundation`, Rung-0 BCI/Brain-Language Edges 1–27, 103 named `theorem` / 170 total public declarations, `0 sorry`, `0` custom axioms).
- **[sharpe2026paper08]** Sharpe, M. (2026). Zero-NN Neural-to-Language Manifold Alignment, Spatiotemporal Brain-Field Reconstruction, and 4D Chiral Gauge EEG. *Coherence Lattice Paper 08*, `project-89/platonic-manifolds`.
- **[tang2023semantic]** Tang, J., LeBel, A., Jain, S., & Huth, A. G. (2023). Semantic reconstruction of continuous language from non-invasive brain recordings. *Nature Neuroscience*, 26, 858–866 (OpenNeuro `ds003020`). `doi:10.1038/s41593-023-01304-9`
- **[umeyama1991]** Umeyama, S. (1991). Least-squares estimation of transformation parameters between two point patterns. *IEEE Transactions on Pattern Analysis and Machine Intelligence*, 13(4), 376–380. `doi:10.1109/34.88573`
- **[wilcoxon1945]** Wilcoxon, F. (1945). Individual comparisons by ranking methods. *Biometrics Bulletin*, 1(6), 80–83.
