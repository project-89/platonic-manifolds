<!-- Archived verbatim Cold Adversarial Audit R1 (Codex GPT-6.3 Astra, reasoningEffort=xhigh) -->
<!-- Date: 2026-12-13 | Target: Pilot K10c (Qwen2.5-0.5B Swap) + Phase 4 Muse Studio -->

# Cold Adversarial Technical & Mathematical Audit — R1

**Story Emerging from the Data**

The Qwen2.5 numerical implementation survived the independent checks remarkably well. Its observed numerical errors, vocabulary overlap and propensity for exam-style completions are reproducible. The larger scientific problem lies in the interpretation of the experiment, particularly the claimed Lean perplexity bound and the distinction between a simulated closed loop and genuinely blind EEG steering.

Muse Studio has more fundamental problems. Its calibration procedure can report impressive alignment on independent Gaussian noise, and its live latch can crystallize words from stale or uninformative signals. The living coupling dynamics are operating, but the current evidence does not establish that the coherence they detect originates in intentional semantic control.

## Verdicts

| Subsystem | Verdict | P0 Blocking | P1 Important | P2 Polish |
|---|---|---:|---:|---:|
| Pilot K10c | **REVISE** | 1 | 5 | 1 |
| Phase 4 Muse Studio | **REJECT** | 4 | 7 | 2 |
| **Total** | | **5** | **12** | **3** |

**Evidence tier — PRELIMINARY / EXPLORATORY.** Independent source inspection, mathematical analysis and executable counterexamples. The reported findings concern reachable execution paths. No hand-forged receipts or hypothetical numerical attacks were used.

**Audited Git HEAD** `f0a7a513443da6d21be7ee4052478baed5e5a8fa`

**Audit discipline** Read-only. No repository files were edited, created or deleted. Studio persistence was redirected to memory during executable testing.

---

# Subsystem 1 — Pilot K10c

## Verdict — REVISE

**1 P0 · 5 P1 · 1 P2**

### K1 — P0 — The claimed Edge 23d perplexity theorem uses the wrong denominator

**Locations**

- [K10c driver:17–18, 448–463, 841–869](platonic-manifolds/experiments/zero_nn_eeg_manifold/run_pilot_k10c_larger_verbalizer_swap.py:17)
- [Qwen adapter:913–923](platonic-manifolds/experiments/zero_nn_eeg_manifold/qwen25_numpy_adapter.py:913)
- [Lean Edge 23d:1307–1337](wt-foundation-rung21/Foundation/Rung0_Substrate/ZeroNNFiberGaugeFluencyLaws.lean:1307)
- [Receipt:103–130](platonic-manifolds/experiments/zero_nn_eeg_manifold/results_pilot_k10c_larger_verbalizer_swap.json:103)

**PROVEN (Lean 4)** — The actual theorem establishes, for aligned conditional distributions,

\[
\overline{\mathrm{CE}(q,p)}
=\overline{H(q)}+\overline{D_{\rm KL}(q\Vert p)}
\]

and consequently

\[
\exp\big(\overline{\mathrm{CE}(q,p)}\big)
\leq \exp\big(\overline{H(q)}\big)e^\kappa.
\]

The driver substitutes the independently decoded severed beam's expected perplexity for \(\exp(\overline{H(q)})\). Autoregressive prefix drift and entropy changes invalidate that substitution.

The Lean theorem's own scope note explicitly warns about prefix drift.

**Concrete evidence.** Qwen BOS, κ = 1, reports expected CE perplexity 58.59 and mean KL 0.4339. The implied entropy perplexity is approximately

\[
58.59e^{-0.4339}=37.97.
\]

The independently decoded severed baseline is 26.00. Those are materially different denominators.

All six published ratios happen to fall below \(e^\kappa\). That empirical observation survives. The claimed formal certification of those particular ratios does not.

**Required fix.** Record aligned per-slot \(H(q_t)\), CE, KL and budget on the same winning trajectories and positive support. Verify the actual Lean inequality. Preserve the severed-beam ratio as a separately named empirical comparison. Correct the corresponding manuscript claims.

### K2 — P1 — Gated perplexities use inconsistent aggregation and, for Wave 14A, include unselected outputs

**Locations**

- [K10c driver:427–454](platonic-manifolds/experiments/zero_nn_eeg_manifold/run_pilot_k10c_larger_verbalizer_swap.py:427)
- [Qwen adapter:862–923](platonic-manifolds/experiments/zero_nn_eeg_manifold/qwen25_numpy_adapter.py:862)
- [K7 Wave 14A:1056–1088](platonic-manifolds/experiments/zero_nn_eeg_manifold/run_pilot_k7_fiber_gauge_fluent_brain_voice.py:1056)
- [K10 GPT-2:1694–1716](platonic-manifolds/experiments/zero_nn_eeg_manifold/run_pilot_k10_phase_space_closed_loop_diffusion.py:1694)

Three discrepancies are reachable.

1. Wave 14A computes gated perplexity by geometrically interpolating the two complete batches according to the fraction locked. This includes steered outputs for unlocked segments and severed outputs for locked segments. The 18/24 and 22/24 arms are affected. The 24/24 arm escapes this particular defect.
2. Qwen and GPT-2 gated results average segment means, while severed results pool individual slots. Independent Qwen replay gave BOS perplexities of **26.00 versus 26.7387** and no-BOS **12.11 versus 12.2976**, solely from changing the weighting convention.
3. Hanging-end cleanup removes tokens and appends punctuation after entropy, strike state and generated NLL have been accumulated. The displayed text can therefore differ from the scored token sequence.

Cross-tokenizer self-perplexities also provide no common absolute measure of prose fluency.

**Required fix.** Retain selected-segment sufficient statistics and recompute every arm using one declared weighting convention. Separate pre-cleanup beam telemetry from final-text likelihood. Use a shared evaluator or normalized common-text likelihood for cross-vocabulary fluency claims.

### K3 — P1 — The ostensibly causal EEG benchmark contains future-dependent preprocessing and privileged target information

**Locations**

- [K10c driver:185–221, 252–291](platonic-manifolds/experiments/zero_nn_eeg_manifold/run_pilot_k10c_larger_verbalizer_swap.py:185)
- [H2 preprocessing:118](platonic-manifolds/experiments/zero_nn_eeg_manifold/run_pilot_h2_v2_subset_strict_eeg_to_muse.py:118)
- [L2 preprocessing:290](platonic-manifolds/experiments/zero_nn_eeg_manifold/run_pilot_l2_gauge_curvature_and_causal_burg_eeg.py:290)

Entire EO and EC recordings undergo DC removal, resampling and forward-backward filtering before segmentation and calibration splitting.

**Executable counterexample using the real Muse recording**

- Replacing the EO recording after four seconds leaves the raw first scored 2–4-second window unchanged.
- Its extracted feature vector nevertheless changes by a maximum of **0.783158**.
- Its zero-shot causal score changes by **0.565709**.
- Replacing only data after 12 seconds, beyond the calibration windows and guard, changes calibration features by **0.004869** and adapted scores on fixed evaluation features by **0.001930**.

The EMA itself cannot remove future information already embedded in its input.

Separately, the simulator supplies the held-out fMRI-derived target direction `U_star` to the dynamics at every step. It also samples margins from the known positive or negative class according to randomized polarity. The latch is blind to the target cosine, but the simulated trajectory receives privileged information.

I found no direct test-story contamination of the vocabulary map or train-story Wiener fitting.

**Required fix.** Split raw data before preprocessing. Use historical-buffer or stateful causal processing for online claims. Explicitly describe this experiment as hybrid fMRI-target-conditioned simulation with sampled EEG evidence. Retain the same trajectories for the verbalizer comparison.

### K4 — P1 — Historical bit-exact trajectory parity is asserted without testing trajectory identity

**Locations**

- [K10c driver:325–347, 890–897](platonic-manifolds/experiments/zero_nn_eeg_manifold/run_pilot_k10c_larger_verbalizer_swap.py:325)
- [K10b trajectory implementation:1253–1328](platonic-manifolds/experiments/zero_nn_eeg_manifold/run_pilot_k10b_unified_brain_prior_diffusion.py:1253)
- [K10c receipt:5–18, 48–73](platonic-manifolds/experiments/zero_nn_eeg_manifold/results_pilot_k10c_larger_verbalizer_swap.json:5)

The parity gate checks only three lock counts and three rounded capped-mean tick values. It subsequently discards the actual trajectory arrays and declares `k10b_trajectory_bit_exact_parity = true`.

I rebuilt the real margin pools and compared both implementations using identical deterministic probe directions. Their locks, times, tick-five vectors and lock vectors agreed bit-for-bit. This is strong implementation evidence.

However, changing the semantic directions while preserving the real margin pools still passed the driver's bit-exact assertion. The k4 mean lock cosine changed from 0.9650 to approximately 0.9563.

The historical K10b and K10c receipts agree on all 18 published trajectory summary fields. They do not contain enough information to establish historical array identity. The recorded platonic commit `47b6ab3` also predates the two K10c source files.

**Required fix.** Compare canonical trajectory arrays or their deterministic digests, including segment order, lock masks and times. Record the actual executable revision. Until then, describe the result as matching historical summaries.

### K5 — P1 — Correct Holm arithmetic rests on under-specified paired inference

**Locations**

- [K10c driver:478–516, 804–839, 881–902](platonic-manifolds/experiments/zero_nn_eeg_manifold/run_pilot_k10c_larger_verbalizer_swap.py:478)
- [K8 paired inference:644–689](platonic-manifolds/experiments/zero_nn_eeg_manifold/run_pilot_k8_phase_space_eeg_living_mind_coupling.py:644)
- [K9 evaluator:1589–1624](platonic-manifolds/experiments/zero_nn_eeg_manifold/run_pilot_k9_anchor_gated_realtime_sync_and_steering.py:1589)

All **22 Holm-adjusted values** recomputed correctly from the reported raw p-values across six Holm-3 families and one Holm-4 family.

The underlying inference treats 24 segment differences as exchangeable observations. They come from four stories, reuse eight starter pairs and share retrieval distractors. The bootstrap likewise resamples individual differences.

For perspective, a two-sided exact sign-flip analysis with four independent story clusters has a minimum attainable p-value of \(2/2^4=0.125\).

The receipt omits the complete per-segment differences needed to independently recompute the Wilcoxon statistics, confidence intervals and selection procedure.

**Required fix.** Preserve all paired rows. Report story-stratified results and a cluster-aware sensitivity analysis. Treat the current segment-level significance as exploratory, particularly Wave 14A's adjusted \(p=0.006003\).

### K6 — P1 — The no-BOS attractor observation is genuine, but its causal explanation is overstated

**Locations**

- [K10c driver:535–559, 602–608, 766–799](platonic-manifolds/experiments/zero_nn_eeg_manifold/run_pilot_k10c_larger_verbalizer_swap.py:535)
- [Gallery:5–25, 45–57, 127–130, 196–200](platonic-manifolds/experiments/zero_nn_eeg_manifold/PILOT_K10C_VERBALIZER_GALLERY.md:5)
- [Receipt:203–215](platonic-manifolds/experiments/zero_nn_eeg_manifold/results_pilot_k10c_larger_verbalizer_swap.json:203)

Independent replay with the real Qwen weights reproduced no-BOS coding problems, exam boilerplate and mathematical prompts.

BOS decoding also produced engineering-exam and Python-style text. I found no RoPE offset or KV-cache defect explaining these outputs.

The paired BOS versus no-BOS κ = 2 result is much weaker than the narrative implies.

| Endpoint | Receipt |
|---|---:|
| BOS WT-103 AUC | 0.6069 |
| No-BOS WT-103 AUC | 0.5326 |
| Paired excess wins/losses | 12 / 12 |
| Mean excess difference | +0.01044 |
| Bootstrap 95% interval | −0.00575 to +0.02834 |
| Raw paired p | 0.455874 |
| Holm-4 p | 1.000000 |

The paired test addresses excess, not the displayed AUC difference.

Four gallery examples maximize BOS κ = 2 excess within their stories, preferentially among triple-locked segments. The remaining examples are a median and worst case. The selection is documented, but cannot establish the incidence of attractor collapse.

The driver additionally hardcodes outcome-specific numbers and interpretations into `epistemic_role`.

**Required fix.** Preserve every generated output, score topic incidence blind to BOS condition using a fixed rubric, broaden matched starter coverage and compute outcome descriptions from the actual run. Describe the current finding as a reproducible prompt-dependent attractor hypothesis.

### K7 — P2 — Decoding parity is close, although several implementation details differ

**Locations**

- [Qwen adapter:302–342, 542–557, 691–708](platonic-manifolds/experiments/zero_nn_eeg_manifold/qwen25_numpy_adapter.py:302)
- [K7 Wave 14A:699–706, 876–883](platonic-manifolds/experiments/zero_nn_eeg_manifold/run_pilot_k7_fiber_gauge_fluent_brain_voice.py:699)
- [K10 GPT-2:1497–1539](platonic-manifolds/experiments/zero_nn_eeg_manifold/run_pilot_k10_phase_space_closed_loop_diffusion.py:1497)

The nominal starter schedule, beam width and strike parameters agree. Wave 14A uses space-prefixed starters and a different initial history. GPT-2 and Qwen use unspaced starters with their own BOS handling. The markup masks also differ at ASCII DEL.

The English prose verification scores the first text token only in the BOS condition.

**Required fix.** Document adapter-specific history conventions and score identical target tokens for paired prose perplexity comparisons.

## K10c verified strengths

- [x] **BF16 conversion.** Little-endian uint16 expansion into the upper 16 bits of float32 is exact on the audited machine.
- [x] **RMSNorm.** Epsilon is inside the square root.
- [x] **NeoX RoPE.** Half-split rotation, frequencies and cached position alignment are correct.
- [x] **GQA.** Fourteen query heads correctly map onto two KV heads in groups of seven.
- [x] **Projection biases.** Q/K/V biases and bias-free output projection agree with the loaded weights.
- [x] **SwiGLU and tied embeddings.** Correct implementation.
- [x] **Runtime hygiene.** No prohibited framework imports or bare Python assertions in the requested Python files.
- [x] **Numerical parity.** Reproduced maximum KV/prefill logit discrepancy \(5.662\times10^{-5}\), mean \(4.185\times10^{-6}\), maximum probability discrepancy \(3.079\times10^{-6}\).
- [x] **English probes.** Reproduced no-BOS 15.94 and BOS 15.43.
- [x] **Vocabulary map.** Independently matched all 15,291 of 16,174 eligible Wave tokens by exact decoded token string and corresponding fiber assignment. The 151,936 logits comprise 151,643 base BPE entries plus reserved capacity.
- [x] **Fiber conservation.** The offline gauge solver preserves frozen-token probabilities relative to the cleaned base distribution. Published worst skeleton KL is \(4.665\times10^{-16}\), with worst marginal error \(6.661\times10^{-16}\).
- [x] **Gallery integrity.** All 60 displayed summary values agree with the JSON at displayed precision. All 120 displayed WT-103 excess values independently rescored correctly against the held-out targets. All six ground-truth passages matched their transcript sources. Displayed lock times and fallback behavior agreed with reconstructed locks.
- [x] **Multiplicity arithmetic.** All Holm corrections verified.

The JSON contains summary metrics rather than verbatim gallery records. Exact generated-text identity against that JSON therefore remains unverifiable.

---

# Subsystem 2 — Phase 4 Minimalist Muse Studio

## Verdict — REJECT

**4 P0 · 7 P1 · 2 P2**

The current implementation is suitable for continued development as an exploratory demonstration. Its calibration significance, false-lock guarantees and live semantic-control claims require correction before scientific release.

### M1 — P0 — Story calibration LOO leaks held-out input and evaluates a different estimator

**Locations**

- [Engine:878–932](platonic-manifolds/experiments/zero_nn_eeg_manifold/muse_studio/phase4_diffusion_engine.py:878)
- [Engine:1429–1478](platonic-manifolds/experiments/zero_nn_eeg_manifold/muse_studio/phase4_diffusion_engine.py:1429)
- [External prior statistics:542–559](platonic-manifolds/experiments/zero_nn_eeg_manifold/unified_brain_prior.py:542)

The 24-beat design is algebraically sound.

\[
A^\top A=6I_4,\qquad \mathbf1^\top A=0.
\]

The problem arises when each sitting is centered using all its beats before applying the Ridge hat-matrix deletion formula.

The formula is correct for a fixed design matrix. Here, deleting beat \(i\) changes the centering transformation for every training row.

For approximately isotropic high-dimensional features, the centered hat matrix approaches

\[
H\simeq c\left(I-\frac{\mathbf1\mathbf1^\top}{n}\right).
\]

The resulting nominal leave-one-out prediction contains

\[
-\frac{c}{n}\sum_{j\ne i}A_j
=\frac{c}{n}A_i.
\]

Balanced labels therefore generate apparent positive alignment even when EEG and targets are independent.

**Executable evidence**

Using 24 independent Gaussian four-channel windows, seed 401, standard deviation 22, 1,024 samples each, processed through production feature extraction:

| Calibration evaluation | Two-way AUC |
|---|---:|
| Current aggregate implementation | **0.90476** |
| Fold-specific centering | 0.69643 |
| Fresh deployed-projector refits | 0.62500 |

The current aggregate also uses fixed Ridge λ = 60 against all four target columns. The deployed projector uses axis-specific nonzero rows, GCV, prior blending and QR orthonormalization. Boot-time pooling and immediate calibration use different sitting sets.

`prior.eeg_sd_fused` is externally fitted and was **not** the source of leakage.

**Required fix.** Refit all data-dependent preprocessing and the actual deployed estimator inside every fold. Add an independent held-out sitting evaluation. Explicitly identify any separate surrogate diagnostic.

### M2 — P0 — The permutation null is invalid and can report p = 0 on independent noise

**Location**

- [Engine:934–949](platonic-manifolds/experiments/zero_nn_eeg_manifold/muse_studio/phase4_diffusion_engine.py:934)

Current permutations keep `Z_loo` fixed and shuffle only `Z_true`.

The predictions themselves were fitted using the original targets. Consequently, the permutation null destroys the fitted label dependencies responsible for the observed statistic.

**Direct counterexample**

Using the same independent Gaussian features with balanced target rows permuted by seed 1:

| Calculation | Result |
|---|---:|
| Observed AUC | 0.70833 |
| Current shuffled-null mean | 0.506 approximately |
| Current reported p | **0.0000** |
| Recomputed fitted-null mean | 0.74512 |
| Corrected Monte Carlo p | **142/201 = 0.70647** |

The counterexample retains the existing estimator to isolate the permutation defect independently of M1.

**Required fix.** Recompute the entire predictive pipeline for every permissible permutation. Preserve sitting structure and the experimental randomization design. Use

\[
p=\frac{1+\#\{T_b\ge T_{\mathrm{obs}}\}}{B+1}.
\]

With 200 random permutations, the minimum reportable Monte Carlo p-value is approximately 0.004975.

### M3 — P0 — The advertised white-noise false-lock ceiling fails under the actual feature pipeline

**Locations**

- [Engine:72–82, 1179–1189](platonic-manifolds/experiments/zero_nn_eeg_manifold/muse_studio/phase4_diffusion_engine.py:72)
- [Engine:1403–1427, 1821–1861](platonic-manifolds/experiments/zero_nn_eeg_manifold/muse_studio/phase4_diffusion_engine.py:1403)

The engine claims at most 0.5% white-noise false locks across word positions.

I exercised the production tick path with an uncalibrated prior, deterministic engine RNG 123, independent noise seeds 0–99, 256 Hz sampling, four-second rolling buffers, fresh 512-sample increments and 16 eligible ticks per episode.

| Input | False locks | Mean raw coherence at tick 6 |
|---|---:|---:|
| Independent white noise | **7/100** | 0.35857 |
| Independent pink noise | **4/100** | 0.25759 |
| White noise plus slow drift | 2/12 | — |
| Reseat proxy with changed spectral characteristics | 10/12 | — |

White-noise lock seeds were `6, 9, 23, 70, 79, 88, 90`.

Pink noise used Fourier amplitude proportional to \(\max(f,0.25)^{-1/2}\), normalized to standard deviation 22. The drift probe added \(60\sin(2\pi\,0.2t)+3t\). The reseat probe changed spectral characteristics and channel offsets while retaining prior EMA state. It does not establish susceptibility to constant DC alone.

The spherical statistic

\[
U_t=\frac{\|\sum_i u_i\|^2-t}{t(t-1)}
\]

has zero expectation for independent unit directions with zero mean. Actual normalized directions inherit a shared prior mismatch, cold-start state and adaptive centering dynamics. Those assumptions do not automatically hold.

The past-before-update EMA ordering is correct. Causal processing alone does not guarantee centered independent directions.

**Required fix.** Introduce an explicit stabilization phase, reseat and drift detection, evidence reset rules and a held-out false-lock benchmark using the complete signal pipeline. Report episode-level rates separately by prefix position and contact state. Remove the 0.5% guarantee pending validation.

### M4 — P0 — Stale EEG and failed individual electrodes can still crystallize words

**Locations**

- [Engine:206–237](platonic-manifolds/experiments/zero_nn_eeg_manifold/muse_studio/phase4_diffusion_engine.py:206)
- [Engine:1291–1328, 1380–1385](platonic-manifolds/experiments/zero_nn_eeg_manifold/muse_studio/phase4_diffusion_engine.py:1291)
- [Engine:1781–1814, 1977–2009](platonic-manifolds/experiments/zero_nn_eeg_manifold/muse_studio/phase4_diffusion_engine.py:1781)

The acquisition loop discards LSL sample timestamps and constructs replacements from local arrival time. It has no effective stale-window rejection.

**Reproduced failures**

- Reusing one unchanged 1,024-sample Gaussian buffer, seed 7701, produced a lock on tick 10 with \(K=2.209\). No new signal arrived.
- A flat TP9 electrode combined with three healthy noise channels was classified `FAIR`. The cursor accepted the signal and produced three locks at elapsed word ticks 10, 9 and 8.
- Poor-contact rejection decays \(K\) but retains accumulated directional evidence.
- Calibration advances cue indices even when no valid capture is available. A failed final capture can leave calibration active with an exhausted cue index.

Calibration also lacks the writing path's effective blink and contact gates.

**Required fix.** Track monotonic source timestamps and consumed sample indices. Require genuinely fresh, complete post-cue measurements. Reject failed required electrodes, invalidate accumulated evidence on disconnect or reseat, and retry missed calibration cues. Validate the selected stream and channel order.

### M5 — P1 — Demonstration replay can contaminate personal alignment and pooled statistics

**Locations**

- [Engine:893–903, 969–1045](platonic-manifolds/experiments/zero_nn_eeg_manifold/muse_studio/phase4_diffusion_engine.py:893)
- [Engine:1341–1345, 1461–1478, 1524–1559](platonic-manifolds/experiments/zero_nn_eeg_manifold/muse_studio/phase4_diffusion_engine.py:1341)
- [UI:985–993](platonic-manifolds/experiments/zero_nn_eeg_manifold/muse_studio/static/index.html:985)

Replay selects EO or EC according to the known cue sign. Its story recordings contain a binary contrast regardless of the four nominal semantic axes.

Those recordings are saved alongside personal sessions and automatically pooled into subsequent alignment. The UI announces alignment once a stored sitting exists.

Binary contrast analysis also pools potentially different protocols and sources. Selecting the first \(k\) instances of each class permits evaluation windows that chronologically precede the last calibration window. The bootstrap treats individual windows as independent.

**Required fix.** Isolate replay, synthetic and live sessions by source, subject and protocol. Never auto-apply demonstration recordings to personal alignment. Use a chronological split with a guard after the final calibration observation and sitting-level uncertainty estimates.

### M6 — P1 — Involuntary probe scoring lacks stimulus-response synchronization

**Locations**

- [Engine:1651–1661, 1716–1734](platonic-manifolds/experiments/zero_nn_eeg_manifold/muse_studio/phase4_diffusion_engine.py:1651)
- [Engine:1824–1839, 1863–1914, 1942–1953](platonic-manifolds/experiments/zero_nn_eeg_manifold/muse_studio/phase4_diffusion_engine.py:1824)
- [UI:659, 689, 958–966](platonic-manifolds/experiments/zero_nn_eeg_manifold/muse_studio/static/index.html:659)

The first score can occur approximately 0.4 seconds after writing begins, before a properly presented probe has a complete response window.

Subsequent scoring references `current_theme`, while an automatic commit immediately replaces the candidate through `_begin_new_word_locked`. The visible candidate and scored theme can diverge.

Replay additionally determines the source contrast from the same randomized polarity used to construct the match condition.

The displayed `causal_p` is a raw agreement fraction. It supplies no independent evidence of an N400/ErrP response.

**Required fix.** Assign immutable probe IDs, record presentation timestamps, acknowledge rendered stimuli and score only eligible post-presentation windows. Separate replay diagnostics from involuntary-response measurements. Rename the statistic to accuracy or agreement.

### M7 — P1 — Sentence-start boosting bypasses Edge 23 conservation

**Locations**

- [Engine:535–553, 760–839](platonic-manifolds/experiments/zero_nn_eeg_manifold/muse_studio/phase4_diffusion_engine.py:535)
- [K6 open-token definition:660–671](platonic-manifolds/experiments/zero_nn_eeg_manifold/run_pilot_k6_wave14a_asymmetric_brain_language.py:660)
- [UI:651](platonic-manifolds/experiments/zero_nn_eeg_manifold/muse_studio/static/index.html:651)

The clean open-class vocabulary contains space-prefixed lowercase tokens. Sentence starts require unspaced capitalized tokens or space-prefixed capitalized tokens following a period.

Consequently, the original open fiber support is empty at these positions.

After solving the gauge projection, the engine constructs `q_open` from the top 80 base candidates, transfers lowercase semantic energies to capitalized tokens and independently renormalizes. This discards the conserved distribution and can eliminate frozen tokens entirely.

The live coupling budget is also `clip(0.8 + kappa_eff, 0, 2)`. A displayed effective coupling of zero still permits steering.

The single-word filter rejects legitimate one-letter words while accepting alphabetic BPE fragments.

**Required fix.** Either freeze sentence starts under the existing partition or formally define a verified capitalized/opening-token partition. Check skeleton equality, marginal conservation and KL on the final distribution. Expose the actual steering budget.

### M8 — P1 — A scheduler race commits stale words after pause and reset

**Locations**

- [Engine:1779–1805, 1863–1915](platonic-manifolds/experiments/zero_nn_eeg_manifold/muse_studio/phase4_diffusion_engine.py:1779)
- [Engine:1996–2009](platonic-manifolds/experiments/zero_nn_eeg_manifold/muse_studio/phase4_diffusion_engine.py:1996)
- [HTTP handlers:99–151](platonic-manifolds/experiments/zero_nn_eeg_manifold/muse_studio/server.py:99)

The scheduler snapshots state, releases its lock for rendering and then commits without validating that the writing session, prefix or word is unchanged.

**Deterministic reproduction**

1. Advance the seed-6 noise episode to its locking tick.
2. Block the renderer after the scheduler releases the engine lock.
3. Pause writing and reset.
4. Release the renderer.

The paused, reset engine committed **“Warm”** with zero recorded word ticks and reset \(K=0.55\).

Calibration has a similar capture race. Acquisition shutdown also uses a bounded join and a reused running flag, allowing an old acquisition worker to survive a reconnect.

**Required fix.** Introduce session, acquisition, calibration and word generation counters. Validate every snapshot again before publishing or committing. Give acquisition workers independent cancellation tokens.

### M9 — P1 — Background adapter loading permits duplicate initialization, misleading provenance and host-path disclosure

**Locations**

- [Engine:583–654, 747–751, 868–871](platonic-manifolds/experiments/zero_nn_eeg_manifold/muse_studio/phase4_diffusion_engine.py:583)
- [Engine:1633–1639, 1925–1935](platonic-manifolds/experiments/zero_nn_eeg_manifold/muse_studio/phase4_diffusion_engine.py:1633)
- [UI:1064–1066](platonic-manifolds/experiments/zero_nn_eeg_manifold/muse_studio/static/index.html:1064)

Availability checks only the Python modules. Missing model assets do not make the option unavailable.

The shared engine and model initialization checks occur outside a single protected loading transaction. Concurrent selection requests can start duplicate initialization. Error recovery silently falls back to Fast Manifold while session logs retain the requested adapter ID.

A real missing-tokenizer failure propagated an absolute workstation path through `_load_error` to the UI.

**Required fix.** Use one in-flight loading operation per adapter and shared dependency. Publish immutable, complete adapter bundles atomically. Preflight required assets, sanitize returned errors and record both requested and effective verbalizers.

### M10 — P1 — Undo corrupts grammatical and historical cursor state

**Location**

- [Engine:1684–1696, 1735–1773](platonic-manifolds/experiments/zero_nn_eeg_manifold/muse_studio/phase4_diffusion_engine.py:1684)

Undo reconstructs the next grammar slot from the remaining word count.

For example, after committing `Silver water`, undo leaves `Silver` with `POST_VERB` where the original transition requires `NOUN_SG`.

The completed-sentence branch can remove a lexical word when undoing an isolated punctuation commit. Lock history, counters and persisted state are not consistently restored.

**Required fix.** Maintain reversible commit snapshots containing prefix, sentence state, grammar slot, trajectory, counters and historical metadata. Add round-trip tests for ordinary words, periods and automatically completed sentences.

### M11 — P1 — Orthogonality is being interpreted as semantic identification

**Locations**

- [Engine:309–357, 576–580, 609–613](platonic-manifolds/experiments/zero_nn_eeg_manifold/muse_studio/phase4_diffusion_engine.py:309)
- [K10b prior construction:306–342, 413–421](platonic-manifolds/experiments/zero_nn_eeg_manifold/run_pilot_k10b_unified_brain_prior_diffusion.py:306)

The fused fMRI basis is obtained by SVD. Its orthogonality is verified. Its axes do not acquire intrinsic Water/Room, People/Solitude, Motion/Stillness and Light/Night meanings from SVD.

Fast Manifold explicitly assigns the themes to its own word coordinates. The generative adapters instead construct token vectors from unweighted, vocabulary-centered first-16 coordinates. The fused prior was constructed in a separately centered Wiener-weighted coordinate system.

The code establishes neither the semantic identification nor exact metric alignment of these two representations.

**Required fix.** Label the thematic assignments as a designed coordinate convention. Preserve the fitted coordinate transformation for generative token scoring and independently validate the proposed theme-to-axis correspondence on held-out data.

### M12 — P2 — Notch documentation and displayed constants disagree with measured behavior

**Locations**

- [Engine:165–180, 268–278, 1179–1189](platonic-manifolds/experiments/zero_nn_eeg_manifold/muse_studio/phase4_diffusion_engine.py:165)
- [UI:687–688](platonic-manifolds/experiments/zero_nn_eeg_manifold/muse_studio/static/index.html:687)

At 258.6 Hz, the measured interior amplitude ratios were approximately \(3.26\times10^{-8}\) at 60 Hz and \(8\times10^{-9}\) at 120 Hz. The filters work well under those conditions.

The 44 Hz amplitude ratio was approximately 0.96834. The documentation's zero-distortion claim is too strong.

At 250 Hz, the 95%-of-Nyquist guard skips the 120 Hz notch, giving approximately 0.99992 amplitude transmission through the pre-notch function.

The UI initializes \(K\) and its lock threshold to 0.40 and 2.10, while the engine starts at 0.55 and 2.05.

**Required fix.** Document actual frequency-dependent behavior and derive displayed constants from engine state.

### M13 — P2 — Supplied tests pass without exercising the principal scientific failure modes

**Location**

- [Test suite:98–165, 186–206, 238–282](platonic-manifolds/experiments/zero_nn_eeg_manifold/muse_studio/test_phase4_diffusion_studio.py:98)

All six tests passed with disk persistence redirected to memory.

The noise test uses a single short seeded run. Calibration replay exercises known-sign contrasts. HTTP coverage verifies adapter availability without proving the requested adapter actually loaded or generated the output. Undo assertions do not reconstruct the previous semantic and grammatical state.

Some tests also operate through the normal session persistence path. The host-leak test itself embeds a workstation-specific username literal.

**Required fix.** Add isolated temporary or in-memory session fixtures and deterministic regression tests for M1–M11. In particular, preserve the discovered noise seeds, repeated-buffer case and renderer-barrier race.

## Phase 4 verified strengths

- [x] The 24 story coordinates have exactly zero mean and Gram matrix \(6I_4\).
- [x] The supplied fused `V4` basis is orthonormal to floating-point precision.
- [x] External prior scaling statistics are independent of the evaluated personal sitting.
- [x] EMA projection scores the current observation before updating its stored center and drift.
- [x] The feature extractor uses the supplied live sample rate for pre-notch filtering.
- [x] Positive common-gain and DC invariance survived a 37× gain probe with maximum feature differences of approximately \(3.98\times10^{-13}\) at 256 Hz and \(4.74\times10^{-13}\) at 258.6 Hz.
- [x] Simulated blink rejection skips accumulation.
- [x] Complete contact failure suppresses direct evidence accumulation.
- [x] The prefix cache separates adapters and text prefixes.
- [x] Timeout resets accumulated evidence without forcibly committing a word.
- [x] Static `index.html` contains no external CDN dependency or literal workstation home path.
- [x] All six supplied tests passed under read-only audit isolation.

---

# Audit provenance and limits

| Artifact | SHA-256 |
|---|---|
| [K10c receipt](platonic-manifolds/experiments/zero_nn_eeg_manifold/results_pilot_k10c_larger_verbalizer_swap.json) | `faa5b3fae58c5958f9a57cd2146e686862c7af4337be1a05e66db88e360ca702` |
| [K10c gallery](platonic-manifolds/experiments/zero_nn_eeg_manifold/PILOT_K10C_VERBALIZER_GALLERY.md) | `7247a15ea69f185601c2938e60a8e1b375010eedec4b25cb058b9f952e0f2836` |
| [K10b receipt](platonic-manifolds/experiments/zero_nn_eeg_manifold/results_pilot_k10b_unified_brain_prior_diffusion.json) | `ee1137a7ece5e3872e228bbcac43ac48bb8f86e0ded5e39153f0aafee597807e` |
| [Unified brain prior](platonic-manifolds/experiments/zero_nn_eeg_manifold/prebuilt_manifolds/unified_zero_nn_brain_prior_v1.npz) | `0911e27d659084b1054d9601723f517faa1d6a9900b557bcf0a13159ed434bd8` |
| Qwen model weights | `88c142557820ccad55bb59756bfcfcf891de9cc6202816bd346445188a0ed342` |

Qwen verification used the [pinned public model revision](https://huggingface.co/Qwen/Qwen2.5-0.5B/tree/060db6499f32faf8b98477b0a26969ef7d8b9987) streamed into memory.

An initial larger replay was interrupted by a workstation restart. The subsequent lower-memory verification completed the real-weight forward pass, numerical parity checks, vocabulary mapping and severed starter replay. I did not complete an independent full fMRI refit and regeneration of every gated beam. Historical trajectory identity and raw paired inference remain limited by absent per-segment receipts.

No physical Muse hardware was exercised. Studio findings use real recorded Muse data where indicated, synthetic signal controls and the production scheduler/tick implementations.

## Required R2 exit criteria

**K10c**

1. Verify the correct Edge 23d entropy-relative inequality.
2. Recompute comparable selected-output metrics.
3. Correct causal and trajectory-parity claims.
4. Preserve raw paired observations and moderate the attractor conclusion.

**Muse Studio**

1. Eliminate held-out centering leakage and replace the permutation null.
2. Demonstrate a preregistered false-lock ceiling through the complete signal-processing pipeline.
3. Reject stale and invalid recordings before evidence accumulation.
4. Preserve Edge 23 after all live steering transformations.
5. Resolve stale asynchronous commits and separate replay provenance.

R2 should verify these specific scientific and implementation corrections. Additional defensive receipt-validator work is unnecessary.

**Final recommendation — retain the K10c numerical adapter, revise the experiment's scientific claims, and hold Phase 4's calibration and live semantic-control claims until the blocking counterexamples have been resolved.**
