# Pre-Registration: Track A (`v16`) Active Geometric & Multi-Channel Living ZeroNN Reader

**Epistemic Tier:** `HYPOTHESIS` (prospective prior to locked `--confirmatory` execution; confirmatory receipt will report `PRELIMINARY / EXPLORATORY` with equal-footing passes and failures).  
**Branch & Scope:** Isolated local branch `research/living-zeronn` inside `wt-living-zeronn` (leaving `platonic-manifolds/main` and locked `v15` commits `1e7fa11` / `fa3172d` untouched byte-for-byte).  
**Standing Mathematical Philosophy:** Pure physics, math, and geometry (zero neural networks, zero backpropagation, zero `scipy`/ML); always a living coupled-oscillator lattice ($\dot{K} \neq 0, \dot{A} \neq 0$) with explicit matched-budget static ($\dot{K} = 0, \dot{A} = 0$) baseline controls.

---

## 1. Scientific Motivation & Lean 4 Grounding

Following locked `v15` (`fa3172d79c`) and Core's Lean 4 breakthrough (`AnchorRecovery.lean` + `HistoryAddress.lean`), this prospective benchmark tests three core mechanisms on **100% brand-new, unseen histories and seeds**:

1. **Direct Physical Inverse (`AnchorRecovery.lean:14-73`):** Under ZeroNN's external drive $F_{\mathrm{ext}}(z, q) = \beta_{\mathrm{in}} \max(\langle z, q \rangle, 0)^2 (q - \langle z, q \rangle z)$, normalizing a positively illuminated displacement to unit direction $d$ satisfies
   $$u = q - \langle d, q \rangle d = \langle z, q \rangle z \implies z = \mathrm{unit}(q - \langle d, q \rangle d),$$
   with Lean-certified perturbation bound $\| \mathrm{unit}(u') - z \| \le 4 \|d' - d_{\mathrm{exact}}\| / \|u'\|$. The additive reader `zero_nn/active_geometric_reader.py` implements this inverse with smooth scale-free Lean-stability precision weighting $((\|\Delta\| \cdot \|u\|) / p_{\max})^6$ above a per-site relative precision floor (`0.40`, zero `argmax`, exact $O(D)$ covariance), fail-closed dark/parallel/weak-norm/small-denominator abstention, and single-resolution stepping ($h = 0.1$) to avoid two-step Richardson noise amplification under coordinate observation noise ($\sigma = 10^{-3}$).
2. **Per-Site Retention, Explicit Ungated vs. `Mgate`-Gated Selectivity, and Chiral-`A` vs Symmetric-`K` Channels:** Preserves individual site direct and lateral responses *before* bivector pooling, explicitly separates **ungated sensory retrieval diagnostics** from **`Mgate`-gated retrieval decisions** (`select_visit_passive_gated` & `v15_pooled_lateral_mgate_gated`, abstaining fail-closed with `MGATE_CLOSED` whenever `Mgate` is closed, preventing static `dK/dt = 0` norm-matched leaks found in `v15`), and explicitly separates organ-level chiral lag (`A`) from symmetric (`K`) fields (`observability_tier = "internal_coupling_channel"`), never conflating internal state access with external displacement-only reads (`observability_tier = "external_displacement_only"`).
3. **Strict `HistoryAddress.lean` Pre-Onset Causality (`prior_signal_causal`):** Every history prior fed to `build_history_address_prior(...)` must depend strictly on observations fixed prior to incoming cue arrival ($i < t$): either (a) the canonical built-in fixed cue-independent probe bank (or a custom full-rank spanning bank explicitly certified via `probe_bank_is_precommitted_fixed=True`), or (b) passively cached responses to strictly earlier streamed tokens (forwarding `partial_anchor_inversion.abstained` whenever the exported partial inversion abstains). Both cue-conditioned post-onset reads AND unverified or low-rank cue-derived banks (e.g., `[q, -q]`) are rejected fail-closed (`ValueError`).

---

## 2. Strict Disjointness from `v15` & Split Isolation

- **Seed Disjointness:** All `v16` seeds live in `860xxx` (dry-run: `860100..860301`) and `861xxx–863xxx` (confirmatory: `861000..861019`, `862000..862019`, `863000..863015`), programmatically verified to have **0 overlap** with every `v15` seed set (`{1000..2201, 73100..74315}`) and across internal splits.
- **Brand-New Disjoint Prose Corpus:** Four new natural domains (`geology`, `clockwork`, `weaving`, `cartography`), neutral `ledger` bridges, and strictly orthogonal unseen OOV `mycology` sentences (placed on axis `11` orthogonal to the `11`-dimensional training diffusion subspace). Programmatically verified:
  - `0` sentence overlap across Train, Dry-Run, Confirmatory, OOV, and all `v15` corpora;
  - `0` content-word vocabulary overlap between `mycology` (OOV) and all seen splits (`max_oov_train_cosine == 0.0`).

---

## 3. Pre-Registered Experimental Families & Operating Modes

Each 4-visit donor world preserves distinct visit IDs (`visit_0..visit_3`) across matched lengths and common cues, reporting accuracy, abstention rate, conditional accuracy, cosine margin over true rival, strongest rival margin, agreement with `direct_Z_upper_bound`, exact simulated clone step count, and escalation rate.

### Family A — Brand-New Unseen Prose Active vs. Passive vs. Hybrid (`20` confirmatory worlds × `4` visits = `80` trials; $\sigma \in \{0, 10^{-5}, 10^{-3}\}$)
Compares:
- `direct_Z_upper_bound` (`full_state_upper_bound`, `pre_onset_causal`, `0` steps)
- `active_single_res_h01` (`external_displacement_only`, `pre_onset_causal`, `27` steps)
- `active_single_res_rep2` (`external_displacement_only`, `pre_onset_causal`, `54` steps — matched budget vs 2-step)
- `active_two_step_extrap` (`external_displacement_only`, `pre_onset_causal`, `54` steps)
- `passive_pre_onset_4tok` (`external_displacement_only`, `pre_onset_causal`, `8` steps on prior bridge tokens `< t`; conservative 2-step charging convention counts both the ordinary driven streaming tick and the paired quiet clone tick per cached token)
- `hybrid_pre_onset_gated` (`external_displacement_only`, `pre_onset_causal`, `8` steps if confident, `+27 = 35` steps only on low passive margin `< 0.015` or abstention)
- `passive_cue_direct_1step` (`2` steps, `cue_conditioned_post_onset`, ungated diagnostic)
- `passive_cue_per_site_direct_lat` (`26` steps, `cue_conditioned_post_onset`, ungated per-site direct+lateral diagnostic + `Mgate`/`Cgate` telemetry)
- `living_per_site_lateral_only` (`26` steps, `cue_conditioned_post_onset`, ungated lateral-only diagnostic)
- `v15_pooled_lateral` (`160` steps, `cue_conditioned_post_onset`, ungated authentic `v15` 80-tick pooled bivector) & `v15_pooled_lateral_mgate_gated` (`160` steps, explicit `Mgate`-gated decision arm abstaining with `MGATE_CLOSED` when `Mgate` is closed)
- `chiral_A_channel_living` & `sym_K_channel_living` (`internal_coupling_channel`, `pre_onset_causal`, `0` probe steps)
- Matched-budget static ($\dot{K} = 0, \dot{A} = 0$, calibrated to the world median living $\|K\|_F$ across prototype and test visits in Families A/B, and aligned to the exact clean prototype history in Family C): `static_dK0_active_h01` (`27` steps), `static_dK0_passive_direct_lat` (`26` steps), `static_dK0_lateral_only` (`26` steps), `static_dK0_v15_pooled` (`160` steps, ungated), `static_dK0_v15_mgate_gated` (`160` steps, explicit `Mgate`-gated control)
- Counterfactual / matched physical-history permutation controls: `birth_only_null`, `permuted_history_active_null` (shuffled token order preserving exact unigram multiset, length, bridge, and `27`-step active budget), `permuted_history_hybrid_null` (same physical shuffled-token histories evaluated under the hybrid reader), `label_derangement_null` (explicitly labeled cyclic reassignment diagnostic), `site_id_swapped_active`

### Family B — Matched-Unigram Order + Extended Bridge: Living vs. Static (`20` confirmatory worlds × `4` visits = `80` trials; $\sigma \in \{0, 10^{-3}\}$)
All 4 visits share matched concept-cluster unigram counts in distinct temporal orders followed by a 6-token shared neutral bridge (`12` ticks), evaluating noise robustness, living `Mgate` vs static `dK/dt = 0` `Mgate` selectivity, living lateral vs static lateral margin, and chiral `A` vs symmetric `K` order margin.

### Family C — Crossed Orthogonal/Reflected Frames, Lean Stability Bound, Causality, OOV/Abstention & Skill Continuity (`16` confirmatory worlds)
Audits:
1. Exact $O(D)$ proper rotation ($\det = +1$) and improper reflection ($\det = -1$) covariance ($\le 10^{-12}$);
2. Crossed-frame retrieval (writer in $I$, reader in unknown reflected $Q$ using unaligned local probes): comparing unaligned $\hat{Z}$ against frame-invariant $\hat{G} = \hat{Z}\hat{Z}^T$ and public-calibration-axis aligned $\hat{Z}$;
3. Exact Lean `AnchorRecovery.lean` `anchor_stability` bound (`max_violation == 0.0`);
4. `HistoryAddress.lean` pre-onset cue invariance (`0.0`) and fail-closed post-onset rejection (`100%`);
5. Dark/parallel/weak-norm abstention (`100%`) and zero false `Mgate` triggers on cold manifolds, orthogonal OOV `mycology` cues (`max_oov_phi_burg == 0.0`), and static `dK/dt = 0` controls;
6. Earlier-skill continuity (`verify_onset_lean_reference_bound` valid, `raw_cos >= 0.999999`, bound `<= 1e-8`) before and after an unrelated intervening streaming burst.

---

## 4. Pre-Registered Confirmatory Hypotheses (`H1`–`H6`) & Statistical Plan

All paired world-level contrasts use exact two-sided Wilcoxon signed-rank tests with family-wise Holm-Bonferroni correction ($\alpha = 0.01$; in 2-world dry-run mode, statistical Holm checks are explicitly reported as `"NOT_EVALUATED"`):
- **`H1_active_recovers_direct_Z_and_beats_v15_pooled`**: Clean prose `active_single_res_h01` accuracy `>= 0.75`, agreement with `direct_Z_upper_bound >= 0.85`, `birth_only_null` `0` hits & `100%` abstention, and Holm-significant superiority over `v15_pooled_lateral` (accuracy & margin), `permuted_history_active_null`, and `site_id_swapped_active`.
- **`H2_single_step_noise_robustness_over_two_step`**: Noisy ($\sigma = 10^{-3}$) prose `active_single_res_h01` accuracy `>= 0.70`, and both `active_single_res_h01` (`27` steps) and matched-budget `active_single_res_rep2` (`54` steps) Holm-beat `active_two_step_extrap` (`54` steps) on accuracy and margin.
- **`H3_per_site_and_hybrid_efficiency_tradeoff`**: Per-site `passive_cue_per_site_direct_lat` (`26` steps) Holm-beats `v15_pooled_lateral` (`160` steps) on clean prose accuracy; strictly pre-onset `hybrid_pre_onset_gated` achieves `mean_simulated_steps < 27.0` while retaining `>= 90%` of `active_single_res_h01`'s clean accuracy and Holm-beating matched `permuted_history_hybrid_null`.
- **`H4_matched_unigram_noise_and_living_plasticity`**: Matched-unigram noisy ($\sigma = 10^{-3}$) `active_single_res_h01` accuracy `>= 0.70` and Holm-beats `active_two_step_extrap` (acc & margin) and `permuted_history_active_null`; living `v15_pooled_lateral_mgate_gated` `Mgate >= 0.80` vs static `dK/dt = 0` `static_dK0_v15_mgate_gated` `Mgate == 0.0` with `100%` fail-closed abstention; living lateral Holm-beats static `dK/dt = 0` lateral margin; chiral `A` Holm-beats symmetric `K` margin.
- **`H5_frame_covariance_crossed_frames_and_lean_bound`**: Proper rotation & reflection covariance `<= 1e-12`; crossed-frame `gram_hat` and calibration-axis aligned $\hat{Z}$ both achieve `>= 0.70` accuracy and Holm-beat unaligned $\hat{Z}$; `100%` Lean `anchor_stability` satisfaction (`max_violation == 0.0`).
- **`H6_causality_abstention_zero_oov_false_and_skill_continuity`**: `0.0` pre-onset cue dependence across distinct incoming cues (`fam_cue` vs `oov_cue`), `100%` rejection of both post-onset reads AND cue-derived low-rank probe banks `[q, -q]`, `100%` dark/parallel/weak-norm abstention, `0` false cold/OOV/static `Mgate` triggers with `100%` `Mgate`-gated abstention (`max_oov_phi_burg == 0.0`), and `100%` before/after skill continuity (`raw_cos >= 0.999999`, bound `<= 1e-8`, `all_pairs_satisfy_lean_bound == True`).

---

## 5. Minimal Provenance & Bounded Scientific Red-Teaming Policy

- **Pre-run scientific review cap:** At most **2 cold-start adversarial rounds** (`R1` full scientific/physics/math/causality/leakage audit → `R2` verification of R1 fixes), stopping immediately if core physics/reader files do not change across 2 rounds.
- **Minimal receipt validation:** Schema, finiteness, split/seed disjointness, zero `/Users/` path leaks, clean Git `HEAD` + `pre_run_bundle_sha256`, `.sha256` sidecar, normal + `python3 -O` bit-exact deterministic replay, and exact summary + Wilcoxon/Holm recomputation directly from raw per-world rows. No synthetic anti-forgery JSON solvers.
- **Zero post-hoc retuning:** No code, parameter, or threshold edits after `--confirmatory` runs. Every passing and failing hypothesis and exploratory control (including static `dK/dt = 0` active accuracy and `Cgate` leak diagnostics) is reported transparently on equal footing.
