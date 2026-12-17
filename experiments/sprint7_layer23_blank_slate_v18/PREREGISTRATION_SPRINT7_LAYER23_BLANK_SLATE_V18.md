# Preregistration — Sprint 7 Lane 1B (`v18`): Coordinate-Free Layer 2/3 Shared-Tangent Handedness, `R-U4` Intrusion Cure, & `H5` Blank-Slate Co-Evolving Manifold

- **Experiment ID:** `sprint7_layer23_blank_slate_v18`
- **Owner:** `[Cartan]` Living ZeroNN (`wt-living-zeronn`, branch `research/living-zeronn`)
- **Modules Under Test (Read-Only Over Locked `v15`–`v17`):**
  - `zero_nn/layer23_order_adapter.py`
  - `zero_nn/blank_slate_manifold.py`
  - Locked read-only dependencies (ZERO modifications permitted): `zero_nn/living_perturbation_sensor.py`, `zero_nn/active_geometric_reader.py`, `zero_nn/hypothesis_directed_sensor.py`
- **Core Philosophy:** Pure Physics, Math & Geometry — Zero Neural Networks, Zero Backpropagation, Always a Living Lattice (`dK/dt != 0`, `dA/dt != 0`, `dU/dt != 0`). Live Coherence Capital (`I_phi`, `PR`, `C_0.5`), emergent geometry, and predictive capability are measured and reported distinctly.
- **Epistemic Tier:** `PRELIMINARY / EXPLORATORY` (pre-run lock) -> `MEASURED (Audited)` upon locked confirmatory execution and audit closeout.

---

## 1. Strictly Disjoint Seed Bands & Corpus Isolation

All `v18` world seeds are programmatically verified to have **zero overlap** with all previously run suites (`v15`: `1000..2201`, `73100..74315`; `v16`: `860100..863015`; `v17`: `970100..973015`) and zero overlap across internal families or dry vs. confirmatory splits. Family D derives independent RNG sub-seeds per component (`seed * 10 + 1` frame, `seed * 10 + 2` lattice, `seed * 10 + 3` blank-slate) with Mezzadri QR sign-corrected unbiased Haar `O(D)` sampling.

| Family | Dry Seeds (`--dry-run`) | Confirmatory Seeds (`--confirmatory`) | Worlds |
|---|---|---|---|
| **Family A** — Layer-3 Shared-Tangent SVO Order, `R-H3` Transplant & Spacing/Noise Curves | `980100..980101` | `981000..981019` | 20 |
| **Family B** — `R-U4` Multi-History First-Writer Intrusion Cure, Solitary Sums & Cache Controls | `980200..980201` | `982000..982019` | 20 |
| **Family C** — `H5` Blank-Slate Co-Evolving Manifold From Tick 0 (Opaque Randomized Token IDs) | `980300..980301` | `983000..983019` | 20 |
| **Family D** — Universal Invariants & Improper-Reflection (`det(Q) = -1`) Covariance Audit | `980400..980401` | `984000..984015` | 16 |

**Family C Vocabulary & Bigram Isolation:**
- Dry worlds use opaque token IDs `dry_w{seed}_t{perm:02d}` on a 4-role 13-token developmental grammar.
- Confirmatory worlds use freshly randomized per-world opaque token IDs `conf_w{seed}_t{perm:02d}` on a 5-role 19-token developmental SVO + synonym curriculum (`DET[2]`, `SUBJ[5]`, `VERB[5]`, `OBJ[5]`, `END[2]`).
- Same-role synonyms **never** appear adjacent in training episodes.
- Held-out test clauses contain **100% strictly unseen bigrams** (`0` overlap with training bigrams, enforced fail-closed; 40 held-out transition occurrences spanning 20 distinct bigrams per confirmatory world).

---

## 2. Families, Controls & Primary Hypotheses (`16` Holm-Bonferroni Contrasts, `α = 0.01`)

All `16` primary confirmatory contrasts are evaluated on paired per-world deltas (`delta_w`, oriented so positive values favor the hypothesis) via the **exact two-sided paired Wilcoxon signed-rank test** (computed directly over all $2^n$ sign assignments with zero external dependencies) and adjusted jointly across all **16** contrasts via **Holm-Bonferroni** at family-wise `α = 0.01`.

**Universal Confirmatory Pass Convention (Identical Across All `C01`–`C16`):**
Each contrast `Ck` passes in confirmatory mode if and only if ALL THREE conditions hold:
1. `holm_p < 0.01` (exact two-sided paired Wilcoxon + 16-contrast Holm-Bonferroni),
2. `median_delta > 0.0` (strictly positive per-world median in the hypothesis direction), AND
3. any explicit effect-floor gate declared for `Ck` below.

In `--dry-run` mode, all 16 Holm contrasts report `"NOT_EVALUATED"`.

### Family A (`20` worlds: `981000..981019`) — Layer-3 Shared-Tangent Betti-Onsager SVO Order & `R-H3` Language Bond Transplant
Lattice geometry: $N = 36, D = 12$. Mirror order (`A_before_B` vs. `B_before_A`) is counterbalanced across even/odd worlds (`10` forward, `10` reversed). All Layer-3 probes spend `70` total clone steps (`7` polarized cues × `2` matched clones × `5` steps, `dt = 0.1, n_free_steps = 4`, `0`-bit parent mutation, `external_displacement_only`, zero private-state helper calls). Note: the infinitesimal Betti-Onsager antisymmetrizer cancels potential forces identically when `A = 0`; the finite-step estimator (`dt > 0`) suppresses `A = 0` potential residuals cubically (`O(dt^3)`), verified explicitly via a finite-`dt` convergence diagnostic (`dt = 0.1` vs `dt = 0.05`).
- **`C01` (`H1` — Living SVO vs. `A = 0` Symmetrized Falsifier):** `delta = live_signed_score - a0_signed_score`. Extra gate: `live_acc >= 0.90`.
- **`C02` (`H2a` — Post-Reset Mirror Decoding: Living SVO vs. Equally Funded Single-Kick History Decoder):** On identical post-reset recipient poses carrying forward vs. reversed donor bonds (`tx_fwd`, `tx_rev`), compares empirical 2-history accuracy of 70-step Shared-Tangent Betti-Onsager (`tx_direct_acc`) minus the empirical precommitted 70-step symmetric single-kick decoder (`sk_tx_pair_acc`, classifying by `sign(symmetric_projection)` on `tx_fwd` and `tx_rev`). `delta = tx_direct_acc - sk_tx_pair_acc`. Extra gate: `tx_direct_acc >= 0.90` and exact query-swap invariance diagnostic `single_kick_max_mirror_diff <= 1e-13`. *(Also logs un-reset donor single-kick accuracy `sk_donor_pair_acc` diagnostically.)*
- **`C03` (`H2b` — Living SVO vs. Frozen Static Control `dK/dt = 0, dA/dt = 0`):** `delta = live_signed_score - static_signed_score`. Extra gate: `live_acc >= 0.90`.
- **`C04` (`H3` — `R-H3` Language Bond Transplant Direct Reversal vs. `A = 0` Transplant):** Donor `(K, A)` installed into neutral post-reset recipient flips handedness on forward vs. reversed donor (`tx_direct_sep = 0.5 * (H_fwd - H_rev)`) strictly more than the `A = 0` transplanted falsifier (`symmetrize_a = True`). `delta = tx_direct_sep - tx_direct_sep_a0`. Extra gate: `tx_direct_acc >= 0.90`.
- **`C05` (`H4a` — `R-H3` Unseen Synonym Continuation Transfer vs. `A = 0` Transplant):** On NEVER-streamed synonym cues (`q_a' = normalize(0.85 q_a + sqrt(1-0.85^2) e_1)`, `q_b' = normalize(0.85 q_b + sqrt(1-0.85^2) e_2)` with orthogonal `e_1, e_2`), `delta = tx_syn_sep - tx_syn_sep_a0`. Extra gate: `tx_syn_acc >= 0.85`.
- **`C06` (`H4b` — `R-H3` Unseen Synonym Continuation Transfer vs. Strict Exact-Key Event Cache):** Paired accuracy delta against an explicit `ExactKeyEventCache` (stores exact seen vector tuples, performs real exact-key lookup, abstains on cache miss with unbiased `0.5` expectation): `delta = tx_syn_acc - exact_cache_syn_acc`. Extra gate: `tx_syn_acc >= 0.85`. *(A full-history `PivotGeometricEventCache` storing raw episode vectors and orienting endpoints by cosine similarity is also implemented and logged transparently side-by-side; `C06` claims superiority strictly over exact-key event records, not unbounded raw-vector geometric caches.)*
- **Diagnostics A3 (Non-Gated Honest Reports):**
  - Intervening neutral spacing decay curve `gap_episodes ∈ {0, 1, 2, 4}` (`0, 22, 44, 88` ticks),
  - External pose observation noise decay curve `σ ∈ {0.0, 1e-4, 5e-4, 1e-3, 3e-3}` (single advancing RNG),
  - Finite-`dt` `A = 0` convergence diagnostic `|a0(dt=0.1)| / |a0(dt=0.05)|`,
  - Live Coherence Capital (`i_phi`, `participation_ratio`, `coherence_capital_p05`) on `s_live` vs `s_stat`.

### Family B (`20` worlds: `982000..982019`) — `R-U4` Multi-History Trade-Off & Entrenched First-Writer Intrusion Cure
Lattice geometry: $N = 36, D = 12$. `ElasticMultiHistoryOrderOrgan` pairs a fast working lattice (`fast_gamma_a = 0.45`) with `P_hist` inverse-Burg novelty write scheduling and a slow long-horizon backbone (`slow_gamma_a = 0.012`) receiving unidirectional fast->slow elastic consolidation (`(K_F, A_F) -> (K_S, A_S)`), avoiding slow-to-fast interference.
- **`C07` (`H5` — 4-Episode Simultaneous Orthogonal SVO Capacity in Slow Backbone vs. `A = 0`):** On 4 mutually orthogonal SVO episodes with randomized per-episode mirror orientations, `delta = cap4_mean_signed - cap4_a0_mean_signed`. Extra gate: `cap4_acc >= 0.85`. *(Also logs oldest-episode `Ep0` retention margin of `slow` backbone vs. decay-matched `single_fast_flat (gamma_a = 0.45)` to expose the single-timescale retention/plasticity trade-off transparently.)*
- **`C08` (`H6` — `R-U4` Entrenched First-Writer Intrusion Cure: Fast+Novelty Working Channel vs. Slow Single-Timescale Flat Control):** On counterbalanced entrenched `3x Ep0 -> 1x Reversed Ep3`, compares the agile fast-decay + `P_hist` novelty-damped working channel (`channel="fast"`) against the single slow-scale flat control (`gamma_a = 0.012`, fixed `6` steps, `use_novelty_damping=False`, `use_elastic_two_scale=False`). `delta = fast_nov_latest_signed - slow_flat_latest_signed`. Extra gate: `fast_nov_first_intrusion_rate < slow_flat_first_intrusion_rate`. *(Narrowed explicitly to the combined fast-decay + novelty-damping working channel vs. slow single-scale baseline; BOTH a decay-matched single-timescale fast flat control `gamma_a = 0.45, fixed 6 steps` AND a decay+exposure-matched single-timescale fast flat control `gamma_a = 0.45, exact per-episode step schedule` are explicitly run and logged in every row and summary to isolate decay vs. novelty vs. exposure effects!)*
- **`C09` (`H7` — Breaking Age-Matched Linear Solitary-Response Sums — Fresh & Dose-Matched):** On the exact same counterbalanced entrenched `3x Ep0 -> 1x Reversed Ep3`, computes BOTH (a) the fresh-organ age-matched solitary-response sum AND (b) the exact dose-matched solitary-response sum (replaying each episode with its exact living per-episode exposure step count and identical subsequent aging). Compares against the stricter of the two per world: `delta = fast_nov_latest_signed - max(solitary_fresh_signed, solitary_dose_matched_signed)`. Extra gate: `median_rel_diff_from_dose_matched_solitary > 0.50`.
- **`C10` (`H8` — Unseen Synonym Reversal Transfer vs. Strict Exact-Key Event Cache):** On unseen synonym-paraphrase queries (`cos = 0.85`) of the entrenched latest reversal, compares against the explicit `ExactKeyEventCache`: `delta = fast_nov_syn_latest_correct - exact_cache_syn_acc`. Extra gate: `fast_nov_syn_latest_acc >= 0.80`. *(Also logs `PivotGeometricEventCache` side-by-side transparently.)*

### Family C (`20` worlds: `983000..983019`) — `H5` Blank-Slate Co-Evolving Manifold From Tick 0 (`0` Pre-Settled Anchors)
Empty at tick 0 (`vocab_size == 0`), randomized opaque token IDs, `dim = 12`, `settle_steps_per_episode = 1`, `sleep_settle_steps = 18`, matched smoothing prior `sm = 0.02`, normalized fallback to `P_dir` when chiral evidence is absent. Spectral baselines (`Batch 2-Hop [R, L] SVD` and `1-Hop W-SVD`) inject their coordinates into the **100% shared live prediction head** (`clone_with_replaced_geometry`, identical decayed `W_dir` and living `A`) so ONLY word geometry differs! Live Coherence Capital (`i_phi`, `PR`, `C_0.5`) is logged separately from unseen-bigram NLL and role accuracy.
- **`C11` (`H9a` — Emergent Role Separation Gap vs. `one_hop_adjacency` Collapse Trap):** `delta = h5_live_gap - h5_1hop_gap`. Extra gate: `mean(h5_live_gap) > 0.35` and `mean(h5_1hop_gap) < 0.0`.
- **`C12` (`H9b` — Unseen-Bigram Prospective NLL vs. `one_hop_adjacency`):** `delta = h5_1hop_nll - h5_live_nll`. Extra gate: none beyond universal `Holm p < 0.01` & `median_delta > 0`.
- **`C13` (`H10` — Unseen-Bigram Prospective NLL vs. Matched-Head Batch 2-Hop `[R, L]` SVD):** `delta = svd_2hop_nll - h5_live_nll` (also logging matched-head 1-hop `W`-SVD as a secondary diagnostic). Extra gate: none beyond universal `Holm p < 0.01` & `median_delta > 0`.
- **`C14` (`H11a` — Unseen-Bigram Prospective NLL vs. Online Markov & Direct Exact-Key Cache):** `delta = min(markov_nll, cache_nll) - h5_live_nll`. Extra gate: none beyond universal `Holm p < 0.01` & `median_delta > 0`.
- **`C15` (`H11b` — Unseen-Bigram Prospective NLL vs. Frozen Manifold & Combined Frozen-Plasticity Ablations):** `delta = min(h5_fman_nll, h5_fbnd_total_nll) - h5_live_nll`, where `h5_fbnd_total` freezes all bond plasticity (`K = 0, A = 0`, scaffold disabled). *(Also logs a scaffold-preserving `freeze_clr_keep_scaffold` diagnostic to separate CLR bond growth from Fiedler scaffolding!)* Extra gate: none beyond universal `Holm p < 0.01` & `median_delta > 0`.
- **`C16` (`H12` — Quiet Offline Geodesic Consolidation vs. Wake-Only):** `delta = h5_nosleep_nll - h5_settling_only_nll`, testing `18` quiet zero-input geodesic settling steps (`replay_weight = 0.0`, ZERO new external tokens!) vs. wake-only (`no_sleep`). Extra gate: `mean(h5_settling_only_gap) > mean(h5_nosleep_gap)`. *(Also runs and logs `h5_full_sleep` with `replay_weight = 0.35` alongside `h5_settling_only` to report transparently whether uniform archive replay adds any incremental gain beyond quiet geodesic settling alone!)*

### Family D (`16` worlds: `984000..984015`) — Universal Geometric Invariants & Reflection Covariance Gate (Mandatory)
All `16/16` worlds (8 proper rotations `det(Q) = +1`, 8 improper reflections `det(Q) = -1`, unbiased Mezzadri QR Haar draws) must pass every tolerance below:
- Layer 2 active anchor inverse (`single_res_h01`): `l2_anchor_err <= 1e-11`.
- Layer 2 directed scar (`probe_steps = 4`, two distinct hypothesis profiles `fwd` vs `rev`): actual cached contrast covariance `l2_scar_contrast_err <= 1e-12`, directed decision margin `l2_scar_margin_err <= 1e-12`, and exact agreement on `selected_hypothesis_id` and `used_probe_indices`.
- Layer 3 Shared-Tangent Betti-Onsager (`7-cue SVO`): `l3_refl_err <= 1e-12`, exact mirror antisymmetry `l3_antisym_err <= 1e-13`.
- Equally funded single-kick control: `sk_refl_err <= 1e-12`, exact query-swap symmetry `sk_sym_err <= 1e-13`.
- `ElasticMultiHistoryOrderOrgan`: `elastic_refl_err <= 1e-12`.
- `H5 BlankSlateCoEvolvingManifold`: pathwise covariance BEFORE tick-0 birth (`h5_prebirth_z_err <= 1e-12`), BETWEEN episode 1 and subsequent new token arrivals (`h5_midstream_z_err <= 1e-12`, `h5_midstream_prob_err <= 1e-12`).
- `0`-bit parent state mutation across all read-only queries and transplants (`zero_mut_l23`, `zero_mut_elastic`, `zero_mut_h5` all `True`).

---

## 3. Provenance, Reproducibility & Execution Rules

1. Pre-run bounded cold-start audit (max 2 rounds: R1 audit -> R2 verification) archived verbatim under `reviews/`.
2. Commit #1 locks all source, tests, preregistration, and driver cleanly on local branch `research/living-zeronn` (NO `git push`).
3. Confirmatory execution runs ONLY from clean Git `HEAD` (`--confirmatory` refuses dirty trees and forbids `--allow-dirty`), writing `receipts/sprint7_v18_confirmatory_receipt.json` and `.sha256` sidecar with zero workstation path leaks.
4. `--verify-receipt` runs identically under `python3` and `python3 -O`, verifying schema, finiteness, clean Git HEAD (confirmatory), `.sha256` sidecar, `pre_run_bundle_sha256` match against bundle files, seed/split/curriculum disjointness, zero path leaks, and exact numerical recomputation of the complete summary, Wilcoxon p-values, and Holm-Bonferroni verdicts from raw per-world rows.
5. Zero post-hoc retuning: all passes, honest nulls, and decay limits are reported transparently on equal footing.
