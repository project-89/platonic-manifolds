<!-- Archived verbatim Cold Adversarial Audit R2 (Codex GPT-6.3 Astra, reasoningEffort=high) -->
<!-- Date: 2026-12-14 | Target: Pilot K10c Code Remediation & Phase 4 Muse Studio at platonic-manifolds@0a790f3 -->

# R2 verification: Pilot K10c & Phase 4 Muse Studio at `platonic-manifolds@0a790f3`

## Story Emerging from the Data

The most important improvement is real. Studio’s original Gaussian-noise calibration counterexample fell from an apparent AUC of **0.9048 to 0.6250**, and the original white-noise lock seeds no longer triggered sentence-start crystallization. However, the multi-sitting permutation test still changes estimators, and genuine replay diagnostics can become apparent live evidence after reconnecting. K10c now uses the correct entropy-relative mathematical bound, but its partially gated Wave 14A telemetry still evaluates different generated trajectories from those selected for reporting. Both systems warrant further correction before scientific sign-off.

**Evidence tier — PRELIMINARY / EXPLORATORY**

## R2 verdicts

| Subsystem | Verdict | Remaining findings |
|---|---|---:|
| Pilot K10c Code Remediation | **REVISE** | **0 P0 · 5 P1 · 2 P2** |
| Phase 4 Muse Studio | **HOLD** | **2 P0 · 8 P1 · 2 P2** |

Audited commit `0a790f30bdcc966d33eb21351556de6fed883c6f`. All seven supplied Studio tests passed with persistence redirected outside the repository.

## 1. Pilot K10c fix verification

References below point to `experiments/zero_nn_eeg_manifold/run_pilot_k10c_larger_verbalizer_swap.py`, `experiments/zero_nn_eeg_manifold/qwen25_numpy_adapter.py`, and `papers/09_zero_nn_closed_loop_eeg_language_diffusion/MANUSCRIPT.md`.

| R1 item | R2 status | Exact evidence |
|---|---|---|
| K1 — Edge 23d denominator | **PARTIAL · P2** | Driver 512–579 and adapter 893–951 correctly separate entropy-relative ceilings from empirical severed ratios. Independent solver checks recovered CE − KL − H within `2.22e-16`. Full aligned per-slot sufficient statistics are still absent from the emitted receipt. The original mathematical P0 is resolved. |
| K2 — Selected-output perplexity | **PARTIAL · P1** | Driver 510–553 reruns Wave 14A on compressed locked/unlocked subsets. Its starter depends on local batch index. Reconstructed real margin pools show changed starter pairs for **22/24 baseline** and **18/24 k0** segments. The common final-text scorer is a genuine improvement. |
| K3 — Causal EEG and privileged targets | **PARTIAL · P1** | Driver 245–279 still preprocesses entire recordings before splitting. Lines 310–345 still condition diffusion on `U_star` and use class-conditioned margin sampling. Lines 1028–1034 correctly disclose the hybrid simulation, but the gallery generator retains causal language. |
| K4 — Trajectory parity | **PARTIAL · P1** | Driver 368–410 records lock-vector digests without comparing against independently established references. Tick-five vectors are omitted. Two deterministic direction probes passed every parity assertion while k4 mean cosine changed from **0.9715 to 0.9544**. Driver 700 and manuscript 260 still claim historical bit identity. |
| K5 — Paired inference | **PARTIAL · P1** | Driver 130–144, 580–584 and 621–638 now retain rounded segment excesses, story means and the four-story minimum attainable p-value. No actual cluster-level sensitivity test is calculated. The original segment-level inference remains exploratory. |
| K6 — Attractor interpretation | **PARTIAL · P1** | Driver 93–99 and 126–128 implement a condition-independent keyword count. Outcome-specific adapter descriptions were removed. The gallery still preserves only selected examples, starter coverage is unchanged, and manuscript 276 attributes the phenomenon to pretraining without an identifying control. |
| K7 — Decoding parity | **PARTIAL · P2** | Adapter 542–559 and 615–619 correctly align English target tokens. An independent deterministic scoring fixture returned three identical target scores in both conditions. Driver 700 still claims identical BOS histories and markup handling despite adapter differences. |

### Important K10c implementation defect

The Wave 14A subset rerun introduces a new execution-level mismatch within K2.

`run_pilot_k7_fiber_gauge_fluent_brain_voice.py` line 876 selects starters using `(seed_base + 7b + 3s) mod 8`. Compacting a subset changes `b`. Consequently, telemetry can describe different sentences from the selected `recs_g` records.

The correction is to retain winning-path sufficient statistics from the original full-batch generation and aggregate those directly by the existing lock mask. The fully locked k4 arm escapes this particular mismatch.

## 2. Phase 4 Muse Studio fix verification

References below point to `muse_studio/phase4_diffusion_engine.py`, `muse_studio/static/index.html`, and `muse_studio/test_phase4_diffusion_studio.py`.

| R1 item | R2 status | Exact evidence |
|---|---|---|
| M1 — Calibration leakage | **PARTIAL · P1** | Engine 240–275 correctly excludes the held-out beat from its training center and refits the deployed projector. Single-sitting AUC reproduced at `0.6250`. Multi-sitting evaluation centers separately, boot fits a globally centered last-five pool, and immediate calibration fits only the latest sitting, lines 1622–1655 and 1712–1714. LOSO also centers using the complete held-out sitting. |
| M2 — Permutation null | **PARTIAL · P0** | Engine 269–313 uses GCV for the observed statistic but switches permutations to fixed `λ=60` when `n_tot > 30`. On two Gaussian sittings, production returned `p=0.0891`; identical permutations with the observed estimator returned `p=0.0792`. The advertised full-pipeline null remains invalid for pooled sittings. |
| M3 — Noise false locks | **PARTIAL · P1** | Stabilization and single-EMA centering materially improve performance. Independent sentence-start testing produced `0/100` white and `0/100` pink locks. At the three-word prefix, pink seed 90 locked **“clearly”** at tick 10, `K=2.223`. No preregistered prefix/contact-stratified ceiling has been established. |
| M4 — Freshness and contact | **PARTIAL · P0** | Frozen seed 7701 and flat TP9 were correctly rejected. However, engine 1321–1334 accepts repeatedly timestamped chunks without checking source monotonicity. Repeated timestamp ranges advanced EMA to eight observations and four eligible ticks. Lines 1454–1468 also accept arbitrary four-channel EEG without validating channel order. |
| M5 — Replay isolation | **PARTIAL · P1** | Demo story calibration produced a separate file, zero live sittings, and no boot-time alignment. However, reconnecting after real replay retained all **31 probe trials**, changing their classification from demo to live `ABOVE_THRESHOLD` at accuracy `0.8065`. Binary aggregation still pools protocols and bootstraps individual windows, lines 1081–1174. |
| M6 — Probe synchronization | **PARTIAL · P1** | Engine 1845–1862 assigns internal IDs and sample markers. After stabilization, 100 fresh samples produced no score, but 487 produced one without any connected rendering client. The UI adds a 120 ms display delay at HTML 960–966 and provides no presentation acknowledgment. |
| M7 — Edge 23 conservation | **PARTIAL · P2** | Zero coupling produced identical selections under opposite directions across all ten Fast Manifold slots. The actual K7 solver preserved frozen sentence-start support and closed tokens, with zero measured marginal error in independent fixtures. The renderer still checks only skeleton and marginal diagnostics, omitting a final KL-budget check. Real-weight rendering remains unverified. |
| M8 — Asynchronous commits | **PARTIAL · P1** | Pause/reset correctly invalidated a genuine replay locking tick. Manual Enter during the identical barrier produced two consecutive **“Water”** commits, the second at zero ticks and `K=0.50`. Engine 1923–1927 and 1954–2006 do not invalidate the outstanding word generation. |
| M9 — Adapter preflight | **PARTIAL · P1** | All missing external adapters were correctly unavailable locally. The loading transaction and effective-adapter logging are improved. Engine 752–767 still advertises Qwen based on its weights and GPT-2 tokenizer alone, while adapter 83–105 also requires Qwen configuration and tokenizer in one snapshot. A partial-cache fixture reproduced erroneous availability. |
| M10 — Undo | **PARTIAL · P1** | Ordinary words, isolated punctuation, completed sentences, grammar slots, and semantic vectors round-tripped correctly. Engine 1906–1921 leaves the persisted write log unchanged and resets evidence. Independent undo left an empty in-memory prefix while the saved record still contained `Warm`. |
| M11 — Semantic identification | **PARTIAL · P1** | The engine now correctly identifies thematic poles as designed coordinates. Generative loading at 780–785 retains unweighted vocabulary-centered coordinates, differing from the fitted Wiener-weighted representation. Held-out semantic identification remains unverified. |
| M12 — Notch and constants | **CLOSED** | Independent amplitude ratios reproduced `0.9683408` at 44 Hz and approximately `0.9999195` at 120 Hz with 250 Hz sampling. Engine 337–353 documents the guard accurately. HTML 687 and 1060 match current initialization and runtime thresholds. |
| M13 — Regression coverage | **PARTIAL · P2** | All seven tests passed. The expanded suite covers the original principal examples but misses multi-sitting estimator substitution, source switching, manual-lock races, persisted undo and later-prefix noise. Only test 5 redirects sessions internally. |

## 3. Independent dynamic receipts

### Gaussian calibration

Production feature extraction used 24 independent `1024 × 4` Gaussian windows, seed 401, standard deviation 22, sampled at 256 Hz.

| Evaluation | LOO AUC | Null mean | Monte Carlo p |
|---|---:|---:|---:|
| Original target order, 200 permutations | 0.6250 | 0.5070 | 0.0945 |
| Seed-1 permuted targets, 200 permutations | 0.5238 | 0.5062 | 0.4328 |
| Two sittings, production estimator switch | 0.6042 | 0.5158 | 0.0891 |
| Two sittings, consistent GCV refitting | 0.6042 | 0.5173 | 0.0792 |

The independent permutation seed was `89404`. The supplied suite’s separate 100-permutation seed-401 test reproduced its reported `p=0.069`.

### Full-pipeline false locks

Independent engine RNG 123, noise seeds 0–99, four stabilization ticks followed by 16 eligible ticks, fresh 512-sample increments, and production extraction, EMA and CLR execution.

| Input | Sentence start | Three-word prefix |
|---|---:|---:|
| White noise, SD 22 | 0/100 | 0/100 |
| Pink noise, SD 22, 0.25 Hz floor | 0/100 | **1/100** |
| White noise plus slow drift | 0/12 | — |
| White-to-pink reseat proxy | 0/12 | — |

The later-prefix failure was independently reproduced through three actual manual commits, yielding `Silver water drifts`, followed by an automatic noise-driven `clearly`.

Zero failures in 100 episodes gives a one-sided 95% binomial upper bound of approximately **2.95%**. These results establish substantial improvement but cannot establish a 0.5% ceiling.

## 4. Genuinely new reachable defects

The following were reproduced during R2 and are included in the verdict counts above.

1. **K2 — Subset reindexing changes generated starters.** Preserve sufficient statistics from the original full batch.
2. **M2 — Pooled permutations change estimators.** Use the identical GCV projector in every observed and permuted fold.
3. **M5 — Replay evidence survives a source transition.** Reset or partition write history, probe totals, and diagnostics whenever acquisition provenance changes.
4. **M8 — Manual lock races the asynchronous renderer.** Increment a word generation counter on every commit and validate it immediately before publishing.
5. **M10 — Undo leaves contradictory persisted history.** Restore the corresponding log boundary and persist the corrected state.

## Audit provenance and limitations

- The frozen K10c receipt (`experiments/zero_nn_eeg_manifold/results_pilot_k10c_larger_verbalizer_swap.json`) remains unchanged. SHA-256 `faa5b3fae58c5958f9a57cd2146e686862c7af4337be1a05e66db88e360ca702`.
- Python compilation and embedded JavaScript syntax checks passed.
- K10c verification used static inspection, isolated executable mathematical functions and reconstructed real EEG margin pools. No new full-weight K10c benchmark was executed. The local environment also lacks `pyarrow`.
- No physical Muse hardware was exercised. Reconnect verification used the production connection transition with a simulated live acquisition worker.
- No repository files were created, edited or deleted. The pre-existing unrelated untracked atlas remained untouched.

**Final recommendation:** Retain the corrected Edge 23d interpretation and the improved Studio stabilization. Hold claims of fully remediated calibration, synchronized involuntary response, and validated live semantic control until the reachable defects above are corrected. The new findings concern core execution and statistical logic, satisfying the bounded-review exception for a narrowly scoped final verification.
