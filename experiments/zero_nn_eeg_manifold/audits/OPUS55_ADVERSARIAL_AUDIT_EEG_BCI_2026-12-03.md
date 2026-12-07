Two of three audit streams are done. The F2/F4 (Tang & Kunz) receipt check is still running in the background. When it finishes I'll merge it in and give the full verdict.

So far the receipts confirm that the circular-shift p = 0.00179 (= 1/560) is just the permutation floor, not an exact value. That holds for every Tang row.

# Cold adversarial audit: Zero-NN BCI, oscillator anatomy and Lean failure-edge theorems (2026-12-03)

I made no edits; the audit is read-only. I checked F3/F3b, the Muse engine and the Lean file myself. Two read-only sub-agents checked the D3 and F2/F4 receipts, and I re-checked their most important claims against the source. I could not compile the Lean file because this session has no shell.

## 1. Verdict: **BLOCK**

Most table numbers copy their JSON correctly. The problems are in how they are labelled and compared: several headline claims are wrong or leaky, and are presented as stronger than the evidence.

---

## 2. P0 blockers (fix before citing or promoting)

**P0-1. The Kunz firewall "strict train-only" result is misreported.**
- `results_pilot_f2b_kunz_domain_centered.json:31-35` says `strict_oof_firewall` = **16/33 private leaks and 47/47 unlocked**. With every trial unlocked, the train-only gate gives no privacy protection.
- The reported "1/33 leaks, 20/47 unlocked" comes from unrelated F2 entries (`delay_plus_go__…sym_zero_thr_leaks` = 1 and `delay_plus_go__zero_nn_c12_barrier` oracle = 20).
- The "0/33 leaks" number uses a threshold set on pooled test labels (`run_pilot_f2…py:607`, `priv_max = max(sc[y_fw==0])`). F2's own "strict OOF threshold" is dead code (`:613-615`, `if False`).
- Edge 6 calls 16/33 a "static raw threshold" and calls 1/33 "zero-prior balanced". Both labels are wrong.
- "Block 6 = 1.0000 / Block 5 = 0.9925" and "19/40 → 28/40" appear in no receipt.

**P0-2. The Tang `trim_start_tr = 5` was tuned on the test stories.**
- `run_pilot_f1…py:283` calibrates on `STORIES[:3]`, which are `sweetaspie`, `againstthewind` and `myfathershands` (`:53`).
- Those are three of the four held-out test stories in F1b, F4 and F4b. F4 (`:98`), F4b (`:54`) and F1b (`:161`) then hard-code `trim_tr = 5`.
- The margin was narrow (0.0144 vs 0.0099 for trim=15). Report §3A says "train-only, zero leakage", which is false.

**P0-3. The "Zero-LLM parity on the exact same decoded sentences" claim is false.**
- It compares the 53/100 CC score from the `plus_bag_native` arm with the 51/100 Qwen score from the `plus_bag_rate_matched` arm.
- Paired by arm (CC vs Qwen L0): native 47 vs 46; plus_bag_native **53 vs 45**; rate_matched **46 vs 50**; plus_bag_rate_matched **50 vs 51**. Qwen ties or wins on two of the four arms.
- The "85–88% of RuxyTrace" figure is the best of 4 arms, chosen on the eval set.
- `primary_arm = min(WER)` is also chosen on eval (`run_pilot_f3…py:773`).

**P0-4. The D3C "zero-free-parameter three-regime law" is a depth correlation.**
- It is a Spearman correlation over n = 7 layers (`run_pilot_d3c…py:287`).
- `theta_rem` and `attn_rem` are tail sums of non-negative terms (`:188-189`), so they fall strictly with L by construction. `norm_x`, `attn_rem_frac` and `theta_rem` all give the same |ρ| (0.982 for Qwen, 0.991 for Llama), so the result is just ρ(−L, accuracy).
- Llama's r = 0.991 is against `readout_f1`. Against direct QA it is **0.757 (p = 0.049)**.
- The "~33%" threshold is not in the code; the coded cutoff is 0.45 (`:198`). The regime boundaries were drawn by hand.
- Several regime statements contradict the receipts:
  - Llama readout at L8 = 0.86, not 100%.
  - Readout collapses before grounding onset: Qwen L18 = 0.24, Llama L16 = 0.08.
  - Llama's verbalized rescue at L4 (+50 pp) falls in Regime I, not "only Regime II".
  - Qwen KickAttn at L22–24 = 0.18–0.21, not < 0.10.
  - Llama AttnRem at L10–12 = 0.33–0.40, outside [16%, 33%].
- The tag `PROVEN (Lean 4) structural analogs` should come off this row.

**P0-5. Edge 1 (the live Muse failure) has no receipt and is labelled "verified".**
- `save_session` (`muse_engine.py:1500-1553`) never saves `blind_state`, the per-trial `probs`, or `u_vec`. `u_vec` is dropped from snapshots (`:1652`), and history is capped at 12 entries (`:1365`).
- So the "Three Verified Physical Root Causes" were never tested; the u vectors that would test the Berger-shift theory were thrown away.
- The narrative is internally inconsistent: three trials (6–8) list four C_12 values.
- A single fixed shift δ cannot explain the FIRE → CITY switch, because guided 4-choice options are the fixed top-4 by `lock_pct` (`:1258,1267`). So δ changed, the option set changed, or something else (see M6/M7 below) caused it.

**P0-6. The Lean edge file has no build receipt.**
- `lean_edges/` has no lakefile or log, sits outside `foundation/`'s CI and registry, and is not listed in `AXIOM_ALLOWLIST` checks.
- The header says "Seven Kernel-Checked … Theorems"; the file has 15, and `pythagorean_signal_nuisance_dist_sq` is missing from the `#print axioms` list.
- Under AGENTS.md §4 it cannot be called `PROVEN (Lean 4)` until it compiles in a tracked project with an axiom report.

---

## 3. P1 major scientific and formal gaps

### Statistics and nulls
- **The swapped null is below chance by design** (F2 `:225`, F3b `:82`, D3A `:315`, D3B). The swapped donor is trial `(i+N/2)%N`, which is exactly the trial whose gist is foil #1. That explains 14–19/100 and swapped QA2 of 23–31%. Use a random derangement that excludes the foil donors, and compare against 25%.
- **Every pooled Tang p-value sits at the permutation floor.** There are 559 shifts, so every pooled p is exactly 1/560 = 0.0017857, and per-story p's sit at their own floors (~1/114 to 1/134). These p's cannot tell methods apart. Pooled shifts also wrap across story boundaries.
- **The F1/F1b pooled ccos and z use test-pool centering**: F1b `:291` calls without `y_mu_train`, which falls into F1 `:198-199`. Segment identification centers with test-story means (F1 `:234-235`, F4 `:71-72`). F4/F4b TR-level ccos uses train-mean centering and is fine.
- **The GCV alpha always lands on the top of its grid** (F4: 15000 at all scales; F4b: 600000). "Tuned" really means "maximum shrinkage offered".
- **ccos is not an effect size here.** The 3-story ridge has ccos 0.0042 but z 10.89, and ccos and z rank the methods differently.
- **Kunz is best-of-15 arms on the same 100 sentences.**
  - 49/100 survives Bonferroni; the Lohe result (35/100, p 0.0164) does not.
  - "Beats SVD across all 3 regimes" is false: imagined_only gives Lohe 28 vs SVD 38.
  - The 0.8417 AUROC is from F2, not the modality-centered F2b (which gives 0.8134).
  - Top-|S| recall uses the **true sentence length** (F2 `:409-411`) and reports no chance baseline.
- **D3A EEG p-values** use a Wilcoxon test against a single shuffled donor per word, with 36 tests and no correction. The null arm uses the raw pipeline while the test arm uses RESID.
  - The k-means option text is built on all 203 words, so test words can appear in their own options.
  - Bug: `d3a:440` adds `c1.h_mu` from the raw chart to the residual chart.
  - The L ≤ 12 QA is a text-reading ceiling, because the patch includes position 0 and the text embeddings.
  - The swapped null runs only at L12, and there is no McNemar test on the 34 → 56 / 26 → 62 rescues.
- **D3D is not an A/B test.**
  - There is no `BROKEN_POS0` arm; the comparison is against the D3B receipt.
  - At least five things change at once: chart frame, anchors, question text, a "thing" frame, and the layer pair.
  - The shuffled-null margin moves from −0.076 to +0.136, so part of the gain is prompt bias.
  - `INFRAME_ORACLE_K5` at 19/58 has **p = 0.114** (not significant), and the brain arms equal their nulls.
- **D3B's 43/100** uses F2b "v2", rebuilt after the eval results were seen, with hand-set constants (0.85 weight, ridge 250, σ 0.85).
- **F3b's QA2 is confounded by answer position.** foil0 always sits at option A, or at B when the true answer is A. That explains why Qwen QA2 is only QA4 + 3–6 pp.

### Transductive steps in F3
- `cadence_ratio` uses `med_ev_img`, the median duration of the eval trials (`:725`). Duration correlates +0.916 with word count, so this is test-set information.
- The rate-matched arms were never run on the validation split.
- `load_kunz_trials` z-scores each block with the whole block's mean and std (F2 `:87-92`). Its docstring says "causal", but it is not.
- The validation results "13/40, 25/40, F1 0.691" are not in the receipt (only `val_wer` is).

### Comparison with RuxyTrace is not like-for-like
- Model and scoring differ: Qwen2.5-7B with `<think>` CoT generation vs Qwen3-4B-4bit single-pass A–D logprobs (no CoT). The closest Ruxy comparator is NoCoT 25/100, and even that used a different representation.
- Our decoder is closed to the 50-word lattice while Ruxy generates open text. That cuts both ways for exact match, and the Ruxy "decoded" strings are LLM paraphrases.
- The firewall comparison sets one within-session block (LOBO with an oracle threshold) against Ruxy's three-session transfer.
- The Ruxy numbers are hard-coded, and `is5_core.py` is not in the repo, so "exact same foils" cannot be checked.
- Gists are matched to trials by index with no assertion.

### Tang report claims not backed by receipts
- "78.7% 2-way / 36.3% 10-way" mixes F4 ridge with F4b fullvox.
- The Goldilocks concept examples appear in no script or JSON; F4/F4b never call `GoldilocksWhitener`.
- The qualitative segments were picked by ccos against the true target, and the actual readouts are filler ("just, things, everything").
- F1 (8-story) and F4 (7-story) differ in centering, folds, voxel count, k_svd and alpha, so they cannot be compared.
- Edge 5 quotes 78.7 / 55.8 / z 14.01 as the D3 comparator, but those are F4 24-story numbers and conflict with the 71.5 / 48.8 / z 9.31 used elsewhere.

### Muse engine bugs the forensic report missed
| # | Location | Defect |
|---|---|---|
| M1 | `:943-983` vs `:1326-1335` | **LOPO validates a different decoder from the one deployed.** LOPO uses whole-page features, page labels, a per-fold whitener and mean prototypes. The blind test uses 2 s windows, clause-derived labels, reliability weights, a global whitener and `P_sem @ R_live`. The lock certifies nothing about the classifier that ran. |
| M2 | `:818` vs `:1207` | Live prototypes are labelled `argmax(sector_centroids @ clause_vec)`, not by page sector. The reload path uses the page sector. The two paths train different models. |
| M3 | `:1063`, `:894-911` | The lock condition ORs three tests (8-way p < .10, perm p < .10, 2-AFC ≥ .60), so it can lock with `lopo_8way_total = 0`. The 2-AFC uses targets refined by DTW with a Procrustes chart (`ch0`) fit on **all pages, including the held-out page**, which is leakage. |
| M4 | `:1285` | `start_blind_test` does not require `manifold_locked`. |
| M5 | `:1318-1326` | Calibration uses 2 s windows but the blind test uses the whole ≥ 6 s focus window. Log-SPD bias depends on window length. The window also starts at the Space press, so it includes the eye-closing transient. |
| M6 | `:932-937` | The fallback prototype for an unseen sector adds `z_mu` (the mean of whitened EEG), making it a "hub" aligned with any common offset. This is a candidate cause of the collapse. |
| M7 | `:1333`, `:1459-1471` | The self-labelled CLR rotation `R_live` (a positive-feedback loop) carries over into blind scoring and is reset only on recalibration. |
| M8 | `:1500-1553` | Blind results are never saved (see P0-5). |
| M9 | `:600, 607-608` | **In replay mode, the streamed EEG is chosen by the blind target id**, so any replay-mode blind test is rigged. Scoring must be hard-blocked in replay. |
| M10 | `:1374` | Secret mode shows the prediction before the user confirms their choice, which invites reporting bias. A pre-commitment is needed. |
| M11 | `:716-727` | The rest baseline is eyes-open, never subtracted, and used only for IAF and channel choice. |

### Lean: how much each theorem actually captures
| Theorem | Assessment |
|---|---|
| 1a `berger_offset_mode_collapse` | Correct but circular: it *assumes* the shift dominates (with a 2R factor where R would do). It does not model the switch to a different collapsed class, normalization, or a measured δ. |
| 1b `recentering_…` | Trivial, since (x+δ)−δ = x. The real rest mean μ ≠ δ, so it needs the bound \|Δmargin\| ≤ ‖δ−μ‖·‖p₁−p₂‖. |
| 2 `spatial_rank_…` | Correct rank-nullity, but it says nothing about whether semantic variance lies in the kernel. |
| 3a/3b kick budget | 3a is a true geometric lemma. 3b only proves `≠ target` (a single point). It needs a margin version: dist(u_{L+m}, target) ≥ d − budget. The budget and target separation were never measured, and the theorem cannot tell itself apart from "fewer layers remain". |
| 3c | Trivial division inequality that assumes the same ‖w‖ at layer 0 and layer L. |
| 4a–c kNN | No dimension or randomness appears, so there is no concentration of measure. 4c assumes an oracle projector with Pη = 0. |
| 5a/5b | `add_lt_add_iff_right`. Class-prior shift is not a score shift, and pooled AUROC across blocks with different offsets is *not* invariant. |
| 6a/6b | The model is wrong: the real failure was **top-3 selection**, which always keeps 3 words, not a dead-zone threshold. The prose claim "z scales as √K" is not proven, and there is no noise term. |
| 7a/7b | 7a is ratio cancellation. 7b proves only ≤ Z/e^{s₀}, which is vacuous when Z ≥ e^{s₀} (exactly the "destroyed sink" case). The docstring's "strictly decreases" is unproven. Neither models the real intervention, which overwrote keys and values at positions 0..K−1 across all layers. |

### Weaknesses in the 6-rule protocol
- **No power analysis.** A 4-choice blind test needs roughly **n ≥ 32–40** trials to detect 45% vs 25% (α = .05, power .8); 6–8 trials can show nothing.
- **Missing rule: the decoder that is validated must be the decoder that is deployed** (M1).
- **Missing rule: raw per-trial receipts** (features, probs, timestamps, code hash) for every live session.
- **Missing rule: block scoring in replay or demo mode.**
- **Rule 1:** rest recentering needs a held-out check under the same state; theorem 1b assumes μ = δ.
- **Rule 2:** nothing enforces it. It needs a timestamped prereg file and code hash, a single declared primary arm, and multiplicity correction for the rest.
- **Rule 3:**
  - Report the permutation p-floor and the number of shifts.
  - Shift within each story, not across boundaries.
  - Replace the swapped null with a random-derangement null.
  - Abort automatically on low prediction entropy.
- **Rule 4:** add oracle-length metrics, the test-label thresholds, and test-set hyperparameter choices (trim, cadence) to the ban list.
- **Rule 6:** LLM review does not replace an independent rerun from a clean checkout. Add reproducibility reruns and human review of the statistics.
- **Comparator fairness:** require like-for-like rules (model, scoring method, vocabulary closure, session transfer) before any head-to-head table.

---

## 4. P2 minor issues
- F3 docstring says σ ∈ {2, 5, 11}; the code uses 2.5 and 7.0. F4b docstring says 6,000 voxels; the code uses 8,000. The F2b comment says 0.75; the code uses 0.85.
- "r" is Spearman, not Pearson. The Llama L4 "single-block shock" spans two blocks (PR[3] = 11.55).
- Omitted or misstated:
  - Llama swapped null of 24% is left out.
  - The Tang brain-arm range starts at 17.2%, not 19%.
  - "ORACLE 40–41%" quotes only the best cells.
  - The shuffled-verbalized arm at L6 (29.4%) beats EEG.
- The Hop-2 "peak at L12" holds only among 6 layers; D3C puts the Qwen peak at L32.
- The Gate-2 percentages come from external receipts.
- Edge 1 says "C_12 → 0.98", but trials 1–5 had C_12 of 0.53–0.88.
- The brief says 14 theorems; the file has 15.
- The D3D docstring describes a Muse test that is not implemented.
- Llama runs without BOS (`add_special_tokens=False`).

---

## 5. Verified vs demoted claims

| Claim | Status | Correct tier / scope |
|---|---|---|
| F3/F3b arm-level numbers (exact, ≤1 word, WER, F1, QA, margins, oracle 95) | ✅ match receipts | MEASURED; best-of-4 on eval, transductive cadence ratio |
| 7 of the 10 exact matches missed by Ruxy | ✅ verified in OOF | MEASURED (compared against Ruxy's CoT paraphrase) |
| "Zero-LLM parity, same sentences" (53 vs 51) | ❌ false (mixes arms) | Demote: mixed; within-arm differences are ±8 |
| F4/F4b scaling table (all 8 rows, per-story peaks) | ✅ match | MEASURED, but trim tuned on test stories, p at floor, segment-ID centering transductive, best-of-many configs |
| "Train-only trim, zero leakage" | ❌ | Retract |
| Goldilocks concept readouts | ❌ no receipt | Remove or EXPLORATORY |
| Kunz 49/100 (p 2e-7) | ✅ | MEASURED (best of 15; survives Bonferroni) |
| Lohe 35/100 "beats SVD in all regimes" | ❌ | 1 of 3 regimes; not significant after correction |
| Firewall AUROC 0.9942 | ✅ | MEASURED (within-session LOBO, best of 4 configs) |
| Firewall strict 1/33 leaks, 20/47 unlocked | ❌ | Receipt: **16/33 leaks, 47/47 unlocked** (gate fails) |
| D3A Qwen/Llama direct and verbalized QA, EEG Δnbr | ✅ numbers | MEASURED; no rescue test or null at same layer; uncorrected 36 tests |
| D3C "zero-free-parameter injection law" | ❌ | Demote to HYPOTHESIS: depth confound, hand-set thresholds |
| D3B 43/100 | ✅ number | PRELIMINARY: built after eval seen; null below chance by design |
| D3D sink rescue | ✅ number; ❌ "confirmed" | PRELIMINARY: p = 0.114, at least 5 confounds |
| Edge 1 root causes "verified" | ❌ | HYPOTHESIS: no receipt |
| Lean edge theorems "kernel-checked" | ⚠️ unverified | Not PROVEN until built with an axiom report; most are algebraic identities |

---

## 6. Top 3 next steps

1. **Separate the anatomy "law" from depth.** Hold L fixed and change the remaining kick budget:
   - rescale the residual norm at the injection layer (a direct test of theorem 3c);
   - repeat or skip blocks after the injection point;
   - compare models whose norm-growth profiles differ at matched relative depth.
   
   Pre-register one threshold, report partial ρ controlling for L, and add a swapped null plus McNemar at every layer.
2. **Re-run the clean benchmarks once each, with pre-registration:**
   - **Tang:** choose trim on non-test stories; center on train means everywhere; shift within each story with ≥ 1000 shifts or report the floor; widen the GCV grid; one primary method.
   - **Kunz:** a random-derangement null; normalize cadence per trial without labels or the eval median; one declared primary arm; firewall thresholds from training data only, tested across sessions.
   - **Muse:** fix M1–M10, persist all per-trial data, run ≥ 40 blind trials with calibration and test in the same eyes state, and pre-commit in secret mode.
3. **Write Lean theorems that bound the real failures:**
   - **(a) kNN concentration:** with Gaussian nuisance η ~ N(0, σ²I_d), the kNN order is kept with high probability iff ‖Δs‖² ≳ σ²√(d·log n). This is the actual high-dimensional limit for Edge 2.
   - **(b) Approximate recentering and softmax sink:** the bound \|Δmargin\| ≤ ‖δ−μ‖·‖Δp‖, plus the exact sink derivative ∂m/∂s₀ = −m(1−m), giving a monotonicity statement that replaces 7b.
   - **(c) Noisy top-k selection:** correct-selection probability for top-k under SNR ρ, compared with the √K growth of z for continuous accumulation. This replaces the dead-zone model and proves the √K claim made in the prose.
