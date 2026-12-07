# Round-2 cold adversarial audit: `zero_nn_eeg_manifold` v2

I changed no files. This session had no shell, so every check was static: I read the `.md` reports, the `.lean` file and receipt, the `.py` scripts and the raw `.json` receipts, and compared them line by line. I could not compile the Lean file, recompute its SHA-256, or run the scripts or the test suite.

## 1. Verdict: **BLOCK**

**Not every Round-1 P0 is cleared.** Every empirical P0 (the Tang/Kunz leakage, the phantom results, the false comparisons and the D3C "law") has been retracted or re-run cleanly, and almost every number in the v2 reports matches its JSON. Three things still block:

- **Round-1 P0-6 (Lean build evidence) is only partly closed.** The build receipt is a hand-written text file. There is no lakefile, no Mathlib revision, no build command, and the module is not referenced anywhere in `foundation/`.
- **One Round-1 P0 is reopened:** the lock gate (Neon P0-5 #6, Opus M3). It can still be bypassed, and one path does so with a hard-coded metric (§3).
- **New problems in the v2 reports:**
  - D3E partial correlations that contradict the narrative are left out.
  - Lean Theorem 3d is said to "directly match" Exp A, but Exp A actually contradicts the theorem's premise.
  - McNemar p-values are attached to the wrong comparison.
  - Theorem 2b, an upper bound, is described as a necessary condition.

Most of these are a short documentation pass plus small code fixes. After that, **PASS WITH MINOR CAVEATS** looks reachable.

---

## 2. Round-1 P0/P1 closure matrix

| Round-1 item | Status | Evidence |
|---|---|---|
| **Opus P0-1 / Neon P0-1:** firewall 1/33 and Block 5/6 AUROCs had no receipt | **CLOSED** | Re-run with receipts: `results_pilot_f3c…json:494-562` gives 21/33 → 4/33 leaks and per-block AUROC 1.0. The old 1/33 is gone from the reports. Residuals are in §3 (P1-6). |
| **Opus P0-2:** trim tuned on test stories | **CLOSED** | `run_pilot_f4c…py:215-269` calibrates train_pool[0:20] → [20:24]. The JSON (`:14-25`) shows trim 5 winning at 0.0672. |
| **Opus P0-3 / Neon P0-2:** "Zero-LLM beat Qwen" mixed arms | **CLOSED** (new P1 on QA2) | Paired McNemar per arm: 46 vs 46, p = 1.0 (JSON `:204-230`). The discordant counts agree with the hit totals in all 6 arms. |
| **Neon P0-2:** "Lohe beats SVD in all regimes", the mixed-arm row, 99/100 novel, 24% null | **CLOSED** | FINDINGS `:108`, `:31`; JSON `:5-17` gives 98/100 novel. |
| **Neon P0-1:** phantom Goldilocks words | **CLOSED** (new P1 on method) | Now receipted (F4c JSON `:835-1123`); hospital/bedroom are gone. |
| **Opus P0-4 / Neon P0-3:** D3C n = 7 depth confound | **CLOSED (retracted)** | FINDINGS `:15`. The replacement, D3E, has its own problems (§3). |
| **Opus P0-5:** Edge 1 labelled "verified" without receipts | **CLOSED** | Demoted to HYPOTHESIS (FAILURE_EDGES `:13`). The engine now saves `blind_trials` and `u_vec`. |
| **Opus P0-6:** Lean file has no build receipt | **PARTIALLY CLOSED** | The receipt exists and the count is 20/20, but it is self-written: no command, no lakefile or manifest, no compiler-diagnostics section. `verify_receipts…py:25-45` only regex-checks that text file. The file is still outside `foundation/` (grep finds no reference). |
| **Neon P0-4:** F3 used eval cadence and picked arms on eval | **CLOSED**, with residuals | Causal arms, a val grid with all 8 configs, the transductive arms tagged. Residual: the primary *cadence mechanism* was never validated (§3). |
| **Neon P0-4:** F4 centred on test means, wrapped shifts across stories, straddled segments | **CLOSED** | `run_pilot_f4c…py:92-172`; 5,000 within-story draws. |
| **Neon P0-5 #1 / M2:** live calibration labels | **CLOSED** | `muse_engine.py:966-970`; tested (`test…:109-114`). |
| **Neon P0-5 #2 / M3:** DTW leakage into LOPO | **CLOSED** | DTW now runs inside each fold (`:1147-1163`). Deploy-time DTW feeds only the chart. |
| **Neon P0-5 #6 / M3 / M4:** lock gate | **PARTIALLY CLOSED (bypassed)** | The main gate (`:1239-1245`) is correct, but `warm_start_from_canonical` (`:1290-1331`) and carry-over from replay calibration bypass it (§3). |
| **M1:** validated decoder ≠ deployed decoder | **PARTIALLY CLOSED** | Window length now matches. Calibration windows are spaced by `linspace` with no onset trim (`:931-937`); blind windows use a 0.5 s stride and a 0.75 s trim (`:1606-1616`). The task also differs: LOPO validates reading, the blind test scores fixation imagery. "All invoke identical `extract_segment_2s_subwindows`" (FAILURE_EDGES `:16`) is false; calibration never calls it. |
| **M5 / Neon #4:** window length and onset | **CLOSED** | `:1605-1617`. |
| **M6:** `+ z_mu` hub in fallback prototype | **CLOSED** | `:1036-1040`. Untested. |
| **M7 / Neon #5:** stale `R_live` in blind scoring | **CLOSED** | Blind test scores against the frozen `_P_sem` (`:1623`). The test corrupts `R_live` (`test…:145-148`) but never asserts invariance. |
| **M8:** blind results not persisted | **CLOSED**, with data-integrity bugs | `:1900-1949`. See §3, P1-12. |
| **M9:** replay mode chose EEG by the target id | **CLOSED** | `:742-747`, `:1517`. |
| **M10:** secret prediction shown before confirmation | **CLOSED** | Prediction is sealed in the snapshot (`:2056-2058`) and confirmation is idempotent. The UI never sends a commitment or salt (`index.html:417`), so the SHA pre-commitment is never used in practice. |
| **M11 / Neon #3:** rest baseline was dead code | **CLOSED (wired)**, with a model mismatch | `:115-155`, `:862-866`. See the Theorem 1d note in §4. |
| **P1:** swapped null below chance by design | **CLOSED** | Foil-disjoint derangement nulls in F3c and D3E. |
| **P1:** GCV alpha always at the top of its grid | **CLOSED** | Minimum is interior. Caveat: α = 12,115.28 at all four scales (3 → 24 stories) and the GCV curve is not saved, only the argmin and a boolean. |
| **P1:** F3b QA2 confounded by answer position | **CLOSED for CC50K; new P1 for Qwen** | See §3, P1-5. |
| **P1:** D3D "sink confirmed" | **CLOSED (demoted)** | FINDINGS `:33`. |
| **Opus P1:** D3A bug, 36 uncorrected tests, raw-vs-RESID null | **STILL OPEN** | `run_pilot_d3a…py:440` still adds `c1.h_mu` (raw chart) instead of `c1r.h_mu`. D3A Part 2 (Δnbr +0.232) is still headlined as MEASURED (FINDINGS `:31`). |
| **Neon P1-5 (Lean 3b):** vacuous at the measured cliff | **STILL OPEN** | See §4. |
| **Opus Lean (c):** noisy top-k selection theorem | **NOT DELIVERED** | 5b is deterministic and restates its own hypothesis. |
| **Neon Rule 6:** automated traceability gate for report numbers | **NOT DELIVERED** | `verify_receipts…py` never parses the `.md` reports. |

---

## 3. Remaining or new issues

### P0
- **P0-A. The lock gate is bypassed by warm start.**
  - `warm_start_from_canonical` sets `manifold_locked = True` (`muse_engine.py:1326`) with `lopo_8way_total = 0`.
  - It also hard-codes `lopo_2afc = 0.68` (`:1327`), a number nothing computed, and writes it to the UI and to saved sessions.
  - The UI exposes this as a button (`index.html:394`). After a live connection, `start_blind_test` accepts it as LOCKED, with `exploratory_unlocked = False`.
  - This is exactly the Round-1 "lock with 0/0" defect, while FAILURE_EDGES `:17` says it is fixed.
- **P0-B. The Lean receipt cannot be reproduced** (closure detail in §2).
  - There is no lakefile or toolchain pin next to the file, and no record of the `lake env lean …` command.
  - The "0 warnings" claim (FAILURE_EDGES `:9`) is not in the receipt, which contains only `#print axioms` lines.
  - The tier "KERNEL-CHECKED (Companion Module)" is not one of the six tiers in AGENTS.md §4.

### P1: scientific and integrity problems
1. **Selective reporting in D3E Exp C.**
   - FINDINGS `:66` lists four metrics that "add NO predictive power" for DirectQA4 beyond depth.
   - It leaves out the two that were significant: `norm_x` partial ρ = +0.518, p = 0.011, and `logit_lens_top1` partial ρ = +0.474, p = 0.022 (D3E JSON `:1418-1421`, `:1490-1493`).
   - The positive `norm_x` partial says a larger natural norm goes with *better* DirectQA at fixed depth. That runs against the Exp A narrative.
2. **Exp C "N = 24" is effectively two models.**
   - Within each model, `norm_x`, `attn_rem_frac` and `theta_rem` are perfectly collinear with depth, so every within-model partial is 0 (JSON `:583-642`, `:1278-1337`).
   - The headline `theta_rem` partial (+0.499, p = 0.0153) therefore comes only from the difference between Qwen and Llama, while the p-value treats 24 layers as independent.
   - There are 12 partial tests with no correction; 0.0153 does not survive Bonferroni.
3. **Exp A does not isolate the injected norm.**
   - `scale_scope="all_tokens"` (`run_pilot_d3e…py:152-153`, called at `:320`) scales every token, question tokens included. The `patch_only` option exists (`:157`) but is never used.
   - DirectQA falls under *both* shrinking and inflating (Llama L8: 26 / 26 / **78** / 50 / 26%). Shrinking also produces large CoT rescues (Qwen L12 at 0.5×: 88% vs 38%; Llama L8 at 0.25×: 74% vs 26%, p ≈ 1e-6).
   - This looks like a general off-distribution perturbation, not a norm-specific mechanism. There is no matched-magnitude control, such as a norm-preserving perturbation.
   - "Preserving verbatim readout" (FINDINGS `:58`) is false for Qwen: at 4×, readout F1 drops from 100% to 48.6% (JSON `:62-73`).
   - Roughly 56 McNemar tests are uncorrected. Qwen's 4× p = 0.0072 does not survive correction.
4. **Mislabelled statistics in Exp B.**
   - "VerbL0 50% → 94%, McNemar p = 1.1×10⁻⁵" and "22% → 60%, p = 2.0×10⁻⁶" (FINDINGS `:61`) are verb-vs-direct tests *within* the CHAT condition (JSON `:200-204`, `:277-281`).
   - No test of RAW vs CHAT exists.
   - The Llama CHAT arm prints `tok.encode(left, add_special_tokens=True)` on a template that already contains BOS (`:392-409`), so it likely starts with two BOS tokens. Its L24 readouts are all empty strings (JSON `:978-991`). "Llama L=24 remains 0%" is not usable evidence.
5. **The Qwen QA2 comparison is unfair.**
   - Qwen's oracle scores 89% on balanced 2-way but 95% on 4-way (F3c JSON `:468-476`). That points to a strong A/B position bias, which the balanced design turns into lost accuracy.
   - CC50K's QA2 comes from a position-free dot product taken from the 4-way scores. "+14 pp (70% vs 56%)" (FINDINGS `:107`) compares two different procedures, with no paired test.
6. **The firewall is attributed to Theorem 6b without the control that would show it.**
   - Most of the improvement comes from the **balanced prior** (21 → 7 leaks). Switching to train-block scaling only takes 7 → 4, on 21 private trials.
   - The 2×2 design is missing one cell: train-block scaling with an unbalanced prior (`run_pilot_f3c…py:497-499`).
   - "Proving why per-block z-scoring caused the earlier 16/33" is unsupported, because F2b was a different pipeline.
   - 4/33 is still a 12% leak rate, a failed zero-leak gate, and the reports should say so plainly.
7. **The F3c primary arm was not validated as stated.**
   - The val grid decodes at native cadence (`:536`). Online cadence was never run on val.
   - Its constants (`n/(n+5)`, clip [0.55, 1.35], `:591-593`) and `N0 = 300` are hand-set, after F3 had already shown on eval that rate-matching helps.
   - "Pre-registered" has no artifact behind it: no timestamped document or code hash. The key is written into the JSON at runtime.
   - Qwen scores were overwritten by the `--recompute-qwen-only` path (`:784-833`), and the receipt does not record that.
8. **F4c "pre-registration" is nominal.**
   - The same 4 test stories have now been used in F1, F1b, F4, F4b, D3D and F4c. The architecture (k = 140, lags 1-4, 6,000 voxels, `d_proc` 32→48) was developed while looking at them.
   - No untouched hold-out stories exist; UTS01 has many more stories available than the 28 used.
9. **Goldilocks readout curation.**
   - `extra_fillers` (`run_pilot_f4c…py:534-539`) contains exactly the hub words seen in the F4b *test* receipt ("everyone, anything, anyone, nothing, always, doing, what, because").
   - The comment at `:620` ("seg_idx in {0, 1} + top-4 by pred_norm") does not match the code at `:621` (`{1, 5}`), which suggests the selection rule was changed.
   - Of the 8 samples, 1 is a clear topical hit, and the mean-centred readout gets that same hit (JSON `:1073-1080`). No accuracy metric or null is reported; a diversity increase is not evidence of correct readouts.
10. **Claims that do not trace to a receipt,** despite FINDINGS `:3` ("every single metric … verbatim"):
    - RuxyTrace "≤1w 44" (`:97`) is absent from both receipts.
    - "p = 3.3×10⁻⁶" and "p = 9.3×10⁻¹³" (`:66-67`) appear as 0.0 in the JSON.
11. **The lock gate is checked repeatedly with no correction.** `_recompute_paginated_lock` runs after every page (`:992`) and locks the first time p < 0.05, with no alpha spending. The binomial test also treats LOPO folds as independent.
12. **Muse receipt integrity.**
    - `blind_trials_log` is never cleared (`:785-816`), so trials from earlier decoders mix with new ones.
    - `_autosave_id` is fixed once per process (`:388`), and `connect()` clears the raw archive (`:564-567`). Autosaves therefore overwrite earlier sessions' raw EEG while keeping their trial timestamps.
    - Lock state survives `connect()`, so a replay-calibrated lock carries into a live blind test.
    - Same-state rule 1 is not enforced. `start_blind_test` never requires a rest baseline from the current session, and "Load Last Saved Session" reuses an old session's rest whitening, then auto-starts the blind test (`index.html:398`).
    - `eyes_state` is a constant (`:377`), so the receipt field is decorative.

### P2: polish
- **Reporting nits:**
  - "All 6 arms p ≥ 0.63": the minimum is 0.6271.
  - F4c docstring says the grid runs to `1e8`; the code stops at `1e7`.
  - `dtw_refinements` is still cosmetic.
  - FINDINGS uses tier labels that are not in AGENTS.md §4: "MEASURED (Local GPU / Causal Intervention / Audited v2)" and "PRELIMINARY / HONEST NEGATIVE".
- **Legacy and comparison issues:**
  - The F1b negative (z = −0.96) still comes from the pipeline with test-mean centering and cross-story wrapping.
  - Edge 5 compares segment-ID accuracy with LLM QA accuracy from an older pipeline, which are different tasks.
- **Test-suite gaps:** the suite says it "verifies all M1-M11". There are no tests for M1, M6, the warm-start bypass, replay-to-live carry-over, the R_live invariance assertion, or DTW fold isolation. The M11 test uses only a diagonal gain with a loose 0.08 tolerance.

---

## 4. Lean 4 v2 (20 theorems)

As far as I can read, the 20 statements are correct and non-vacuous as mathematics. Five of them have real content:

- **3a / 3b:** a step-by-step chordal-distance bound.
- **4a / 4c:** the exact softmax derivative, and an attention perturbation coupling the sink value and logit. These answer Opus (b) and Neon Theorem B.
- **6a:** an exact Mann-Whitney AUC with ties, invariant under any strictly increasing map.
- **2a / 2b:** a Chebyshev bound for a sum of uncorrelated coordinates.

All 20 are elementary (triangle inequality, Cauchy-Schwarz, Chebyshev).

**How faithfully each family describes its physical failure:**
- **1a** still assumes its conclusion: the hypothesis `hdom` already says the shift dominates. Normalizing to the unit sphere is a positive rescaling and changes nothing.
- **1d** needs `W·A = 1`. The engine uses `W = C_rest^{-1/2}` (`muse_engine.py:137`), which only makes `W·A` orthogonal, so log-SPD features still differ by a rotation. The Berger effect is also a change in source power, not a sensor gain, so this is the wrong mechanism.
- **2b** is an *upper* bound on the probability of a kNN inversion, which is a sufficient condition for kNN to succeed. It cannot explain the F1b failure. "Requiring Δ² = Ω(…)" and "formalized in Theorem 2b" (FINDINGS `:32`) overstate it; it is not a necessary condition.
- **3b** stays vacuous at the measured cliff. With `theta_rem` = 4.62 (Qwen L18) and 6.11 (Llama L12) from D3E JSON `:450` and `:1101`, the 2×budget term is far above 2, the largest possible chordal distance. Neon's finding stands.
- **3d** is contradicted by its own experiment.
  - It assumes the readout F depends only on `unitDir`. Exp A injects no separate perturbation (δ = 0), and `unitDir(λx) = unitDir(x)`, so the theorem predicts **no** change under scaling.
  - Exp A measured 84% → 24%.
  - "Never vacuous and directly matches D3E Exp A" (FAILURE_EDGES `:39`) is false. K_rem is never measured.
- **5a (1)** is plain algebra about square roots. **5b** restates its hypothesis as its conclusion and has no top-k, vocabulary-size or probability content. Opus's requested theorem (c) was not delivered.
- **6b** is a one-line `linarith`, though its direction matches the per-block leak pattern (all leaks in Block 5). It models mean-centering only, not division by the standard deviation.

**Does the receipt close P0-6?** Not cleanly. The SHA, EXIT_CODE and 20/20 axiom check only show that the file matches a self-written text file. "PROVEN (Lean 4)" should wait until the module builds in a tracked lake project, or in foundation CI, with a captured log.

## 5. `muse_engine.py` v2

The M2, M5–M10 and Neon #1–#5 defects are fixed in the main code path, and the blind-trial path is now honest: a frozen decoder, sealed secret predictions, and saved per-trial receipts.

Live-evaluation defects that remain:
1. **The lock can be bypassed** through warm start (with a fake 0.68 metric) and through replay-to-live carry-over (P0-A).
2. **The lock check repeats after every page** with no correction (P1-11).
3. **The decoder is validated on a different task:** LOPO validates reading pages, while the blind test scores fixation imagery (M1, partly closed).
4. **The same-state rule is not enforced,** and a decoder loaded from an old session reuses that session's rest whitening.
5. **Receipts can be corrupted:** the trial log is never reset, autosaves overwrite across sessions, and the eyes-state field is a constant (P1-12).
6. **SHA pre-commitment is never used** by the UI.

These are all small fixes. The most important is removing the forced lock in warm start: tag that path `exploratory_unlocked` or refuse blind scoring from it.
