# Cold Adversarial Scientific & Code Referee Report — Pilot K7 (`wt-platonic-bci-k6`)

**Date:** 2026-12-09 / 2026-12-10 UTC  
**Worktree / Branch:** `wt-platonic-bci-k6` (`exp/bci-k6-wave14a-asymmetric-bridge`)  
**Audited Files:**
- `experiments/zero_nn_eeg_manifold/run_pilot_k7_fiber_gauge_fluent_brain_voice.py`
- `experiments/zero_nn_eeg_manifold/results_pilot_k7_fiber_gauge_fluent_brain_voice.json`
- `experiments/zero_nn_eeg_manifold/PILOT_K7_FLUENT_SPEECH_GALLERY.md`
- Cross-checked against `Foundation/Rung0_Substrate/ZeroNNFiberGaugeFluencyLaws.lean` (R2 `APPROVED`, `6c63658f8`) and Pilot K6 (`af946de`).

---

## Round 1 — Initial Cold Audit Report

**Verdict:** `APPROVED WITH MINOR REVISIONS` (`0` P0 · `4` P1 · `4` P2)

### Round 1 Verification Summary
- **Leakage / Zero-NN / Zero-`MKN-4` / Zero-Prompt / Zero-Path-Leak Audit:** `PASS` (`train24` strict separation, `CAL_STORIES`-only zero-label Dual-Gram sync for `UTS02`/`UTS03`, `0` NN imports, `0` `MKN-4` in generator, `0` host path/username leaks, `0` diffs on `k6_baseline_global_tilt_b3p2` vs Pilot K6, `16/16` gallery cosine parity `max_err = 0.0`).
- **Exact Lean `Edge 23a–23d` Fidelity:** `PASS` (`max_marg_err <= 6.661e-16`, `max_skel_kl <= 4.79e-16`, `0` KL-budget or `Edge 23d` ceiling violations).

### Round 1 Findings
- **`P0`:** *None found.*
- **`P1-1`:** Transposed `starters_ids` (`" It" <-> " I"`, `" He" <-> " She"`) between `k6_voice` and `k7_voice`, affecting `48/66` paired K6-vs-K7 segments and `8/16` gallery entries and preventing bit-exact parity on `k7_severed_voice_greedy` (`28.60` vs K6 `28.11`).
- **`P1-2`:** One-sided `alternative="greater"` Wilcoxon suite masked real two-sided `POOLED_3H` `WT103` excess / `rep3` trade-offs against K6, imposed an `n_nz < 5 -> p = 1.0` cliff on `det_syntax_glitches`, and omitted `f128 vs f2` greedy comparisons (`15x` glitch reduction).
- **`P1-3`:** `Edge 23d` telemetry averaged across all `8,844` evaluated beam slots (including pruned branches) rather than winning emitted trajectories, and omitted the tighter step-budget ceiling `exp(H_bar + kappa_bar_t)`.
- **`P1-4`:** Deterministic period-8 template variance in `k7_severed_voice_beam6` (`CV256 z = +2.59`) needed explicit disclosure, and matched greedy (`f128 k2.0 greedy`) & `k=3.5` (`f128 k3.5 beam=6`) shifted-brain controls were missing.
- **`P2-1`:** Harden `solve_fiber_gauge_kl_budget_batched` against zero-mass argmax tokens (`e_eff = where(p > 0, e, -inf)`) and raise `max_iter = 40` for ultra-stiff peaked slots.
- **`P2-2`:** Extend Part 0 to test heterogeneous `B = 8` adversarial edge cases and `Edge 23a/23b` directly on `solve_fiber_gauge_kl_budget_batched`.
- **`P2-3`:** Complete symmetric Pareto grid (`k7_fiber128_kl_k1p0_beam6`) and document guard/closing-adjusted beam action score.
- **`P2-4`:** Add `timestamp_utc`, repo-relative `worktree_provenance`, and honest verbatim prose-limitations disclosure in the gallery header.

---

## Round 2 — Final Cold Audit Sign-Off (Post-Remediation)

**Round-2 Verdict:** **`APPROVED`** (`0` P0 · `0` P1 · `0` P2)

**Audited Artifacts (Re-inspected in full):**
- `experiments/zero_nn_eeg_manifold/run_pilot_k7_fiber_gauge_fluent_brain_voice.py` (1,700 lines)
- `experiments/zero_nn_eeg_manifold/results_pilot_k7_fiber_gauge_fluent_brain_voice.json` (`timestamp_utc = 2026-12-10T05:19:20Z`, `runtime_sec = 6276.11`, 20 arms × 4 cohorts)
- `experiments/zero_nn_eeg_manifold/PILOT_K7_FLUENT_SPEECH_GALLERY.md` (205 lines; `16/16` checked, `max_abs_wt103_cos_err = 0.0`)

### Round-2 Remediation Audit Checklist

| Item | Status | Independent Verification Notes |
|---|---|---|
| **`P1-1`** (`starters_ids` K6 parity & startup guard) | **VERIFIED FIXED** | `L699–706` & `L1384–1391` inherit `k6_voice.starters_ids` directly (`assert k7_voice.starters_ids == k6_voice.starters_ids`); startup guard (`L1436–1441`) confirmed `0/66` text mismatches (`k7_vs_k6_severed_greedy_mismatches = 0`). Independent JSON diff vs Pilot K6 confirmed **`0` diffs across all 4 cohorts (`UTS01`, `UTS02`, `UTS03`, `POOLED_3H`)** for BOTH `k6_baseline_global_tilt_b3p2` AND `k7_severed_voice_greedy` (`extPPL = 28.11`, `WT103 2w = 0.4117`, `z = -0.71`, `rep3 = 0.1057`). Gallery starter audit confirmed **`0/16` mismatches** (down from `8/16` in R1). |
| **`P1-2`** (Two-sided Wilcoxon–Holm, 95% CIs, exact sign test, `f128 vs f2` greedy pairs) | **VERIFIED FIXED** | `_paired_stats_k7` (`L1170–1220`) & `_run_holm_suite` (`L1603–1627`) export `mean_diff_a_minus_b`, deterministic 2000-resample percentile bootstrap `[ci95_lo, ci95_hi]`, `wins/losses/ties/n_nonzero`, `wilcoxon_p_two_sided`, `wilcoxon_p_greater`, `wilcoxon_p_less`, `sign_p_two_sided`, `holm_p_two_sided`, and `holm_p_greater` with no `n_nz < 5 -> 1.0` cliff. Independent verification confirmed **`0` Holm mismatches and `0` structural errors** across all `15 pairs × 7 metrics × 2 suites` (`210` tests). Newly added `f128 vs f2` greedy pairs confirm statistically significant `Edge 23b` syntactic-refinement wins on `segment_clustered_n66`: `det_syntax_glitches` `-0.0556` (`10W/0L`, `holm2s = 0.0273`) at `k=2.0`, and `-0.0758` (`14W/1L`, `holm2s = 0.0167`) + `extPPL` `-31.77` (`47W/19L`, `holm2s = 0.0031`) at `k=3.5` (`POOLED_3H` `extPPL` `-57.96`, `holm2s < 1e-6`), while two-sided CIs transparently expose real Pareto costs (`POOLED_3H` `f128 k2.0 beam6 vs k6_baseline` `wt103_excess = -0.0356 [-0.0624, -0.0094]`, `p2s = 0.0066`). |
| **`P1-3`** (Winning-trajectory `Edge 23d` telemetry & step-budget vs uniform ceilings) | **VERIFIED FIXED** | Per-step 9-tuple `_slot_tel(loc_i)` (`L976–987`) is tracked strictly per beam (`L1010, 1050`) and harvested strictly from `best_bm["path_tel"]` (`L1071–1080`), logging winning-trajectory `n_winning_slots` (`~1,405–1,509`), `expected_ce_ppl`, tighter `edge23d_step_budget_ceiling`, and `edge23d_uniform_ceiling` alongside `all_evaluated_slots` (`L1131–1163`). On `beam=6`, winning-path `expected_ce_ppl` cleanly drops to `245–580` (`196.4` severed), matching tight `step_ceil` (`367.3 <= 367.3 <= 1071.4` for `f128 k2.0 beam=6`). Independent audit across all `76` `(cohort, K7 arm)` telemetry blocks found **`0/76` violations**, `max_marg = 6.661e-16`, `max_skel = 3.818e-16`, `max_|CE - (H + KL)| <= 0.0001`. `epistemic_guarantees["telemetry_note_expected_ce_vs_realized_ppl"]` (`L1684`) clearly states the `Edge 23d` random-draw vs mode-decoding boundary. |
| **`P1-4`** (Matched shifted controls & period-8 severed disclosure) | **VERIFIED FIXED** | Added `k7_shifted_brain_f128_k2p0_greedy` (`3H 2w = 0.5019, z = -0.18`; `P3H = 0.5282, z = +0.41`) and `k7_shifted_brain_f128_k3p5_beam6` (`3H 2w = 0.5201, z = -0.25`; `P3H = 0.5124, z = -0.20`) alongside `k7_shifted_brain_f128_k2p0_beam6` (`3H = 0.5038, z = -0.04`; `P3H = 0.4900, z = -0.21`). All three matched real-vs-shifted pairs pass Holm two-sided significance on `WT103_excess` in BOTH `segment_clustered` (`holm2s = 0.0005, 0.0030, 0.0027`) and `POOLED_3H` (`holm2s = 0.0231, 0.0070, 0.0070`). With fixed K6 starters, `k7_severed_voice_beam6` is clean null across all 3 spaces (`WT103 2w = 0.4918, z = +1.01, p = 0.164`; `CV256 2w = 0.4956, z = +1.45, p = 0.074`; `HK256 2w = 0.3837, z = -1.60, p = 0.940`), and `control_note_severed_template_period8` (`L1683`) explicitly documents the period-8 template variance. |
| **`P2-1` & `P2-2`** (Solver zero-mass/stiff hardening & Part 0 heterogeneous `B = 8` tests) | **VERIFIED FIXED** | `L206–219` masks `e_eff = np.where(pos_o, e_o, -np.inf)` before `m_r`, uses `pos_o & (de >= -1e-14)`, raises `max_iter = 40`, adds analytical `V_0` warm-start (`L237–246`), and locks saturated `beta_cap` slots (`L266–272`). Part 0 (`L423–475, 531–564`) tests `Edge 23a/23b` directly on the production solver (`prod_ref_parity = 1.19e-12`, `frozen = 0.0`, `const = 0.0`) AND runs the heterogeneous `B = 8` adversarial batch check (`adv_b8_simplex_sum_err = 1.11e-16`, `adv_b8_max_marg_err = 1.11e-16`, `adv_b8_max_skel_kl = 5.88e-17`, `adv_b8_ce_identity_err = 8.88e-16`, `adv_b8_max_kl_overshoot = -4.44e-16`). |
| **`P2-3` & `P2-4`** (Symmetric 20-arm grid, beam-action note, git provenance, honest gallery disclosure) | **VERIFIED FIXED** | Added `k7_fiber128_kl_k1p0_beam6` (`3H 2w = 0.6906`, `P3H 2w = 0.7166`, `extPPL = 34.1 / 33.9`, `3H detSyn = 0.0000`), completing full `fiber2`/`fiber128` grid symmetry; added `beam_action_note` (`L1682`), `timestamp_utc`, repo-relative `worktree_provenance` (`branch`, `sha`, `dirty`, `0` host path/username leaks across `.py`/`.json`/`.md`), and honest verbatim prose-limitations disclosure in `PILOT_K7_FLUENT_SPEECH_GALLERY.md` (`L4–5`). Bit-exact 4-token context dedup (`L736–741`) verified row-independent and consistent with `66/66` exact parity. |

### Verified Round-2 Headline Snapshot (Bit-Exact Matched Starters, `n = 66` Independent Segments)
- **Pilot K6 Baseline (`beta = 3.2`, greedy):** `3H 2w = 0.7344` (`z = +4.54`), `POOLED_3H = 0.7930` (`z = +5.49`), `extPPL = 1041.6 / 822.4`, `detSyn = 0.0202 / 0.0152`, `content_words = 20.06/seg`.
- **K7 `128-Fiber` (`k=2.0`, `beam=6`):** `3H 2w = 0.7051` (`z = +3.69`), `POOLED_3H = 0.7324` (`z = +3.80`), `extPPL = 54.8 / 52.6` (`19.0×` / `15.6×` PPL drop, `66W/0L`, `holm2s < 1e-6`), `detSyn = 0.0051 / 0.0000`, `rep3 = 0.0036`, beats matched shifted (`holm2s = 0.0030` 3H / `0.0070` P3H) and severed (`holm2s = 0.0286` 3H / `0.0215` P3H).
- **K7 `128-Fiber` (`k=2.0`, greedy):** `3H 2w = 0.7119`, `POOLED_3H = 0.7790` (`z = +4.90`), `extPPL = 73.2 / 69.2` (`14.2×` / `11.9×` PPL drop, `66W/0L`), `detSyn = 0.0051 / 0.0000` (`12×` fewer glitches than `2-Fiber` greedy `0.0606`, `10W/0L`, `holm2s = 0.0273`), beats matched greedy shifted control (`holm2s = 0.0005` 3H / `0.0231` P3H).
- **K7 `2-Fiber` (`k=2.0`, `beam=6`):** `3H 2w = 0.7130`, `POOLED_3H = 0.7734` (`z = +4.52`), `extPPL = 52.3 / 49.0` (`19.9×` / `16.8×` PPL drop, `66W/0L`), `detSyn = 0.0253 / 0.0455`.
- **K7 `128-Fiber` (`k=3.5`, `beam=6`):** `3H 2w = 0.7245` (`z = +4.15`), `POOLED_3H = 0.7655` (`z = +4.99`), `extPPL = 100.9 / 106.5` (`10.3×` / `7.7×` PPL drop, `holm2s < 1e-6`), `3H wt103_excess` statistically indistinguishable from K6 (`-0.0080 [-0.0232, +0.0061]`, `p2s = 0.461`), beats matched `k=3.5` shifted control (`holm2s = 0.0027` 3H / `0.0070` P3H).
- **K7 `2-Fiber` (`k=3.5`, greedy):** `POOLED_3H = 0.8070` (`z = +5.90`, exceeds K6 `0.7930`) at `extPPL = 178.6` (`4.6×` PPL drop), trading elevated `detSyn = 0.0909 / 0.1212` that `128-Fiber` suppresses (`0.0152 / 0.0000`, `holm2s = 0.0167`).
- **Zero-NN / Zero-`MKN-4` / Zero-Leak / Zero-Path-Leak:** Verified clean (`0` defects remaining). Pilot K7 is **APPROVED** for commit and reporting.
