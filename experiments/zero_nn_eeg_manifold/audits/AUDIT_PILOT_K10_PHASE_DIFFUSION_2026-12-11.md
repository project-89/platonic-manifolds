# Independent Cold Adversarial Referee Audit — Pilot K10 (`Edge 26a–26d`, R1 → R2 `APPROVED`)

- **Target Suite:** `wt-platonic-bci-k6/experiments/zero_nn_eeg_manifold/run_pilot_k10_phase_space_closed_loop_diffusion.py`
- **Target Receipts & Docs:** `results_pilot_k10_phase_space_closed_loop_diffusion.json`, `PILOT_K10_PHASE_DIFFUSION_GALLERY.md`, `ARCHITECTURE_PHASE_SPACE_CLOSED_LOOP_DIFFUSION.md`
- **Backed Lean Commit:** `wt-foundation-bci-k6 @ 086395970` (`ZeroNNClosedLoopPhaseDiffusionLaws.lean`, R2 `APPROVED`)
- **Referee Subagent:** Independent read-only `research` subagent (`Cold Adversarial Referee K10`, conversation `40aaaa97-a69a-415b-af88-6aec56f43bb4`)
- **Outcome:** Round 1 `NEEDS_REVISION` (`3 P0 · 5 P1 · 6 P2`) → All remediated & re-executed (`exit 0`, `432.7s`) → **Round 2 `APPROVED` (`0 P0 · 0 P1 · 3 P2` non-blocking polish; `P2-1` & `P2-2` architecture strings synced before commit)**.

---

## Verbatim Round 1 Audit (`NEEDS_REVISION`)

# Cold Adversarial Referee Audit Report — Pilot K10 (`Edge 26a–26d`)

## Verdict: `NEEDS_REVISION`

Pilot K10 has strong foundational engineering (100% Zero-NN in brain coupler/oscillator/sync/diffusion/CLR/FoldCore, zero `MKN-4`, zero retired `CGAT`, zero `torch`/`transformers` imports, zero bare `assert`s, zero host-path/username leaks, exact Holm-Bonferroni arithmetic across all 5 statistical families, exact `< 1e-12` Lean `Edge 26a–26d` startup numerics, and exact `< 5.6e-16` `Gate 18` improper-reflection `O(16)` portability).

However, **3 blocking `P0` methodological/statistical defects** and **5 material `P1` reporting/fairness/alignment defects** were uncovered by independent code inspection and read-only re-simulation on the actual Muse 2 and PhysioNet causal margins. None of the `P0` defects can be waved away in prose; all 3 require clean, minimal code fixes and a fresh Pilot K10 receipt.

---

## Summary Table

| Category | Count | Key Verified Status / Blocking Issues |
|---|---:|---|
| **`P0` (Blocking)** | **3** | **P0-1:** Part B oracle-symmetrized `correct_pool` conceals real causal classifier bias (hiding `44.33%` PhysioNet 4ch EO/EC, `18.33%` Muse 2 SingleWord, and `21.35%` Shuffled false-commit collapse; even symmetrized Shuffled `r=4` breaches `<5%` at `5.40%`). **P0-2:** Part B `living_clr_graded_precision_given_commit` uses an invalid 2-trial paired contrast (`g_pos - g_neg`) from a decoupled RNG draw. **P0-3:** Part D dumps `8/24` (`33.3%`) un-locked `T=12` segments (including Gallery Top-1, Top-2, and Worst-1!) into `TickLock_CLR_Crystallized` with full `kappa = 2.0`, contradicting `Edge 26c` fail-closed gating and contaminating `Locked_vs_Severed` (`p_holm3 = 0.0492`). |
| **`P1` (Material)** | **5** | **P1-1:** Part A `Filtered_vs_Echo` Wilcoxon (`p_holm4 = 3.67e-12`) runs on 66 identical deterministic constants (`boot95_ci = [1.4894, 1.4894]`), and `NoisyMuse4ch` lacks explicit 1D oracle-ray disclosure. **P1-2:** Part D JSON & Gallery omit hybrid Tang-fMRI target + 1D Muse-sign simulation disclosure. **P1-3:** `FrozenGPT2ManifoldAdapter` has a post-EOS padding telemetry bug, mislabeled `wave14a_*` PPL keys, and unfair decoding/energy asymmetries (`beam=1` greedy + 6-tok repeat window + raw `E_seg` vs `LivingMind` `beam=2` + z-score + strike depression + `markup_ban`). **P1-4:** Part C1 in-sample Lagrange SNR gains (`1.07x–3.05x`) vs universal OOS nulls/regressions (`p_h4 = 1.0`, Muse RawRMS `0.71 -> 0.5267`) need explicit epistemic caveats in JSON. **P1-5:** `ARCHITECTURE_PHASE_SPACE_CLOSED_LOOP_DIFFUSION.md` has stale Part B/C/D mapping, unaddressed `>5%` kill-condition breach, and stale "Start Phase 1" action. |
| **`P2` (Minor Polish)** | **6** | Stale `torch.no_grad()`/`local_files_only=True`/`PyTorch` comments; stale `50-perm` & `Tick 0->2->4`/missing `Shuffled` arm docstrings; Part 0 comments claiming checks (`fiberGaugeDist`, `Edge 25a`, `Gate 18`) omitted from `verify_edge26_lean_laws()`; Part B `p_emp` vs `mean(correct_pool)` imbalance & vacuous `1.0` union ceilings; Part C1 `reg_frac` (`1e-4` vs `0.05`) & broadband RMS choice on PhysioNet; Part D missing positive control for `_blind_subspace_clr_K` & `[0.10, 0.90]` ramp vs Lean `clrLiveGain`. |

### Verified Clean Checks (PASS)
- **Zero-NN & Quarantine:** Zero neural networks in brain coupler, oscillator, sync, diffusion, blind `CLR`, and `FoldCoreArchive`. Zero `torch`/`transformers` imports; `FrozenGPT2ManifoldAdapter` runs pure-NumPy `safetensors.numpy` (`dK/dt = 0`, zero gradients) coupled strictly through `k7.solve_fiber_gauge_kl_budget_batched` (`max_skeleton_kl <= 2.797e-16`).
- **Zero `MKN-4` & Zero `CGAT`:** Evaluator is strictly `k9.PurePhysicsZeroMKN4Evaluator` (`0%`-overlap `WT-103 CC_dirJW_50K` & `conv256`); zero retired `CGAT`.
- **Hygiene:** `0` host-path/username leaks (`/Users/`, `/home/`, username) across all 4 files; `0` bare `assert`s in Python.
- **Lean `Edge 26a–26d` Alignment:** Part 0 numerical equations match `ZeroNNClosedLoopPhaseDiffusionLaws.lean` (`086395970`) to `< 1.33e-13` (`max_26a = 1.326e-13`, `max_26b = 1.066e-14`, `max_26c = 0.0`, `max_26d = 6.56e-16`; `cCritAt(12, 1.75) = 0.447244`, `T_first = 23 <= 393`).
- **Causal Data Splits & Statistical Arithmetic:** Real EEG margin pools (`k9`), Part C1 whitening folds, and Part C2 chronological vault (`0..i-1` queried solely by OOS `Z_te_sync_66`) are strictly causal with zero test-label leakage. All 5 Holm-Bonferroni families and `wins + losses + ties == n` checks verify to `0.00e+00` error. `Gate 18` improper reflection (`det Q = -1`) holds to `<= 5.551e-16`.

---

## Detailed Findings

### Blocking Defects (`P0`)

#### `P0-1` — Part B Oracle Symmetrization (`correct_pool`) Conceals Real Causal Threshold Bias & Hides Severe Blind-`CLR` False-Commit Collapse
- **Locations:**
  - `wt-platonic-bci-k6/experiments/zero_nn_eeg_manifold/run_pilot_k10_phase_space_closed_loop_diffusion.py:588-598`
  - `wt-platonic-bci-k6/experiments/zero_nn_eeg_manifold/results_pilot_k10_phase_space_closed_loop_diffusion.json:176, 199, 317, 333`
  - `wt-platonic-bci-k6/experiments/zero_nn_eeg_manifold/ARCHITECTURE_PHASE_SPACE_CLOSED_LOOP_DIFFUSION.md:147`
- **Evidence:**
  ```python
  bits_pos = (pos > 0.0).astype(int)
  bits_neg = (neg <= 0.0).astype(int)
  correct_pool = np.concatenate([bits_pos, bits_neg]).astype(int)
  ...
  is_corr = rng.choice(correct_pool, size=(n_episodes, r_axes, T_max), replace=True)
  votes = np.where(is_corr == 1, sigma_star[:, :, None], -sigma_star[:, :, None])
  ```
  The blind observable `c_raw = mean_j (S_{j,t}^2 - t) / (t*(t-1))` satisfies `E[c_raw] = (E[vote])^2 = (2p - 1)^2` **only when classifier errors are symmetric (`P(vote = +1) = 0.50` under `y ~ Bern(0.5)`)**. Pooling `bits_pos` and `bits_neg` into `correct_pool` and multiplying by `sigma_star` **artificially symmetrizes every dataset**, erasing real causal threshold offsets `P(m > 0) != 0.50`.
  Independent read-only re-simulation on the exact same held-out causal margins using **true class-conditional sampling** (`m_obs = draw(pos)` when `sigma* = +1`, `draw(neg)` when `sigma* = -1`, `vote = +1 if m_obs > 0 else -1`) reveals severe real bias and blind-`CLR` collapse (`r = 4`):
  - **`Muse2_SingleWord`:** `P(m>0|y=1)=0.400`, `P(m<=0|y=0)=0.700`, overall `P(m>0)=0.350` -> false-commit rate explodes **`3.83% -> 18.33%`** (commit `23.33%`, precision `21.43%`).
  - **`HardBoundary_Shuffled_25Perm_Muse2_p050`:** false-commit rate explodes **`5.40% -> 21.35%`** (commit `24.55%`) — **4.3x above K10's pre-registered `>5%` kill condition**. (Note: even K10's own symmetrized `Shuffled_25Perm` `r=4` is **`5.40% > 5.0%`**, silently breaching line 147 of `ARCHITECTURE_PHASE_SPACE_CLOSED_LOOP_DIFFUSION.md`!)
  - **`PhysioNet_20Human_muse_4ch_EO_EC`:** cross-subject thresholds leave extreme per-subject offsets (e.g., `S005`: `P(m>0)=0.042`, `S006`: `0.063`, `S014`: `0.938`, `S020`: `0.854`), so `S_run` walks deterministically to `±t` regardless of `sigma*` -> mean false-commit rate explodes **`5.54% -> 44.33%`** (commit `88.75%`, precision collapses `73.45% -> 50.37%`).
  - **`Muse2_EO_EC`:** `P(m>0|y=1)=0.800`, `P(m<=0|y=0)=0.733`, overall `P(m>0)=0.533` -> false-commit rises **`6.33% -> 9.67%`** (precision drops `89.92% -> 85.54%`).
- **Concrete Minimal Fix:**
  1. Replace `correct_pool` with **true class-conditional sampling** (`sigma* = +1 -> pos`, `sigma* = -1 -> neg`).
  2. Report BOTH:
     - *(a) Raw unrandomized causal readout* (exposing the honest classifier-bias failure mode on cross-subject thresholds); AND
     - *(b) Physically implementable **blind randomized probe-polarity protocol** `pi_{j,t} ~ Uniform({-1, +1})`* (present contrast with known random polarity `pi_{j,t}`, user signals `pi_{j,t} * sigma*_j` -> draw `pos` if `pi_{j,t}*sigma*_j > 0` else `neg`, decoder multiplies raw vote by `pi_{j,t}` — 100% blind, zero oracle, mathematically guaranteeing `E[pi * vote] = 0` for ANY constant bias `b` at chance!) and/or within-subject causal anchor threshold centering (`eo_idx[:4], ec_idx[:4]` in PhysioNet).
  3. Tighten `K_lock` / latch parameters (`t >= 4` or higher `K_lock` / stricter scale denominator) so `Shuffled` and `PureWhiteNoise` false-commit rates strictly satisfy the pre-registered `< 5%` kill condition.

#### `P0-2` — Part B `living_clr_graded_precision_given_commit` Uses an Invalid 2-Trial Paired Contrast (`g_pos - g_neg`) from a Decoupled RNG Draw
- **Locations:**
  - `wt-platonic-bci-k6/experiments/zero_nn_eeg_manifold/run_pilot_k10_phase_space_closed_loop_diffusion.py:600-602, 628, 653-654, 662-663`
  - `wt-platonic-bci-k6/experiments/zero_nn_eeg_manifold/results_pilot_k10_phase_space_closed_loop_diffusion.json:178, 203, 233, 263, 293, 319`
- **Evidence:**
  ```python
  g_pos = rng.choice(pos, size=(n_episodes, r_axes, T_max), replace=True)
  g_neg = rng.choice(neg, size=(n_episodes, r_axes, T_max), replace=True)
  graded_mag = np.where(sigma_star[:, :, None] > 0, g_pos - g_neg, g_neg - g_pos)
  ```
  Three fatal flaws compound here: (i) `g_pos - g_neg` consumes **TWO** EEG trials per axis per tick (a 2-AFC contrast, doubling data rate vs single-trial `votes`), (ii) subtracting `g_pos - g_neg` cancels any causal threshold error `thr_tr` (`(s_pos - thr) - (s_neg - thr) = s_pos - s_neg`), and (iii) `g_pos, g_neg` are drawn from an **independent RNG draw decoupled from `votes`/`S_run`**, yet evaluated at the lock tick selected by `S_run`. This inflates reported Muse 2 `r=4` precision (`0.8992 -> 0.9814`) and PhysioNet 4ch EO/EC (`0.7345 -> 0.9756`), while exposing the decoupling on `SingleWord` where `graded_precision_given_commit = 0.0357` (below `1/16 = 0.0625` chance despite `binary precision = 0.1786`).
- **Concrete Minimal Fix:** Delete paired `g_pos - g_neg` completely. Accumulate `G_run += m_obs` (or `pi_{j,t} * m_obs` under randomized probe polarity) using the **exact same single-trial causal margin** whose sign defines `votes`.

#### `P0-3` — Part D Forces `8/24` (`33.3%`) Un-Locked Segments Into `TickLock_CLR_Crystallized` at Full `kappa = 2.0` (Including 3 of 4 Gallery Examples & Top-1/Top-2)
- **Locations:**
  - `wt-platonic-bci-k6/experiments/zero_nn_eeg_manifold/run_pilot_k10_phase_space_closed_loop_diffusion.py:1516-1548, 1644-1651`
  - `wt-platonic-bci-k6/experiments/zero_nn_eeg_manifold/results_pilot_k10_phase_space_closed_loop_diffusion.json:755, 866-927`
  - `wt-platonic-bci-k6/experiments/zero_nn_eeg_manifold/PILOT_K10_PHASE_DIFFUSION_GALLERY.md:16, 39, 85`
- **Evidence:**
  Only `16/24` (`0.6667`) segments crossed `K_cl >= 1.75`. For the remaining `8/24` un-locked segments, lines 1528–1530 fall back to `locked_z = z_cur` at `t = 12` and line 1547 renders ALL 24 segments at full steering gain `kappa = 2.0` under the arm name **`TickLock_CLR_Crystallized`**.
  - This directly violates `Edge 26c`'s fail-closed CLR gating (where un-locked segments must fail closed to `kappa = 0.0`).
  - Worse, un-locked segments received `4–5` extra Muse 2 diffusion ticks past typical lock (`t = 7–8 -> 12`), inflating their final phase cosine (`+0.92`, `+0.96`). As a result, **3 of the 4 Gallery examples — including BOTH Top-1 (`sweetaspie` seg #1, `WT103 exc +0.192`) and Top-2 (`sweetaspie` seg #0, `WT103 exc +0.137`) — NEVER CLR-LOCKED!**
  - On `LivingMind_Wave14A_ZeroNN`, `Locked_vs_Severed` barely cleared `0.05` (`p_holm3 = 0.0492`, bootstrap 95% CI `[-0.00402, 0.0411]` straddling zero; `Locked_vs_Tick0` and `Locked_vs_DriftedStatic` already failed at `p_holm3 = 0.0733`, and `Tick3_MidDiffusion` already beat `TickLock` on both `WT-103` `0.6250 vs 0.5942` and `conv256` `0.5543 vs 0.5489`!). Removing or fail-closing Top-1 and Top-2 (`8/24` un-locked segments) directly affects that borderline headline claim.
- **Concrete Minimal Fix:** Cleanly split the final Part D evaluation into three explicit arms/views:
  1. `Strictly_CLR_Gated_FailClosed` (all 24 segments: `16/24` locked render at `kappa = 2.0`, `8/24` un-locked strictly fail closed to `kappa = 0.0` / `Severed_Prior`, matching `Edge 26c`);
  2. `Horizon_T12_Fallback` (all 24 segments at `min(t_lock, 12)` with `kappa = 2.0`, explicitly labeled as forced-horizon fallback);
  3. Stratified summary on the strictly locked subset (`n = 16`).
  In `PILOT_K10_PHASE_DIFFUSION_GALLERY.md`, select Top-1/Top-2/Median/Worst strictly from genuinely CLR-locked segments (plus an explicit separate "Un-Locked Fail-Closed Example" row).

---

### Material Defects (`P1`)

#### `P1-1` — Part A Pseudo-Replicated Wilcoxon Test (`n = 66` Identical Constants) & Undisclosed 1D Oracle-Ray Framing
- **Locations:** `run_pilot_k10_phase_space_closed_loop_diffusion.py:432, 460-520, 530-556`; `results_pilot_k10_phase_space_closed_loop_diffusion.json:85-108`
- **Evidence:**
  1. Because `phi_init = 65°` is fixed identically across all 66 segments and all 4 updates are `O(16)`-equivariant, `OpenLoop_SelfReading_Echo` and `Filtered_DraftAnchored_PhaseDiffusion` are completely independent of `U_stars[i]` (the 66 Tang basins). Every single one of the 66 paired differences in `Filtered_vs_Echo` equals the exact same deterministic constant `1.4893991816596959` (`boot95_ci: [1.4894, 1.4894]`). Quoting `p_holm_family4_2s = 3.67e-12` on 66 copies of an analytical constant is statistically vacuous.
  2. `filtered_real_muse2_noisy_phase_diffusion` (`line 496`) steps along the exact known 16D geodesic ray `tangentProj(z_nm, zs)` with real Muse 2 `EO/EC` binary error rate `1 - p = 0.2333` flipping only the 1D step sign (`±0.22`), with no disclosure in JSON that `zs` is a simulated human's ground-truth intent ray (1D oracle-ray simulation, NOT blind 16D Muse 2 decoding).
- **Fix:** Replace fixed `65°` with actual OOS initial angles (`z0` from `U_sync_cue` / prior) OR drop Wilcoxon for the deterministic analytical `Filtered_vs_Echo` pair (report deterministic theorem margin directly) and add explicit `"protocol_disclosure"` stating that `NoisyMuse4ch` is a 1D warmer/colder oracle-ray simulation using real Muse 2 flip rates (and use true class-conditional / randomized-polarity Muse draws matching Part B).

#### `P1-2` — Part D JSON & Gallery Omit Hybrid Tang-fMRI + 1D Muse-Nudge Simulation Disclosure
- **Locations:** `run_pilot_k10_phase_space_closed_loop_diffusion.py:1484-1510, 1653-1668`; `PILOT_K10_PHASE_DIFFUSION_GALLERY.md:3-12`; `results_pilot_k10_phase_space_closed_loop_diffusion.json:741-759`
- **Evidence:** While `U_star[i]` (`zs`) is honestly the real out-of-sample Tang fMRI Stage-2 decoded vector (zero test-text leak), Part D steps directly along the known 16D geodesic ray toward `zs` using 4 resampled Muse 2 `EO/EC` confirmation bits solely as a 1D signed scalar `net_drive` (while `CLR` is blind to `zs`). Neither the Gallery header nor the JSON receipt discloses this hybrid simulation structure, risking misinterpretation as end-to-end 4ch Muse 2 EEG-to-text decoding.
- **Fix:** Add an explicit `"protocol_disclosure"` field in Part D JSON and a 2-line prominent note in `PILOT_K10_PHASE_DIFFUSION_GALLERY.md` stating: *"Target intent `z_*` is each segment's OOS-decoded Tang fMRI semantic vector (representing the simulated human's privately held target); 4-channel Muse 2 EO/EC causal votes supply only the 1D warmer/colder feedback magnitude along the draft-to-intent ray while the `CLR` latch remains strictly blind to `z_*`."*

#### `P1-3` — `FrozenGPT2ManifoldAdapter` Telemetry Bug, Mislabeled `wave14a_*` Keys, and Fairness Asymmetries vs. `LivingMind_Wave14A_ZeroNN`
- **Locations:** `run_pilot_k10_phase_space_closed_loop_diffusion.py:1212, 1306-1409, 1565-1575`; `results_pilot_k10_phase_space_closed_loop_diffusion.json:941-942, 958-959, ...`; `PILOT_K10_PHASE_DIFFUSION_GALLERY.md:32-35, 57, 79-81, 104`
- **Evidence:**
  1. **Post-EOS padding telemetry bug (`lines 1335-1381`):** Even after `sent_done[b] = True`, `FrozenGPT2ManifoldAdapter` keeps feeding `period_id` into GPT-2's KV cache and calls `solve_fiber_gauge_kl_budget_batched` across all `B` rows, averaging padded post-EOS slots into `ce_list`, `kl_list`, `skel_list`, and `marg_list` (unlike `k7.Wave14AFiberGaugeBrainVoice`, which reports strictly emitted winning-path slots).
  2. **Mislabeled JSON keys (`lines 1397, 941-942`):** GPT-2's own self-perplexity is emitted under `"wave14a_expected_ce_ppl"`, `"wave14a_realized_gen_ppl"`, and `"w14a_gen_nll"`, misleadingly implying Wave 14A scored GPT-2's text.
  3. **Fairness asymmetries:** `LivingMind_Wave14A_ZeroNN` uses `beam_width = 2` with length normalization, hanging-end-word trimming, z-scored/clipped `e_brain`, `Edge 20b/c` Strike Depression (`strike_u=0.65, strike_alpha=0.12`), and `eng.markup_ban`. `FrozenGPT2ManifoldAdapter` uses `beam_width = 1` greedy argmax, no hanging-end trimming (clipped endings like `"living in a house with."`, `"about the impending."`), raw unnormalized `E_seg`, `p_base` floored at `1e-12` over 50k tokens, no Strike Depression, no `markup_ban`, and a 6-token penalty window (`recent_toks[-6:] -= 6.0`) that causes exact 7-token echo loops (`"He was a kindly judge, and he was a kindly judge."`, `"She was a sometime actress, and she was a sometime actress."`) and greedy mode-lock (all 4 diffusion ticks `Tick0/3/6/Lock` on Top-1 seg #1 emit bit-identical text!). Also `self.starters_ids` (`line 1212`) is dead/unused.
- **Fix:** Mask `~sent_done` active rows before accumulating GPT-2 telemetry; rename `wave14a_*` -> `adapter_*` (or emit both `adapter_self_*` and cross-adapter metrics); match `beam_width` (e.g., `beam_width = 2` on both adapters or report both at `beam_width = 1`), apply identical z-scoring/clipping + Strike Depression + `markup_ban` + hanging-end cleanup, and delete unused `self.starters_ids`.

#### `P1-4` — Part C1 Needs Explicit Honest-Null Epistemic Summary in JSON
- **Locations:** `run_pilot_k10_phase_space_closed_loop_diffusion.py:835-1010`; `results_pilot_k10_phase_space_closed_loop_diffusion.json:554-652`
- **Evidence:** All four real-EEG out-of-sample diagonal whitening evaluations are honest nulls or regressions (`Muse2 RawRMS`: AUC `0.7100 -> 0.5267`; `Muse2 LogAlphaBeta8D`: `0.8867 -> 0.8856`; `PhysioNet 4ch`: `p_h4 = 1.0`, `mean_diff = -0.0010`; `PhysioNet 64ch`: `p_h4 = 1.0`, `wins = 7 < losses = 11`, `median_diff = -0.0083`), whereas `mean_train_lagrange_snr_gain_ratio` (`1.07x–3.05x`) is strictly an in-sample training-fold algebraic identity.
- **Fix:** Add an explicit `"epistemic_outcome"` summary field in Part C1 JSON clearly separating the in-sample algebraic identity (`Edge 26d` Part 2a) from the real-EEG OOS null (due to non-Gaussian blink outliers, `k_cal = 6` finite-sample variance noise, and ignored off-diagonal spatial covariance), and align Part C2 with an explicit `"epistemic_outcome": "exploratory_non_significant_trend (p_h4 = 0.237-0.411)"` tag.

#### `P1-5` — `ARCHITECTURE_PHASE_SPACE_CLOSED_LOOP_DIFFUSION.md` Stale Roadmap & Unacknowledged Kill-Condition Breach
- **Locations:** `ARCHITECTURE_PHASE_SPACE_CLOSED_LOOP_DIFFUSION.md:111-122, 147, 153-155`
- **Evidence:**
  1. Phase 1 (`Edge 26a–26d`, lines 91–109) aligns accurately with `ZeroNNClosedLoopPhaseDiffusionLaws.lean`, **but** Phase 2 (lines 111–122) still lists a stale 4-part layout with swapped Part B/C/D roles (`Part C` = CLR latch, `Part D` = FoldCore + gallery, `50-perm`, `r=4,8,16` Tang in Part B, `tick 0 -> tick 2 -> tick 4`) that contradicts actual Pilot K10 (`Part 0, A, B, C1/C2, D`, `25-perm`, `Tick 0 -> Tick 3 -> Tick 6 -> TickLock`).
  2. Section 5 (lines 153–155) still says "Start Phase 1 (Lean-First)" despite Phase 1 (`086395970`, R2 APPROVED) and Pilot K10 already being executed.
  3. Section 4 line 147 defines a `> 5%` false-commit kill condition that Pilot K10 breached (`5.4%` symmetrized, `21.35%` true class-conditional on Shuffled Muse 2 `r=4`) without recording the status/remediation.
- **Fix:** Update Section 3 Phase 2, Section 4 status, and Section 5 next actions to match the actual audited Pilot K10 structure and post-fix results.

---

### Minor Polish (`P2`)

1. **Stale PyTorch comments (`run_pilot_k10_phase_space_closed_loop_diffusion.py:19-20, 1609`):** Remove stale references to `local_files_only=True`, `torch.no_grad()`, and `# Clean up PyTorch model cleanly after Part D` (implementation is pure-NumPy `safetensors.numpy`, zero `torch`).
2. **Stale docstring counts/arm names (`run_pilot_k10_phase_space_closed_loop_diffusion.py:36, 50-51, 785, 1433`):** Fix `50-perm` -> actual `25` (or bump loop to `50`), fix `Tick 0 -> Tick 2 -> Tick 4` -> `Tick 0 -> Tick 3 -> Tick 6 -> TickLock`, and remove/implement the claimed `Shuffled p=0.50 LiveCLR FailClosed` text arm in Part D.
3. **Part 0 comment/check coverage (`run_pilot_k10_phase_space_closed_loop_diffusion.py:26, 338, 349, 386`):** Add the 3 quick numerical checks promised in Part 0 comments (`fiberGaugeDist` `O(D)` invariance, `Edge 25a` `gatedBaselineTraj` vs `ungatedEmaConst` through `snrCosAlign` into `clrTrajClamped`, and `Gate 18` vault portability) or narrow the comments to what Part 0 executes.
4. **Part B `p_emp` vs `mean(correct_pool)` & vacuous `1.0` union ceilings (`lines 590-591, 667-668, 697`):** Once `P0-1` switches to true class-conditional sampling, evaluate `lean_edge26b_union_ceil_Tmax` against the true effective per-round reliability and explicitly flag when the union bound is vacuously `1.0` (`r=8` Muse 2 EO/EC, SingleWord, WhiteNoise, median `Rest_MI`).
5. **Part C1 `reg_frac` & feature parity (`lines 910-917, 934-935`):** Note why `RawBroadbandRMS` used `reg_frac = 1e-4` while `LogAlphaBeta8D`/PhysioNet used `0.05` (with `0.05`, Muse 2 RawRMS whitened AUC is `0.5922` vs `0.5267`), and consider adding a PhysioNet log-alpha/beta bandpower whitening ablation alongside broadband RMS.
6. **Part D `_blind_subspace_clr_K` positive control & gain ramp (`lines 1471-1482`):** Also log `_blind_subspace_clr_K` on clean synced `Z_te_sync` (confirming survival `K > 0.90`, `kappa = 2.0` inside K10 itself, not only K9) and note that the `[0.10, 0.90]` ramp differs slightly from Lean `Edge 26c`'s `clrLiveGain K_floor K = max(0, K - K_floor)`.


---

## Verbatim Round 2 Audit (`APPROVED`)

# Cold Adversarial Referee Audit Report — Pilot K10 Round 2 (`Edge 26a–26d`)

## Verdict: `APPROVED`

Independent line-by-line re-inspection and read-only mathematical/statistical verification confirm **complete closure of all 3 `P0`, 5 `P1`, and 6 `P2` Round 1 findings** with **zero regressions**. Remaining observations are strictly 3 tiny non-blocking `P2` polish nits.

---

## Round 2 Summary Table

| Severity | Count | Status |
|---|---:|---|
| **`P0` (Blocking)** | **0** | All 3 R1 `P0` findings (`P0-1`, `P0-2`, `P0-3`) fully closed and independently verified. |
| **`P1` (Material)** | **0** | All 5 R1 `P1` findings (`P1-1`..`P1-5`) fully closed and independently verified. |
| **`P2` (Minor Polish / Non-Blocking)** | **3** | 2 minor rounding strings in `ARCHITECTURE_PHASE_SPACE_CLOSED_LOOP_DIFFUSION.md` (`p_holm8 >= 0.657` vs `1.0`; `max_skeleton_kl <= 3.05e-16` vs `2.9e-16`) + 1 minor telemetry-reuse detail on `strictly_clr_locked_subset_summary`. |

---

## Verification Matrix (All R1 Findings Independently Checked)

1. **`P0-1` CLOSED — True Class-Conditional Sampling + Blind Randomized Probe Polarity `pi` (`run_pilot_k10...:498-503, 556-560, 670-691, 876-966`):**
   - `correct_pool` oracle symmetrization eliminated everywhere (Parts A, B, D).
   - `RawUnrandomized_BiasFailureDiagnostic` (`pi = +1`) explicitly preserves the real threshold-bias collapse (`Muse2 SingleWord`: `18.17% / 14.00%`; `Shuf50`: `19.13% / 17.40%`; `PhysioNet 4ch EO/EC`: `44.04% / 54.75%`).
   - Physically implementable `blind_randomized_polarity_pi` (`pi_{j,t} ~ Uniform({-1, +1})`, `t_min = 5`, `K_lock = 1.85`, `T_max = 14`, 50 perms, `cCritAt(12, 1.85) = 0.459146`) clears the pre-registered `< 5.0%` null kill condition across ALL 6 null controls fail-closed (`r=4`: `Shuf50 = 3.00%`, `SingleWord = 2.17%`, `WN = 1.17%`; `r=8`: `Shuf50 = 1.37%`, `SingleWord = 0.00%`, `WN = 0.33%`), while Live Muse 2 `EO/EC` reaches `90.95%` binary / `97.06%` single-trial graded precision (`r=4`) and `81.66%` / `89.55%` (`r=8`). All `cr * (1 - pr) == fc` identities check clean.

2. **`P0-2` CLOSED — Single-Trial Graded Precision (`run_pilot_k10...:689-691, 715-716`):**
   - Invalid 2-trial decoupled `g_pos - g_neg` completely deleted. `votes = pi_pol * sign(m_obs)` and `graded_obs = pi_pol * m_obs` draw from the exact same single-trial causal margin `m_obs`.

3. **`P0-3` CLOSED — Part D Strict `Edge 26c` Fail-Closed Splitting & Gallery Selection (`run_pilot_k10...:1854-2156, 2171-2251`; `PILOT_K10_PHASE_DIFFUSION_GALLERY.md:25-157`):**
   - Cleanly separated into `Strictly_CLR_Gated_FailClosed` (`19/24` locked at `kappa = 2.0`, `5/24` un-locked fail closed to `kappa = 0.0` / `Severed_Prior`), `Horizon_T14_ForcedGainFallback` (`n = 24`, forced `kappa = 2.0`), `strictly_clr_locked_subset_summary` + `paired_locked_subset_wilcoxon_holm3` (`n = 19`), and `Shuffled_p050_LiveCLR_FailClosed` (`2/24` false locks, `kappa = 0.1667`, `WT103 2w = 0.4764 / 0.5018`).
   - All 4 primary Gallery showcases (`Top-1 sweetaspie #0 t=9`, `Top-2 sweetaspie #1 t=14`, `Median myfathershands #5 t=10`, `Worst-1 againstthewind #0 t=9`) are genuinely CLR-locked segments, plus dedicated 5th section (`againstthewind #1`, un-locked at `t=14` -> reverts bit-for-bit to `Severed_Prior` at `kappa = 0.0`).

4. **`P1-1` & `P1-2` CLOSED — Part A Non-Degenerate OOS Angles & Hybrid Disclosures (`run_pilot_k10...:517-601, 2122-2128`; `GALLERY:8-11`):**
   - Part A uses genuine per-segment OOS angles (`phi0 = 1.2713 +/- 0.1543 rad`, non-degenerate `Filtered_vs_Echo` CI `[1.53394, 1.56821]`, `p_holm4 = 6.564e-12`; `NoisyMuse_vs_Unfilt p_holm4 = 6.391e-10`) and explicit 1D oracle-ray disclosure.
   - Part D JSON and Gallery header both prominently disclose the Tang OOS `z_*` target + 1D blind `pi` Muse 2 feedback + blind `CLR` hybrid protocol.

5. **`P1-3` CLOSED — `FrozenGPT2ManifoldAdapter` Parity, KV-Beam Integrity & Telemetry (`run_pilot_k10...:1375-1765`):**
   - Verified KV-cache parent-row gathering (`k_act = [kc[parent_rows].copy() ...]`, `pos = 0..12 < max_pos = 16`) across `beam_width = 2` is bug-free.
   - Full apples-to-apples parity with `LivingMind_Wave14A_ZeroNN`: per-row z-score & `[-4.0, 4.5]` clip, `Edge 20b/c` Strike Depression (`strike_u = 0.65, strike_alpha = 0.12`), `eng.markup_ban` + step-1 `is_nonspace_subword`, identical repeat/period guards, `k6._HANGING_END_WORDS`, no `1e-12` floor, dead `self.starters_ids` removed, strictly active winning-path telemetry (zero post-EOS padding — GPT-2 prior `expected_ce_ppl` improved cleanly from `96.15 -> 45.98`, `rep3 = 0.0000`, zero 6-token repeat loops), and adapter-agnostic `adapter_self_expected_ce_ppl` / `adapter_self_realized_gen_ppl` keys (zero `wave14a_*` misnomers in JSON).

6. **`P1-4`, `P1-5`, & `P2-1..P2-6` CLOSED:**
   - Part C1 unifies `reg_frac = 0.05`, adds 20-human PhysioNet `LogAlphaBeta` (`8–30 Hz`) with Holm family-8, and both Part C1 & C2 carry explicit honest `"epistemic_outcome"` summaries in JSON (`JSON:972, 975`).
   - Part 0 now executes all promised checks (`fiberGaugeDist` `O(D)` at `lines 362-377`, `Edge 25a -> 26c` composition at `lines 416-429`, `Gate 18` vault at `lines 449-454`; all `< 1.33e-13`).
   - Part D verifies clean synced positive control (`K = 1.1736, kappa = 2.00`) alongside drifted (`0.0542, 0.00`) and white noise (`0.0504, 0.00`) and documents the `[0.10, 0.90]` ramp note.
   - **Statistical Arithmetic & Hygiene:** All **9** Holm-Bonferroni families (`Part A fam-4`, `Part C1 fam-8`, `Part C2 fam-4`, `Part D` 6× `fam-3`) verified to `0.00e+00` error with `wins + losses + ties == n` (`True` everywhere); global `max_skeleton_kl = 3.049e-16`; `0` workstation path leaks; `0` bare `assert`s; `0` stale `PyTorch`/`torch.no_grad()`/`local_files_only` comments; `0` NNs in coupler/oscillator/CLR/FoldCore; `0` `torch`/`transformers`; `0` `MKN-4`; `0` `CGAT`.

---

## Minor Non-Blocking Polish Notes (`P2`, optional before/after commit)
1. `ARCHITECTURE_PHASE_SPACE_CLOSED_LOOP_DIFFUSION.md:119, 147`: states `p_holm8 = 1.0` for Part C1; exact family-8 minimum is `0.6568` (`PhysioNet_20Human_muse_4ch_LogAlphaBeta` `p1`; all 4 AUC tests are `1.0`, so `p_holm8 >= 0.657` / all AUC `p_holm8 = 1.0` is strictly exact).
2. `ARCHITECTURE_PHASE_SPACE_CLOSED_LOOP_DIFFUSION.md:121`: states `max_skeleton_kl ≤ 2.9e-16`; exact global max across all arms/adapters in JSON is `3.049e-16` (`LivingMind Drifted_150deg_StaticGain`; GPT-2 max is `2.933e-16`), so `≤ 3.1e-16` (or `< 1e-15`) is exact.
3. `run_pilot_k10_phase_space_closed_loop_diffusion.py:2073-2075`: `strictly_clr_locked_subset_summary` (`n = 19`) reuses the 24-segment `tel_h` aggregate for `adapter_self_expected_ce_ppl` and `mean_slot_kl` (while `wt103_*`, `conv256_*`, `rep3_rate`, and `adapter_self_realized_gen_ppl` are computed strictly on the 19 locked segments).

**Cleared to archive audit & commit Pilot K10 in `wt-platonic-bci-k6/`.**

