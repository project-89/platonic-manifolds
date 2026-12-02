# EXP-NEXT-21 (CONV-027, v1.0.1) — Confirmatory Findings Report

**Title:** Continual Free-Running Inner Monologue, Zero-`argmax` Physical Voluntary Mouth Gate, and Direct `FoldCoreArchive` (Protocol 5 / Organ 12) Sleep Consolidation with Pure-NumPy Sparse Tier-2 NPD Cross-Day Reawakening  
**Date:** 2026-12-02  
**Provenance & Lock:** Frozen JSON `results/exp_next_21_continual_thought_and_sleep_results.json` (SHA-256 prefix `f149fed36172928f`, `git_dirty_pre=False`, `git_dirty_post=False`, `platonic-manifolds @ 31ea6d4`, `zero_nn v0.16.0`, `Foundation @ 8efd6379d` read-only `zero_writes=True`, `coherence-compression @ 7360afc65` read-only `zero_writes=True`, `20` blind folds in `55.71 s` on CPU64 `--workers 6`); direct forensic replays verified Fold 17 F1 `50K` `0.9778` (`88/90`) equals the noiseless exact-state `P_mouth` ceiling (`88/90`, zero trajectory error), Fold 13 F3 Day-1 `0.8673` reflects `14/16` exact cold hits + `2/16` (`idx=24, 66`) `top_k_pages=4` cold-page misses, and `Pi-A` Day-1 vs `Pi-B` Portable $O(64)$ Vault recall matches to `max_abs_diff = 0.000e+00` across all `20` folds.  
**Core Scientific Framing:** *No AI, No Neural Networks, All Physics / Math / Geometry.* Every result measures continuous-time Stuart-Landau resonant oscillator dynamics, isometric $SO(12)$ gauge transport, analytical linear/spectral geometry, and pure-physics two-tier archival folding (`FoldCoreArchive v0.2.2`) with zero neural weights, zero backpropagation, and zero ML frameworks.

---

## 1. Executive Summary & Headline Verdict

- **Confirmatory Outcome:** **`9 / 9` Pre-Registered Holm-3 IUT Hypotheses PASS** with **`37 / 37` unanimous `20 / 20` blind fold wins** across all three families (every hypothesis binding `p_raw = 1.907e-06`, `p_holm = 5.722e-06`).
- **Hard Physical Invariants (Fail-Closed):** Populated slow `I_outer` registers (`min_f1_outer_in_use = 4`, `min_f3_outer_in_use = 4`) suffered **exact `0.0` drift** across every inner monologue tick (`max_f1_outer_drift = 0.0`), every night of sleep consolidation (`max_f3_cycle_outer_drift = 0.0`), every cold paging barrier (`max_f3_paging_outer_drift = 0.0`), and every wire check (`max_f3_wire_drift = 0.0`); isometric $SO(12)$ reflexive self-loop norm error stayed at **`2.220e-16`** (`< 1e-12`).
- **Strict Pure-NumPy & Zero-`argmax` Runtime Audit:** Literal **`0` violations** across all **`5,009` upstream lines** (`d437_body.py`: `2,701`; `foldcore_vault.py`: `1,959`; `portable_o_d_codec.py`: `349`), `PureNumPyCSC`, and all `12` physical functions in `zero_nn/continual_thought_and_sleep.py` (`0` `scipy`, `0` ML/DL, `0` `pickle`, `0` bare `assert`).
- **Cryptographic Seed Hygiene:** `1,317 / 1,317` exact coverage (`0` rogue seeds), `0` overlap across `dry_run_v21` (`165`), `confirmatory_20fold_v21` (`1,317`), `EXP-NEXT-17` (`8,636`), `EXP-NEXT-18` (`54,634`), `EXP-NEXT-19` (`2,870`), and `EXP-NEXT-20` (`3,622`).

---

## 2. Complete Holm-3 IUT Confirmatory Table (`9 / 9` PASS, `37 / 37` Subtests `20 / 20`)

| ID | Fam | Conjunction Subtest | Treatment | Control | Mean Diff [95% CI] | Floor | Wins | `p_raw` | `p_holm` (Hyp) | Verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| **H1a** | F1 | `s6_vs_lin` | `+1.0000` | `+0.2555` | `+0.7445` `[+0.7321, +0.7576]` | `0.50` | `20/20` | `1.907e-06` | `5.722e-06` | **PASS** |
|  |  | `s6_vs_hold` | `+1.0000` | `+0.1153` | `+0.8847` `[+0.8768, +0.8924]` | `0.50` | `20/20` | `1.907e-06` |  |  |
|  |  | `s6_vs_rw` | `+1.0000` | `+0.0415` | `+0.9585` `[+0.9518, +0.9650]` | `0.50` | `20/20` | `1.907e-06` |  |  |
| **H1b** | F1 | `s6_50k_vs_lin` | `+0.9956` | `+0.0967` | `+0.8989` `[+0.8894, +0.9072]` | `0.70` | `20/20` | `1.907e-06` | `5.722e-06` | **PASS** |
|  |  | `s6_50k_vs_hold` | `+0.9956` | `+0.0000` | `+0.9956` `[+0.9928, +0.9983]` | `0.70` | `20/20` | `1.907e-06` |  |  |
|  |  | `s6_50k_vs_rw` | `+0.9956` | `+0.0033` | `+0.9922` `[+0.9878, +0.9961]` | `0.70` | `20/20` | `1.907e-06` |  |  |
| **H1c** | F1 | `ood_0lit_vs_open` | `+1.0000` | `+0.0000` | `+1.0000` `[+1.0000, +1.0000]` | `0.85` | `20/20` | `1.907e-06` | `5.722e-06` | **PASS** |
|  |  | `ood_0lit_vs_lin` | `+1.0000` | `+0.0000` | `+1.0000` `[+1.0000, +1.0000]` | `0.85` | `20/20` | `1.907e-06` |  |  |
| **H2a** | F2 | `auroc_s6_vs_lin` | `+1.0000` | `+0.8689` | `+0.1311` `[+0.1150, +0.1460]` | `0.08` | `20/20` | `1.907e-06` | `5.722e-06` | **PASS** |
|  |  | `auroc_s6_vs_shuf` | `+1.0000` | `+0.4983` | `+0.5017` `[+0.4973, +0.5059]` | `0.35` | `20/20` | `1.907e-06` |  |  |
| **H2b** | F2 | `prec_vs_always` | `+1.0000` | `+0.4537` | `+0.5463` `[+0.5331, +0.5588]` | `0.35` | `20/20` | `1.907e-06` | `5.722e-06` | **PASS** |
|  |  | `prec_vs_rand` | `+1.0000` | `+0.4517` | `+0.5483` `[+0.5363, +0.5600]` | `0.35` | `20/20` | `1.907e-06` |  |  |
|  |  | `prec_vs_lin_on_s6` | `+1.0000` | `+0.7683` | `+0.2317` `[+0.2033, +0.2617]` | `0.15` | `20/20` | `1.907e-06` |  |  |
|  |  | `prec_vs_lin` | `+1.0000` | `+0.6283` | `+0.3717` `[+0.3383, +0.4050]` | `0.15` | `20/20` | `1.907e-06` |  |  |
|  |  | `util_vs_always` | `+0.3750` | `-0.0925` | `+0.4675` `[+0.4425, +0.4913]` | `0.25` | `20/20` | `1.907e-06` |  |  |
|  |  | `util_vs_rand` | `+0.3750` | `-0.0362` | `+0.4112` `[+0.4023, +0.4198]` | `0.25` | `20/20` | `1.907e-06` |  |  |
|  |  | `util_vs_lin_on_s6` | `+0.3750` | `+0.2013` | `+0.1738` `[+0.1525, +0.1950]` | `0.10` | `20/20` | `1.907e-06` |  |  |
|  |  | `util_vs_lin` | `+0.3750` | `+0.0962` | `+0.2787` `[+0.2538, +0.3038]` | `0.10` | `20/20` | `1.907e-06` |  |  |
|  |  | `util_vs_never` | `+0.3750` | `+0.0000` | `+0.3750` `[+0.3750, +0.3750]` | `0.25` | `20/20` | `1.907e-06` |  |  |
| **H2c** | F2 | `surp_vs_silent` | `-0.1765` | `-11.9841` | `+11.8076` `[+11.4576, +12.1236]` | `4.00` | `20/20` | `1.907e-06` | `5.722e-06` | **PASS** |
|  |  | `surp_vs_always` | `-0.1765` | `-7.5563` | `+7.3798` `[+7.1745, +7.5811]` | `4.00` | `20/20` | `1.907e-06` |  |  |
|  |  | `surp_vs_rand` | `-0.1765` | `-7.5706` | `+7.3941` `[+7.1910, +7.5879]` | `4.00` | `20/20` | `1.907e-06` |  |  |
|  |  | `surp_vs_lin_on_s6` | `-0.1765` | `-4.2083` | `+4.0318` `[+3.5698, +4.5272]` | `1.50` | `20/20` | `1.907e-06` |  |  |
|  |  | `surp_vs_lin` | `-0.1765` | `-5.1820` | `+5.0055` `[+4.7895, +5.2444]` | `1.50` | `20/20` | `1.907e-06` |  |  |
| **H3a** | F3 | `sleep_vs_nosleep` | `+0.9919` | `+0.4435` | `+0.5484` `[+0.5366, +0.5603]` | `0.40` | `20/20` | `1.907e-06` | `5.722e-06` | **PASS** |
|  |  | `sleep_vs_wipe` | `+0.9919` | `+0.2500` | `+0.7419` `[+0.7362, +0.7468]` | `0.55` | `20/20` | `1.907e-06` |  |  |
|  |  | `sleep_vs_corrupt` | `+0.9919` | `+0.2505` | `+0.7414` `[+0.7332, +0.7494]` | `0.55` | `20/20` | `1.907e-06` |  |  |
| **H3b** | F3 | `rmeta_vs_perm` | `+0.9923` | `+0.5763` | `+0.4160` `[+0.3885, +0.4411]` | `0.25` | `20/20` | `1.907e-06` | `5.722e-06` | **PASS** |
|  |  | `rmeta_vs_unc` | `+0.9923` | `+0.5680` | `+0.4243` `[+0.3978, +0.4502]` | `0.25` | `20/20` | `1.907e-06` |  |  |
|  |  | `cue_vs_lin_raw` | `+0.9097` | `+0.4223` | `+0.4874` `[+0.4709, +0.5059]` | `0.30` | `20/20` | `1.907e-06` |  |  |
|  |  | `cue_vs_lin_orth` | `+0.9097` | `+0.5059` | `+0.4038` `[+0.3890, +0.4189]` | `0.20` | `20/20` | `1.907e-06` |  |  |
|  |  | `cue_vs_perm` | `+0.9097` | `+0.1381` | `+0.7716` `[+0.7466, +0.7978]` | `0.50` | `20/20` | `1.907e-06` |  |  |
|  |  | `cue_vs_direct_q4` | `+0.9097` | `+0.0085` | `+0.9012` `[+0.8802, +0.9236]` | `0.50` | `20/20` | `1.907e-06` |  |  |
| **H3c** | F3 | `cold_val_vs_lin_orth` | `+0.8599` | `+0.3017` | `+0.5581` `[+0.5130, +0.6014]` | `0.20` | `20/20` | `1.907e-06` | `5.722e-06` | **PASS** |
|  |  | `cold_val_vs_lin_raw` | `+0.8599` | `+0.0585` | `+0.8014` `[+0.7668, +0.8373]` | `0.50` | `20/20` | `1.907e-06` |  |  |
|  |  | `cold_val_vs_perm` | `+0.8599` | `+0.0128` | `+0.8471` `[+0.8148, +0.8796]` | `0.50` | `20/20` | `1.907e-06` |  |  |
|  |  | `cold_val_vs_direct_q4` | `+0.8599` | `+0.0031` | `+0.8568` `[+0.8219, +0.8888]` | `0.50` | `20/20` | `1.907e-06` |  |  |

---

## 3. Family-by-Family Scientific Results & Physical Mechanisms

### Family 1 — 15-Step Continual Free-Running Inner Monologue & Non-Invasive `50,257`-Word Readout (`H1a, H1b, H1c`)

- **Sustained Zero-Input Trajectory (`H1a`):** Across `120` independent `15`-step autonomous thought chains (`1,800` free-running transitions with zero external input after a `14°`-perturbed seed and continuous `8°` internal thermal jitter), real unmodified `Foundation` Stage S6 `LivingMindS6Body` (`d437_body.py`) locked onto the exact attractor sequence with **`1.0000 ± 0.0000`** trajectory cosine (`min = 1.0000`, `1-lit` fraction = **`1.0000`**), crushing `linear_hebbian_chain` (`0.2555`, `diff = +0.7445`), `static_hold` (`0.1153`), and `random_walk` (`0.0415`).
- **Breaking the `5`-Word Ceiling `3×` on Full `50,257`-Word English (`H1b`):** Non-invasive Organ 4 open-vocabulary readout across all `15` free-running steps achieved **`0.9956 ± 0.0066`** top-1 accuracy over all `50,257` English words (`min = 0.9778` on Fold 17, `max = 1.0000`), crushing `linear_hebbian_chain` (`0.0967`), `static_hold` (`0.0000`), and `random_walk` (`0.0033`). Direct forensic replay of tail Fold 17 confirmed that the noiseless exact-state `P_mouth` readout ceiling on its `96` concepts in `R^64` is `88 / 90 = 0.9778` — identically matching `S6`'s `0.9778` (`0` trajectory-induced word errors).
- **Physical `0-lit` OOD Silence Abstention & Exact `0.0` `I_outer` Drift (`H1c`):** On `480` total unfamiliar $S^{63}$ OOD cues (`24`/fold × `3` steps), `S6` (`familiarity_gate=True`) halted cleanly in **`1.0000`** (`480 / 480`) complete 3-step `0-lit` silence versus **`0.0000`** for `open_ungated` and **`0.0000`** for `linear_hebbian_chain`, with **`max_f1_outer_drift = 0.0`** across all `4` populated slow `I_outer` registers and **`max_f1_self_norm_err = 2.220e-16`** on the overlapping-plane $SO(12)$ reflexive self-loop.

### Family 2 — Zero-`argmax` Physical Voluntary Mouth Gate: Silent Inner Monologue vs. Choosing to Speak Aloud (`H2a, H2b, H2c`)

- **Exact Certainty Separation on Identical Ground-Truth Labels (`H2a`):** Across `1,600` interleaved thought ticks (`80`/fold: `30` grounded `14°`, `25` 3-way conflicted blends, `25` OOD noise), the label-free physical certainty drive (`1-lit`, saturated power, capped settling speed `min(90 / max(t_stop, 20), 1.5)`) achieved **`AUROC = 1.0000 ± 0.0000`** (`1.0000` on all `20 / 20` folds!) on identical binary `is_grounded` labels, beating `linear_norm_conf` (`‖W_lin @ q‖`: `0.8689`, `diff = +0.1311`) and `shuffled_null` (`0.4983`). On the secondary `corr_open` diagnostic labels, `S6` drive also led `linear_norm_conf` (`0.9149` vs `0.8644`).
- **Zero-Hallucination Spoken Precision & Net Utility (`H2b`, Including Pure Gate-Only Control):** The continuous-time Stuart-Landau Voluntary Mouth oscillator (`voluntary_mouth_gate_ode`) opened to speak on **`30.0 / 80`** (`37.5%`, exact `30 / 80` on all `20` folds) ticks while keeping all `50 / 80` conflicted and OOD thoughts strictly silent inside the mind (still non-invasively readable via the open internal tap). Spoken `50,257`-word precision reached **`1.0000`** (`600 / 600`, `0` hallucinations) with net utility **`+0.3750`**, crushing:
  - `always_speak`: precision `0.4537`, utility **`-0.0925`** (negative net value from hallucinations!)
  - `rand_matched_gate` (exact `n_sp = 30`): precision `0.4517`, utility **`-0.0362`**
  - **Pure gate-only `linear_norm_on_s6`** (exact `n_sp = 30` gating S6's own open-recall vector `y_o`, zero recall confounding): precision **`0.7683`** (`diff = +0.2317`), utility **`+0.2013`** (`diff = +0.1738`)
  - `linear_matched_gate` (`W_lin @ q` gated by `‖W_lin @ q‖`): precision `0.6283`, utility `+0.0962`; `never_speak`: utility `+0.0000`.
- **Full-`50,257`-Word Surprisal Collapse (`H2c`):** Spoken utterances averaged **`0.1765 ± 0.1125` nats** versus **`11.9841` nats** on held-silent thoughts (`-11.8076` nats), **`7.5563` nats** (`always_speak`), **`7.5706` nats** (`rand_matched_gate`), **`4.2083` nats** (pure gate-only `linear_norm_on_s6`, `-4.0318` nats), and **`5.1820` nats** (`linear_matched_gate`). Restricting strictly to **known-target ticks (`gt_w >= 0`, excluding OOD)** yielded an even larger separation: spoken **`0.1765` nats** vs held-silent **`13.1434` nats** (`-12.9669` nats).

### Family 3 — 4-Day / 3-Night Direct `FoldCoreArchive v0.2.2` Sleep Consolidation + Pure-NumPy Sparse Tier-2 NPD Zero-Oracle Cross-Day Reawakening (`H3a, H3b, H3c`)

- **Matched-`M_fast = 192` 4-Day / 3-Night Sleep Consolidation (`H3a`):** Over `384` memories (`4` days × `96` = `2.0× M_fast`, daily cones `corr = 0.45`), docking sleep consolidation directly onto unmodified `coherence-compression` `FoldCoreArchive v0.2.2` (`radar_mode="centered_only"` Gate 3 default, `18` cold pages = `288` cold facts, `48 / 48` cold-unfold hits on Days 1–3 on every fold) achieved **`0.9919 ± 0.0123`** 4-day balanced recall (per-day means: `[0.9934, 0.9940, 0.9801, 1.0000]`), crushing:
  - `no_sleep_stay_awake` (exact same `M_fast = 192`, all `192` working hot): **`0.4435`** (per-day: `[0.7812, 0.8375, 0.0653, 0.0899]`; Days 3–4 collapse under slot crowding, `diff = +0.5484`)
  - `sleep_wipe_no_archive` (exact same `M_fast = 192`, no archive): **`0.2500`** (per-day: `[0.0000, 0.0000, 0.0000, 1.0000]`; Days 1–3 wiped)
  - `sleep_corrupted_archive` (intact Day 4 hot + within-day deranged cold values): **`0.2505`** (per-day: `[0.0032, -0.0049, 0.0037, 1.0000]`).
  - All `3` nights of sleep consolidation + paging preserved **`0.0` drift** on all `4` populated slow `I_outer` registers (`max_f3_cycle_outer_drift = 0.0`, `max_f3_paging_outer_drift = 0.0`, `max_f3_wire_drift = 0.0`).
- **Pure-NumPy Sparse CSC Tier-2 NPD Sleep Replay (`H3b`):** `PureNumPyCSC` (`0` `scipy`, `0` `argmax`/sort) compressed `B_12` (`2,048 × 128`, transient `2.10 MB` recruitment buffer = `16×` smaller than `33.55 MB` dense $J$) to mean **`370.6` nonzeros** (`0.14%` density, **`4,963 B`** live CSC bytes) + compact `J_22` (`131,072 B`) = **`136,035 B` (`~136.0 KB`) live steady-state sparse RAM — `246.7×` smaller** than `33.55 MB` dense $J$ (`min = 244.9×`, `max = 249.1×`). Non-circular Tier-2 Kuramoto synchronization reached **`R_meta = 0.9923`** vs isospectral `permuted_j22` (`0.5763`) and `uncoupled` (`0.5680`), while raw unsplit Day-1 cue reconstruction reached **`0.9097`** vs `linear_hebbian_raw` (`0.4223`), strong self-subtracted `linear_hebbian_orth` (`0.5059`), `permuted_j22` (`0.1381`), and `direct_q4` (`0.0085`).
- **100% Zero-Oracle Raw Unsplit Cross-Day Cold Archive Reawakening (`H3c`):** Passing raw unsplit `q_cold_reawakened` from a `10°`-noisy **Day-4-only** cue straight into real `FoldCoreArchive v0.2.2` (`18` cold pages = `288` cold facts, `check_hot_first=False`, ZERO oracle subspace splitting) unfolded the exact coupled **Day-1 Value** with **`0.8599 ± 0.0744`** cosine (`1-lit` cold unfold rate = **`0.9969`**), crushing `linear_hebbian_orth_foldcore` (`0.3017`, `diff = +0.5581`), `linear_hebbian_raw_foldcore` (`0.0585`), `permuted_j22_foldcore` (`0.0128`), and `direct_q4_foldcore` (`0.0031`).
- **Cross-Mind Pi-A -> Pi-B Portable $O(64)$ Vault Sync Diagnostic (`platonic-vault-v1`):** Exporting all `18` cold pages (`956,119 B` ≈ `956.1 KB`) from Mind A and importing into a fresh Mind B rotated by an independent Mezzadri-Haar $O(64)$ frame yielded **`0.9934`** Day-1 cold recall (`100.0%` `cold_unfold` across all `320` probes; **`1.0000` on `19 / 20` folds**, `0.8673` on Fold 13) with **`max_abs_diff = 0.000e+00`** relative to Mind A's own unrotated Day-1 cold recall across all `20` folds — exact zero-loss cross-mind memory portability. Direct replay of Fold 13 confirmed `14 / 16` exact `1.0000` cold hits plus `2 / 16` (`idx=24, 66`) `top_k_pages=4` `centered_only` cold-page misses replicated identically in both Mind A and Mind B.

---

## 4. Upstream Ecosystem Notes & Next-Contract Handoff (`LIVING_MIND_V01_INTEGRATION_CONTRACT.md` -> `v0.1.0-rc2`)

1. **Direct Protocol 5 / Organ 12 Convergence Confirmed:** `zero_nn v0.16.0` docks read-only onto both `Foundation @ 8efd6379d` (`LivingMindS6Body`, `d437_body.py`) and `coherence-compression @ 7360afc65` (`FoldCoreArchive v0.2.2`, `foldcore_vault.py`, `portable_o_d_codec.py`) with zero duplicate archive code, zero `scipy` inside core physics modules, zero `argmax`, and exact `0.0` `I_outer` drift.
2. **Small Upstream Observation for `Foundation` Stage S7 (`d438_body.py`):** In `d437_body.py:L1254-L1258`, `reset_working_registers_keep_gauge()` currently re-initializes all `self.M` rows (including `outer_mask`), whereas `FoldCoreArchive`'s `LivingMindArchiveAdapter._clear_hot_slice(slice(0, M_fast))` and `zero_nn.run_sleep_consolidation_cycle` explicitly restrict homeostatic fast resets to `[0:M_fast]` to guarantee exact `0.0` `I_outer` preservation. Restricting `reset_working_registers_keep_gauge()` to `slice(0, self.M_fast)` in Stage S7 (`d438_body.py`) will make `body.reset_working_registers_keep_gauge()` natively `I_outer`-safe as well.
3. **Ready for Standalone `project-89/living-mind` Rust + Lean Blueprint (`v0.1.0-rc2`):** With `PureNumPyCSC` (`~136.0 KB` live sleep replay), `voluntary_mouth_gate_ode`, `run_continual_inner_monologue`, and `FoldCoreArchive v0.2.2` (`956.1 KB` portable `platonic-vault-v1` with `0.000e+00` rotation loss across Mezzadri-Haar $O(64)$) all certified `9 / 9` Holm-3 IUT (`37 / 37` unanimous `20 / 20`), the unified Living Mind architecture is ready to merge into `LIVING_MIND_V01_INTEGRATION_CONTRACT.md v0.1.0-rc2` once `Foundation` Stage S7 lands.
