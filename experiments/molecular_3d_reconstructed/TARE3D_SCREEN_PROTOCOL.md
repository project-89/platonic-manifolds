# M3D-26 (`tare3d01`) · Commit-1a Molecule-Blind Calibration, Prompt Inventory & Design Lock

- **Status:** Commit 1a (locked BEFORE running any new LLM calibration call or scanning any molecular shards)
- **Evidence Tier:** `HYPOTHESIS` (empirical design) + `PROVEN (Lean 4)` ([`lean/Tare3DClosure.lean`](lean/Tare3DClosure.lean), 13 theorems, `0 sorry`, standard axioms only)
- **Co-Design Record:** [TARE3D_STAGE1_CODESIGN.md](TARE3D_STAGE1_CODESIGN.md) (`gpt-6.3-astra`, `xhigh`, `PROCEED WITH CORRECTIONS`; all P0 & P1 corrections incorporated below)
- **Scope:** Dual-7B frozen BF16 Instruct recipients (`Qwen/Qwen2.5-7B-Instruct` & `allenai/OLMo-2-1124-7B-Instruct`). Zero neural networks, zero model training, zero stereochemistry flags in molecular feature extraction.

---

## 1. Scientific Hypotheses & Holm-5 Confirmatory Family (`α = 0.05`, `m = 5` fixed)

M3D-26 tests five pre-registered hypotheses under a fixed Holm-5 family (`m = 5` never reduced; unavailable gates contribute `p = 1.0` and are reported explicitly):

| Gate | Confirmatory Hypothesis | Primary Recipients | Core Decision Requirement |
|---|---|---|---|
| **T1** | Prospective rescue of M3D-25 locked `ring_open` prompts via molecule-blind decoder calibration | `Qwen ∧ OLMo-2` | Absolute quality (`both_correct > 0.50`, `exact_acc > 0.65`, `pair_disc > 0.65`, per-class parsed `≥ 0.80`, conflict `≤ 0.05`), positive paired gain over BOTH amplitude-matched untared (`d_t(s)`) AND historical uncapped (`α s`), superiority over `blind_2d`, `metric_ratio`, `tare_only`, exact 9,999-draw stratified reassignment null, clean `swap` reversal (`pair_disc < 0.50` + reversed-pair signal), and pooled `r6` rescue (`both_correct > 0.50` + positive matched tare gain + positive observed gain in every `r6` cell). |
| **T2** | Prompt-specific molecule-blind calibrated transfer to 4 prospectively fixed, unscreened-for-selection ring open prompts (`ring_t2_0..3`) | `Qwen ∧ OLMo-2` | All 4 prompts retained (unavailable prompts fall back to untared output with `0` tare gain). Equal-weighted component mean clears absolute & paired-gain gates over amplitude-matched untared, historical untared, and mandatory blind/reassignment controls; `≥ 3/4` prompts qualify & meet descriptive quality/improvement floors + conservative 3-of-4 partial-conjunction `min(1, 2 p_(3))`. |
| **T3** | Prompt-specific molecule-blind calibrated transfer to 4 prospectively fixed, unscreened-for-selection chiral open prompts (`chiral_t3_0..3`) | `Qwen` primary | All 4 prompts retained on independent conformers `C_test_ind`; component mean clears absolute & paired-gain gates over `d_t(s)`, `α s`, `e3_mirror_blind`, `blind_2d`, `tare_only`, and exact 9,999-draw reassignment null; `≥ 3/4` prompts qualify + `min(1, 2 p_(3))`; exact `100%` mirror identity verified on `(X, JX)` for `e3_mirror_blind` & `blind_2d`. |
| **T4** | Reversed-view (`away from` vs `toward`) chiral sensitivity at a prospectively selected depth | Molecule-blind eligible recipients | Separate away-calibrated atlas per depth (`Qwen: cut14, 18 [64.29%], 21`; `OLMo-2: cut16, 20, 24`). Fixed `α = 1.25` and the exact 6 locked M3D-25 reversal slots (`ch_rv1..6`). Select shallowest qualifying depth (`≥ 4/6` bilateral reversals with `|c| > 0.05`) BEFORE touching molecules. Confirm strict bilateral reversal `1{y c_away > δ ∧ y c_toward < -δ}` on fresh `C_test` (zero separate away/toward tares!). Includes unpatched literal textual `R/S` positive control. |
| **T5** | Continuous Living Scale-Invariant CLR (`dK/dt ≠ 0`) environment switching (`A₁ → C → A₂`) | CPU ∧ predeclared eligible speech endpoints | Compound gate **`T5a (mechanistic) ∧ T5b (functional)`**: exact continuous state carryover `x = (x_0, x_global, x_metric, x_normal, x_chiral)` with NO resets or artificial floors at switches, remainder-completing midpoint integrator, conserved budget, positive amplitudes, correct bidirectional reallocation, AND held-out functional superiority (molecular MSE + downstream speech) over frozen prior-attractor, `static_uniform`, `static_live_lambda_matched`, `kta_static`, `direct_single_channel`, `restarted_living_clr`, `shadow_initial_gradient`, and `shuffled_cal`. |

---

## 2. Locked Molecule-Blind Tare Calibration Algorithm (`tare3d_engine.py` & `tare3d_screen.py`)

Operates directly in actual field-multiplier coordinates `u = α * s_mol` (`alpha = 1.0` in the unified production greedy cached decoder `generate_production_doses`, exact `BATCH_SIZE = 60`, `MAX_NEW_TOKENS = 28`, locked `speak3d_parser.py`). Terminology: **text-supervised, molecule-blind decoder calibration** (indexed immutably by `(model, revision, cut, atlas, prompt, lead_in, routing, decoder)`).

1. **Primary uniform grid:** `129` exact dyadic scalars `u ∈ [-2.0, +2.0]` with spacing `1/32 = 0.03125` (including `0.0`), executed in `3` production 60-row tiles with `51` deterministic duplicate-dose rows from tiles 0–1 embedded in tile 3's trailing slots to audit batch-position stability.
2. **Row-permutation repeat:** Execute the same `129` points under deterministic permutation (`seed = 20260326`) to audit batch-order invariance.
3. **Transition center (non-monotone-safe):** Require BOTH `"negative"` and `"positive"` verdicts (NEVER flip atlas polarity!). Define:
   $$L = \max\{u : \operatorname{parse}(u) = -1\}, \qquad R = \min\{u : \operatorname{parse}(u) = +1\}, \qquad t = \frac{L + R}{2}.$$
   Narrow non-monotone overlap (`L > R`) is permitted when confined inside the transition zone.
4. **Guardrails:** Require `|t| ≤ 1.5` and `|L - R| ≤ 0.375`.
5. **Clean flanks & contradiction rejection:** Require `100%` `"negative"` on `[t - 0.50, t - 0.1875]`, `100%` `"positive"` on `[t + 0.1875, t + 0.50]`, `0` contradictory polarity outside `[t - 0.1875, t + 0.1875]`, and `100%` flank verdict agreement across both the row-permutation repeat and duplicate-position audit. Remote unparsed tails (`u < t - 0.50` or `u > t + 0.50`) are logged separately.
6. **Independent validation (NO recentering):** Evaluate frozen `t` on the `128`-point staggered half-grid `[-2 + 1/64, ..., 2 - 1/64]` (step `1/32`) plus `4` fixed probes at `t ± 0.25` and `t ± 0.50`. Require `4/4` fixed probes clean, `100%` clean staggered flanks `[t - 0.50, t - 0.1875]` and `[t + 0.1875, t + 0.50]`, and `0` contradictory polarity outside `[t - 0.1875, t + 0.1875]`.
7. **Fail-closed archival:** If any check fails, declare `UNAVAILABLE` and preserve the complete failed trace verbatim.

---

## 3. Symmetric Centered Clipping, Causal Controls & Secondary Diagnostics

- **Symmetric centered clipping (`U = 2.0`):** `D_t = U - |t|`, `d_t(s) = clip(α s, -D_t, +D_t)`, `u_t(s) = t + d_t(s)`, exact swap `u_swap(s) = t - d_t(s)`.
- **Three continuous conditions (isolating translation vs amplitude budget):**
  1. Historical untared: `α s`
  2. Amplitude-matched untared: `d_t(s)`
  3. Tared: `t + d_t(s)`
- **Baseline naming:** True zero-intervention is `unpatched`; zero-molecule tared baseline (`u = t`) is `tare_only`.
- **`2 × 3` routing-by-offset matrix (`D0, DD, DC, C0, CD, CC`)** on locked ring prompts (`Qwen ring_open_1`, `OLMo-2 ring_open_3`) and locked chiral prompt (`Qwen chiral_open_3`) with common symmetric budget `D = U - max(|t_dyn|, |t_const|)` and effective-scalar-signed constant intervention `F_C(h, u) = (u * ||v_rest(h)||) * c_hat`.
- **`2 × 2` amplitude-by-taring factorial (`{untared, tared} × {continuous d_t(s), sign_only d_t(sign(s))}`)** plus `local_plane`, `mag_shuf`, and post-inclusion Cremer–Pople puckering observables on `B_test`.
- **Genuine zero-screen transfer & shuffled-offset controls (secondary on T2 & T3):** Apply the old locked prompt's `t` directly to the 4 new prompts without reading their calibration traces (`generic_old_tare`), plus a shuffled-offset control across prompts (`shuffled_prompt_tare`).
- **Six mandatory cliff-sensitivity & independent-conformer audits:** (1) `100%` exact mirror `(X, JX)` identity (`(-x, y, z)`), (2) `C_test_ind` null decomposition (`both_correct`, `both_reversed`, partner-diff distribution), (3) noise attenuation `ε ∈ {0, 0.01, 0.05, 0.10, 0.25, 1.0}` on fixed balanced subset, (4) tare perturbation `t ± 0.0625, t ± 0.125` without refitting, (5) second-seed independent conformer replication on fixed subset, (6) full raw vs RMS-normalized audit.
- **Secondary eligibility ledger (non-confirmatory):** Track whether molecule-blind taring unlocks `Qwen ring_direct_2`, `OLMo-2 chiral_open_3`, and `OLMo-2 ring_direct_2`.

---

## 4. Cohort Integrity & Supply Ladder (Locked Pre-Scan)

- **Historical exclusion recovery:** Recover ALL missing anchor structures from M3D-22 superseded R1–R3 cohorts (`988 / 66 / 30` missing anchor signatures; `1,022` union) via parameterized anchor recovery, verify split seals, and merge with inherited M3D-25 historical fingerprints (`36,013`), M3D-25 final (`+540`), M3D-25 rejected R1 (`+31`), M2D-L20 (`+1,200`), and M3D-22 superseded R1–R3 pair manifests (`+352`). Maintain **global** `used_ik14`, `used_mr`, and stereo-blind Morgan-r2-2048 (`Tanimoto < 0.40`) restrictions across EVERY split and ring cell.
- **Shard provenance & deterministic priority order:** Lock all `120` non-development PubChem shards (`119,431,215` records; excluding permanent dev shards `001–003, 043`), scanning **`044–124` first, then `004–042` if needed** — accurately described as *"fresh structurally excluded molecules from previously scanned source shards"*.
- **Locked cohort supply ladders (zero weakening of chemistry or historical exclusions):**
  - `A_cal` (acyclic alkenes, zero nonaromatic rings): target `120` (disjoint `A₁ = 60, A₂ = 60` for `T5` switching if `120` achieved; else ladder `90 → 60` with explicit return-to-`A₁` diagnostic!).
  - `B_test` (5 ring cells `r5_12, r5_13, r6_12, r6_13, r6_14`): target `180` (`36/cell`), fallback ladder `36 → 30 → 24` per cell (`180 → 150 → 120`).
  - `C_cal` (chiral single-center, exact `rdCIPLabeler`, unique potential stereo, genuine 4-coord + explicit `(-x, y, z)` mirror): target `120` (ladder `120 → 90 → 60`).
  - `C_test`: target `180` (ladder `180 → 150 → 120`).

---

## 5. Statistical & Formal Verification Contract

- **Independent units:** Collapse all prompts, conformers, mirrors, perturbations, and environment revisits to parent structural components (verified post-selection).
- **Exact tests:** Binary `both_correct` paired contrasts use one-sided exact discordant-pair binomial test; bounded averaged differences `Δ_i ∈ [-1, 1]` use conservative Bernoulli-KL on `(1 + Δ_i)/2` vs `0.50`; correspondence randomization verifies exact deterministic match against `4` real GPU reassignment arms then runs **`9,999` exact stratified CPU permutations** over archived transcripts; partial conjunction 3-of-4 uses `min(1, 2 p_(3))`; intersection-union gate takes `p_g = max_j p_{g,j}` (forced to `1.0` if deterministic hygiene fails); Holm-5 applied once across `T1..T5`.
- **Lean 4 formal companion:** [`lean/Tare3DClosure.lean`](lean/Tare3DClosure.lean) (`13` theorems, `0 sorry`, `-DwarningAsError=true`, standard axioms only).
