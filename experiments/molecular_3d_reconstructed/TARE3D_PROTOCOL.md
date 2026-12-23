# M3D-26 (`tare3d01`) · Commit-1b Frozen Confirmatory Protocol & Eligibility Ledger

- **Status:** Commit 1b — frozen AFTER the Commit-1a molecule-blind Colab L4 tare & multi-depth screen (`tare_screen_receipt.json`, SHA `bbf760788633a3f13b0e86ecb323ba8532813234f744f26ce84812be40508ea8`) and BEFORE mining a single new M3D-26 molecule.
- **Commit 1a Lock:** `920a9f19a01d9df8fb593eca73c0b3ba47113f75` (ZERO changes made to Commit 1a prompts, parser, tare algorithm, guardrails, or depth selection rules!).
- **Evidence Tier:** `HYPOTHESIS` (confirmatory execution pending) + `PRELIMINARY / EXPLORATORY` (archived molecule-blind screen diagnostics) + `PROVEN (Lean 4)` ([`lean/Tare3DClosure.lean`](lean/Tare3DClosure.lean), 13/13 theorems, `0 sorry`, `-DwarningAsError=true`, standard axioms only).
- **Source & Exclusion Lock:** [`tare3d_sources.json`](tare3d_sources.json) (`39,148` stereo-blind ECFP4 reference flat SMILES including `63/63`-seal recovered M3D-22 superseded R1–R3 anchors & all `1,200` M2D-L20 molecules; `4,315,013` `ik14` keys; `1,493,014` `multiring` scaffolds; all `120` non-development PubChem shards pinned in deterministic priority order `044..124` then `004..042`).

---

## 1. Molecule-Blind Screen Preflight & Production Determinism Receipt

Both frozen BF16 7B recipients passed fail-closed preflights AND exhibited **`0/129` permutation mismatches** and **`0/51` duplicate batch-position mismatches** across all `21/21` calibration runs (`13` Qwen, `8` OLMo-2):

| Model | Revision | Primary Cut | `zero_u_err` | `pre_assist_err` | `header_w_max` | `fc_tail_vs_full` | `const_norm_err` | Non-tie cache mm | Perm/Dup mm (all configs) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Qwen/Qwen2.5-7B-Instruct` | `a09a35458c` | 21 / 28 | `0.0` | `0.0` | `0.0` | `0.0` | `2.86e-6` | `0` | `0 / 0` (13/13) |
| `allenai/OLMo-2-1124-7B-Instruct` | `470b1fba1a` | 24 / 32 | `0.0` | `0.0` | `0.0` | `0.0` | `9.54e-7` | `0` | `0 / 0` (8/8) |

---

## 2. Frozen Screen-Derived Calibration Parameters & Eligibility Ledger

### 2.1 Confirmatory Holm-5 Gate Status (`m = 5` preserved; `α = 0.05`)

| Gate | Confirmatory Hypothesis | Screen Eligibility | Locked Parameters / Honest Disposition |
|---|---|---|---|
| **T1** | Prospective rescue of M3D-25 locked `ring_open` prompts + `2×3` routing matrix + `2×2` amplitude-by-taring factorial | **ELIGIBLE (`Qwen ∧ OLMo-2`)** | **Qwen `ring_open_1` (`cut21`, `α=0.75`):** `t_dyn = -0.734375`, `D_dyn = 1.265625`; `t_const = -0.859375`, `D_const = 1.140625`; `D_common_2x3 = 1.140625`. **OLMo-2 `ring_open_3` (`cut24`, `α=1.00`):** `t_dyn = -0.890625`, `D_dyn = 1.109375`; `t_const = -0.437500`, `D_const = 1.562500`; `D_common_2x3 = 1.109375`. |
| **T2** | Prompt-specific calibrated transfer to 4 brand-new ring open prompts (`ring_t2_0..3`) | **`UNAVAILABLE` (`p_T2 = 1.0`, `0/4` Qwen, `0/4` OLMo-2)** | Preserved honestly in Holm-5 (`p_T2 = 1.0`). All 4 prompts retained for descriptive evaluation (untared fallback, `generic_old_tare`, and secondary lexical `cis`/`trans` tracking). Screen diagnoses why: surface lead-in lock-in (`129/129` positive or bare lexical `cis`/`trans` failing strict geometric wording). |
| **T3** | Prompt-specific calibrated transfer to 4 brand-new chiral open prompts (`chiral_t3_0..3`, Qwen primary) | **`UNAVAILABLE` for 3-of-4 confirmatory gate (`p_T3 = 1.0`, `2/4` qualified on Qwen)** | Preserved honestly in Holm-5 (`p_T3 = 1.0`). Two new prompts qualified cleanly with **positive** tares opposite to `chiral_open_3` (`chiral_t3_0`: `t = +0.65625`, `D_t = 1.34375`; `chiral_t3_3`: `t = +1.046875`, `D_t = 0.953125`), while `chiral_t3_1` & `chiral_t3_2` stayed CW-locked (`0/129` neg). All 4 prompts evaluated descriptively on fresh `C_test` alongside `generic_old_tare` (`-1.109375`) and `shuffled_prompt_tare`! |
| **T4** | Reversed-view (`away from` vs `toward`) chiral sensitivity at shallowest qualifying depth (`Qwen cut14/18/21`; `OLMo-2 cut16/20/24`) | **`UNAVAILABLE` (`p_T4 = 1.0`, `0/6` bilateral at every depth on both models)** | Preserved honestly in Holm-5 (`p_T4 = 1.0`). **Crucial mechanistic finding from literal textual `R/S` positive control:** even with literal plain-text `R`/`S` and ZERO steering, BOTH Qwen (`0/6` bilateral, `mean Δ_away = +0.035`, `mean Δ_toward = +0.022`) AND OLMo-2 (`0/6` bilateral, `mean Δ_away = -0.017`, `mean Δ_toward = -0.015`) fail to invert turning polarity under `"away from"` vs `"toward"`. All 3 depths still evaluated descriptively on fresh `C_test`. |
| **T5** | Continuous Living Scale-Invariant CLR (`dK/dt ≠ 0`) environment switching `A₁ → C → A₂` (`T5a` mechanistic ∧ `T5b` functional) | **ELIGIBLE (CPU + `Qwen ring_open_1`, `OLMo-2 ring_open_3`, `Qwen chiral_open_3`)** | Exact continuous state carryover `x = (x_0, x_global, x_metric, x_normal, x_chiral)` with remainder-completing midpoint integrator and fixed environment-specific `L_ref = L_env(ones)`. Eligible downstream speech endpoints: Phase 3 (`A₂ → B_test`) on `Qwen ring_open_1` (`t = -0.734375`) & `OLMo-2 ring_open_3` (`t = -0.890625`); Phase 2 (`C → C_test`) on `Qwen chiral_open_3` (`t = -1.109375`, `D_t = 0.890625`). |

### 2.2 Locked Chiral Mechanistic Endpoint & Secondary Eligibility Ledger (Non-Confirmatory)

| Endpoint | Routing | Status | Frozen `t` | `D_t` | Notes |
|---|---|---|---:|---:|---|
| `Qwen chiral_open_3` (`α=1.25`) | `dyn_post_only` | **QUALIFIED** | `-1.109375` | `0.890625` | Used for T5 Phase 2 speech, `C_test_ind` + `C_test_mirror` + `C_test_rep2` + cliff diagnostics, and `generic_old_tare` reference for T3. |
| `Qwen chiral_open_3` (`α=1.25`) | `const_post_only` | `UNAVAILABLE` | `—` | `—` | `t_cand = -1.515625` failed guardrail `|t| <= 1.5` cleanly (honest guardrail refusal; no zero-offset substitution). |
| `Qwen ring_direct_2` (`α=0.75`) | `dyn_post_only` | `UNAVAILABLE` | `—` | `—` | `129/129` locked on `"cis"` across `[-2, +2]`. |
| `OLMo-2 chiral_open_3` (`α=1.25`) | `dyn_post_only` | `UNAVAILABLE` | `—` | `—` | `129/129` locked on `"clockwise"` across `[-2, +2]`. |
| `OLMo-2 ring_direct_2` (`α=0.75`) | `dyn_post_only` | **QUALIFIED** | `+0.390625` | `1.609375` | Evaluated as secondary diagnostic verifying M3D-25 `G2` winner under taring. |

---

## 3. Exact Confirmatory Decision Rules for Eligible Gates (`T1` & `T5`)

For every gate `g`, deterministic hygiene failure forces `p_g = 1.0`. Within each eligible gate, intersection-union takes `p_g = max_j p_{g,j}`. Holm-Bonferroni is applied ONCE across all 5 fixed slots `{T1, T2 (=1.0), T3 (=1.0), T4 (=1.0), T5}` at familywise `α = 0.05`.

### Gate T1 (`Qwen ring_open_1` ∧ `OLMo-2 ring_open_3` on fresh `B_test`)
For EACH recipient (`qwen` and `olmo2`), compute one-sided p-values for every required component:
1. Absolute thresholds (exact component Bernoulli-KL): `both_correct > 0.50`, `exact_acc > 0.65`, `pair_disc > 0.65`.
2. Paired improvement over **amplitude-matched untared** `d_t(s)` AND **historical uncapped** `α s` (exact one-sided discordant-pair binomial test on `both_correct`).
3. Paired improvement over `blind_2d`, `metric_ratio`, and `tare_only` (exact one-sided discordant-pair binomial test on `both_correct`).
4. Correspondence randomization: verify exact deterministic match against `4` real GPU reassignment arms (`reassign_0..3`), then require one-sided `9,999`-draw exact stratified CPU randomization test on `both_correct` (`p_rand`).
5. Swap reversal: require observed `swap pair_disc < 0.50` AND one-sided Bernoulli-KL on `1 - swap_pair_disc > 0.50` AND positive reversed-pair rate (`both_reversed > 0.50` via Bernoulli-KL).
6. Pooled `r6` rescue (`r6_12 ∪ r6_13 ∪ r6_14`): `both_correct > 0.50` (Bernoulli-KL) AND paired gain over `d_t(s)` (exact discordant-pair binomial) AND positive observed paired gain in **every** individual `r6` cell (`r6_12, r6_13, r6_14` deterministic breadth condition).
7. Deterministic parsing & conflict hygiene: `neg_parsed >= 0.80`, `pos_parsed >= 0.80`, `conflict <= 0.05`, `blind_2d both_correct == 0.0`, `tare_only both_correct == 0.0`.
8. `p_T1 = max(p_T1_qwen, p_T1_olmo2)`.

### Gate T5 (`T5a` Mechanistic ∧ `T5b` Functional on `A₁ → C → A₂`)
- **`T5a` (Mechanistic — deterministic certification required before `T5b`):**
  - Exact horizon `|t_elapsed - 128.0| < 1e-9` across all 3 phases (`phase1_A1`, `phase2_C`, `phase3_A2`).
  - Budget conservation `max_budget_err < 1e-8`, strict interior positivity `min_amp > 1e-4`, nominal-vs-refined agreement `refine_dx_inf < 1e-2` & `refine_dF < 1e-2`.
  - Positive within-phase capital ascent `delta_F_within > 0` in all 3 phases.
  - Meaningful continuous bidirectional reallocation on BOTH switches without resets:
    - Switch 1 (`A₁ → C`): `w_chiral(phase2_end) > w_chiral(phase1_end) + 0.05` AND `w_normal(phase2_end) < w_normal(phase1_end) - 0.05`.
    - Switch 2 (`C → A₂`): `w_normal(phase3_end) > w_normal(phase2_end) + 0.05` AND `w_chiral(phase3_end) < w_chiral(phase2_end) - 0.05`.
- **`T5b` (Functional — held-out CPU MSE + downstream tared speech):**
  - **CPU molecular precision:** On BOTH switched phases (`phase2_C → C_test` and `phase3_A2 → B_test`), `living_clr_cont` must beat BOTH `prev_env_frozen` AND `static_uniform` AND `static_live_lambda_matched` on held-out pair MSE (bounded-mean/sign-flip component test on per-pair MSE reduction `MSE_ctrl - MSE_live > 0`, AND report integrated transient regret over `[0, 128]` plus `availability_matched_static`, `kta_static`, `direct_single_channel`, `restarted_living_clr`, `shadow_initial_gradient`, `shuffled_cal`!).
  - **Downstream tared speech:** On eligible speech endpoints (`phase2_C`: `Qwen chiral_open_3`; `phase3_A2`: `Qwen ring_open_1` ∧ `OLMo-2 ring_open_3`), require `living_clr_cont` to beat `prev_env_frozen` AND `static_live_lambda_matched` on `both_correct` (exact discordant-pair binomial test). (Honest ceiling risk predeclared per Astra §10.3: if taring brings both living and static speech to a near-100% ceiling so downstream speech shows parity while CPU molecular MSE improves, `T5b` honestly records null on downstream speech and reports the exact precision-vs-speech dissociation!).
  - `p_T5 = 1.0` if `T5a` fails; else `max` over all `T5b` sub-tests.

---

## 4. Mandatory Mechanistic & Secondary Diagnostics (Reported in Full)

1. **`2 × 3` routing-by-offset matrix (`D0, DD, DC, C0, CD, CC`)** on `Qwen ring_open_1` (`D_common = 1.140625`) & `OLMo-2 ring_open_3` (`D_common = 1.109375`), directly testing the threshold-shift explanation of M3D-25's `-31.11 pp` OLMo-2 inversion.
2. **`2 × 2` amplitude-by-taring factorial** (`{untared, tared} × {continuous d_t(s), sign_only d_t(sign(s))}`) + `local_plane` + `mag_shuf` + Cremer–Pople puckering `Q` stratification on `B_test`.
3. **Six mandatory cliff-sensitivity & independent-conformer audits:**
   - `100%` exact mirror `(X, JX)` identity (`(-x, y, z)`) on `C_test_mirror` for `e3_mirror_blind` & `blind_2d` under taring (`Qwen chiral_open_3`, `chiral_t3_0`, `chiral_t3_3`).
   - Full `C_test_ind` null decomposition (`both_correct`, `both_reversed`, partner-difference quantiles).
   - Noise attenuation sweep `ε ∈ {0, 0.01, 0.05, 0.10, 0.25, 1.0}` on fixed balanced 60-pair (`120`-mol) subsets for ring (`nb_live`, `metric_ratio`, `blind_2d`, `reassign_0`) and chiral (`chiral_live`, `e3_mirror_blind`, `reassign_0`).
   - Tare perturbation sweep `t ± 0.0625, t ± 0.125` without refitting on full `B_test` (Qwen & OLMo-2) and `C_test_ind` (Qwen).
   - Second-seed independent conformer replication (`C_test_rep2`, 60 pairs) measuring sign & transcript reproducibility of `chiral_live` vs `e3_mirror_blind`.
   - Full raw vs RMS-normalized dose audit (`doses_lock.json`).
4. **Prompt-specific vs zero-screen transfer diagnostics on `T2` (`ring_t2_0..3`) & `T3` (`chiral_t3_0..3`)**: including `generic_old_tare` and `shuffled_prompt_tare`, plus secondary lexical (`cis`/`trans`) scoring on `T2`.
5. **Descriptive 3-depth `T4` evaluation** on fresh `C_test` (`Qwen cut14/18/21`, `OLMo-2 cut16/20/24`) + secondary `OLMo-2 ring_direct_2` (`t = +0.390625`).
