# Findings Report: `EXP-NEXT-18` (`CONV-024`, `v1.1.0`)

**Title:** *Causal Emergence of `C5` Self-Access via Reflexive `SO(12)` Self-Monitoring, 100%-Live Pure-Physics `O(256)` Autoregressive Multi-Token `50,257`-Word Speech, and Curvature-Preserving Homothety `C3'` Calibration in a Living Oscillator Mind*

- **Date:** `2026-12-02`
- **Frozen Receipt:** `results/exp_next_18_reflexive_c5_and_mouth_results.json` (`mode = confirmatory_20fold_v18`, `version = 1.1.0`, `zero_nn = 0.13.0`)
- **Pre-Registration:** `experiments/exp_next_18_reflexive_c5_and_multitoken_mouth/PREREGISTRATION_EXP_NEXT_18_EXEC.md` (`sha256[:16] = 497e691924d4466a`)
- **Benchmark Script:** `experiments/exp_next_18_reflexive_c5_and_multitoken_mouth/bench_exp_next_18_reflexive_c5_and_mouth.py` (`sha256[:16] = 354312ac526e1bf2`)
- **Pre-Run Lock Commit:** `platonic-manifolds @ 33e0ef4` (`dirty_pre = False`, `dirty_post = False`)
- **Read-Only `Foundation` Head:** `800f64df9` (`zero_writes_to_foundation = True`; `d433_body.py` `sha256[:16] = 56193cd21d89214a`)
- **Runtime:** `669.81 s` (`20` strictly blind folds, `6` deterministic CPU workers, pure NumPy + SciPy + `tokenizers`, zero neural networks, zero backpropagation, zero ML imports)

---

## 1. Executive Summary

- **Confirmatory Outcome:** **`8 / 9` directional Holm-3 IUT hypotheses PASS** (`9 / 9` `favorable_direction = True`) and **`21 / 21` mandatory audits PASS**.
- **Headline Scientific Results:**
  1. **Closed-Loop Adaptive Self-Repair (`H1a`, `PASS`, `p_holm = 2.38e-04`):** Reflexive `SO(12)` self-monitoring achieves **`99.08%`** spoken `50,257`-word accuracy (`18/20` folds at `100.00%`; `1.8893` nats) using `120.5` physical `C0` cleanups/fold — beating exact equal-budget `Sham_Feedback` (`92.42%`, `120.5` cleanups/fold, `rel_diff = 0.0000`, `19/0/1`), `Passive_Open_Loop` (`73.56%`, `20/0/0`), `Abelian_Reflexive` (`26.46%`, `20/0/0`), and `Random_Haar_Reflexive` (`25.60%`, `20/0/0`).
  2. **Label-Free Zero-`argmax` Metacognition (`H1b`, `PASS`, `p_holm = 5.72e-06`):** Pure inner-product self-confidence `-<e_clear - e_strain, z_self>` predicts above-median `50,257`-word ground-truth surprisal with **`AUROC = 0.7961`** (`AUROC_strain = 0.9990`), beating `0.50` chance, `Sham_Feedback` (`0.4225`), `Abelian_Reflexive` (`0.5040`), and `Random_Haar_Reflexive` (`0.5034`) **`20/0/0`** on every subtest (`Passive_Open_Loop` structural control = exact **`0.5000`**).
  3. **100%-Live Pure-Physics `O(256)` Autoregressive Multi-Token `50,257`-Word Speech (`H1c`, `PASS`, `p_holm = 5.34e-05`):** Fitted strictly on real live `LivingMindS2Body` training episodes (excluding `4` compositional tuples) with identical Wave-14 shrinkage (`shrink_lambda = 0.15`), single-equation `O(256)` Polar Procrustes achieves **`91.63%`** (`97.94%` tok acc) on unseen live seen-tuple states and **`38.61%`** (`86.75%` tok acc; `n_live_comp_heldout in [30, 76]`, median `49.5`, `0` degenerate folds) on strictly held-out unseen compositional live states across all `50,257` words until natural `' .'` `<EOS>` — decisively beating matched-shrinkage commuting `Abelian_SO2_128` (`36.68%` seen, `20/0/0`; `7.09%` comp, `17/0/3`) and `Static_Anchor_RI` (`0.00%`).
  4. **Causal Emergence of Conditional `C5` Self-Access (`H2b`, `PASS`, `p_holm = 0.0306`) & Genuine Live Out-of-Fold Closed-Loop `C5(b)` Behavioral Steering (`H2c`, `PASS`, `p_holm = 2.86e-05`):** Closing `EXP-NEXT-17`'s honest `C5` null, the reflexive `SO(12)` `SELF` sector achieves conditional **`dR2_cond = +0.0521`** (`R2_full = +0.4434` vs `R2_base = +0.3913`, `14/0/6` vs `0.0`, `10/20` individual `pass_a`; `18/0/2` vs `Passive`; `19/0/1` vs `Sham`, `Abelian`, and `Random_Haar`) AND drives **`+0.0170` nats** (median `+0.01730`, IQR `[+0.01313, +0.02188]`, mean `z = +17.15`, `18/20` folds `z > +7.5`, `19/0/1` vs `0.0` and all 3 active controls) of genuine out-of-fold live closed-loop `50,257`-word surprisal shift via physical `C0` cleanup while `Sham_Feedback` sits at exact zero-mean exchangeability (`-0.0005` nats; median `z = -0.68`, mean `z = +0.01`).
  5. **Honest Scoped Null on Undifferentiated `44D` Joint Ridge (`H2a`, `FAIL`, `p_holm = 0.6742`, `fav = True`):** Both `H2a` and `H2b` evaluate the exact same full model **`R2_full = +0.4434`** (`WORLD_32 + SELF_12 + OTHER_32 + AR_6`, vs `Passive R2_full = +0.3416`). `Reflexive_Closed_Loop` decisively beats **all four controls** on `H2a` (`+0.1018` vs `Passive`, `18/0/2`, `p = 1.68e-04`; `+0.1090` vs `Sham`, `19/0/1`, `p = 3.62e-05`; `+0.2005` vs `Abelian`, `20/0/0`; `+0.2267` vs `Random_Haar`, `20/0/0`), **but** misses the binding `active44_gt_zero` subtest (`+0.0148` over `OTHER_32 + AR_6` `R2_base = +0.4286`, `10/0/10`, `p = 0.6742`). Exact variance-dilution decomposition shows `Passive_Open_Loop`'s `-0.0870` single-penalty isotropic Ridge drop decomposes into **`-0.0371`** from adding the `32` orthogonal `WORLD` dimensions (`R2_base: +0.4286 -> +0.3915`; `-0.0373` on `Reflexive`) PLUS **`-0.0499`** from the `12` uncoupled `Passive_SELF` dimensions (`10` autonomous `SO(2)^5` clock dims + `2` frozen Plane-0 dims; `+0.3915 -> +0.3416`). Conditioning on `WORLD_32` in `H2b` removes `WORLD_32`'s `-0.0373` penalty symmetrically, allowing `SELF_12`'s `+0.1020` causal advantage over `Passive` to clear `0.0` (`+0.0521`, `p_holm = 0.0306`).
  6. **Full Co-Gated Anti-Spoofing (`H3a–H3c`, `3 / 3` `PASS`) & Curvature-Preserving Homothety `C3'_intrinsic` Calibration:** Non-Abelian holonomy (`G_hol = 2.8463`, loop closure `0.9550`), full-`50K` grounding (`1.9592` nats), and the composite co-gated index **`I_cogated = +0.02526`** (`14/6/0`, `p_holm = 1.22e-04`) defeat all controls (`Passive = +0.00054`, `Sham = +0.00002`, `Random_Haar = +0.00000`, `Abelian = 0.00000`, `Before_Empty = 0.00000`). All **`5 / 5`** pre-flight GoC calibration rulers PASSED, including the newly cured `C3'_intrinsic` ruler (`sphere_S2 K = 1.048, rho = 0.882` vs. `plane_R2 = 0.001`, `cylinder = 0.171`, `clifford_T2 = 0.156`).

---

## 2. Pre-Flight Calibration Rulers (`5 / 5` PASS) & Mandatory Audits (`21 / 21` PASS)

| Ruler | Matched Config | Positive Control | Negative / Flat Controls | Status |
|---|---|---|---|---|
| `C1'` (Exact VR $H_1$) | `dim=64, n_pool=360, n_sub=52, n_rep=5, n_null=15, min_pass=3` | Circle: `pass=True` (`4/5`, ratio `1.353`) | Gaussian: `pass=False` (`1/5`, ratio `0.746`) | **`PASS`** |
| `C2` (Looping/Winding) | `dim=64, min_lag=5, q=90` | Cycle: `pass=True` (`winding=3`) | Frozen+`1e-15`: `pass=False` (`segs=0`) | **`PASS`** |
| `C3a` (Fisher Holonomy) | `D=3` octant + `D=50,257` thin-QR | `D=3: 1.5708 rad`; `D=50K: 0.007053 rad` | `D=3: 2.48e-09 rad`; `D=50K: 0.00e+00 rad` | **`PASS`** |
| **`C3'_intrinsic` (Homothety)** | `dim=64, n_pts=360, k_nn=18, max_tri=1500` | `sphere_S2`: `K=1.048, rho=0.882` | `plane_R2`: `K=0.001`; `cyl`: `K=0.171`; `T2`: `K=0.156` (`all |K|<0.35, rho<0.40`) | **`PASS`** |
| `C5` (Self-Access) | `dim_own=12, dim_other=64, 6x60, lags=6` | Planted: `dR2=+0.696` (`pass_a=True`) | Decoupled: `dR2=-0.003` (`pass_a=False`) | **`PASS`** |

### Mechanical, Cryptographic & Physical Invariants (`21 / 21` Audits PASS)
- **Seed Discipline:** `49,628` confirmatory seeds enumerated, `37,142` unique runtime seeds drawn (`38,782` total draws), **`runtime_unenumerated_count = 0`**, **`overlap_dry_vs_conf = 0`**, **`overlap_vs_exp17 = 0`** (verified against `8,636` actual `EXP-NEXT-17` `confirmatory_v21` + `dry_run_v21` seeds).
- **Exact Lie-Group & Noether Precision:** `max_world_orth_err = 8.38e-15`, `max_world_det_err = 9.77e-15`, `max_self_orth_err = 4.16e-15`, `max_self_det_err = 3.89e-15`, `max_noether_norm_err = 5.11e-15`, `max_world_abelian_comm = 5.65e-15`, `max_o256_abelian_comm = 1.19e-13`, `max_o256_orth_err = 2.47e-13`, `max_orbit_mean_norm = 3.83e-10`.
- **100.00% Single-Lit Oscillator Coverage (`130,074` Total Live `LivingMindS2Body` Calls):**
  - All `query_recall` races: **`101,760 / 101,760` (`100.00%`)** (`fam1 = 24,000/24,000`, `fam2 = 43,200/43,200`, `aux_train_mouth = 5,760/5,760`, `aux_o256_train = 7,200/7,200`, `aux_fam3_c4 = 21,600/21,600`).
  - All `physical_c0_internal_cleanup` calls: **`28,314 / 28,314` (`100.00%`, `0` abstains)** (`fam1 = 10,636/10,636`, `aux_o256_train = 3,278/3,278`, `aux_fam2_c5b = 14,400/14,400`).
- **Zero-`argmax` AST & Vocabulary Coverage:** `d433_body.py` (`1612` lines) + all `7` physical helper callees: `0` violations; sole measured scored vocabulary size across all 3 families: **`[50257]`**.

---

## 3. Family 1 — Closed-Loop Self-Repair, Metacognitive AUROC & 100%-Live `O(256)` Speech (`3 / 3` PASS)

### 3.1 Per-Arm Ecological Closed-Loop Means (`20` Folds × `240` Steps = `4,800` Steps/Arm)

| Arm | Spoken `50K` Acc | Raw `50K` Acc | Spoken `50K` Surprisal (nats) | Label-Free `AUROC_high_err` | `AUROC_strain` | Mean `C0` Cleanups/Fold |
|---|---|---|---|---|---|---|
| `reflexive_closed` | **`99.08%`** | `98.40%` | `1.8893` | **`0.7961`** | `0.9990` | `120.5` |
| `passive_open` | **`73.56%`** | `73.56%` | `2.0071` | **`0.5000`** | `0.5000` | `0.0` |
| `sham_feedback` | **`92.42%`** | `91.94%` | `1.9260` | **`0.4225`** | `0.4548` | `120.5` |
| `abelian_reflexive` | **`26.46%`** | `27.10%` | `2.1028` | **`0.5040`** | `0.9257` | `141.2` |
| `random_haar_reflexive` | **`25.60%`** | `26.54%` | `2.1152` | **`0.5034`** | `0.8273` | `149.7` |

*(Fold-level note: `reflexive_closed` achieved `100.00%` spoken accuracy on `18/20` folds and `99.17%` on Fold 17, with its sole loss on Fold 7 [`82.50%` vs. `sham_feedback` `98.33%`] caused by an extreme-noise Voronoi basin slip; see Section 6.4.)*

### 3.2 100%-Live Pure-Physics `O(256)` Multi-Token `50,257`-Word Speech (`shrink_lambda = 0.15` Matched)

| Mouth Arm | Live Seen `5`-Tok Exact | Live Seen Tok Acc | Live Held-Out Comp `5`-Tok Exact | Live Held-Out Comp Tok Acc | Mean Live Seen / Comp Steps |
|---|---|---|---|---|---|
| `o256_na` | **`91.63%`** | `97.94%` | **`38.61%`** | `86.75%` | `187.8 / 52.2` |
| `o256_ab` | **`36.68%`** | `85.29%` | **`7.09%`** | `77.37%` | `187.8 / 52.2` |
| `o256_static` | **`0.00%`** | `19.65%` | **`0.00%`** | `19.21%` | `187.8 / 52.2` |

*(Per-fold held-out live compositional sample coverage across all `20` folds: `n_live_comp_heldout in [30, 76]`, median `49.5`, `0` degenerate folds, exact partition `n_live_seen + n_live_comp_heldout == 240` on `20/20` folds.)*

Representative Fold-0 `o256_na` live `50,257`-word utterances (zero candidate list, natural `' .'` `<EOS>`):
- `[live_heldout_unseen_compositional]` GT: `"clear south side up ."` -> Pred: `"clear east side up ."` (`exact=False`)
- `[live_seen_tuple]` GT: `"clear south side down ."` -> Pred: `"clear south side down ."` (`exact=True`)
- `[live_seen_tuple]` GT: `"clear south side down ."` -> Pred: `"clear south side down ."` (`exact=True`)
- `[live_seen_tuple]` GT: `"clear west side down ."` -> Pred: `"clear west side down ."` (`exact=True`)
- `[live_seen_tuple]` GT: `"clear west side down ."` -> Pred: `"clear west side down ."` (`exact=True`)
- `[live_heldout_unseen_compositional]` GT: `"unsure west side down ."` -> Pred: `"unsure west side down ."` (`exact=True`)
- `[live_heldout_unseen_compositional]` GT: `"unsure east side up ."` -> Pred: `"unsure east side up ."` (`exact=True`)
- `[live_heldout_unseen_compositional]` GT: `"unsure west side down ."` -> Pred: `"unsure west side down ."` (`exact=True`)

### 3.3 Family 1 Holm-3 IUT Hypothesis Subtests

#### `PASS` — `H1a_adaptive_self_repair_beats_passive_sham_abelian_random_IUT` (`p_raw = 2.38e-04`, `p_holm = 2.38e-04`, `binding = acc_vs_sham`)
| Subtest | Mean Diff | 95% Bootstrap CI | W / T / L | Exact Wilcoxon `p` |
|---|---|---|---|---|
| `acc_vs_passive` | `+0.25521` | `[+0.21042, +0.30208]` | `20/0/0` | `1.91e-06` |
| `acc_vs_sham` | `+0.06667` | `[+0.02479, +0.10938]` | `19/0/1` | `2.38e-04` |
| `acc_vs_abelian` | `+0.72625` | `[+0.68854, +0.76354]` | `20/0/0` | `1.91e-06` |
| `acc_vs_random` | `+0.73479` | `[+0.69188, +0.77146]` | `20/0/0` | `1.91e-06` |
| `surp_vs_passive` | `+0.11780` | `[+0.10804, +0.12718]` | `20/0/0` | `1.91e-06` |
| `surp_vs_sham` | `+0.03675` | `[+0.02605, +0.04874]` | `19/0/1` | `3.81e-06` |
| `surp_vs_abelian` | `+0.21351` | `[+0.20545, +0.22113]` | `20/0/0` | `1.91e-06` |
| `surp_vs_random` | `+0.22594` | `[+0.21317, +0.23936]` | `20/0/0` | `1.91e-06` |

#### `PASS` — `H1b_label_free_metacognitive_auroc_beats_chance_and_controls_IUT` (`p_raw = 1.91e-06`, `p_holm = 5.72e-06`, `binding = auroc_vs_abelian`)
| Subtest | Mean Diff | 95% Bootstrap CI | W / T / L | Exact Wilcoxon `p` |
|---|---|---|---|---|
| `auroc_gt_050` | `+0.29610` | `[+0.27555, +0.31586]` | `20/0/0` | `1.91e-06` |
| `auroc_vs_sham` | `+0.37356` | `[+0.34750, +0.39979]` | `20/0/0` | `1.91e-06` |
| `auroc_vs_abelian` | `+0.29214` | `[+0.24867, +0.33690]` | `20/0/0` | `1.91e-06` |
| `auroc_vs_random` | `+0.29268` | `[+0.25110, +0.33295]` | `20/0/0` | `1.91e-06` |

#### `PASS` — `H1c_o256_live_autoregressive_50k_speech_beats_matched_shrunk_abelian_IUT` (`p_raw = 2.67e-05`, `p_holm = 5.34e-05`, `binding = comp_o256_vs_abelian`)
| Subtest | Mean Diff | 95% Bootstrap CI | W / T / L | Exact Wilcoxon `p` |
|---|---|---|---|---|
| `live_o256_vs_abelian` | `+0.54951` | `[+0.50373, +0.60075]` | `20/0/0` | `1.91e-06` |
| `comp_o256_vs_abelian` | `+0.31520` | `[+0.22798, +0.39781]` | `17/0/3` | `2.67e-05` |

---

## 4. Family 2 — Controlled `C5` Self-Access & Genuine Live Out-of-Fold Closed-Loop `C5(b)` Steering (`2 / 3` PASS + `1` Honest Null)

### 4.1 Per-Arm Controlled `C5` & Live OOF `C5(b)` Means (`20` Folds × `360` Steps = `7,200` Steps/Arm)

| Arm | `R2_full` | `R2_base (a44 / cond)` | `C5 active44 dR2` (`pass_a`) | `C5 cond dR2` (`pass_a`) | `COND FUT Y(t+1)` *(diag)* | `C5(b)` `eff_w` (nats) | `C5(b)` `null_16` (nats) | **`C5(b)` Excess (nats)** | Mean `z` | `dFire` |
|---|---|---|---|---|---|---|---|---|---|---|
| `reflexive_closed` | `+0.4434` | `+0.4286 / +0.3913` | `+0.0148` (`9/20`) | **`+0.0521`** (`10/20`) | `-0.0150` (`5/20`) | `0.0188` | `0.0019` | **`+0.0170`** | `+17.15` | `0.373` |
| `passive_open` | `+0.3416` | `+0.4286 / +0.3915` | `-0.0870` (`3/20`) | **`-0.0499`** (`1/20`) | `-0.0436` (`1/20`) | `0.0000` | `0.0000` | **`+0.0000`** | `+0.00` | `0.000` |
| `sham_feedback` | `+0.3333` | `+0.4274 / +0.3908` | `-0.0942` (`1/20`) | **`-0.0576`** (`0/20`) | `-0.0451` (`0/20`) | `0.0022` | `0.0027` | **`-0.0005`** | `+0.01` | `0.035` |
| `abelian_reflexive` | `+0.2305` | `+0.4162 / +0.2943` | `-0.1857` (`0/20`) | **`-0.0638`** (`0/20`) | `-0.0588` (`0/20`) | `0.0008` | `0.0006` | **`+0.0002`** | `+0.70` | `0.067` |
| `random_haar_reflexive` | `+0.0116` | `+0.2235 / +0.0829` | `-0.2119` (`0/20`) | **`-0.0713`** (`0/20`) | `-0.0430` (`1/20`) | `0.0002` | `0.0002` | **`+0.0001`** | `+0.45` | `0.003` |

*(Notes: `Mean z` averages fold-wise `excess / std_null`; on `sham_feedback`, median `z = -0.68`, pulled to mean `+0.01` by Fold 8's single positive draw `z = +9.22`. On `reflexive_closed`, `c5b_excess` median is `+0.01730` nats, IQR `[+0.01313, +0.02188]`, with `18/20` folds exceeding `z > +7.5` and `19/20` positive; its sole slightly negative fold is Fold 8 [`-0.0006` nats, `z = -0.28`] due to opposite-signed CV-fold cancellation.)*

### 4.2 Family 2 Holm-3 IUT Hypothesis Subtests

#### `FAIL` — `H2a_canonical_active44_c5_dr2_beats_zero_and_all4_controls_IUT` (`p_raw = 0.6742`, `p_holm = 0.6742`, `binding = active44_gt_zero`)
| Subtest | Mean Diff | 95% Bootstrap CI | W / T / L | Exact Wilcoxon `p` |
|---|---|---|---|---|
| `active44_gt_zero` | `+0.01477` | `[-0.02688, +0.05824]` | `10/0/10` | `0.6742` |
| `active44_vs_passive` | `+0.10177` | `[+0.06193, +0.14178]` | `18/0/2` | `1.68e-04` |
| `active44_vs_sham` | `+0.10897` | `[+0.07183, +0.15094]` | `19/0/1` | `3.62e-05` |
| `active44_vs_abelian` | `+0.20046` | `[+0.14627, +0.25840]` | `20/0/0` | `1.91e-06` |
| `active44_vs_random` | `+0.22667` | `[+0.17094, +0.28386]` | `20/0/0` | `1.91e-06` |

#### `PASS` — `H2b_conditional_self_beyond_world_c5_dr2_beats_zero_and_all4_controls_IUT` (`p_raw = 0.0153`, `p_holm = 0.0306`, `binding = cond_gt_zero`)
| Subtest | Mean Diff | 95% Bootstrap CI | W / T / L | Exact Wilcoxon `p` |
|---|---|---|---|---|
| `cond_gt_zero` | `+0.05207` | `[+0.01718, +0.08831]` | `14/0/6` | `0.0153` |
| `cond_vs_passive` | `+0.10197` | `[+0.06221, +0.14248]` | `18/0/2` | `1.68e-04` |
| `cond_vs_sham` | `+0.10966` | `[+0.07123, +0.15011]` | `19/0/1` | `3.62e-05` |
| `cond_vs_abelian` | `+0.11583` | `[+0.06869, +0.16404]` | `19/0/1` | `8.20e-05` |
| `cond_vs_random` | `+0.12341` | `[+0.08539, +0.16285]` | `19/0/1` | `5.72e-06` |

#### `PASS` — `H2c_live_oof_closed_loop_c5b_50k_surprisal_steering_beats_zero_and_active_controls_IUT` (`p_raw = 9.54e-06`, `p_holm = 2.86e-05`, `binding = steer_vs_sham`)
| Subtest | Mean Diff | 95% Bootstrap CI | W / T / L | Exact Wilcoxon `p` |
|---|---|---|---|---|
| `steer_gt_zero` | `+0.01696` | `[+0.01332, +0.02042]` | `19/0/1` | `3.81e-06` |
| `steer_vs_sham` | `+0.01744` | `[+0.01342, +0.02111]` | `19/0/1` | `9.54e-06` |
| `steer_vs_abelian` | `+0.01674` | `[+0.01306, +0.02027]` | `19/0/1` | `3.81e-06` |
| `steer_vs_random` | `+0.01690` | `[+0.01329, +0.02036]` | `19/0/1` | `5.72e-06` |

---

## 5. Family 3 — Full Co-Gated GoC (`C1'–C5` + Calibrated `C3'_intrinsic`) & Anti-Spoofing (`3 / 3` PASS)

### 5.1 Per-Arm Family 3 Means (`20` Folds × `360` Steps = `7,200` Steps/Arm)

| Arm | `50K` Surp | `50K` True Prob | `50K` Acc | `C3b G_hol` | Loop Closure | **`I_cogated`** | `C3'_int K_hat (rho)` | `C1'` Pass | `C2` Pass (`segs`) | `C3a` Rad (`diam`) | `C4` Adj (`chi`) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `reflexive_closed` | `1.9592` | `0.1413` | `90.06%` | `2.8463` | `0.9550` | **`+0.02526`** | `+0.317 (+0.060)` | `0%` | `60.8% (5.97)` | `1.11e-05 (0.1702)` | `0.665 (0.033)` |
| `passive_open` | `1.9592` | `0.1413` | `90.04%` | `2.8463` | `0.9550` | **`+0.00054`** | `+0.389 (+0.060)` | `5%` | `65.0% (5.57)` | `1.24e-05 (0.1702)` | `0.655 (0.029)` |
| `sham_feedback` | `1.9592` | `0.1413` | `90.04%` | `2.8463` | `0.9550` | **`+0.00002`** | `+0.441 (+0.074)` | `0%` | `65.0% (5.82)` | `1.14e-05 (0.1702)` | `0.666 (0.025)` |
| `abelian_reflexive` | `2.0976` | `0.1229` | `26.71%` | `0.0000` | `0.4035` | **`+0.00000`** | `+0.622 (+0.085)` | `0%` | `68.3% (5.72)` | `2.29e-06 (0.0767)` | `0.651 (0.032)` |
| `random_haar_reflexive` | `2.1104` | `0.1222` | `26.61%` | `0.2663` | `0.0283` | **`+0.00000`** | `+0.279 (+0.014)` | `0%` | `58.3% (7.53)` | `1.70e-05 (0.2469)` | `0.661 (0.027)` |
| `before_empty` | `2.1030` | `0.1222` | `26.32%` | `0.0000` | `1.0000` | **`+0.00000`** | `+0.497 (-0.004)` | `5%` | `12.5% (10.56)` | `1.95e-07 (0.0319)` | `0.706 (0.062)` |

### 5.2 Family 3 Holm-3 IUT Hypothesis Subtests

#### `PASS` — `H3a_nonabelian_c3b_holonomy_and_closure_preserved_vs_random_IUT` (`p_raw = 1.91e-06`, `p_holm = 5.72e-06`, `binding = closure_vs_random`, `mean_closure = 0.9550 >= 0.90`)
| Subtest | Mean Diff | 95% Bootstrap CI | W / T / L | Exact Wilcoxon `p` |
|---|---|---|---|---|
| `ghol_vs_random` | `+2.57997` | `[+2.47105, +2.68550]` | `20/0/0` | `1.91e-06` |
| `closure_vs_random` | `+0.92670` | `[+0.91066, +0.94345]` | `20/0/0` | `1.91e-06` |

#### `PASS` — `H3b_full50k_grounding_preserved_vs_abelian_random_empty_IUT` (`p_raw = 1.91e-06`, `p_holm = 5.72e-06`, `binding = surp_vs_abelian`)
| Subtest | Mean Diff | 95% Bootstrap CI | W / T / L | Exact Wilcoxon `p` |
|---|---|---|---|---|
| `surp_vs_abelian` | `+0.13842` | `[+0.12849, +0.14752]` | `20/0/0` | `1.91e-06` |
| `surp_vs_random` | `+0.15127` | `[+0.14046, +0.16136]` | `20/0/0` | `1.91e-06` |
| `surp_vs_empty` | `+0.14383` | `[+0.13366, +0.15328]` | `20/0/0` | `1.91e-06` |

#### `PASS` — `H3c_cogated_c5_holonomy_grounding_defeats_zero_and_non_zero_controls_IUT` (`p_raw = 1.22e-04`, `p_holm = 1.22e-04`, `binding = cogated_vs_passive`)
| Subtest | Mean Diff | 95% Bootstrap CI | W / T / L | Exact Wilcoxon `p` |
|---|---|---|---|---|
| `cogated_gt_zero` | `+0.02526` | `[+0.01362, +0.03846]` | `14/6/0` | `1.22e-04` |
| `cogated_vs_passive` | `+0.02472` | `[+0.01330, +0.03696]` | `14/6/0` | `1.22e-04` |
| `cogated_vs_sham` | `+0.02525` | `[+0.01376, +0.03819]` | `14/6/0` | `1.22e-04` |
| `cogated_vs_random` | `+0.02526` | `[+0.01334, +0.03809]` | `14/6/0` | `1.22e-04` |

---

## 6. Candid Scope, Honest Nulls & Limitations

1. **Honest Null on Undifferentiated `44D` Joint `C5` (`H2a`, `FAIL`, `p_holm = 0.6742`):** `H2a` and `H2b` evaluate the exact same full regression **`R2_full = +0.4434`** (vs `Passive R2_full = +0.3416`). Under single-penalty isotropic Ridge across `44D` (`32` orthogonal `WORLD` dims + `10` autonomous `SO(2)^5` clock dims + `2` coherence dims), `Passive_Open_Loop`'s `-0.0870` dilution decomposes into **`-0.0371`** from `WORLD_32` (`+0.4286 -> +0.3915`; `-0.0373` on `Reflexive`) plus **`-0.0499`** from the `12` uncoupled `Passive_SELF` dims (`+0.3915 -> +0.3416`). Consequently, although `Reflexive_Closed_Loop` beats `Passive` by `+0.1018` (`18/0/2`, `p = 1.68e-04`) and beats all 4 controls decisively (`p <= 1.68e-04`), `R2_full = +0.4434` clears the unexpanded `OTHER_32 + AR_6` baseline (`+0.4286`) by only `+0.0148` (`10/0/10`, `p = 0.6742`). Factoring orthogonal sectors in `H2b` cancels `WORLD_32`'s `-0.0373` penalty symmetrically (`dR2_cond = +0.0521`, `p_holm = 0.0306`), and live causal intervention in `H2c` cleanly isolates the causal `SO(12)` mechanism (`+0.0170` nats, `p_holm = 2.86e-05`).
2. **Contemporaneous `T0` vs. Lag-1 `COND FUT` (`Y(t+1)`) & Per-Fold `H2b` Rate:** Both `H2b` (`+0.0521`, `14/0/6 > 0`, `10/20` folds passing individual `pass_a`) and `H2c` (`+0.0170` nats, median `+0.01730`, `19/0/1`) test contemporaneous self-access to the organism's current `50K` prediction surprisal `Y(t)` (with `OTHER_t` strictly independent of endogenous strain). Strictly lag-1 future `COND FUT` (`Y(t+1)`) remains candidly negative (`-0.0150`, `5/20` folds) because the `AR(6)` baseline already includes `Y(t)` directly, leaving only unpredictable Markov flip transitions (`p_flip = 0.08`).
3. **Secondary Neutral `GoC` Probes (`C1'`, `C3a`, `C3'_intrinsic`) on Live Discrete $D_4$ Orbits:** Although all `5/5` pre-flight rulers pass on smooth continuous calibration manifolds, the live Family 2 trajectory hops discretely among `8` $D_4$ group orbit clusters under `75%` filler prose. Continuous loop persistence (`C1' = 0–5%`) and discrete-cluster `C3'_intrinsic` Spearman correlation (`rho = 0.060`) remain near baseline. For `C3a`, every single arm has strictly positive Fisher holonomy across `20/20` folds (`Reflexive = 1.11e-05` rad, `57x` above `Before_Empty = 1.95e-07` rad, across `5.97` `C2` returning segments/ep), yet raw magnitudes stay near `~1e-05` rad due to two exact geometric factors: (a) `1/sqrt(50,257)` isotropic random tangent-probe dilution inside `loop_fisher_holonomy_angle` (which compresses even the pre-flight ruler's exact $\pi/2 = 1.5708$ rad spherical octant `223x` down to `0.007053` rad at `D = 50,257`), and (b) small visited Fisher geodesic diameter (`c3a_diam = 0.1702` rad on `Reflexive`; candidly smaller than chaotic `Random_Haar`'s `c3a_diam = 0.2469` rad, `1.70e-05` rad).
4. **Closed-Loop Extreme-Noise Voronoi False-Lock Risk (`H1a` Fold 7) & Compositional Speech Margin (`H1c`):** While `Reflexive_Closed_Loop` hits `100.00%` spoken accuracy on `18/20` folds, its sole Family 1 loss on Fold 7 (`82.50%` vs. `Sham` `98.33%`) reveals a real physical failure mode: under an extreme `54.9 deg` perturbation in Episode 1 (`t = 18`), `zw_rec` crossed the Voronoi boundary toward a wrong `D_4` prototype and closed-loop `C0` cleanup locked `wire.z_work` onto the wrong coset for the remaining `42` steps (also depressing Fold 7 `o256_na` `comp_exact` to `5.08%`). On `H1c` across all `20` folds (`n_live_comp_heldout in [30, 76]`, median `49.5`), `O(256)` Polar Procrustes beats matched-shrinkage Abelian `SO(2)^128` by `+31.52 pp` (`17/0/3`) on strictly held-out unseen compositional live states and `+54.95 pp` (`20/0/0`) on live seen states; the `61.39%` non-exact held-out compositional utterances predominantly incur a single-token substitution (`1.08` mean wrong tokens per non-exact utterance), pointing cleanly to context-conditioned subspace routing (`Weld 2`) and FoldCore `ARCHIVE` memory integration (`Weld 1`).
5. **Pure-Physics Analytical Scope:** Every operator (`SO(32)` world, `SO(12)` self, `O(256)` autoregressive mouth, affine `50K` Gibbs readout, polar-hemisphere `C0` cleanup, and signed Gauss-Bonnet homothety curvature) is closed-form analytical geometry running on `LivingMindS2Body` with zero neural networks, zero backpropagation, and zero modifications to `Foundation`.
