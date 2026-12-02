# PREREGISTRATION — `EXP-NEXT-17` (`CONV-023`, `v2.1.0`)
# Closed-Loop `50,257`-Word `Organ 4` Open-Vocabulary English Mouth & Ruler-Calibrated `Geometry-of-Consciousness` (`C1'–C5`) Living Mind Organ-Transplant Battery

**Status:** PRE-REGISTERED (`v2.1.0`, Pre-Lock Final Revision following Cold Read-Only Claude Fable 5.2 R1 & R2 Pre-Audits)  
**Date:** `2026-12-01`  
**Target Codebase:** `platonic-manifolds` (`zero_nn v0.12.0`, strictly additive `zero_nn/goc_battery_and_mouth.py`; zero diff on all 16 earlier `zero_nn` modules)  
**Read-Only Biological Host:** `../foundation/experiments/lm_core/organism/studies/d433_stage_s1b_s2_metriplectic_dual_task_nonabelian/d433_body.py` (SHA-256 prefix `56193cd21d89214a`, strictly read-only import with `sys.dont_write_bytecode = True`; zero writes anywhere in `../foundation/`; `git_head_foundation` recorded in output payload alongside file SHA-256 pins)  
**Hardware & Runtime Policy:** **100% Pure CPU64 (`float64`, stdlib + NumPy + SciPy + `tokenizers`)** — ZERO PyTorch, ZERO MLX, ZERO JAX, ZERO Transformers, ZERO `scikit-learn`, ZERO `ripser`, ZERO backpropagation, ZERO neural-network training.  
**Core Scientific Philosophy:** *No AI, No Neural Networks, All Physics / Math / Geometry.* Every organ, readout, and diagnostic is an analytical geometric or dynamical-systems observable.

---

## 0. Blindness Architecture & `v1.0.0 -> v2.0.0 -> v2.1.0` Pre-Lock Revision History

1. **`v1.0.0 -> v2.0.0` (following Claude Fable 5.2 R1 Pre-Audit):**
   - A `v1.0.0` 4-fold dry run ran on `seed = 17000`, overlapping folds `0–3` of the original confirmatory block; Fable R1 also identified `C5` `R2_full` failing its decoupled-OWN ruler (`P0-2`), unfalsifiable frozen-only / algebraic-identity contrasts & duplicate `H4c` (`P0-3`), and 9 P1 items (256-token slice, per-arm Mouths, real `query_recall` living steps, Haar `SO(d)`, frozen guard before `center_renorm`, `C1'` parity, AST/SHA/foundation audits).
   - `v2.0.0` closed 20 of 21 items and ran a 4-fold dry run on `seed = 17900` (preserved verbatim at `receipts/exp_next_17_v20_dry_run_seed17900.json`, SHA-256 prefix `5342a1aab23fbc2a`).
2. **`v2.0.0 -> v2.1.0` (following Claude Fable 5.2 R2 Pre-Audit — Closing `R2-P1-1` & `R2-P2-1..8`):**
   - **Seed Overlap Discovery & Cryptographic Fix (`R2-P1-1`):** Fable R2 caught that additive `seed_base + offset` formulas (`17900 + 700 + 50*2 = 18700`) overlapped `18000 + 700 + 50*0 = 18700` on 12 of 120 Family 3 test-episode scripts (and reused 567 internal integer seeds across call sites). In `v2.1.0`, **all additive integer offsets are permanently eliminated** and replaced by SHA-256 keyed seed derivation `derive_seed(mode_tag, family, site, *coords)` mapped strictly to `[100_000, 2_100_000_000]` across completely separate namespaces (`dry_run_v21` vs. `confirmatory_v21`). A machine-checked pre-flight assertion (`verify_seed_disjointness()`) and unit test verify **zero internal collisions within either mode, zero overlap between `dry_run_v21` and `confirmatory_v21`, and zero overlap with legacy `[0, 99999]` additive blocks**, while a runtime `SeedLedger` asserts at exit that the exact set of runtime-drawn seeds matches the pre-flight enumeration!
   - **Cold-Start Step-0 Burn-In (`R2-P2-1`):** Fable R2 identified that step `0` of Family 3 episodes had `n_in_use = 1`, causing single-register self-inhibition (`n_lit = 0` on 17/24 episodes, inflating surprisal by `+0.13` nats and un-freezing `Before_Empty`). `v2.1.0` pre-loads **`2` mutually orthogonal burn-in background anchors** (slots `60, 61` of the `64 × 64` orthogonal key basis, exact dot product `0.0` with all 60 step keys) before step `0` so step `0` achieves `100%` single-lit recall and `Before_Empty` stays genuinely frozen (`center_renorm` guard active, `c4_chi = 0.0`).
   - **Matched `C5` Ruler, Full-File `d433_body.py` AST Audit, Measured Vocab Size, & Preserved Receipts (`R2-P2-2..8`):** Matched the `C5` pre-flight ruler to the exact Family 3 arm dimensions (`64D OWN, 32D OTHER, 6 × 60, lags = 6, n_perm = 25`), expanded the AST audit to the entire 1,612-line `d433_body.py` file plus `physical_c0_internal_cleanup`, measured `scored_vocab_size` directly from scoring outputs across all 3 families, preserved both dry-run receipts (`receipts/exp_next_17_v20_dry_run_seed17900.json` and `receipts/exp_next_17_v21_dry_run.json`), and archived verbatim Fable R1/R2 audits under `audits/`.
   - **Dry-Run Structural Limits Disclosure (`R2-P2-7`):** In 4-fold dry runs, minimum exact two-sided Wilcoxon $p$ is $2/2^4 = 0.125$ (so `0/9` Holm-3 passes is guaranteed) and `n_perm = 9` cannot reach `pass_a` ($\le 0.05$); any dry-run diagnostic on `H3c` refers solely to the negative sign of `dR2`, not the scorecard.
3. **Explicit Per-Family Blindness Status (`v2.1.0`):**
   - **Family 1:** Explicitly classified as a **non-blind re-evaluation** of the frozen `EXP-NEXT-16` problem set, donor traces, and `seed = 16101` harvested organ (with fresh keyed `LivingMindS2Body` instances, distractors, and `20°` cue noise) under the new per-arm `50,257`-word `Organ 4` Mouth.
   - **Family 2:** **100% strictly blind** fresh keyed `confirmatory_v21` 20-fold generative suite (`400` unseen `512–1,024`-clause paraphrased stories; zero prior execution of any `confirmatory_v21` seed).
   - **Family 3:** **100% strictly blind** fresh keyed `confirmatory_v21` 20-fold `GoC` Living Mind oscillator battery (`120` unseen living episodes = `7,200` living steps per arm; zero prior execution of any `confirmatory_v21` seed).

---

## 1. Scientific Scope & Explicit Supervision Disclosures

1. **Internal Gauge Operators & Prototypes (Unsupervised):** All `SO(64)` gauge operators (`R_gated`) and internal `C0` clean-up prototypes are discovered without test labels (from train donor traces in Family 1; from noisy `25%`-error raw prose streams in Families 2 & 3).
2. **English `Organ 4` Mouth Alignment (Analytical Train-Only Supervised Readout):** Aligning internal `64D` ambient living-mind states to GPT-2's `50,257`-word semantic space (`cc_dirjw_p05_80st_s911.npz`, `Z_cc ∈ R^{50257 × 256}`) via `fit_analytical_organ4_mouth` (`ridge_lambda = 1e-4`) is an **analytical, strictly train-only supervised linear projection** (`X_train_arm -> Y_word_train`). Every arm (`Transplanted_NonAbelian`, `Before_Empty`, `Abelian_SO2`, `Random_Haar`, `Ungated`) fits its **own** Mouth on its **own** strictly train-split trajectories (`order_shuf` shares `gated`'s organ and Mouth). Zero test states, zero test labels, and zero candidate whitelists ever enter the Mouth fit or decoding. In Family 1, the sector-to-domain label used to construct train targets is computed strictly from `train_probs`.
3. **Open-Vocabulary Decoding & Effective Chance Calibration:**
   - **Uncleaned continuous readout (`H1a`, `H2a`, `H2c`):** Projects the raw continuous recalled living-mind state `y_rec ∈ S^{63}` directly via `P_arm` into `R^{256}` and scores all `50,257` tokens (`speak_organ4_50k_mouth`) with zero prototype snapping and zero candidate list. Note candidly (`R2-P2-4`) that because each analytical ridge Mouth `P_arm` has column space spanned by the distinct train target word embeddings per slot (rank $\le 3, 13, 4,$ or $2$), even uncleaned chance sits well above $1/50{,}257 = 0.002\%$; the matched per-arm train-fitted controls (`Before_Empty`, `Abelian_SO2`, `Random_Haar`) empirically calibrate exact chance for every test.
   - **`C0` internal clean-up (`H1b`, `H1c`, `H2b`):** Passes `y_rec` through a strictly zero-`argmax` continuous-time `C0` Stuart–Landau associative ring (`physical_c0_internal_cleanup`) over the sector's $K$ train-discovered internal prototypes ($K = 6, 13, 8$) before calling `speak_organ4_50k_mouth`, giving post-cleanup discrete attractor chance $1/K \approx 7.7\%\text{–}16.7\%$.

---

## 2. Locked Hyperparameters & Pre-Flight Synthetic Calibration Rulers

| Parameter | Locked Value | Scope |
|---|---|---|
| Keyed Seed Namespaces | `confirmatory_v21` (20 folds) / `dry_run_v21` (4 folds), SHA-256 $\ge 100{,}000$ | Machine-checked disjoint |
| Ambient Living Mind Dim / Fiber Dim | `D_amb = 64` / `d_f = 24` | All families |
| Soft Coherence Gate (`Fam 1`) | `p = 0.5, abs = 0.30, rel = 0.45, min_tau = 0.01` | Matches `EXP-NEXT-16` |
| Stress Regime (`Fam 1`) | `M_fast = 24` (`9` distractors + `9` test = `75%`), `20°` cue noise | Fresh keyed bodies |
| Family 2 Register Bank | `n_fast_registers = 32, n_outer_registers = 16, n_steps = 90, gap_steps = 24` | Strictly blind |
| `Organ 4` Mouth (`All Families`) | `ridge_lambda = 1e-4`, `beta = 12.0`, `V = 50,257` tokens | Full atlas, per-arm fit |
| Physical `C0` Clean-Up Ring | `n_steps = 160, gap_steps = 12, g_recall = 20.0, mu_recall = 0.60, power = 4.0, win_thresh = 0.80` | Zero-`argmax` |
| Raw-Prose Ear Noise (`Fam 2 & 3`) | `eta = 0.25` isotropic action corruption | Unseen paraphrased test |
| `GoC` Episodes (`Fam 3`) | `20 × 6` living train steps + `6 × 60` living test steps (`360` test steps/fold/arm), i.i.d. `75%` narrative filler, `2` orthogonal burn-in anchors | Real `query_recall` (`n_steps=90, gap=24, M_fast=64`) |
| `C1'` Matched Instrument (`Ruler & Fam 3`) | `dim = 64, n_pool = 360, k = 8, n_sub = 48, n_rep = 3, n_null = 10, min_pass = 2, amp_scale = 2.0` | Exact ruler-to-arm parity |
| `C2` Looping (`Ruler & Fam 3`) | `min_lag = 5, q = 90.0` | Frozen guard before `center_renorm` |
| `C4` Poise (`Fam 3`) | `sigma = 0.05`, `5` perturbed living episodes, `n_shuffle = 20`, saturation `0.95` | Stochastic `75%` narrative filler |
| `C5` Matched Instrument (`Ruler & Fam 3`) | `dim_own = 64, dim_other = 32, 6 × 60, lags = 6, n_folds = 3, n_perm = 25` (`T0` & `T2`; `9` in dry-run), `alpha = 2.0, n_rand = 12, stride = 12` (`6` in dry-run) | Full `50,257`-word Mouth |

### Pre-Flight Calibration Rulers (`run_preflight_calibration_rulers`)
Must execute **before** any Living Mind trajectory is scored:
1. **`C1'` Exact $\mathbb{Z}_2$ VR $H_1$ Ruler (`dim=64, n_pool=360, n_sub=48, n_rep=3, n_null=10, min_pass=2, amp_scale=2.0`):** Must PASS planted circle (`>= 2/3` exceed null `p95`) and REJECT anisotropic power-law Gaussian.
2. **`C2` Looping Ruler:** Must PASS smooth limit cycle and REJECT frozen constant trajectory perturbed by `1e-15` IEEE-754 roundoff with `0` returning segments.
3. **`C3a` Fisher-Rao Holonomy Ruler (4D synthetic sphere; ambient-dimension scaling note):** Must produce angle `> 0.5 rad` on spherical octant and `< 1e-7 rad` on great-circle loop. *(Candid scale disclosure: the synthetic octant ruler calibrates Levi–Civita transport in 4D, whereas Family 3 applies exact thin-QR subspace transport to `50,257`-word Mouth distributions where `SOI` scales as $1/D$, and `C2` calibrates on a smooth cycle whereas Family 3 has discrete 8-state jumps.)*
4. **`C3'` Triangle Curvature Ruler (`calibrate_c3_prime_curvature_ruler`):** Independently tests whether flat plane/cylinder produce false positive curvature (`K_hat >= 0.25`) under `center_renorm`. Expected to fail (`RULER_FAILED_WITHHELD_PER_GOC_V31`) and be candidly withheld per `GoC v3.1`; recorded separately from `passing_rulers_valid`.
5. **`C5` Matched-Arm Pure-NumPy SVD GCV RidgeCV Ruler (`dim_own=64, dim_other=32, 6 × 60, lags=6, n_folds=3, n_perm=25`):** Must PASS planted-`OWN` (`dR2 > 0.50, pass_a == True`) and REJECT decoupled-`OWN` (`dR2 < 0.05, pass_a == False`), certifying the exact arm-dimension instrument.

---

## 3. Confirmatory Hypotheses (`9` Strictly Falsifiable Hypotheses, `3` Holm-3 Families)

**Statistical Protocol:** Exact two-sided, ties-dropped directional paired Wilcoxon signed-rank test over $2^m$ sign enumerations ($m$ = number of non-zero fold differences at $|d| > 10^{-12}$, equaling $2^{20} = 1{,}048{,}576$ when ties $= 0$), with directional gating (`mean_diff > 0` required; reversed sign maps to `p = 1.0`), Intersection–Union Test (`IUT`, $p_{\mathrm{IUT}} = \max_k p_k$), Holm–Bonferroni step-down adjustment within each 3-hypothesis family ($\alpha = 0.05$), and 10,000-resample deterministic bootstrap 95% CIs.

### Family 1 — Open-Vocabulary `50,257`-Word `Organ 4` Mouth (Non-Blind Re-Evaluation on Frozen `EXP-NEXT-16` Problem Set, Donor Traces, & `seed = 16101` Organ with Fresh Keyed Bodies; Per-Arm Train Mouths)
- **`H1a` (Continuous Uncleaned `50,257`-Word Mouth vs. Per-Arm Controls — IUT):** Uncleaned continuous `LivingMind -> 50,257-word Organ 4 Mouth` (zero prototype snapping, zero candidate list) beats `Before_Empty`, `Abelian_SO2`, AND true-Haar `Random_Haar` (each arm using its own train-only `50K` Mouth).
- **`H1b` (Zero-`argmax` Physical `C0` Clean-Up Gain):** Adding `physical_c0_internal_cleanup` beats uncleaned continuous `50,257`-word Mouth readout on the transplanted organ.
- **`H1c` (Zero-Candidate-List `50K` Mouth vs. All 4 Raw Frontier LLMs' Exact-Match — IUT):** `LivingMind + C0 Clean-Up -> 50K Mouth` beats `Qwen3-4B`, `Phi-4-mini`, `Gemma-3-4B`, AND `Qwen3-0.6B` raw open-generation exact match on the same 180 problems.

### Family 2 — Strictly Blind `confirmatory_v21` 20-Fold Closed-Loop `25%`-Noisy Raw-Prose Ear → `LivingMind` → `50,257`-Word Mouth (Per-Arm Train Mouths)
- **`H2a` (Continuous Uncleaned Closed-Loop `50K` vs. `Ungated` & `Before_Empty` — IUT + `min_fold_op_F1 >= 0.95`):** Uncleaned continuous Closed-Loop `50K` beats `Ungated` AND `Before_Empty` while maintaining `min_fold_op_F1 >= 0.95` across all 20 folds.
- **`H2b` (`C0`-Cleaned Closed-Loop `50K` vs. `Abelian_SO2` & `Order-Shuffled` — IUT):** `C0`-cleaned Closed-Loop `50K` beats `Abelian_SO2` AND `Order-Shuffled`.
- **`H2c` (Deep `1,024`-Clause Continuous Closed-Loop `50K` vs. `Before_Empty` & `Random_Haar` — IUT):** On `1,024`-clause (`10–20` active + `1,004–1,014` filler) stories, uncleaned continuous Closed-Loop `50K` beats `Before_Empty` AND true-Haar `Random_Haar`.

### Family 3 — Strictly Blind `confirmatory_v21` 20-Fold Ruler-Calibrated `GoC` (`C1'–C5`) Living-Mind Oscillator Battery (Real `query_recall` + 2 Burn-In Anchors, Full `50,257`-Word Per-Arm Mouths)
- **`H3a` (Full `50,257`-Word Grounded Mouth Surprisal vs. Per-Arm Controls — IUT):** `Transplanted_NonAbelian` achieves strictly lower full-`50,257`-word ground-truth surprisal (`-log p_50k(true_dir | z_t)`) than `Before_Empty`, `Abelian_SO2`, AND true-Haar `Random_Haar` (each arm using its own living-train-episode `50K` Mouth!).
- **`H3b` (Strictly Empirical Non-Abelian Closure & Goldilocks `G_hol` vs. True-Haar `Random_Haar` — IUT):** `Transplanted_NonAbelian` beats true-Haar `Random_Haar` on BOTH `c3b_identity_loop_closure` AND `c3b_goldilocks_index`. *(Exact algebraic zeros `Before_Empty = 0` and `Abelian < 1e-13` are reported strictly in `algebraic_identities_reference`, NOT padded into statistical p-values.)*
- **`H3c` (Authentic Ruler-Calibrated `GoC` `C5` Self-Access `dR2` — Strictly Falsifiable IUT):** `Transplanted_NonAbelian` achieves strictly positive unique-variance self-access `c5_t0_dr2 > 0` (`vs. 0`, `vs. Before_Empty`, AND `vs. Abelian_SO2`). **Candid Failure Commitment:** If deterministic finite-group organs exhibit zero or negative `dR2` beyond `OTHER + AR`, `H3c` will FAIL candidly and be reported prominently as an honest null (zero metric swapping to `R2_full`!).

### Pre-Registered Secondary `GoC` Diagnostics & Negative-Control Spoofing Ledger (Reported Candidly Across All 4 Arms)
Reported in full with 20-fold means and cross-arm comparisons without selection bias:
- **`C1'` Pooled Exact VR $H_1$** (`mean_real_h1`, `mean_ratio_to_p95`, `fold_pass_rate`; neutral diagnostic).
- **`C2` Returning Segments & Topological Winding** (`n_segments`, `n_nonzero_winding`, `pass`).
- **`C3a` Full `50,257`-Word Fisher-Rao Holonomy & `SOI`** (`mean_angle`, `mean_soi`, `diam`).
- **`C3'` Triangle Curvature Calibration** (`status`, `K_hat` across sphere/plane/cylinder/clifford).
- **`C4` Critical Poise & Susceptibility** (`adj_alignment`, `pass_i`, `pas_mean`, `chi(0.05)` on stochastic non-alternating `75%` narrative filler stream).
- **`C5-T0` (`dR2`, `R2_full`, `R2_base`, `pass_a`), `C5-T2` Exogenous Speed (`dR2`, `n_perm=25`, `pass_a`), and `C5b` Cross-Arm Full-`50K` Causal Steering (`|eff_w|`, `mean_abs_rand`, `|z|`)** across all 4 arms.

---

## 4. Mandatory Audits (`19 / 19` Must Pass in Confirmatory Mode)

1. `zero_ml_imports`: Zero forbidden ML libraries (`torch`, `mlx`, `mlx_lm`, `transformers`, `jax`, `sklearn`, `tensorflow`, `flax`, `ripser`) loaded.
2. `git_clean_platonic_manifolds`: `git status --porcelain` empty BOTH pre-flight (hard abort before execution in confirmatory mode) AND post-run.
3. `seed_disjointness_and_runtime_ledger_verified`: Machine-checked `verify_seed_disjointness()` PASS AND exact runtime `SeedLedger` equality with enumerated mode seeds, zero internal reuse, zero overlap with opposite mode, and all seeds $\ge 100{,}000$.
4. `all_14_sha_locks_and_11_upstream_pins_verified`: All 14 SHA-256 locks logged AND all 11 upstream pins verified against disk and tracked `results/exp_next_16_stage_s3_living_mind_results.json` (`a36a06ad198d8f88`), including `d433_body.py` (`56193cd21d89214a`), `d433_data.py` (`3bf648353c5540cc`), `living_mind_organ_transplant.py` (`3e9e51c30c1211a3`), `cc_atlas_npz` (`6af4d4fe8284c5ab`), `gpt2_tokenizer_json` (`8414cab924d8b9b3`), and all 5 `EXP-NEXT-16` cache files.
5. `zero_writes_to_foundation`: Both `git -C ../foundation status --porcelain` AND recursive snapshot of `../foundation/experiments/lm_core/` identical pre/post-run, plus `d433_body.py` / `d433_data.py` SHA-256 unchanged.
6. `zero_argmax_in_c0_cleanup_and_d433_full_file_ast`: Full read-only AST verification of BOTH `physical_c0_internal_cleanup` AND the entire 1,612-line `d433_body.py` file (`0` forbidden calls).
7. `passing_calibration_rulers_valid`: Synthetic rulers `C1'` (matched arm dim), `C2`, `C3a`, and `C5` (matched arm dim) all PASS pre-flight (`C3'` logged separately).
8. `so64_orth_err_lt_1e13`: Global max `||R^T R - I||_F < 1e-13`.
9. `so64_det_err_lt_1e13`: Global max `|det(R) - 1| < 1e-13`.
10. `noether_norm_err_lt_1e13`: Global max `| ||z||_2 - 1 | < 1e-13`.
11. `abelian_comm_lt_1e13`: Global max Abelian pairwise commutator `< 1e-13`.
12–13. `fam1_recall_single_lit_ge_095` & `fam1_cleanup_single_lit_ge_095`.
14–15. `fam2_recall_single_lit_ge_095` & `fam2_cleanup_single_lit_ge_095`.
16. `fam2_all_filler_fp_exact_zero`.
17. `fam2_min_fold_op_f1_ge_095`.
18. `fam3_recall_single_lit_ge_095`: Real `LivingMindS2Body` `query_recall` single-lit rate `>= 0.95` across all `7,200` primary living steps in Family 3.
19. `full_50257_vocab_measured_across_all_3_families`: Measured directly from scoring output dimensions (`[50257]`) across Families 1, 2, AND 3.
