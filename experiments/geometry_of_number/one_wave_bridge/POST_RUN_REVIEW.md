# Experiment R-X16 Independent Cold Post-Run Audit Log

**Auditor:** Independent cold-start referee (`claudeAgent / claude-opus-5-5`, `effort: high`, read-only)  
**Final Disposition:** **`POST-RUN SIGN-OFF` (`0 P0 / 0 P1 / 4 non-blocking P2`)**  
**Evidence Tier:** `PROVEN (Lean 4)` (`13` declarations, continuous-time & conditional) + `MEASURED (Audited)` (honest pre-registered **FAILURE**: `overall_pass = False`, `0/5` gates `PASS`, `63/96` checks `PASS`; strong `Z_30` wave-vs-sham & out-of-sample translation contrasts sit inside a failed experiment and do **not** license claiming Gap 4 closed)

---

## 1. Audited Provenance & Verification Matrix

| Audit Item | Independently Verified | Result |
|---|---|---|
| Git custody | `ARCHIVE = 94c56a1cae65fb482b288cef54b07232240d31d3`, `PIN = 8a082485a9bd98125331c6a954d966df9d03c7d5` (`ARCHIVE^ == PIN`), clean tree before & after audit | **PASS** |
| Archive delta | Exactly `7` added result files under `results/geometry_of_number/one_wave_bridge/`; `0` code changes | **PASS** |
| Source integrity | `14/14` `BUNDLE_FILES` unchanged from `PIN` to `HEAD` (`0`-byte diff), individually SHA-256 verified | **PASS** |
| Bundle digest | `pre_run_bundle_sha256 = cbd637815fb9722a31ef4aeab0788625673ca425ed717f5764578dea79d8696d` | **PASS** |
| SHA-256 sidecar | `shasum -a 256 -c receipts.sha256` (`5/5 OK`) | **PASS** |
| Workstation path hygiene | `0` `/Users/` or `/home/` leaks across `one_wave_bridge*` and `results/geometry_of_number/one_wave_bridge/` | **PASS** |
| Lean 4 (`-B` and `-B -O`) | `13` declarations, `0 sorry`, axioms $\subseteq$ `[propext, Classical.choice, Quot.sound]`, `0` backdoor tokens (`admit`, `axiom`, `native_decide`, `implemented_by`, `extern`, `unsafe`, `opaque`), receipt-drift exact against Foundation `18f6765b378fb3f6eda61cf53f9e10a4984bac7b` (`112s` `-B`, `142s` `-B -O`) | **PASS** |
| Score & statistical reconstruction | `evaluate_all_gates(raw_results.json)` byte-identical to `verdict.json` & `summary.json` under `-B` and `-B -O`; independent clean-room integer `math.comb` binomial & Holm step-down matched all `26/26` Holm-family contrasts (bootstrap CIs reproduced using `score.py`'s seed recipe) | **PASS** |
| Leakage & controls inspection | Held-site mask multiplies `pair_mask` in `F_wave`, `W_pair`, `dKw`, and `argmax F_tot`; translation beams use training sites only; shuffled/frozen controls permute training indices only; all disjoint worlds pass post-contamination `assert_strictly_disjoint_clues`; `0` reachable leaks | **PASS** |
| Spot-check `-B -O` replay (`8` worlds across all `5` gates) | `G1 z30 900001` (`23/23`), `G1 z42 900005` (`23/23` — confirms deterministic balance failure), `G2 900007` (`83/83` + `23/23` `.npy`), `G3 900023` (`83/83` + `10/10` `.npy`), `G3 900024` (`83/83`), `G4 900035` (`63/63` + `16/16` `.npy`), `G4 900039` (`63/63`), `G5 900047` (`103/103` + `6/6` `.npy`): **100% field-for-field and byte-for-byte exact** across all `55/55` saved arrays | **PASS** |
| Full 58-world `-B -O` replay (author-reported) | `REPLAY PASS (100% BIT-EXACT across all artifacts)` in `4961.6s` | **RECORDED** |
| Unit regression suite | `9/9` passed in `7.9s` | **PASS** |

---

## 2. Verified SHA-256 Receipts

| Artifact | Verified SHA-256 |
|---|---|
| `pre_run_bundle_sha256` (`14` files) | `cbd637815fb9722a31ef4aeab0788625673ca425ed717f5764578dea79d8696d` |
| `OneWaveBridge.lean` | `ad8a1396dd8dee1e83350f26aaf557c9f54a591632201cd7eed08e1afecdb707` |
| `one_wave_bridge_proof/receipt.json` | `2fb66cf4501aac9c30727cabe5f80e8cc9bf811fd6529128ee6eb0b5a1a5bb8e` |
| `raw_results.json` | `f750526cc2b33afe6162af73468c276736cc8df380fb9f7ca1c83cb086f971fe` |
| `verdict.json` | `3002cd2b5b040e701ab0574c6a07923b55b779c98e2bc7666262914de164b2e1` |
| `summary.json` | `56f45ca934e7f220796f98c7a2f84f59f9c937e8c58c8e88ecb4921724fbd7d4` |
| `raw_arrays.npz` (`111,336` bytes) | `6a6bb442d0bcbaa99f8ee6dafc4851f8353bc5b71a6012e17865b2427b6146f6` |
| `manifest.json` | `d6aafccb567c762ffdb0896457293f01638ccea41813fce9c0650882739dd979` |
| `receipts.sha256` | `f06bd995f0537008bd953dc2092b7ca31dfcbf5cc7e22b897c29a6c6b1443241` |

---

## 3. Independently Verified Confirmatory Contrasts & Gate Failures (`63 / 96` Checks Passed)

| Contrast / Check | Gate | W/L (Ties) or Value | Mean Diff | 95% Bootstrap CI | Holm `p` | Pre-Registered Bar | Result |
|---|---|---|---:|---|---:|---|---|
| `z42_rk2_refine` (`pred_agree`) | Gate 1 | `0.8704` (`s=900004`; `ratio = 0.2496–0.2499`) | — | — | — | `>= 0.95` | **FAIL** |
| `z42_work_balance` & `z42_monotone_auto` | Gate 1 | `bal = 2.227 / 0.266`, `min_dF = -0.0295 / -0.0059` (`900005, 900006`) | — | — | — | `bal <= 1e-2, dF >= -1e-6` | **FAIL** |
| `one_wave_x2q_held_vs_shuffled` | Gate 2 | `16 / 0 (0)` | `+0.8906` | `[+0.781, +0.984]` | `1.22e-4` | `p < .001, >= .75` | **PASS** |
| `c_wave / K_wave / q2x_held / lam_err` vs shuffled | Gate 2 | `16 / 0 (0)` each | `+0.892 / +1.282 / +0.953 / +0.037` | `> 0` | `1.22e-4` | `p < .001` | **PASS** |
| `one_wave_lam_err_vs_decoupled` | Gate 2 | `15 / 1 (0)` | `+0.0299` | `[+0.019, +0.041]` | `7.78e-4` | `p < .01, >= .015` | **PASS** |
| `z30_one_wave_fin_ge_0.95` | Gate 2 | `0.9406` (outlier `0.45` on `s=900009`; `15/16 >= 0.80`) | — | — | — | `>= 0.95` | **FAIL** |
| `one_wave_med_ae_vs_decoupled` | Gate 2 | `11 / 5 (0)` | `+0.1564` | `[+0.066, +0.250]` | `0.1051` | `p < .05` | **FAIL** |
| `shuffled_lam_err_vs_frozen_sham` | Gate 2 | `13 / 3 (0)` | `+0.0379` | `[+0.018, +0.059]` | `0.0213` | `p < .01` | **FAIL** |
| `one_wave_c_wave_vs_shuffled` | Gate 3 | `11 / 1 (0)` | `+0.6613` | `[+0.485, +0.820]` | `0.0127` | `p < .01` | **FAIL** |
| `one_wave_x2q_held_vs_shuffled` | Gate 3 | `10 / 0 (2)` | `+0.6667` | `[+0.438, +0.875]` | `0.00586` | `>= .70` | **FAIL** |
| `one_wave_q2x_held_vs_shuffled` | Gate 3 | `10 / 0 (2)` | `+0.7917` | `[+0.583, +1.000]` | `0.00586` | `p < .01, >= .70` | **PASS** |
| `one_wave_arch_vs_no_reaw` | Gate 3 | `4 / 3 (5)` | `+0.0686` | `[-0.020, +0.177]` | `0.5000` | `>= .15` | **FAIL** |
| `z42_one_wave_c_wave_vs_shuffled` | Gate 4 | `12 / 0 (0)` | `+0.5868` | `[+0.417, +0.753]` | `0.00146` | `>= .60` | **FAIL** |
| `z42_one_wave_lam_err_vs_decoupled` | Gate 4 | `5 / 7 (0)` | `-0.0908` | `[-0.299, +0.037]` | `0.8062` | `p < .05, > 0` | **FAIL** (wave worse) |
| `z42_one_wave_med_ae_vs_decoupled` | Gate 4 | `7 / 5 (0)` | `+0.0818` | `[-0.222, +0.345]` | `0.7744` | `p < .05` | **FAIL** |
| `g5_one_wave_x2q_held_vs_shuffled` | Gate 5 | `11 / 0 (1)` | `+0.7500` | `[+0.563, +0.896]` | `0.00146` | `p < .01, >= .75` | **PASS** |
| `g5_one_wave_x2q_held_ge_0.85` | Gate 5 | `0.8333` (`2/12` partly locked: `0.00, 0.25`) | — | — | — | `>= 0.85` | **FAIL** |
| `g5_one_wave_lam_err_vs_decoupled_rx16` | Gate 5 | `10 / 2 (0)` | `+0.0165` | `[-0.014, +0.036]` | `0.0193` | `CI_lo > 0` | **FAIL** |
| `g5_one_wave_lam_err / mae` vs `decoupled_rx14` | Gate 5 | `12 / 0`, `11 / 1` | `+0.184`, `+1.547` | `> 0` | `<= 0.00635` | `p < .01` | **PASS** |

---

## 4. Auditor Framing Corrections & Non-Blocking `P2` Notes (Adopted Verbatim)

1. **Preserve the failed pre-registered verdict (`0/5` gates):** Strong `Z_30` wave-vs-sham and out-of-sample held-site translation wins in Gates 2 and 5 are real signal from confirmatory contrasts, but they sit inside an overall failed experiment and do **not** license claiming Gap 4 (`R-G6`) closed.
2. **Gate 1 `Z_42` involves two distinct failures:** Every world converges cleanly at second order (`refine_ratio = 0.2496–0.2499`). `z42_rk2_refine` failed on `s=900004` (smallest `|λ| = 1.791`) because half-step refinement changed `7/54` predictions (`pred_agree = 0.870`), whereas `z42_work_balance` (`2.227, 0.266`) and `z42_monotone_auto` (`-0.0295, -0.0059`) failed on `s=900005` and `s=900006` at `|λ| ≈ 1.93 ≈ ln 7`. Treating "`ln 7` stiffness" as the cause rests on `3` worlds and remains an **exploratory hypothesis**, not a proven result. The discrete RK2 failures do not contradict the Lean `autonomous_joint_ascent` theorem, which is conditional and continuous-time.
3. **Gate 4 `Z_42` Nyquist crossing is not the sole explanation:** Only `2/9` unlocked Gate 4 worlds (`s=900041, 900045` at `183.1°, 197.0°`) exceed `180°`; the other `7/9` sit at `126°–161°`. Spectral readouts are pre-registered as exploratory, and "partial-plane metastability" remains `PRELIMINARY / EXPLORATORY`. Critically, on `Z_42`, `one_wave` degraded open-line `lam_err` relative to `decoupled` (`5` wins / `7` losses, `0.202 vs 0.111`).
4. **Gate 2 `fin_held` miss is a single outlier world (`s=900009` at `0.45`),** while the remaining `15/16` worlds score `>= 0.80` (`mean = 0.9406` identical across `one_wave`, `decoupled`, and `shuffled`).
5. **Four non-blocking `P2` protocol observations for future work:**
   - `sl2_det_err` evaluates `exp(½λ)·exp(−½λ) − 1`, which is identically near zero and cannot fail.
   - `K_min > 0` passes at `K ≈ 1e-31`, which reflects intended CLR starvation rather than a strong lower-bound test.
   - Gate 1 step-halving (`t ∈ [62, 64]`) covers only the opening `2.0` units of the autonomous window (`[62, 85]`), missing later ringing in `900005`/`900006`; future protocols should refine across the full autonomous interval.
   - `4` held-out correspondence sites per world quantize accuracy into coarse `25%` steps; future studies should reserve more held sites.
