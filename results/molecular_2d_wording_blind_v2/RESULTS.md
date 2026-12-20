# M2D-L18 Results — Norm-Preserving Wording-Blind Frame Transport, Deconfounded Routing Factorial, Broader Zero-Halogen Scaffolds, & Free Generation

**Evidence tier:** `PRELIMINARY / EXPLORATORY`  
**Locked execution commit:** `c30af67665fe80eb818765059c863d70889beb73` (`dirty: false`)  
**Verdict:** **`4/8` preregistered gates PASS (`N1` PASS `13/13`, `N2` PASS `13/13`, `R1` PASS `4/4`, `R2` PASS `4/4`; `B1` FAIL `6/14`, `B2` FAIL `8/14`, `F1` FAIL `0/8`, `F2` FAIL `0/8`)**

*(Prior-panel scope note: `L16_FRESH` was previously evaluated in `M2D-L16`/`M2D-L17` and informed `ALPHA_PRIMARY = 0.75`; accordingly, `N1`, `N2`, `R1`, and `R2` represent exploratory reuse of an archived held-out panel, whereas `L18_BROADER` (`B1`, `B2`) and closed-loop `FREE_GEN` (`F1`, `F2`) are strictly fresh generalization tests.)*

---

## Story Emerging from the Data

`M2D-L18` tested four connected hypotheses across both `Qwen/Qwen2.5-7B` (`cut21`) and `allenai/OLMo-2-1124-7B` (`cut24`) under exact `0.0` layer and closed-loop free-generation preflight parity (`max_tile_copy_spread = 0.0`, zero gamma clipping across all scoring tokens, `max_norm_err <= 4.77e-7` on float32 intervention vectors before BF16 activation rounding):

1. **Calibration-only norm preservation completes wording-blind full-sentence steering in BOTH model families (`N1` PASS `13/13`, `N2` PASS `13/13`, `7/8` sets in both):**
   - Restoring the local calibration frame radius shrunk by softmax blending ($\gamma(t) = \bar{r}(t)/\hat{r}(t)$, mean `1.63–1.65`, zero clipping) lifted `Qwen/Qwen2.5-7B` from `M2D-L17`'s `57.62%` (`4/8` sets, `W2 FAIL`) to **`61.86% [61.34, 62.37]`** individual / **`70.46% [69.57, 71.35]`** paired at $\alpha = 0.75$ (`label_swap` — defined throughout as contrast-conditioned calibration-label permutation — `38.65% / 30.90%`, `+23.22 pp [+22.47, +23.95]`, matched gain over colon single `+9.80 pp [+9.03, +10.55]`, **`7/8` sets passing**: `a1, a2, a4, b1, b2, b3, b4`; even `a3` hit `55.4%` with swap `46.9%`).
   - Crucially, **pure norm restoration at the exact historical $\alpha = 0.5$** (`dyn_with_colon_a0.5 − raw_ft_a0.5`) already lifted `Qwen` by **`+2.65 pp [+1.88, +3.42]`** ind / **`+2.40 pp [+1.01, +3.75]`** paired (`57.62% -> 60.26%`, **`7/8` sets passing**) and `OLMo-2` by **`+2.84 pp [+2.16, +3.53]`** ind (`62.22% -> 65.06%`, **`7/8` sets passing**), demonstrating that norm restoration at fixed nominal scale was sufficient to recover `7/8` breadth in both model families (without claiming exclusive causation of `M2D-L17`'s historical `W2` miss).
   - In `allenai/OLMo-2-1124-7B`, primary `dyn_with_colon` ($\alpha = 0.75$) cleared **`13/13`** checks of **`N2`**: **`67.49% [66.97, 68.01]`** ind / **`68.89% [68.22, 69.56]`** paired (`label_swap` `29.78% / 26.79%`, **`+37.71 pp [+36.99, +38.40]`**, matched gain over colon single `+22.49 pp [+21.62, +23.33]`, **`7/8` sets passing**: `a1 98.4%, b2 93.8%, b3 83.7%, a2 74.4%, b1 65.5%, b4 64.4%, a3 58.9%`; `a4 = 0.8%` live / `99.5%` swap clean sign inversion).

2. **Exact per-molecule, per-token norm- & coverage-matched dynamic routing strictly beats constant post-colon direction in BOTH model families (`R1` PASS `4/4`, `R2` PASS `4/4`):**
   - Holding both token span (`t >= colon + 1`, colon atlas weight exact `0.0`) AND the exact realized L2 norm of every float32 intervention vector (before BF16 activation rounding) for every molecule at every token identical (`max |norm_dyn - norm_const| = 4.77e-7` Qwen, `2.38e-7` OLMo-2):
     - **`Qwen2.5-7B` (`R1` PASS `4/4`):** `dyn_post_only` (`61.63% / 71.50%`, swap `39.21%`) strictly beat `const_post_only` (`59.23% / 63.44%`) by **`+2.40 pp [+1.67, +3.14]`** ind and **`+8.06 pp [+6.76, +9.31]`** paired.
     - **`OLMo-2-7B` (`R2` PASS `4/4`):** `dyn_post_only` (`67.57% / 72.06%`, swap `30.59%`, `7/8` sets) strictly beat `const_post_only` (`66.62% / 68.64%`) by **`+0.95 pp [+0.39, +1.52]`** ind and **`+3.42 pp [+2.61, +4.24]`** paired — and the same norm-matched routing advantage replicated on the brand-new zero-halogen `L18_BROADER` panel in `OLMo-2` (**`+2.08 pp [+1.36, +2.77]`** ind, **`+3.47 pp [+2.08, +4.85]`** paired).
   - **Pure colon-coverage toggle (`colon_plus_dyn_post − dyn_post_only`, bit-identical post-colon fields):** `Qwen`'s confidence intervals crossed zero (`+0.38 pp [-0.33, +1.09]` ind, `+0.07 pp [-1.15, +1.28]` ass — no demonstrated benefit), whereas `OLMo-2` showed a statistically significant paired penalty (`-0.35 pp [-0.86, +0.18]` ind, **`-2.89 pp [-3.81, -2.00]`** ass). Moving off the colon AND rotating dynamically across post-colon tokens are both causally beneficial; adding a colon patch offers no demonstrated benefit in `Qwen` and significantly degrades paired assignment in `OLMo-2`.

3. **Broader zero-halogen scaffolds (`L18_BROADER`: `methyl`, `methoxy`, `pyridyl` on site-neutral `s1..s8`) produce real, causally reversing wording-blind signal in all three chemical families, but fall below the strict preregistered thresholds (`B1` FAIL `6/14`, `B2` FAIL `8/14`):**
   - Across `900` brand-new zero-halogen, unique-motif isomer pairs with non-stereogenic attachment roots (`300` `methyl`, `300` `methoxy`, `300` heteroaromatic `C5N` `pyridyl` — zero overlap with `127,452` historical keys and `111,404` excluded scaffolds; remote substituent stereocenters elsewhere on a scaffold remain permitted):
     - **`OLMo-2-7B` (`B2` FAIL `8/14`):** `dyn_with_colon` reached **`53.86% [53.31, 54.43]`** ind / **`57.12% [56.07, 58.18]`** paired (`label_swap` `46.55% / 43.26%`, **`+7.32 pp [+6.42, +8.23]`**, gain over colon single `+3.86 pp [+3.05, +4.66]`, beating all 4 shuffles `50.15%` and `desc_15d` `50.26%`, clearing **`5/8` sets**: `s6 62.5%, s1 59.3%, s3 58.9%, s5 58.1%, s7 56.5%`, while `s4 = 34.6%` live / `62.6%` swap mirrored `a4`). Post-only `dyn_post_only` rose further to **`54.31% / 57.67%`** (`swap 45.30% / 42.56%`, `6/8` sets passing including `s8 59.4%`): **`methoxy 55.9%`**, **`methyl 54.5%`**, **`pyridyl 52.6%`** (all three cleanly reversing on swap: `43.0%, 46.3%, 46.6%`).
     - **`Qwen2.5-7B` (`B1` FAIL `6/14`):** Smaller but consistent causal reversal: **`51.08% [50.48, 51.68]`** ind / **`51.99% [50.89, 53.08]`** paired (`label_swap` `48.95% / 47.81%`, **`+2.12 pp [+1.24, +3.00]`**, beating all shuffles `50.42%` and `desc_15d` `49.97%`; `s1 = 59.5%`, `s4 = 56.1%`, `example = 62.7%` vs swap `39.8%`; `methyl 51.3%, methoxy 51.0%, pyridyl 50.9%`).
   - **Two plausible mechanistic contributors to `L18_BROADER` attenuation relative to `L16_FRESH`:**
     1. *Molecular-side separability (zero-LLM offline 2D ridge diagnostic with L2 unit-normalized predictions on the sealed bundle):* `L16_FRESH` halogen-anchored `K_topo` separates test pairs at `99.61%` ind / `100.00%` paired, whereas the first-pass unified zero-halogen `K_topo_general` separates `L18_BROADER` at `67.06%` ind / `83.11%` paired (`methoxy 74.50%`, `methyl 65.83%`, `pyridyl 60.83%` — matching the exact per-family ordering observed in `OLMo-2`).
     2. *Language-side calibration oracle diagnostic (matched dynamic arms at $\alpha = 0.75$, `dyn_with_colon / dyn_post_only`):* The text-only calibration oracle fell from `58.33% / 58.33%` (`Qwen`) and `75.00% / 66.67%` (`OLMo-2`) on the concrete halogen prefix down to `41.67% / 56.25%` (`Qwen`) and `60.42% / 56.25%` (`OLMo-2`) on the abstract `"two functional sites in the {ortho|meta|para} orientation"` prefix. Note that the text-only oracle is an imperfect diagnostic rather than a hard performance ceiling (`Qwen`'s broader `dyn_with_colon` molecular score `51.08%` exceeds its matched `dyn_with_colon` oracle `41.67%`).
   - **Living vs. static spectral control on `L18_BROADER`:** `broader_topo_live − broader_topo_static_e2e` was `+0.29 pp [-0.52, +1.10]` ind / `+0.69 pp [-0.87, +2.22]` ass in `Qwen` and `+0.63 pp [-0.04, +1.31]` ind / `+1.01 pp [-0.29, +2.33]` ass in `OLMo-2` — again no statistically confirmed living advantage (`95%` CIs cross `0`).

4. **Unconstrained greedy free generation from base models failed under the locked first-sentence cutoff (`F1` FAIL `0/8`, `F2` FAIL `0/8`, `0.00%` parsed) — with a sharp distinction between first-sentence stereochemical boilerplate and unsteered second-sentence mentions:**
   - Under the preregistered first-sentence parser cutoff on `gen_lead_hal` (`"...Relative ring geometry: In this molecule, the two groups"`), unpatched `Qwen` greedily emitted `" are on the same side of the ring, so the ring is cis."` and unpatched `OLMo-2` emitted `" attached to the ring are both on the same side of the ring. This is called a 'cis..."` — and **even the exact text-only `ortho/meta/para` oracle (`oracle_3`) failed to emit a first-sentence positional label in either base model** (`0/3` parsed on `oracle_3`, `0/360` parsed on `topo_live` in both models).
   - Inspecting beyond the locked first-sentence cutoff reveals an important nuance in `Qwen`: after completing its `"cis"` first sentence, `Qwen` frequently emitted `"The substituents are in the ortho position"` in its **second** sentence (`182/360` live, `187/360` `label_swap`, `178/360` shuffle, and `1/3` `oracle_3`). Because live, swap, and shuffle rates are virtually identical, this second-sentence mention reflects unsteered boilerplate rather than useful positional discrimination, confirming that the locked parser appropriately abstained and preserving both `F1`/`F2` failures.
   - Similarly, on `gen_bare_hal` (`"...Relative ring geometry:"`), `Qwen` recited `" ortho, meta, or para"` (`360/360` `"conflict"`) while `OLMo-2` wrote generic textbook prose (`" The relative ring geometry is determined by the substituents..."`, `359/360` `"none"`).
   - Future free-generation tests should distinguish failure to express an answer within the first sentence from failure to steer positional choice at all, using an instruction-tuned recipient or a prompt verified via its text-only oracle to emit single-isomer positional clauses.

---

## 1. Preregistered Gate Table (`N1`–`F2`, `N_BOOT = 9999`, 95% Stratified Bootstrap CIs)

| Gate | Model / Track / Arm | Primary Metric `[95% CI]` | Paired / Secondary `[95% CI]` | Control / Swap | Key Diff `[95% CI]` | Checks / Breadth | Verdict |
|---|---|---:|---:|---:|---:|---|---|
| **`N1`** | `Qwen cut21` · reused `L16_FRESH` · `dyn_with_colon` ($\alpha=0.75$) | **61.86%** `[61.34, 62.37]` | **70.46%** `[69.57, 71.35]` | `label_swap 38.65% / 30.90%` | vs colon `+9.80 pp [+9.03, +10.55]` | **`13/13`** · **`7/8`** | **PASS** |
| **`N2`** | `OLMo-2 cut24` · reused `L16_FRESH` · `dyn_with_colon` ($\alpha=0.75$) | **67.49%** `[66.97, 68.01]` | **68.89%** `[68.22, 69.56]` | `label_swap 29.78% / 26.79%` | vs colon `+22.49 pp [+21.62, +23.33]` | **`13/13`** · **`7/8`** | **PASS** |
| **`R1`** | `Qwen cut21` · reused `L16_FRESH` · `dyn_post_only` vs `const_post_only` | **61.63%** `[61.13, 62.14]` | **71.50%** (`const 63.44%`) | `const 59.23%` · `swap 39.21%` | `ind +2.40 pp [+1.67, +3.14]` · `ass +8.06 pp [+6.76, +9.31]` | **`4/4`** | **PASS** |
| **`R2`** | `OLMo-2 cut24` · reused `L16_FRESH` · `dyn_post_only` vs `const_post_only` | **67.57%** `[67.02, 68.08]` | **72.06%** (`const 68.64%`) | `const 66.62%` · `swap 30.59%` | `ind +0.95 pp [+0.39, +1.52]` · `ass +3.42 pp [+2.61, +4.24]` | **`4/4`** | **PASS** |
| **`B1`** | `Qwen cut21` · brand-new `L18_BROADER` (`s1..s8`) · `dyn_with_colon` | 51.08% `[50.48, 51.68]` | 51.99% `[50.89, 53.08]` | `label_swap 48.95% / 47.81%` | vs colon `+1.55 pp [+0.65, +2.43]` | `6/14` · `2/8` | **FAIL** |
| **`B2`** | `OLMo-2 cut24` · brand-new `L18_BROADER` (`s1..s8`) · `dyn_with_colon` | 53.86% `[53.31, 54.43]` | 57.12% `[56.07, 58.18]` | `label_swap 46.55% / 43.26%` | vs colon `+3.86 pp [+3.05, +4.66]` | `8/14` · `5/8` | **FAIL** |
| **`F1`** | `Qwen cut21` · `L16_FRESH` 180-pair `gen_lead_hal` (greedy 20 tok) | `pair_disc` 50.00% | `exact3` 0.00% (`0%` parsed) | `swap/shuf/unp` 50.00% | `0.00 pp` | `0/8` | **FAIL** |
| **`F2`** | `OLMo-2 cut24` · `L16_FRESH` 180-pair `gen_lead_hal` (greedy 20 tok) | `pair_disc` 50.00% | `exact3` 0.00% (`0%` parsed) | `swap/shuf/unp` 50.00% | `0.00 pp` | `0/8` | **FAIL** |

---

## 2. Deconfounded Factorial, Norm-Restoration, & Pure Colon-Coverage Breakdown (`full_mean_lp`)

| Contrast / Arm (`L16_FRESH`, `a1..b4`) | `Qwen2.5-7B cut21` | `OLMo-2-7B cut24` |
|---|---:|---:|
| `raw_ft_a0.5` (`M2D-L17` baseline, ind / ass / norm) | 57.62% / 66.83% (`1.176`) | 62.22% / 68.21% (`0.531`) |
| `dyn_with_colon_a0.5` (norm-restored α=0.5, ind / ass / breadth / norm) | **60.26% / 69.24%** (`7/8`, `1.806`) | **65.06% / 66.57%** (`7/8`, `0.800`) |
| Pure norm restoration at fixed α=0.5 (`ind` / `ass` 95% CI) | **`+2.65 pp [+1.88, +3.42]`** / `+2.40 pp [+1.01, +3.75]` | **`+2.84 pp [+2.16, +3.53]`** / `-1.64 pp [-2.61, -0.68]` |
| `const_post_only` α=0.75 (exact norm-matched, ind / ass / norm) | 59.23% / 63.44% (`2.612`) | 66.62% / 68.64% (`1.090`) |
| `dyn_post_only` α=0.75 (ind / ass / swap / norm) | **61.63% / 71.50%** (`39.21%`, `2.612`) | **67.57% / 72.06%** (`30.59%`, `1.090`) |
| `colon_plus_dyn_post` α=0.75 (bit-identical post-colon + colon) | 62.01% / 71.57% (`2.666`) | 67.22% / 69.17% (`1.151`) |
| `dyn_with_colon` α=0.75 (primary `N1`/`N2`, ind / ass / breadth / norm) | **61.86% / 70.46%** (`7/8`, `2.708`) | **67.49% / 68.89%** (`7/8`, `1.199`) |
| **Pure dynamic routing (`dyn_post_only − const_post_only`, `R1`/`R2`)** | **`+2.40 pp [+1.67, +3.14]`** ind / **`+8.06 pp [+6.76, +9.31]`** ass | **`+0.95 pp [+0.39, +1.52]`** ind / **`+3.42 pp [+2.61, +4.24]`** ass |
| **With-colon routing (`dyn_with_colon − const_with_colon`)** | **`+2.95 pp [+2.23, +3.66]`** ind / **`+7.07 pp [+5.82, +8.32]`** ass | **`+1.46 pp [+0.92, +1.99]`** ind / **`+0.96 pp [+0.17, +1.75]`** ass |
| **Pure colon-coverage toggle (`colon_plus_dyn_post − dyn_post_only`)** | `+0.38 pp [-0.33, +1.09]` ind / `+0.07 pp [-1.15, +1.28]` ass | `-0.35 pp [-0.86, +0.18]` ind / **`-2.89 pp [-3.81, -2.00]`** ass |
| Max per-(mol,tok) L2 norm discrepancy (`dyn_post_only` vs `const_post_only`) | `4.77e-7` | `2.38e-7` |

---

## 3. Broader Zero-Halogen Panel (`L18_BROADER`, 900 Pairs, Site-Neutral `s1..s8`)

| Metric / Chemical Family (`full_mean_lp`) | `Qwen2.5-7B cut21` (`dyn_wc` / `dyn_po`) | `OLMo-2-7B cut24` (`dyn_wc` / `dyn_po`) |
|---|---:|---:|
| Pooled `s1..s8` Live Ind / Ass (`label_swap` Ind) | `51.08% / 51.99%` (`48.95%`) · `po 51.40% / 52.62%` | `53.86% / 57.12%` (`46.55%`) · `po 54.31% / 57.67%` (`45.30%`) |
| **`methoxy`** (`-OCH3` ether, zero halogens; live / swap Ind) | `51.0%` (`48.3%`) · `po 51.2%` (`49.5%`) | **`55.3%`** (`45.0%`) · `po` **`55.9%`** (`43.0%`) |
| **`methyl`** (`-CH3` hydrocarbon, zero halogens; live / swap Ind) | `51.3%` (`49.5%`) · `po 51.7%` (`47.6%`) | `53.4%` (`46.9%`) · `po` **`54.5%`** (`46.3%`) |
| **`pyridyl`** (`C5N` heteroaromatic ring, zero halogens; live / swap Ind) | `50.9%` (`49.1%`) · `po 51.3%` (`50.6%`) | `52.9%` (`47.8%`) · `po` **`52.6%`** (`46.6%`) |
| Pure norm-matched routing (`dyn_post_only − const_post_only`) | `-0.47 pp [-1.34, +0.39]` ind / `+0.15 pp [-1.40, +1.68]` ass | **`+2.08 pp [+1.36, +2.77]`** ind / **`+3.47 pp [+2.08, +4.85]`** ass |
| Living minus static spectral (`topo_live − topo_static_e2e`) | `+0.29 pp [-0.52, +1.10]` ind / `+0.69 pp [-0.87, +2.22]` ass | `+0.63 pp [-0.04, +1.31]` ind / `+1.01 pp [-0.29, +2.33]` ass |
| Text-only exact oracle (`dyn_with_colon` / `dyn_post_only` Ind) | `41.67%` / `56.25%` | `60.42%` / `56.25%` |
| Passing sets `s1..s8` (`ind > 55%` & `swap < 45%`) | `2/8` (`s1, s4`) · `po 1/8` (`s1`) | `5/8` (`s1, s3, s5, s6, s7`) · `po 6/8` (`s1, s3, s5, s6, s7, s8`) |

---

## 4. Runtime Parity, Integrity & Receipts

- **Execution metadata:** Logged CUDA run completed in `15,171.45 s` (`Qwen` `6,991.64 s`, `OLMo-2` `8,172.75 s`; `precision = bfloat16`, stored scoring arrays `float32`, `sdpa`, `batch_size = 60`, `max_tile_copy_spread = 0.000e+00`).
- **Exact `0.0` preflight parity:** Both layer hooks (`halogen` + `broader`) AND both closed-loop free-generation parity checks (`halogen` + `broader`) passed in both models with exact `0.0` zero-error terms, `0` token mismatches, `0` tile mismatches, `cpu_vs_gpu_w/gamma <= 4.18e-7` (`max = 4.1723e-7`), and strictly positive active shifts.
- **Zero gamma clipping & exact realized norm matching:** `total_capped = 0` across all scoring tokens in both models (`gamma` max `2.08–2.35 < 4.0`); `max |norm_dyn - norm_const| <= 4.77e-7` on float32 intervention vectors (before BF16 activation rounding) across every molecule and token.
- **Deterministic replay & archive custody:** Two independent runs of `experiments/molecular_2d_wording_blind_v2/analyze.py` produced byte-identical `summary.json`. All 6 archived data receipts verified via `receipts.sha256` (`bundle_lock.json`, `bundle_manifest.json`, `raw/part_wording_blind_v2.npz`, `raw/free_gen.json`, `raw/run_meta.json`, `summary.json`). Because repository `.gitignore` excludes large binary `*.npz` arrays, `raw/part_wording_blind_v2.npz` (`49 MB`, SHA-256 `bba0699a4db1d2ee5b79535cd3cbde616eed658e2de2b3f2e8a761877e3a515f`) and the sealed molecular bundle `molecular_l18.npz` (`19 MB`, SHA-256 `76b8b2bd0356ba9b176a56302cbab7432815db787593fd4c912e80e2a588784c`) are retained in external binary archive custody alongside the repository; see `README.md` for tracked-only and full 6-receipt verification commands.
