# M2D-L19B Results — Pure-Physics Ring-Spectral Zero-Halogen Geometry, Concrete Site-Neutral Calibration, & Fresh Confirmatory Broader-Scaffold Transfer

**Evidence tier:** `PRELIMINARY / EXPLORATORY` *(includes strictly fresh confirmatory zero-halogen generalization panel `L19_BROADER_FRESH` alongside exploratory apples-to-apples 2×2 replay on archived `L18_BROADER`)*  
**Locked execution commit:** `eff3a9430851700db9b26ee78354a99f8cb93d6b` (`dirty: false`, `provenance_mode: exported_bundle_sha_verified`)  
**Overall Two-Tier Verdict:** **`TIER_2_FULL_MASTERY_BOTH`**
- **Tier 1 (`CAUSAL SIGNAL CONFIRMED`): `2/2` PASS** — **`T1_Qwen`** (`9/9`), **`T1_OLMo2`** (`9/9`)
- **Tier 2 (`FULL MASTERY CLEARED`): `2/2` PASS** — **`T2_Qwen`** (`14/14`), **`T2_OLMo2`** (`14/14`)
- **Independent Norm-Matched Dynamic Routing Gates (`R1`/`R2`): `0/2` PASS** — **`R1_Qwen`** (`3/4`, `ind +1.15 pp` significant, `ass +0.39 pp` crosses zero) and **`R2_OLMo2`** (`2/4`, `const_post_only` reached `65.50% / 73.32%`, beating `dyn_post_only` by `1.84 pp` ind / `8.38 pp` ass under the new concrete wording).

---

## Story Emerging from the Data

`M2D-L19B` tested whether explicitly computed, label-blind, zero-knob aromatic ring-spectral geometry (`K_topo_ring_spectral`, zero neural networks, zero family branches, zero halogen rules) paired with a bundled concrete site-neutral calibration wording (`new_wording`) transfers spatial ring relationships into two independent frozen 7B language models (`Qwen/Qwen2.5-7B` `cut21` and `allenai/OLMo-2-1124-7B` `cut24`) across **`900` brand-new, strictly cross-family-unique zero-halogen isomer pairs (`L19_BROADER_FRESH`: `300` `methyl`, `300` `methoxy`, `300` heteroaromatic `C5N` `pyridyl`, zero overlap with `133,752` historical keys and `115,905` excluded scaffolds, `max_mass_error_da = 5.68e-14`)**:

1. **Tier 2 Full Mastery cleared in BOTH independent 7B model families across ALL THREE zero-halogen chemical families (`T1_Qwen 9/9`, `T2_Qwen 14/14`, `T1_OLMo2 9/9`, `T2_OLMo2 14/14`):**
   - **`Qwen/Qwen2.5-7B` (`cut21`, `dyn_post_only__topo_ring_live` on `L19_BROADER_FRESH`):** **`61.43% [60.87, 61.97]`** ind / **`68.18% [67.32, 69.04]`** paired (`same_choice = 60.50%`), reversing cleanly under `label_swap` (`38.52% / 32.85%`, **`+22.91 pp [+22.11, +23.70]`**), beating `colon_single` (`50.96%`, **`+10.47 pp [+9.65, +11.26]`**), all 4 shuffles (`max 52.31% / 52.74%`), and `desc_15d` (`50.15%`), clearing **`6/8` unseen site-neutral sentence sets** (`s5 80.3%, s4 76.5%, s1 71.8%, s6 59.3%, s2 57.2%, s7 55.2%`; `example 82.8%`). All three zero-halogen families performed uniformly: **`pyridyl 61.88% / 68.25%`**, **`methyl 61.27% / 68.17%`**, **`methoxy 61.15% / 68.12%`** (swap `39.00% / 38.65% / 37.92%`).
   - **`allenai/OLMo-2-1124-7B` (`cut24`, `dyn_post_only__topo_ring_live` on `L19_BROADER_FRESH`):** **`63.65% [63.29, 64.01]`** ind / **`64.94% [64.33, 65.54]`** paired (`same_choice = 37.53%`), reversing cleanly under `label_swap` (`36.05% / 34.61%`, **`+27.60 pp [+27.07, +28.13]`**), beating `colon_single` (`51.51%`, **`+12.14 pp [+11.34, +12.90]`**), all 4 shuffles (`max 53.83% / 54.44%`), and `desc_15d` (`50.06%`), clearing **`5/8` unseen site-neutral sentence sets** (`s7 82.7%, s1 81.3%, s5 71.1%, s6 68.7%, s8 67.7%`; `example 80.7%`, `familiar 94.0%`). All three zero-halogen families performed uniformly: **`methoxy 63.81% / 65.29%`**, **`pyridyl 63.67% / 65.00%`**, **`methyl 63.48% / 64.54%`** (swap `35.90% / 36.38% / 35.88%`).
   - *(Scope precision: Because `K_topo_ring_spectral` explicitly computes cyclic arc distances and ring-projected spectral observables on aromatic 6-rings, these passing gates establish **causal wording-blind transfer of explicitly computed general ring geometry** into frozen language models across zero-halogen scaffolds, rather than unsupervised rediscovery of cyclic distance from scratch.)*

2. **Clean two-step molecular decomposition — ring-free count topology already lifts transfer, and explicit ring geometry supplies the second leap:**
   - **Ring-free ablation (`dyn_post_only__topo_count_glob_live`, ZERO ring selector, ZERO cyclic-distance histograms):** Replacing binary fingerprints with square-root count Tanimoto + global shortest-path/resistance alone produced statistically significant gains over `M2D-L18`'s binary `K_topo_general` in **both** models: **`Qwen 57.05% [56.34, 57.75]`** ind / **`62.75%`** ass (**`+1.86 pp [+1.00, +2.75]`** ind, **`+2.51 pp [+0.96, +4.07]`** ass; `methoxy 58.9%, pyridyl 56.6%, methyl 55.6%`) and **`OLMo-2 55.34% [54.85, 55.83]`** ind / **`57.32%`** ass (**`+1.22 pp [+0.58, +1.85]`** ind, `+1.18 pp [-0.10, +2.46]` ass; `methoxy 56.6%, methyl 55.8%, pyridyl 53.6%`).
   - **Explicit ring-spectral increment (`ring_spec − count_glob`):** Adding the 24 ring-projected cyclic/spectral features delivered a large additional jump in both models: **`+4.38 pp [+3.50, +5.26]`** ind / **`+5.43 pp [+3.99, +6.92]`** ass in `Qwen`, and **`+8.31 pp [+7.72, +8.93]`** ind / **`+7.62 pp [+6.53, +8.72]`** ass in `OLMo-2`.

3. **Exact 2×2 Molecular-Kernel × Bundled-Wording Attribution reveals strong pooled positive synergy replicated across BOTH `L19_BROADER_FRESH` and `L18_BROADER`:**
   - Neither upgrade alone accounted for the full jump; combining sharper molecular geometry with the concrete site-neutral wording bundle (`new_wording`, which bundles the concrete neutral prefix, explicit numerical `(1,2)/(1,3)/(1,4)` locants, and updated calibration frames) produced statistically significant **positive interaction synergy** on individual accuracy at the pooled level in **both** models and **both** panels, across **all 6/6 fresh family comparisons** and **5/6 archived family comparisons** (archived `Qwen` `methoxy` synergy was `+1.56 pp [-0.56, +3.71]`, crossing zero; also note that `OLMo-2`'s `2-4` positional contrast showed a significant negative interaction on both panels: `-3.08 pp [-4.60, -1.56]` fresh and `-2.61 pp [-4.29, -0.96]` archived):
     - **`Qwen` (`L19_BROADER_FRESH`):** `51.27%` (`oldW+oldK`) -> `52.90%` (`oldW+newK`, `+1.62 pp`) / `55.19%` (`newW+oldK`, `+3.92 pp`) -> **`61.43%`** (`newW+newK`, total **`+10.16 pp [+9.34, +10.97]`**, **synergy `+4.62 pp [+3.40, +5.83]`**; `ass` total `+16.10 pp`, synergy `+4.57 pp`). Replicated at the pooled level on exploratory `L18_BROADER` (`51.40% -> 61.02%`, total `+9.62 pp`, synergy `+4.18 pp`).
     - **`OLMo-2` (`L19_BROADER_FRESH`):** `54.62%` (`oldW+oldK`) -> **`60.42%`** (`oldW+newK`, **`+5.80 pp`** pure molecular gain even under the old wording!) / `54.12%` (`newW+oldK`, `-0.51 pp`) -> **`63.65%`** (`newW+newK`, total **`+9.03 pp [+8.33, +9.74]`**, **synergy `+3.74 pp [+2.90, +4.60]`**; `molGain@newW = +9.53 pp`). Replicated at the pooled level on exploratory `L18_BROADER` (`54.31% -> 63.51%`, total `+9.21 pp`, synergy `+4.14 pp`).
     - Across subgroups on `L19_BROADER_FRESH`, `pyridyl` achieved the largest total individual gain in **both** models (`Qwen +11.29 pp`, `OLMo-2 +9.98 pp`).

4. **Honest Surprise on Norm-Matched Routing (`R1_Qwen` FAIL `3/4`, `R2_OLMo2` FAIL `2/4`) & Living-vs-Static Null:**
   - Under `new_wording` on `L19_BROADER_FRESH` (with exact per-`(molecule, token)` float32 L2 norm matching `<= 4.77e-7` Qwen, `<= 2.39e-7` OLMo-2 before BF16 activation rounding):
     - In `Qwen` (`R1_Qwen` `3/4`), `dyn_post_only` (`61.43% / 68.18%`) significantly beat `const_post_only` (`60.28% / 67.79%`) on individual accuracy (**`+1.15 pp [+0.37, +1.92]`**), while paired assignment (`+0.39 pp [-0.86, +1.64]`) crossed zero.
     - In `OLMo-2` (`R2_OLMo2` `2/4`), exact norm-matched **`const_post_only` reached `65.50% ind / 73.32% ass`**, outperforming `dyn_post_only` (`63.65% / 64.94%`) by `1.84 pp` ind and `8.38 pp` ass — paralleling `OLMo-2`'s `new_wording` text-only oracle (`const_post_only` `64.58% / 75.00%` vs `dyn_post_only` `64.58% / 58.33%`). A candidate explanation requiring direct causal testing is that tighter cross-token alignment of the post-colon calibration frames under `new_wording` allows a single mean direction to outperform noisy token-by-token routing in `OLMo-2`.
   - **End-to-end living vs. static spectral (`topo_ring_live − topo_ring_static_e2e`, combining anchor settlement and query CLR):** All **eight** 95% CIs across both models, both metrics (`ind` and `ass`), and both panels (`4` on `L19_BROADER_FRESH` and `4` on `L18_BROADER`) crossed zero (`Qwen L19 -0.30 pp [-1.06, +0.46]` ind / `-0.50 pp [-1.67, +0.65]` ass; `OLMo-2 L19 -0.06 pp [-0.53, +0.41]` ind / `+0.60 pp [-0.21, +1.40]` ass) — no confirmed living advantage over static spectral settlement on this frozen snapshot panel.

---

## 1. Preregistered Gate Table (`L19_BROADER_FRESH`, `900` Brand-New Zero-Halogen Pairs, `N_BOOT = 9999`)

| Gate | Model / Tier | Primary `[95% CI]` | Paired `[95% CI]` | `label_swap` | Key Diff `[95% CI]` | Checks / Breadth | Verdict |
|---|---|---:|---:|---:|---|---:|---|
| **`T1_Qwen`** | `Qwen2.5-7B cut21` · Tier 1 Causal | **61.43%** `[60.87, 61.97]` | **68.18%** `[67.32, 69.04]` | `38.52% / 32.85%` | `live−swap +22.91 pp [+22.11, +23.70]` | `9/9` · `6/8` | **PASS** |
| **`T2_Qwen`** | `Qwen2.5-7B cut21` · Tier 2 Mastery | **61.43%** `[60.87, 61.97]` | **68.18%** `[67.32, 69.04]` | `38.52% / 32.85%` | `vs colon +10.47 pp [+9.65, +11.26]` | `14/14` · `6/8` | **PASS** |
| **`T1_OLMo2`** | `OLMo-2-7B cut24` · Tier 1 Causal | **63.65%** `[63.29, 64.01]` | **64.94%** `[64.33, 65.54]` | `36.05% / 34.61%` | `live−swap +27.60 pp [+27.07, +28.13]` | `9/9` · `5/8` | **PASS** |
| **`T2_OLMo2`** | `OLMo-2-7B cut24` · Tier 2 Mastery | **63.65%** `[63.29, 64.01]` | **64.94%** `[64.33, 65.54]` | `36.05% / 34.61%` | `vs colon +12.14 pp [+11.34, +12.90]` | `14/14` · `5/8` | **PASS** |
| **`R1_Qwen`** | `Qwen2.5-7B cut21` · Routing | `dyn 61.43%` vs `const 60.28%` | `68.18%` vs `67.79%` | `38.52%` | `ind +1.15 [+0.37, +1.92]` · `ass +0.39 [-0.86, +1.64]` | `3/4` | **FAIL** |
| **`R2_OLMo2`** | `OLMo-2-7B cut24` · Routing | `dyn 63.65%` vs `const 65.50%` | `64.94%` vs `73.32%` | `36.05%` | `ind -1.84 [-2.36, -1.31]` · `ass -8.38 [-9.21, -7.54]` | `2/4` | **FAIL** |

---

## 2. Per-Family, Ring-Free Ablation, & 2×2 Attribution Breakdown (`L19_BROADER_FRESH`, `full_mean_lp`)

| Condition / Attribution (`L19_BROADER_FRESH`) | `Qwen2.5-7B cut21` (`ind / ass`) | `OLMo-2-7B cut24` (`ind / ass`) |
|---|---:|---:|
| `old_wording + old_kernel` (`M2D-L18` baseline) | `51.27% / 52.08%` | `54.62% / 58.32%` |
| `old_wording + new_kernel` (`K_topo_ring_spectral`) | `52.90% / 55.46%` (`+1.62 / +3.38 pp`) | `60.42% / 67.75%` (`+5.80 / +9.43 pp`) |
| `new_wording + old_kernel` (`K_topo_general`) | `55.19% / 60.24%` (`+3.92 / +8.15 pp`) | `54.12% / 56.14%` (`-0.51 / -2.18 pp`) |
| `new_wording + count_glob` (**ring-free ablation**) | **`57.05% / 62.75%`** (`+1.86 / +2.51 pp` vs `oldK`) | **`55.34% / 57.32%`** (`+1.22 / +1.18 pp` vs `oldK`) |
| `new_wording + new_kernel` (**PRIMARY `T1`/`T2`**) | **`61.43% / 68.18%`** (`+4.38 / +5.43 pp` vs `count_glob`) | **`63.65% / 64.94%`** (`+8.31 / +7.62 pp` vs `count_glob`) |
| **Total 2×2 Upgrade Gain & Synergy (`ind`)** | **`+10.16 pp [+9.34, +10.97]`** · syn **`+4.62 pp [+3.40, +5.83]`** | **`+9.03 pp [+8.33, +9.74]`** · syn **`+3.74 pp [+2.90, +4.60]`** |
| **`methoxy` (`-OCH3`)** primary / swap / 2×2 total gain | **`61.15% / 68.12%`** (`sw 37.92%`, `+9.02 pp`) | **`63.81% / 65.29%`** (`sw 35.90%`, `+7.29 pp`) |
| **`methyl` (`-CH3`)** primary / swap / 2×2 total gain | **`61.27% / 68.17%`** (`sw 38.65%`, `+10.17 pp`) | **`63.48% / 64.54%`** (`sw 35.88%`, `+9.81 pp`) |
| **`pyridyl` (`C5N` ring)** primary / swap / 2×2 total gain | **`61.88% / 68.25%`** (`sw 39.00%`, **`+11.29 pp`**) | **`63.67% / 65.00%`** (`sw 36.38%`, **`+9.98 pp`**) |
| End-to-end static spectral `topo_ring_static_e2e` | `61.73% / 68.68%` (`live−stat -0.30 / -0.50 pp`) | `63.72% / 64.35%` (`live−stat -0.06 / +0.60 pp`) |
| `dyn_with_colon` diagnostic (`post_only − with_colon`) | `61.85% / 67.42%` (`-0.42 / +0.76 pp`) | `63.73% / 65.79%` (`-0.08 / -0.85 pp`) |

---

## 3. Runtime Parity, Provenance, & External Binary Custody

- **Execution metadata:** Logged CUDA run completed in `6,550.66 s` (`Qwen 3,047.30 s`, `OLMo-2 3,498.95 s`; `device = cuda`, `precision = bfloat16`, stored scoring arrays `float32`, `sdpa`, `batch_size = 60`, `max_tile_copy_spread = 0.000e+00`).
- **Provenance & exact `0.0` parity:** `provenance_mode = exported_bundle_sha_verified` (both `run_gpu.py` and imported `molecular_2d_wording_blind_v2/run_gpu.py` verified against sealed `lock.json["code_sha256"]` at commit `eff3a9430851700db9b26ee78354a99f8cb93d6b`, `dirty: false`). Exact `0.0` layer parity passed on both `new_wording` and `old_wording` for both models; `total_gamma_capped = 0` across all wordings (`gamma_max = 1.93–2.17 < 4.0`); exact float32 vector norm matching `<= 4.77e-7` (`Qwen`) and `<= 2.39e-7` (`OLMo-2`, actual `2.384e-7`) before BF16 activation rounding.
- **Cohort integrity:** `L19_BROADER_FRESH` (`900` pairs, `1,800` molecules, `900` carbon-skeleton scaffolds, `cross_family_unique: True`, `max_mass_error_da = 5.68e-14`) had zero overlap with `133,752` excluded keys and `115,905` excluded scaffolds (`L1..L18`); archived `L18_BROADER` cross-family secondary-motif counts (`cal = 49/900`, `test = 60/900`) are recorded in `bundle_lock.json`.
- **Deterministic replay & archive custody:** Two independent runs of `experiments/molecular_2d_broader_scaffolds/analyze.py` produced byte-identical `summary.json`. Because `.gitignore` excludes `*.npz` binaries, `raw/part_broader_scaffolds.npz` (`29 MB`) and `molecular_l19b.npz` (`30 MB`) are retained in external binary archive custody alongside the repository; see `README.md` for tracked-only (`4/4`) and full (`5/5`) SHA-256 verification commands.
