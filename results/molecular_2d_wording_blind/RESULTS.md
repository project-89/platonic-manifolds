# M2D-L17 Results — Wording-Blind Full-Sentence Steering & End-to-End Living-vs-Static Anchor Test

**Evidence tier:** `PRELIMINARY / EXPLORATORY`  
**Locked execution commit:** `aa4308d51da5c4d1cc8f2e185d5b40cb3b5d62c5` (`dirty: false`)  
**Verdict:** **`1/6` preregistered gates PASS (`W4` PASS `13/13`; `W2` FAIL `12/13`, breadth only; `W1`, `W3`, `W5`, `W6` FAIL)**

---

## Story Emerging from the Data

`M2D-L16` established that a frozen molecular bond graph steers unmodified unfamiliar full sentences (`a1..b4`) across both the independently held-out `L16_FRESH` panel and an independent model family (`allenai/OLMo-2-1124-7B`) once the single-token patch is moved to each set's branching stem and recalibrated there, while directly measuring `58°–85°` 2D plane rotation between the colon `":"` and post-colon stems `a1..b3`. Two major questions remained open: (1) can a frozen molecular graph steer those unmodified full sentences **completely wording-blind** (zero knowledge of `a1..b4` wording, stems, or branch positions, scored strictly on the full post-colon sentence `full_mean_lp`), and (2) does full end-to-end living geometry (`dK/dt ≠ 0`, Coherence Capital anchor settling + living CLR query insertion) outperform true end-to-end static spectral geometry (`dK/dt = 0`, zero anchor settling, zero CLR)?

`M2D-L17` tested three hypotheses head-to-head on all 900 isomer pairs of the reused, independently held-out `L16_FRESH` panel (disjoint from L8 references and calibration pairs, first evaluated in `M2D-L16`) across both `Qwen/Qwen2.5-7B` and `allenai/OLMo-2-1124-7B` (batch-60 matched, exact `0.0` preflight parity across all 12 Qwen + 11 OLMo-2 layers and all 4 cascades, `max_tile_copy_spread = 0.0`, exact `0.0` `b4` self-consistency):

1. **First preregistered wording-blind full-sentence causal steering PASS (`W4` in `OLMo-2-7B`), plus `W2` FAIL (`12/13`, breadth only, in `Qwen2.5-7B`) and `7/8` diagnostic breadth at unit scale in both families:**
   - Building a purely analytical, gauge-invariant 85-entry local 2D frame atlas from the colon plus **8 strictly disjoint generic chemical prose clauses** (`0` 2-gram / `0` 3-gram overlap with `a1..b4` and `example`, zero neural networks, zero backpropagation), centered neutral cosine routing ($\tau = 10.0$) reduced both principal angles between the wording-blind frame and every primary nonempty stem's true branch plane in both architectures (by **`5.97°–30.41°`** across all primary nonempty stems, from `8.70° / 5.97°` on `OLMo-2 a3` up to `30.41° / 21.77°` on `Qwen a1`; mean 3-site cosine e.g. `Qwen`: `a1 +0.283 -> +0.660`, `b3 +0.299 -> +0.673`, `b2 +0.247 -> +0.633`; `OLMo-2`: `a1 +0.436 -> +0.689`, `b3 +0.482 -> +0.715`, `b2 +0.326 -> +0.565`; `b4` preserved at `0.1°–0.2°`, `cos +1.000`).
   - In **`allenai/OLMo-2-1124-7B cut24`**, primary preregistered `frame_transport` ($\alpha = 0.5$) **PASSED all 13 checks of Gate `W4`**: **`62.22% [61.64, 62.81]`** individual / **`68.21% [67.47, 68.97]`** paired on `full_mean_lp` (swap `35.74% / 29.36%`, `+26.48 pp`, `37.8%` same-choice, max shuffle `49.64%`, `desc_15d` `50.35%`, **`+17.21 pp [+16.30, +18.15]`** matched gain over `cut24` colon single `45.01%`, **`6/8` sets passing**: `b2 93.4%, a1 86.9%, b3 74.3%, a2 68.1%, a3 66.1%, b4 57.8%`).
   - In **`Qwen/Qwen2.5-7B cut21`**, primary preregistered `frame_transport` ($\alpha = 0.5$) **FAILED Gate `W2` (`12/13`, breadth only)** (`57.62% [57.10, 58.14]` / `66.83% [65.83, 67.85]`, swap `42.72% / 34.75%`, `+14.90 pp`, `+5.56 pp [+4.78, +6.31]` over colon single `52.06%`, beating all 4 shuffles and `desc_15d`), missing **only** check 13 (`breadth_ge_5_of_8`: `4/8` sets `a1, b2, b3, b4` at $\alpha = 0.5$, with `a3 = 54.6%` / swap `44.9%` and `a4 = 54.4%` just below `55%`).
   - **Why $\alpha = 0.5$ was damped, and what diagnostic $\alpha = 1.0$ revealed:** Softmax averaging across `~28` effective atlas neighbors reduced the injected field norm at $\alpha = 0.5$ (sampled over the first 60 molecules per continuation in `run_gpu.py`) to only `34.8%` (`Qwen`) and `38.3%` (`OLMo-2`) of `mean_rad`. At non-gating diagnostic **`alpha = 1.0`** (`69.7%` and `76.6%` of `mean_rad`), wording-blind `frame_transport` reached **`62.56% [62.03, 63.08]` / `71.33%`** in `Qwen2.5-7B` (swap `37.82% / 30.10%`, **`7/8` sets passing** including `a2 = 62.1%` and `a4 = 62.9%`, both of which branch-aligned `Block 3` had missed) and **`67.32% [66.79, 67.86]` / `67.93%`** in `OLMo-2-7B` (swap `30.32% / 29.51%`, **`7/8` sets passing**, led by `a1 = 98.6%`, `b2 = 93.0%`, `b3 = 87.0%`, while `a4` cleanly inverted to `0.7%` live / `99.6%` swap).
   - **Crucial ablation (`frame_transport` vs. constant post-colon `generic_mean_stream`):** Because `generic_mean_stream` patches `t >= colon + 1` while `frame_transport` covers `t >= colon`, their difference reflects both dynamic routing and colon coverage; notably, on `b4` (`K=0`) itself `generic_mean_stream` scored slightly higher than `frame_transport` in both models (`64.2%` vs `61.0%` Qwen; `60.7%` vs `57.8%` OLMo-2). Across all eight sets, the combined `frame_transport` intervention strictly beat `generic_mean_stream` in `Qwen2.5-7B` (`57.62%` vs `53.65%`, **`+3.97 pp [+3.22, +4.72]`** ind, **`+8.28 pp [+6.89, +9.65]`** paired, `4/8` vs `1/8` sets), whereas in `OLMo-2-7B` even the constant post-colon mean vector achieved **`62.89% / 65.50%`** (`7/8` sets; `frame_transport − generic_mean_stream = -0.67 pp [-1.37, +0.05]` ind, while `frame_transport` led on paired assignment by `+2.71 pp [+1.75, +3.67]`). Escaping the rotated colon punctuation basis into the post-colon clause subspace is thus the primary unlock in `OLMo-2`; in `Qwen2.5`, the combined `frame_transport` intervention yields a substantial gain over `generic_mean_stream`, while cleanly isolating token-by-token routing necessity from colon-position coverage remains an open follow-up test.
2. **Failure of colon-only multi-layer cascade (`W1` & `W3` FAIL):**
   - Multi-layer colon cascades (`Qwen [9,13,17,21]`: **`50.49% / 49.74%`**, `2/13`, `0/8` sets; `OLMo-2 [10,14,18,22]`: **`50.74% / 48.31%`**, `3/13`, `3/8` sets), early-mid single-layer colon patches (`cut11` `49.65%`, `cut12` `48.85%`), and all 7 single-layer colon text-only oracles (`43.8%–58.3%` Qwen, `45.8%–56.3%` OLMo-2) failed to transport ring-position geometry across heterogeneous full sentences.
3. **No demonstrated advantage of end-to-end Living over Static spectral anchors (`W5` & `W6` FAIL):**
   - Removing ALL Coherence Capital anchor settling (`Z0` = pure top-256 eigenvectors of `K_norm`, `dK/dt = 0`, `anchor_gram_rel_diff = 0.3773`) and ALL query CLR updates (`CLR_STEPS = 0`) produced **`topo_static_e2e`** steering with no demonstrated advantage for **`topo_live`** across either model or either steering mode (and with Qwen paired assignment slightly favoring static spectral geometry):
     - `Block 3` `Qwen cut21` (`W5` FAIL, `1/4`): `topo_live = 70.41% / 80.29%` vs. `topo_static_e2e = 70.99% / 81.54%` (`-0.58 pp [-1.29, +0.16]` ind, `-1.25 pp [-2.28, -0.21]` ass).
     - `Block 3` `OLMo-2 cut24` (`W6` FAIL, `1/4`): `topo_live = 69.65% / 73.56%` vs. `topo_static_e2e = 69.72% / 73.61%` (`-0.06 pp [-0.57, +0.44]` ind, `-0.06 pp [-0.67, +0.56]` ass).
     - `frame_transport`: `57.62%` vs `57.84%` (`-0.22 pp [-0.99, +0.53]`) in `Qwen`; `62.22%` vs `62.26%` (`-0.05 pp [-0.80, +0.74]`) in `OLMo-2`.
   - On this frozen-panel steering benchmark, the pure-physics 2D topological + graph-Laplacian effective-resistance kernel (`K_topo`) provides the measured steering signal, with no demonstrated accuracy advantage from Coherence Capital anchor optimization or 8-step query CLR over end-to-end static spectral coordinates (no formal equivalence margin or equivalence test was preregistered).

---

## 1. Preregistered Gate Table (`W1`–`W6`, `L16_FRESH`, `N_BOOT = 9999`, 95% CIs)

| Gate | Model / Mechanism / Metric | Live Ind `[95% CI]` | Live Ass `[95% CI]` | Same-Choice | Swap / Baseline | Key Diff `[95% CI]` | Breadth / Checks | Verdict |
|---|---|---:|---:|---:|---:|---:|---|---|
| **W1** | `Qwen cut[9,13,17,21]` colon cascade (`full`) | 50.49% `[49.92, 51.05]` | 49.74% `[48.60, 50.87]` | 75.62% | swap `49.68% / 49.42%` | vs colon `-1.57 pp [-2.33, -0.80]` | `0/8` · `2/13` | **FAIL** |
| **W2** | `Qwen cut21` `frame_transport` $\alpha=0.5$ (`full`) | **57.62%** `[57.10, 58.14]` | **66.83%** `[65.83, 67.85]` | 72.32% | swap `42.72% / 34.75%` | vs colon `+5.56 pp [+4.78, +6.31]` | `4/8` (`a1,b2,b3,b4`) · `12/13` | **FAIL** *(breadth only)* |
| **W3** | `OLMo-2 cut[10,14,18,22]` colon cascade (`full`) | 50.74% `[50.12, 51.34]` | 48.31% `[47.32, 49.26]` | 59.61% | swap `48.94% / 50.96%` | vs colon `+5.73 pp [+4.83, +6.62]` | `3/8` (`a1,a2,b3`) · `3/13` | **FAIL** |
| **W4** | `OLMo-2 cut24` `frame_transport` $\alpha=0.5$ (`full`) | **62.22%** `[61.64, 62.81]` | **68.21%** `[67.47, 68.97]` | 37.79% | swap `35.74% / 29.36%` | vs colon `+17.21 pp [+16.30, +18.15]` | **`6/8`** (`a1..a3,b2..b4`) · **`13/13`** | **PASS** |
| **W5** | `Qwen cut21` B3 `topo_live` vs `static_e2e` (`tail`) | 70.41% `[69.84, 70.97]` | 80.29% `[79.47, 81.10]` | 45.38% | `e2e 70.99% / 81.54%` | `live−e2e -0.58 pp [-1.29, +0.16]` | `1/4` | **FAIL** |
| **W6** | `OLMo-2 cut24` B3 `topo_live` vs `static_e2e` (`tail`) | 69.65% `[69.24, 70.06]` | 73.56% `[73.12, 73.99]` | 29.42% | `e2e 69.72% / 73.61%` | `live−e2e -0.06 pp [-0.57, +0.44]` | `1/4` | **FAIL** |

---

## 2. Complete Wording-Blind Arm & Batch-60 Oracle Summary (`full_mean_lp`, Pooled `a1..b4`)

| Condition | `Qwen2.5-7B` Live Ind / Ass (Swap Ind) | `Qwen2.5` Oracle Ind | `OLMo-2-7B` Live Ind / Ass (Swap Ind) | `OLMo-2` Oracle Ind |
|---|---:|---:|---:|---:|
| Colon single (primary 75% depth) | 52.06% / 54.56% (—) | 58.33% | 45.01% / 41.39% (—) | 45.83% |
| Colon single early-mid (`cut11` / `cut12`) | 49.65% / 49.11% (50.12%) | 52.08% | 48.85% / 46.86% (50.76%) | 45.83% |
| Multi-layer colon cascade (`W1` / `W3`, $\alpha=0.5$) | 50.49% / 49.74% (49.68%) | 47.92% | 50.74% / 48.31% (48.94%) | 47.92% |
| `generic_mean_stream` ($\alpha=0.5$, post-colon) | 53.65% / 58.56% (46.59%) | 47.92% | **62.89% / 65.50%** (35.62%) | 58.33% |
| **`frame_transport` ($\tau=10, \alpha=0.5$, `W2`/`W4`)** | **57.62% / 66.83%** (42.72%) | 56.25% | **62.22% / 68.21%** (35.74%) | 68.75% |
| `frame_transport` (`topo_static_e2e`, $\alpha=0.5$) | 57.84% / 66.75% (—) | — | 62.26% / 68.21% (—) | — |
| `frame_transport` (`desc_15d` / max shuf, $\alpha=0.5$) | 50.07% / max `50.16%` | — | 50.35% / max `49.64%` | — |
| `frame_transport_nn1` (top-1, $\alpha=0.5$, diag.) | 55.24% / 60.79% (—) | 54.17% | 55.16% / 57.19% (—) | 62.50% |
| **`frame_transport_a1.0` ($\tau=10, \alpha=1.0$, diag.)** | **62.56% / 71.33%** (37.82%) | 60.42% | **67.32% / 67.93%** (30.32%) | 77.08% |
| `Block 3` branch-aligned ceiling (`tail_mean_lp`) | 70.41% / 80.29% (`e2e 70.99%`) | 70.83% | 69.65% / 73.56% (`e2e 69.72%`) | 68.75% |

*(7-depth single-layer colon text-only exact oracles on `full_mean_lp`: `Qwen cut{4,7,11,14,18,21,24} = 43.8%, 43.8%, 52.1%, 54.2%, 56.3%, 58.3%, 47.9%`; `OLMo-2 cut{4,8,12,16,20,24,28} = 47.9%, 52.1%, 45.8%, 56.3%, 52.1%, 45.8%, 50.0%`; early cascades `a0.5/a1.0`: `Qwen 41.7% / 41.7%`, `OLMo-2 58.3% / 54.2%`.)*

---

## 3. Per-Set Wording-Blind Breakdown (`full_mean_lp`, `L16_FRESH`) & Geometric Alignment

| Set | `Qwen` Colon -> Field Angle (Mean Cos) | `Qwen` Colon -> `gmean` -> `ft0.5` (Sw) -> `ft1.0` (Sw) | `OLMo-2` Colon -> Field Angle (Mean Cos) | `OLMo-2` Colon -> `gmean` -> `ft0.5` (Sw) -> `ft1.0` (Sw) |
|---|---|---|---|---|
| `a1` | `[69.7,77.5]->[39.3,55.7]` (`+0.28->+0.66`) | 51.3 -> 53.9 -> **58.5** (39.7) -> **66.8** (33.1) | `[59.9,67.3]->[45.9,46.8]` (`+0.44->+0.69`) | 58.1 -> 86.2 -> **86.9** (10.1) -> **98.6** (1.0) |
| `a2` | `[75.1,78.5]->[61.5,67.6]` (`+0.22->+0.43`) | 45.8 -> 47.8 -> 51.4 (47.6) -> **62.1** (36.4) | `[78.6,84.8]->[58.2,71.3]` (`+0.14->+0.42`) | 39.1 -> 71.1 -> **68.1** (25.6) -> **74.1** (19.5) |
| `a3` | `[73.5,74.0]->[49.3,56.0]` (`+0.28->+0.61`) | 51.0 -> 55.0 -> 54.6 (44.9) -> 53.8 (46.1) | `[63.0,66.1]->[54.3,60.1]` (`+0.42->+0.53`) | 46.8 -> 59.9 -> **66.1** (34.3) -> **60.3** (36.1) |
| `a4` | `[65.8,67.3]->[47.8,55.7]` (`+0.40->+0.62`) | 51.4 -> 54.3 -> 54.4 (46.2) -> **62.9** (36.2) | `[74.8,79.0]->[46.5,63.5]` (`+0.22->+0.57`) | 39.6 -> 4.1 -> 1.5 (98.9) -> 0.7 (99.6) |
| `b1` | `[72.9,78.1]->[49.3,58.7]` (`+0.25->+0.59`) | 52.5 -> 49.4 -> 53.1 (47.7) -> **58.8** (40.5) | `[72.5,76.3]->[55.2,57.1]` (`+0.26->+0.55`) | 50.1 -> 60.4 -> 49.7 (46.5) -> **60.8** (35.5) |
| `b2` | `[73.1,78.3]->[49.7,51.5]` (`+0.25->+0.63`) | 50.8 -> 52.9 -> **61.1** (39.9) -> **63.4** (38.1) | `[68.5,71.6]->[51.1,59.8]` (`+0.33->+0.56`) | 32.3 -> 90.4 -> **93.4** (6.7) -> **93.0** (7.6) |
| `b3` | `[69.8,75.7]->[40.9,53.3]` (`+0.30->+0.67`) | 51.4 -> 51.5 -> **66.9** (37.2) -> **70.4** (32.1) | `[58.2,63.7]->[43.2,45.7]` (`+0.48->+0.72`) | 53.8 -> 70.4 -> **74.3** (22.8) -> **87.0** (9.2) |
| `b4` | `[0.0,0.0]->[0.2,0.2]` (`+1.00->+1.00`) | 62.4 -> 64.2 -> **61.0** (38.6) -> **62.2** (40.1) | `[0.0,0.0]->[0.1,0.1]` (`+1.00->+1.00`) | 40.4 -> 60.7 -> **57.8** (41.0) -> **64.1** (34.2) |
| `example` | `[61.7,67.3]->[43.9,49.5]` (`+0.43->+0.69`) | 50.2 -> 67.1 -> 61.9 (39.3) -> 68.6 (32.4) | `[60.5,61.8]->[45.6,52.6]` (`+0.48->+0.65`) | 64.2 -> 83.2 -> 90.3 (9.8) -> 96.4 (3.5) |
| `familiar` | `[70.8,75.0]->[51.9,57.4]` (`+0.29->+0.57`) | 47.9 -> 49.8 -> 50.7 (51.5) -> 54.5 (45.8) | `[43.3,53.3]->[47.0,54.5]` (`+0.66->+0.63`) | 78.7 -> 95.9 -> 98.0 (2.8) -> 98.7 (2.1) |

---

## 4. Runtime Parity, Integrity & Receipts

- **Execution metadata:** Logged CUDA run completed in `15,484.13 s` (`Qwen` `7,005.27 s`, `OLMo-2` `8,473.55 s`; `precision = bfloat16`, stored raw arrays `float32`, `sdpa`, `batch_size = 60`, `max_tile_copy_spread = 0.000e+00`).
- **Exact `0.0` preflight parity:** All `12` Qwen layers + `2` cascades and all `11` OLMo-2 layers + `2` cascades passed all zero-error parity checks at exact `0.0` (including `add_field` and `h_pre_vs_layer_hook`) and all active checks strictly `> 0.0`.
- **Exact `0.0` `b4` self-consistency (`colon_single` vs `Block 3 branch_single`):** `qwen = 0.0`, `olmo2 = 0.0`.
- **Deterministic replay:** Two independent runs of `experiments/molecular_2d_wording_blind/analyze.py` produced byte-identical `summary.json`. See `receipts.sha256` for SHA-256 verification of the five core data artifacts.
