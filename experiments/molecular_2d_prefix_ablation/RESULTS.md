# M2D-L15 Results — Prefix-Length & Persistent-Stream Causal Steering Ablation

**Evidence tier:** `PRELIMINARY / EXPLORATORY`  
**Preregistered lock commit:** `5baecb3beb85c6006d732d0362d190b450225625` (`dirty = false`)  
**Execution commit:** `25bee46aa9f038b3da751b045fa64e2d7d220180` (2-line shallow-path parent guard for `/content/run_gpu.py`; zero physics/math/stats change)  
**Frozen recipient:** `Qwen/Qwen2.5-7B` BF16 (`sdpa`, revision `d149729398750b98c0af14eb82c78cfe92750796`, CUDA BF16 on Colab L4, `11,758.73 s`, `batch_size = 60`, `LAM_DIFF = 0.05`, `SEED = 20261219`, `N_BOOT = 9999`)  
**Preflight & determinism:** Exact `0.0` GPU parity across all 9 zero-checks at `cut21` and `cut14` (both `add_single` and `add_stream`); `max_tile_copy_spread = 0.0` across all batch-60 tiled baselines and oracles; `block2_vs_block3_unpatched_full_diff = 0.0`; `block2_vs_block3_b4_single_max_diff = 0.0`; byte-identical `summary.json` replay (`d94795febf6fb32fb9786cd439ac6ca365d00ecbbd3461497f88b6c8f7499f9f`).

---

## Story Emerging from the Data

`M2D-L14` left a sharp puzzle: origin-preserving topological steering reached `87.33%` individual / `96.67%` paired accuracy at `cut21` on immediate-branching `Format A` continuations (`unfamiliar_primary`), yet failed across all six pooled full-sentence `Format B` gates (`a1..b4`, `48.57%–51.76%`), where even the text-only oracle stalled near chance. `M2D-L15` isolated the mechanism across three controlled blocks (**4/6 pre-registered gates PASS: `P1`, `P2`, `P3`, `P5`; 2/6 FAIL: `P4`, `P6`**):

1. **Sharp attenuation toward chance after one intervening token (`P1` PASS, `P2` PASS):** Holding full sentences 100% identical across three token-0-branching unfamiliar wording sets (`d_prim`, `d_alt`, `d_num`), single-token topological steering at `cut21` starts strong at `K = 0` (`79.11%` individual / `91.89%` paired, swap `22.35% / 10.96%`), then attenuates sharply toward chance after a **single intervening shared token** (`K = 1`: `51.37% [50.19, 52.57]`, retaining a small above-chance residual; `K = 3`: `47.56%`; `K = 6`: `48.02%`; `K = 10`: `47.20%`; Spearman `rho = -0.90`, `K=0 - K=10 = +31.91 pp`). The fixed-`K=0`-vector pure-distance sweep shows the same sharp one-token drop (`79.11% -> 52.94% [51.78, 54.15] -> 49.54% -> 50.22% -> 50.55%`), while the batch-60 position-matched text oracle dips from `72.2%` (`K = 0`) to `50.0% / 38.9% / 44.4%` (`K = 1/3/6`) before recovering to `72.2%` at `K = 10` (fixed-`K=0` oracle `72.2% -> 50.0% -> 50.0% -> 72.2% -> 50.0%`).
2. **Both distance attenuation AND failure of cross-position transfer operate (`2 × 2` factorial):** Injecting the `K = 10` (`":"`) vector directly at `K = 0` (`' on'`) scores near chance (`51.17%`, oracle `50.0%`), just like injecting the `K = 0` vector at `K = 10` (`50.55%`, oracle `50.0%`). Thus steering depends strongly on both where the intervention is placed and where its direction was calibrated (candidate mechanism: token-role-dependent rotation or scaling shift between calibration planes, noting that archived calibration metadata records radii `r` and singular values rather than inter-plane angles directly).
3. **Persistent residual-stream steering rescues `K = 10` on the shared-frame panel (`P3` PASS), but falls short wording-blind across heterogeneous `Format B` templates (`P4` FAIL):** Broadcasting the `":"`-calibrated vector across all post-prefix tokens (`h[:, patch_pos:, :] += Delta_h`) lifted Block 1 `K = 10` from `47.20%` to `62.93%` individual / `71.93%` paired (swap `38.17% / 30.26%`, `+15.72 pp` over single-token), and lifted `K = 0` itself to `88.17% / 94.74%` (`d_alt = 98.3%`). However, within `P3` `d_prim` reversed to `40.33%` while `d_alt` (`70.94%`) and `d_num` (`77.50%`) drove the gain. On full heterogeneous `Format B` (`a1..b4`, Block 2), wording-blind `stream_a1.0` at `":"` lifted pooled accuracy only from `51.76%` to `53.30% / 56.90%` (`P4` FAIL; text-only oracle `50.00%`), helping `b4` (`70.3%`), `a4` (`60.4%`), `b1` (`55.9%`), and `familiar` (`60.9%`) while reversing `a1` (`45.1%`), `a2` (`45.2%`), and `b3` (`46.1%`), consistent with position-dependent cross-clause transfer limits.
4. **Set-level branch placement with position-matched recalibration rescues the exact locked `M2D-L9` full-sentence benchmark (`P5` PASS, 13/13 checks):** Changing zero characters of the 8 locked `M2D-L9` sentences (`a1..b4`), moving `patch_pos` to each set's exact three-way longest common opening stem, and recalibrating at that stem lifted `cut21` topological steering from `51.76%` (`":"`) to **`70.94% [70.42, 71.46]` individual / `81.19% [80.44, 81.96]` paired** (`tail_mean_lp`; swap `31.13% / 22.18%`, `same_choice = 45.8%`, `desc_15d = 50.38%`), matching the batch-60 text-only exact oracle (`70.83% / 75.00%`). On the **strictly matched `full_mean_lp` scoring window**, branch alignment gained **`+18.72 pp [+18.02, +19.40]`** (`70.47%` vs `51.76%`), with **6/8 locked sets** (`a1: 86.4%`, `a3: 69.4%`, `b1: 70.7%`, `b2: 79.2%`, `b3: 94.7%`, `b4: 62.2%`; plus `example: 85.3%`, `familiar: 95.1%`) clearing both `ind > 55%` and `swap < 45%`. Only `a2` (`53.7%`, whose `2-3` contrast retains `K = 2` shared tokens `" share a"` and scored `50.0%`) and `a4` (`51.1%`, where `3-4` reversed to `31.0%`) missed the per-set breadth threshold.
5. **Halfway depth (`cut14`) stays weak on longer clauses (`P6` FAIL), and static topology again matches live topology descriptively:** At `cut14`, Block 1 `K = 0` scored `53.04%` (`P6a` FAIL) and Block 3 pooled `a1..b4` scored `53.25% / 58.43%` (`P6b` FAIL; interestingly, Block 2 `cut14` `stream_a1.0` reached `55.35% / 60.36%`, swap `45.49% / 40.48%`). Across every passing `cut21` arm, `topo_static_full` (sharing bit-identical frozen `L8` anchors with `topo_live`, while all 1,920 calibration-partner and 1,800 evaluation-query rows differ under query insertion) matched `topo_live` descriptively (`79.69%` vs `79.11%` on `P1`, `62.61%` vs `62.93%` on `P3`, `70.46%` vs `70.94%` on `P5`), while `topo_live` beat `morgan_live` by `+10.80 pp` on `P1` (`79.11%` vs `68.31%`) and `+9.40 pp` on `P5` (`70.94%` vs `61.55%`).

---

## Preregistered Gate Summary (`4/6 PASS`, `2/6 FAIL`)

All CIs use stratified whole-pair bootstrap (`N_BOOT = 9999`, `SEED = 20261219`; 95% CI on `P1–P5`, Bonferroni 97.5% CI on `P6`).

| Gate | Target Condition | Individual [CI] | Paired [CI] | Same | Swap Ind / Ass | Key Comparison | Verdict |
|---|---|---:|---:|---:|---:|---|---:|
| **P1** | B1 `cut21` `K=0` `topo_live__single` (`3` unfam) | **79.11%** [78.11, 80.11] | **91.89%** [90.85, 92.89] | 37.7% | 22.35% / 10.96% | `d_swap +56.76 pp`, `d_shuf +28.36 pp`, `d_desc +28.54 pp` | **PASS** (11/11) |
| **P2** | B1 `cut21` position-matched `K` decay (`0..10`) | `79.1 -> 51.4 -> 47.6 -> 48.0 -> 47.2%` | `91.9 -> 52.2 -> 46.5 -> 46.1 -> 45.8%` | — | — | `K0 - K10 = +31.91 pp [30.39, 33.41]`, `rho = -0.90` | **PASS** (4/4) |
| **P3** | B1 `cut21` `K=10` `topo_live__stream_a1.0` (`3` unfam) | **62.93%** [61.93, 63.89] | **71.93%** [70.63, 73.15] | 44.5% | 38.17% / 30.26% | `vs K10_single +15.72 pp [14.18, 17.20]` | **PASS** (12/12) |
| **P4** | B2 `cut21` `Format B` `topo_live__stream_a1.0` (`a1..b4`) | 53.30% [52.80, 53.80] | 56.90% [55.94, 57.86] | 71.3% | 47.08% / 44.88% | `vs colon_single +1.54 pp [0.82, 2.26]` (missed `>3 pp`, `>55%`) | **FAIL** (6/12) |
| **P5** | B3 `cut21` branch-aligned `a1..b4` (`tail` + matched `full`) | **70.94%** [70.42, 71.46] | **81.19%** [80.44, 81.96] | 45.8% | 31.13% / 22.18% | matched `full` gain **`+18.72 pp [18.02, 19.40]`**, breadth **6/8** | **PASS** (13/13) |
| **P6** | Historical `cut14` (`P6a` B1 + `P6b` B3, `97.5%` CI) | `P6a` 53.04% / `P6b` 53.25% | `P6a` 54.78% / `P6b` 58.43% | 56.7% / 73.8% | `P6a` 46.85% / 44.26%; `P6b` 46.09% / 42.32% | `P6a` `K0-K10 +1.61 pp [-0.3, +3.5]`; `P6b` `d_swap +7.16 pp` | **FAIL** (0/2) |

---

## Block 1 (`cut21`) — Prefix-Length Decay Curve & Complete `2 × 2` Factorial

Pooled across the 3 token-0-branching unfamiliar sets (`d_prim`, `d_alt`, `d_num`) on `tail_mean_lp`:

| Offset `K` | Position-Matched `single` (Ind / Ass) | Fixed-`K=0`-Vec `single` (Ind / Ass) | `stream_a1.0` (Ind / Ass, Swap Ind) | Batch-60 Oracle (`sg` / `fk0` / `st1` Ind) | Cal Radius `r` |
|---:|---:|---:|---:|---:|---:|
| **0** (`' on'`) | **79.11%** / **91.89%** | **79.11%** / **91.89%** | **88.17%** / **94.74%** (14.2%) | 72.2% / 72.2% / 72.2% | 5.963 |
| **1** (`' sit'`) | 51.37% / 52.22% | 52.94% / 57.59% | **79.20%** / **86.74%** (22.0%) | 50.0% / 50.0% / 77.8% | 5.060 |
| **3** (`' two'`) | 47.56% / 46.48% | 49.54% / 50.26% | **69.30%** / **74.52%** (32.4%) | 38.9% / 50.0% / 61.1% | 4.928 |
| **6** (`' ring'`) | 48.02% / 46.15% | 50.22% / 50.63% | 46.31% / 50.70% (53.6%) | 44.4% / 72.2% / 50.0% | 2.786 |
| **10** (`':'`) | 47.20% / 45.81% | 50.55% / 52.78% | **62.93%** / **71.93%** (38.2%) | 72.2% / 50.0% / 66.7% | 4.474 |

**Complete `2 × 2` Endpoint Factorial (`cut21`, `cal K × inj K`, single-token):**
- `cal K=0, inj K=0` (`k0__topo_live__single`): **79.11% / 91.89%** (swap 22.35%, oracle 72.2% / 100.0%)
- `cal K=10, inj K=0` (`cross_k10_at_k0__topo_live__single`): **51.17% / 50.85%** (swap 48.76%, oracle 50.0% / 22.2%)
- `cal K=0, inj K=10` (`cross_k0_at_k10__topo_live__single`): **50.55% / 52.78%** (swap 49.85%, oracle 50.0% / 33.3%)
- `cal K=10, inj K=10` (`k10__topo_live__single`): **47.20% / 45.81%** (swap 53.07%, oracle 72.2% / 66.7%)

**Secondary `K = 10` dose & controls (`cut21`):** `k10__topo_live__stream_a0.5` = `54.37% / 60.70%` (swap `45.43%`); `k0__topo_static_full__single` = `79.69% / 91.70%`; `k0__morgan_live__single` = `68.31% / 77.81%`; `k0__desc_15d__single` = `50.57%`; `k10__topo_static_full__stream_a1.0` = `62.61% / 71.41%`; `k10__desc_15d__stream_a1.0` = `49.91%`.

---

## Block 2 vs. Block 3 (`cut21`) — Exact Locked `M2D-L9` Full-Sentence Sets (`a1..b4`)

| Set | Shared `K` | B2 Colon `single` | B2 Colon `stream_a1.0` | B3 Branch-Aligned `single` (Swap) | B3 `2-3 / 2-4 / 3-4` Ind | P5 Breadth? |
|---|---:|---:|---:|---:|---:|---:|
| `a1` | 4 | 50.9% | 45.1% | **86.4%** (14.6%) | 61.7 / 100.0 / 97.7% | PASS |
| `a2` | 7 (`2-3`: +2) | 46.7% | 45.2% | 53.7% (46.9%) | 50.0 / 51.2 / 60.0% | fail |
| `a3` | 8 | 49.6% | 51.8% | **69.4%** (37.2%) | 85.8 / 72.7 / 49.7% | PASS |
| `a4` | 4 | 51.6% | 60.4% | 51.1% (51.1%) | 63.5 / 58.8 / 31.0% | fail |
| `b1` | 9 (`2-3`: +2) | 51.4% | 55.9% | **70.7%** (29.8%) | 61.3 / 99.8 / 51.0% | PASS |
| `b2` | 11 | 50.9% | 51.6% | **79.2%** (24.0%) | 92.5 / 91.7 / 53.5% | PASS |
| `b3` | 3 | 50.7% | 46.1% | **94.7%** (6.6%) | 92.8 / 96.2 / 95.2% | PASS |
| `b4` | 0 | 62.2% | 70.3% | **62.2%** (38.9%) | 51.2 / 76.0 / 59.5% | PASS |
| **Pooled `a1..b4`** | — | **51.76%** | **53.30%** | **70.94%** (31.13%) · `full`: **70.47%** | 69.9 / 80.8 / 62.2% | **6 / 8** |
| `example` (ctrl) | 3 | — | — | **85.3%** (15.2%) | 99.3 / 100.0 / 56.7% | — |
| `familiar` (ctrl) | 7 | 48.4% | 60.9% | **95.1%** (4.4%) | 98.8 / 91.3 / 95.2% | — |

**Block 3 `cut21` controls (`a1..b4` pooled `tail_mean_lp`):** `topo_static_full` = `70.46% / 80.90%`, `morgan_live` = `61.55% / 69.28%`, `desc_15d` = `50.38% / 50.54%`, max sign-flip shuffle = `52.39% / 54.38%`, batch-60 exact text oracle = `70.83% / 75.00%`.

---

## Honest Boundaries & Next Steps

1. **Panel reuse:** Evaluates on the locked 900-pair `L9` disubstituted-benzene panel; passing gates confirm the prefix-length and branch-alignment causal mechanism on this panel without yet proving fresh unseen-panel or second-model-family generalization.
2. **Descriptive static-anchor parity:** `topo_static_full` matched `topo_live` descriptively across all passing gates (`P1`, `P3`, `P5`). Both share bit-identical frozen `L8` anchors while all 1,920 calibration-partner and 1,800 evaluation-query rows differ under query insertion, so this comparison is descriptive rather than an isolated evaluation-time plasticity test; the causal steering gain is established for the topological/resistance representation itself.
3. **Wording-blind persistent steering limit (`P4` FAIL):** Broadcasting a single `":"`-calibrated vector across heterogeneous opening clauses fails on pooled `Format B` (`53.30%`, oracle `50.00%`), reflecting failure of cross-position transfer (`cross_k10_at_k0 = 51.17%`; candidate explanation: token-role-dependent rotation or scaling between calibration planes). Achieving wording-blind full-sentence steering will require multi-position clause calibration or free-generation / multi-layer transport rather than single-token `":"` calibration.
4. **Receipts (`results/molecular_2d_prefix_ablation/receipts.sha256`):**
   - `summary.json`: `d94795febf6fb32fb9786cd439ac6ca365d00ecbbd3461497f88b6c8f7499f9f`
   - `bundle_lock.json`: `9cc0378cbc7f3766f2a2ce723bbdaaac8d903b5d44e1a043ada395b18a2e33cf`
   - `bundle_manifest.json`: `1c57ff05716170c818f7e5960f8d4cfa9f28834b19e75225b4280f9026447d9d`
   - `raw/part_prefix_ablation.npz`: `d773999734a26d174aaa9f9d42d75dbd96861400db4fff90078c9d83c1ff961a`
   - `raw/run_meta.json`: `83195690608a67004089c1774307752ec15dd0bd671f8b8db0d9b3ba2e1fb922`
