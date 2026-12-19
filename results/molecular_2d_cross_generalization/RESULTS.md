# M2D-L16 Results — Fresh Unseen Isomer Panel & Cross-Family (`OLMo-2-7B`) Causal Steering Generalization

**Evidence tier:** `PRELIMINARY / EXPLORATORY`  
**Locked execution commit:** `42d702c414a33dcb5b18b803d02aa6790b27a3aa` (`dirty: false`)  
**Verdict:** **`6/6` preregistered gates PASS (`G1`, `G2`, `G3`, `G4`, `G5`, `G6`)**

---

## Story Emerging from the Data

In `M2D-L15`, we showed inside one frozen model (`Qwen/Qwen2.5-7B`) on the locked `M2D-L9` isomer panel that single-token causal steering attenuated sharply across shared opening tokens and recovered full-sentence steering (`a1..b4`) once the patch was moved to each set's branching stem and recalibrated there. Two fundamental scientific questions remained open: (1) was any of that success overfit to the reused 900-pair `L9` panel or to `Qwen2.5-7B`'s architecture/tokenizer, and (2) did the calibration plane actually rotate across token positions as hypothesized?

`M2D-L16` answers all three questions decisively without refitting a single anchor of the frozen `L8` molecular manifold (`125,652` historical connectivity keys and `78,068` Bemis–Murcko scaffolds excluded across `M2D-L1..L9`; `900` brand-new `L16_FRESH` isomer pairs from 22 never-previously-scanned PubChem shards, `0.0` anchor drift):

1. **Fresh-panel replication with comparable performance:** In `Qwen/Qwen2.5-7B` at `cut21`, brand-new unseen molecules (`L16_FRESH`) matched `M2D-L15`'s locked `L9` performance closely — **`80.54% / 91.89%`** on immediate-branch `Block 1 K=0` (`G1` PASS, vs. `79.11% / 91.89%` on `L9`) and **`70.44% / 80.33%`** on full-sentence `Block 3 a1..b4` (`G2` PASS, vs. `70.94% / 81.19%` on `L9`, `+17.90 pp` matched full-sentence gain, same `6/8` passing sets overall including `b4`, which already branched at the colon). This provides strong evidence against substantial dependence on the reused `L9` panel (without constituting a formal equivalence proof of zero overfitting).
2. **Full cross-family replication — plus revealing architectural differences:** Inside **`allenai/OLMo-2-1124-7B`** (`Olmo2ForCausalLM`, post-norm + QK-norm, cl100k BPE, 32 layers, `d = 4096`) at the matched 75% fractional depth (`cut24`), **all four `OLMo-2` gates passed**:
   - Immediate-branch steering (`G3` PASS on `L16_FRESH`): **`79.56% / 89.52%`** (swap `21.72% / 11.85%`, `d_prim = 99.4%`).
   - Position-matched endpoint attenuation (`G4` PASS on `L16_FRESH`): **`79.56% -> 56.27% -> 51.41% -> 50.33% -> 55.54%`** (`K=0` minus `K=10 = +24.02 pp`, Spearman `ρ = -0.70`, passing endpoint attenuation despite the nonmonotonic `K=10` rebound).
   - Full-sentence branch-aligned steering passed closely on **both** `L16_FRESH` (**`G5` PASS**: **`69.62% / 73.54%`**, `+22.45 pp` matched full-sentence gain over colon `44.94%`, exceeding the batch-60 text oracle `68.75% / 70.83%`) and locked `L9` (**`G6` PASS**: **`69.41% / 73.60%`**, `+21.44 pp` matched gain) — and held up at 62.5% depth (`cut20`: `69.26% / 73.11%`).
   - Crucially, `OLMo-2` is **not** a carbon copy of `Qwen2.5`: (a) its fixed-`K=0` vector propagated across `K=1` (`78.98% / 90.96%`) and `K=3` (`58.22%`) before dropping slightly below chance at `K=6` (`48.77% [47.61, 49.94]`), and `cal K=10` injected at `K=0` retained substantial cross-position signal (`68.89% / 80.59%`, swap `34.54%`, vs. `49.59%` in Qwen); (b) conversely, `K=10` persistent streaming reversed below chance in `OLMo-2` (`43.48% [42.69, 44.26]` / `41.48%`, vs. `62.54%` in Qwen); and (c) branch placement in `OLMo-2` yielded a **complementary** `6/8` passing breadth profile (`a1, a2, a3, b1, b2, b3` — six of the seven nonempty-stem primary sets, with `a3 = 96.4% / 99.9%` and `b1 = 92.8% / 97.9%`; five sets newly crossed the `55%` individual threshold since `a1` already scored `58.11%` on `L16` / `57.44%` on `L9` at the colon, where no Block 2 swap arm ran to evaluate two-condition breadth), whereas `a4` (`31.6%`, swap `64.4%`, four-token stem) and `b4` (`40.2%`, swap `55.4%`, empty stem) systematically inverted.
3. **Direct geometric measurement of ~70°–75° inter-plane rotation in both families:** Closing `M2D-L15`'s open geometric question, the 2D calibration subspace rotates by **`[40.4°, 50.9°]`** (`Qwen2.5 cut21`) and **`[45.6°, 49.9°]`** (`OLMo-2 cut24`) after just one token (`K=1`), and reaches **`[70.42°, 75.52°]`** (`Qwen2.5`, mean 3-site cosine `+0.298`) and **`[67.89°, 74.39°]`** (`OLMo-2`, mean 3-site cosine `+0.315`) between `K=0` (`"on"`) and `K=10` (`":"`), with every primary nonempty Block 3 stem (`a1..b3`) rotated `58°–85°` from the colon basis (`OLMo-2` `familiar` control is `43.32° / 53.31°`).
4. **Honest standing boundaries:** Across all five passing conditions with static controls (`G1, G2, G3, G5, G6`), `topo_static_full` (sharing frozen `L8` anchors, differing on partner/query rows under insertion) matched live query insertion descriptively (`80.78%` vs `80.54%`, `70.66%` vs `70.44%`, `79.44%` vs `79.56%`, `70.26%` vs `69.62%`, `69.86%` vs `69.41%`). Wording-blind colon steering remained weak, inconsistent, or below-threshold in both models (`52.08%` Qwen single; `44.94%` OLMo-2 single, while OLMo-2 colon streaming retained modest signal at `55.07% / 56.93%`, swap `45.96%`), and `a4` failed in both families (`48.7%` Qwen, `31.6%` inverted OLMo-2).

---

## 1. Preregistered Gate Table (`G1`–`G6`)

All CIs are 95% whole-pair stratified bootstrap intervals (`N_BOOT = 9999`, `SEED = 20261220`, 9 halogen × contrast strata) on `prior_cal` (`score - unpatched`, exact matched `batch_size = 60`, `max_tile_copy_spread = 0.0`).

| Gate | Model / Layer / Panel / Condition | Individual `[95% CI]` | Paired `[95% CI]` | Same-Choice | Swap Ind / Ass | Live−Swap `[95% CI]` | Max Shuf / Desc15D | Extra Checks | Checks | Verdict |
|---|---|---:|---:|---:|---:|---:|---:|---|---|---|
| **G1** | `Qwen2.5-7B cut21` · `L16_FRESH` · B1 `K=0` single | **80.54%** `[79.57, 81.50]` | **91.89%** `[90.85, 92.93]` | 34.70% | 22.70% / 11.26% | +57.83 pp `[+56.52, +59.15]` | 56.57% / 50.67% | Contrasts `74.2 / 87.4 / 80.1%` | 11/11 | **PASS** |
| **G2** | `Qwen2.5-7B cut21` · `L16_FRESH` · B3 `a1..b4` branch | **70.44%** `[69.89, 70.99]` | **80.33%** `[79.53, 81.15]` | 45.40% | 30.55% / 21.22% | +39.89 pp `[+39.11, +40.67]` | 52.07% / 50.46% | Matched full `+17.90 pp [+17.21, +18.59]`; `6/8` sets (`a1,a3,b1,b2,b3,b4`) | 13/13 | **PASS** |
| **G3** | `OLMo-2-7B cut24` · `L16_FRESH` · B1 `K=0` single | **79.56%** `[79.04, 80.09]` | **89.52%** `[89.15, 89.93]` | 31.26% | 21.72% / 11.85% | +57.83 pp `[+57.09, +58.59]` | 61.15% / 50.56% | Contrasts `76.6 / 93.4 / 68.7%` | 11/11 | **PASS** |
| **G4** | `OLMo-2-7B cut24` · `L16_FRESH` · B1 `K=0..10` decay | `79.6 -> 56.3 -> 51.4 -> 50.3 -> 55.5%` | `89.5 -> 65.1 -> 52.5 -> 51.5 -> 61.1%` | — | — | `K0−K10` ind `+24.02 pp [+22.85, +25.17]` | `K0−K10` ass `+28.44 pp [+26.67, +30.19]` | Spearman `ρ = -0.7000`, `G3` PASS | 4/4 | **PASS** |
| **G5** | `OLMo-2-7B cut24` · `L16_FRESH` · B3 `a1..b4` branch | **69.62%** `[69.22, 70.02]` | **73.54%** `[73.11, 73.97]` | 29.47% | 30.93% / 27.58% | +38.69 pp `[+38.10, +39.26]` | 50.38% / 50.24% | Matched full `+22.45 pp [+21.72, +23.17]`; `6/8` sets (`a1,a2,a3,b1,b2,b3`) | 13/13 | **PASS** |
| **G6** | `OLMo-2-7B cut24` · Locked `L9` · B3 `a1..b4` branch | **69.41%** `[69.00, 69.83]` | **73.60%** `[73.17, 74.03]` | 30.18% | 30.51% / 27.39% | +38.90 pp `[+38.28, +39.53]` | 54.92% / 50.24% | Matched full `+21.44 pp [+20.76, +22.13]`; `6/8` sets (`a1,a2,a3,b1,b2,b3`) | 13/13 | **PASS** |

---

## 2. Block 1 Prefix-Length Curves, Fixed-`K=0`, `2 × 2` Factorial & Streaming (`L16_FRESH`)

| Condition (pooled `d_prim, d_alt, d_num`, `tail_mean_lp`) | Metric Pair Shown | `Qwen2.5-7B cut21` | `Qwen2.5` Oracle Ind | `OLMo-2-7B cut24` | `OLMo-2` Oracle Ind |
|---|---|---:|---:|---:|---:|
| `K=0` pos-matched single (`topo_live`) | Ind / Ass | **80.54% / 91.89%** | 72.2% | **79.56% / 89.52%** | 83.3% |
| `K=0` pos-matched single (`topo_static_full`) | Ind / Ass | 80.78% / 92.59% | — | 79.44% / 89.48% | — |
| `K=0` persistent stream (`α=1.0`, `topo_live`) | Ind / Ass | **88.09% / 95.63%** | 72.2% | **85.46% / 79.74%** | 88.9% |
| `K=1` pos-matched single (`topo_live`) | Ind / Ass | 50.52% / 50.85% | 50.0% | 56.27% / 65.11% | 61.1% |
| `K=1` fixed `K=0` vector (`topo_live`) | Ind / Ass | 52.56% / 55.81% | — | **78.98% / 90.96%** | 72.2% |
| `K=3` pos-matched vs. fixed `K=0` single | Matched / Fixed Ind | — | 38.9% | 51.41% / **58.22%** | 66.7% / 77.8% |
| `K=6` pos-matched vs. fixed `K=0` single | Matched / Fixed Ind | — | 44.4% | 50.33% / 48.77% | 55.6% / 55.6% |
| `K=10` pos-matched single (`topo_live`) | Live / Swap Ind | 48.26% / 52.41% | 72.2% | 55.54% / 44.07% | 33.3% |
| `K=10` persistent stream (`α=1.0`, `topo_live`) | Live / Swap Ind | **62.54%** / 37.80% | 66.7% | **43.48%** / 51.81% | 50.0% |
| Cross-pos `cal K=10` at `inj K=0` (`topo_live`) | Live / Swap Ind | 49.59% / 48.87% | 50.0% | **68.89%** / 34.54% | 66.7% |
| Cross-pos `cal K=0` at `inj K=10` (`topo_live`) | Live / Swap Ind | 50.96% / 49.59% | 50.0% | 56.58% / 42.54% | 50.0% |

---

## 3. Block 2 & Block 3 Unmodified Full-Sentence Breakdown (`a1..b4` + Controls)

| Set (`K_shared`) | `Qwen cut21 L16` Colon -> Branch (Swap) | `OLMo-2 cut24 L16` Colon -> Branch (Swap) | `OLMo-2 cut24 L9` Colon -> Branch (Swap) | `OLMo-2 cut20 L16` Branch (Swap) |
|---|---:|---:|---:|---:|
| `a1` (`K=4`) | 51.28% -> **85.22%** (14.39%) | 58.11% -> **84.83%** (16.39%) | 57.44% -> **85.50%** (16.44%) | **80.61%** (21.72%) |
| `a2` (`K=7*`) | 45.83% -> 53.44% (47.39%) | 39.06% -> **69.11%** (37.44%) | 40.00% -> **67.44%** (38.22%) | **66.89%** (35.39%) |
| `a3` (`K=8`) | 51.00% -> **69.72%** (35.78%) | 46.61% -> **96.39%** (3.33%) | 48.94% -> **96.83%** (2.89%) | **97.28%** (2.39%) |
| `a4` (`K=4`) | 51.39% -> 48.67% (50.83%) | 39.78% -> 31.61% (64.39%) | 38.17% -> 31.06% (64.00%) | 37.28% (56.56%) |
| `b1` (`K=9*`) | 52.50% -> **70.28%** (29.83%) | 50.06% -> **92.78%** (8.94%) | 51.17% -> **93.06%** (8.28%) | **95.17%** (7.11%) |
| `b2` (`K=11`) | 50.78% -> **79.33%** (21.39%) | 32.06% -> **74.83%** (25.39%) | 32.67% -> **74.11%** (24.94%) | **83.11%** (19.06%) |
| `b3` (`K=3`) | 51.39% -> **94.33%** (6.39%) | 53.67% -> **67.22%** (36.17%) | 54.89% -> **66.28%** (35.17%) | 58.11% (47.78%) |
| `b4` (`K=0`) | **62.50%** -> **62.50%** (38.39%) | 40.22% -> 40.22% (55.39%) | 41.00% -> 41.00% (54.17%) | 35.61% (65.06%) |
| **Pooled `a1..b4`** (`tail`) | 52.08% -> **70.44%** (30.55%) | 44.94% -> **69.62%** (30.93%) | 45.53% -> **69.41%** (30.51%) | **69.26%** (31.88%) |
| **Matched `full_mean_lp`** | 52.08% -> **69.98%** (`+17.90 pp`) | 44.94% -> **67.40%** (`+22.45 pp`) | 45.53% -> **66.97%** (`+21.44 pp`) | **67.67%** (swap 33.35%) |
| `topo_static_full` (`tail`) | **70.66%** / 81.12% | **70.26%** / 73.46% | **69.86%** / 73.82% | — |
| Batch-60 Exact Text Oracle | 58.33% -> **70.83%** (ass 75.0%) | 45.83% -> **68.75%** (ass 70.8%) | 45.83% -> **68.75%** (ass 70.8%) | **62.50%** (ass 75.0%) |
| `example` control (`K=3`) | 50.17% -> **85.61%** (15.50%) | 64.22% -> **83.39%** (16.89%) | 63.47% -> **83.44%** (16.78%) | **83.39%** (16.94%) |
| `familiar` control (`K=7`) | 47.83% -> **94.83%** (4.39%) | 78.61% -> **99.06%** (1.39%) | 78.06% -> **99.06%** (1.28%) | **97.78%** (3.22%) |

*(Notes: In `Qwen2.5-7B`, `b4` already branched at `K=0` at the colon so branch placement brought five additional sets above threshold for `6/8` overall. In `OLMo-2-7B`, six of seven nonempty-stem primary sets `a1, a2, a3, b1, b2, b3` passed the branch-aligned two-condition breadth criterion, with five newly crossing the `55%` individual threshold since `a1` already scored `58.11%` on `L16` / `57.44%` on `L9` at the colon, where no Block 2 swap arm ran; `a4` and `b4` inverted. Block 2 `OLMo-2 cut24 L16` colon persistent stream retained modest signal at `55.07% / 56.93%`, swap `45.96%`, oracle `52.08%`.)*

---

## 4. Directly Measured 2D Inter-Plane Principal Angles $(\theta_1, \theta_2)$ & Centered Site Cosines

| Comparison | `Qwen2.5-7B cut21` Angles (Mean Site Cos) | `OLMo-2-7B cut24` Angles (Mean Site Cos) | `OLMo-2-7B cut20` Angles (Mean Site Cos) |
|---|---:|---:|---:|
| Block 1 `K=0` vs `K=1` | `[40.40°, 50.93°]` (`+0.700`) | `[45.61°, 49.91°]` (`+0.667`) | `[32.25°, 37.49°]` (`+0.820`) |
| Block 1 `K=0` vs `K=3` | `[77.00°, 79.43°]` (`+0.205`) | `[71.28°, 73.73°]` (`+0.301`) | `[70.52°, 72.93°]` (`+0.312`) |
| Block 1 `K=0` vs `K=6` | `[75.43°, 80.44°]` (`+0.212`) | `[77.84°, 79.51°]` (`+0.193`) | `[72.00°, 76.65°]` (`+0.266`) |
| Block 1 `K=0` vs `K=10` | **`[70.42°, 75.52°]`** (`+0.298`) | **`[67.89°, 74.39°]`** (`+0.315`) | **`[67.41°, 67.77°]`** (`+0.379`) |
| Block 3 stems `a1..b3` vs `":"` | `[65.76°–78.55°]` (`+0.225..+0.396`) | `[58.18°–84.80°]` (`+0.142..+0.482`) | `[58.80°–84.53°]` (`+0.146..+0.471`) |
| Block 3 `b4` (`K=0`) vs `":"` | `[0.00°, 0.00°]` (`+1.000`) | `[0.00°, 0.00°]` (`+1.000`) | `[0.00°, 0.00°]` (`+1.000`) |

---

## 5. Runtime Parity, Integrity & Receipts

- **GPU execution:** Logged run completed in `11,230.95 s` (`Qwen` `3,189.22 s`, `OLMo-2` `8,041.73 s`; `precision = bfloat16`, `sdpa`, `batch_size = 60`, `max_tile_copy_spread = 0.000e+00`, executed on Colab NVIDIA L4 `22.5 GiB`).
- **Exact `0.0` preflight parity:** All 9 zero-error checks (`noop_single`, `noop_stream`, `tail_vs_full_noop`, `tail_vs_full_single_probe`, `tail_vs_full_stream_probe`, `prefix`, `before_single`, `before_stream`, `head`) passed at exact `0.0` on `qwen/cut21`, `olmo2/cut24`, and `olmo2/cut20`.
- **Exact `0.0` `b4` self-consistency (`Block 2 single` vs `Block 3 branch_single`):** `qwen__l16__cut21 = 0.0`, `olmo2__l16__cut24 = 0.0`, `olmo2__l9__cut24 = 0.0`.
- **Deterministic replay:** Two independent runs of `experiments/molecular_2d_cross_generalization/analyze.py` produced byte-identical `summary.json`.
- **Sealed integrity:** See `receipts.sha256`, `bundle_lock.json`, `bundle_manifest.json`, and `fresh_pairs.json` (`900` fresh pairs, `1,800` molecules, `900` unique scaffolds, `0/0` overlap with `125,652` historical keys and `78,068` scaffolds, `0.0` anchor drift, `2.98e-08` `L9` topological self-check).
