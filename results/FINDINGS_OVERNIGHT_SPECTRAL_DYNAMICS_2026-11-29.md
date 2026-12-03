---
# PROJECT 89 DOCUMENT METADATA
doc_id: overnight-spectral-dynamics-findings-001
version: 2.2.0
last_updated: 2026-11-29
status: complete-empirical-fable-r2-and-lean4-fable-r3-pass
author: Michael Sharpe, Antigravity
contributors:
  - Claude Fable 5.2 (Empirical R1/R2: 0 P0, 0 P1; Lean 4 R1/R2/R3: PASS 0 P0, 0 P1)
parent_docs:
  - doc_id: spectral-lohe-nystrom-duality-findings-001
    relationship: extends
related_docs:
  - doc_id: coherence-lattice-convergence-ledger-001
    relationship: updates
domain: intelligence
sub_domain: adiabatic-gauge-and-causal-resolvent
keywords: burg-logdet-lohe, online-insertion, gauge-continuity, sherman-morrison, matrix-determinant-lemma, huber-nematic, 5-llm-procrustes, lean4
last_sync: 2026-11-29
sync_notes: v2.2.0 — Adds completed Section 4 Lean 4 companion verification (CausalBurgShermanMorrison.lean, 19 Rung-0 theorems: 1 .rooted + 18 .mathematics, 19/19 strictly [propext, Classical.choice, Quot.sound], 3-round Claude Fable 5.2 PASS 0 P0/0 P1, gen_views OK 2275 nodes, PROGRAM CHECK PASS on feat/causal-burg-sherman-morrison-lean @ 548c8e680) on top of v2.1.0's closure of all Empirical Fable R1/R2 findings (0 P0, 0 P1).
---

# Exploratory Spectral-Oscillator Dynamics Suite: 5-LLM Pareto Plateau, Frozen-Bath vs. Adiabatic Updating ($dK/dt \neq 0$), and Causal Sherman–Morrison Resolvent Physics

**Epistemic Status:** All empirical results below are **exploratory** (CPU-only, single-thread BLAS pinned, zero neural networks, zero backpropagation). Each script programmatically asserts zero train and inter-query drift (`0.0`) on its primary iterative/closed-form solver families (Pillar 1: Nyström, Nematic, Burg, Resolvent, Heat Kernel; Pillar 2: Resolvent/Burg/Nematic insertion; Pillar 3: Gate 0 `0.0` future leakage on `burg` and `huber` Sherman–Morrison modes).

**Audit Provenance (`v1.0.0 → v2.1.0`):** Independent Round-1 ([FABLE_AUDIT_OVERNIGHT_EMPIRICAL_2026-11-29.md](../audits/FABLE_AUDIT_OVERNIGHT_EMPIRICAL_2026-11-29.md)) and Round-2 ([FABLE_AUDIT_OVERNIGHT_EMPIRICAL_R2_2026-11-29.md](../audits/FABLE_AUDIT_OVERNIGHT_EMPIRICAL_R2_2026-11-29.md)) adversarial audits by Claude Fable 5.2 identified two decisive control omissions (`P0-1`, `P0-2`) and eight `P1` items in `v1.0.0`. All `P0` and `P1` findings were closed in `v2.0.0` (`Round-2 Verdict: CONDITIONAL PASS — 0 P0, 0 P1`), and all six Round-2 prose/reporting conditions (`R2-1..R2-4`, `R2-6`, `R2-8`) plus `R2-9..R2-13` are closed below in `v2.1.0`.

---

## Executive Summary

1. **Pillar 1 — Five-LLM Pareto Plateau on This Dataset (`results_pareto_burg_resolvent_5llm.json`):**
   - Across five real 7B–9B LLMs (`Llama-3-8B L7`, `Qwen2.5-7B L8`, `Gemma-2-9B L12`, `Mistral-7B L9`, `Falcon3-7B L6`; `n_tr = 900`, `val = 241`, `test = 388`, `D = 256`, `D_proj = 192`), selecting each family's hyperparameter strictly on `val_241` and evaluating on `test_388` shows that **all five full-rank analytical families perform in a narrow plateau (`66.5%–68.6%` test Top-10, `23.0%–23.5%` test Top-1; `58.5%–60.1%` combined-629 Top-10 across val-selected winners; `60.2%` on non-selected `nematic_lohe_g=40`)**:
     - `nematic_lohe_auto_g=45.4` (zero-tuning trace-matched $\gamma_{\text{Nys}} = \mathrm{Tr}(K_+) = 45.39$; top-256 partial trace `44.25`; `~335–336` positive eigenvalues at `1e-14` threshold): `68.6%` test Top-10 (`+0.41 pp` vs. `nystrom_t=0.5` `68.2%`, object-cluster 95% CI `[-0.83, +1.44]`, unadjusted `p_2s = 0.529`).
     - `tikh_heat_kernel_b=2.0`: `67.7%` (`-0.46 pp`, `p_2s = 0.472`); `tikh_resolvent_d=1.0`: `67.2%` (`-0.98 pp`, `p_2s = 0.221`); `burg_logdet_lohe_a=2.0`: `66.5%` (`-1.65 pp`, unadjusted `p_2s = 0.0495` — does not survive multiplicity adjustment across the 8 contrasts; `Top-1 = 23.4%` vs. `23.5%`, `p_2s = 0.971`).
   - With finite ridge $\varepsilon = 0.2 / D > 0$, small $\alpha$ in Burg Log-Det Lohe still exhibits low effective rank (`α = 0.25`: `PR = 3.7`, combined Top-10 `26.8%`; `α = 0.5`: `PR = 11.1`, `43.8%`), while `α ∈ [1.0, 2.0]` reaches the full-rank plateau (`58.4%–58.5%` combined).
   - Product-sphere concatenation of separate Wiki and Wikidata Burg manifolds ($S^{127} \times S^{127}$, no graph pre-fusion) reaches `68.5%` test Top-10 (`59.8%` combined). A banlist-filtered directed Wikipedia hyperlink variant (`jordan_wielandt_dir_fc`, `1,680` allowed out-edges to train; `14.47%` held-out out-link coverage; note R2-8: slightly looser than the full tokenizer link branch and no source-name in-link filter, which accounts for `< 1 pp`) reaches `49.5%` test Top-10 (`40.9%` combined), driven mainly by its dense `K_wk @ K_wd` term rather than sparse direct links.

2. **Pillar 2 — Controlled Evaluation of Frozen-Bath Online Insertion vs. Adiabatic Anchor Tracking Behind a Frozen Procrustes Interface $R_0$ (`results_adiabatic_ablation_5seed.json`, `results_adiabatic_gauge_tracking_5llm.json`):**
   - **Key Correction (`P0-1`):** Comparing tracked anchors with `100%` query rows against a stale `30%` frozen baseline conflated fresh query information with anchor tracking. Adding the **frozen-$t=0$-anchor + fresh-`100%`-query-row controls** across 5 independent train-vocabulary streaming orders (`30% → 100%`, harmonized `query_steps = 40`, object-cluster Holm-9 two-sided tests across `C = 118` objects) cleanly separates the two effects:
     - **Fresh query insertion into a *frozen* $t=0$ bath accounts for virtually the entire gain:** `ctrl_frozen_res_t0_fresh_rows` jumps **`+7.55 pp`** over stale `frozen_res_t0_stale` (`57.24%` vs. `49.68%`, CI `[+5.99, +8.85]`, `p_holm9 ≤ 0.0009`), recovering `75%` of the `49.68% → 59.78%` train-refit gap with **zero `eigh`, zero ODE steps, and zero anchor drift**. Using 40 deterministic insertion ODE steps into a frozen $t=0$ bath recovers `~80–81%` (`ctrl_frozen_burg_t0_fresh_rows = 57.86%`, `ctrl_frozen_nem_auto_t0_fresh = 57.77%`, still with zero anchor drift).
     - **Moving Burg anchors behind a frozen $R_0$ has a small negative cost (`-0.95 pp`):** `burg_a1_adiabatic` (`56.92% ± 0.33%`) trails `ctrl_frozen_burg_t0_fresh_rows` (`57.86% ± 0.65%`, `Δ = -0.95 pp`, CI `[-1.60, -0.36]`, `p_holm9 = 0.0336`), mirrored by the reverse control `ctrl_tracked_burg_stale_rows` (`48.72%` vs. `frozen_res_t0_stale` `49.68%`, `-0.96 pp`, `p_holm9 = 0.0308`; against a like-for-like frozen-Burg stale baseline `50.02%`, independent audit measured `-1.30 pp`).
     - **Adiabatic trace-matched Nematic (`nematic_auto_adiabatic`, `57.93% ± 0.58%`) matches its frozen-anchor control (`57.77%`, `+0.16 pp`, `p_holm9 = 1.00`)** and beats fixed-$\gamma=10$ adiabatic Lohe (`46.37%`) by `+11.56 pp`, while `burg_a1_adiabatic` beats fixed-$\gamma=10$ by `+10.55 pp` (`p_holm9 ≤ 0.0009`) and ties direct Procrustes stitching to `Z0` (`57.06%`, `Δ = -0.15 pp`, `p_holm9 = 1.00`).
     - **Sign-canonicalized fresh `eigh` (`fresh_eigh_signfixed`) still fails (`2.22% ± 1.52%`, `frame_cos = 0.0418`)** due to crossing-eigenvalue subspace rotations — showing that naive recomputed eigendecomposition cannot sit behind a frozen $R_0$, whereas **frozen-bath zero-drift online insertion** (when $t=0$ anchors are rich) or **direct Procrustes stitching / continuous adiabatic Lohe** (when anchors must track $K(t)$) preserve the chart.
     - **Regime B (`K_wk → K_wd` homotopy, `s = 0.10 → 0.90`, single descriptive trajectory without CIs):** Full trajectory reported in §2.2. When $R_0$ is frozen to $K_{\text{wk}}$ (`s = 0.10`), stale `FrozStale` (`59.65%`) beats all adaptive arms once `s ≥ 0.60` (by `14.09 pp` at `s = 0.90`) because pure `K_wd` (`34.09%` in audit refit check) aligns much less strongly to the 5 LLMs than pure `K_wk` (`57.23%`); among arms receiving shifted $K(s)$ rows, single-run after-`t0` means span `55.34%` (`CtrlResFr`) to `56.73%` (`BurgODE`).

3. **Pillar 3 — Causal $O(T D^2)$ Sherman–Morrison Resolvent Physics vs. Fair Running-Sum Nematic (`results_causal_sherman_morrison_burg.json`):**
   - **Key Correction (`P0-2`):** Comparing against the fair $O(T D^2)$ running-sum causal nematic (`zero_nn.causal_prefix_nematic_force`) instead of legacy `(T, D, D)` `cumsum` reverses the speed claim: across the fixed-$\gamma=8.0$ ridge sweep, **Huber Sherman–Morrison (`1.6–2.1s` at `m=16`, `3.6–4.5s` at `m=32`, `9.0–10.7s` at `m=48`) is slower than fair running-sum quadratic nematic (`1.2s / 3.4s / 7.7s`; cell ratios `1.06–1.75×`, interleaved audit benchmark `1.30–1.42×` slower)**, while `4.1–4.9×` faster than legacy `(T, D, D)` `cumsum` (`44.3s` at `m=48`).
   - **What genuinely holds:**
     1. Exact FP64 invariants: `‖S_t P_t − I‖_F ≤ 4.64e-15`, `‖P_t z_t − u/(1+q)‖ ≤ 4.86e-16`, Matrix Determinant Lemma telescoping error `< 1e-14`, spherical tangent Resolvent–Huber equivalence `2.78e-16`, and Gate 0 strict causality `0.0e+00` in both `FP64` and `FP32` for both `burg` and `huber` modes. In `FP32`, cumulative Sherman–Morrison inverse drift stored in JSON is `2.5e-6` (`T=64`, `T=128`) and `2.7e-6` (`T=512`).
     2. **Genuine small-ridge Burg failure mode on low-rank MQAR:** At small ridge $\varepsilon_0 = 0.5$, `causal_burg_a=1.0` maintains high `PR` (`30.61/32` at `S=64`) but collapses MQAR accuracy to `11.5% / 3.4% / 1.1%` (`@S16`) and `13.5% / 4.0% / 1.2%` (`@S32`) because $h_\varepsilon(\lambda) = \frac{\lambda}{\lambda+\varepsilon}$ repels individual keys nearly as strongly as the shared cone while leaving empty orthogonal noise unpenalized.
     3. **Empirical verification of the large-ridge Huber $\to$ Nematic limit:** On a clean fixed-$\gamma = 8.0$ ridge sweep ($\varepsilon_0 \in \{20, 40, 80, 120, 240\}$), Huber Sherman–Morrison monotonically recovers running-sum quadratic nematic accuracy (`m=48, @S32`: `39.6% → 72.1% → 78.2% → 79.3% → 80.6%` vs. running-sum `81.8%`). **Practical rule:** use running-sum quadratic nematic when only anti-collapse is needed (simpler and `~1.3–1.4×` faster); use Sherman–Morrison when the exact online precision matrix $P_t$ and per-token information gains $\log(1 + z_t^\top P_{t-1} z_t)$ are also required.

---

## 1. Pillar 1 — 5-LLM Pareto Plateau (`results_pareto_burg_resolvent_5llm.json`)

**Driver:** [bench_pareto_burg_resolvent_directed_5llm.py](../experiments/zero_nn_e7_frontier/bench_pareto_burg_resolvent_directed_5llm.py) · **JSON:** [results_pareto_burg_resolvent_5llm.json](results_pareto_burg_resolvent_5llm.json)  
**Inductive Gate (`T_iso_all_5_families`):** **PASS** (`tr_drift = 0.0`, `other_te_drift = 0.0` across Nyström, Nematic Lohe, Burg Lohe, Tikhonov Resolvent, and Tikhonov Heat Kernel).  
**World Graph Diagnostics:** `n_tr = 900`, `val = 241`, `test = 388`, `fiedler_gap = 0.12028`, `gamma_nys = 45.39` (`top-256 = 44.25`, `~335–336` positive eigenvalues near `0`), `WF_PR(10) = 32.6`.

| Solver (`D = 256`, `D_proj = 192`, 5 Real LLMs) | `PR_train` | `val_241` Top-10 | `test_388` Top-1 | `test_388` Top-10 | `test_388` MRR | `comb_629` Top-10 | Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| `nystrom_t=0.5` *(val-sel)* | 146.6 | 76.8% | 23.5% | 68.2% | 0.3769 | 59.3% | Closed-form baseline |
| `tikh_nys_t=0.0` | 205.2 | 75.6% | 23.2% | 65.9% | 0.3716 | 58.7% | Whitened `t=0` |
| `nematic_lohe_g=10` | 38.5 | 69.6% | 13.7% | 58.8% | 0.2768 | 48.5% | 600 steps (unconverged, `> 1e-4`) |
| `nematic_lohe_g=40` | 134.6 | 77.0% | 22.7% | 68.3% | 0.3736 | 60.2% | 600 steps (unconverged, `> 1e-4`) |
| `nematic_lohe_auto_g=45.4` *(val-sel)* | 146.3 | 77.3% | 23.4% | 68.6% | 0.3782 | 60.1% | Zero-tuning $\gamma=\mathrm{Tr}(K_+)$; 600 steps (`max_step = 5.7e-4`) |
| `burg_logdet_lohe_a=0.25` | 3.7 | 46.3% | 6.7% | 31.1% | 0.1502 | 26.8% | Finite-ridge collapse (`α=0.25`, 500-step cap) |
| `burg_logdet_lohe_a=0.5` | 11.1 | 63.1% | 14.1% | 50.8% | 0.2598 | 43.8% | Finite-ridge low-PR (`α=0.5`, 500-step cap) |
| `burg_logdet_lohe_a=1.0` | 184.5 | 75.6% | 23.4% | 66.3% | 0.3733 | 58.4% | Local ODE, 500-step cap |
| `burg_logdet_lohe_a=2.0` *(val-sel)* | 214.4 | 75.8% | 23.4% | 66.5% | 0.3730 | 58.5% | Local ODE, 500-step cap |
| `tikh_resolvent_d=0.5` | 184.8 | 76.4% | 23.3% | 67.1% | 0.3748 | 59.8% | Closed-form Resolvent |
| `tikh_resolvent_d=1.0` *(val-sel)* | 193.9 | 76.7% | 23.4% | 67.2% | 0.3754 | 59.6% | Closed-form Resolvent |
| `tikh_heat_kernel_b=1.0` | 186.1 | 76.8% | 23.5% | 67.2% | 0.3763 | 60.0% | Closed-form Heat Kernel |
| `tikh_heat_kernel_b=2.0` *(val-sel)* | 153.5 | 76.9% | 23.0% | 67.7% | 0.3725 | 59.5% | Closed-form Heat Kernel |
| `product_sphere_wk_x_wd_burg_a1` | 144.9 | 77.2% | 21.2% | 68.5% | 0.3639 | 59.8% | $S^{127}\times S^{127}$, no pre-fusion |
| `jordan_wielandt_dir_fc` | 27.8 | 61.7% | 11.4% | 49.5% | 0.2341 | 40.9% | Banlist-filtered (`1,680` out / `14.5%` cov; see R2-8) |
| *REF: Neural `bge-large` (335M)* | 39.3 | 87.4% | 35.5% | 78.6% | 0.4937 | 71.6% | Pretrained neural embedder |
| *REF: Neural `e5-large` (335M)* | 31.7 | 86.6% | 37.0% | 80.4% | 0.5140 | 73.0% | Pretrained neural embedder |
| *REF: `LLM-to-LLM` (20 pairs, computed)* | 72.35 | — | — | — | — | 94.8% | `unif = -3.7039`, `cos = 0.4830` |

**Object-Cluster Paired Contrasts on `test_388` (Val-Selected Family Winners vs. `nystrom_t=0.5`, `C = 92` object clusters, unadjusted two-sided exploratory `p`):**
- `nematic_lohe_auto_g=45.4` vs. `nystrom_t=0.5`: Top-10 `Δ = +0.41 pp` (`CI [-0.83, +1.44]`, `p = 0.529`); Top-1 `Δ = -0.10 pp` (`p = 0.930`).
- `tikh_heat_kernel_b=2.0` vs. `nystrom_t=0.5`: Top-10 `Δ = -0.46 pp` (`CI [-1.32, +0.62]`, `p = 0.472`); Top-1 `Δ = -0.52 pp` (`p = 0.204`).
- `tikh_resolvent_d=1.0` vs. `nystrom_t=0.5`: Top-10 `Δ = -0.98 pp` (`CI [-2.09, +0.45]`, `p = 0.221`); Top-1 `Δ = -0.15 pp` (`p = 0.877`).
- `burg_logdet_lohe_a=2.0` vs. `nystrom_t=0.5`: Top-10 `Δ = -1.65 pp` (`CI [-2.91, -0.12]`, unadjusted `p = 0.0495`, `ns` under multiplicity); Top-1 `Δ = -0.05 pp` (`p = 0.971`).

---

## 2. Pillar 2 — Controlled Evaluation Behind Frozen $R_0$ (`dK/dt ≠ 0`)

**Drivers:** [bench_adiabatic_ablation_5seed.py](../experiments/zero_nn_e7_frontier/bench_adiabatic_ablation_5seed.py), [bench_adiabatic_gauge_tracking_5llm.py](../experiments/zero_nn_e7_frontier/bench_adiabatic_gauge_tracking_5llm.py)  
**JSONs:** [results_adiabatic_ablation_5seed.json](results_adiabatic_ablation_5seed.json), [results_adiabatic_gauge_tracking_5llm.json](results_adiabatic_gauge_tracking_5llm.json)  
**Hygiene:** Train-only reveal vocabulary; inductive isolation asserted (`0.0` drift); harmonized `query_steps = 40` at `t = 0` and `t > 0`; `water_filling_diagnostics` timed inside `nematic_auto_adiabatic`; single-thread pinned BLAS (note: wall-clock timings below are single-shot under background machine load and are not interpreted as speed rankings).

### 2.1 Five-Seed Streaming Knowledge Acquisition (`30% → 100%`, Frozen $R_0$ Fit at `30%`)

| System (`5` train-vocab reveal seeds, `n_ho = 629`, 5 Real LLMs) | Final Top-10 (Mean ± SD) | Per-Seed Top-10 (%) | Mean `frame_cos` | Step Time (1-shot) |
|---|---:|---|---:|---:|
| `frozen_res_t0_stale` (stale anchors + stale rows) | 49.68% ± 1.20% | `51.51, 48.39, 48.93, 49.51, 50.08` | — | — |
| `ctrl_tracked_burg_stale_rows` (tracked anchors + stale rows) | 48.72% ± 1.15% | `50.65, 48.14, 48.17, 47.79, 48.87` | — | — |
| **`ctrl_frozen_res_t0_fresh_rows`** *(P0-1 control: frozen `P_op` + fresh rows)* | **57.24% ± 0.36%** | `57.71, 57.11, 56.79, 57.11, 57.49` | — | — |
| **`ctrl_frozen_burg_t0_fresh_rows`** *(P0-1 control: frozen Burg bath + fresh rows)* | **57.86% ± 0.65%** | `58.25, 57.87, 58.03, 56.76, 58.41` | — | — |
| **`ctrl_frozen_nem_auto_t0_fresh`** *(P0-1 control: frozen Nem bath + fresh rows)* | **57.77% ± 0.59%** | `58.54, 57.65, 57.71, 56.92, 58.03` | — | — |
| `fresh_eigh_signfixed` (sign-canonicalized `eigh(K(t))`) | 2.22% ± 1.52% | `0.64, 2.42, 0.89, 2.80, 4.36` | 0.0418 | 1.005s |
| `eigh_chained_stitch` (chained Procrustes stitch) | 55.91% ± 0.78% | `57.14, 55.36, 56.03, 55.87, 55.14` | — | — |
| `eigh_direct_stitch_Z0` (direct Procrustes stitch to `Z0`) | 57.06% ± 0.85% | `58.51, 56.50, 57.07, 56.85, 56.38` | — | — |
| `nematic_g10_adiabatic` (fixed $\gamma=10$ ODE) | 46.37% ± 0.35% | `46.87, 46.07, 46.55, 46.04, 46.30` | 0.9525 | 0.669s |
| `nematic_auto_adiabatic` ($\gamma(t)=\mathrm{Tr}(K_+(t))$, timed inside) | 57.93% ± 0.58% | `58.92, 57.58, 57.65, 57.55, 57.93` | 0.9155 | 0.976s |
| `burg_a1_adiabatic` (local Burg ODE, zero `eigh`) | 56.92% ± 0.33% | `57.11, 57.23, 57.01, 56.38, 56.85` | 0.8945 | 1.071s |
| *REF: Train-only refit of $R$ at `100%`* | *59.78% ± 0.00%* | `59.78 × 5` | — | — |

**Object-Cluster (`C = 118`) and Relation-Cluster (`C = 12`) Two-Sided Sign-Flip Holm-9 Tests:**

| Contrast | Δ (pp) | Object CI95 (pp) | `p_obj_2s` | `p_holm9 (obj)` | `p_holm9 (rel)` |
|---|---:|---|---:|---:|---:|
| `ctrl_frozen_res_fresh` vs. `frozen_stale` | **+7.55** | `[+5.99, +8.85]` | `≤ 1e-4` | **`≤ 0.0009`** | **0.0189** |
| `burg_tracked` vs. `ctrl_frozen_burg_fresh` | **-0.95** | `[-1.60, -0.36]` | 0.0056 | **0.0336** | 0.1086 |
| `ctrl_tracked_burg_stale` vs. `frozen_stale` | **-0.96** | `[-1.72, -0.33]` | 0.0044 | **0.0308** | **0.0462** |
| `nem_auto_tracked` vs. `ctrl_frozen_na_fresh` | +0.16 | `[-0.51, +0.68]` | 0.6177 | 1.0000 | 1.0000 |
| `burg_tracked` vs. `ctrl_frozen_res_fresh` | -0.32 | `[-1.05, +0.47]` | 0.4231 | 1.0000 | 1.0000 |
| `burg_tracked` vs. `eigh_direct_stitch_Z0` | -0.15 | `[-1.31, +0.81]` | 0.7875 | 1.0000 | 1.0000 |
| `burg_tracked` vs. `eigh_chained_stitch` | +1.01 | `[-0.05, +1.85]` | 0.0817 | 0.3268 | 1.0000 |
| `burg_tracked` vs. `nem_g10_tracked` | **+10.55** | `[+7.33, +14.26]` | `≤ 1e-4` | **`≤ 0.0009`** | **0.0189** |
| `nem_auto_tracked` vs. `burg_tracked` | +1.01 | `[+0.32, +1.57]` | 0.0126 | 0.0630 | 0.8209 |

### 2.2 Complete Regime B Trajectory (`K_wk → K_wd` Cross-View Homotopy, Frozen $R_0$ at `s = 0.10`, Single Run)

| Step | `FrozStale` | `CtrlResFr` | `CtrlBrgFr` | `FreshSign` | `ChStitch` | `DirStZ0` | `BurgODE` | `BurgCos` | `BurgCKA` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `s=0.10` | 59.65% | 59.65% | 60.29% | 59.65% | 59.65% | 59.65% | 60.29% | 0.9922 | 0.9698 |
| `s=0.20` | 59.65% | 61.34% | 61.30% | 11.07% | 61.08% | 61.08% | 61.34% | 0.9854 | 0.9698 |
| `s=0.30` | 59.65% | 61.37% | 61.27% | 5.63% | 61.65% | 61.65% | 61.40% | 0.9850 | 0.9686 |
| `s=0.40` | 59.65% | 60.60% | 60.51% | 5.72% | 61.05% | 60.95% | 61.56% | 0.9845 | 0.9669 |
| `s=0.50` | 59.65% | 58.60% | 59.14% | 6.96% | 60.00% | 59.94% | 60.45% | 0.9837 | 0.9656 |
| `s=0.60` | 59.65% | 56.06% | 56.47% | 6.58% | 57.11% | 56.47% | 58.25% | 0.9824 | 0.9638 |
| `s=0.70` | 59.65% | 52.46% | 53.13% | 3.18% | 53.99% | 52.66% | 54.69% | 0.9808 | 0.9611 |
| `s=0.80` | 59.65% | 48.30% | 49.09% | 1.37% | 49.32% | 48.20% | 50.59% | 0.9792 | 0.9571 |
| `s=0.90` | 59.65% | 44.01% | 44.23% | 2.38% | 44.26% | 43.02% | 45.56% | 0.9778 | 0.9500 |
| **After-`t0` mean** | **59.65%** | 55.34% | 55.64% | 5.36% | 56.06% | 55.50% | 56.73% | 0.9824 | 0.9629 |

---

## 3. Pillar 3 — Causal $O(T D^2)$ Sherman–Morrison Resolvent vs. Fair Running-Sum Nematic

**Driver:** [bench_causal_sherman_morrison_burg.py](../experiments/zero_nn_e7_frontier/bench_causal_sherman_morrison_burg.py) · **JSON:** [results_causal_sherman_morrison_burg.json](results_causal_sherman_morrison_burg.json)

**Exact Invariants (Single Pinned-Thread Run):**
- FP64 (`T=64, D=32`): `‖S_t P_t − I‖_F ≤ 4.64e-15`, `‖P_t z_t − u/(1+q)‖ ≤ 4.86e-16`, Matrix Determinant Lemma telescoping error `< 1e-14`, spherical tangent Resolvent–Huber equivalence `2.78e-16`.
- FP32 Sherman–Morrison inverse drift `‖S_T P_T − I‖_F` (JSON values): `2.5e-6` (`T=64`), `2.5e-6` (`T=128`), `2.7e-6` (`T=512`).
- Gate 0 strict causality (`S=16` dynamic steps): `0.0e+00` in both `FP64` and `FP32` for both `burg` and `huber` modes.

| Method (Single-Thread Pinned BLAS) | `m=16, D=32` `@S16 / @S32` (time) | `m=32, D=64` `@S16 / @S32` (time) | `m=48, D=128` `@S16 / @S32` (time) |
|---|---|---|---|
| `attractive_only` ($\gamma=0$) | `6.2% / 6.5%` (0.9s) | `3.6% / 3.1%` (3.1s) | `2.1% / 2.2%` (8.1s) |
| `causal_nem_run_g=4.0` *(fair $O(TD^2)$ running sum)* | `88.5% / 39.5%` (**1.2s**) | `74.5% / 86.6%` (**3.3s**) | `35.4% / 74.3%` (**6.7s**) |
| `causal_nem_run_g=8.0` *(fair $O(TD^2)$ running sum)* | `88.5% / 21.5%` (**1.2s**) | `83.6% / 82.4%` (**3.4s**) | `48.8% / 81.8%` (**7.7s**) |
| `causal_nem_cumsum_g=8.0` *(legacy `(T,D,D)` cumsum)* | `88.5% / 21.5%` (3.5s) | `83.6% / 82.4%` (17.7s) | `48.8% / 81.8%` (44.3s) |
| `causal_burg_a=1.0_e0.5` *(small-ridge failure mode)* | `11.5% / 13.5%` (1.9s) | `3.4% / 4.0%` (4.4s) | `1.1% / 1.2%` (8.9s) |
| `huber_sm_g=8.0_e=20` *(fixed-$\gamma$ ridge grid)* | `89.5% / 31.5%` (1.6s) | `69.6% / 81.1%` (4.3s) | `22.1% / 39.6%` (9.1s) |
| `huber_sm_g=8.0_e=40` | `89.2% / 25.8%` (1.8s) | `78.8% / 85.5%` (3.6s) | `37.1% / 72.1%` (9.0s) |
| `huber_sm_g=8.0_e=80` | `88.8% / 23.5%` (2.1s) | `81.6% / 83.8%` (3.9s) | `44.0% / 78.2%` (9.1s) |
| `huber_sm_g=8.0_e=120` | `88.5% / 23.2%` (1.6s) | `82.6% / 83.0%` (3.9s) | `45.7% / 79.3%` (10.7s) |
| `huber_sm_g=8.0_e=240` | `88.5% / 22.5%` (1.6s) | `83.2% / 82.9%` (4.5s) | `47.8% / 80.6%` (9.5s) |

---

## 4. Formal Lean 4 Companion (`CausalBurgShermanMorrison.lean`)

**Module:** `Foundation/Rung0_Substrate/CausalBurgShermanMorrison.lean` (`1,528` lines, `sha256: 6031cd0c87d80c945d699350764eb8247ae634b7d0e5f030fcea7ca5cf19f139`)  
**Branch & Commits:** `feat/causal-burg-sherman-morrison-lean` (parent: `Foundation/main @ 796c3cd51`) — module commit `ac9b8d54d`, full governance views commit **`548c8e680`** (fetched into `coherence-lattice/foundation` object store; working-tree merge cleanly deferred so an independent sibling `local_unified/hourglass` merge already in progress in `coherence-lattice/foundation` is not disturbed).  
**Governance & Verification ([lean4_causal_burg_sm_verification.txt](../audits/lean4_causal_burg_sm_verification.txt)):**
- `lake build Foundation && lake build gen_views && lake exe gen_views`: **`gen_views OK — 2275 nodes`** (`2256 + 19`; `0` errors, `0` warnings on the module, `0` sorry, `0` forbidden tokens, `0` cross-rung leaks, `0` root-flag violations).
- `build_formal_declaration_map.py --check`: **`FORMAL DECLARATION MAP CURRENT: 2275 declarations`**.
- `./foundationctl check`: **`PROGRAM CHECK PASS: 31 claims, 21 packets, 2542 events, 18 organs, 2275 Lean nodes`**.
- `#print axioms` (all 19 public theorems): **19/19 strictly `[propext, Classical.choice, Quot.sound]`**.
- **Independent 3-Round Claude Fable 5.2 (`--effort xhigh`) Adversarial Audit ([FABLE_AUDIT_CAUSAL_BURG_SM_LEAN_2026-11-29.md](../audits/FABLE_AUDIT_CAUSAL_BURG_SM_LEAN_2026-11-29.md)):** Round 1 `0 P0, 7 P1` (prose only) → Round 2 `0 P0, 1 P1` (prose only) → Round 3 **`Verdict: PASS (0 P0, 0 P1, 2 cosmetic P2)`**.

**19 Registered Rung-0 Public Theorems (`1 .rooted` + `18 .mathematics`, `Foundation.Rung0.CausalBurgSM`):**
1. **Family 1 — Sherman–Morrison Precision Update & Information-Gain Telescoping (`7 .mathematics`):** `rankOneUpdate_posDef`, `shermanMorrison_denom_ge_one`, `shermanMorrison_rankOne_inv`, `shermanMorrison_apply_vec`, `shermanMorrison_loewner_contraction`, `matrix_determinant_lemma_rankOne`, `causal_burg_logDet_telescoping_info_gain` ($\log\det S_T = D\log\varepsilon_0 + \sum_{t<T}\log(1 + z_t^\top S_t^{-1} z_t)$).
2. **Family 2 — Resolvent-to-Huber-Nematic Tangent Duality, Causal Prefix Invariance & Retraction (`4 .mathematics`):** `sphere_tangentProj_resolvent_eq_neg_huberNematic` ($\Pi_{T_z S^{D-1}}(P z) = -\frac{1}{\varepsilon}\Pi_{T_z S^{D-1}}(G (G + \varepsilon I)^{-1} z)$), `huberNematic_spectral_filter_properties` (exact spectral bounds and $\varepsilon h_\varepsilon(\lambda) \to \lambda$ nematic limit), `causal_shermanMorrison_strict_causality` (including general SM recursion $S_{t+1}^{-1} = \mathrm{smUpdate}(S_t^{-1}, z_t)$), `sphere_retraction_chord_bound_and_unit`.
3. **Family 3 — Sign-Flip Gauge Instability, Adiabatic Chart Stability & `SU(2)` Spine Bridge (`4 .mathematics` + `1 .rooted`):** `gram_invariant_under_column_sign_flip`, `frozen_chart_alignment_flip_identity`, `adiabatic_frozen_chart_stability`, `adiabatic_multistep_frozen_chart_drift`, and **`causal_burg_quat_flow_eq_loheRHS_add_burg` (`.rooted`)** bridging directly to `SpineSU2.su2Flow` and `BridgeLohe.loheRHS` with non-vacuous `IsConstrainedGradientFor` existence on $S^3 \subset \mathbb{H}$.
4. **Family 4 — Concrete Non-Vacuity Witnesses (`3 .mathematics`):** `witness_shermanMorrison_and_detLemma_fin2`, `witness_huberNematic_signal_noise_separation`, `witness_gauge_flip_vs_adiabatic_fin2`.
