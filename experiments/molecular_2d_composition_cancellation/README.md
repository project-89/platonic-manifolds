# M2D-L13 · Composition-Cancelled Molecular Rotation, Early-Layer Steering, Clause-Local Gauge, and Topological Ring Geometry

## Story Emerging from the Data

In our previous two experiments (`M2D-L11` and `M2D-L12`), we tested pairs of molecules that share the exact same chemical formula and weight and differ only in where a single halogen atom sits around a benzene ring. Both a frozen large language model and our real pure-physics language geometry stalled just above chance on unfamiliar spatial descriptions, and live causal steering into a blank prompt failed completely.

We formed three concrete mechanistic diagnoses and tested all three cleanly in **M2D-L13** on the exact same held-out unseen molecular scaffolds:
1. **Composition was drowning out ring position:** Most of our calibration prose recited overall molecular recipes (carbon, hydrogen, ring, and bond counts), swamping the tiny one-atom shift. What happens if we cancel composition—either by linearly subtracting recipe sentences from contextual prose, or by subtracting partner isomers on the exact same scaffold and projecting cleanly onto the familiar position plane?
2. **Circular fingerprint hashes distorted the ring itself:** Local circular neighborhoods made the adjacent (*ortho*) site an outlier instead of laying *ortho*, *meta*, and *para* smoothly around the ring. What happens if we build a pure-physics two-dimensional molecular manifold from shortest-path bond distances and graph electrical resistance instead?
3. **Sequential transport tracked mention order:** What happens if we fold our pure-physics non-Abelian gauge operators locally inside each clause, with and without explicit negation reflection?

**The results came back decisively mixed—with three genuine breakthroughs and three honest, illuminating failures:**

1. **Cancelling composition via a rank-2 familiar-plane bridge unlocked strong zero-shot transfer to unfamiliar descriptions—in BOTH our pure-physics language geometry (zero neural networks, zero language-model weights) AND a frozen seven-billion-parameter language model.**
   - When we subtracted partner isomers on the same scaffold (`pair_diff_l8_960`, or equivalently anchored on `stripped_pos_only_3`) so overall composition vanished identically, our pure-physics gauge-and-relaxation language manifold jumped cleanly into reliable unfamiliar-wording transfer across every ring contrast on the primary 512D molecular map, reversed sharply below chance when we swapped the calibration labels, and passed every single pre-registered permutation and control gate.
   - Under the exact same clean calibration, the historical static word-bag SVD baseline stayed dead flat at chance—establishing a clear advantage of `cc_procrustes_gauge_relax` over that static SVD baseline (without isolating word-order sensitivity alone as the sole necessary mechanism).
   - Replacing the old circular-fingerprint map with our new pure-physics shortest-path and resistance-distance molecular manifold further raised descriptive unfamiliar-wording transfer all the way to the model's own oracle ceiling in the frozen seven-billion-parameter model, and drove our **pure-physics, zero-neural-network** system right alongside it—outperforming the smaller one-and-a-half-billion-parameter language model by a wide margin. (Note: those topological transfer scores are separate descriptive variants without corresponding archived permutation arrays; the pre-registered permutation tests and swap controls apply to the primary 512D arms.)
   - **Important boundary:** Simply regressing recipe sentences linearly out of full three-sentence contextual prose (`recipe_subtracted_prose`) did **not** clear our high-rank gate. The breakthrough required isolating the rank-2 familiar position plane via `pair_diff_l8_960` or `stripped_pos_only_3` rather than high-rank contextual prose. Also, static query insertion matched living edge plasticity on these fixed isomer snapshots (and topological live/fixed conditions share frozen anchors), so the gain comes from topological-distance geometry, composition cancellation, and gauge-relaxed language physics rather than query-only edge plasticity.
2. **Our new pure-physics topological and electrical-resistance molecular manifold satisfied both pre-registered ring-ordering inequalities.**
   - On completely unseen molecular families, it satisfied both specified distance inequalities—placing the *ortho*–*para* separation strictly above both *ortho*–*meta* and *meta*–*para* on class centroids and within-pair Euclidean distances (without claiming an exact one-dimensional embedding)—and separated every single held-out isomer pair cleanly.
3. **Live causal steering into a blank prompt still failed all pre-registered primary gates—exposing strong same-choice bias.**
   - At the early quarter-depth layer (`cut7`), the familiar-plane perturbation radius (`1.1742`) actually exceeded both the contemporaneous baseline (`0.8610`) and `M2D-L11` (`0.8540`), yet heavy same-choice bias appeared across single-molecule probes, dropping even the model's own oracle ceiling on individual accuracy.
   - At the halfway layer (`cut14`), however, the composition-cancelled molecular patch produced a strong **paired** causal steering signal on unfamiliar English continuations that reversed cleanly when we swapped the calibration labels—yet the model chose the exact same continuation for both isomers individually (`100%` same-choice), locking single-molecule accuracy right at chance. Whether this same-choice bias is caused by constant mean displacement and whether adding a **zero-mean** differential steering vector directly onto the neutral prompt state would fix it remain open hypotheses for a dedicated follow-up test.
4. **In pure-physics clause-level order tests, local non-Abelian gauge operators made clause reversal symmetric, while explicit negation drove the polarity flip.**
   - Splitting at clause boundaries removed the reversed-clause flip completely while preserving strong sensitivity to word order inside a clause. Without a negation operator, however, unsupervised operators fell below chance because *absent* sat outside the top operator dictionary and fell back to the identity rotation. Adding an explicit negation sign lifted both forward and reversed clauses far above chance while staying non-commutative—yet `clause_local_pairwise_signed_neg` **failed to outperform** the matched permuted-operator control (`clause_local_pairwise_permuted_signed_neg`), which actually scored slightly higher on forward individual accuracy, showing that the polarity flip itself came from the explicit negation sign rather than learned operator alignment.

---

## Technical Details & Receipts

**PRELIMINARY / EXPLORATORY · M2D-L13** · Pre-run lock commit `2ed90a31689ad4dad70575888751761db8fa24c7` (parity-check alignment commit `64f55a80a30dcbf5d113d3f02dd97a44c6bb90ef` prior to GPU scoring) · Strict scaffold & connectivity-key disjointness (`5,955` unique scaffolds, `7,815` unique keys across `4,095` `L8` refs, `960` `L8` pairs, and `900` fresh `L9` pairs) · [Protocol](PROTOCOL.md) · [Summary JSON](../../results/molecular_2d_composition_cancellation/summary.json) · [SHA-256 Receipts](../../results/molecular_2d_composition_cancellation/receipts.sha256).

### Summary of All Pre-Registered Gate Verdicts

| Gate | Track & Arm | Verdict | Key Numbers & Notes |
|---|---|---:|---|
| **`Gate B4-v2`** | Pure-physics 2D Topological + Resistance Coherence Capital (`topo_256d_live`) | **PASS** | `centroid_meta_between = True` (`d_OM=0.896, d_MP=0.707, d_OP=0.988`); `pair_meta_between = True` (`2-3: 1.308, 3-4: 1.157, 2-4: 1.401`); direct `L9` paired **`100.00%`** (`900/900`), ind **`99.22%`** (`topo_256d_fixed`: `99.28% / 100.00%`, shared frozen anchors) |
| **`Gate A2`** | `Qwen2.5-7B` `L21` Alignment (`pair_diff_l8_960`, rank-2 familiar-plane bridge, single unseen molecule) | **PASS** | Primary 512D: `59.52% [58.95, 60.09]` ind / `65.11% [64.29, 65.89]` ass (`2-3/2-4/3-4 = 61.3/60.9/56.3%`), swap `39.83% / 35.46%`, `p_perm = 0.001 / 0.001`. Descriptive `topo_live` variant (no archived permutation array): **`67.51% [67.25, 67.76]` ind / `69.38%` ass** (matching `66.67%` oracle) |
| **`Gate A2b`** | `Qwen2.5-7B` `L21` Alignment (`stripped_pos_only_3`, rank-2 familiar-plane bridge, single unseen molecule) | **PASS** | Primary 512D: `59.33% [58.76, 59.90]` ind / `64.93%` ass, swap `40.70% / 35.10%`, `p_perm = 0.001 / 0.001`. Descriptive `topo_live` variant (no archived permutation array): **`67.30%` ind / `69.46%` ass** |
| **`Gate B2-v2`** | Pure-Physics ZeroNN `cc_procrustes_gauge_relax` (`pair_diff_l8_960`, **0 NNs / 0 LLM weights**) | **PASS** | Primary 512D: `58.36% [57.82, 58.90]` ind / `62.62% [61.64, 63.53]` ass (`2-3/2-4/3-4 = 64.4/54.2/56.4%`, `L10 = 57.08/61.54%`), swap `41.51% / 36.19%`, `p_perm = 0.001 / 0.001` (same-arm lift over `old_svd_bow`: `+8.63 pp` ind / `+12.89 pp` ass). Descriptive `topo_live` variant (no archived permutation array): **`64.65% [64.31, 64.98]` ind / `70.51%` ass** (`L10 = 60.93% / 68.53%`) |
| **`Gate A1`** | `Qwen2.5-7B` `L21` High-Rank Residual (`recipe_subtracted_prose`, 32D) | **FAIL** | `52.67% / 58.72%` vs. `matched_full_prose_whitened` `52.39% / 58.24%` (`3-4` = `49.88%`); descriptive `topo_live` variant reached `56.12% / 58.03%` |
| **`Gate B2-v2` (other)** | `cc_fiber_bundle` (`pair_diff`) & all `recipe_subtracted_prose` ZeroNN arms | **FAIL** | `cc_fiber_bundle` `pair_diff`: `54.37% / 55.03%` (`2-4 = 45.3%`, `p_perm = 0.003 / 0.059`); `old_svd_bow` `pair_diff`: `49.73% / 49.73%` (chance) |
| **`Gates C1, C2, C2b`** | `Qwen2.5-7B` & `1.5B` `cut7` Live Causal Steering (blank neutral prompt) | **FAIL** | `7B cut7` `ORACLE_3` = `50.00% / 100.00%` (`r_f3 = 1.1742`, exceeding `baseline 0.8610` and `L11 0.8540`; `pair_diff` `47.00% / 46.89%`, `83.6%` same-choice); `7B cut14` diagnostic `pair_diff_l8_960` reached **`69.67% [66.67, 72.56]` paired** (reversing to **`28.56%`** under swap) at `100%` same-choice (`50.00%` ind) |
| **`Gates B1-v2`** | Pure-Physics Clause-Local Pairwise Gauge (`768` `L8` test pairs, Fwd + Rev) | **FAIL** | Unsupervised (`0` neg list): `cos(cat,dog)=0.418`, `diff_cos=+0.9994`, `45.57%/34.11%` fwd & `45.57%/33.53%` rev (`R_absent = I`). Explicit `-1` neg: `71.52%/95.31%` fwd & `71.94%/95.44%` rev, **failed to outperform** matched `permuted_signed_neg` (`72.72%/95.05%`, diff `−1.20 pp [−2.28, −0.13]`) |

### Part 1 · `M2D-L13A`: Frozen LLM Composition-Cancellation Ladder (`L21` Primary Alignment, `native_cos`, 900 `L9` Pairs)

| Model & Arm (`L21`) | `L9` Unfam Ind [95% CI] | `L9` Ass | `2-3 / 2-4 / 3-4` Ind | Familiar Ind / Ass |
|---|---:|---:|---|---:|
| `Qwen2.5-7B` `baseline_full_prose_32d` | 52.12% [51.74, 52.52] | 58.35% | 52.2 / 53.7 / 50.6% | 56.33% / 75.33% |
| `Qwen2.5-7B` `matched_full_prose_whitened` | 52.39% [51.94, 52.84] | 58.24% | 51.7 / 54.2 / 51.3% | 57.61% / 79.11% |
| `Qwen2.5-7B` `recipe_subtracted_prose` | 52.67% [52.19, 53.16] | 58.72% | 52.9 / 55.3 / 49.9% | 57.11% / 75.67% |
| `Qwen2.5-7B` `recipe_subtracted_prose` (`topo_live`) | 56.12% [55.32, 56.92] | 58.03% | 53.4 / 62.4 / 52.6% | 68.50% / 76.00% |
| `Qwen2.5-7B` `stripped_pos_prose_9` | 50.73% [50.30, 51.17] | 51.08% | 49.3 / 53.7 / 49.2% | 67.44% / 94.22% |
| `Qwen2.5-7B` `stripped_pos_only_3` (512D live) | **59.33%** [58.76, 59.90] | **64.93%** | 59.7 / 61.9 / 56.4% | 78.28% / 93.00% |
| `Qwen2.5-7B` `stripped_pos_only_3` (`swap`) | 40.70% [40.08, 41.31] | 35.10% | 41.2 / 36.6 / 44.3% | 21.61% / 6.89% |
| `Qwen2.5-7B` `pair_diff_l8_960` (512D live) | **59.52%** [58.95, 60.09] | **65.11%** | 61.3 / 60.9 / 56.3% | 79.78% / 91.67% |
| `Qwen2.5-7B` `pair_diff_l8_960` (`static_full`) | 59.91% [59.35, 60.47] | 65.39% | 61.8 / 61.5 / 56.5% | 81.06% / 91.89% |
| `Qwen2.5-7B` `pair_diff_l8_960` (`pure_proc`) | 59.40% [58.82, 59.99] | 65.36% | 60.3 / 61.9 / 56.0% | 79.17% / 92.11% |
| `Qwen2.5-7B` `pair_diff_l8_960` (`desc_15d`) | 50.32% [50.14, 50.53] | 50.32% | 50.0 / 50.6 / 50.3% | 50.72% / 50.72% |
| `Qwen2.5-7B` `pair_diff_l8_960` (`swap`) | **39.83%** [39.23, 40.41] | **35.46%** | 39.8 / 36.2 / 43.5% | 20.61% / 8.44% |
| **`Qwen2.5-7B` `pair_diff_l8_960` (`topo_live`)** | **67.51%** [67.25, 67.76] | **69.38%** | **66.5 / 74.0 / 62.0%** | **99.44% / 100.00%** |
| `Qwen2.5-7B` `pair_diff_l8_960` (`topo_static_full`) | 67.49% [67.23, 67.74] | 69.26% | 66.5 / 74.0 / 62.0% | 99.50% / 100.00% |
| `Qwen2.5-7B` `oracle_familiar` (ceiling) | 66.67% | 70.83% | 62.5 / 75.0 / 62.5% | 100.00% / 100.00% |
| `Qwen2.5-1.5B` `pair_diff_l8_960` (`topo_live`) | 45.97% | 43.76% | (oracle `43.75%`) | — |

* Exact steering parity checks passed (`noop = prefix = before = head = 0.0`, `zero_change > 0`: `79.44 / 106.03` on `1.5B`, `151.38 / 220.09` on `7B`).
* `Qwen2.5-7B` `cut14` diagnostic steering (`unfamiliar_primary`, prior-calibrated, `same_choice = 100.0%`): `ORACLE_3 = 50.00% / 66.67%` (`alt = 66.67% / 66.67%`, `fam = 50.00% / 100.00%`), `baseline_full_prose_32d = 49.94% / 50.89%`, `pair_diff_l8_960 = 50.00% / 69.67% [66.67, 72.56]`, `stripped_pos_only_3 = 50.00% / 68.44% [65.56, 71.33]`, `pair_diff_l8_960__swap = 50.00% / 28.56% [25.78, 31.44]`, `pair_diff_l8_960__shuffle_0 = 50.00% / 56.00%`.

### Part 2 · `M2D-L13B`: Pure-Physics ZeroNN (`0` NNs, `0` SGD, `0` LLM Weights)

#### `B2-v2` Composition-Cancellation Ladder (`900` Fresh `L9` Pairs, Chemistry A+B Pooled + `1B`)

| Language Manifold & Arm | `L9` Unfam Ind [95% CI] | `L9` Ass | `2-3 / 2-4 / 3-4` Ind | `L10` Unfam Ind / Ass |
|---|---:|---:|---|---:|
| `old_svd_bow` `baseline_full_prose_32d` | 49.68% [49.34, 50.02] | 49.51% | 50.9 / 47.6 / 50.5% | 48.69% / 46.57% |
| `old_svd_bow` `pair_diff_l8_960` (512D / `topo_live`) | 49.73% / 48.26% | 49.73% / 51.08% | 52.2 / 43.0 / 53.9% | 44.97% / 43.40% |
| `cc_fiber_bundle` `pair_diff_l8_960` (512D / `topo_live`) | 54.37% / 57.82% | 55.03% / 54.91% | 62.8 / 45.3 / 55.0% | 53.10% / 54.97% |
| `cc_procrustes_gauge_relax` `baseline_full_prose_32d` | 51.14% [50.82, 51.47] | 53.24% | 52.6 / 48.8 / 51.9% | 51.68% / 55.75% |
| `cc_procrustes_gauge_relax` `matched_full_prose_whitened` | 51.11% [50.76, 51.44] | 54.72% | 51.9 / 49.2 / 52.3% | 51.89% / 56.29% |
| `cc_procrustes_gauge_relax` `recipe_subtracted_prose` | 51.09% [50.76, 51.42] | 54.67% | 51.9 / 49.2 / 52.2% | 51.91% / 56.22% |
| **`cc_procrustes_gauge_relax` `pair_diff_l8_960` (512D live)** | **58.36%** [57.82, 58.90] | **62.62%** | **64.4 / 54.2 / 56.4%** | **57.08% / 61.54%** |
| `cc_procrustes_gauge_relax` `pair_diff_l8_960` (`static_full`) | 58.59% [58.03, 59.14] | 63.11% | 64.6 / 54.5 / 56.7% | 57.31% / 61.97% |
| `cc_procrustes_gauge_relax` `pair_diff_l8_960` (`desc_15d`) | 50.21% [50.02, 50.42] | 50.21% | 50.0 / 49.8 / 50.8% | 50.15% / 50.15% |
| `cc_procrustes_gauge_relax` `pair_diff_l8_960` (`swap`) | **41.51%** [40.95, 42.08] | **36.19%** | 33.8 / 49.0 / 41.8% | 42.60% / 37.24% |
| **`cc_procrustes_gauge_relax` `pair_diff_l8_960` (`topo_live`)** | **64.65%** [64.31, 64.98] | **70.51%** | **71.7 / 56.5 / 65.8%** | **60.93% / 68.53%** |
| `cc_procrustes_gauge_relax` `pair_diff_l8_960` (`topo_static_full`) | 64.65% [64.32, 64.98] | 70.44% | 71.5 / 56.7 / 65.8% | 60.95% / 68.51% |
| `1b_cc_ordered_uv_phase` `pair_diff_l8_960` (512D / `topo_live`) | 55.69% / 56.29% | 57.54% / 64.21% | (swap `43.99% / 39.97%`) | — |

#### `B1-v2` Clause-Local Non-Abelian Gauge (`768` Held-Out `L8` Test Pairs, Chemistry A+B Pooled)

| Mode | `cos(cat, dog)` | `diff_cos(fwd, rev)` | Fwd Ind / Ass | Rev Ind / Ass |
|---|---:|---:|---:|---:|
| `old_svd_bow` | 1.0000 | +0.0000 | 50.00% / 50.00% | 50.00% / 50.00% |
| `cc_fiber_bundle` (`M2D-L12` sequential) | 0.9729 | -0.3822 | 56.28% / 77.21% | 43.65% / 28.58% |
| `cc_procrustes_gauge_relax` (`M2D-L12` sequential) | 0.9459 | -0.3822 | 60.74% / 86.07% | 38.80% / 16.34% |
| `clause_local_pairwise` (unsupervised, `0` neg list) | 0.4180 | +0.9994 | 45.57% / 34.11% | 45.57% / 33.53% |
| `clause_local_pairwise_permuted` (unsigned null) | 0.4179 | +0.9992 | 46.68% / 36.85% | 46.09% / 35.55% |
| `clause_local_pairwise_abelian` | 0.4233 | +0.9999 | 37.08% / 12.37% | 36.82% / 12.37% |
| `clause_local_pairwise_signed_neg` (explicit `-1`) | **0.4180** | **+0.9867** | **71.52% / 95.31%** | **71.94% / 95.44%** |
| `clause_local_pairwise_permuted_signed_neg` (matched null) | 0.4179 | +0.9858 | 72.72% / 95.05% | 72.40% / 95.18% |
| `clause_bow_signed_neg` (BOW + explicit `-1`) | 1.0000 | +0.9655 | 73.05% / 95.05% | 72.43% / 94.99% |

### Provenance & Deterministic Replay

* Pure-physics `topo_manifold` (`256D`): `capital_init = 6.8325 → capital_final = 7.2462` (`monotone_gain = True`, `I_phi = 0.4781`, `PR = 229.73`, `anchor_drift = 0.0`, `l8_pair_clr_motion = 0.1967`, `l9_pair_clr_motion = 0.1997`). Note: frozen anchors are shared between `topo_live` and `topo_static_full`, so the live/static comparison on topological arms reflects query-insertion plasticity.
* Independent re-execution of `analyze.py` reproduced `summary.json` byte-for-byte (`585fb833a5a515a8081685fdfb0e7736c474e29319600b67b563d0a137ef6c38`).
* `receipts.sha256` (`3ffe353d8e2d4b4efabdb772392736b97e339e016cb7fbcf6fadd6c0a94c9678`) covers all 16 raw GPU/CPU arrays, metadata locks, and `summary.json` (`16/16 OK`).
* **Commit & archive provenance note:** `raw_llm/*/run_meta.json` embeds the original pre-run bundle lock `2ed90a31689ad4dad70575888751761db8fa24c7` without separately stamping the execution commit `64f55a80a30dcbf5d113d3f02dd97a44c6bb90ef` (verified diff between `2ed90a3168` and `64f55a80a3` is strictly limited to `check_steering_parity` in `run_gpu.py`; execution chronology itself is not independently stamped inside the GPU metadata). The 7 raw `.npz` files covered by `receipts.sha256` are ignored by repository `.gitignore` and are preserved alongside the tracked JSON receipts locally and in offline external archive storage.
* **Independent cold-start post-run audit (Astra):** `PASS (0 P0, 0 P1)` — verified `16/16` SHA-256 receipts, `613/613` finite arrays across 7 NPZ archives, `5,955` unique scaffolds / `7,815` unique connectivity keys, and independently recomputed all primary metrics, stratified bootstraps, synchronized permutations, and steering margins from raw `.npz` arrays within `1e-12` without executing `analyze.py` (including same-arm SVD lift `+8.63 pp` ind `[+8.00, ...]` and `+12.89 pp` paired `[+11.76, ...]`).
