# M2D-L14 · Origin-Preserving Differential Molecular Causal Steering in Frozen Qwen2.5-7B

## Story Emerging from the Data

In `M2D-L13`, injecting a molecularly rotated ring-position vector into a blank prompt at the halfway layer of frozen `Qwen2.5-7B` produced a strong *paired* causal steering reversal, yet collapsed to exact coin-flip accuracy on individual unseen molecules (`100%` same-choice bias). Inspecting the archived log-probabilities raised a concrete mechanistic hypothesis: replacing the blank prompt's untouched hidden state with the calibration prompt's average state introduced a large constant offset between continuations — roughly ten times bigger than the per-molecule signal itself — forcing the model to pick the same continuation for both molecules individually.

**M2D-L14** tested two clean, zero-leakage causal remedies on the exact same frozen `Qwen2.5-7B` model and `900` unseen mass-matched positional-isomer pairs (calibrated strictly on `L8`'s `960` within-scaffold partner pairs, with **zero** test-set centering and exact batch-shape-matched causal parity):
1. **Origin-preserving additive steering:** leave the blank prompt's native hidden state untouched and add only the centered-plane molecular displacement vector directly onto it (native step size `1.0`), scored strictly against the unpatched neutral prompt.
2. **Calibration-origin subtraction ablation:** apply `M2D-L13`'s exact replacement patch and subtract only a single zero-molecule pass evaluated at the calibration mean, directly testing whether the calibration-mean shift caused `M2D-L13`'s same-choice collapse.

We tested both mechanisms across two continuation formats: **Format A** (the exact `M2D-L11`/`M2D-L13` completion prompt where the continuation branches immediately on the spatial word) and **Format B** (all eight locked `M2D-L9` full-sentence unfamiliar wording sets appended after a colon), spanning mid-to-late single layers (`cut14`, `cut18`, `cut21`) and a four-layer residual sweep (`ml_14_20`).

**The results came back decisively split along a razor-sharp mechanistic boundary — delivering our first verified single-molecule causal steering passes into a blank prompt, while exposing the exact token-distance limit of single-token injection:**

1. **The same-choice trap is causally solved on Format A — both pre-registered `cut14` topological gates (`S3-topo` and `S4-A`) PASSED all thirteen conditions.**
   - Leaving the neutral state intact and adding the topological molecular displacement at `cut14` (`S3-topo`) broke the `100%` same-choice trap cleanly, lifting single-molecule unfamiliar steering well above chance across every ring contrast, reversing sharply below chance under contrast-conditioned label swap, and decisively beating every shuffle, physical-descriptor, and replacement baseline. Under the same protocol, Morgan fingerprints (`S3-morgan`) improved strongly over replacement yet narrowly missed the pre-registered confidence lower bounds — isolating a concrete causal-steering advantage for our ring-ordered topological and electrical-resistance molecular manifold over circular fingerprints.
   - Directly testing the calibration-mean hypothesis (`S4-A`) confirmed the diagnosis even more dramatically: subtracting only the single zero-molecule calibration-origin pass from `M2D-L13`'s replacement mechanism lifted single-molecule steering on unseen molecules from coin-flip chance into the high seventies (and low eighties paired), reversing into the low twenties under label swap.
2. **Exploratory depth scaling on Format A revealed dramatic late-layer and multi-layer causal steering.**
   - At three-quarter depth (`cut21`, matching the late semantic layer where alignment peaked in `M2D-L13`), origin-preserving additive steering from pure topological molecular geometry drove single-molecule unfamiliar steering to near-ceiling accuracy with a massive label-swap inversion, while simultaneously steering familiar *ortho/meta/para* continuations cleanly above chance and far outperforming descriptor (`50.44%`) and shuffle (`49.50%`, `54.39%`) controls.
   - Both `cut18` and spreading the same unit-radius displacement across four layers (`ml_14_20`) steered *all three* Format A continuation sets — primary unfamiliar, alternative unfamiliar, and familiar — simultaneously in the right direction with clean label-swap reversals, with `ml_14_20` giving the strongest joint signal across all three.
3. **Honest failure — all six Format B broad full-sentence gates (`S1`, `S2`, `S4-B`, and all three `S5` depth sites) FAILED.**
   - Across all six pre-registered Format B gates, pooled eight-set molecular steering stayed near chance (`48.6%–51.8%` individual), and unit-scale text-only oracle paired assignment (`oracle_add_exact`) likewise stayed weak (`37.5%–54.2%`, though `cut21` high-dose `oracle_add_unit` at `α = 4.0` reached `60.42% / 66.67%`; note that 3-row oracle passes were evaluated at batch size `3` against batch-60 references, so oracle individual accuracies carry an unmeasured BF16 batch-shape caveat, whereas paired assignment cancels any common reference offset).
   - **Open hypothesis on why Format B failed:** Format A and Format B simultaneously vary the neutral prefix, calibration prompts, wording, sentence length, and branching position, so this run does not isolate a single causal factor. One plausible hypothesis consistent with the wording sensitivity is **shared-prefix dilution**: seven of the eight Format B full-sentence templates begin with two to eleven identical words before branching on ring position, whereas the sole token-0 branching set (`b4`: *"No carbon..."* / *"A single carbon..."* / *"Two carbons..."*) reached `62.22%` individual / `68.00%` paired (`38.94%` swap) at `cut21`. However, Format B `a3` at `cut18` still achieved `55.28% / 64.22%` (`44.17% / 35.89%` swap) despite substantial shared opening wording — confirming that a dedicated controlled ablation varying only shared prefix length is needed to test that mechanism cleanly.
4. **Honest static-control boundary:** Across all available static additive controls (`morgan_static_full__add` end-to-end static at `cut14`, and `topo_static_full__add` sharing frozen `L8` anchors with `topo_live__add` at every site; no matched static replacement arm was run for `S4-A`), static geometry matched live query insertion — showing no established benefit from live query plasticity on these fixed snapshots. The observed causal steering gains therefore trace to **origin-preserving differential injection (or calibration-origin subtraction), rank-2 composition cancellation, and topological ring geometry** rather than query-time edge plasticity.

---

## Technical Details & Receipts

**PRELIMINARY / EXPLORATORY · M2D-L14** · Pre-registration lock commit `8152a2c0fa9843ebd9bb71e44ce316620afccd29` · Execution commit `262b994532e0fed95d89fef460afa34c824ed28a` (`run_gpu.py` SHA-256 `4142c8752d64eb933fb41dbe285e38533d5c34a7a0845b7be4d1f0f9a89a2655`; within `experiments/molecular_2d_zero_mean_steering/`, the diff from `8152a2c0fa` to `262b994532` touches only `run_gpu.py` for bit-exact `0.0`-parity tail-layer execution `layers[min_cut..27]` and fused `F.cross_entropy`, with zero changes to protocol, math, or gates — intervening commit `148e213` touched only unrelated manuscript files in `papers/drafts/molecular_geometry/structure_to_words/`) · Frozen `Qwen/Qwen2.5-7B` (`d149729398750b98c0af14eb82c78cfe92750796`, BF16, `sdpa`, `batch_size = 60` dividing `1,800` with zero remainder) · Exact `M2D-L13` `LAM_DIFF = 0.05` · Strict scaffold & key disjointness inherited from the sealed `M2D-L13` molecular bundle (`5,955` unique scaffolds, `7,815` unique keys across `4,095` `L8` refs, `960` `L8` pairs, and `900` fresh `L9` pairs) · [Protocol](PROTOCOL.md) · [Summary JSON](../../results/molecular_2d_zero_mean_steering/summary.json) · [SHA-256 Receipts](../../results/molecular_2d_zero_mean_steering/receipts.sha256).

### Preflight Parity & Batch-Shape Telemetry (All Passed Before Any Scoring)

* **Tokenizer boundary concatenation:** Format B `30/30` (`0` mismatches); Format A `9/9` (`0` mismatches).
* **Exact causal hook & tail-layer parity (`cut14`, `cut18`, `cut21`, `ml_14_20` on BOTH formats):** `noop_add = 0.0`, `noop_replace = 0.0`, `tail_vs_full_noop = 0.0`, `tail_vs_full_probe = 0.0`, `prefix = 0.0`, `before = 0.0`, `head = 0.0`, `zero_change > 0` (`64.125–226.0`).
* **Batch-shape baseline matching (`batch_size = 60`):** All registered molecular arms (`1,800 = 30 × 60`) share the exact tile shape `60` of the tiled `unpatched` and `mu_origin` references (`tile_row_spread = 0.0` everywhere). Notably, `bs = 1` vs. `bs = 60` BF16 discrepancy reached `0.0658` nats on Format A `unpatched` (`0.0319` on Format B) and `0.0170–0.0365` nats on `mu_origin` — confirming why Astra's pre-run P1-4 batch-shape tiling fix was essential for every molecular arm. *Oracle caveat:* the 3-row text-only oracle passes ran at batch size `3` against batch-60 references; any common BF16 batch-shape offset cancels algebraically from oracle paired assignment (`ass`), whereas oracle individual (`ind`) and `same_choice` scores carry an unmeasured batch-3 discrepancy.
* **Calibration geometry (`||mu_f3 - h_neutral||` vs. `r_f3`):** Format A `L14`: `15.92` vs. `2.79`; `L21`: `35.56` vs. `7.32`. Format B `L14`: `8.54` vs. `1.47`; `L21`: `25.95` vs. `4.47`.

### Pre-Registered Gate Verdicts (`2/9 PASS`, `7/9 FAIL`; Zero Test-Set Centering)

| Gate | Format, Site, Arm & Readout | Verdict | Ind [CI] | Ass [CI] | Same-Choice | Swap Ind / Ass | `2-3 / 2-4 / 3-4` Ind | Key Control Diffs / Failure Reason |
|---|---|---:|---:|---:|---:|---:|---|---|
| **`S3-topo`** | Format A `cut14` `topo_live__add` (`prior_cal`) | **PASS** | **61.83%** [59.83, 63.89] | **71.00%** [68.22, 73.78] | **54.3%** | 34.89 / 26.67% | 51.0 / 63.0 / 71.5% | All 13 checks PASS (`+26.94 pp` vs swap, `+14.08 pp` vs shuf, `+11.11 pp` vs desc, `+11.83 pp` vs replace) |
| **`S4-A`** | Format A `cut14` `topo_live__replace` (`mu_cal`) | **PASS** | **76.67%** [75.33, 78.00] | **83.22%** [81.11, 85.33] | **40.9%** | 22.39 / 12.89% | 50.8 / 88.5 / 90.7% | All 13 checks PASS (vs `50.00%` ind / `100.0%` same-choice under `prior_cal`) |
| **`S3-morgan`** | Format A `cut14` `morgan_live__add` (`prior_cal`) | **FAIL** | 57.06% [55.00, 59.11] | 62.00% [58.89, 65.11] | 57.9% | 41.89 / 34.89% | 53.5 / 56.8 / 60.8% | Beat swap (`+15.17 pp`), shuf (`+6.17 pp`), desc (`+6.33 pp`), yet CI LBs missed `>55%`, `>60%`, `>+5 pp` replace |
| **`S1`** | Format B `cut14` `topo_live__add` (`prior_cal`, 8 sets) | **FAIL** | 50.22% [49.69, 50.75] | 50.88% [49.75, 52.03] | 77.5% | 49.96 / 49.47% | 51.2 / 49.9 / 49.6% | Chance; `oracle_add_exact` (`prior_cal`, bs=3) `52.1% / 37.5%` |
| **`S2`** | Format B `cut14` `morgan_live__add` (`prior_cal`, 8 sets) | **FAIL** | 50.46% [49.90, 51.00] | 50.72% [49.60, 51.86] | 77.5% | 49.26 / 48.12% | 51.4 / 50.4 / 49.6% | Chance |
| **`S4-B`** | Format B `cut14` `topo_live__replace` (`mu_cal`, 8 sets) | **FAIL** | 48.57% [47.83, 49.30] | 47.35% [46.16, 48.54] | 61.0% | 51.30 / 52.47% | 47.2 / 50.2 / 48.3% | Below chance; `oracle_replace_exact` (`mu_cal`, bs=3) `47.9% / 37.5%` |
| **`S5-cut18`** | Format B `cut18` `topo_live__add` (`prior_cal`, Bonf.) | **FAIL** | 51.39% [50.70, 52.10] | 54.44% [53.03, 55.86] | 74.1% | 48.44 / 45.32% | 51.7 / 51.4 / 51.0% | Below threshold (`a3` reached `55.28% / 64.22%`, swap `44.17% / 35.89%`); `oracle_add_exact` `50.0% / 54.2%` |
| **`S5-cut21`** | Format B `cut21` `topo_live__add` (`prior_cal`, Bonf.) | **FAIL** | 51.76% [51.07, 52.42] | 54.47% [53.07, 55.89] | 76.5% | 48.16 / 45.36% | 51.8 / 54.3 / 49.2% | Below threshold (`b4` reached `62.22% / 68.00%`, swap `38.94% / 38.44%`; `oracle_add_unit` `α=4` reached `60.42% / 66.67%`) |
| **`S5-ml14_20`** | Format B `ml_14_20` `topo_live__add` (`prior_cal`, Bonf.) | **FAIL** | 50.90% [50.23, 51.56] | 52.74% [51.28, 54.16] | 77.8% | 48.95 / 47.64% | 50.4 / 51.0 / 51.3% | Below threshold; `oracle_add_exact` `45.8% / 41.7%` |

*Note:* Primary `cut14` gates report `95%` stratified whole-pair bootstrap CIs (`9,999` draws); secondary `S5` gates report Bonferroni-adjusted `98.33%` CIs (`α = 0.05 / 3`). Contrast-specific label swaps (`*_swap`) are contrast-conditioned reversal controls matching `M2D-L11`/`M2D-L13`.

### Exploratory Format A Depth & Multi-Layer Ladder (`prior_cal`, Unfamiliar Primary, Alt & Familiar)

*(Not part of pre-registered `Gate S5`, which was locked on Format B; reported transparently as exploratory diagnostics with `98.33%` Bonferroni CIs on `cut18`/`cut21`/`ml_14_20` and `95%` CIs on `cut14`.)*

| Site & Arm (`Format A`) | `unfamiliar_primary` Ind [CI] | `unfamiliar_primary` Ass [CI] | Same-Choice | `2-3 / 2-4 / 3-4` Ind | `unfamiliar_alt` Ind / Ass | `familiar_control` Ind / Ass |
|---|---:|---:|---:|---|---:|---:|
| `cut14` `morgan_live__replace` (`prior_cal`, `L13` operator continuity; `71.44%` vs `L13` `69.67%` paired) | 50.00% | 71.44% | 100.0% | 50.0 / 50.0 / 50.0% | 51.83 / 48.22% | 50.39 / 50.78% |
| `cut14` `morgan_live__replace` (`mu_cal`) | 63.78% | 71.44% | 58.9% | 52.8 / 67.0 / 71.5% | 49.44 / 48.22% | 51.22 / 50.78% |
| `cut14` `topo_live__add` (`S3-topo` PASS) | 61.83% [59.83, 63.89] | 71.00% [68.22, 73.78] | 54.3% | 51.0 / 63.0 / 71.5% | 44.72 / 41.22% | 57.44 / 60.67% |
| `cut14` `topo_static_full__add` (shared anchors) | 63.78% | 71.33% | 54.0% | 55.8 / 63.0 / 72.5% | 44.39 / 42.44% | 54.94 / 58.67% |
| `cut14` `topo_live__add_linear` (L8 RMS scaled) | 65.11% | 72.78% | 52.7% | 57.3 / 66.3 / 71.7% | 43.00 / 41.33% | 54.22 / 56.67% |
| `cut14` `topo_live__add_alpha2` (`α = 2.0`) | 71.94% | 80.78% | 39.7% | 49.0 / 79.0 / 87.8% | 39.22 / 34.78% | 59.44 / 64.44% |
| `cut18` `topo_live__add` | 69.39% [67.50, 71.22] | 73.22% [70.11, 76.33] | 49.0% | 62.2 / 50.8 / 95.2% | 52.89 / 57.78% | 58.28 / 64.56% |
| `cut18` `topo_live__add_swap` | 29.06% [27.22, 30.83] | 20.78% [17.67, 23.89] | 50.1% | 40.2 / 42.3 / 4.7% | 45.06 / 41.22% | 43.28 / 38.78% |
| **`cut21` `topo_live__add`** | **87.33%** [85.61, 89.00] | **96.67%** [95.22, 98.00] | **23.6%** | **91.0 / 75.3 / 95.7%** | 44.06 / 42.11% | **64.39 / 75.89%** |
| `cut21` `topo_static_full__add` (shared anchors) | 88.89% [87.22, 90.56] | 97.33% [96.00, 98.56] | 20.4% | 91.0 / 80.5 / 95.2% | 43.61 / 40.67% | 65.50 / 76.00% |
| `cut21` `topo_live__add_swap` | **10.50%** [8.89, 12.17] | **2.56%** [1.33, 3.89] | 18.8% | 5.7 / 19.7 / 6.2% | 55.17 / 55.11% | 36.17 / 25.78% |
| `cut21` `morgan_live__add` | 71.33% [69.17, 73.44] | 79.22% [75.89, 82.44] | 51.3% | 77.5 / 64.2 / 72.3% | 47.50 / 45.56% | 60.33 / 62.67% |
| `cut21` `morgan_live__add_swap` | 25.78% [23.61, 27.94] | 19.33% [16.33, 22.56] | 46.4% | 20.5 / 29.5 / 27.3% | 51.83 / 54.00% | 41.56 / 37.78% |
| `cut21` `desc_15d__add` | 50.44% [50.11, 50.83] | 50.72% [50.28, 51.22] | 99.1% | 50.0 / 50.0 / 51.3% | 49.28 / 49.28% | 50.00 / 49.83% |
| `cut21` `topo_live__add_shuffle_0 / 1` | 49.50 / 54.39% | 47.33 / 54.33% | 44.3 / 46.1% | — | 52.28 / 42.28% | 54.06 / 51.33% |
| `cut21` `oracle_add_exact` (0 molecules) | 100.00% | 100.00% | — | — | 33.33 / 0.00% | 100.00 / 100.00% |
| **`ml_14_20` `topo_live__add`** | **71.00%** [68.83, 73.22] | **78.44%** [75.33, 81.56] | 46.2% | 67.5 / 57.7 / 87.8% | **56.06 / 63.00%** | **63.17 / 70.11%** |
| `ml_14_20` `topo_live__add_swap` | 27.56% [25.44, 29.72] | 20.89% [17.89, 24.22] | 46.7% | 36.5 / 33.8 / 12.3% | 41.56 / 36.33% | 39.00 / 34.00% |

### Provenance & Deterministic Replay

* Independent re-execution of `analyze.py` reproduced `summary.json` byte-for-byte (`4163c454b0f6f39a019c211b4f6ea542a537f963fb60d47771161d641473f9d8`).
* `receipts.sha256` (`6b7dc1aad924b6f060202a546ba4d4111b8af908a7961de9522c89d22550ff12`) covers all 5 archived files (`summary.json`, `bundle_lock.json`, `bundle_manifest.json`, `raw/part_s_steer.npz`, `raw/run_meta.json`: `5/5 OK`). The raw `.npz` binary is excluded from Git by `.gitignore` and preserved alongside the tracked JSON receipts locally and in external offline archive storage.
* `raw/run_meta.json` explicitly stamps `bundle_lock.commit = 8152a2c0fa9843ebd9bb71e44ce316620afccd29`, `execution_commit = 262b994532e0fed95d89fef460afa34c824ed28a`, and `run_gpu_sha256 = 4142c8752d64eb933fb41dbe285e38533d5c34a7a0845b7be4d1f0f9a89a2655`.
* **Independent cold-start post-run audit (Astra):** Verified `5/5` SHA-256 receipts, `92/92` finite arrays (`7,026,630` values), `39/39` tokenizer boundaries, `0.0` hook/tail/tile parity, and independently recomputed all `111/111` registered checks and `25,429/25,429` numerical & Boolean entries directly from raw `.npz` arrays without running `analyze.py` (max abs discrepancy `7.89e-15`, confirming `2/9 PASS, 7/9 FAIL`). All audit reporting corrections (`P1-1` shared-prefix hypothesis framing & explicit oracle operator/dose ranges, `P1-2` batch-3 oracle caveat, `P2-1..3`) are incorporated above.
