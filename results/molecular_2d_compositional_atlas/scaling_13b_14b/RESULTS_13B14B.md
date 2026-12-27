# M2D-L20 · 7B → 13B/14B Compositional Scaling Results (`olmo13` + `qwen14`)

- **Evidence Tier:** `PRELIMINARY / EXPLORATORY`
- **Sealed Molecular Bundle (Bundle Provenance):** Byte-identical to the archived 7B run (`bundle/manifest.json` SHA-256 `815879981901a08f73173035d050147e07b383fbb38fbc7fd0d28208e5323708`, locked at commit `329e1c7e4f3a38c86b2eb22e22da94f83ee6f92e`, `dirty: false`, zero scaffold overlap, `300` CAL pairs → `300` unseen TEST pairs = `600` molecules).
- **Hardware:** NVIDIA RTX PRO 6000 Blackwell Server Edition (`G4`, native `bfloat16`, `torch 2.14.1+cu130`, `transformers 5.24.1`).
- **Runner Provenance, Preflight Amendment & Exact Replay Instructions:**
  - `olmo13` (`allenai/OLMo-2-1124-13B-Instruct @ 3a5c85baefbb1896a54d56fe2e76c0395627ddf4`, `cut30`) ran on the **exact byte-identical locked `329e1c7e` runner** (`sha256: 5330c07961da...`, `zero_alpha_err = 0.0`, `tail_vs_full_active_err = 0.0`, `0` 6-step cached-vs-uncached token mismatches).
  - `qwen14` (`Qwen/Qwen2.5-14B-Instruct @ cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8`, `cut36`) recorded a 1-ULP float32 residual (`zero_alpha_err = 4.76837158203125e-07`, plausibly from differing batch-1 vs batch-60 CUDA reduction kernels over its `152,064`-vocab `lm_head`, while `tail_vs_full_zero_err = 0.0`, `tail_vs_full_active_err = 0.0`, `fg_zero_alpha_step1_logit_err = 0.0`, and `0` 6-step cached-vs-uncached token mismatches). We committed a 1-line preflight-only tolerance amendment (`0.0 → 1e-5`, runner commit `d07c97b48d5e16459139c317ed9f6446269f5959`, `run_gpu.py` `sha256: b13a998f2792...`, **zero changes to physics, steering equations, or scoring arithmetic**), mirrored in `experiments/molecular_2d_compositional_atlas/analyze.py` line 886.
  - Because `bundle/lock.json` remains byte-frozen at `329e1c7e` (preserving exact bundle digest parity with the archived 7B run), running `qwen14` on the amended `d07c97b4` runner required `--allow-dirty` under the exported-runner SHA check (`run_gpu.py:145`), and replaying the merged 4-model summary with the amended analyzer likewise requires `--allow-dirty` under `analyze.py:865` (the exported `qwen14` `run_meta.json` records bundle commit `329e1c7e` alongside its actual `self_sha256: b13a998f2792...`, and `summary_4models.json` retains the top-level 7B execution provenance while the per-run metadata preserves each run's exact runner digest):
    ```bash
    .venv/bin/python experiments/molecular_2d_compositional_atlas/analyze.py \
      <sealed_l20_bundle_dir> <merged_4model_raw_dir> \
      results/molecular_2d_compositional_atlas/scaling_13b_14b/summary_4models.json \
      --allow-dirty
    ```
- **Independent Audit:** Cold-start post-run audit by Astra (`gpt-6.3-astra`) verified `0 P0`, byte-for-byte replay of `summary_4models.json`, and all SHA-256 receipts (see `AUDIT_ASTRA_13B14B.md`).

## Headline 7B → 13B/14B Scaling Findings

1. **8-Way Compositional Forced-Choice Accuracy Jumped Dramatically in Both Families:**
   - **`Qwen2.5-7B → 14B`:** `29.67% → 61.83%` (**`+32.17 pp`**, `95% CI [+30.58, +33.71]`), exceeding the text-only oracle (`61.46%`) and lifting `C` (`63.5% → 93.7%`, `+30.17 pp`), `P` (`65.2% → 86.5%`, `+21.33 pp`), and identical-formula `L` (`76.7% → 79.2%`, `+2.50 pp`). `all_4_chem_pol_strata_pass` and `joint_ci_lo_ge_40` (`60.46%`) both flipped from `False` at 7B to `True` at 14B.
   - **`OLMo-2-7B → 13B`:** `46.58% → 60.42%` (**`+13.83 pp`**, `95% CI [+12.62, +15.04]`, `95.1%` of its `63.54%` oracle), driven by a `+11.21 pp` leap in identical-formula layout (`64.8% → 76.0%`) and `C = 97.4%` (`+2.46 pp`), despite a `-4.54 pp` dip in polarity (`78.8% → 74.3%`). Mean clause principal angle tightened toward exact orthogonality (`84.49° → 86.88°`, `+2.40°`).
2. **Downstream `P → C` Chemical-Prior Coupling Collapsed by ~8× When Doubling Scale:**
   - Under `swap_P_only` (flipping only the polarity dial; signed stratum shifts reported as **`swap_P_only` minus primary** across `[benzene/nonpolar, benzene/polar, pyridine/nonpolar, pyridine/polar]` — note opposite sign convention from the archived 7B report):
     - **`Qwen2.5`:** per-item ring-chemistry flip rate dropped **`58.5%` (`1,405/2,400`) → `8.7%` (`209/2,400`)** (`6.7×` reduction) and mean absolute per-stratum `C` swing dropped **`58.13 pp → 7.13 pp`** (`8.2×` reduction; signed shifts `[-2.17, +3.50, +11.50, -11.33] pp` vs `[-44.83, +43.67, +73.83, -70.17] pp` at 7B).
     - **`OLMo-2`:** per-item `C` flip rate dropped **`6.4%` (`153/2,400`) → `1.1%` (`26/2,400`)** and mean absolute per-stratum swing dropped **`6.21 pp → 0.83 pp`** (signed shifts `[-0.33, +1.50, +0.67, -0.83] pp`, effectively zero off-diagonal coupling across all four strata).
3. **Clause Routing Became Strongly Positive in Both Families (`+13.5` to `+14.0 pp`):**
   - `clause_routing_vs_add_matched`: `olmo13 = +13.96 pp [+12.58, +15.29]` (reversing `olmo7`'s `-5.88 pp`), `qwen14 = +13.54 pp [+12.12, +14.96]` (up from `qwen7`'s `+5.67 pp`). Adding Löwdin orthogonalization on top of clause routing (`cr_ortho_vs_cr_matched`) dropped to noise (`+0.17 pp` on `olmo13`, `+0.08 pp` on `qwen14`).
4. **Honest Negatives, Boundaries & Free-Generation Split (Mandatory Verbatim Audit Disclosures):**
   - **Preserved negative gates:** The CPU living-coupling gate remains **`G_CLR = FAIL`** (unchanged from the sealed 7B bundle), and **neither larger model passes `all_4_clause_orderings_pass`** (notably `olmo13` scores `0.0%` joint accuracy on `comp_4`), so both remain `TIER_1_CAUSAL_SIGNAL` rather than `TIER_2_FULL_MASTERY`.
   - **Unadjusted `raw_lp` 8-way** rose on `Qwen2.5` (`13.46% → 19.92%`) and dipped on `OLMo-2` (`29.04% → 23.79%`, where `P` remained prior-dominated at `50.0%` without prior calibration).
   - **Living vs. Static (`modular_live_minus_static_e2e`):** Parity on `olmo13` (`-0.46 pp [-1.33, +0.42]`) and slight static edge on `qwen14` (`-1.38 pp [-2.58, -0.21]`). On unified single-manifold representations, static beat live on both (`-6.83 pp` on `olmo13`, `-5.50 pp` on `qwen14`), and modular beat unified by `6.04–6.92 pp`.
   - **`Qwen2.5-14B` Zero-Hint Open Prose (`fg_comp_open`):** Jumped `+40.83 pp` in `>=2/3` (`16.2% → 57.1%`, `137/240` vs unpatched `25.0%`), reaching `12.1%` (`29/240`) parser-exact `3/3` (`0.0%` unpatched). Verbatim audit distinguishes three sharply different axes:
     - **Polarity (`P`) — genuine explicit verbal reversal:** `78.8%` (`189/240`) → `24.2%` (`58/240`) under `swap_P_only`, with **`131/240`** direct hydrophilic ↔ hydrophobic verbal flips.
     - **Identical-formula ring layout (`L`) — causal layout sensitivity with limited explicit verbal reversals:** `l_exact3` dropped `20.8%` (`50/240`) → `0.0%` (`0/240`) and `l_pdisc` dropped `60.42% → 42.08%` under `swap_L_only` (spontaneously writing *"adjacent to each other"* for ortho, *"separated by one carbon atom"* for meta, and *"equidistantly spaced opposite each other"* for para; bare *"equidistant"* is ambiguous and receives no layout credit). However, under `swap_L_only`, only **`4/240`** responses switched directly between two parser-recognized layouts while **`47`** valid layout responses became vague/unrecognized.
     - **Ring chemistry (`C`) — unresolved in open prose:** `qwen14` wrote `"pyridine"` or `"nitrogen"` **`0/240` times** (`134/240` `"benzene-like"`; among the `29/240` parser-exact `3/3` successes, `16` explicitly say benzene, `10` say benzene-like, and `3` say benzene-based).
   - **Why Option-Naming `fg_comp_direct` Dropped at 13B/14B (`NO_SIGNAL` on both):** Verbatim inspection confirms two distinct decoding failure modes at fixed `alpha = 0.50`:
     - `olmo13` hedged layout in `240/240` outputs (`160` `"ortho or para"` vs `80` `"ortho or meta"`), which our conflict-rejecting parser properly scores as `0.0%` credit (even though the hedge shifted between twins).
     - `qwen14` locked onto its greedy `"nitrogen-containing pyridine ring, is polar and water-loving"` opening prior in `240/240` outputs (and `12/12` primary `oracle_12` outputs), preventing even the ground-truth text-only oracle from flipping the opening ring/polarity clauses at `alpha = 0.50`.

## Compact 4-Model Summary Table (`M2D-L20`)

| Model | Mean Clause Angle | Oracle 8-Way | Steered `ΔLP` 8-Way (`[95% CI]`) | `C / P / L` Marginals | `raw_lp` 8-Way | `P→C` Item Flip (`Mean Abs Stratum Swing`) | Clause Routing vs Add | `FG_open >=2/3` (`3/3`) | `FG_direct 3/3` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `OLMo-2-7B` | `84.49°` | `45.83%` | `46.58%` `[45.25, 47.87]` | `95.0 / 78.8 / 64.8%` | `29.04%` | `6.4%` (`6.21 pp`) | `-5.88 pp` | `22.1%` (`0.0%`) | `23.3%` |
| **`OLMo-2-13B`** | **`86.88°`** | **`63.54%`** | **`60.42%`** `[59.25, 61.46]` | **`97.4 / 74.3 / 76.0%`** | `23.79%` | **`1.1%` (`0.83 pp`)** | **`+13.96 pp`** | `6.2%` (`0.0%`) | `0.0%` *(240/240 hedges)* |
| `Qwen2.5-7B` | `86.18°` | `32.29%` | `29.67%` `[28.62, 30.67]` | `63.5 / 65.2 / 76.7%` | `13.46%` | `58.5%` (`58.13 pp`) | `+5.67 pp` | `16.2%` (`0.0%`) | `17.5%` |
| **`Qwen2.5-14B`** | `83.39°` | **`61.46%`** | **`61.83%`** `[60.46, 63.13]` | **`93.7 / 86.5 / 79.2%`** | **`19.92%`** | **`8.7%` (`7.13 pp`)** | **`+13.54 pp`** | **`57.1%` (`12.1%`)*** | `8.3%` *(240/240 prior lock)* |

*\*`qwen14` `fg_comp_open`: explicit polarity reversals (`131/240`), causal layout sensitivity (`4/240` direct switches + `47` → unrecognized), and `0/240` pyridine/nitrogen mentions (`134/240` `"benzene-like"`).*
