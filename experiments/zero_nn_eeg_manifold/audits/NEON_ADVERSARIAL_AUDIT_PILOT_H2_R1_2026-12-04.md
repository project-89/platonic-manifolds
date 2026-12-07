# Cold Adversarial Referee Audit — Pilot H2 & Pilot H2b (Round 1)
Date: 2026-12-04
Auditor: Fresh Cold Adversarial Referee (`b83db078-9efa-4ca8-98c8-5260d2ee5a89`)
Status: **FAIL (P0)** — Superseded by `Pilot H2 v2` (subset-strict referencing + physical `Fpz` matched transfer + exact dual GCV + contiguous few-shot splits + within-run 2-way).

---

## Overall Verdict: **FAIL (P0)**

A **fatal spatial-referencing leak (CAR applied across all 64/128 channels *before* subsetting to `32ch/16ch/8ch/muse_4ch`)** contaminates the core sensor-downgrade curves of **H2-A**, **H2-C**, and **H2b**, AND creates a **covariance-rank mismatch (rank-4 vs singular rank-3)** in **H2-B** that breaks `zero_shot_raw` transfer. Every affected result must be rerun with subset-strict referencing (subset-only CAR and/or physical `Fpz`-reference) before any number from `results_pilot_h2_*.json` is cited.

---

## P0 Findings (Fatal / Leakage / Math Bugs)

### P0-1. Whole-Cap CAR Applied *Before* Channel Subsetting (Spatial Leakage Across Discarded Electrodes)
- **Locations:**
  - `run_pilot_h2_hd_eeg_to_muse_manifold.py`: L276 (`X = X - X.mean(axis=1, keepdims=True)` inside `preprocess_continuous_to_128hz`), called on full 64ch at L631, L636, L640 (H2-A) and full 128ch at L997 (H2-C), *before* slicing `ch_idx` at L312, L362, L1032–1033.
  - `run_pilot_h2b_broderick_n400_surprisal.py`: L94 calls `preprocess_continuous_to_128hz(raw, 512.0)` on full 128ch *before* slicing `ch_idx` at L135, L165.
- **Measured Forensic Impact:**
  1. **H2-A `muse_4ch` Imagined Fists vs Feet:** Buggy 64ch CAR `acc = 0.5783, AUC = 0.5974` -> Honest 4ch CAR **`acc = 0.5200, AUC = 0.5435`**, Honest `Fpz.` ref **`acc = 0.5200, AUC = 0.5480`**.
  2. **H2-A `muse_4ch` EO vs EC:** Buggy 64ch CAR `Band5-PT = 0.9250`, `BF-PT = 0.9217` -> Honest 4ch CAR `Band5-PT = 0.9067 (AUC 0.9682)`, `BF-PT = 0.8908`, Honest `Fpz.` ref `Band5-PT = 0.9200 (AUC 0.9752)`.
  3. **H2-B Live Muse 2 Transfer:** 64ch CAR (rank-4) vs Muse 4ch CAR (singular rank-3) pushed all 60 Muse `zero_shot_raw` scores negative (`acc = 0.5000`). Matching Muse's physical `Fpz` reference (`PhysioNet Fpz. ref -> Muse raw Fpz no-CAR`) boosts **true online single-window zero-shot Band5** from `0.5000` to **`acc = 0.8167, AUC = 0.8178`**.
  4. **H2-C Broderick `muse_4ch` & `8ch` Speech Tracking:** `muse_4ch` buggy `r = 0.04577 (z = 3.28, p = 0.001)` -> honest 4ch CAR `r = 0.03650 (z = 2.81, p = 0.005)`, honest `Fpz` (`C17`) ref `r = 0.03194 (z = 2.52, p = 0.009)`. `8ch` buggy `0.03757` -> honest `0.02944 (z = 2.36, p = 0.012)`.

---

## P1 Findings
- **P1-1:** Transductive batch centering (`X - X.mean(0)`) relies on exact 50/50 class balance and collapses under 83/17 streaming imbalance; separate training-side subject centering + threshold-free within-subject AUC + true single-window online zero-shot from offline balanced-batch centering.
- **P1-2:** Autocorrelated `rest_eo`/`rest_ec` windows (`r1 = 0.21-0.32`, `N_eff ~ 31-39`) and random few-shot split adjacency (`±2s` zero-phase filter overlap); switch to contiguous-block few-shot splits and strict Muse-only `sd_m`.
- **P1-3:** `H2-C` `seg_2way_acc = 0.545-0.562` is a cross-fold mean-shift artifact (`within-run = 0.5009`, `half-shifted null = 0.5377`); properly exposed as null by `circ_z = -0.66..-1.31`.
- **P1-4:** Non-uniform feature architectures across `C` (`C <= 16` vs `C > 16`; `C <= 8` Hankel switch) and hardcoded fallback penalty when `D > N`; fix with uniform architectures + exact dual GCV.
- **P1-5:** `[1.5, 44.0] Hz` filter clipped `1.0-1.5 Hz` delta before `[1.0, 12.0] Hz` N400 band; unimplemented docstring & unused `sub2`/`R04/R08` dead code.
- **P1-6:** Verified clean EDF+ reader, BioSemi-128 binary & coordinate mapping, zero neural-network imports, and zero local path leaks.
