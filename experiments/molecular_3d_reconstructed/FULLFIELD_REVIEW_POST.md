# M3D-19 · Astra Independent Post-Run Scientific & Custody Audit

**Reviewer:** Astra (`codex` / `gpt-6.3-astra`, `reasoningEffort: xhigh`, cold-start read-only)  
**Preregistration Commit:** `4cb8f3afa4a06a0656a0fcc4165ccb6f75422c92`  
**Locked Implementation Commit:** `8e47bc254f6c01ac374415b842b4795bfbb78141`  
**Post-Run Audit Verdict:** **PASS — `0 P0 · 0 P1`** (Scientific verdict: **`0/4 HONEST NULL`**; no experimental rerun or code repair warranted; all draft interpretation refinements applied in `FULLFIELD_RESULTS.md`).

---

## 1. Independent Custody & Reproducibility Verification

- **Tracked custody:** `31/31` study & dependency files unchanged, `70/70` distinct inputs across `6/6` manifests verified, `83/83` combined tracked source and input paths clean (`git diff 8e47bc2..HEAD` empty across all M3D-19 paths; intervening commits `c1c5475`, `eb32061` during primary run and `f52f128` during reverse replay were confined to unrelated geometry-of-number work).
- **Receipts & byte-exact reconstruction:**
  - `49/49` sealed SHA-256 entries in `results/molecular_3d_reconstructed/fullfield01/receipts.sha256` verified (`manifest SHA-256`: `10706a22b86c822b92b73cc16dfd1a39d818154eaef259f63fc0fb1fe143b594`).
  - `45/45` split JSONs reference `pre_run_bundle_sha256 = b0ba1102020a31e56e304212aa45f67e83ead505119b0e7d08de54e1ce2d7b92`.
  - Independent in-memory reconstruction of `summary.json` (`298,685` bytes, `7ae2b0a8e4466ad87c329f73975f5df3a297febf004f7d66d26462210c2a20d3`, including all `320` paired contrasts, `8` interactions, `260` populated scoreboard cells, physics summaries, historical parity, and Holm-4 decisions) and `comparison.html` (`31,091` bytes, `c1392cc4ca0ed78bc13d5dacc0480e4ecd09d47363d08081e5bfeb2000210281`) matched **byte-for-byte** once restoring locked study revision `8e47bc254f6c01ac374415b842b4795bfbb78141`.
  - Independent fresh execution of `B1 f0d0` and `B2 f0d0`: both **byte-identical**; deterministic SMILES re-embedding: **24/24 exact**.
  - Lean 4 (`lean/FullFieldLattice.lean`): compiled cleanly with `-DwarningAsError=true`, `6/6` allowlisted declarations (`[propext, Classical.choice, Quot.sound]`, `0 sorry`, `0 admit`).

## 2. Independent Cohort Hygiene, Statistical & Physics Audit

- **Cohort hygiene:** `B1` (`n = 359`, `243` groups, `0` historical/B2 `ik14` overlap, `0` protonation fallbacks) and `B2` (`n = 1,148`, `813` groups, `321` strict-stem, `206` generic-scaffold+stem, `0` historical/B1 `ik14` overlap, `14` logged pre-outcome exclusions, `0` protonation fallbacks) reproduced exact split digests with `0/15` train/test group overlap across every cohort.
- **Preregistered Part-B Holm-4 decisions (all 17 components independently reproduced):**
  - **G1 (`B1 / available`, `full_centered_equilibrium`):** `min Δ = -7.068 pp`, `min CI_lo = -10.933 pp`, `p_raw = 0.99970`, `p_holm4 = 1.0000` — **HONEST NULL**.
  - **G2 (`B1 / available`, `full_coherence_live`):** `min Δ = -0.340 pp`, `min CI_lo = -1.184 pp`, `p_raw = 0.92651`, `p_holm4 = 1.0000` — **HONEST NULL**.
  - **G3 (`B2 / qwen`, `full_coherence_live`):** `min Δ = +1.510 pp`, `min CI_lo = -0.609 pp`, `p_raw = 0.08659`, `p_holm4 = 0.3464` — **HONEST NULL**.
  - **G4 (`B2 / qwen`, `sparse_d1_3d`):** `min Δ = -1.220 pp`, `min CI_lo = -2.361 pp`, `p_raw = 0.98780`, `p_holm4 = 1.0000` — **HONEST NULL**.
- **Historical parity:** `14/14` arms × `15` splits exact against archived M3D-17 and M3D-18 (`max aggregate err = 5.551e-17`).
- **Independent pilot physics integrator:** All three `f0d0` pilot midpoint capital increases agreed within `1.82e-12`; `15/15/15` certified (`0/0` bisections per cohort), `min x(T) ≥ 0.8330`, `live_vs_shadow_spearman = 0.99996–0.99997`.

## 3. Draft Interpretation Refinements Incorporated into `FULLFIELD_RESULTS.md`

Every interpretation, provenance, and presentation correction flagged by Astra in §§1–6 of the post-run audit has been applied directly in `FULLFIELD_RESULTS.md`:
1. Corrected intervening commit chronology (`c1c5475`, `eb32061` during primary run; `f52f128` during reverse replay).
2. Restored explicit B1/B2 provenance disclosures (`224` B1 IDs in earlier unlabeled inventory, `39` B1 rows sharing `27` historical scaffolds, `57` B1 rows sharing `37` B2 scaffolds, B2's prior participation in `I5E`, `206` generic-scaffold+stem count).
3. Added explicit conditional resampling and molecule-draw `W/L/T` qualification and narrowed `32v64` refinement scope strictly to `f0d0` live pilots (including `|ΔF|` values).
4. Replaced over-strong causal claims on top-25 noise filtering, kernel-ridge whitening, diagonal-zero truncation (`634–639` negative eigenvalues retained in an indefinite operator without truncation), live-vs-shadow exact rank shifts (`1,258/3,444` B2 Qwen rank diffs vs `15/3,444` Top-10 flips; `39/1,077` B1 flips), B2 ZeroNN CI crossing zero, B2 full spelling oversubtraction (`963/963` negative spelling-predictor cosines, mean `-0.6323`), and narrow scope of closure.
5. Completed the scoreboard with Part-A `static_kridge_b_*` and `spelling` rows, distinguished Part A `166`-query vs B2 `321`-query strict subsets, and labeled `comparison.html` a standalone zero-CDN static HTML/SVG report.
