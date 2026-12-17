# M3D-16 Post-Run Independent Audit (Astra, `gpt-6.3-astra`, `xhigh`)

## Story Emerging from the Data

We tested whether letting molecular connections adapt, and letting molecules reorganize their neighbors, would improve prediction. Neither mechanism passed its required comparisons. The molecular dynamics disproportionately weakened distant contacts, while the neighbor dynamics changed the ordering extensively without improving prediction reliably. The most promising next experiment is to preserve distant structural information and compare spatial geometry against an otherwise identical bond-path control.

## Technical Details & Receipts

**Audit verdict — PASS for result integrity. All four preregistered decisions are HONEST NULL.** No blocking scientific defects identified. Evidence remains **PRELIMINARY / EXPLORATORY**.

### 1. Custody and reproducibility

- **20/20** receipt SHA-256 digests verified. All **19** dependent artifacts reference the correct lock digest.
- Preregistration `11da5bc29da71fc05bcfe15ab62ff4ba1a6f7cee` is the direct parent of locked commit `fd2bb22ceec173b7c2b5daa815309b6a61eafe9c`. All 60 unique study source/input paths match the locked revision and are clean.
- Independently reconstructed `results/molecular_3d_reconstructed/living3d01/summary.json` **byte-for-byte**, including 62 class scores, 84 retrieval score records, 112 contrasts, and four interactions.
- Bundle SHA-256 `22ce3acbe3cd61b80d0b8b8db9eabc0d2f42ad3a47218929039cbc73759aee0d`.
- Summary SHA-256 `913705185ac30a009a3d19df515ae6bcb29cc74323333bd85a122af401b36272`.
- `comparison.html` reproduces identically from `summary.json`.
- All 15 splits match the archived cohort, ordered references, held-out groups, and eligible pairs. Exact `live_2d` parity against M2D-01/M3D-02. Independent reconstruction of `nl_frozen` versus `fixed_2d` yielded **0.0** discrepancy in query vectors, projected frames, and similarity matrices across every split.

### 2. Preregistered decisions

All 18 component deltas, conditional 95% bootstrap intervals, and one-sided sign-flip p-values matched exactly, including independent integer-arithmetic verification of every permutation count.

| Decision | Minimum Δ (pp) | Raw p | Holm-4 p | Verdict |
|---|---:|---:|---:|---|
| A1 | −0.390229 | 0.673433 | 1.000 | HONEST NULL |
| A2 | −1.450709 | 0.985401 | 1.000 | HONEST NULL |
| B1 | −0.431355 | 0.948905 | 1.000 | HONEST NULL |
| B2 | −0.659413 | 0.955204 | 1.000 | HONEST NULL |

### 3. Physics diagnostics

- **Scale 1:** All 1,011 molecules matched. Independent reconstruction of living, frozen, static, and topological features agreed within `6.22e−15`. All ten pilots exhibited monotone free-capital ascent (`min_dF = +0.371272`, `ΔK_48v96 = 4.94543e−4`, `ΔG_48v96 = 1.16820e−4`, `min_k_pos = 1.14583e−29`, zero clipping, zero nonfinite entries).
- **Track B1:** Independent nonlinear replay reproduced refinement checks exactly (`Δx = 1.53626e−4`, `Δq = 8.13273e−6`). Median nonlinear departure was `34.33%`. All `3,033` query-draw instances reordered neighbors.
- **Qualification:** All 45 reference baths reached the 400-step budget without declaring convergence; results characterize finite-horizon dynamics.

### 4. Mechanical interpretation

- **Distance-selective molecular attenuation:** Across the 1,011 drugs, the median fraction of supported connections falling below `0.5×` initial strength was `78.907%` overall — stratified by distance as **`2.22%`** for covalent bonds, **`48.35%`** for nonbonded contacts `< 4 Å`, **`81.65%`** at `4–6 Å`, and **`100.00%`** beyond `6 Å`. Median resonant weight share beyond `6 Å` fell from **`5.83%`** (frozen) to **`2.75%`** (live).
- **Extensive neighbor reordering:** Effective neighbor count declined in **`98.58%`** of queries, and the strongest neighbor changed in **`40.19%`**. Rank-matched sharpening exceeded `nl_live` by `+0.41 pp` R768, `+0.63 pp` Qwen Top-10, and `+0.66 pp` ZeroNN Top-10, while differing from `nl_frozen` by `−0.02 pp`, `+0.63 pp`, and `−0.07 pp` respectively (mixed evidence for sharpening alone).

### 5. Exploratory findings & caveats

| Contrast | Independently recomputed Δ | Conditional 95% interval |
|---|---:|---:|
| Uniform Schur vs live 2D, R768 | **+1.35 pp** (`+1.352640`) | `[−0.35, +3.00]` |
| Uniform Schur vs live 2D, Qwen Top-10 | **+1.12 pp** (`+1.121002`) | `[−0.19, +2.59]` |
| Uniform Schur vs live 2D, strict Qwen Top-10 (`n = 166`) | **+3.82 pp** (`+3.815261`) | `[+0.65, +7.16]` |
| Living Schur vs additive `16:7`, Qwen Top-10 | **+2.37 pp** (`+2.373887`) | `[+0.38, +4.41]` |

Caveats: `schur_uniform_3d` was outside the primary gates, no matched `schur_uniform_2d_graph` control was run in M3D-16, exploratory intervals are unadjusted, and the 1,011-drug cohort was previously studied.
