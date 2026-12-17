# M3D-17 Post-Run Independent Audit (`schur3d01`, Astra)

**Auditor:** Astra (`gpt-6.3-astra`, `reasoningEffort: xhigh`, read-only independent audit)  
**Date:** 17 December 2026  
**Verdict:** **PASS for scientific integrity and archival readiness · HONEST NULL for A1, A2, B1, B2**  
**Evidence ceiling:** `PRELIMINARY / EXPLORATORY`

## Story Emerging from the Data

We tested whether a molecule’s spatial shape adds useful information beyond its bond diagram, and whether letting its internal connections adapt makes that information more predictive.

The results are mixed. Preserving distant relationships recovered the predictive performance lost in the previous experiment. However, the complete molecular description performed almost equally well using distances measured along the bond diagram. A more encouraging finding emerged when we isolated electron density. Spatial shape then helped retrieve molecular names, although the advantage reversed when predicting drug classes.

The living dynamics produced a genuinely different arrangement of interactions between atoms. Yet a control that retained the original ordering of those interactions and borrowed the living system’s distribution of strengths achieved exactly the same overall retrieval score. This leaves the predictive value of the new ordering unresolved.

The next experiment should investigate whether reciprocal interaction between molecular structure and its surrounding information gives adaptation a useful direction. The density-only result deserves a separate test on previously unseen molecules.

## Technical Details & Receipts

**M3D-17 independent post-run audit — PASS for result integrity.**  
**0 P0 · 0 P1 · All four preregistered decisions HONEST NULL.**  
**Evidence ceiling — PRELIMINARY / EXPLORATORY.**

Two reporting qualifications concern the distance-share denominator and the interpretation of the frozen-rank tie. Neither changes a preregistered decision.

### 1. Custody and reproducibility

| Check | Independent outcome |
|---|---|
| Receipt SHA-256 verification | PASS, 20/20 |
| Dependent bundle references | PASS, 19/19 |
| Locked study sources | PASS, 9/9 |
| Input manifests | PASS, 60 entries covering 57 distinct paths |
| Combined study paths | PASS, 66/66 clean and identical to locked Git blobs |
| Preregistration ancestry | PASS, protocol and input manifests unchanged |
| Independent summary reconstruction | PASS, 85,295 bytes identical |
| HTML regeneration in memory | PASS, 12,709 bytes identical |
| Nonfinite numerical entries | 0 |
| Split or structural leakage | 0 identified |

**Verified Git identities**
- Preregistration `3499e71daee0deb328be5e48db2e95069ccde7a1`
- Locked commit `85145440ad32fed31af705b195f2fb619ceb1c1b`
- Locked tree `42dcf5cc43315d385d251975a956736ae69da134`

**Verified SHA-256 receipts**

| Artifact | SHA-256 |
|---|---|
| Protocol | `9b67035964679b1179466c47cc9213481bcaf27bd8e19d50b20383d31829b9b8` |
| Study input manifest | `4f55f944679af19811238840d5a0aa5303fecad6d26f1b46213e432f90c88c0d` |
| Lean companion | `e1e8d1358f9546e0a22994b2232d7839eee5eaffd122fa8eddf35008e2e53031` |
| Pre-run bundle | `251714a0a597266340a11b9c2d3e57bf9ddeca965b9570616eb9a2ad7bc776de` |
| Cohort | `78ceefc0b2cf5fc830761da099c02b2631e33b883bbd0c18251c01955456583e` |
| Molecular features | `66544828e3f55d394eebfaedd994122d0db45c1b69d94f8907f2bf4e6f1928be` |
| Summary | `c772cf9b93da10dc1096c19aaa6b866419e612aa3e14675d53eb19cf4e69358c` |
| Resources | `fb929208807f5e7a99518801f9d87e821a34ea844343424e4879fe9b096acd14` |
| Receipt manifest | `a9f8bbc2f5a72f53422ebf1c24a5e53762f9d658b60673405fbd90cd88afc8f7` |
| Comparison HTML | `5a417f9d32426fbf005a9356cb92eb3969e2d715906c097d34c908dfa759bb69` |

The comparison HTML is outside the numerical receipt manifest. Its independent regeneration matched the archived bytes exactly.

The recorded environment matched the audit environment: Python `3.11.7`, NumPy `2.4.6`, SciPy `1.17.1`, RDKit `2025.09.1`, Darwin ARM64, single-threaded BLAS.

### 2. Independent reconstruction and historical parity

- Reconstructed `summary.json` byte-for-byte without calling production summary/stat functions: 60 aggregate class scores, 82 retrieval records, 205 paired contrasts across five endpoints, all 4,000-resample conditional bootstrap intervals, all 10,000-draw sign-flip p-values (additionally verified in exact integer arithmetic), all 4 Holm-4 composite decisions, all 41 strict-Qwen contrasts (`498` positive-weight draw outcomes each; 166 molecules across 123 groups and 24 classes; min bootstrap denominator `0.6445783132530121`), and all 24 molecular diagnostic records.
- Historical parity verified exact across all 15 splits: M2D-01 class votes (both pools), Qwen Top-10 (`3,033/3,033`), ZeroNN Top-10 (`3,033/3,033`), M3D-02 `live_2d`, M3D-16 `schur_uniform_3d` vs M3D-17 `schur_legacy_3d`, and archived geometry/nuisance arrays.
- Finite-horizon qualification: all 15 shared reference baths reached the 400-step budget without declaring convergence. Minimum Schur chart rank was `758` (`>= 256`).

### 3. Preregistered decisions

| Decision | Minimum Δ, pp | Minimum CI lower bound, pp | Raw p | Holm-4 p | Verdict |
|---|---:|---:|---:|---:|---|
| A1 · R768 | +0.673292 | -0.628591 | 0.157084 | 0.628337 | HONEST NULL |
| A2 · Q10 | -0.065941 | -1.091828 | 0.571543 | 1.000000 | HONEST NULL |
| B1 · R768 | -0.666701 | -1.677161 | 0.897410 | 1.000000 | HONEST NULL |
| B2 · Q10 | 0.000000 | -0.568016 | 0.547945 | 1.000000 | HONEST NULL |

### 4. Physics and numerical diagnostics

- All 1,011 molecules matched (`941,241` finite feature values, `9,099` finite nuisance values). Max raw-power discrepancy `2.22e-16`; max legacy D2 discrepancy `1.91e-14` (`< 1e-13`).
- Safe-transform clipping: `0` bins (historical graph retains 1 floored bin: row 917 Buprenorphine `-27.631021 -> -13.657381`, row 795 Prajmalium `-15.402918 -> -10.602480`). Max Euclidean log deviation `0.00116497847`.
- Pilot dynamics: 10/10 monotone free-capital trajectories for both Gaussian (`min_dF = +0.371272305`, `max_dK = 4.94543192e-4`, `max_dG = 1.16820466e-4`) and Yukawa (`min_dF = +0.279865712`, `max_dK = 5.19661134e-4`, `max_dG = 1.37547841e-4`).
- Distance-stratified attenuation (median across eligible molecules): Gaussian `2.22%` covalent, `48.35%` `< 4 Å`, `81.65%` `4-6 Å`, `100.00%` `> 6 Å` (`548,271 / 548,914 = 99.88286%` of individual distant pairs; complete attenuation in `789/996` eligible molecules); Yukawa `0.00%` covalent / `< 4 Å` / `4-6 Å`, `27.86%` `> 6 Å`.
- Long-range resonant weight restoration (`> 6 Å` share, matched denominators): `2.72% -> 32.82%` across all 1,011 molecules (`2.75% -> 33.19%` across 996 eligible molecules).
- Exact pair-covariance decomposition (median): Gaussian `16.03%` density / `24.14%` charge; Yukawa `12.15%` density / `26.66%` charge. Physics summary canonical SHA-256 `2ab39af94b9ba6a8b07e7f51403ca13cfc12836a22615694d963d25b0c5007be`; pilot checks SHA-256 `04d023a0c2ca0428ae854cf0237bd9e04bd219c835fd89de91d497166d321825`.

### 5. Mechanical audit notes

- **Gate A & D1/D2 split:** Full 49D `schur_safe_3d` beat `schur_safe_sham` (`+1.52 pp` Q10, `+3.55 pp` R768) but matched `schur_safe_graph` (`-0.07 pp` Q10, `+0.67 pp` R768). Density-only `schur_d1_3d` (`33.60%` Q10, `28.92%` strict Q10, `22.26%` Z10) outperformed `schur_d1_graph` across all 3 draws on Q10 (`+1.75 pp`, `p = 0.0137`) and strict Q10 (`+3.01 pp`, `p = 0.0192`), while reversing across all 3 draws on R768 (`-1.06 pp`, `24.77%` vs `25.83%`). Strictly exploratory; requires fresh-scaffold preregistered validation.
- **Gate B & frozen-rank tie:** `schur_coh_live_3d` (`32.77%` Q10, `994/3,033` hits) beat `live_2d` (`+1.52 pp`, `p = 0.0124`), `gain` (`+0.53 pp`, `p = 0.0093`), and `mean` (`+0.86 pp`, `p = 0.0225`), and tied `schur_coh_frozrank_3d` (`32.77%`, `994/3,033`, `43` live wins / `43` frozen-rank wins / `2,947` ties across `78` distinct molecules, with a median `98.03%` of off-diagonal weights differing by `> 1e-12`). This leaves adaptive pair reordering's predictive contribution unestablished while noting the control borrows the living weight distribution.

### 6. Path 2 recommendations

1. Close autonomous intra-molecular readout tuning on this cohort and preserve M3D-17 as a completed null.
2. Separate fresh-scaffold validation of `D1` spatial vs graph retrieval from reciprocal coupling tests.
3. Preserve matched graph, correspondence sham, uniform spatial, frozen, gain, mean, and frozen-rank controls in Path 2.
4. Isolate reciprocal feedback against matched one-way / feedback-disabled trajectories keeping held-out labels and native targets outside fitting dynamics.
5. Keep capital/work/redistribution measurements distinct from predictive capability, requiring superiority over frozen-rank reassignment before claiming functional value from adaptive reordering.
