# M3D-18 Post-Run Independent Audit (`reciprocal01`, Astra)

**Auditor:** Astra (`gpt-6.3-astra`, `reasoningEffort: xhigh`, read-only independent audit)  
**Date:** 17 December 2026  
**Verdict:** **PASS for scientific integrity and archival readiness (`0 P0 · 0 P1`) · 4/4 HONEST NULL (`A1, A2, B1, B2`)**  
**Evidence tier:** `PRELIMINARY / EXPLORATORY` (`PROVEN (Lean 4)` strictly for compiled formal theorems under stated premises)

## Story Emerging from the Data

We tested whether letting molecular structure and its environment reshape each other would help the system recognize unfamiliar molecules. The experiment worked physically, but the proposed transfer mechanism failed every primary test.

The most revealing result is that the environment genuinely reorganized the molecular landscape. Molecules became more strongly grouped around the relationships present in the reference environment. But an unfamiliar molecule still had to enter that reorganized landscape using chemical structure alone. The stronger environmental organization appears to have made that task harder. The shuffled controls retained more of the original chemical geometry and generally transferred better.

Another finding narrows the explanation further. Preserving the changing distribution of bond strengths while assigning them according to an independently evolved shadow ordering reproduced almost every prediction. The distinctive feedback from living bond reordering contributed remarkably little to the final decisions.

There is still a promising direction here. Allowing the molecular system to evolve on its own improved drug-class recognition. A separate static estimator also revealed substantial predictive information in chemical similarities that the sparse molecular graph discarded. Meanwhile, the existing living geometry remained particularly effective for language retrieval. These results suggest that the best representation depends on what we want to predict.

I recommend closing this reciprocal mechanism on the current cohort, preserving the autonomous finding for independent replication, and investigating how chemical information survives graph construction and insertion before attempting another environmental coupling.

## Technical Details & Receipts

**Post-run audit verdict — PASS · 0 P0 · 0 P1 · Scientific verdict — 4/4 HONEST NULL.**

### 1. Custody and provenance

| Check | Independent result |
|---|---|
| Preregistration ancestor (`e29f828a37bc0da7dad2191c1f0338d1628280d8`) | PASS |
| Locked commit (`1df742151cdad05f71c036d6a4ceb3bb053d7db9`) & tree (`6ffd73eb87d5b1c461cab7d31e4a1541867adc64`) | PASS |
| Locked sources | 9/9 exact |
| Input manifests | 67/67 entries, 61 distinct paths |
| Git object and working-copy identity | 70/70 scoped paths |
| Receipt hashes | 19/19 exact |
| Dependent bundle references | 18/18 exact |
| Independent summary reconstruction | **179,345 bytes, byte-identical** |
| HTML regeneration | **Byte-identical** (`7e272aace75b52c9b33b31f22c1f15ac7e44144065c4ebe4021f85699e67e9ff`) |
| Historical receipt manifests | M2D-01 36/36, M3D-02 20/20, M3D-17 20/20 |

Verified SHA-256 digests:
- `RECIPROCAL_PROTOCOL.md`: `f611dfa51c4b0417608d4b312e7e4d57114a89dce186a8a6a6c344c871acbd55`
- `lock.json`: `c6bb877eda2e74f45df1fa5f659b083777cdb16e7a53495a0ba2093764f0c3d0`
- `cohort.json`: `718e388531a26113425a5873b5842371a89a6f77e5988edb85d0f6a76b745672`
- `summary.json`: `d3958a044f72498fde0048e447ee9a0365ef0037f2307f693aa1e764edf8956e`
- `receipts.sha256`: `8ac600bfd0d55e44a46929f83268497ad8b8595e5dd45d394a1e764a98b1b39ee`

### 2. Independent reconstruction, parity & primary decisions

Reconstructed all 179,345 bytes of `summary.json` independently (58 classification arms, 59 retrieval arms, 176 retrieval blocks, 390 paired contrasts, 20 interactions, 124 mandatory primary comparisons, 498-row strict-Qwen counts, 4,000 bootstrap draws, 10,000 sign flips). Individual-row parity verified exact against M2D-01, M3D-02 (`live_2d`, `fixed_2d`), and M3D-17 (`schur_safe_3d`, `schur_safe_graph`).

| Gate | Reciprocal score | Strongest comparator | Δ [95% CI] (pp) | Raw p | Holm-4 p |
|---|---:|---|---:|---:|---:|
| A1 · Q → R768 | 24.78% | `static_kridge_full_g001` | -8.31 [-14.00, -3.04] | 0.999900 | 1.0000 |
| A2 · Q → ZeroNN | 20.08% | `static_kridge_full_g01` | -4.48 [-7.28, -1.60] | 1.000000 | 1.0000 |
| B1 · P → Qwen | 27.73% | `live_2d` | -3.53 [-4.77, -2.40] | 1.000000 | 1.0000 |
| B2 · P → ZeroNN | 20.15% | `static_kridge_full_g01` | -4.42 [-7.16, -1.69] | 1.000000 | 1.0000 |

### 3. Physics, certification & mechanistic audit

- **Certification:** 165/165 Env Q trajectories, 165/165 Env P trajectories, and 15/15 autonomous trajectories certified (`0` bisections, min lower bound `0.190217`, min final bond ratio `0.600994`, `0` bonds below half strength, `min_rank_u = 256`, `max_zero_time_parity_err = 5.88e-15`, `min_full_e7c_eig = -3.90e-15`). Independent dense-Gram pilot reconstruction matched refinement differences within `8.89e-16` and capital/work metrics within `1.15e-12`. **No physical kill condition triggered.**
- **Reference reorganization vs sham:** Median molecular PR dropped `120.74 -> 82.77` (Env Q, sham `106.86`) and `120.74 -> 65.20` (Env P, sham `89.33`), while centered normalized Gram alignment with the original reference environment increased `0.234 -> 0.500` (Q) and `0.310 -> 0.749` (P) vs `0.222` and `0.265` for shams. Qualification: `P sham` lost more chemical capital (`-19.20`) than `P recip_live` (`-17.25`) in every split, so chemical capital loss alone cannot explain the transfer deficit; stronger reference-only alignment + lower effective dimensionality colliding with chemistry-only insertion is the plausible mechanism.
- **Shadow frozen-rank near-identity:** Tie-averaged and marked shadow variants produced identical hit vectors on every audited endpoint; `recip_live` vs `recip_frozrank_k` differed on at most 3/3,033 hits (`ZeroNN`: exact `0/0/3033` tie in both Q and P; `Strict Qwen`: `0/0/498` in P, `1/1/496` in Q).
- **Exploratory secondary findings & qualifications:**
  - `autonomous` (`25.25%` R768) beat `autonomous_frozen_k` (`24.35%`) by `+0.900 pp` (`[+0.314, +1.624]`, `p = 0.0016`, `37/14/2982`, all 3 draws) and `live_2d` (`24.26%`) by `+0.985 pp` (`[+0.258, +1.860]`, `p = 0.0045`, `47/26/2960`), but was endpoint-specific (`R128 -0.43 pp`, `Qwen` `31/31` tie).
  - Keeping ridge settings distinct: `static_kridge_full_g001` reached `33.09%` R768 / `26.97%` Q10 / `24.50%` Z10; `static_kridge_full_g01` reached `32.22%` R768 / `27.60%` Q10 / `24.56%` Z10 (`25.59%` Qwen native `1,536D`, `25.19%` ZeroNN native `1,024D`). On Qwen, `static_kridge_full_g01` had higher mean cosine (`0.2674` vs `0.1149` `live_2d`) and swaps (`80.91%` vs `75.42%`) despite lower Top-10 (`27.60%` vs `31.26%` / `32.38%` `schur_3d`).
  - P2-1 preserved: all Env P R128 results reflect a 768-label environment / 128-label readout and are excluded from supervision-matched limited-label claims.
  - P clamped and evolving one-way controls produced identical predictions across all 15 splits because one-hot class geometry is stationary under its autonomous radial field while environmental bonds evolve.
