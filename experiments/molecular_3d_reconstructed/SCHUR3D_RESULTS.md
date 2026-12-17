# M3D-17 Results — Spatial Specificity of Schur-Product 3D Fusion & Distance-Preserving Living Coherence Dynamics

**Evidence Tier:** `PRELIMINARY / EXPLORATORY` (mathematical companion theorems `PROVEN (Lean 4)` under stated premises; predictive cohort previously studied)  
**Date:** 17 December 2026  
**Preregistration Commit:** `3499e71daee0deb328be5e48db2e95069ccde7a1`  
**Locked Code Commit:** `85145440ad32fed31af705b195f2fb619ceb1c1b`  
**Independent Reviews:** Pre-run R1 PASS (`0 P0 · 0 P1`, `SCHUR3D_REVIEW_R1.md`), Post-run Audit PASS (`0 P0 · 0 P1`, `SCHUR3D_REVIEW_POST.md`), Reverse-Order `-B -O` Byte-Exact Replay PASS

---

## Story Emerging from the Data

We tested two clean, decisive questions on the locked 1,011-drug cohort before moving on to reciprocal molecule-to-language dynamics: first, whether the predictive lift seen from combining a molecule's full-range physical spectrum with its chemical-graph map truly comes from three-dimensional spatial geometry rather than distances traced along the flat bond diagram; and second, whether keeping distant atomic relationships intact allows an isolated living molecule to organize its internal connections in a way that beats simpler static, frozen, consensus, and rank-preserving controls.

All four preregistered composite tests returned honest nulls — yet the controls revealed a remarkably crisp physical picture:

1. **Full-spectrum fusion helps genuinely, but the complete block does not separate 3D shape from bond-path distances.** Matching each molecule to its true physical spectrum beat the mismatched placebo decisively across pharmacology and language retrieval. Yet measuring the exact same complete spectrum along the flat bond graph produced nearly identical overall language retrieval, and the modest 3D edge in drug-class recall did not clear significance.
2. **Isolating pure electron-density shape reveals a clean, task-split spatial clue (exploratory).** When we separated the electron-density shape channel from the partial-charge channel, true 3D density shape outperformed its matched bond-graph control across every single split draw on both overall and strict stem-free language retrieval, achieving the highest language retrieval of all thirty arms in the study — while reversing direction on drug-class prediction, where the bond-graph density channel slightly led. That split cannot rescue the preregistered gate retroactively, and it deserves its own fresh-cohort test.
3. **Preserving distant contacts completely cured the previous experiment's retrieval loss, but living reorganization tied its frozen-ordering control.** Switching to a distance-preserving coherence readout restored distant atomic weight share more than tenfold and lifted living molecular retrieval solidly above the 2D baseline, global-scaling control, and uniform-consensus control. However, keeping the living system's sharpened spread of interaction strengths while placing them back into the frozen system's original pair ordering produced the exact same overall retrieval hit count (with genuine disagreements on individual molecules cancelling out evenly). The long-range Yukawa probe also dramatically reduced distant-bond erosion without beating its frozen counterpart.

**Where this points next (Path 2):** Isolated, autonomous intra-molecular relaxation has now hit a clean empirical ceiling on this cohort — without an external environment or cross-modal coupling to give adaptation a direction, internal living dynamics sharpens existing structural contrasts without demonstrating a reliable advantage from reordering pairs. We therefore close autonomous intra-molecular readout tuning here and move cleanly to **Path 2**: testing **reciprocal, cross-modal living couplings** between molecular structure and language/pharmacological neighborhoods, carrying forward the locked 2D baseline, full-range spatial and bond-graph controls, and the decisive frozen-rank comparator.

---

## Technical Details & Receipts

### 1. Preregistered Composite Decisions (`m = 4` Holm–Bonferroni, `α = 0.05`)

All 469 intact structure groups, 4,000 common group-bootstrap resamples, and 10,000 common paired group sign-flip permutations verified byte-for-byte in Astra's independent post-run audit and reverse-order `-B -O` replay.

| Gate | Primary Arm | Endpoint | Mandatory Comparators | Min Δ (pp) | Min 95% CI Lower (pp) | Raw p | Holm-4 p | Verdict |
|---|---|---|---|---:|---:|---:|---:|---|
| **A1** | `schur_safe_3d` | 768-label Macro Recall | `live_2d`, `schur_safe_graph`, `schur_safe_sham` | +0.673 | -0.629 | 0.1571 | 0.6283 | **HONEST NULL** |
| **A2** | `schur_safe_3d` | Qwen2.5-1.5B L14 Top-10 | `live_2d`, `schur_safe_graph`, `schur_safe_sham` | -0.066 | -1.092 | 0.5715 | 1.0000 | **HONEST NULL** |
| **B1** | `schur_coh_live_3d` | 768-label Macro Recall | All 8 Gate B comparators | -0.667 | -1.677 | 0.8974 | 1.0000 | **HONEST NULL** |
| **B2** | `schur_coh_live_3d` | Qwen2.5-1.5B L14 Top-10 | All 8 Gate B comparators | +0.000 | -0.568 | 0.5479 | 1.0000 | **HONEST NULL** |

### 2. Full Arm Performance Table (`1,011` drugs · `5` multi-ring-scaffold- & cluster-disjoint folds × `3` draws)

| Arm | R128 (%) | R768 (%) | Qwen Top-10 (%) | Qwen Top-1 (%) | Qwen Swaps (%) | Strict Qwen Top-10 (%) | ZeroNN Top-10 (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `live_2d` (M2D-01/M3D-02 exact parity) | 12.90 | 24.26 | 31.26 | 7.39 | 75.42 | 23.90 | 21.56 |
| `fixed_2d` | 12.82 | 24.35 | 30.83 | 7.32 | 75.98 | 24.30 | 21.69 |
| `raw_2d` | 12.56 | 24.73 | 23.28 | 4.02 | 75.35 | 21.69 | 16.78 |
| `schur_safe_sham` (matched placebo) | 12.55 | 22.07 | 30.86 | 6.86 | 75.77 | 23.69 | 19.68 |
| `schur_safe_graph` (matched 2D graph) | 12.95 | 24.94 | 32.44 | 7.58 | 77.88 | 27.11 | 21.69 |
| **`schur_safe_3d` (Gate A Primary)** | **13.07** | **25.62** | **32.38** | **7.42** | **77.98** | **27.71** | **21.76** |
| `schur_legacy_graph` | 12.91 | 24.88 | 32.61 | 7.62 | 77.98 | 26.91 | 21.50 |
| `schur_legacy_3d` (M3D-16 exact parity) | 13.07 | 25.62 | 32.38 | 7.42 | 77.98 | 27.71 | 21.76 |
| `schur_linear_graph` | 12.87 | 24.70 | 32.11 | 7.55 | 78.06 | 25.50 | 21.79 |
| `schur_linear_3d` | 12.91 | 25.09 | 31.95 | 7.45 | 77.93 | 27.11 | 21.66 |
| `schur_d1_graph` (24D density-only graph) | 12.76 | **25.83** | 31.85 | 7.78 | 78.13 | 25.90 | 21.86 |
| `schur_d1_3d` (24D density-only 3D) | 13.01 | 24.77 | **33.60** | **8.01** | 76.79 | **28.92** | **22.26** |
| `schur_d2_graph` (25D charge-only graph) | 13.09 | 24.58 | 32.05 | 7.55 | 77.59 | 26.10 | 21.10 |
| `schur_d2_3d` (25D charge-only 3D) | 13.10 | 24.95 | 32.34 | 7.19 | 78.04 | 26.91 | 21.13 |
| `schur_coh_static_3d` (`G = I`) | 13.06 | 25.12 | 32.21 | 7.35 | 78.11 | 26.91 | 21.40 |
| `schur_coh_frozen_3d` (`dK/dt = 0`) | 13.25 | 25.29 | 32.44 | 7.55 | 77.85 | 27.11 | 21.69 |
| `schur_coh_gain_3d` (norm-matched) | 13.38 | 25.17 | 32.25 | 7.75 | 77.70 | 27.31 | 21.69 |
| `schur_coh_mean_3d` (consensus-matched) | 13.04 | 25.15 | 31.92 | 7.68 | 77.97 | 26.51 | 21.73 |
| `schur_coh_frozrank_3d` (frozen-rank) | 13.05 | 25.35 | 32.77 | 7.78 | 77.44 | 27.11 | 21.76 |
| `schur_coh_live_graph` (living 2D graph) | 12.63 | 24.91 | 32.11 | 7.68 | 78.04 | 26.71 | 21.07 |
| **`schur_coh_live_3d` (Gate B Primary)** | **13.19** | **24.95** | **32.77** | **7.72** | **77.83** | **27.91** | **21.79** |
| `schur_yukawa_frozen_3d` (probe) | 12.92 | 25.35 | 32.71 | 7.65 | 77.84 | 27.91 | 21.53 |
| `schur_yukawa_gain_3d` (probe) | 12.93 | 25.28 | 32.58 | 7.72 | 77.77 | 27.51 | 21.66 |
| `schur_yukawa_live_graph` (probe) | 12.69 | 24.85 | 31.98 | 7.48 | 78.25 | 26.10 | 20.97 |
| `schur_yukawa_live_3d` (probe) | 13.06 | 25.03 | 32.48 | 7.85 | 77.70 | 26.51 | 22.02 |
| `only_safe_graph` (32D block-only) | 6.17 | 11.43 | 9.20 | 1.58 | 56.15 | 5.42 | 8.67 |
| `only_safe_3d` (32D block-only) | 6.35 | 12.74 | 9.20 | 1.02 | 51.24 | 7.03 | 7.81 |
| `only_coh_frozen_3d` (32D block-only) | 6.38 | 12.84 | 9.79 | 1.42 | 51.57 | 6.83 | 7.95 |
| `only_coh_live_graph` (32D block-only) | 5.84 | 9.55 | 9.69 | 1.22 | 53.32 | 4.82 | 9.13 |
| `only_coh_live_3d` (32D block-only) | 5.78 | 12.24 | 10.22 | 1.45 | 51.74 | 7.23 | 8.41 |

### 3. Key Paired Contrasts (Unadjusted 1-Sided Sign-Flip p & Conditional 95% Group-Bootstrap CI)

| Contrast | Endpoint | Δ (pp) | 95% CI (pp) | Raw p | W / L / T |
|---|---|---:|---:|---:|---:|
| `schur_safe_3d − schur_safe_sham` | R768 | +3.55 | [+1.38, +5.51] | 0.0008 | 206 / 119 / 2708 |
| `schur_safe_3d − schur_safe_sham` | Qwen Top-10 | +1.52 | [+0.11, +3.06] | 0.0179 | 189 / 143 / 2701 |
| `schur_safe_3d − schur_safe_sham` | Strict Qwen | +4.02 | [+1.18, +7.06] | 0.0048 | 32 / 12 / 454 |
| `schur_safe_3d − schur_safe_graph` | R768 | +0.67 | [-0.63, +1.89] | 0.1571 | 111 / 91 / 2831 |
| `schur_safe_3d − schur_safe_graph` | Qwen Top-10 | -0.07 | [-1.09, +0.99] | 0.5715 | 98 / 100 / 2835 |
| `schur_safe_graph − live_2d` | Qwen Top-10 | +1.19 | [+0.03, +2.47] | 0.0299 | 156 / 120 / 2757 |
| `schur_safe_3d − schur_linear_3d` | R768 | +0.52 | [-0.11, +1.14] | 0.0438 | 35 / 16 / 2982 |
| `schur_safe_3d − schur_linear_3d` | Qwen Top-10 | +0.43 | [-0.20, +1.13] | 0.1110 | 45 / 32 / 2956 |
| `schur_d1_3d − schur_d1_graph` *(exploratory)* | Qwen Top-10 | **+1.75** | **[+0.30, +3.20]** | **0.0137** | 177 / 124 / 2732 |
| `schur_d1_3d − schur_d1_graph` *(exploratory)* | Strict Qwen | **+3.01** | **[+0.44, +5.79]** | **0.0192** | 27 / 12 / 459 |
| `schur_d1_3d − schur_d1_graph` *(exploratory)* | R768 | -1.06 | [-2.60, +0.38] | 0.9100 | 119 / 129 / 2785 |
| `schur_coh_live_3d − live_2d` | Qwen Top-10 | +1.52 | [+0.24, +2.96] | 0.0124 | 164 / 118 / 2751 |
| `schur_coh_live_3d − schur_coh_gain_3d` | Qwen Top-10 | +0.53 | [+0.12, +0.96] | 0.0093 | 47 / 31 / 2955 |
| `schur_coh_live_3d − schur_coh_mean_3d` | Qwen Top-10 | +0.86 | [+0.05, +1.69] | 0.0225 | 87 / 61 / 2885 |
| `schur_coh_live_3d − schur_coh_frozrank_3d` | Qwen Top-10 | **+0.00** | **[-0.57, +0.61]** | **0.5479** | **43 / 43 / 2947** |
| `schur_coh_live_3d − schur_coh_frozen_3d` | Qwen Top-10 | +0.33 | [-0.38, +1.09] | 0.2114 | 61 / 51 / 2921 |
| `schur_coh_live_3d − schur_safe_3d` | R768 | -0.67 | [-1.68, +0.39] | 0.8974 | 55 / 73 / 2905 |
| `schur_yukawa_live_3d − schur_yukawa_frozen_3d` | Qwen Top-10 | -0.23 | [-0.63, +0.16] | 0.9077 | 17 / 24 / 2992 |

### 4. Physics, Formal Verification & Provenance Receipts

- **Lean 4 Companion (`lean/SchurBridge.lean`):** Compiled with Lean `4.31.0-rc1` under `-DwarningAsError=true` (`0` warnings, `0 sorry`). All 4 headline theorems (`signed_log_positive_and_error`, `coherence_matrix_psd`, `centered_schur_feature_gram`, `consensus_decomposition_bound`) depend exclusively on `[propext, Classical.choice, Quot.sound]`.
- **Safe Signed-Log Fidelity:** `0` clipped bins across all 1,011 molecules (`max` Euclidean log deviation `1.165e-3`, median `5.56e-5`). Extreme graph bins preserved smoothly: row 795 (Prajmalium, raw `+2.045e-7`, `-15.40 -> -10.60`), row 917 (Buprenorphine, raw `-2.007e-4`, `-27.63 -> -13.66`).
- **Pilot Dynamics & Refinement:** `10/10` monotone free-capital trajectories for both Gaussian (`min Δℱ = +0.3713`, `max ΔK_48v96 = 4.95e-4`, `max ΔG_48v96 = 1.17e-4`) and Yukawa (`min Δℱ = +0.2799`, `max ΔK_48v96 = 5.20e-4`, `max ΔG_48v96 = 1.38e-4`).
- **Distance-Stratified Attenuation & Weight Share Restoration (matched denominators):**
  - Gaussian `K(T)/K(0) < 0.5` median across eligible molecules: `2.22%` covalent, `48.35%` `< 4 Å`, `81.65%` `4–6 Å`, `100.00%` `> 6 Å` (`99.88%` of individual pairs `> 6 Å`).
  - Yukawa `K(T)/K(0) < 0.5` median across eligible molecules: `0.00%` covalent, `0.00%` `< 4 Å`, `0.00%` `4–6 Å`, `27.86%` `> 6 Å`.
  - Long-range `> 6 Å` resonant weight share restoration: `2.72% -> 32.82%` across all 1,011 molecules (`2.75% -> 33.19%` across the 996 molecules with pairs `> 6 Å`).
  - Pair-covariance residual ratio (median): Gaussian `16.03%` density / `24.14%` charge; Yukawa `12.15%` density / `26.66%` charge.
- **Exact Historical & Byte-Exact Replay Receipts:**
  - M2D-01 / M3D-02 `live_2d` parity: exact across all 15 splits (`3,033/3,033` Qwen & ZeroNN Top-10, exact class votes).
  - M3D-16 `schur_uniform_3d` vs M3D-17 `schur_legacy_3d` parity: exact per-split and aggregate.
  - Reverse-order optimized replay (`python -B -O -m experiments.molecular_3d_reconstructed.schur3d_run --verify schur3d01 --reverse`): passed byte-for-byte in `235s` (`summary.json` SHA-256 `c772cf9b93da10dc1096c19aaa6b866419e612aa3e14675d53eb19cf4e69358c`).
  - Pre-run bundle SHA-256 (`lock.json`): `251714a0a597266340a11b9c2d3e57bf9ddeca965b9570616eb9a2ad7bc776de`.
  - Receipt manifest SHA-256 (`receipts.sha256`, 20/20 verified): `a9f8bbc2f5a72f53422ebf1c24a5e53762f9d658b60673405fbd90cd88afc8f7`.
  - Recording wall time: `335.7s` (`extract = 227.7s`, `splits = 97.0s`, peak RSS `1,125.8 MB`, 2 CPU workers, single-threaded BLAS, zero GPU).
