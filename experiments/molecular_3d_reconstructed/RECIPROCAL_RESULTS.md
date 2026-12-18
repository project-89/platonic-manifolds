# M3D-18 Results — Reciprocal Cross-Modal Living Molecule↔Environment Coupled-Oscillator Lattice (Path 2)

**Evidence Tier:** `PRELIMINARY / EXPLORATORY` (formal companion theorems `PROVEN (Lean 4)` under stated premises; empirical cohort previously studied)  
**Date:** 17 December 2026  
**Preregistration Commit:** `e29f828a37bc0da7dad2191c1f0338d1628280d8`  
**Locked Code Commit:** `1df742151cdad05f71c036d6a4ceb3bb053d7db9`  
**Independent Reviews:** Pre-run R1 BLOCK → R2 PASS (`0 P0 · 0 P1`, `RECIPROCAL_REVIEW_R1.md`, `RECIPROCAL_REVIEW_R2.md`), Post-run Audit PASS (`0 P0 · 0 P1`, `RECIPROCAL_REVIEW_POST.md`), Reverse-Order `-B -O` Byte-Exact Replay PASS

---

## Story Emerging from the Data

We tested whether coupling a living molecular oscillator network reciprocally to a reference-only external environment (either a language embedding space or a pharmacological class space) would allow both systems to co-adapt and transfer useful geometry to brand-new, unseen molecules that enter at test time using chemistry alone.

The physics executed cleanly — every single trajectory satisfied our Lean-proven convexity-certified capital ascent check with zero bisections, zero eroded bonds, and tight step-refinement convergence. Yet **all four preregistered cross-modal decisions returned decisive honest nulls**, and the diagnostic controls exposed three remarkably clear physical lessons:

1. **Stronger environmental reorganization of the reference bath actually hurt chemistry-only insertion of unfamiliar molecules.** On the training references, the molecular sheet genuinely aligned toward the environment while compressing its effective dimensionality. Yet when an unseen test molecule arrived with only its chemical neighbors, trying to land inside that reshaped reference landscape worked worse than keeping the original autonomous chemical geometry — and even worse than coupling to a shuffled placebo environment that left more of the chemical geometry intact. Even within the same modality (adapting with language and testing on language, or adapting with pharmacology and testing on pharmacology), reciprocal adaptation underperformed the uncoupled baselines. Note that because the pharmacology placebo lost slightly more internal chemical capital than the aligned pharmacology run, chemical capital loss alone does not explain the deficit; the combination of stronger reference-specific alignment, lower effective dimensionality, and chemistry-only query insertion is the plausible mechanism.
2. **Feedback-dependent bond reordering added virtually nothing beyond shadow sharpening.** Replaying the living distribution of molecular bond strengths along an independently evolved frozen-trajectory shadow ordering reproduced almost every single prediction across all 3,033 test draws — tying identically on ZeroNN in both environments and differing by at most three hits across all other endpoints.
3. **Two sharp exploratory discoveries emerged outside the failed primary mechanism:**
   - **Autonomous living molecular bonds (`β = 0, dK/dt ≠ 0`)** on the 768-reference bath improved 768-label drug-class recall across all three draws relative to both its matched frozen-bond continuation and the historical baseline, though the gain was specific to that endpoint and did not carry over to language retrieval.
   - **Static full-kernel ridge versus unsupervised Coherence Capital revealed a clean task-dependent geometry split:** Keeping the full unsparsified chemical similarity matrix inside ordinary kernel ridge dramatically boosted drug-class recall and ZeroNN retrieval relative to the sparse top-25 graph, yet trailed the unsupervised Coherence Capital + rigid orthogonal rotation map on Qwen language Top-10 retrieval (even while achieving higher average cosine and pairwise swap accuracy — classic shrinkage toward cluster centers helping mean alignment while blunting sharp Top-10 neighborhood discrimination).

**Where this points next:** We close this two-sheet reciprocal coupling mechanism on the 1,011-drug cohort as required by our preregistered kill conditions without outcome-driven retuning. Three clean, falsifiable next steps follow naturally from the evidence: (1) audit exactly where predictive chemical signal is lost across graph construction (full similarity → top-25 sparsification → degree normalization → graph squaring); (2) test the exploratory autonomous living-bond class lift and M3D-17's pure electron-density spatial clue on fresh, previously unseen chemical scaffolds; and (3) before trying another cross-modal environmental coupling, explicitly test whether chemistry-only query insertion can even reconstruct reference environmental neighborhoods without distorting out-of-sample geometry.

---

## Technical Details & Receipts

### 1. Preregistered Cross-Modal Composite Decisions (`m = 4` Holm–Bonferroni, `α = 0.05`)

All 469 intact structure groups, 4,000 common group-bootstrap resamples (`seed=20261215`), and 10,000 common paired group sign flips (`seed=20261217`) independently verified byte-for-byte in Astra's post-run audit and reverse-order `-B -O` replay.

| Gate | Primary Arm | Adaptation Environment | Held-Out Endpoint | Primary Score | Strongest Comparator (of 31) | Min Δ [95% CI] (pp) | Raw p | Holm-4 p | Verdict |
|---|---|---|---|---:|---|---:|---:|---:|---|
| **A1** | `q_recip_live` | Reference Qwen L14 ONLY | R768 (`available`) | 24.78% | `static_kridge_full_g001` | -8.31 [-14.00, -3.04] | 0.9999 | 1.0000 | **HONEST NULL** |
| **A2** | `q_recip_live` | Reference Qwen L14 ONLY | ZeroNN Top-10 | 20.08% | `static_kridge_full_g01` | -4.48 [-7.28, -1.60] | 1.0000 | 1.0000 | **HONEST NULL** |
| **B1** | `p_recip_live` | Reference 27D ATC-2 ONLY | Qwen L14 Top-10 | 27.73% | `live_2d` | -3.53 [-4.77, -2.40] | 1.0000 | 1.0000 | **HONEST NULL** |
| **B2** | `p_recip_live` | Reference 27D ATC-2 ONLY | ZeroNN Top-10 | 20.15% | `static_kridge_full_g01` | -4.42 [-7.16, -1.69] | 1.0000 | 1.0000 | **HONEST NULL** |

### 2. Core Arm & Comparator Performance Table (`1,011` drugs · `5` multi-ring-scaffold- & cluster-disjoint folds × `3` draws)

*Qualification (P2-1):* All Environment-P `R128` (`fixed_labels`) entries reflect a **768-label environment / 128-label readout** and are excluded from supervision-matched 128-label claims.  
*Qualification (P2-3):* Unrestricted native retrieval widths are `1,536D` for Qwen2.5-1.5B L14 and `1,024D` for ZeroNN (common chart width `256D`).

| Arm | R128 (%) | R768 (%) | Qwen Top-10 (%) | Strict Qwen (%) | ZeroNN Top-10 (%) | Native Q10 / Z10 (%) |
|---|---:|---:|---:|---:|---:|---:|
| `live_2d` (M2D-01/M3D-02/M3D-17 exact parity) | 12.90 | 24.26 | 31.26 | 23.90 | 21.56 | — |
| `fixed_2d` (zero-time parity) | 12.82 | 24.35 | 30.83 | 24.30 | 21.69 | — |
| `autonomous_frozen_k` (`β=0, dK/dt=0`, `T=4`) | 12.82 | 24.35 | 30.86 | 24.30 | 21.66 | — |
| `autonomous` (`β=0, dK/dt≠0`, `T=4`) | 12.40 | **25.25** | 30.86 | 24.10 | 21.73 | — |
| **`q_recip_live` (Env Q Primary)** | 11.95 | 24.78 | 28.49 | 22.89 | 20.08 | — |
| `q_oneway_clamped` | 12.22 | 24.94 | 29.18 | 23.69 | 20.51 | — |
| `q_oneway_evolving` | 11.99 | 24.87 | 28.35 | 22.89 | 20.34 | — |
| `q_recip_frozen_k` (`dK/dt=0`) | 12.23 | 24.54 | 28.65 | 23.29 | 20.38 | — |
| `q_recip_gain_k` | 12.24 | 24.72 | 28.09 | 22.69 | 20.11 | — |
| `q_recip_rank0_k` | 12.09 | 24.39 | 28.52 | 22.49 | 20.21 | — |
| `q_recip_frozrank_k` (shadow rank, marked) | 11.88 | 24.65 | 28.42 | 22.89 | 20.08 | — |
| `q_recip_sham` (deranged Env Q) | 12.58 | 25.06 | 30.43 | 24.30 | 21.83 | — |
| **`p_recip_live` (Env P Primary)** | 11.30* | 24.38 | 27.73 | 21.69 | 20.15 | — |
| `p_oneway_clamped` / `p_oneway_evolving`† | 11.30* | 24.48 | 28.32 | 22.49 | 20.47 | — |
| `p_recip_frozen_k` (`dK/dt=0`) | 11.64* | 24.25 | 28.19 | 22.09 | 19.91 | — |
| `p_recip_gain_k` | 11.61* | 24.14 | 27.86 | 21.69 | 19.52 | — |
| `p_recip_rank0_k` | 11.53* | 24.50 | 28.39 | 21.89 | 19.85 | — |
| `p_recip_frozrank_k` (shadow rank, marked) | 11.28* | 24.35 | 27.70 | 21.69 | 20.15 | — |
| `p_recip_sham` (deranged Env P) | 12.94* | 24.15 | 30.83 | 25.70 | 21.20 | — |
| `static_nw` (S1) | 15.49 | 20.80 | 25.35 | 21.69 | 19.02 | 23.94 / 20.08 |
| `static_profile` (S2) | 11.33 | 20.37 | 29.90 | 24.50 | 19.78 | — |
| `static_ridge_g1` (S3) | 13.71 | 23.99 | 22.88 | 16.67 | 18.07 | 21.73 / 18.23 |
| `static_kridge_b_g01` (S4a sparse `K⁰K⁰ᵀ`) | 14.58 | 22.77 | 17.77 | 14.46 | 13.19 | 17.05 / 13.25 |
| `static_kridge_full_g001` (S4b full E7c) | 14.16 | **33.09** | 26.97 | 23.69 | 24.50 | 24.96 / 24.27 |
| `static_kridge_full_g01` (S4b full E7c) | 13.48 | 32.22 | 27.60 | 24.10 | **24.56** | 25.59 / 25.19 |
| `q_static_env_smooth` / `ridge_g01` (S5) | 12.29 / 14.89 | 19.53 / 25.28 | 26.64 / 20.01 | 22.09 / 14.86 | 18.79 / 16.12 | — / 18.86, 16.25 |
| `p_static_env_smooth` / `ridge_g01` (S5) | 13.44* / 16.29* | 21.28 / 25.41 | 27.46 / 21.56 | 22.49 / 16.87 | 19.91 / 16.39 | — / 19.85, 16.55 |
| `schur_live_2d_3d` (M3D-17 exact parity) | 13.07 | 25.62 | 32.38 | **27.71** | 21.76 | — |
| `schur_live_2d_graph` (M3D-17 exact parity) | 12.95 | 24.94 | **32.44** | 27.11 | 21.69 | — |
| `schur_q_recip_live_3d` / `graph` | 12.22 / 12.16 | 25.40 / 25.30 | 29.61 / 29.18 | 26.51 / 24.70 | 20.57 / 20.21 | — |
| `schur_p_recip_live_3d` / `graph` | 12.03* / 11.86* | 24.53 / 24.83 | 30.40 / 29.64 | 26.31 / 22.89 | 20.57 / 19.91 | — |

†Env P `oneway_clamped` and `oneway_evolving` are distinct physical controls whose one-hot class geometry remains stationary under its autonomous radial tangent field while environmental bonds evolve, producing identical observed predictions across all 15 splits.

### 3. Selected Causal, Mechanistic & Exploratory Contrasts

| Contrast | Endpoint | Δ (pp) | 95% CI (pp) | Raw 1-sided p | W / L / T |
|---|---|---:|---:|---:|---:|
| `q_recip_live − autonomous` | R768 (A1) | -0.47 | [-1.25, +0.25] | 0.8855 | 43 / 54 / 2936 |
| `q_recip_live − q_recip_sham` | ZeroNN (A2) | -1.75 | [-2.68, -0.88] | 0.9998 | 70 / 123 / 2840 |
| `p_recip_live − autonomous` | Qwen (B1) | -3.13 | [-4.29, -2.05] | 1.0000 | 76 / 171 / 2786 |
| `p_recip_live − p_recip_sham` | Qwen (B1) | -3.10 | [-4.31, -2.04] | 1.0000 | 90 / 184 / 2759 |
| `q_recip_live − live_2d` *(within-modality)* | Qwen | -2.77 | [-4.22, -1.45] | 1.0000 | 102 / 186 / 2745 |
| `p_recip_live − autonomous` *(within-modality)* | R768 | -0.87 | [-1.80, -0.05] | 0.9797 | 43 / 58 / 2932 |
| `q_recip_live − q_recip_frozrank_k` | ZeroNN / Qwen / R768 | +0.00 / +0.07 / +0.13 | — | 1.00 / 0.32 / 0.13 | 0/0 / 3/1 / 3/0 |
| `p_recip_live − p_recip_frozrank_k` | ZeroNN / Qwen / R768 | +0.00 / +0.03 / +0.03 | — | 1.00 / 0.50 / 0.37 | 0/0 / 1/0 / 2/1 |
| `autonomous − autonomous_frozen_k` *(exploratory)* | R768 | **+0.90** | **[+0.31, +1.62]** | **0.0016** | 37 / 14 / 2982 |
| `autonomous − live_2d` *(exploratory)* | R768 | **+0.99** | **[+0.26, +1.86]** | **0.0045** | 47 / 26 / 2960 |
| `static_kridge_full_g001 − live_2d` *(exploratory)* | R768 | +8.83 | [+3.56, +14.51] | 0.0001 | — |
| `schur_live_2d_3d − static_kridge_full_g01` *(exploratory)* | Qwen Top-10 | +4.78 | [+1.72, +8.22] | 0.0016 | — |

On Qwen L14, `static_kridge_full_g01` attained higher mean cosine (`0.2674` vs `0.1149` `live_2d` / `0.1235` `schur_live_2d_3d`) and higher balanced swaps (`80.91%` vs `75.42%` / `77.98%`) despite lower Top-10 retrieval (`27.60%` vs `31.26%` / `32.38%`).

### 4. Physics Diagnostics, Formal Proofs & Provenance Receipts

- **Lean 4 Companion (`lean/ReciprocalLattice.lean`):** Compiled cleanly under Lean `4.31.0-rc1 -DwarningAsError=true` (`0` warnings, `0 sorry`). All 5 headline theorems (`centered_cross_geometry`, `weighted_reciprocal_free_capital_ascent`, `certified_reciprocal_step_ascent`, `certified_reciprocal_step_ascent_tol`, `reciprocal_midpoint_equivariance_and_decoupling`) depend exclusively on `[propext, Classical.choice, Quot.sound]`.
- **Certification & Dynamics across 15 splits:** `330/330` environmental trajectories and `15/15` autonomous trajectories certified (`0` bisections, `0` nonfinite values, `0` bonds falling below half strength, min final bond ratio `0.601`, `min_rank_u = 256`, `max_zero_time_parity_err = 5.88e-15`, `min_full_e7c_eig = -3.90e-15`).
- **Median Reference Reorganization:** Molecular PR `120.74` → `112.74` (`autonomous`), `106.86` (`q_sham`), `82.77` (`q_recip_live`), `89.33` (`p_sham`), `65.20` (`p_recip_live`); median `ΔF_total` `+141.21` (Q) and `+247.64` (P); median live-vs-frozen insertion Gram diff `7.69%` (Q) / `8.10%` (P) vs live-vs-frozrank `0.36%` (Q) / `0.34%` (P). Pilot 32-vs-64 max errors: `dU ≤ 1.50e-5`, `dV ≤ 1.27e-4`, `dx ≤ 2.12e-4`, `dy ≤ 3.56e-4`.
- **Byte-Exact Replay & SHA-256 Receipts:**
  - Pre-run bundle (`lock.json`): `c6bb877eda2e74f45df1fa5f659b083777cdb16e7a53495a0ba2093764f0c3d0`
  - Summary (`summary.json`, `179,345` bytes): `d3958a044f72498fde0048e447ee9a0365ef0037f2307f693aa1e764edf8956e`
  - Reverse-order `-B -O` byte-exact replay (`--verify reciprocal01 --reverse`): **PASSED 15/15 splits** in `937.3s` with identical `summary.json` SHA-256.
  - Receipt manifest (`receipts.sha256`, `19/19` verified): `8ac600bfd0d55e44a46929f83268497ad8b8595e5dd45d394a1e764a98b1b39ee`
  - Recording resources: `959.8s` wall (`load = 6.8s`, `splits = 950.1s`, peak RSS `2,479.0 MB`, 2 CPU workers, single-threaded BLAS, zero GPU).
