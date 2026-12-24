# M3D-27 (`joint3d01`) — Commit-1a Molecule-Blind Screen Protocol

- **Study ID:** `M3D-27 / joint3d01`
- **Stage:** Commit-1a Molecule-Blind Screen Lock (ZERO molecular cohorts loaded or seen!)
- **Epistemic Tier:** `HYPOTHESIS` (preregistered screen prior to Commit-2 molecular lock & execution)
- **Pinned Recipients:**
  - `qwen`: `Qwen/Qwen2.5-7B-Instruct` (`a09a35458c702b33eeacc393d103063234e8bc28`, primary cut layer `21`)
  - `olmo2`: `allenai/OLMo-2-1124-7B-Instruct` (`470b1fba1ae01581f270116362ee4aa1b97f4c84`, primary cut layer `24`)

## 1. Strictly Molecule-Blind Screen Scope

This Commit-1a screen runs **exclusively on calibration text states and synthetic coordinates** — ZERO real molecular structures, SMILES, or labels enter this script. Its sole purpose is to deterministically calibrate and freeze:

1. **Preflight Engine Parity & Runtime Benchmark:**
   - Exact zero-dose tail-layer vs unmodified full-forward parity (`max |lp_tail(u=0) - lp_base| < 1e-4`).
   - Exact KV-cached vs uncached free-generation token-ID parity on the production 2D simplex decoder (`0` mismatches).
   - Fixed-width `BATCH_SIZE = 60` tile homogeneity check (`0` tile mismatches across 60 identical rows).
   - Exact wall-clock timing per `60`-row cached-tail joint-8 FC batch so Commit-2 locks a verified runtime budget (`<= 19 min` target).

2. **Track A — 4-Axis Strictly Neutral Single-Axis Calibration, Subspace Geometry & Synthetic 8-Way Joint FC:**
   - Independently calibrate 4 single-axis post-header atlases (`pol`, `chem`, `ring3d`, `chiral3d`) with `tau = 10.0`, `gamma_max = 4.0`, post-header-only routing (`header weight = 0.0`).
   - All `pol` and `chem` generic continuation clauses are strictly polarity-neutral and ring-neutral (zero bias toward either pole; zero calibration keyword overlap with held-out paraphrase templates `fam_a` and `fam_b`, verified programmatically by `verify_joint3d_prompts()`).
   - Measure full subspace geometry **before** orthogonalization:
     - All 6 pairwise rank-1 mean-direction principal angles (`pol`, `chem`, `ring3d`, `chiral3d`).
     - Rank-3 local contrast subspace principal angles via calibration-only SVD (recording singular values and numerical rank).
     - Local per-token `|cos|` and Gram eigenvalues (`lambda_min(G)`) across actual unmodified held-out `fam_a` & `fam_b` token histories.
     - Matched isotropic random-direction reference distribution (`1,000` seeded draws in `R^D`).
   - Evaluate synthetic 8-way joint 2D+3D FC across **ALL 6 clause permutations × 2 zero-keyword lexical families (`fam_a`, `fam_b`)** (`12 × 8 = 96` synthetic evaluations per mode, chance = `12.5%`) for `unpatched`, `stack_add`, `stack_cr`, `stack_ortho`, and `stack_cr_ortho` at locked `alpha = 0.75`, plus `3×3` synthetic single-dial swap implementation sanity checks.

3. **Optional 3D Vector-Tare Free-Gen Feasibility Screen (Astra Sec. 3.5):**
   - Evaluates 27 fixed centers `t in {-0.5, 0.0, +0.5}^3` at `alpha = 0.85` on all 8 corners `{-1, +1}^3` under locked structured prompt `joint3d_fg_0` and strict 3-field parser `parse_joint3d_fg`.
   - Qualifies **if and only if** a center yields `8/8` unambiguous correct corners at `alpha = 0.85` AND `8/8` at BOTH `0.75` and `0.95` (minimum `||t||_2`, lexicographic tie-break). Otherwise records `UNAVAILABLE` cleanly.

4. **Track B — 2D Simplex Vector-Tare Screen (`equilateral` vs `affine` vs `affine_norm_matched`):**
   - Builds BOTH the exact equilateral Procrustes PCA map `F_m^eq = r_m B_m` AND the exact affine barycentric map `F_m^aff = (2/3) H_m^T Y` (satisfying `F_m^aff Y^T = H_m^T` identically) plus same-history displacement-norm-matched affine `F_m^aff_nm` on the identical neutral keys & post-header routing (`tau = 10.0`, `gamma_max = 4.0`).
   - Logs calibration triangle singular values `(s1, s2)`, condition number `s1 / s2`, and vertex norms `||h_ortho||, ||h_meta||, ||h_para||` per token.
   - Evaluates `gen_term_direct` (primary) and `gen_spatial_open` (prespecified exploratory boundary) on BOTH the `17×17` `[-2.0, +2.0]^2` grid AND the `17×17` `[-1.5, +1.5]^2` grid (preserving exact historical coordinates).
   - **Deterministic qualification rule (fixed `alpha = 0.75`):**
     - Restrict candidate centers to `||t||_inf <= 1.1875`.
     - If all 3 classes (`ortho`, `meta`, `para`) appear on the merged grid, rank candidate centers by `max(d_o, d_m, d_p) + 0.1 * (d_o + d_m + d_p)` where `d_c` is minimum Euclidean distance to observed grid points of class `c`.
     - Evaluate the top 8 candidate centers on the 3 exact canonical vertices `t + 0.75 * Y[c]` AND on all 4 coordinate perturbations `t ± 0.0625 * e_i + 0.75 * Y[c]` (15 synthetic generations per candidate).
     - A candidate **qualifies** iff it achieves `3/3` exact matches at the center AND `3/3` at ALL 4 coordinate perturbations (`15/15` total).
     - Select the qualifying center with smallest `||t||_2` (ties broken lexicographically by `(t_x, t_y)`).
     - If NO candidate qualifies, also record the prespecified best-hit fallback center (highest center+perturbation hit count among top 8, ties by smallest `||t||_2`, then lexicographic) strictly as an explicitly disclosed non-qualified comparator for J3!
     - Note for J2: OLMo-2 equilateral replication ALWAYS preserves the locked historical tare `(0.5625, -0.1875)` at `alpha = 0.75` regardless of the new screen!

## 2. Frozen Output Receipt

All verbatim transcripts, token IDs, triangle geometry metrics, 4-axis principal angles, synthetic 8-way FC scores, timing benchmarks, and deterministic tare selections are written to:
`results/molecular_3d_reconstructed/joint3d01/joint3d_screen_receipt.json`
whose SHA-256 will be sealed inside Commit-2's `joint3d_sources.json` prior to touching any molecular test data.
