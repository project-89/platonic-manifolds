# Pre-Registered Protocol — Experiment `R-J18` (`large_emergent_2d_sheet`)

## 1. Scientific Hypothesis & Direct Follow-Up to `R-J17`

Experiment `R-J17` established emergent 2D living-seam preservation up to `24 × 24` blocks (`576` sites) but left four open boundaries flagged in its independent post-run audit:
1. 1D hierarchical zoom advantage depended on *relative* rather than *absolute* conductance noise (`P2-1`), and the 2D hierarchical zoom had no noise test (`P2-2`) and used a series-parallel tree rather than a true 2D square lattice (`P2-7`).
2. Only Gate 2 exhibited emergent alignment (`K_0 = 0.4 K*`); Gates 3A/3B/4A assigned alignments directly (`P2-3`).
3. At `r_eff = 6.0`, `cos(π/4) = 0.7071 > 4/6 = 0.6667`, so plaquette flux did not deductively imply subcritical bond drift (`P2-2` in R1).
4. Large-sheet `O(1)` emergence was untested beyond `b = 24`, and the frozen control was blind by construction (`AUROC = 0.50`).

**Experiment `R-J18`** tests all four questions on larger coupled 2D square lattices (`dK/dt ≠ 0`, zero neural networks; the static gauge flux field `A` is specified in the problem geometry while **every bond coupling `K` evolves freely** from `K_0 = K*` on every frustrated fault with zero planted `c` values across Gates 2, 3, 4A, and 4B) at **`r_eff = 5.0`** (`c_crit = 4/5 = 0.8000 > cos(13/20) ≈ 0.7961 > cos(π/4) = √2/2 ≈ 0.7071`, `K* = 1.474270`):

- **Formal Spine (`PROVEN (Lean 4)`):** `LargeEmergent2DSheet.lean` (`10` declarations, `0 sorry`, standard axioms only, importing BOTH Foundation Module 92 and `MaxwellOrganogenesisAndScaleLaws`), proving:
  - `(1–2)` Supercritical bulk equilibrium at `r_eff = 5` and an unbroken deductive chain from ANY unwrapped frustrated plaquette (`|d_i| ≤ π`, `13/5 ≤ |circulation|`, strictly covering every simulated seam plaquette with `2 A_0 ≥ 2.96`) to **instantaneously negative `Foundation.CLR` drift** `clrDrift η 5 (cos d_i) K < 0` on at least one edge (sustained full-seam severing in coupled 2D evolution is measured numerically in Gates 2–4);
  - `(3–6)` Exact discrete gradient-gauge zero curl, 2D conformal scale invariance `K* < G_hom^(2D)(b) ≤ 2 K*`, exact 2D spanning-seam Schur-to-Rigid ratio `(b - 1) / (1 + (b - 2)(K_s/K*))` for `K_s ∈ (0, K*)` composed with Module 92's constant-`c` logarithmic-time decoupling bound, and 2D vs 1D fixed-absolute noise-unit equivalence;
  - `(7–10)` Continuum 2D slit-dipole quotient & monotonicity identity, scalar ranking-inversion lemma under hypotheses `G_d0 < G_hom` and `G_fT < G_dT`, planar mean-field identities `c = cosh(μ) = 1/(1-α)` plus exact non-asymptotic `0 < 1 - 1/cosh(u/L) ≤ u²/(2 L²)`, and direct joint Module 92 + `MaxwellOrganogenesisAndScaleLaws` bridge.

## 2. Pre-Registered Empirical Gates (`40` Scored Checks + `10` Logged Structural Invariants)

All 10 structural/algebraic identities (Theorems 3, 4, 6, 7, 8 algebraic checks, Gate 2 & Gate 3A frozen design controls where seam starts at `K*` and decoy starts pre-weakened, Gate 3A `curl(d χ) == 0`, Gate 3A tile-solve ratio `L² / queries`, and Gate 4B closed-form `α(L, u)` `O(1/L²)` bound) are verified and recorded separately in `structural_invariants`, strictly excluded from the **`40` empirical/numerical scored checks**:

- **Gate 1 (`7` numerical/solver checks):**
  1. `g1_thm1_r5_supercritical_and_pi_flux_gap`: `thm1_err <= 1e-12` (root-solver residual & gap).
  2. `g1_thm2_frustrated_plaquette_subcritical_drift`: `thm2_err <= 1e-12` and worst-edge drift `< 0` over 32 random `|circ| >= 13/5` plaquettes.
  3. `g1_thm5_2d_spanning_seam_sparse_lu_vs_formula`: sparse LU 2D conductance matches Theorem 5 formula to `<= 1e-10`.
  4. `g1_thm9_2d_weyl_cancellation_free_roundtrip`: cancellation-free `(α, μ)` roundtrip `<= 1e-12` across `L ∈ {16, 64, 128, 256}`.
  5. `g1_gauss_cf_matches_bessel_ive`: 14-stage Gauss continued fraction `R_U1` vs `scipy.special.ive` `<= 2e-15` across `[0, 3]` and fallback `[3.01, 8]`.
  6. `g1_2d_coupled_free_capital_monotone_and_balance`: full 2D coupled `(θ, K)` RK2 ascent (`L ∈ {12, 18, 24}`, `dt_prod = 0.0025`, `dt_qtr = 0.000625`): `dF_prod > 0`, `min_dF_prod > 0`, `bal_prod <= 2e-3`, `bal_qtr <= 2e-4`, `rk2_ratio ∈ [0.04, 0.12]` (structural `work_auto == 0.0` logged as non-scored metadata).
  7. `g1_split_step_matches_unsplit_rk2`: CFL-safe symmetric split-step Euler (`dt_K = 0.05`, `4` `θ` substeps, `h_th = 0.0125`) matches independent unsplit RK2 (`dt = 0.005`) on coupled `L = 24` seam to `<= 5e-3`.

- **Gate 2 (`13` empirical checks — Large Emergent Living 2D Sheets up to `256 × 256 = 65,536` Oscillators):**
  - Splits: `DEV`: `L ∈ {16, 32, 64}` (`n = 4`/band = `12` worlds); `CONFIRM`: `L ∈ {32, 64, 128, 256}` (`n = 6`/band = `24` unseen worlds, up to `65,536` sites and `130,816` live bonds). `T_log(L) = 42.0 + (1.8 / γ_ref) log(L / 4)`.
  - Seam: alternating `±A_0` (`A_0 ∈ [1.48, 1.57]`), **full healthy `K_0 = 1.0 K*`**. Decoy: uniform `+A_0`, **pre-weakened `K_0 ∈ [0.35, 0.45] K*`** (note: with pinned left/right phases, a uniform `+A_0` retains an `O(1/L)` elastic ramp, leaving a small residual drop `< 0.5%` at `L ≥ 32`).
  - Noise: `σ_0 = 0.05` across **`25` preregistered matched draws per world** using **independent** seed streams for fixed-absolute (`σ_abs = 0.05 K*`) vs fixed-relative (`σ_rel = 0.05 G_hom`) noise (single-draw AUROCs also logged).
  - Checks: `schur_rel_mean >= 0.90` at all `L`; `schur_rel_min >= 0.85` at `L_max`; `max(seam_K_ratio) <= 0.02`; `min(decoy_K_ratio) >= 0.90` & `max(decoy_rel) <= 0.02`; `rigid_rel_mean <= 2/L_max` and strictly decreasing with `L`; `fourier_rel_mean(L_max) <= 0.55 * fourier_rel_mean(L_min)` & `<= 0.06`; `gain_mean(L_max) >= 0.80 * (L_max - 1)` and strictly increasing with `L`; `auroc_abs_schur >= 0.98` & `auroc_rel_schur >= 0.98` at all `L`; `auroc_abs_schur - auroc_abs_rigid >= 0.15` & `auroc_abs_schur - auroc_abs_fourier >= 0.15` at `L_max`; all `4` empirical Holm paired sign tests (`Schur > Fourier`, `Schur(seam) > Schur(decoy)`, `Noisy-Abs-Sep(Schur > Rigid)`, `Noisy-Abs-Sep(Schur > Fourier)`) pass at `p_holm < 0.005`; and per-`L` noise-free `Living-Rigid` parity (`auroc_nf_rigid >= 0.95` at every `L`) explicitly verified and disclosed.

- **Gate 3 (`10` empirical checks — True 2D Square-Lattice Zoom `3A` + Global 2D DtN `3B`):**
  - **Gate 3A:** `DEV`: `L = 64, ell = 8, n = 8` (`26` tile solves); `CONFIRM`: `L = 128, ell = 16, n = 16` (`28` tile solves; note `queries` counts tile solves, while Level 1 inspects all 16 coarse tiles). Fault (`K_0 = 1.0 K*`, quadrant-aligned height `ell = B2`) and competing exact curl-free decoy (`A = d χ`, `K_0 ∈ [0.30, 0.40] K*`) sit in distinct random `4×4` tiles. Readout noise `σ_0 = 0.045` in BOTH fixed-absolute (`σ_abs = 0.045 K*`) and fixed-relative (`σ_rel = 0.045 G_hom`) units.
    - Checks (`8`): `max(fault_K_ratio) <= 0.02` & `min(decoy_K_ratio) >= 0.90`; noise-free `Living-Schur` & `Living-Rigid` `100%` parity disclosed; `abs_schur >= 0.90` & `l1_mc_abs_schur >= 0.95`; `rel_schur >= 0.90` & `l1_mc_rel_schur >= 0.95`; `abs_rigid <= 0.35` & `abs_fourier <= 0.35`; `rel_rigid <= 0.35` & `rel_fourier <= 0.35`; Holm paired sign tests `Schur > Rigid` & `Schur > Fourier` at `p_holm < 0.01` (`DEV < 0.05`) in BOTH fixed-absolute AND fixed-relative units.
  - **Gate 3B:** Global multi-slab 2D Schur/DtN Fiedler (`λ_1 > 0`) eigenvalue preservation (`M = 8` slabs, total-mass-conserving `L²` end-caps) on emergent `64×64` cylinders (`n = 8`; `DEV`: `32×32`, `n = 4`).
    - Checks (`2`): `err_schur_zoomed_mean <= 0.01` & `err_schur_coarse_mean <= 0.15`; **apples-to-apples coarse-only comparison** `err_rigid_mean / err_schur_coarse_mean >= 1000×` (matched 1-slab zoomed Rigid `err_rigid_zoomed_mean` is also computed and disclosed, showing parity once Rigid is given the exact same single-column zoom).

- **Gate 4 (`10` empirical checks — Conformal 2D Crack-Length Law `4A` + Nonlocal & Scrambled Cloak `4B`):**
  - **Gate 4A:** Open `128×128` sheets (`DEV`: `64×64`), `K_0 = 1.0 K*`, `ell ∈ {4, 8, 16, 32, 64}` (`n = 4`/band = `20`; `DEV`: `{4, 8, 16, 32}`, `n = 2`).
    - Checks (`5`): `max(slit_K_ratio) <= 0.03`; `gain(ell)` strictly increasing; `ΔG_Schur` log-log slope over `ell ≤ 32` (`DEV ≤ 16`) `>= 1.75` & Rigid slope `∈ [0.95, 1.05]`; dipole coefficient `gain/ell ∈ [0.65, 1.00]` at intermediate lengths `ell ∈ {16, 32}` (`DEV: {8, 16}`), consistent with continuum `π/4 = 0.7854`; `gain(ell_max) >= 30×` (`DEV >= 15×`).
  - **Gate 4B:** Emergent severed living cylinders (`L ∈ {32, 64, 128}`, `n = 3`/band; `DEV`: `{16, 32}`, `n = 2`) with bijective Weyl shortcuts `(3i+1, 5i+1) mod L²` via Jacobi-PCG (`rtol = 1e-11`, `u ∈ {0.5, 1, 2, 4, 6}`, `α = 0.99`), PLUS scrambled-coordinate cloak on Gate 3A's exact living bond multiset.
    - Checks (`5`): `rmse_scaled_all <= 0.035` & `rmse_scaled_interior <= 0.035`; `rmse_bare / rmse_scaled_interior >= 4.0`; `mean_drop_u60 <= 0.08` & `mean_drop_u05 >= 0.90`; non-vacuous `0 < min_drop_a99` & `mean_drop_a99 <= 0.01`; scrambled layout collapses max-tile Schur by `>= 30×` (`DEV >= 10×`), noisy hit `<= 0.25`, sign-test `p < 0.001` (`DEV < 0.01`).

## 3. Splits, Integrity & Explicit Scope Boundaries

- **Seed-disjoint splits:** `DEV` uses `100,000..199,999` (`40` unique seeds); `CONFIRM` uses unseen `600,000..699,999` (`81` unique seeds), with the initial `v1` seed range `500,000..599,999` permanently retired after `ARCHIVE-v1` (`1f5d1bdd`, `PASS 4/4 gates 40/40 checks`) exhibited a `8.89e-21` ARPACK unseeded-`v0` replay mismatch in Gate 3B `eigsh` (all `v1` receipts preserved intact in `results/geometry_of_number/large_emergent_2d_sheet_v1_unseeded_eigsh/`). Disjointness across all three pools is enforced via `ValueError` so checks remain active under `-B -O`.
- **Caveats & non-claims:** Static gauge flux `A` is specified in the lattice setup (so a direct fine-scale curl check of `A` would locate the fault at `t = 0`), while `K` evolves autonomously from uniform `K*`; Gate 3A cracks are aligned to quadrant height `B2`; `queries` counts tile solves rather than fine bonds read. No claim is made regarding faster integer factorization, factoring complexity, expander guarantees, or RH.
- **Clean-tree & non-overwrite seal:** `--confirm` refuses to run on a dirty tracked tree, dirty/untracked R-J18 paths, or an already-populated `results/geometry_of_number/large_emergent_2d_sheet/` directory; bit-exact deterministic replay is verified under both `-B -O` and `-B`.
