# Experiment MS-4 Protocol: 3D Volumetric Multi-Level Living Wave Handoff, Equilibrium-Normalized Lens-Rim Cure, & 3D Seam Bridge

**Status:** Pre-registered specification (`MS-4`, `multiscale_3d_living_waves`, revised after Round 1 adversarial audit prior to PIN).
**Philosophy:** 100% pure physics, mathematics, and geometry — zero neural networks, zero backpropagation, zero trained weights; always a living coupled-oscillator lattice ($\dot{K}_e \neq 0$) under `CliffordMotherPrimitive` + unified alignment-coupled `CliffordCLR`.

---

## 1. Scientific Motivation & Hypotheses

Experiment **MS-4** lifts the 2D `MS-1` → `MS-2` → `MS-3` multiscale living-wave framework into full **3D volumetric wave fields** (`L0: 1³ = 1 ↔ L1: 4³ = 64 ↔ L2: 16³ = 4,096` living oscillators per super-cube, one-level face grading `|lvl_p - lvl_q| <= 1`, physical cell-width ratio `4:1` at `b = 4`), while directly closing `MS-3`'s single honest failure (`g3_lens_5200256`) and remaining referee guardrails and formally bridging to the `Infinite Drumhead` (`R-J17`–`R-J20`) and `Euler` (`R-P27`–`R-P28`) tracks:

1. **Formal 3D Spine (`PROVEN (Lean 4)`):** `Multiscale3DWaveHandoff.lean` (`10` kernel-checked theorems, `0 sorry`, `-DwarningAsError=true`, standard axioms `[propext, Classical.choice, Quot.sound]`, pinned to `Foundation >= 9e200297` with exact upstream file SHA-256 verification) proves:
   - Volumetric 3D face conductance & uniform plane-wave linear-ramp flux invariance (`G_face * (s_p + s_q)/2 = A * J`),
   - 3-level 3D octree mass conservation & `[1/b⁶, 1]` (`[1/4096, 1]` at `b = 4`) active-DOF compression,
   - Exact 3D two-stage `L2 → L1 → L0` momentum conservation & 3-term orthogonal kinetic-energy Pythagorean ladder (`T_L0 = T_L2 + ΔT_1 + ΔT_2`),
   - **Equilibrium-Normalized Coarse-Interface Bond Projection (`K_fine(e) = α_c · K_eq(e)`)** exact zero resting distortion vs. legacy scalar `k_int` squared error `p_A p_B (K_A - K_B)² > 0`, exact coupling-ratio scale invariance `(α_c K_A)/(α_c K_B) = K_A / K_B` (exact resting wave-speed ratio at `α_c = 1`, with small `O(|1 - α_c|)` nonlinear `log I_0` shift under strong bruising), and simultaneous two-sided CLR resting fixed point,
   - General weighted finite-graph 3D **mean-constrained KKT** Dirichlet-Kirchhoff variational Pythagorean identity (`graphKirchhoffResidual u* v = λ` constant Lagrange multiplier with zero-sum admissible perturbations `∑_{v ∈ I} u v = ∑_{v ∈ I} u* v`, matching the `65×65` mean-preserving 3D KKT lift in `physics.py`) and strict global optimality,
   - 3D cubic lattice dispersion ceiling `12 J` at `(π, π, π)` & critical damping hierarchy `4√J < 4√(2J) < 4√(3J)`,
   - 3D spherical inverse-square geometric focusing gain `(R/r_f)² > R/r_f`, Snell refraction, & Fresnel flux conservation,
   - 3D frustrated seam `CliffordCLR` tearing (`< 0` vs `= 0` frozen) vs. true zero-holonomy pure-gauge healing from pre-bruised bonds (`> 0` vs `= 0` frozen, plus `O(1/L²)` distributed-twist bound above `4/r`) & 3D cubic boundary-coordination deficit hierarchy (`3 < 4 < 5 < 6`),
   - Continuous-time 3D multi-level living inertial Lyapunov balance `L'(t) = γ ∑ m_c v_c² + η ∑ w_e g_clr² ≥ 0` & undamped Hamiltonian limit, and
   - Exact bridge to `Foundation` Module 92 `kirchhoffSeriesConductance` & Rung-0 Maxwell scale hierarchy.
2. **True Sparse 3D Real-Time Acceleration, Symmetric Persistent-State Accounting, & `O(dt²)` Coupled Integration:**
   - Both the dense fine GT solver (`_evolve_fine_gt_3d` + `_fine_step_3d`) and the sparse 3-level solver (`_evolve_sparse_3d` + `_sparse_step_3d` + `_sparse_adapt_3d`) use the **identical symmetric persistent-state accounting boundary** (persistent physics state arrays only; all step/adaptation scratch lives inside short-lived functions; zero caller dense arrays or schedule recordings exist inside free-running `_evolve_sparse_3d`; Gate 4 uses compact analytic `FaultSpec3D` instead of an `L³` gauge array). `test_03` verifies **`0`-byte discrepancy** across BOTH `SparseOctreeState3D` AND the entire live `_evolve_sparse_3d` stack frame (`inspect.currentframe().f_back.f_locals`), while `test_10` verifies true `O(dt²)` (`~0.25`) coupled convergence in `θ`, `v`, AND `K` under time-symmetric Strang Velocity-Verlet + midpoint-phase RK2 CLR.
   - Force-edge evaluation compression counts EVERY force evaluation (initial + per-step + post-topology-rebuild) on both solvers; standalone single-threaded interleaved `A-B-C / C-B-A` benchmark (`bench_wallclock.py`) measures total end-to-end wall-clock cost across `32³`, `64³`, and `128³` (`2,097,152` living oscillators).
   - **Terminal readout note:** `_reconstruct_fine_field_3d` expands active `L0-L0` AND `L0-L1` mixed-level living seam bonds explicitly, while coarse `L1-L1`/`L1-L2`/`L2-L2` cell interiors inherit `α_c · K_eq(e)` (or scalar `k_int` in the legacy ablation).

---

## 2. Seed Hygiene, Disjoint Splits & Holm Family Structure

- `DEV`: `6,100,000 .. 6,199,999` (`32` worlds = `3` Gate 1 + `9` Gate 2 + `12` Gate 3 + `8` Gate 4, plus `1` formal spot panel = `33` evaluations)
- `SEALED_CONFIRM`: `6,200,000 .. 6,299,999` (`47` worlds = `3` Gate 1 + `16` Gate 2 + `16` Gate 3 + `12` Gate 4, plus `1` formal spot panel = `48` total evaluations)
- Disjoint from `MS-1` (`3100xxx`/`3200xxx`), `MS-2` (`4100xxx`/`4200xxx`), `MS-3` (`5100xxx`/`5200xxx`), and all `R-J`/`R-X` tracks.
- **Four Pre-Registered Gate-Level Holm–Bonferroni Sign-Test Families** (`p_holm < 0.05` on BOTH `DEV` and `SEALED_CONFIRM`): Gate 2 (`m = 5`), Gate 3A (`m = 2`), Gate 3B (`m = 3`), Gate 4A (`m = 3`) — `13` exact one-sided paired sign tests total.

---

## 3. Pre-Registered 4-Gate Acceptance Criteria (36 Checks, 13 Holm Tests)

1. **Gate 1 (`10` checks) — Formal 3D Spot Panel & Autonomous 3D Mixed-Octree ODE:**
   - Machine-precision verification of Lean Theorems 1–8 (`<= 1e-10` / exact `0.0`),
   - Autonomous mixed-octree ODE (`w_e = A_face / d_c`, direct `log I_0(K_e)` coupling matching Lean Theorem 9 exactly; Gates 2–4 use the full nonlinear series-strand conductance `strand_conductance_3d`): monotone Lyapunov ascent (`min_dL_dt4 >= -1e-7`) on damped worlds, `O(dt²)` balance decay (`bal_err_dt4 <= 1e-3 < bal_err_dt1`), Hamiltonian drift `<= 1e-4`, RK2 refinement `in [0.15, 0.35]`, deterministic rerun `restore_diff == 0.0`.
2. **Gate 2 (`11` checks, `5` Holm tests) — Uniform `64³` (`262,144`) 3D Waves & `32³` 3D Damping Crossover:**
   - Primary free-running `kirchhoff_3lvl_kn` (`record_schedule=False`, symmetric with `kirchhoff_2lvl_kn`) vs. matched-schedule `kirchhoff_3lvl_fullv` and `rigid_3lvl` (schedule extracted in a separate deterministic pass):
     - `kn` beats `rigid` on radiated ripple energy `E_rad` (`>= 1.15×`, `p_holm < 0.05`) and `v_rms` (`>= 1.15×`, `p_holm < 0.05`),
     - **Compounding 3D Kinetic-Injection Paradox:** `kn` (`|dT_kin| <= 1e-12`) beats `fullv` (`dT_kin > 0.5`) on terminal `th_rms` (`p_holm < 0.05`),
   - Free-running multi-level compression: `kn` beats `coarse_l1` (`>= 2.0×`), hits `mean_active_dof <= 0.05`, symmetric zero-omission persistent-state `memory_compression_ratio >= 12.0×`, full force-edge evaluation compression `>= 20.0×`, and beats `kirchhoff_2lvl_kn` by `>= 1.35×` on both persistent-state memory and force-edge evaluations (`p_holm < 0.05`),
   - Controlled-split 3D inertial-to-overdamped endpoint crossover (`γ ∈ [0.02, 0.5, 2.5, 8.0, 20.0]` spanning `γ_crit_3d = 4√(3 J_eq) ≈ 15.23`): inertial endpoint `E_rad` ratio `>= 1.50×`, overdamped kinetic ripple collapse `>= 50×`, and strictly lower `E_rad` ratio at `γ = 20.0` than at `γ = 0.02`.
3. **Gate 3 (`10` checks, `2 + 3 = 5` Holm tests) — Heterogeneous `64³` Oblique 3D Slabs & 3D Spherical Ball Lenses:**
   - **3A (`8` Oblique 3D Slabs, `interface_x = 34`, `r_fast = 22.0 / r_slow = 7.5`):**
     - Direct 3D Snell refraction angle bends toward normal by `> 5.0°` on `100%` of worlds, matches analytic Snell within `<= 2.5°` mean error and dense `64³` GT within `<= 1.0°` mean error (closes `MS-3` Guardrail 5),
     - Directional reflected/transmitted energy separation: backward reflected flux (`px_refl < 0`) and forward transmitted flux (`px_trans > 0`) on sparse `kn`, with GT energy partition `refl_frac ∈ [0.08, 0.50]` and `trans_frac ∈ [0.50, 0.92]` (note: piecewise-constant coarse readout overestimates gradient energy in coarse reflected blocks, so quantitative Fresnel ratios are evaluated on fine GT while sparse verifies directional separation & refraction angle),
     - On matched schedule, `kn` beats `rigid` on `v_rms` (`>= 1.15×`, `p_holm < 0.05`), and weighted `65×65` mean-constrained KKT strictly lowers straddling-block 3D Dirichlet energy vs. unweighted harmonic lift (`p_holm < 0.05`), while reporting full-rollout 3D 4-transverse-face `th_rms` parity honestly in `exploratory_notes`.
   - **3B (`8` 3D Spherical Ball Lenses, `r_fast = 22.0 / r_slow = 12.5`, `n = 1.465`, `lens_cx = 29`, `R ∈ [8.8, 9.6]`):**
     - **Strictly Exterior 3D Volumetric Focal Focusing:** Peak energy density strictly OUTSIDE the back surface of the sphere (`x >= floor(cx + R) + 1` AND `(x-cx)²+(y-cy)²+(z-cz)² > R²`, 100% pure exterior fast-medium voxels) over the pre-registered exit window `steps = [204, 212, 220, 228, 236, 244]` beats the **global full-volume peak** of the matched-initial-noise uniform no-lens control by `>= 2.5×` on every world (`mean sparse >= 3.0×`, `mean GT >= 3.5×`), with sparse `eqnorm` tracking GT within `<= 25%`. *(Preserved R1 pre-audit negative: the earlier `r_slow = 10.5, n_steps = 156` setting produced only `0.268×` exterior gain because the slower pulse had not yet emerged from the sphere and had been evaluated inside `[cx + 0.3R, cx + 2.2R]`.)*
     - **`MS-3` Lens-Rim Cure (`eqnorm` vs `legacy_scalar`, matched schedule, symmetric surviving-patch bond averages):** On the identical 3D octree schedule (`forced_schedule`), equilibrium-normalized `K_fine = α_c · K_eq` beats legacy scalar `k_int` **unanimously (`losses == 0`, `p_holm < 0.05`)** by `>= 5.0×` on active-zone living bond RMS AND `>= 1.80×` on 3D wave RMS,
     - **Matched-Schedule Living-vs-Frozen Control (Closes `MS-3` Guardrail 2):** On the identical 3D octree schedule, living `eqnorm` beats frozen (`η_k = 0`) by `>= 1.50×` on active-zone bond RMS (`p_holm < 0.05`) and captures real living bond bruising (`mean >= 0.08` vs `<= 0.02` frozen), at `mean_active_dof <= 0.16` and `memory >= 4.0×`.
4. **Gate 4 (`5` checks, `3` Holm tests) — 3D Frustrated Seam Tearing vs. True Zero-Holonomy Pure-Gauge Healing & 3D Locality Horizon (`32³`):**
   - **4A (`8` 3D Frustrated Seam vs. Pure-Gauge Decoy worlds):** Both the interior 3D frustrated fault and the **true periodic zero-holonomy pure-gauge decoy** (`A_x = χ(x+1) - χ(x)` with periodic scalar potential `χ(x) = (decoy_twist/2) sin(2π x / L)`, holonomy `= 0`) start from **matched pre-bruised bonds (`K_0 = 0.50 K*`)** on `[fx, fy0:fy0+fs, fz0:fz0+fs]`. Living `CliffordCLR` dynamically **tears** the frustrated fault DOWN (`0.50 → <= 0.05 K*`) while dynamically **healing** the matched pure-gauge patch UP (`0.50 → >= 0.95 K*`, `p_holm < 0.05`), beating the blind frozen control (`η_k = 0`, stuck at `0.50 K*`, `p_holm < 0.05`, decoy healing `> +0.40 K*` above frozen). Sparse 3-level Kirchhoff (holding only compact scalar `FaultSpec3D`) zooms onto all blocks bordering the fault plane (`fault_l0_frac == 1.0`, `|sp - gt| <= 0.02`, `mean_active_dof <= 0.10`), and matched sparse Kirchhoff/Schur series drop (`schur_drop_sp`) beats matched sparse rigid averaging (`rigid_drop_sp`) by `>= 8.0×` (`p_holm < 0.05`).
   - **4B (`4` 3D Nonlocal Rewiring Locality Horizon worlds):** Full living `32³` rewired network evolving across `p_rewire ∈ [0, 0.05, 0.20, 0.50, 1.0]` under midpoint-phase Strang integration, measuring the implied 2-level (`L0`/`L1`) octree refinement trigger occupancy: monotonic rise from `<= 0.15` (local) to `>= 0.90` (expander, jump `>= 0.75`, zero silent compression failures).

---

## 4. Scope & Non-Claims

All empirical results apply strictly to the tested classical 3D coupled-oscillator wave dynamics (`CliffordMotherPrimitive` + unified `CliffordCLR`) on periodic 3D cubic lattices up to `128³ = 2,097,152` sites. Zero claims are made regarding neural networks, quantum gravity, integer factorization, cryptography, or the Riemann Hypothesis.
