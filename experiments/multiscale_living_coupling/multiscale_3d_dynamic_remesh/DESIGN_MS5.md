# Experiment MS-5 Success Blueprint: Lean-Guided 3D Living-Lattice Dynamic Remeshing, Goldilocks Plasticity, & Causal Cohomology Horizons (`DESIGN_MS5.md`)

**Series:** Pure-Physics Multiscale Living-Lattice Follow-Up to `MS-4` (`003d8729`) & `MS-4B` (`be957975`)
**Core Philosophy:** 100% pure physics, mathematics, and geometry — zero neural networks, zero backpropagation, zero trained weights; living coupled-oscillator lattice ($\dot{K}_e \neq 0$) everywhere across `L0`/`L1`/`L2` cells.
**Formal Motivation & Boundary:** Each gate below is analytically motivated by the independently approved `10`-theorem Lean 4 spine in [`../multiscale_3d_failure_success_proof/MultiscaleFailureSuccessHandoff.lean`](../multiscale_3d_failure_success_proof/MultiscaleFailureSuccessHandoff.lean) (`PROVEN (Lean 4)`, `0 sorry`, standard axioms only, independently audited `0 P0 / 0 P1 / 0 P2`). The formal theorems certify exact analytical mechanisms under their stated hypotheses (single-mode harmonic Verlet, explicit `L1`/`L0` predicates, 1D unwrapped slope crossing, two-phase differential inequalities, nearest-neighbor graph updates, and refined-block counting); full nonlinear 3D PDE rollouts, wrapped-phase octree eligibility, `L2 ↔ L1` hysteresis, empirical onset ordering, and `p → m(p)` scaling remain empirical hypotheses verified separately by preregistered experiments.

---

## 1. Failure-to-Success Design Matrix

Every historical failure, miss, or audit guardrail across `MS-4` and `MS-4B` is formalized analytically in Lean 4 and mapped to a concrete `MS-5` architectural and preregistration design:

| Prior Failure / Guardrail | Lean 4 Failure Mechanism (`PROVEN`) | Lean 4 Success Design Law (`PROVEN`) | Concrete `MS-5` Architectural & Gate Fix |
|---|---|---|---|
| **`MS-4B` Gate 1 Miss (`g1_ode3axis_6400102`):** Unnormalized `\|H(T)-H(0)\| = 3.69e-4 > 1e-4` despite exact `16.0002×` `O(dt²)` scaling | **Thm 1** (`verlet_unnormalized_energy_drift_obstruction`): Exact harmonic shadow-Hamiltonian invariance + arbitrarily large 1-step absolute drift for any fixed `(h, ω, ε)` | **Thm 2** (`verlet_relative_energy_bound_and_success_step_law`): Uniform all-time harmonic relative bound `h²ω²/(4 - h²ω²)` and sufficient step prescription `h²ω² ≤ 4ε/(1+ε)` | **Gate 1:** Replace unnormalized absolute ceiling with relative excitation-energy bound `\|H(T)-H(0)\| / E_exc(0) ≤ 1e-5` plus strict `O(dt²)` ratio `bal_dt1 / bal_dt4 ∈ [15.0, 17.0]`, RK2 ratio `∈ [0.20, 0.30]`, and `restart_diff == 0.0` |
| **`MS-4B` Audit `P2-2` Silence:** `1,712` calls to `_adapt_octree_3d` across `24` sealed sparse trajectories produced `0` mesh changes + exploratory probe discovery of `64×` `L2`-average aliasing blindness | **Thm 3** (`sparse_adaptation_silence_under_pinned_quiet_bulk`): Exact `canSplitL1`/`canMergeL0` predicate exclusion under pinned `L0` + quiet `L1`, plus independent per-bond elastic gradient ceiling | **Thm 4** (`dynamic_remeshing_activation_and_merge_energy_dissipation`): 1D unwrapped discrete-slope pigeonhole crossing + exact momentum conservation and variance KE dissipation on mean-velocity merge | **Gate 2:** Add initial fine-gradient `L0` refinement (`g_l1 ≥ 0.16`, **zero pinned blocks**), deferred 6-face symmetric `L2 → L1` face trigger (`\|wrap(th_nb - th_l2)\| ≥ 0.12`), AND face-aware `L1 → L2` merge hysteresis (`< 0.04` on all 6 super-cube faces so freshly split super-cubes do not immediately bounce back); verify live atomic transitions deterministically and test adaptive sparse against a matched **static-mesh control** |
| **`MS-4` Gate 4A Horizon Miss (`0.9427 < 0.95` at `T=8.8`) & `MS-4B` Gate 4A Fast-Plasticity Self-Pinning (`162×` slowdown)** | **Thm 5** (`clr_finite_horizon_impossibility_and_fast_plasticity_collapse`): Finite-horizon healing impossibility under bounded rate + `log I₀(K) ≤ K²/4` (from `Foundation.Bessel`) + double-rate stiffness collapse `≤ (K₀²/4) e^{-4ητ/r}` | **Thm 6** (`admissible_living_plasticity_goldilocks_window`): Sufficient (non-maximal) two-sided interval `(η_min, η_max)` guaranteeing BOTH survival `K(τ_u) > K_pin` AND recovery `K(T) > K_tgt` | **Gate 3:** Directly test the **inverted-U Goldilocks curve** on matched-seam `16³` `RampPG` walls at `T = 26.0` across 3 pre-registered plasticity speeds (`η_slow = 0.08` too slow, `η_gold = 0.65` Goldilocks peak, `η_fast = 3.40` self-pinned), verifying `k(η_gold) > k(η_slow)` AND `k(η_gold) > k(η_fast)` (`8W/0L` Holm-corrected) |
| **`MS-4B` Guardrails #7 & #9:** Local-force indistinguishability & return-path sensitivity (`HalfPeriodPG` vs `FlatWilson`) | **Thm 7** (`matched_local_gauge_discrete_lightcone_indistinguishability`): Exact radius-`D` shrinking-ball induction proving `(step A₁)^[m] s x₀ = (step A₂)^[m] s x₀` for all `m ≤ D` | **Thm 8** (`causal_return_distance_separates_cohomology_horizon`): Parametric `D`-layer pure gauge vs flat additive `H¹` Wilson (`2D < L`; exclude `δ₀ ∈ 2πℤ` for `U(1)` phase nontriviality) agrees identically on symmetric ring ball of radius `D - 1`, giving earliest *possible* influence bound `≥ D` steps | **Gate 4A:** Sweep `ReturnPG(D)` for `D ∈ {1, 2, 4, 6, 8}` vs `FlatWilson` (`D = ∞`) on `16³` (`η_K = 0.65, δ₀ ∈ [1.80, 1.86], T = 24.0`): verify exact sub-light-cone zero discrepancy (`≤ 1e-15` for `step < D`) AND test the empirical causal hypothesis of strictly ordered onset times `t_onset(1) < ... < t_onset(8)` and recovery `k(1) > ... > k(8) > k(FlatW)` *(Boundary Disclosure: `L = 16, D = 8` lies at the antipodal boundary `2D = L`, outside Theorem 8's strict `2D < L` premise; direct enumeration confirms the radius-7 ball still excludes the antipodal return site)* |
| **Gate 4B Rewiring Accounting Scope** | **Thm 9** (`nonlocal_rewiring_compression_lower_bound`): Exact active-DOF identity, strict monotonicity, and compression cap inversion in terms of refined `L0` block count `m` | **Thm 9 + Thm 10** (`foundation_clr_survival_wall_and_ms5_bridge`): Exact `activeDofFrac(N_B, m, b)` identity separated cleanly from empirical `p → m(p)` estimation | **Gate 4B:** Verify exact algebraic agreement between empirical `m(p)` refined-block count and `activeDofFrac(512, m(p), 4)` on `24/24` collision-free SHA-256 rewiring streams while separately reporting empirical `m(p)` monotonicity |

---

## 2. Pre-PIN Exploratory Feasibility Calibration (`PRELIMINARY / EXPLORATORY`)

All four `MS-5` success regimes were checked using historical `MS-4B` replays (`6300102`, `6400102`) alongside fresh non-sealed exploratory configurations (`6500100..6500400`, disjoint from both `MS-4B` and the proposed future `MS-5` `DEV`/`SEALED` ranges) running the locked `MS-4B` pure-physics kernel plus an exploratory deferred face-aware `L2 → L1` prototype:

1. **Gate 1 Relative Hamiltonian Calibration (`2` historical `MS-4B` replays `6300102`, `6400102` + `4` fresh exploratory seeds `6500100..6500103`):**
   - `E_exc(0) ∈ [129.4, 509.7]`, `dt/4 = 0.0025`: relative energy error `rel_dt4 ∈ [6.12e-9, 7.52e-8]` (and `1.465e-6` on `MS-4B`'s exact archived `6400102` parameter point — all strictly `<< 1e-5`), with exact `O(dt²)` ratio `bal_dt1 / bal_dt4 ∈ [15.9996, 16.0007]` and `rk2_ratio ∈ [0.24999, 0.25000]`.
2. **Gate 2 Reconciled Live Dynamic Remeshing Calibration vs. Matched Static-Mesh Control (`32³`, zero pinned blocks, `σ_x = 2.6, σ_yz = 4.4, A = 2.10, γ = 0.35, η_K = 1.0, T = 19.2`):**
   - Identical initial partition on both arms: `L0 = 53, L1 = 139, L2 = 5` (`10.79%` active DOF).
   - **Exploratory Deferred-Split Adaptive Arm (exact atomic ledger reconciled):**
     - `L0`: `53 (init) + 65 (L1→L0 splits) - 118 (L0→L1 merges) = 0 (final)` — **exact reconciliation (`0 == 0`)**.
     - `L2`: `5 (init) - 40 (L2→L1 splits) + 42 (L1→L2 merges) = 7 (final)` — **exact reconciliation (`7 == 7`)**, ending at `L0 = 0, L1 = 64, L2 = 7` (`0.217%` final DOF).
     - *Hysteresis Design Lesson Discovered by Exact Accounting:* The high exploratory `L2 ↔ L1` bounce count (`40` splits / `42` merges) occurred because `MS-4B`'s existing `L1 → L2` merge rule checks only interior super-cube variance (which is `0` immediately after a uniform `L2 → L1` split) without checking exterior super-cube face jumps. In the planned `MS-5` production solver, `L1 → L2` merging will additionally require all 6 exterior super-cube face jumps `< 0.04` (clean hysteresis against the `0.12` split threshold), and exact per-transition counters plus an upgraded deferred-mutation octahedral-symmetry unit test (`test_12`) will be implemented and verified prior to `MS-5` `PIN`.
   - **Matched Static Frozen-Mesh Control (identical initial partition, adaptation disabled):**
     - `RMS vs 32³ dense GT`: **Adaptive `0.008960` vs. Static `0.017598`** (`1.96×` accuracy gain for adaptive remeshing!).
     - `Final active DOF`: **Adaptive `0.217%` vs. Static `10.791%`** (`49.7×` lower terminal DOF!).
     - `Mean active DOF`: **Adaptive `10.500%` vs. Static `10.791%`** (slightly lower mean DOF *and* nearly `2×` higher accuracy!).
3. **Gate 3 Goldilocks Inverted-U Plasticity Calibration (`16³ RampPG, δ₀ = 1.90, T = 26.0`, exploratory seed `6500300`):**
   - `η = 0.08` (too slow): `k_min = 0.4727 → k(T=26) = 0.5620`
   - `η = 0.25`: `k_min = 0.4146 → k(T=26) = 0.6713`
   - **`η = 0.65` (Goldilocks peak):** `k_min = 0.2712 → k(T=26) = 0.7690`
   - `η = 1.20`: `k_min = 0.0806 → k(T=26) = 0.3069`
   - `η = 2.40`: `k_min = 0.0023 → k(T=26) = 0.0115`
   - `η = 3.40` (self-pinned): `k_min = 0.0001 → k(T=26) = 0.0011`
4. **Gate 4A Causal Light-Cone Onset Calibration (`16³`, `η_K = 0.65, δ₀ = 1.84, T = 24.0`, exploratory seed `6500400`):**
   - **Exact sub-light-cone zero discrepancy (`step < D`):** `0.00e+00` identically for `D ∈ {2, 4, 6, 8}` (`D = 8` verified at antipodal boundary `2D = L`).
   - **Empirical causal onset & terminal healing sweep:**
     - `D = 1`: `t_onset(1e-4) = 0.20`, `t_onset(1e-2) = 0.88`, `k(T=24) = 0.9329`
     - `D = 2`: `t_onset(1e-4) = 0.64`, `t_onset(1e-2) = 1.92`, `k(T=24) = 0.8771`
     - `D = 4`: `t_onset(1e-4) = 2.12`, `t_onset(1e-2) = 4.48`, `k(T=24) = 0.4926`
     - `D = 6`: `t_onset(1e-4) = 3.96`, `t_onset(1e-2) = 7.76`, `k(T=24) = 0.1009`
     - `D = 8` *(antipodal boundary)*: `t_onset(1e-4) = 5.72`, `t_onset(1e-2) = 10.52`, `k(T=24) = 0.0563`
     - `FlatWilson (D = ∞)`: `k(T=24) = 0.0054`

---

## 3. Proposed `MS-5` Preregistration Plan (Ready for Implementation)

- **Seed Partition (Strictly Disjoint from `MS-1..MS-4B` `<= 6,499,999` and exploratory probes `6,500,000..6,599,999`):**
  - `DEV`: `[6,600,000, 6,700,000)` (`28` worlds + `1` 10-theorem formal spot panel)
  - `SEALED`: `[6,700,000, 6,800,000)` (`31` unseen worlds + `1` 10-theorem formal spot panel)
- **Four Acceptance Gates (`19` checks total, `10` genuinely paired two-sided-null one-sided sign tests partitioned into `3` gate-level Holm-Bonferroni families of sizes `2, 4, 4`, requiring `8W/0L` and `p_holm <= 0.015625 < 0.05` on every test):**
  1. **Gate 1 (`5` checks):** 10-theorem formal spot panel (`<= 1e-12` algebraic/Bessel/light-cone/DOF residuals); damped Lyapunov monotonicity; `O(dt²)` energy balance (`bal_dt1 / bal_dt4 ∈ [15.0, 17.0]`, `bal_dt4 <= 1e-3`); **relative** Hamiltonian energy excursion `rel_ham_drift_dt4 <= 1e-5` across all Hamiltonian worlds; `rk2_ratio ∈ [0.20, 0.30]` & `restart_diff == 0.0`.
  2. **Gate 2 (`5` checks, `2` Holm tests against matched static-mesh control):** Unpinned 3D traveling wave packets across `8` `32³` worlds:
     - *Deterministic activity & ledger checks:* Exact per-transition ledger reconciliation (`L0_init + s10 - m01 == L0_final` and `L2_init - s21 + m12 == L2_final` on `100%` of worlds), live four-way activity (`s21 ≥ 1, s10 ≥ 20, m01 ≥ 40, m12 ≥ 2` with hysteresis preventing same-step `L2 ↔ L1` bounce), exact per-merge momentum conservation (`<= 1e-13`) and non-increasing merge kinetic energy (`ΔKE <= 1e-13`, strictly negative on inhomogeneous merges), `rms_th_err <= 0.025`, `mean_dof <= 0.20`, and `final_dof <= 0.02`.
     - *Defensible paired Holm family (`2` tests, `8W/0L`, `p_holm = 2 × 2⁻⁸ = 0.0078125 < 0.05`):* (1) `adaptive_beats_static_rms` (`rms_adaptive < rms_static` on the identical initial partition); (2) `adaptive_beats_static_final_dof` (`final_dof_adaptive < final_dof_static` on the identical initial partition). Both comparisons can win or lose in either direction under a symmetric null.
  3. **Gate 3 (`4` checks, `4` Holm tests, `8W/0L`, `p_holm = 0.015625`):** Matched-seam `16³` `RampPG` inverted-U plasticity test at `T = 26.0` (`δ₀ ∈ [1.86, 1.92]`) — `k_gold >= 0.72` (`k_gold_min >= 0.20`), `k_slow <= 0.62`, `k_fast <= 0.05`, `k_fault <= 0.005` (`4` paired Holm tests: `k_gold > k_slow`, `k_gold > k_fast`, `k_gold > k_frozen (0.50)`, `k_gold > k_fault`).
  4. **Gate 4 (`5` checks, `4` Holm tests, `8W/0L`, `p_holm = 0.015625`):** `4A` Causal light-cone sweep `D ∈ {1, 2, 4, 6, 8}` vs `FlatWilson` (`δ₀ ∈ [1.80, 1.86], η_K = 0.65, T = 24.0`): deterministic sub-light-cone zero discrepancy (`<= 1e-15` for `step < D`), empirical strict onset ordering `t_onset(1) < t_onset(2) < t_onset(4) < t_onset(6) < t_onset(8)` and recovery ordering `k(1) > k(2) > k(4) > k(6) > k(8) > k(FlatW)` (`4` paired Holm tests: `t_onset(4) > t_onset(1)`, `t_onset(8) > t_onset(4)`, `k(4) > k(8)`, `k(8) > k(FlatW)`); plus `4B` exact `activeDofFrac(512, m(p), 4)` accounting verification (`<= 1e-15` residual) on `24/24` collision-free SHA-256 rewiring streams.
- **Explicit Guardrails Built In Up Front:**
  - Every Lean 4 theorem is strictly scoped to its stated analytical hypotheses (never conflated with nonlinear 3D PDE rollouts).
  - `L = 16, D = 8` is explicitly flagged as an antipodal boundary point (`2D = L`) beyond Theorem 8's `2D < L` premise; causal onset ordering (`Gate 4A`) and `p → m(p)` scaling (`Gate 4B`) remain registered empirical hypotheses.
  - Full `PIN → ARCHIVE → DOCS` immutability, dual-mode `-B -O` / `-B` bit-exact replay, and cold-start independent audit required before any empirical tier promotion.
