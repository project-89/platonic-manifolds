# Experiment MS-5 Pre-Registered Protocol (`PROTOCOL.md`)

**Title:** Lean-Guided 3D Living-Lattice Dynamic Octree Remeshing, Goldilocks Living-Plasticity Window, Relative-Energy Hamiltonian Control, & Causal Cohomology Light-Cone Horizons (`multiscale_3d_dynamic_remesh`)
**Series:** Pure-Physics Multiscale Living-Lattice Follow-Up to `MS-4` (`003d8729`) & `MS-4B` (`be957975`)
**Core Philosophy:** 100% pure physics, mathematics, and geometry — zero neural networks, zero backpropagation, zero trained weights; living coupled-oscillator lattice ($\dot{K}_e \neq 0$) everywhere across `L0`/`L1`/`L2` cells under unified alignment-coupled $U(1)$ `CliffordCLR`.

---

## 1. Scientific Questions & Direct Failure-to-Success Closures

Experiment `MS-5` directly tests the four empirical success regimes derived from our independently approved `10`-theorem Lean 4 failure-obstruction and success-design package (`multiscale_3d_failure_success_proof/MultiscaleFailureSuccessHandoff.lean`, `PROVEN (Lean 4)`, `0 sorry`, standard axioms only):

1. **Gate 1 — Formal 10-Theorem Spot Panel & Relative-Energy Hamiltonian Control (Closing `MS-4B` Gate 1 Miss):**
   - Motivated by Lean Theorems 1–2 (harmonic Velocity-Verlet shadow conservation & uniform relative bound `h²ω²/(4 - h²ω²)`), replaces `MS-4B`'s unnormalized absolute energy ceilings with the **maximum relative excitation-energy trajectory excursions** `rel_ham_drift_dt4 = max_{0 <= t <= T} |H(t) - H(0)| / E_exc(0) <= 1e-5` (on both unseen high-energy frozen-Hamiltonian mixed-octree worlds `r_eff = 12.0` and `r_eff = 16.0`) and `rel_bal_err_dt4 = bal_err_dt4 / E_exc(0) <= 1e-5` (across all 4 ODE worlds), alongside strict `O(dt²)` refinement (`bal_dt1 / bal_dt4 ∈ [15.0, 17.0]`), damped Lyapunov monotonicity (`min_dL_dt4 >= -1e-7`), coupled RK2 order (`0.20 <= rk2_ratio <= 0.30`), true mid-trajectory checkpoint-restart (`restart_diff == 0.0`), and explicit machine-precision spot witnesses covering all `10` Lean 4 theorems (including Theorem 3 pinned/quiet silence & energy ceiling, Theorem 4 slope crossing & merge variance identity, Theorem 5 horizon impossibility, Bessel margin & collapse, Theorem 6 two-phase survival + recovery, Theorem 7 shrinking-ball evolution, Theorem 8 ring-ball agreement & Wilson loops, Theorem 9 DOF identity & monotonicity, and Theorem 10 CLR survival wall, sub-critical tearing, super-critical equilibrium, & Kirchhoff bridge).
2. **Gate 2 — Live Four-Way Dynamic Octree Remeshing (`L2 → L1 → L0 → L1 → L2`) vs. Matched Static-Mesh Control (Closing `MS-4B` Audit `P2-2` Silence):**
   - Motivated by Lean Theorems 3–4 (pinned quiet-bulk adaptation silence, discrete slope crossing, and exact merge momentum/variance-KE laws), removes all mesh pinning (`pinned_l1 ≡ False`), adds symmetric fine-gradient initialization (`g_l1 >= 0.16`), implements deferred 6-face symmetric face-aware `L2 → L1` splitting (`>= 0.12`), AND adds symmetric 6-face `L1 → L2` merge hysteresis (`<= 0.04` on exterior super-cube faces) to prevent same-step `L2 ↔ L1` bounce.
   - Launches unpinned localized traveling 3D living wave packets across super-cube seams on `32³` (`8` worlds per split, `r = 6.5, γ = 0.35, η_K = 1.0, T = 19.2`), comparing **Dynamic Adaptive Remeshing** against a **Matched Static-Mesh Control** (identical initial `L0/L1/L2` partition, identical living CLR & integrator, adaptation disabled) and `32³` dense GT:
     - Deterministic ledger & physics invariants: exact atomic reconciliation (`L0_init + splits_l1_l0 - merges_l0_l1 == L0_final` and `L2_init - splits_l2_l1 + merges_l1_l2 == L2_final`), live four-way activity (`splits_l2_l1 >= 1, splits_l1_l0 >= 20, merges_l0_l1 >= 40, merges_l1_l2 >= 2`), exact per-merge momentum conservation (`<= 1e-13`) & variance-KE dissipation identity (`<= 1e-13`, `max ΔKE <= 1e-13`), `rms_th_err <= 0.020`, `mean_dof <= 0.20`, and `final_dof <= 0.02`.
     - Directional paired Holm family (`2` one-sided sign tests against a symmetric null over the matched static-mesh control, where either arm can win): `g2_adaptive_beats_static_rms` and `g2_adaptive_beats_static_final_dof`.
3. **Gate 3 — Inverted-U Goldilocks Living-Plasticity Window on Matched-Seam `16³` `RampPG` Walls (Closing `MS-4` Horizon & `MS-4B` Self-Pinning):**
   - Motivated by Lean Theorems 5–6 (finite-horizon impossibility, `log(I₀(K)) ≤ K²/4` double-rate stiffness collapse, and sufficient two-sided admissible band `(η_min, η_max)`), evaluates three pre-registered plasticity speeds at matched elapsed clock `T = 26.0` on identical matched-seam `RampPG` walls (`δ₀ ∈ [1.86, 1.92]`, `θ_0(fx+1) = θ_0(fx)`, `cos(δ₀) < 0` on every seam bond, `K_0 = 0.50 K*`):
     - `η_slow = 0.08` (too slow: survives dip `>= 0.44` but stalls below `0.62`),
     - `η_gold = 0.65` (Goldilocks band: dips `>= 0.20` and recovers `>= 0.72`),
     - `η_fast = 3.40` (too fast: self-pinned `<= 0.05` via exponential stiffness collapse),
     - plus localized `Fault` at `η_gold = 0.65` (`<= 0.005`, comparing those complete configurations rather than isolating topology from damaged-area geometry) and frozen baseline (`0.50 K*`).
     - Paired Holm family (`4` tests): `g3_gold_beats_slow_horizon`, `g3_gold_beats_fast_self_pinned`, `g3_gold_rebounds_above_frozen`, `g3_gold_beats_fault`.
4. **Gate 4 — Exact Spatial Neighborhood & Empirical Sub-Light-Cone Agreement, Causal Return-Distance Onset Ordering (`4A`), & Theorem-9 Active-DOF Accounting (`4B`):**
   - **4A (Motivated by Lean Theorems 7–8):** Evaluates parametric `D`-layer return pure-gauge fields `ReturnPG(D)` for `D ∈ {1, 2, 4, 6, 8}` against `FlatWilson` (`D = ∞`, `dA ≡ 0, ∮_x A = δ₀ ∈ [1.80, 1.86]`) on `16³` (`η_K = 0.65, γ = 1.20, T = 24.0`, exact seam matching):
     - *Spatial Neighborhood & Antipodal Boundary Disclosure:* Gauge links `A_x` agree identically across the full symmetric radius `D - 1` for every `D ∈ {1, 2, 4, 6, 8}`. Because each site's acceleration depends on BOTH its outgoing link `A_x[x]` and its incoming link `A_x[x - 1]`, initial acceleration agrees identically across the full symmetric radius `D - 1` for all strict-interior distances `2D < L` (`D ∈ {2, 4, 6}`), whereas at the antipodal boundary `D = 8` (`2D = L = 16`, outside Theorem 8's `2D < L` premise), the return link sits at `fx + 8 ≡ fx - 8 (mod 16)` and immediately pushes its incoming endpoint `fx - 7` (verified nonzero `> 0.1`), leaving exact `0.0` initial acceleration agreement on symmetric radius `D - 2 = 6` (`[-6, +6]`).
     - Empirical sub-light-cone seam coupling verification (distinct from Theorem 7's single-step premise because each velocity-Verlet step evaluates forces twice): `max |k_D(step) - k_W(step)| <= 1e-15` for ALL `1 <= step < D` across `D ∈ {2, 4, 6, 8}`.
     - Empirical causal ordering hypothesis (tested on unseen worlds, not deduced from Theorem 8 alone): strict onset-time monotonicity `t_onset(1) < t_onset(2) < t_onset(4) < t_onset(6) < t_onset(8)` (at threshold `|k_D - k_W| > 1e-4`) AND strict recovery ordering `k(1) > k(2) > k(4) > k(6) > k(8) > k(FlatW)` on `100%` of worlds.
     - Paired Holm family (`4` tests): `g4a_onset_d4_gt_d1`, `g4a_onset_d8_gt_d4`, `g4a_heal_d4_gt_d8`, `g4a_heal_d8_gt_flatw`.
   - **4B (Motivated by Lean Theorem 9):** On `32³` (`4` worlds per split, `p ∈ {0.0, 0.05, 0.20, 0.50}`, `32/32` collision-free SHA-256 rewiring tuples across DEV + SEALED), verifies exact Theorem 9 algebraic accounting `|active_dof(p) - activeDofFrac(512, m(p), 4)| <= 1e-15` alongside empirical monotonicity of refined-block count `m(p)` (`mean_dof(0) <= 0.12`, `mean_dof(0.50) >= 0.90`).

---

## 2. Formal Companion (`PROVEN (Lean 4)`)

All `10` public theorems in `multiscale_3d_failure_success_proof/MultiscaleFailureSuccessHandoff.lean` must pass `check.py` with `0 sorry`, `-DwarningAsError=true`, and axioms strictly `⊆ [propext, Classical.choice, Quot.sound]` in both `python3 -B -O` and `python3 -B`. Formal proofs certify exact analytical mechanisms under their stated hypotheses, distinct from nonlinear finite-timestep 3D PDE rollouts.

---

## 3. Split Sealing, Multiple-Testing Plan & Immutability

- **Strictly Disjoint Seed Blocks:** `DEV = [6,600,000, 6,700,000)` (`32` worlds + `1` formal spot panel) vs. `SEALED = [6,700,000, 6,800,000)` (`32` unseen worlds + `1` formal spot panel); strictly disjoint from `MS-1..MS-4B` (`<= 6,499,999`) and pre-PIN exploratory probes (`6,500,000..6,599,999`).
- **Multiple-Testing Control:** `10` directional one-sided paired sign tests against a symmetric null (tie tolerance `1e-15`) partitioned into `3` gate-level Holm-Bonferroni families of sizes `2, 4, 4` (no cross-gate multiplicity adjustment claimed). Every test requires `p_holm < 0.05` and `0` losses (`8W/0L` gives `p_holm = 0.0078125` on Gate 2 and `0.015625` on Gates 3 & 4A).
- **Acceptance Gates:** `4` gates, `19` total checks (`Gate 1: 5`, `Gate 2: 5`, `Gate 3: 4`, `Gate 4: 5`). Overall verdict is `PASS` iff `4/4` gates and `19/19` checks pass.
- **Immutability Rule:** `SEALED_CONFIRM` executes strictly from a clean Git `PIN` commit (`git_clean_at_run = true`). Once written, `per_world.jsonl`, `raw_arrays.npz`, `summary.json`, and `receipts.sha256` are committed verbatim as `ARCHIVE` (`ARCHIVE^ == PIN`) and never modified or re-thresholded.
