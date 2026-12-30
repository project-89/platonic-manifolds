# Pre-Registered Protocol — Experiment MS-1 (`adaptive_scale_handoff`)

**Title:** Bidirectional Living Adaptive Scale-Coupling, Zero-Mode-Conserving Kirchhoff Harmonic Lifting, Coordinate-Blind Intrinsic Organogenesis & the Locality-to-Expander Self-Diagnostic Horizon

**Standing Philosophy:** *No Neural Networks in the Substrate · All Physics, Math & Geometry · Always on a Living Lattice ($\dot{K}_e \neq 0$) vs. Matched Frozen Controls ($\dot{K}_e = 0$).*

---

## 1. Governing Equations, Reduced Closures & External Drives

To avoid conflating autonomous microscopic gradient flows with reduced closures or externally driven dynamics, every dynamical regime is specified explicitly:

1. **Microscopic Autonomous Fine Living Lattice (Gate 1 ODE & Gate 2 Fine Dynamics — zero external work, exact joint gradient ascent):**
   $$F(\theta, K) = \sum_{e=(u,v)} \left[\log I_0(K_e)\,\cos(\theta_v - \theta_u) - \frac{K_e^2}{r_{\mathrm{eff}}}\right]$$
   $$\dot{\theta}_i = \eta_\theta \frac{\partial F}{\partial \theta_i}, \qquad \dot{K}_e = \eta_K \left[\cos(\theta_v - \theta_u)\,R_{U(1)}(K_e) - \frac{2 K_e}{r_{\mathrm{eff}}}\right] = \eta_K \frac{\partial F}{\partial K_e}$$
   Exact autonomous monotone Free-Capital ascent ($\dot{F} \ge 0$, `work_auto == 0.0`) holds strictly for this microscopic autonomous system.

2. **Microscopic Driven Fine Living Lattices (Gate 3 & Gate 4 Ground Truth — explicit non-zero external drive/pinning):**
   - **Gate 3 vortex–antivortex pairs:** uniform background Peierls gauge current $A_y = \pm 0.45$ on vertical bonds (Peach–Koehler driving force across $b = 4$ blocks, $b|A_y| = 1.80 < \pi$).
   - **Gate 3 topological $2\pi$ Josephson fluxons:** on-site tilted washboard force $-h_1 \sin(\theta_i) + \tau_{\mathrm{drive}}$ ($h_1 = 0.65, \tau_{\mathrm{drive}} = \pm 0.59$).
   - **Gate 4 locality-to-expander crystal:** multi-domain pinning field $+h_{\mathrm{pin}} \sin(\psi_i - \theta_i)$ ($h_{\mathrm{pin}} = 0.55$) on Watts–Strogatz rewired graphs preserving exact edge count $2 L^2 = 1152$.

3. **Reduced Coarse / Hybrid Module-92 Kirchhoff Closures (Gates 2, 3, 4):**
   - **Gate 2 (modular dense-clique coarse graph closure):** Inter-block torques use `Foundation` Module 92 Kirchhoff series-conductance $G_{\mathrm{eff}}(J_{\mathrm{int}}, \bar{J}, b)$ with block width $b = 3$ and reciprocal inertia weighting $\pm n_{\mathrm{links}} G_{\mathrm{eff}} \sin(\Delta\Theta_{AB}) / |A|$. Because Gate 2's $3 \times 3$ intra-domain cliques carry nearly uniform internal phases ($R_A \approx 1$), the phase drop concentrates directly across the inter-domain bridge/cross-link itself, so interface bond drift uses direct bridge alignment $c_{AB} = \cos(\Delta\Theta_{AB})$ while internal stiffness $K_{\mathrm{int},A}$ uses the fixed initial block coherence $R_A^2$. During Stage-1 warm purification ($220$ RK2 steps on the corrupted graph), `living_clr` runs `CliffordCLR`, `frozen_k` holds $\dot{K} = 0$, and `simple_leaky` runs linear leaky RK2 ($\dot{K} = \eta_K(\max(\cos\Delta\theta,0) + 0.25 - 0.40 K)$); during Stage-3 `9×`-compressed rollout, `living_clr`, `coord_block`, and `simple_leaky` all execute the identical living coarse closure (isolating the residual purification deficit carried into coarse forecasting) while `frozen_k` keeps $\dot{K} = 0$ throughout.
   - **Gates 3 & 4 (spatial / hybrid 2D lattice Kirchhoff closures):** Coarse–Coarse and Coarse–Fine interfaces use `Foundation` Module 92 Kirchhoff series-conductance $G_{\mathrm{eff}}(J_{\mathrm{int}}, \bar{J}, b_{\mathrm{eff}})$ with reciprocal inertia-weighted torque $\pm G_{\mathrm{eff}} \sin(\Delta\Theta)$ and intensive `CliffordCLR` bond drift driven by the width-scaled wrapped per-bond alignment $\cos(\mathrm{wrap}(\Delta\Theta) / b_{\mathrm{eff}})$. Gate 3 evolves anisotropic coarse internal stiffnesses $(K_{x,\mathrm{int}}, K_{y,\mathrm{int}})$ under $(c_x = 1, c_y = \cos A_y)$; Gate 4 holds its internal reference stiffness $J_{\mathrm{int,ref}}$ fixed during reduced rollouts while evolving all active inter-cluster and fine bonds live under `CliffordCLR`.
   - When a coarse block $B$ splits (`Coarse -> Fine`), `kirchhoff_living` applies the arithmetic-zero-mode-conserving 2D discrete Kirchhoff harmonic lift
     $$\theta_{\mathrm{Kirch}}^* = G_{\mathrm{lift}} b_{\partial B} + \left(\Theta_B - \overline{G_{\mathrm{lift}} b_{\partial B}}\right)\frac{L^{-1}\mathbf{1}}{\overline{L^{-1}\mathbf{1}}},$$
     which is an exact algebraic minimizer of the uniform-weight quadratic 2D Dirichlet energy subject to exact arithmetic zero-mode conservation ($\overline{\theta^*} = \Theta_B$, independently checked via explicit 4-neighbor stencil KKT residuals without referencing $G_{\mathrm{lift}}$), distinct from the 1D machine-checked Lean theorem (`AdaptiveScaleHandoff.lean`) and independently tested against actual live-bond nonlinear 2D XY energy and circular resultant merge round-trip discrepancy.

---

## 2. Pre-Registered 4-Gate Suite (`44` Total Checks)

1. **Gate 1 (`12` checks — `1` formal spot panel covering all `10` Lean 4 laws + `3` autonomous living ODE scales `N ∈ {16, 36, 64}`):**
   - Spot checks with exact tolerances:
     - `g1_kirchhoff_harmonic_lift_identities`: `kirch_pyth_err <= 1e-13`, `rigid_excess_err <= 1e-13`, `rigid_ratio_err <= 1e-13`, `xy_strict_margin > 0.10` (Theorems 1–2).
     - `g1_topological_winding_and_escape`: `winding_cons_err <= 1e-13`, `winding_escape_err <= 1e-13` (Theorem 3).
     - `g1_merge_variance_and_rotor_mse`: `merge_var_err <= 1e-13`, `merge_mse_err <= 1e-13` (Theorem 4).
     - `g1_permutation_equivariance_and_scramble`: `perm_energy_err <= 1e-12`, `perm_r_err <= 1e-13`, `scramble_coord_r <= 1e-14`, `|scramble_intr_r - 1.0| <= 1e-14` (Theorem 5).
     - `g1_clr_purification_and_subcrit_envelope`: `k_eq_resid <= 1e-12`, `subcrit_env_ratio <= 1.0 + 1e-9` (Theorem 6).
     - `g1_sw_horizon_and_module92_bounds`: `sw_horizon_err <= 1e-13`, `kirch_hom_err <= 1e-13`, `three_term_slack >= -1e-13` (Theorem 7 & Module 92); numeric fine-grid crossing verification of Theorem 8 (`dwell_exact_err <= 1e-3`, nonlinear `0.5 + 0.5 cos(3t)` `dwell_margin > 0.05`); actual nonlinear living `CliffordCLR` supercritical trajectory shadowing witness for Theorem 9 (`shadow_env_slack >= -1e-12`, `shadow_basin_slack > 0.05`); Maxwell equal-block step (`maxwell_step_err <= 1e-14`), ordered fast-intra vs slow-coarse spectral relaxation hierarchy (`maxwell_hierarchy_ratio > 5.0`), and direct supercritical bifurcation sign-change witness across `c * r_eff = 4` (`drift_below_small_k < 0`, `drift_above_small_k > 0`, `k_eq_above > 0.1`) for Theorem 10.
   - Autonomous joint-capital ODE (`L ∈ {4, 6, 8}`, `N ∈ {16, 36, 64}`): `len == 3`, `work_auto == 0.0`, `k_min > 0.0` (zero clamps), `min_df >= 0.0`, `bal_prod <= 5e-3`, `bal_quarter <= 5e-4`, `refine_th <= 0.30` & `refine_k <= 0.30` (RK2 second-order ratio vs quarter-step reference $\to 0.20$), `restore_diff == 0.0`.

2. **Gate 2 (`10` checks — `24` sealed / `8` DEV worlds):**
   - Coordinate-scrambled modular 2D physical lattices (`16` coherent `3×3` domains, `N = 144`, `9×` compression) corrupted with `168` frustrated long-range cross-links (`25%` of `672` clean edges = `20%` of final graph edges, initialized stronger than true bridges).
   - **Independent clean physical twin reference:** ground truth evolves strictly on the clean uncorrupted graph directly from the common initial condition `(theta0, k0[mask_clean])` through both warm-up and slow-mode probe rollout (zero privileged arm initialization). All three dynamical arms (`living_clr`, `frozen_k`, `simple_leaky` — all using RK2) warm up on the corrupted graph, testing **both** coordinate-blind domain recovery (`ARI`, `R_A`) **and** end-to-end purification + `9×`-compressed forecast fidelity against the independent clean twin.
   - Checks: `mean_living_adv_auroc >= 0.98` & `mean_living_adv_ratio <= 0.08`; `mean_living_adv_ratio < 0.25 * mean_leaky_adv_ratio` & `< 0.15 * mean_frozen_adv_ratio`; `mean_ari_living >= 0.92` & `mean_ari_coord <= 0.05`; `mean_ari_living > mean_ari_frozen + 0.15`; `mean_r_living >= 0.95` & `mean_r_coord <= 0.65`; `mean_err_living <= 0.12`; exact `9.0×` compression; exact one-sided Holm-3 sign tests showing `living_clr_intrinsic` beats `coord_block_living` (`< 0.45×`), `frozen_k_intrinsic` (`< 0.70×`), and `simple_leaky_intrinsic` (`< 0.85×`).

3. **Gate 3 (`12` checks — `24` sealed / `8` DEV worlds: `12` Peach–Koehler driven vortex–antivortex pairs + `12` driven topological `2π` Josephson fluxons on `32×32`, `b = 4`):**
   - **Matched native readout across all 5 arms** (zero post-hoc interpolation bias between `kirchhoff_living` and `rigid_lift`; matched interpolated readout also logged separately), synchronous macro-phase updates from fine blocks before triggers/boundary reconstruction, and non-tautological stencil KKT optimality + live-bond nonlinear XY energy-saving telemetry on every split event.
   - Checks: `min_v_travel >= 3.5` & `min_w_travel >= 3.5`; endpoint topological winding retention (`v_wind_kir >= 0.95`, `w_wind_kir >= 0.95`, `v_core_kir <= 1.00`); vortex core tracking (`v_core_kir <= 1.00`, `< 0.70 * v_core_sta`, `< 0.30 * v_core_crs`); non-tautological Kirchhoff optimality & per-event live-bond XY energy saving (`max_kir_kkt <= 1e-12`, `min_rig_kkt > 0.05`, individual-event minimum `min_event_kir_xy_sav > 0.05`, `max_kir_circ_rt <= 0.02`); exact one-sided Holm-4 sign tests showing `kirchhoff_living` beats `uniform_coarse` (`< 0.35×` native endpoint phase err), `static_mask` (`< 0.55×` native endpoint phase err), counterfactual `rigid_lift` (`< 0.75×` immediate post-split fine-patch RMS evaluated on **identical Kirchhoff `(step, by, bx)` split events** with identical pre-split coarse center against true ground-truth fine snapshots `th_gt(t_split)`, eliminating both readout and event-selection confounds; independent `rigid_lift` trajectory and matched native endpoint errors of both arms are preserved and reported transparently), and `frozen_k` (`< 0.50×` bond `K` err, `mean_phase_kir <= mean_phase_frz + 0.02`); compression using true peak DOF (`mean_dof <= 0.55`, `max_peak_dof <= 0.72`); active bidirectional splits & merges (`min_splits >= 2`, `min_merges >= 1`); full `Coarse -> Fine -> Coarse` wake re-condensation (`mean_cfc >= 1.5`); hysteresis dwell (`min_dwell >= 8`).

4. **Gate 4 (`10` checks — `18` sealed / `8` DEV worlds × `6` rewiring levels `p ∈ {0.00, 0.03, 0.10, 0.25, 0.60, 1.00}` on `24×24`, `b = 4` `3×3` multi-domain crystal):**
   - Pure Module 92 internal dispersion alarm (`1 - R_A > 0.011`, zero rewiring oracle) measuring **post-probe active phase DOF fraction** (after the `30`-step fine diagnostic probe and `90`-step intrinsic CLR warm-up) on exact `1152`-edge Watts–Strogatz rewired graphs.
   - Checks: local regime compressed & accurate (`p = 0.00`: `active <= 0.30`, `mean_err <= 0.16` for both spatial and intrinsic); spatial dispersion strictly monotone (`d(0.00) < ... < d(1.00)` and `d(1.00) > 4.0 * d(0.00)`); active fraction self-diagnoses the expander horizon (`p = 1.00`: `active >= 0.85` for both); `uniform_coarse` error explodes (`err_uc(1.00) > 2.5 * err_uc(0.00)` and `>= 0.35`); zero silent failure at BOTH rewiring-mean (`<= 0.16`) AND individual `(world, p)` level (`max_world_err <= 0.22`) for both spatial and intrinsic adaptive; small-world compression & accuracy at `p = 0.25` (`active <= 0.70`, `err < 0.75 * err_uc` for both); exact one-sided Holm-4 sign tests showing both spatial and intrinsic adaptive beat `uniform_coarse` at `p = 0.25` and `p = 1.00`.

---

## 3. Split Seal & Evaluation Accounting

- **Strict Seed Disjointness (`verify_split_disjointness()`):**
  - `DEV_SMOKE`: `3100001..3100308` (`3` Gate-1 ODE + `8` Gate-2 + `8` Gate-3 + `8` Gate-4 = `27` worlds + `1` spot panel = `28` evaluations).
  - `SEALED_CONFIRM`: `3200001..3200318` (`3` Gate-1 ODE + `24` Gate-2 + `24` Gate-3 + `18` Gate-4 = `69` worlds + `1` spot panel = `70` evaluations).
- **Holm–Bonferroni Significance Threshold:** `alpha_holm = 0.01` on `SEALED_CONFIRM` (`0.05` on `DEV_SMOKE`).
- **Overall Verdict:** `PASS` iff all `4/4` gates (`44/44` checks) pass; otherwise immutable `FAIL`.
