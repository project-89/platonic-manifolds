# Pre-Registration Protocol — Experiment `R-J10` (`prefreeze_scale_wave_sieve`)

**Title:** *Pre-Freeze Fluid-Phase Channel Balancing, Courant/Rouse Multi-Scale Wave-Crystal Scaling, and Third-Rung Two-Organ Horizon Expansion*  
**Track:** Geometry of Number (`platonic-manifolds/experiments/geometry_of_number/prefreeze_scale_wave_sieve/`)  
**Formal Lean 4 Companion:** [`PrefreezeScaleWaveSieve.lean`](../prefreeze_scale_wave_sieve_proof/PrefreezeScaleWaveSieve.lean) (`22` declarations, `0 sorry`, standard axioms `[propext, Classical.choice, Quot.sound]` only, verified against `Foundation` `18f6765b378fb3f6eda61cf53f9e10a4984bac7b`)  
**Standing Substrate Rule:** Pure coupled-oscillator & optical/acoustic wave physics (`dK/dt != 0`) — zero neural networks, zero backpropagation, zero post-hoc Schur matrix solver, zero fixed washboard turn-on timer in warp-gated capture, zero oracle integer training pulses in end-to-end two-organ sieving, and zero pairwise trial division (`r_n / r_d` or `X_pulse / L_a`) in logarithmic sum-frequency / Euler-product sieving.

---

## 1. Scientific Questions & Hypotheses (Closing `R-J9`'s Pre-Freeze/Horizon Bottlenecks & Scaling to `W = 84 → D_max = 83`)

Experiment `R-J9` (`channel_balanced_wave_sieve`, `PARTIAL: 2/4` gates, `46/49` literal checks, `16/16` Holm–Bonferroni tests) closed `R-J8` Gate 4 outright — rescuing `[3481..4488]` (`59/61/67`-composites) via `(W = 68, D_max = 67)` (`0.9520` AUROC) and eliminating Organ-1 medium-shift drift via resonator-anchored carrier pull-in (`0.9861` purity, `0.9944` smooth AUROC; `+0.6%` tilt stress fork `0.9939` vs `0.0002`) — while diagnosing three exact physical bottlenecks on the crystal organ:
1. **Failure Mode A — Stage-2 Horizon Truncation on `W = 56` (`4/24` Gate-2 worlds, `2/24` Gate-3 worlds):** Tighter warp capture (`lam_cap_0 = 0.00045`) and warp-stiffness damping (`eta_lam_stiff = 0.015`) shifted median `t_ignite` from `16.52s` to `20.96s`, so `t_stage2_w56 = 31.0s` cut off already-flat 6-channel crystals just before ignition (`ignited_frac = 75.0%`).
2. **Failure Mode B — Post-Freeze Glass-Barrier Channel-Weight Activation (`3/24` Gate-2 `W = 56` worlds, `1/24` Gate-3 world):** Turning channel weights on at `t_w_start1 = 42.0s > t_cool1 = 36.0s` meant spatial cooling had already frozen `σ → σ_c` into weak-multiplier basins (`mult_locked_w56_frac = 0.875 < 0.95`) before sparse `×3` protection arrived.
3. **Failure Mode C — Multi-Scale Upper-Tail Hairpin Folds (`16.7%` on `W = 68`) & Optical RK2 Blowup at `W = 84`:** Under unit-variance lattice spacing $\Delta x \propto W^{-1}$ and cold width $\sigma_c(W) \propto W^{-1}$, optical bond curvature scales as $\kappa_{\mathrm{opt}}(W) = 4 K_{\max} / \sigma_c(W)^2 \propto W^2$. Legacy `eta_u(W) ∝ W^-1` caused the explicit RK2 optical Courant number $dt\,\eta_u(W)\,\kappa_{\mathrm{opt}}(W) \propto W$ to breach the stability limit `2` at `W = 84`, while sub-quadratic cooling `t_cool1(W) ∝ W^1.5` froze long `W = 68` and `W = 84` chains before their fundamental acoustic Rouse hairpin mode ($\gamma_{\mathrm{Rouse}}(W) \propto W^{-2}$) finished unfolding.

`R-J10` tests three zero-free-knob physical refinements derived from `PrefreezeScaleWaveSieve.lean`:

1. **Refinement 1 — Pre-Freeze Fluid-Phase CLR & Channel Balancing + Unified Stage-2 Horizon (`Closing R-J9 Gates 2 & 3`):**
   - As proved in `prefreeze_fluid_vs_postfreeze_glass_lorentz_gradient`, the Cauchy–Lorentz spatial restoring force $F(\sigma, \Delta) = \frac{4\sigma^2 \Delta}{(\sigma^2 + \Delta^2)^2}$ across a macroscopic unfolding barrier $\Delta > 0$ peaks uniquely at $1/\Delta$ in the warm fluid phase ($\sigma = \Delta$) and is quadratically suppressed by $< 4(\sigma_c/\Delta)^2 (1/\Delta)$ once cooling freezes $\sigma_c \ll \Delta$.
   - Stage-1 `CliffordCLR` lie-pruning therefore engages inside the warm fluid phase (`t_k_start1 = 0.58 * t_cool1`), followed by smooth cosine channel-weight activation (`t_w_start1 = 0.74 * t_cool1`, `t_w_end1 = 0.96 * t_cool1 < t_cool1`) finishing **strictly before** `t_cool1` so sparse `×3` links lock while the lattice is fluid and $\dot{w}_o(t) \equiv 0$ (`0` external work) throughout $[t_{\mathrm{cool1}}, T_1]$ and all of Stage 2, paired with the unified Stage-2 horizon $T_2(W) = 45.0\,(W/56)^2$.
2. **Refinement 2 — Quadratic Courant Optical-Stability & Rouse Acoustic-Unfolding Multi-Scale Invariance (`W = 56 → 68 → 84`):**
   - As proved in `courant_optical_stability_and_rouse_unfolding_scale_invariance`, scaling vertex, operator, and origin mobilities quadratically $\eta_u(W), \eta_{\lambda b}(W), \eta_{u_w}(W) \propto (56/W)^2$, hot capture width $\sigma_{\mathrm{hot}}(W) = \sigma_{\mathrm{hot},0}(56/W)$, and all Stage-1/Stage-2 cooling and settling times quadratically $t_{\mathrm{cool1}}(W), T_1(W), t_{\mathrm{cool2}}(W), T_2(W) \propto (W/56)^2$ (alongside $\lambda_{\mathrm{cap}}(W) \propto (56/W)^2$ and $g_{\mathrm{sw}}(W) \propto (56/W)^3$) keeps **both** the explicit RK2 optical Courant product $dt\,\eta_u(W)\,\kappa_{\mathrm{opt}}(W) < 2$ **and** total dimensionless Rouse acoustic unfolding phase $\gamma_{\mathrm{Rouse}}(W)\,T(W)$ strictly invariant across crystal spans $W = 56, 68, 84$ with zero ad-hoc edge forces.
3. **Refinement 3 — Third-Rung Two-Organ Horizon Expansion (`W = 84 → D_max = 83`, `420` Unordered Tubes) & High-Span Resonator-Anchored Medium Shift (`W = 68 → D_max = 53`, `364` Unordered Tubes):**
   - As proved in `three_rung_horizon_ladder_53_67_83_witnesses`, expanding **both** Organ 1 ($W = 68 \to 84$) and Organ 2 ($D_{\max} = 67$ [`360` tubes] $\to 83$ [`420` unordered tubes]) rescues `R-J9`'s blind `[5041..6889]` (`71 ≤ spf, P^+ ≤ 83`, e.g. `5041 = 71²`, `5183 = 71 × 73`, `6889 = 83²`) composite band while shifting the new blind horizon to `[7921..11999]` (`spf >= 89`, e.g. `7921 = 89²`), and tests zero-oracle `1.37×` resonator-anchored medium shift at elevated span `W = 68 → D_max = 53` (`364` unordered tubes).

### Explicit Epistemic Scope & Premise-to-Code Alignment
- All Dirichlet and Euler-product wave claims concern **finite-basis physical resonator clouds** ($p \le D_{\max} \in \{53, 67, 83\}$) in the **convergent half-planes $\sigma = 2$ and $\sigma_e = 1.55 > 1$**. Zero claims are made regarding analytic continuation to $\mathrm{Re}(s) = 1/2$, nontrivial zeros of $\zeta(s)$, or the Prime Number Theorem.
- Multi-start Stage-1 batch budgets (`r_batch = 24` at $W = 56$, `48` at $W = 68$, `36` at $W = 84$) are **100% matched** across `prefreeze_rouse_warp_clr` and `rj9_postfreeze_unscaled_clr` at every crystal size $W \in \{56, 68, 84\}$, isolating the physical pre-freeze and Courant/Rouse scaling laws without batch-size confounds.
- Lean Theorem 1 (`channel_balanced_capital_equalizes_sparse_channels_and_dominates_drop`) proves exact per-channel capacity equalization $N_o w_o = \bar{N}$ at $\alpha_{\mathrm{cap}} = 1$, while finite-sample noisy production graphs use slightly damped inverse-cardinality weighting $w_o = (\bar{N}/N_o)^{0.85}$ (`cap_power = 0.85`), whose autonomous ascent is covered directly without gap by `prefreeze_channel_weighted_stiff_damped_autonomous_ascent` (`w_e ≥ 0`).
- Continuous-time `MonotoneOn` free-capital ascent (`prefreeze_channel_weighted_stiff_damped_autonomous_ascent`) explicitly covers both state-damped origin mobility $\eta_{u_w}(K_w)$ and state-damped warp-stiffness dilation mobility $\eta_{\lambda,o}(\lambda_o, \bar{K}_w)$ across $[t_{\mathrm{cool2}}(W), T_2(W)]$ (`work_auto == 0.0`) on interior positive bonds, and Gate 1 dynamically audits **both** quarter-step (`<= 1e-4`) and production-step `dt = 0.004` (`<= 5e-3`) Simpson energy balance inside the post-ignition window $t > t_{\mathrm{cool2}}(W) + 14.0\,(W/56)^2$ across **all three crystal scales $W = 56, 68, 84$**.
- Sentinel `-1.0` values on un-ignited arms are reported separately via `ignited_frac` and `mean_t_ignite_ignited`.

---

## 2. Strictly Disjoint Seed Namespaces & Split Seals

- **Development & Smoke Seeds (`DEV_SEEDS`):** `1200001..1200024` (plus `+10000` `W = 68` and `+20000` `W = 84` dev offsets `< 1300000`; never used in `--confirm`).
- **Prior `R-J6`–`R-J9` Seeds:** `1300xxx..1610xxx` (never reused).
- **Sealed `R-J10` Confirmatory Seeds (`>= 1700000`, `127` unique seeds across `71` top-level confirmatory worlds, 100% disjoint and unopened prior to `PIN`):**
  - `GATE1_ANALYTIC_SEED = 1700000`
  - `GATE1_WARP_CRYSTAL_SEEDS = (1700051 [W=56], 1700052 [W=68], 1700053 [W=84])`
  - `GATE1_LOG_CAVITY_SEEDS = (1700061, 1700062, 1700063)`
  - `GATE2_PREFREEZE_SEEDS = 1700101..1700124` (`W = 56`, `n = 24`) & `GATE2_W68_SEEDS = 1710101..1710124` (`W = 68`, `n = 24`)
  - `GATE3_E2E_BRIDGE_SEEDS = 1700201..1700224` (`W = 56 → D_max = 53`, `n = 24`)
  - `GATE4_THIRD_RUNG_SEEDS = 1700301..1700316` (`n = 16`), `GATE4_W68_SEEDS = 1710301..1710316` (`W = 68`, `n = 16`), & `GATE4_W84_SEEDS = 1720301..1720316` (`W = 84`, `n = 16`)

---

## 3. Pre-Registered Confirmatory Gates (`4/4` Gates, `53` Literal Checks, `17` Primary Holm Tests)

Statistical inference uses exact one-sided paired binomial sign tests (`TIE_TOL = 1e-14`) with step-down Holm–Bonferroni correction (`p_holm <= 0.05` and positive effect direction), accompanied by companion Wilcoxon signed-rank $p$-values and 10,000-draw deterministic bootstrap 95% confidence intervals.

1. **Gate 1 — First Laws of `PrefreezeScaleWaveSieve.lean`, Multi-Scale (`W = 56, 68, 84`) Post-Ignition 8-Sector Ascent, & Multi-Bounce Contraction (`21` checks):**
   - `13` machine-precision checks of all `22` Lean declarations (channel equalization & sparse-drop dominance; Cauchy–Lorentz fluid peak `1/Δ` vs post-freeze glass suppression `< 4(σ_c/Δ)^2 (1/Δ)` across $W = 56, 68, 84$; Courant optical invariance `<= 1e-13` & `< 2` vs legacy `W^-1` blowup + Rouse unfolding-phase invariance `<= 1e-13`; quadratic lever-arm bow invariance `<= 1e-14`; half-angle Airy identity `<= 1e-14` & resonator pull-in isolation; warp-gate bounds/antitone & `×2/×3` transparency `<= 5e-3` across $W = 56, 68, 84$; `cw_dark_ok` + self-ignition & positive torque; `0` spurious Tomlinson roots & `0` `+1` FK odd-prime mismatches; blind scale cancellation `<= 1e-13`; `0` three-rung $D_{\max}=53/67/83$ horizon mismatches + `3599/5041/5183/7921` witnesses; unordered permutation invariance & $\sigma=2$ contraction `< 0.90`; Störmer–Verlet `det = 1`, shadow drift `<= 1e-11`, & $O(h^2)$ ratio `<= 0.30`).
   - `6` post-ignition 8-sector autonomous ODE checks audited across **all three scales `{56, 68, 84}`** (`K_min > 0`, `work_auto == 0.0`, quarter-step `balance_err <= 1e-4` & production-step `balance_err_prod_dt <= 5e-3`, `min_dF_auto >= -1e-6`, `restore_F_diff == 0.0`, RK2 `refine_ratio <= 0.30`).
   - `2` crystal-driven Multi-Bounce Logarithmic Dirichlet ODE checks (`work_auto == 0.0`; `max_psi_abs <= 0.85`, `balance_err <= 1e-4`, `min_dF_auto >= -1e-6`, & RK2 `refine_ratio <= 0.35`).
2. **Gate 2 — Pre-Freeze Fluid-Phase Channel Balancing (`W = 56`, Closing `R-J9` Gate 2) & Rouse Upper-Edge Capture (`W = 68`) (`11` checks, `n = 24`):**
   - Holm-5 primary paired sign-test family on $W = 56$ (`prefreeze_rouse_warp_clr` vs `ungated_washboard_clr`, `frozen_k`, `simple_leaky_pos`, `repelled_irls_aff` on `log_prime_auroc`, plus `med_dr < open_loop_no_backaction_clr`) + `6` strict capability & upper-edge integrity floors:
     - $W = 56$ `median(med_dr) <= 0.010` and `mean(lie_auroc) >= 0.97`
     - $W = 56$ `mean(log_prime_auroc) >= 0.95` & `mean(log_factor_acc) >= 0.90`
     - $W = 56$ `mult_locked_frac >= 0.95` & `ignited_frac >= 0.95`
     - $W = 68$ `mult_locked_frac >= 0.95`, `mean(w68_log_prime_auroc) >= 0.93`, & `mean(w68_log_factor_acc) >= 0.88`
     - $W = 68$ `w68_phase_slip_frac <= 0.085` (`<= 2/24`) & `w68_tail_detach_frac <= 0.125` (`<= 3/24`)
     - Plus direct head-to-head diagnostics against `rj9_postfreeze_unscaled_clr` on both $W = 56$ and $W = 68$.
3. **Gate 3 — Zero-Oracle End-to-End Two-Organ Bridge (`W = 56 → Unordered 300-Tube D_max = 53`, Closing `R-J9` Gate 3, `10` checks, `n = 24`):**
   - Holm-5 primary paired sign-test family on `e2e_score` + `5` strict capability floors (`mean(cloud_carrier_rel_err) <= 5e-4`, `mean(ap_purity) >= 0.98`, `mean(basis_f1) >= 0.98`, `mean(zeta_rel_err) <= 0.010`, `mean(euler_4d_hard_auroc) >= 0.97` & `mean(graph_euler_auroc) >= 0.95`), plus direct `e2e_rj9_postfreeze_clr` and `e2e_open_loop_clr` diagnostics.
4. **Gate 4 — Third-Rung `W = 84` Courant/Rouse Scaling, `2 × 2` `(W = 68/84) × (D_max = 67/83)` Horizon Expansion, & High-Span Medium Shift (`11` checks, `n = 16`):**
   - Holm-7 primary paired sign-test family (`w84_prefreeze_rouse_clr` vs `w84_rj9_postfreeze_unscaled_clr` on Organ-1 `W = 84` `log_prime_auroc`; `e2e_w84_d83` `[5041..6889]` AUROC vs `e2e_w68_d67`, `e2e_w68_d83_mismatch`, and `e2e_w84_d67_mismatch`; plus `e2e_shift_resonator_clr` Epoch-2 selectivity on `W = 68 → D_max = 53` [`364` tubes] vs `e2e_shift_unshifted_clr`, `e2e_shift_frozen_ep1`, and `e2e_shift_shuffled_spatial_clr`) + `4` strict capability & drift-immunity floors:
     - Organ-1 $W = 84$: `mult_locked_frac(W = 84) >= 0.93`, `mean(w84_log_prime_auroc) >= 0.92`, `mean(w84_log_factor_acc) >= 0.88`, & `w84_phase_slip_frac <= 0.125`
     - Third-rung `[5041..6889]` rescue & `420`-tube unordered basis F1: `mean(e2e_w84_d83_band_71_83_auroc) >= 0.93` & `mean(e2e_w84_d83_basis_f1) >= 0.96`
     - High-span `W = 68 → D_max = 53` shift: `mean(ep2_euler_smooth_auroc) >= 0.95`, `mean(ep2_ap_purity) >= 0.95`, & `max(carrier_rel_err) <= 1e-3`
     - Controlled `+0.6%` crystal scale-tilt fork: `mean(tilted_resonator_ep2_ap_purity) >= 0.94` & `mean(tilted_resonator_ep2_ap_purity - tilted_wavetrain_rj8_ep2_ap_purity) >= 0.50`

Overall verdict is `PASS` iff all `4/4` gates (`53/53` literal primary checks) pass simultaneously.
