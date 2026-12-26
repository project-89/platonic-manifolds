# Pre-Registration Protocol — Experiment `R-J9` (`channel_balanced_wave_sieve`)

**Title:** *Channel-Balanced Wave-Crystal Scaling, Quadratic Lever-Arm Warp Capture, and Resonator-Anchored Two-Organ Medium Shift*  
**Track:** Geometry of Number (`platonic-manifolds/experiments/geometry_of_number/channel_balanced_wave_sieve/`)  
**Formal Lean 4 Companion:** [`ChannelBalancedWaveSieve.lean`](../channel_balanced_wave_sieve_proof/ChannelBalancedWaveSieve.lean) (`19` declarations, `0 sorry`, standard axioms `[propext, Classical.choice, Quot.sound]` only, verified against `Foundation` `18f6765b378fb3f6eda61cf53f9e10a4984bac7b`)  
**Standing Substrate Rule:** Pure coupled-oscillator & optical/acoustic wave physics (`dK/dt != 0`) — zero neural networks, zero backpropagation, zero post-hoc Schur matrix solver, zero fixed washboard turn-on timer in warp-gated capture, zero oracle integer training pulses in end-to-end two-organ sieving, and zero pairwise trial division (`r_n / r_d` or `X_pulse / L_a`) in logarithmic sum-frequency / Euler-product sieving.

---

## 1. Scientific Questions & Hypotheses (Closing `R-J8`'s Two Residual Edge Failures & Scaling to Larger Crystals)

Experiment `R-J8` (`warp_gated_wave_sieve`, `PARTIAL: 2/4` gates, `45/47` literal checks, `16/16` Holm–Bonferroni tests) replaced external washboard timers with self-timed warp-gated capture (`0.9658` prime AUROC on $W = 56$, `22/24` exact `1.000`) and closed the zero-oracle two-organ bridge (`0.9989` prime purity, `1.0000` basis F1 & 4-digit hard-semiprime AUROC, `2 × 2` horizon rescue `0.4865 / 0.4919 / 0.4800 → 0.9023`), while pinpointing three concrete physical edge failures:
1. On `2/24` $W = 56$ worlds (and `2/24` $W = 68$ dev worlds), unweighted edge capital allowed `5` denser operator channels (`+1, +2, +3, +5, ×2`) to overpower sparse `×3` (`mult_locked_frac = 0.9167 < 0.95`).
2. As crystal span expanded from $W = 56$ to $W = 68$, a constant warp threshold $\lambda_{\mathrm{cap}} = 0.00055$ allowed cumulative parabolic phase bow $\frac{1}{8}|\epsilon|W^2$ to grow quadratically with $W^2$ (`W = 68` crystal AUROC `0.8203` in R-J8 confirm / `0.8333` on DEV).
3. During the zero-oracle `1.37×` medium shift (`Gate 4B`), locking Organ 2's shifted carrier solely onto Organ 1's incoming wave-train inherited rare Organ-1 crystal scale drift onto high-finesse (`γ = 0.965`) physical tubes (`0.8930` purity & `0.9331` smooth AUROC vs `0.94` floor).

`R-J9` directly tests all three targeted physical refinements in one unified two-organ system:

1. **Refinement 1 — CLR-Synchronized Channel-Balanced Coherence Capital (Closing `R-J8` Gate 2):**
   - As proved in `channel_balanced_capital_equalizes_sparse_channels_and_dominates_drop`, anonymous inverse-cardinality channel weights $w_o = (\bar{N} / N_o)^{\alpha_{\mathrm{cap}}}$ ($\alpha_{\mathrm{cap}} = 1$ exact equalization $N_o w_o = \bar{N}$; $\alpha_{\mathrm{cap}} = 0.85$ in finite-sample noisy graphs) prevent `5` dense channels from sacrificing sparse `×3` in exchange for a slight projective warp, while unweighted sums ($w \equiv 1$) falsely favor dropping sparse `×3` whenever $N_{\times 3}\sigma_{\mathrm{true}} < (\sum_{o \neq \times 3} N_o)(\sigma_{\mathrm{warp}} - \sigma_{\mathrm{true}})$.
   - Because uniform random lies constitute a larger fraction (`~42–45%`) of edges on sparse `×3` prior to CLR pruning, $w_o(t)$ ramps smoothly from $1 \to (\bar{N}/N_o)^{0.85}$ *after* Stage-1 CLR lie-pruning turns on (`t_w_start1 = t_k_start1 + 0.6 * t_k_span1`, with $1/w_o(t)$ operator-mobility compensation so intensive step speeds stay uniform across channels) and remains **strictly constant** throughout late Stage 1 and all of Stage 2 (`work_auto == 0.0`, `channel_weighted_warp_gated_autonomous_ascent`).
2. **Refinement 2 — Quadratic Lever-Arm Warp-Capture & Cubic Tomlinson Scaling (`W = 56 → 68`):**
   - As proved in `quadratic_lever_arm_warp_scaling_invariance`, scaling $\lambda_{\mathrm{cap}}(W) = \lambda_{\mathrm{cap},0}(56 / W)^2$ ($\lambda_{\mathrm{cap},0} = 0.00045$) renders the cumulative parabolic midpoint phase bow $\frac{1}{8}|\epsilon|W^2$ at lasing ignition strictly invariant across crystal spans $W > 0$ and `< 1/2` washboard groove, paired with cubic Tomlinson washboard scaling $g_{\mathrm{sw}}(W) = g_{\mathrm{sw},0}(56 / W)^3$ (`g_sw_0 = 0.020`) and `g_flat = 64.0`.
3. **Refinement 3 — Wave-Train-Bracketed Resonator-Anchored Carrier Pull-In (Closing `R-J8` Gate 4B):**
   - As proved in `bracketed_resonator_pull_in_isolates_shifted_medium_and_airy_detuning`, Organ 2 uses Organ 1's incoming wave-train (with `1/2, 1/3, 2/3, 3/4` rational subharmonic guards preventing `4/3 * ω_2 ≈ 1.333 ω_2` from overlapping stale `ω_1 = 1.37 ω_2`) **solely** to select the active medium's coarse pull-in bracket $[(1 - \delta_{\mathrm{pull}})\hat{\omega}_{\mathrm{train}}, (1 + \delta_{\mathrm{pull}})\hat{\omega}_{\mathrm{train}}]$ ($\delta_{\mathrm{pull}} = 0.04 \ll 0.37$), and then locks and relaxes $\hat{\omega}$ directly onto its own unordered physical resonator bank `tubes` — eliminating Organ-1 crystal scale-drift inheritance even under an explicit `+0.6%` crystal scale-tilt stress fork.

### Explicit Epistemic Scope & Premise-to-Code Alignment
- All Dirichlet and Euler-product wave claims concern **finite-basis physical resonator clouds** ($p \le D_{\max}$) in the **convergent half-planes $\sigma = 2$ and $\sigma_e = 1.55 > 1$**. Zero claims are made regarding analytic continuation to $\mathrm{Re}(s) = 1/2$, nontrivial zeros of $\zeta(s)$, or the Prime Number Theorem.
- In `warp_gated_clr_subthreshold_darkness_and_self_ignition`, exact extinction $\dot{K}_w < 0$ for $E > (r_w - 4)/(r_w + 4) = 1/9$ holds for unshifted `CliffordCLR` ($k_{\mathrm{obs}} = 0$), while small positive nucleation $k_{\mathrm{obs}} = 0.015$ pins $K_w$ near a sub-threshold dark floor ($\bar{K}_w \approx 0.0040$) during warp relaxation and self-ignites past `kw_ignite_thresh = 0.08` (`~20×` above the dark floor, marking critical lasing onset $c_w > 4/r_w = 0.80$) once additive warp relaxes inside $\lambda_{\mathrm{cap}}(W)$. Sentinel `-1.0` values on un-ignited control arms are reported separately via `ignited_frac` and `mean_t_ignite_ignited` (never averaged into mean ignition times).
- In `channel_weighted_warp_gated_autonomous_ascent`, continuous-time `MonotoneOn` free-capital ascent governs the entire post-cooling Stage-2 autonomous window $[t_{\mathrm{cool2}}(W), T_{\mathrm{end}}(W)]$ (`work_auto == 0.0`) on interior positive bonds $0 < K_e, K_w$ (audited inside the post-ignition window $t > t_{\mathrm{cool2}}(W) + 14.0$ with interior `K_e >= 0.06, K_w >= 0.08` lift in Gate 1, while production Stage-2 numerical integration clamps pruned lie edges at $10^{-30}$ on the boundary). To prevent explicit midpoint RK2 step-stiffness chatter near $\lambda_o = 0$ once $K_w$ ignites at smaller $\lambda_{\mathrm{cap}}(W)$, additive dilations use the strictly positive warp-gated state-damped mobility $\eta_{\lambda,o}(\lambda_o, \bar{K}_w) = \eta_{\lambda,o}^{(0)} / [1 + \eta_{\lambda,\mathrm{stiff}} (1 - \mu(\lambda_o))^6 (g_{\mathrm{sw}}(W) W \bar{K}_w / \lambda_{\mathrm{cap}}(W)^2) \eta_{\lambda,o}^{(0)}] > 0$ (`eta_lam_stiff = 0.015`, covered directly by `0 ≤ D_cryst t`), and `lam_cap_for_span` / `g_sw_for_span` anchor at $W_{\mathrm{ref}} = 56$ (`scale = 1` for $W \le 56$, exact power-law scaling for $W \ge 56$). Gate 1 audits both quarter-step (`<= 1e-4`) and production-step `dt = 0.004` (`<= 5e-3`) Simpson energy balance at both $W = 56$ and $W = 68$.

---

## 2. Strictly Disjoint Seed Namespaces & Split Seals

- **Development & Smoke Seeds (`DEV_SEEDS`):** `1200001..1200024` (plus `W = 68` dev offset `1210001..1210024`; never used in `--confirm`).
- **Prior `R-J6` / `R-J7` / `R-J8` Seeds:** `1300xxx`, `1400xxx`, and `1500xxx` (never reused).
- **Sealed `R-J9` Confirmatory Seeds (`>= 1600000`, 100% disjoint including `W = 68` `+10000` seeds, unopened prior to `PIN`):**
  - `GATE1_ANALYTIC_SEED = 1600000`
  - `GATE1_WARP_CRYSTAL_SEEDS = (1600051 [W=56], 1600052 [W=56], 1600053 [W=68])`
  - `GATE1_LOG_CAVITY_SEEDS = (1600061, 1600062, 1600063)`
  - `GATE2_WARP_CAPTURE_SEEDS = 1600101..1600124` (`W = 56`, `n = 24`) & `GATE2_W68_SEEDS = 1610101..1610124` (`W = 68`, `n = 24`)
  - `GATE3_E2E_BRIDGE_SEEDS = 1600201..1600224` (`n = 24`)
  - `GATE4_HORIZON_SHIFT_SEEDS = 1600301..1600324` (`W = 56`, `n = 24`) & `GATE4_W68_SEEDS = 1610301..1610324` (`W = 68`, `n = 24`)

---

## 3. Pre-Registered Confirmatory Gates (`4/4` Gates, `49` Literal Checks, `16` Primary Holm Tests)

Statistical inference uses exact one-sided paired binomial sign tests (`TIE_TOL = 1e-14`) with step-down Holm–Bonferroni correction (`p_holm <= 0.05` and positive effect direction), accompanied by companion Wilcoxon signed-rank $p$-values and 10,000-draw deterministic bootstrap 95% confidence intervals.

1. **Gate 1 — First Laws of `ChannelBalancedWaveSieve.lean`, Autonomous `W = 56 & 68` 8-Sector Ascent, & Multi-Bounce Contraction (`19` checks):**
   - `11` machine-precision checks of `ChannelBalancedWaveSieve.lean` (channel capacity equalization `<= 1e-13` & sparse-drop dominance, quadratic lever-arm bow invariance `<= 1e-14` & `< 0.5` groove, bracketed resonator pull-in isolation & Airy lock `<= 1e-14` vs detuned $d = 43$ `<= 0.02`, warp gate bounds/antitone & `×2/×3` transparency `<= 5e-3` at $W = 56, 68$, `cw_dark_ok` + positive self-ignition & torque, `0` spurious Tomlinson roots + `0` `+1` FK odd-prime slip mismatches on `3..500`, blind scale cancellation `<= 1e-13`, `0` $D_{\max}=53/67$ horizon mismatches on `2..400` + `3599`/`5041` witnesses, unordered permutation invariance `<= 1e-13` & $\sigma=2$ contraction `< 0.90`, Störmer–Verlet `det = 1` & shadow drift `<= 1e-11` & $O(h^2)$ ratio `<= 0.30`).
   - `6` warm-cooled post-ignition 8-sector Channel-Balanced + Lever-Arm Scaled `Wave ↔ Crystal` ODE checks audited across **both** $W = 56$ and $W = 68$ (`K_min > 0`, `work_auto == 0.0`, Simpson `balance_err <= 1e-4` & `balance_err_prod_dt <= 5e-3`, `min_dF_auto >= -1e-6`, `restore_F_diff == 0.0`, RK2 `refine_ratio <= 0.30`).
   - `2` crystal-driven unordered Multi-Bounce Logarithmic Dirichlet ODE checks (`work_auto == 0.0`; `max_psi_abs <= 0.85` & fixed-field `balance_err <= 1e-4` & `min_dF_auto >= -1e-6` & multi-bounce RK2 `refine_ratio <= 0.35`).
2. **Gate 2 — Channel-Balanced Sparse-Multiplier Protection (`W = 56`) & Lever-Arm Scaled Crystal Capture (`W = 68`) (`10` checks, `n = 24`):**
   - Holm-5 primary paired sign-test family on $W = 56$ (`channel_balanced_warp_clr` vs `ungated_washboard_clr`, `frozen_k`, `simple_leaky_pos`, and `repelled_irls_aff` on `log_prime_auroc`, plus `med_dr < open_loop_no_backaction_clr`) + `5` strict capability & scaling floors closing `R-J8` Gate 2 and testing $W = 68$ directly:
     - $W = 56$ `median(med_dr) <= 0.010`
     - $W = 56$ `mean(lie_auroc) >= 0.97`
     - $W = 56$ `mean(log_prime_auroc) >= 0.92` & `mean(log_factor_acc) >= 0.85`
     - Dual-multiplier protection: `mult_locked_frac(W = 56) >= 0.95` **and** `mult_locked_frac(W = 68) >= 0.95`
     - $W = 68$ lever-arm capture: `mean(w68_log_prime_auroc) >= 0.88` & `w68_phase_slip_frac <= 0.17`
     - Plus direct head-to-head diagnostic comparisons against `rj8_unbalanced_warp_clr` (`W = 56`) and `w68_rj8_unscaled_clr` (`W = 68`).
3. **Gate 3 — Zero-Oracle End-to-End Two-Organ Bridge (`W = 56 → Unordered 300-Tube D_max = 53`, `10` checks, `n = 24`):**
   - Holm-5 primary paired sign-test family on `e2e_score` (`e2e_channel_balanced_clr` vs `e2e_ungated_washboard_clr`, `e2e_repelled_irls_clr`, `e2e_shuffled_spatial_clr`, `e2e_no_multibounce_clr`, `e2e_log_simple_leaky_pos`) + `5` tightened capability floors (`mean(cloud_carrier_rel_err) <= 5e-4`, `mean(ap_purity) >= 0.98`, `mean(basis_f1) >= 0.98`, `mean(zeta_rel_err) <= 0.010`, `mean(euler_4d_hard_auroc) >= 0.97` & `mean(graph_euler_auroc) >= 0.95`), plus transparent `e2e_open_loop_clr` and `e2e_rj8_unbalanced_clr` diagnostics.
4. **Gate 4 — `2 × 2` Causal Two-Organ Horizon Expansion (`(W = 56/68) × (D_max = 53/67)`) & Resonator-Anchored End-to-End Medium Shift (`10` checks, `n = 24`):**
   - Holm-6 primary paired sign-test family (`e2e_w68_d67` `[3481..4488]` AUROC vs `e2e_w56_d53`, `e2e_w56_d67_mismatch`, `e2e_w68_d53_mismatch`; plus `e2e_shift_resonator_clr` Epoch-2 selectivity vs `e2e_shift_unshifted_clr`, `e2e_shift_frozen_ep1`, `e2e_shift_shuffled_spatial_clr`) + `4` strict capability & drift-immunity floors closing `R-J8` Gate 4:
     - `mean(e2e_w68_d67_band_59_67_auroc) >= 0.90`
     - `mean(e2e_w68_d67_basis_f1) >= 0.96`
     - `mean(e2e_shift_resonator_clr_ep2_euler_smooth_auroc) >= 0.95` & `mean(e2e_shift_resonator_clr_ep2_ap_purity) >= 0.95` & `max(e2e_shift_resonator_carrier_rel_err) <= 1e-3`
     - Controlled `+0.6%` crystal scale-tilt drift-immunity fork: `mean(tilted_resonator_ep2_ap_purity) >= 0.94` & `mean(tilted_resonator_ep2_ap_purity - tilted_wavetrain_rj8_ep2_ap_purity) >= 0.50`
     - Plus direct head-to-head diagnostics against `e2e_w68_d67_rj8_unscaled` and `e2e_shift_wavetrain_only_rj8_clr`.

Overall verdict is `PASS` iff all `4/4` gates (`49/49` literal primary checks) pass simultaneously.
