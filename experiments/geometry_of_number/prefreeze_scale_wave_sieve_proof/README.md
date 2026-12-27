# Formal Lean 4 Companion — Experiment `R-J10` (`PrefreezeScaleWaveSieve.lean`)

- **Epistemic Tier:** `PROVEN (Lean 4)` (`0 sorry`, standard axioms `[propext, Classical.choice, Quot.sound]` only)
- **Pinned `Foundation` Commit:** `18f6765b378fb3f6eda61cf53f9e10a4984bac7b`
- **Verified Declarations:** `22` theorems & lemmas in [`PrefreezeScaleWaveSieve.lean`](PrefreezeScaleWaveSieve.lean), machine-checked and receipt-locked in [`receipt.json`](receipt.json)

## Summary of Machine-Checked Declarations

1. **Pre-Freeze Fluid-Phase Channel Balancing (`Refinement 1`):**
   - `channel_balanced_capital_equalizes_sparse_channels_and_dominates_drop`: Inverse-cardinality channel weights $w_o = \bar{N}/N_o$ equalize per-channel capacity $N_o w_o = \bar{N}$ and prevent `(M - 1)`-channel sparse-multiplier collapse.
   - `prefreeze_fluid_vs_postfreeze_glass_lorentz_gradient`: Proves $\partial_\Delta c_e(\sigma, \Delta) = -\frac{4\sigma^2\Delta}{(\sigma^2+\Delta^2)^2}$, establishes that restoring force across macroscopic barrier $\Delta > 0$ achieves its unique global maximum $1/\Delta$ in the warm fluid phase ($\sigma = \Delta$), and proves strict quadratic glass-barrier suppression $< 4(\sigma_c/\Delta)^2 (1/\Delta)$ once cooling freezes $\sigma_c \ll \Delta$.
2. **Courant Optical-Stability & Rouse Acoustic-Unfolding Multi-Scale Invariance (`Refinement 2`):**
   - `courant_optical_stability_and_rouse_unfolding_scale_invariance`: Proves that under lattice-proportional kernel widths $\sigma(W) = \sigma_0(W_0/W)$ ($\kappa_{\mathrm{opt}}(W) \propto W^2$), quadratic mobility scaling $\eta_u(W) = \eta_0(W_0/W)^2$ keeps the explicit RK2 optical Courant product $dt\,\eta_u(W)\,\kappa_{\mathrm{opt}}(W)$ strictly invariant ($< 2$) across all $W > 0$ (whereas legacy $\eta_u^{\mathrm{leg}}(W) \propto W^{-1}$ grows linearly with $W$ and breaches $2$ above $W_{\mathrm{crit}}$), while quadratic Rouse horizon scaling $T(W) = T_0(W/W_0)^2$ keeps total acoustic chain-unfolding phase $\gamma_{\mathrm{Rouse}}(W)\,T(W)$ and dynamic range $\sigma_{\mathrm{hot}}(W)/\sigma_c(W)$ strictly invariant across $W$.
   - `quadratic_lever_arm_warp_scaling_invariance`, `muGate_bounds_and_zero`, `eWarp_zero_even_and_nonneg`, `gCap_bounds_flat_iff_and_antitone`, `cwGated_bounds_peak_iff_and_unconditional_torque`, `warp_gated_clr_subthreshold_darkness_and_self_ignition`, `warp_gated_tomlinson_monomodal_capture`, `fk_unit_phase_slip_turns_odd_primes_even_composite`, and `prefreeze_channel_weighted_stiff_damped_autonomous_ascent` (with both state-damped origin mobility and warp-stiffness-damped dilation mobility).
3. **Cancellation-Free Half-Angle Airy Law, Resonator Pull-In & Three-Rung Horizon (`D_max = 53 → 67 → 83`):**
   - `airy_half_angle_denominator_identity` ($1 - 2\gamma\cos\theta + \gamma^2 = (1-\gamma)^2 + 4\gamma\sin^2(\theta/2)$), `bracketed_resonator_pull_in_isolates_shifted_medium_and_airy_detuning`, `blind_cloud_carrier_scale_cancellation`, `sum_log_eq_log_prod_rj10`, `prod_eq_of_sum_log_eq_rj10`, `dmax_smooth_multi_bounce_horizon_iff_rj10`, `horizon_expansion_rescues_intermediate_band`, `three_rung_horizon_ladder_53_67_83_witnesses` (`3599 = 59 × 61`, `5041 = 71²`, `5183 = 71 × 73`, and blind `7921 = 89²`), `dirichlet_sigma2_order_free_contraction_rj10`, and `sign_test_holm_rank1_bounds_rj10`.

## Verification Command

```bash
python3 -B experiments/geometry_of_number/prefreeze_scale_wave_sieve_proof/check.py \
  --foundation <path-to-clean-foundation-checkout-at-18f6765b>
```
