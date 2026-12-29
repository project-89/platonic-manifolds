# Formal Lean 4 Companion — Experiment `R-J11` (`ConvexCaptureWaveSieve.lean`)

- **Epistemic Tier:** `PROVEN (Lean 4)` (`0 sorry`, standard axioms `[propext, Classical.choice, Quot.sound]` only)
- **Pinned `Foundation` Commit:** `18f6765b378fb3f6eda61cf53f9e10a4984bac7b`
- **Verified Declarations:** `25` theorems & lemmas in [`ConvexCaptureWaveSieve.lean`](ConvexCaptureWaveSieve.lean), machine-checked and receipt-locked in [`receipt.json`](receipt.json)

## Summary of Machine-Checked Declarations

1. **Metallurgical Defect-Healing Convex Re-Annealing & Pre-Freeze Fluid Channel Balancing (`Organ 1`):**
   - `defect_healing_reanneal_convex_unfolding_and_renucleation` (**New in `R-J11`**): Proves $\partial_\Delta V_\sigma(\Delta) = \frac{4\sigma^2\Delta}{(\sigma^2+\Delta^2)^2}$ and $\partial_\Delta^2 V_\sigma(\Delta) = \frac{4\sigma^2(\sigma^2 - 3\Delta^2)}{(\sigma^2+\Delta^2)^3}$; establishes strict Hookean convexity ($V_\sigma''(\Delta) > 0 \iff 3\Delta^2 < \sigma^2$, eliminating spinodal seam-folding) versus cold spinodal softening ($\sigma_c^2 < 3\Delta^2 \implies V_{\sigma_c}''(\Delta) < 0$); proves cold dead-bond trapping at $K = 0$ ($\sigma_c < \Delta \implies \dot{K}(0) < 0$) versus warm shifted-CLR re-nucleation ($(r_e + 4)\Delta^2 < (r_e - 4)\sigma_{\mathrm{heal}}^2 \implies c_e > 4/r_e \land \dot{K}(0) > 0$); and proves $C^1$ zero-work boundary smoothness ($w(0) = w(t_{\mathrm{bell}}) = 0$, $w'(0) = w'(t_{\mathrm{bell}}) = 0$) of the $\sin^2(\pi t / t_{\mathrm{bell}})$ re-annealing bell.
   - `channel_balanced_capital_equalizes_sparse_channels_and_dominates_drop` and `prefreeze_fluid_vs_postfreeze_glass_lorentz_gradient`.
2. **Courant Optical-Stability, Rouse Acoustic-Unfolding & Warp-Gated Capture (`Organ 1 Multi-Scale`):**
   - `courant_optical_stability_and_rouse_unfolding_scale_invariance`, `quadratic_lever_arm_warp_scaling_invariance`, `muGate_bounds_and_zero`, `eWarp_zero_even_and_nonneg`, `gCap_bounds_flat_iff_and_antitone`, `cwGated_bounds_peak_iff_and_unconditional_torque`, `warp_gated_clr_subthreshold_darkness_and_self_ignition`, `warp_gated_tomlinson_monomodal_capture`, `fk_unit_phase_slip_turns_odd_primes_even_composite`, and `prefreeze_channel_weighted_stiff_damped_autonomous_ascent`.
3. **High-Finesse Fabry–Pérot Airy Blind Carrier Phase-Lock Polishing, Sum-Frequency Coherence & Three-Rung Horizon (`Organ 2`):**
   - `airy_zero_dc_phase_lock_derivative_and_defect_extinction` (**New in `R-J11`**): Proves $\partial_\theta \widetilde{\mathcal{A}}_\gamma(\theta) = -\frac{(1-\gamma)(1-\gamma^2)\sin\theta}{((1-\gamma)^2 + 4\gamma\sin^2(\theta/2))^2}$, integer-harmonic lock $\widetilde{\mathcal{A}}_\gamma(2\pi d) = 1$ with zero gradient, strict restoring phase-lock sign, and strict Foundation `CliffordCLR` extinction ($\widetilde{\mathcal{A}}_\gamma(\theta) \le 0$, $\dot{K} < 0$) of every non-integer defect resonator satisfying $\cos\theta \le \gamma$.
   - `sum_frequency_carrier_wobble_phase_coherence_bound` (**New in `R-J11`**): Proves additive log-offset cancellation at $m = 1$ vs. residual non-cancellation $-(m - 1)\Delta u$ on $m$-factor sum-frequency composites ($m \ge 2$), exact two-sided phase-loss bound $0 \le 1 - \cos\varphi \le \frac{1}{2}\varphi^2$, and $1/\kappa^2$ quadratic high-frequency phase-loss suppression when Airy polishing tightens $|\Delta u_{\mathrm{pol}}| \le |\Delta u_{\mathrm{raw}}|/\kappa$.
   - `airy_half_angle_denominator_identity`, `bracketed_resonator_pull_in_isolates_shifted_medium_and_airy_detuning`, `blind_cloud_carrier_scale_cancellation`, `sum_log_eq_log_prod_rj11`, `prod_eq_of_sum_log_eq_rj11`, `dmax_smooth_multi_bounce_horizon_iff_rj11`, `horizon_expansion_rescues_intermediate_band`, `three_rung_horizon_ladder_53_67_83_witnesses` (`3599, 5041, 5183, 7921`), `dirichlet_sigma2_order_free_contraction_rj11`, and `sign_test_holm_rank1_bounds_rj11`.

## Verification Command

```bash
python3 -B experiments/geometry_of_number/convex_capture_wave_sieve_proof/check.py \
  --foundation <path-to-clean-foundation-checkout-at-18f6765b>
```
