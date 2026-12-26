# Formal Lean 4 Proof Packet — Experiment `R-J9` (`ChannelBalancedWaveSieve.lean`)

- **Tier:** `PROVEN (Lean 4)` (`19` public machine-checked declarations, `0 sorry`, standard Lean 4 axioms `[propext, Classical.choice, Quot.sound]` only)
- **Pinned Foundation Checkout:** `18f6765b378fb3f6eda61cf53f9e10a4984bac7b`

## Verification Command

```bash
python3 -B experiments/geometry_of_number/channel_balanced_wave_sieve_proof/check.py \
  --foundation /path/to/Foundation
python3 -B -O experiments/geometry_of_number/channel_balanced_wave_sieve_proof/check.py \
  --foundation /path/to/Foundation
```

## Proved Declarations

1. `channel_balanced_capital_equalizes_sparse_channels_and_dominates_drop` — Inverse-cardinality anonymous channel weights $w_o = \bar{N} / N_o > 0$ equalize per-channel capacity $N_o w_o = \bar{N}$ and prove that an $M$-channel crystal strictly dominates a warped $(M-1)$-channel configuration that drops sparse channel $o_{\mathrm{sparse}}$ whenever $(M-1)(\sigma_{\mathrm{warp}} - \sigma_{\mathrm{true}}) < \sigma_{\mathrm{true}}$, whereas unweighted sums ($w \equiv 1$) strictly prefer dropping $o_{\mathrm{sparse}}$ whenever $N_{o_{\mathrm{sparse}}} \sigma_{\mathrm{true}} < (\sum_{o \neq o_{\mathrm{sparse}}} N_o)(\sigma_{\mathrm{warp}} - \sigma_{\mathrm{true}})$.
2. `muGate_bounds_and_zero` — Smooth $C^\infty$ dilation gate bounds, symmetry, and zero-transparency.
3. `eWarp_zero_even_and_nonneg` — Multiplicative-transparent projective-warp energy $e_{\mathrm{warp}}(\lambda) = (1 - \mu(\lambda))^6 (\sinh(\lambda/2)/\lambda_c)^2$.
4. `gCap_bounds_flat_iff_and_antitone` — Autonomous capture gate $G_{\mathrm{cap}}(E) = (1 + E)^{-1} \in (0, 1]$, flatness iff $E = 0$, and strict warp-antitonicity.
5. `quadratic_lever_arm_warp_scaling_invariance` — Scaling $\lambda_{\mathrm{cap}}(W) = \lambda_{\mathrm{cap}, 0} (W_0 / W)^2$ makes the cumulative parabolic midpoint phase bow $\frac{1}{8}|\epsilon| W^2$ strictly invariant across all crystal sizes $W > 0$ and universally $< 1/2$ groove whenever $s_{\mathrm{ign}}\lambda_{\mathrm{cap}, 0} W_0^2 < 4$ (while unscaled $\lambda_{\mathrm{cap}, 0}$ grows strictly with $W^2$).
6. `cwGated_bounds_peak_iff_and_unconditional_torque` — Warp-gated optical-lattice site alignment $c_w(E, \phi) \in (-1, 1]$, peak iff $(E = 0 \land \cos\phi = 1)$, and unconditional positive warp-flattening torque across all phases.
7. `warp_gated_clr_subthreshold_darkness_and_self_ignition` — Foundation `CliffordCLR` sub-threshold washboard darkness when $E > (r_w - 4)/(r_w + 4)$ and shifted-nucleation lasing self-ignition once un-warped.
8. `warp_gated_tomlinson_monomodal_capture` — Unique monomodal origin capture $u_w = u_0$ whenever $\frac{1}{2} g_{\mathrm{sw}} G_{\mathrm{cap}}(E) K_{\mathrm{sum}} k_w^2 < \kappa_0$.
9. `fk_unit_phase_slip_turns_odd_primes_even_composite` — Every odd prime shifted by `+1` ($p + 1$) is composite and even, generating an exact logarithmic sum-frequency echo $\log 2 + \log m = \log(p + 1)$ ($m \ge 2$).
10. `channel_weighted_warp_gated_autonomous_ascent` — Continuous-time autonomous `MonotoneOn` free-capital ascent across `[T_auto, T_end]` for channel-weighted 8-sector Free Coherence Capital ($w_e \ge 0$) under unchanged shifted-nucleation `CliffordCLR` and state-damped positive origin mobility $\eta_{u_w}(\bar{K}_w) > 0$.
11. `bracketed_resonator_pull_in_isolates_shifted_medium_and_airy_detuning` — Two-stage wave-train-bracketed resonator-anchored medium-shift pull-in isolating active medium $\omega_2$ inside $(\hat{\omega}_{\mathrm{train}}(1 - \delta_{\mathrm{pull}}), \hat{\omega}_{\mathrm{train}}(1 + \delta_{\mathrm{pull}}))$ while strictly excluding stale pre-shift $\omega_1$, restoring unit Fabry–Pérot Airy transmittance $T_\gamma(2\pi d) = 1$ against wave-train detuning collapse $T_\gamma(\theta_{\mathrm{det}}) < 1 / (1 + M)$.
12. `blind_cloud_carrier_scale_cancellation` — Exact cancellation of unknown physical medium scale $\lambda_0 > 0$.
13. `sum_log_eq_log_prod_rj9` & `prod_eq_of_sum_log_eq_rj9` — Exact logarithmic list-product bridges.
14. `dmax_smooth_multi_bounce_horizon_iff_rj9` — Exact $D_{\max}$-smoothness multi-bounce horizon equivalence.
15. `horizon_expansion_rescues_intermediate_band` — Monotonicity under $D_1 \le D_2$ and exact rescue of intermediate-band composites.
16. `horizon_shift_53_to_67_concrete_witnesses` — Machine-checked Gate-4 witnesses `3599 = 59 × 61` and `5041 = 71 × 71`.
17. `dirichlet_sigma2_order_free_contraction_rj9` — Permutation invariance and strict $\sigma = 2$ contraction $< 1$.
18. `sign_test_holm_rank1_bounds_rj9` — Conservative `Nat.choose` $n = 24$ Holm–Bonferroni bounds.
