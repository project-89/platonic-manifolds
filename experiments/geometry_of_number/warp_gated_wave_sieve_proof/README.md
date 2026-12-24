# Formal Lean 4 Proof Packet — Experiment `R-J8` (`WarpGatedWaveSieve.lean`)

- **Tier:** `PROVEN (Lean 4)` (`16` public machine-checked declarations, `0 sorry`, standard Lean 4 axioms `[propext, Classical.choice, Quot.sound]` only)
- **Pinned Foundation Checkout:** `18f6765b378fb3f6eda61cf53f9e10a4984bac7b`

## Verification Command

```bash
python3 -B experiments/geometry_of_number/warp_gated_wave_sieve_proof/check.py \
  --foundation /path/to/Foundation
python3 -B -O experiments/geometry_of_number/warp_gated_wave_sieve_proof/check.py \
  --foundation /path/to/Foundation
```

## Proved Declarations

1. `muGate_bounds_and_zero` — Smooth $C^\infty$ dilation gate bounds, symmetry, and zero-transparency.
2. `eWarp_zero_even_and_nonneg` — Multiplicative-transparent projective-warp energy $e_{\mathrm{warp}}(\lambda) = (1 - \mu(\lambda))^6 (\sinh(\lambda/2)/\lambda_c)^2$.
3. `gCap_bounds_flat_iff_and_antitone` — Autonomous capture gate $G_{\mathrm{cap}}(E) = (1 + E)^{-1} \in (0, 1]$, flatness iff $E = 0$, and strict warp-antitonicity.
4. `cwGated_bounds_peak_iff_and_unconditional_torque` — Warp-gated optical-lattice site alignment $c_w(E, \phi) \in (-1, 1]$, peak iff $(E = 0 \land \cos\phi = 1)$, and unconditional positive warp-flattening torque $K_w (3 + \cos\phi)/2 > 0$ for all phases $\phi \in \mathbb{R}$.
5. `warp_gated_clr_subthreshold_darkness_and_self_ignition` — Foundation `CliffordCLR` sub-threshold washboard darkness when $E > (r_w - 4)/(r_w + 4)$ ($\dot{K}_w < 0$ for all $\phi \in \mathbb{R}$) and shifted-nucleation lasing self-ignition once un-warped ($E = 0, \cos\phi = 1$).
6. `warp_gated_tomlinson_monomodal_capture` — Unique monomodal origin capture $u_w = u_0$ whenever $\frac{1}{2} g_{\mathrm{sw}} G_{\mathrm{cap}}(E) K_{\mathrm{sum}} k_w^2 < \kappa_0$.
7. `fk_unit_phase_slip_turns_odd_primes_even_composite` — Every odd prime shifted by `+1` ($p + 1$) is composite and even, generating an exact logarithmic sum-frequency echo $\log 2 + \log m = \log(p + 1)$ ($m \ge 2$).
8. `state_damped_warp_gated_autonomous_ascent` — Continuous-time autonomous `MonotoneOn` free-capital ascent across the zero-work window including live washboard self-ignition and state-damped positive origin mobility $\eta_{u_w}(\bar{K}_w) = \eta_0 / (1 + \gamma \bar{K}_w^2) > 0$.
9. `blind_cloud_carrier_scale_cancellation` — Exact cancellation of unknown physical medium scale $\lambda_0 > 0$ across blind unordered resonator-cloud carrier locking and crystal-to-cavity pulse excitation.
10. `sum_log_eq_log_prod_rj8` & `prod_eq_of_sum_log_eq_rj8` — Exact logarithmic list-product bridges.
11. `dmax_smooth_multi_bounce_horizon_iff_rj8` — Exact $D_{\max}$-smoothness multi-bounce horizon equivalence.
12. `horizon_expansion_rescues_intermediate_band` — Monotonicity under $D_1 \le D_2$ and exact rescue of intermediate-band composites ($p \le D_2$ with at least one prime factor $q > D_1$).
13. `horizon_shift_53_to_67_concrete_witnesses` — Machine-checked Gate-4 witnesses `3599 = 59 × 61` (invisible at $D_{\max} = 53$, rescued at $D_{\max} = 67$) and `5041 = 71 × 71` (invisible at $D_{\max} = 67$).
14. `dirichlet_sigma2_order_free_contraction_rj8` — Permutation invariance and strict $\sigma = 2$ contraction $< 1$.
15. `sign_test_holm_rank1_bounds_rj8` — Conservative `Nat.choose` $n = 24$ Holm–Bonferroni bounds.
