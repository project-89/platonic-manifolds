# Lean 4 Formal Companion — Experiment `R-J22` (`large_scale_so_uncloaking_proof`)

- **Evidence Tier:** `PROVEN (Lean 4)` under stated mathematical premises (`0 sorry`, `-DwarningAsError=true`, axioms strictly `⊆ [propext, Classical.choice, Quot.sound]`, `Foundation` commit `73607b2f2ac580a25e2201ce3f4fbbdd2562142a` with exact pinned SHA-256 verification on all 10 upstream files).
- **Source:** [LargeScaleSOUncloaking.lean](LargeScaleSOUncloaking.lean) · **Receipt:** [receipt.json](receipt.json) · **Checker:** [check.py](check.py).

## 6 Kernel-Verified Declarations

1. `spectral_rank_overflow_obstruction_and_local_gauge_freedom` — Proves the exact fixed-rank spectral obstruction (Bessel / Eckart–Young subspace trace bound `E_cap ≤ k`, unrecovered fraction `≥ 1 - k / (C D)`, pigeonhole component degradation, and two-band spectral occlusion `E(Sᶜ) ≤ k - E(S)` with `E(S) = k ⇒ E(Sᶜ) = 0`), contrasted with zero-rank-cap simultaneous exact local `SO(D)` gauge lock (`c_e = 1` on every intra-component edge across arbitrarily many components `C` regardless of degree heterogeneity; fixed-point capacity, finite-time convergence from random start is empirical).
2. `so_d_clutter_variance_concentration_and_bbp_contrast` — Proves exact `1 / D²` Haar-isotropic trace-alignment variance, `d_c / D²` clutter-sum variance, and `‖X‖_F² / D³` projected torque variance giving linear `(d_c / (d_s² D)) (K_c / K_s)²` single-mode tangent deflection scaling, contrasted with `D`-independent algebraic spiked-model clearance `(d_s - √(d_c - 1))² / d_s > 0` and the algebraic BBP-type overlap surrogate `1 - (d_c - 1) / d_s²` (`13/36` at `3D 4×`, `7/36` at `3D 5×`; exact Kesten–McKay regular-graph eigenvector overlaps differ slightly, and finite-`N` spin-glass thresholds are empirical).
3. `girth6_diamond_111_zero_short_cycles_and_cleavage_stability` — Proves exact girth `≥ 6` (`n_3 = n_4 = n_5 = 0`, zero triangles, zero 4-cycles, zero 5-cycles) on the 3D `(111)`-cleavage Lonsdaleite diamond for all `L_k ≥ 1, L_1 ≥ 3, L_2 ≥ 3` (proving both one-pass triangle holonomy and one-pass 4-cycle/square holonomy have zero buried structural loops, while 6-cycle holonomy remains active), paired with `(111)` cleavage (`d_seam = 3`, `3 β > 1` strictly unstable antipodal trap at `β = 7/20 = 0.35`) vs. `(100)` cleavage (`d_seam = 2`, `2 β < 1` strictly locally stable trap).
4. `post_pulse_exponential_residual_decay_and_ascent` — Proves exact autonomous post-pulse `SO(D) × ℝ_+^M` `CliffordMotherPrimitive + Foundation.CLR` Free-Capital ascent `dF_mat / dt ≥ 0` (zero permanent floor), subcritical exponential decay `K(t) ≤ (β K*) exp(-γ t)`, and exact squaring of exponential suppression when doubling `T_2 → 2 T_2` (`exp(-γ (2 T_2)) = (exp(-γ T_2))² < exp(-γ T_2)`).
5. `surface_area_rim_leak_scaling_and_interior_leaf_shield` — Proves strict monotonicity of open-rim capture probability `1 - (1 - p)^A` in rim surface area `A` together with the exact Bernoulli union bound `1 - (1 - p)^A ≤ A p`, proves unpinned degree-1 detached rim/seam leaves carry identically zero harmonic current under interior-port electrodes, and proves rigid antipodal multi-site shard destabilization whenever `b_ext β > w_cap`.
6. `foundation_clifford_clr_anchor_rj22` — Direct `Foundation` (`73607b2f`) anchor bundling `Bessel.R0_lt_half`, `U(1)` `JointCoherenceAscent`, `SettledLattice`, `MaxwellOrganogenesisAndScaleLaws`, `CliffordMotherPrimitive` (`U(1)` + `SU(2)`), and Rung-2 Module 92 (`AdaptiveMetaOscillatorCoarseGrainingAndScaleHandoff`).

## Verification

```bash
python3 -B -O experiments/geometry_of_number/large_scale_so_uncloaking_proof/check.py \
  --foundation /path/to/foundation
```
