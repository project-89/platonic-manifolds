# Experiment R-J16 Protocol — CRT Invariant-Subspace Spectral Splitting, Archimedean Crack-Healing & the Classical Compression Wall on Living `CliffordCLR`

**Status:** Pre-registered protocol (locked prior to sealed confirmatory execution).  
**Evidence Tiers:**
- Formal companion ([`CrtInvariantCompressionWall.lean`](../crt_invariant_compression_wall_proof/CrtInvariantCompressionWall.lean), `10` declarations, `0 sorry`, `-DwarningAsError=true`, standard axioms `[propext, Classical.choice, Quot.sound]` only on `Foundation` `e62d4f1b58e6bcb5eed017b36a42bb85d20dd6e8`): **`PROVEN (Lean 4)`** under stated premises.
- Empirical study: pure finite-ring representation theory, closed-loop living coupled-oscillator dynamics (`Foundation` `CliffordCLR`, $dK/dt \neq 0$, $d\Phi/dt \neq 0$), finite-size spectral geometry, and provable model-reduction/compression obstruction testing. Zero neural networks, zero cryptographic or factor-recovery objectives, and zero claims toward asymptotic ensemble universality or proving the Riemann Hypothesis.

---

## 1. Strictly Disjoint Ring Splits (`45` Sealed Unseen Clocks Across Two Size Bands + Subgroup Control)

All **`45` sealed confirmatory rings** are strictly unseen with respect to both every prior spectral-clock bank in the repository (`R-J12`..`R-J15`, Artin witness ladder) and all `DEV` / exploratory development rings:

- **Sealed Band 1 (`10` balanced composites `N = p1*p2`, `p1 >= 17`, mean `N = 613.6`, mean pocket fraction `0.0827` + `10` size-matched `#orb = 1` irreducible primes, mean `q = 618.0`):**
  - Composites: `(19×23=437, 17×29=493, 17×31=527, 19×29=551, 19×31=589, 17×37=629, 17×41=697, 19×37=703, 17×43=731, 19×41=779)`
  - Matched irreducible primes (`#orb({2,3,5,7}) == 1`): `(467, 487, 491, 499, 659, 661, 701, 709, 733, 773)`
- **Sealed Band 2 (`10` balanced composites `N = p1*p2`, `p1 >= 23`, mean `N = 1355.6`, mean pocket fraction `0.0591` + `10` size-matched `#orb = 1` irreducible primes, mean `q = 1355.4`):**
  - Composites: `(23×41=943, 23×43=989, 23×47=1081, 23×53=1219, 23×59=1357, 23×61=1403, 23×67=1541, 23×71=1633, 23×73=1679, 29×59=1711)`
  - Matched irreducible primes (`#orb({2,3,5,7}) == 1`): `(941, 991, 1091, 1217, 1367, 1399, 1543, 1627, 1669, 1709)`
- **Sealed Reducible-Subgroup Prime Control (`5` unseen `#orb({2,3,5,7}) == 2` primes inside Band 2's size range, mean `q = 1243.4`):**
  - `(1009, 1129, 1201, 1319, 1559)` — on every one of these primes, all four generators `{2, 3, 5, 7}` are quadratic residues modulo `q`, splitting `Z_q \ {0}` into two equal `(q-1)/2` Fourier blocks.
- **Compression Window Alignment:**
  - Sealed confirmatory compression dimension **`M = 25`** (`B = 12`, low-frequency Fourier window `k ∈ {-12..+12}`): satisfies BOTH `(a_max + 1) * B = 8 * 12 = 96 < 437 <= N` (Theorem 4 exact wrap-blindness premise on `45/45` clocks) AND `B = 12 < 17 <= min(p1)` (Theorem 6 exact spatial Nyquist wall premise on `20/20` composites).
- **`DEV --smoke` Split (`26` rings, 100% disjoint from all `45` sealed rings):**
  - `DEV` Band 1 (`6` composites `143..253` + `6` `#orb=1` primes `149..257`), `DEV` Band 2 (`6` composites `299..391` + `6` `#orb=1` primes `293..389`), `DEV` Reducible Primes `(311, 719)` (`#orb = 2`), compression dimension **`M = 15`** (`B = 7`: `8 * 7 = 56 < 143` and `7 < 11 <= min(p1)`).

All Mann–Whitney AUROC comparisons use standard exact tie-averaged AUROC (`mean(x > y) + 0.5 * mean(x == y)`).

---

## 2. Four Pre-Registered Gates (`44` Deterministic Checks)

### Gate 1 — Formal Spot Checks & Autonomous Metriplectic $J+M$ ODE (`12` checks)
- Spot-check all 8 finite-ring algebraic & compression-obstruction theorems directly to machine precision:
  1. `g1_gcd_and_crt_partition`: exact `gcd((a*k)%N, N) == gcd(k, N)` and exact 4-block partition & pocket-fraction bound (`<= 1e-13`).
  2. `g1_dft_weyl_and_zero_offblock`: exact unitary DFT conjugation `(F^H W_a F)_{k',k}` (`err <= 1e-11`) and zero off-stratum leakage (`<= 1e-11`) on `N ∈ {143, 187, 221}`.
  3. `g1_low_freq_wrap_blindness`: exact low-frequency Fourier magnitude-graph invariance (`max || |Q_f^H W_a Q_f|(143) - |Q_f^H W_a Q_f|(149) ||_F <= 1e-11` for `M = 15`, `a ∈ {2, 3, 5, 7}`).
  4. `g1_unit_krylov_pocket_exclusion`: exact zero zero-divisor pocket norm (`<= 1e-11`) for `H_pure^m cos(2πx/N)` across `m = 0..10` on `N ∈ {143, 187}`.
  5. `g1_nyquist_wall_and_smooth_bridge`: exact `min_nonzero_zd_freq == min(p1, p2) > B` AND turning on `amp = 0.1` smooth `{1, 4, 7}` harmonic potential (`ortho_smooth_potential(143, amp=0.1)`) produces strictly positive Fourier off-block leakage (`> 1e-2`).
  6. `g1_prime_coset_split_zero_leak`: exact zero quadratic-residue vs. non-residue Fourier off-block leakage (`<= 1e-11`) on `#orb = 2` prime `q = 311`.
- Coupled autonomous Cayley-midpoint $J+M$ ODE (`N ∈ {11, 23, 35}`, seeds `[2300001..2300003]` confirm / `[2300901..2300903]` smoke; audits `F_M(K) = sum [c_e log I_0(K_e) - K_e^2/r]` primitive balance `dF_M/dt = sum clrDrift^2 / eta`): `3` scales present, structural `work_auto == 0.0`, `norm_drift <= 1e-13`, `k_min > 0`, `min_df_m >= 0`, `bal_quarter <= 1e-5`, `bal_prod <= 2e-4`, `refine_k <= 0.30`, `refine_psi <= 0.30`, deterministic rerun `restore_diff == 0.0` (`6` checks).

### Gate 2 — Full-Clock CRT Invariant-Subspace Spectral Splitting, Living Back-Action & $O(1/\sqrt{N})$ Shrinkage (`45` Sealed Clocks, `12` checks)
- Evolve the 4-generator pure chiral Weyl living lattice (`W_2, W_3, W_5, W_7`, `V = 0`) simultaneously in `(K(t), Phi(t))` from `step = 0` (`K_0 = 0.25`, unbiased seeded `Phi_0 = ±0.04 / sqrt(N)`, `r_eff = 6.7`, `eta = 1.5`, `dt = 0.12`, `240` steps, `16` exact adaptive-bandwidth Hellmann–Feynman `+S_spec` back-action updates every `15` steps, `lr_phi = 18.0 / N`, stiffness `mu = 0.08`, clip `0.06`):
  1. `g2_composite_zero_offblock_leakage`: `max(offblock_leak) <= 1e-11` across all `20/20` composites (`12/12` smoke).
  2. `g2_living_dynamics_alive_and_chiral`: `min(k_mean) >= 1.0`, `min(trs_break) >= 1.0`, `max(herm_err) <= 1e-13`, `min_unfolded_diff > 0` across all `45` clocks (`26` smoke).
  3. `g2_composite_unit_block_is_gue`: isolated composite unit block `V_×` (`dim = (p1-1)(p2-1)`) achieves `mean(r_Vx) >= 0.575` AND `mean(r_Vx) > mean(r_full_comp) + 0.015` (confirming the unit block itself is GUE-like and the crack arises strictly from superimposing the `p1 - 1` and `p2 - 1` zero-divisor pockets).
  4. `g2_full_clock_s_spec_separates`: Band 1 `AUROC(S_spec: prime > comp) >= 0.90` (`>= 0.85` smoke), pooled `AUROC >= 0.88` (`>= 0.85` smoke), AND pooled `mean(S_spec_p) - mean(S_spec_c) >= 0.035`.
  5. `g2_full_clock_p25_separates`: Band 1 `AUROC(P25: comp > prime) >= 0.90` (`>= 0.85` smoke), pooled `AUROC >= 0.88` (`>= 0.85` smoke), AND pooled `mean(P25_c) - mean(P25_p) >= 0.015`.
  6. `g2_full_clock_sigma2_separates`: Band 1 `AUROC(Sigma2: comp > prime) >= 0.88` (`>= 0.83` smoke), pooled `AUROC >= 0.85` (`>= 0.83` smoke), AND pooled `mean(Sigma2_c) - mean(Sigma2_p) >= 0.12`.
  7. `g2_full_clock_r_separates`: Band 1 `AUROC(<r>: prime > comp) >= 0.85` (`>= 0.80` smoke), pooled `AUROC >= 0.80`, AND pooled `mean(r_p) - mean(r_c) >= 0.020`.
  8. `g2_band2_pocket_fraction_smaller`: `mean_pock(Band 2) < 0.78 * mean_pock(Band 1)` (`< 0.88` smoke).
  9. `g2_crack_shrinks_with_size_s_spec`: `delta_S_spec(Band 2) < delta_S_spec(Band 1)` (the full-clock `S_spec` gap itself shrinks as `N` grows from Band 1 to Band 2).
  10. `g2_crack_shrinks_with_size_p25`: `delta_P25(Band 2) < delta_P25(Band 1)` (the full-clock short-gap excess shrinks with `N`).
  11. `g2_reducible_primes_stronger_crack_r`: `#orb = 2` reducible primes yield `mean(r_red) <= 0.49` AND `mean(r_red) < mean(r_comp) - 0.03`.
  12. `g2_reducible_primes_stronger_crack_s_spec`: `mean(S_spec_red) < mean(S_spec_comp) - 0.03` AND exact zero QR/NQR Fourier coset leakage `<= 1e-11` on all reducible primes.

### Gate 3 — Archimedean Crack-Healing Phase Transition (`40` Sealed Clocks × `5` Amplitudes + Full Living Endpoint, `8` checks)
- Sweep smooth orthogonal harmonic potential amplitude `amp ∈ (0.00, 0.02, 0.08, 0.25, 1.05)` (`V(x) = amp * ortho_smooth_potential(N, 1.0)`) using each clock's own Gate 2 living equilibrium `(K*, Phi*)` (plus a full fresh closed-loop living `(K(t), Phi(t))` run at `amp = 1.05` on all `20` Band 1 clocks, `360` steps / `30` updates every `12` steps):
  1. `g3_zero_amp_offblock_leak_zero`: `max(offblock_leak(0.00)) <= 1e-11` on all `20` composites.
  2. `g3_positive_amp_activates_fourier_bridge`: `min(offblock_leak(amp)) > 0` for every `amp > 0`, and `mean_leak(0.02) < mean_leak(0.08) < mean_leak(0.25) < mean_leak(1.05)`.
  3. `g3_amp0_strong_separation`: at `amp = 0.00`, pooled `AUROC(S_spec) >= 0.88` (`>= 0.85` smoke) AND `AUROC(Sigma2) >= 0.85` (`>= 0.83` smoke).
  4. `g3_amp105_heals_s_spec_to_chance`: at `amp = 1.05`, pooled `|AUROC(S_spec) - 0.50| <= 0.18` (`<= 0.24` smoke) AND `|mean(S_spec_p) - mean(S_spec_c)| <= 0.020`.
  5. `g3_amp105_heals_sigma2_to_chance`: at `amp = 1.05`, pooled `|AUROC(Sigma2) - 0.50| <= 0.18` (`<= 0.24` smoke) AND `|mean(Sigma2_c) - mean(Sigma2_p)| <= 0.08`.
  6. `g3_amp105_heals_r_to_chance`: at `amp = 1.05`, pooled `|AUROC(<r>) - 0.50| <= 0.18` (`<= 0.24` smoke) AND `|mean(r_p) - mean(r_c)| <= 0.020`.
  7. `g3_healing_gap_monotone_drop`: `gap_S_spec(0.00) > gap_S_spec(0.08) > gap_S_spec(1.05)` AND `abs(gap_S_spec(1.05)) <= 0.25 * gap_S_spec(0.00)`.
  8. `g3_full_living_amp105_heals_crack`: fresh full closed-loop living `(K(t), Phi(t))` at `amp = 1.05` on Band 1 stays alive (`min(K*) >= 1.50`, `min(trs) >= 2.0`), pushes both primes and composites into GUE-like chaos (`mean(r_p) >= 0.575`, `mean(r_c) >= 0.575`), and welds the crack shut (`|AUROC(S_spec) - 0.50| <= 0.22` [smoke `<= 0.28`], `|mean(S_spec_p) - mean(S_spec_c)| <= 0.030`).

### Gate 4 — The Classical Compression Wall on Alive Compressed `CliffordCLR` Lattices (`40` Sealed Clocks × `5` Compression Modes at Maximal Crack `V = 0` + Band-1 Resolution Sweep, `12` checks)
- At maximal full-clock crack (`V = 0`), project the 4 Weyl generators `W_a` into `M × M` compressed coordinates (`M = 25` confirm, `M = 15` smoke), renormalize each projected generator to unit per-mode norm `||U_c||_F^2 = M` (matching full-space unitaries so the compressed lattice is never artificially starved), and evolve living `(K(t), Phi(t))` (`r_eff_comp = 40.0`, `eta = 1.5`, `dt = 0.12`, `300` steps, `25` adaptive-bandwidth Hellmann–Feynman `+S_spec` back-action updates) across **5 classical compression lenses**:
  1. `fourier`: Low-frequency Fourier modes `k ∈ {-B..+B}` (`M = 2B + 1`).
  2. `krylov_smooth`: Unit-frequency Krylov subspace generated from `cos(2πx/N)` (`k = ±1`).
  3. `block`: Maxwell coarse spatial block averaging (`M` contiguous blocks on `Z_N`).
  4. `krylov_e1`: Localized position-space Krylov subspace generated from `|1>`.
  5. `haar`: Deterministic seeded Haar random isometric shadow `Q ∈ C^{N × M}`.
- Plus a Band-1 **Resolution-Scale Sweep** (`M ∈ (15, 25, 45, 95)` vs. Full `N` on `krylov_e1` and `block` fixed-angle `S_spec`) archived transparently in `summary.json` for visual diagnosis of where resolution turns on.
- **12 Pre-Registered Gate 4 Checks:**
  1. `g4_all_compressed_living_lattices_alive`: `min(k_mean) >= 0.50` AND `min(||Phi_end - Phi_0||_2) >= 0.01` across all `5` compressed living modes on all `40` clocks (proving zero artificial bond starvation and active spectral back-action in basis-invariant coordinates!).
  2. `g4_fourier_exact_magnitude_wrap_blindness`: `max_mag_graph_diff <= 1e-11` across all `40` clocks (confirming exact Theorem 4 wrap-blindness empirically).
  3. `g4_fourier_living_hits_wall`: pooled `|AUROC(S_spec) - 0.50| <= 0.18` (`<= 0.24` smoke) AND `|AUROC(k_mean) - 0.50| <= 0.18` (`<= 0.24` smoke) AND `|AUROC(r) - 0.50| <= 0.18` (`<= 0.24` smoke).
  4. `g4_krylov_smooth_exact_zero_pocket_overlap`: `max(pocket_overlap) <= 1e-11` across all `20` composites (confirming exact Theorem 5 unit-frequency pocket exclusion empirically).
  5. `g4_krylov_smooth_living_hits_wall`: pooled `|AUROC(S_spec) - 0.50| <= 0.18` (`<= 0.24` smoke) AND `|AUROC(r) - 0.50| <= 0.18` (`<= 0.24` smoke).
  6. `g4_block_nyquist_wall_verified`: every composite satisfies `B < min(p1, p2)` AND pooled `block` living `|AUROC(S_spec) - 0.50| <= 0.18` (`<= 0.24` smoke) AND `|AUROC(r) - 0.50| <= 0.18` (`<= 0.24` smoke).
  7. `g4_krylov_e1_living_hits_wall`: pooled `krylov_e1` living `|AUROC(S_spec) - 0.50| <= 0.18` (`<= 0.24` smoke) AND `|AUROC(r) - 0.50| <= 0.18` (`<= 0.24` smoke).
  8. `g4_haar_living_hits_wall`: pooled `haar` living `|AUROC(S_spec) - 0.50| <= 0.18` (`<= 0.24` smoke) AND `|AUROC(r) - 0.50| <= 0.18` (`<= 0.24` smoke).
  9. `g4_full_beats_every_compressed_mode_s_spec`: full-clock `AUROC(S_spec)` exceeds EVERY single compressed mode's symmetric `max(AUROC, 1 - AUROC)` by at least `+0.18` (`+0.12` smoke).
  10. `g4_full_beats_every_compressed_mode_r`: full-clock `AUROC(<r>)` exceeds EVERY single compressed mode's symmetric `max(AUROC, 1 - AUROC)` by at least `+0.12` (`+0.08` smoke).
  11. `g4_band2_compressed_uniformly_null`: on Band 2 (`N ~ 1356`, `M / N ~ 0.018`), every compressed mode's `S_spec` `|AUROC - 0.50| <= 0.22` (`<= 0.28` smoke).
  12. `g4_resolution_sweep_wall_to_full_lift`: on the Band 1 resolution sweep, `M = 25` (`M = 15` smoke) `krylov_e1` & `block` stay inside `|AUROC(S_spec) - 0.50| <= 0.22` (`<= 0.28` smoke) while Full `N` achieves `AUROC(S_spec) >= 0.90` (`>= 0.85` smoke).
