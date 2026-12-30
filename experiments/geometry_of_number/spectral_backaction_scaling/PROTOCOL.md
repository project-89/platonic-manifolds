# Experiment R-J15 Protocol — Universal Finite-Size Chiral Scaling Collapse & Closed-Loop Spectral Back-Action on Living `CliffordCLR`

**Status:** Pre-registered protocol (locked prior to sealed confirmatory execution).  
**Evidence Tiers:**
- Formal companion ([`SpectralBackactionScaling.lean`](../spectral_backaction_scaling_proof/SpectralBackactionScaling.lean), `10` declarations, `0 sorry`, standard axioms `[propext, Classical.choice, Quot.sound]` only on `Foundation` `e62d4f1b58e6bcb5eed017b36a42bb85d20dd6e8`): **`PROVEN (Lean 4)`** under stated premises.
- Empirical study: pure finite-ring representation theory, closed-loop living coupled-oscillator dynamics (`Foundation` `CliffordCLR`, $dK/dt \neq 0$, $d\Phi/dt \neq 0$), and finite-size deterministic random-matrix spectral scaling. Zero neural networks, zero random matrix draws, zero cryptographic objectives, and zero claims toward asymptotic ensemble universality or proving the Riemann Hypothesis.

---

## 1. Strictly Disjoint Prime Splits (`1 : 1.78 : 3.42` Geometric Dimension Ladder)

All **`36` sealed confirmatory primes** are strictly virgin across the entire repository — 100% disjoint from `DEV` (`<= 173`), the Artin witness ladder (`{3, 7, 23, 71, 311, 479}`), `R-J12` (`251`), `R-J13` `EXTRA_CLOCK_POOL` (`11..199`), `R-J13` confirmatory (`307..397`), and `R-J14` confirmatory (`503..653`):

- **Sealed Octave 1 (`12` primes, exact mean `q = 245.0`, `sqrt(q) ~ 15.65`):**
  `(211, 223, 227, 229, 233, 239, 241, 257, 263, 269, 271, 277)`
- **Sealed Octave 2 (`12` primes, exact mean `q = 435.5`, `sqrt(q) ~ 20.87`, `1.78x` Octave 1):**
  `(401, 409, 419, 421, 431, 433, 439, 443, 449, 457, 461, 463)`
- **Sealed Octave 3 (`12` primes, exact mean `q = 839.0`, `sqrt(q) ~ 28.97`, `3.42x` Octave 1):**
  `(809, 811, 821, 823, 827, 829, 839, 853, 857, 859, 863, 877)`
- **DEV Smoke Split (`18` small primes strictly in `[67..173]`, spanning `2.15x` across 3 bands, disjoint from all sealed primes `>= 211`):**
  - `DEV_OCT1 = (67, 71, 73, 79, 83, 89)`, `DEV_OCT2 = (97, 101, 103, 107, 109, 113)`, `DEV_OCT3 = (149, 151, 157, 163, 167, 173)`.
  - Note: `DEV` primes overlap prior `DEV`/exploratory ranges for development/smoke calibration only; all `36` sealed confirmatory primes are strictly unseen repository-wide.

All deterministic pairwise bank comparisons (`deterministic_bank_gt`) count a win when `a - b > 1e-12`, a loss when `a - b < -1e-12`, and a tie otherwise (`tie_tol = 1e-12`).

---

## 2. Four Pre-Registered Gates (`49` Deterministic Checks)

### Gate 1 — Formal Spot Checks & Autonomous Metriplectic $J+M$ ODE (`12` checks)
- Spot-check all formal first laws to machine precision: `{1, 4, 7}` dilation orthogonality (`<= 1e-13`), smooth shift-commutator envelope, closed-loop scalar homeostasis sign & unique positive resting equilibrium residual (`<= 1e-12`), exact two-level TRS critical point (`|dS/dphi(0)| <= 1e-12`) separated from second-derivative curvature (`|d2S/dphi2(0) - curv_exact| <= 1e-6`, Mexican-hat threshold `curv > mu`), intensive `S_spec` shift/permutation invariance (`<= 1e-13`), exact Pandey–Mehta `Lambda(q, lam/sqrt(q))` constancy (`<= 1e-13`) and wrong-exponent drift, cross-octave collapse dispersion zero (`<= 1e-28`) & gap lower bound (`>= delta^2 / (6 G)`), full 3-generator Adelic Hamiltonian symmetries (`err <= 1e-13`, computational-basis transpose break `>= 1.0`), and Wigner-surmise short-gap ordering.
- Coupled autonomous Cayley-midpoint $J+M$ ODE (`q ∈ {11, 23, 31}`, seeds `[2200001..2200003]` confirm / `[2200901..2200903]` smoke; audits the `F_M(K) = sum [c_e log I_0(K_e) - K_e^2/r]` primitive balance `dF_M/dt = sum clrDrift^2 / eta`): `work_auto == 0.0` (structural in the autonomous update), `norm_drift <= 1e-13`, `bal_quarter <= 1e-5`, `bal_prod <= 2e-4`, `refine_k <= 0.30`, `refine_psi <= 0.30`, `restore_diff == 0.0`, `k_min > 0`, `min_df_m >= 0`.

### Gate 2 — Universal Finite-Size Pandey–Mehta Chiral Twist-Scaling Collapse (`36` Unseen Primes Across 3 Octaves, `12` checks)
- Directly tests the post-hoc `R-J14` hypothesis `Phi_c(q) ~ 1 / sqrt(q)` on **TWO independent deterministic potentials**:
  1. **Potential A (`canonical`):** Bit-exact `R-J13`/`R-J14` `canonical_arithmetic_potential(q)` (`cos(2 pi x^2/q) + 0.60 sin(2 pi x^3/q) + 0.35 (x|q)`) at `K_w = 2.478607620897442` (direct continuation of `R-J14`).
  2. **Potential B (`ortho_smooth`):** Smooth orthogonal `{1, 4, 7}` harmonic potential (`amp = 1.05`, harmonic weights `(1.00, 0.80, 0.55)`) at its own closed-loop equilibrium `K_w` (`r_eff = 6.7`, `450` steps).
- **Three Competing Scaling Schedules** (anchored identically at the Octave 2 mean dimension `q_mid = 435.5` so all three schedules coincide at `q = q_mid` and separate cleanly across Octaves 1 and 3; cross-octave collapse `RMSE` and midpoint gaps are evaluated on the **baseline-subtracted chiral transition curve** `Delta<r>_o(lam) = <r>_o(lam) - <r>_o(0)` over the 4 nonzero active ramp points `lam ∈ (0.30, 0.65, 1.15, 2.00)` so finite-size GOE baseline jitter cancels cleanly):
  - **Rescaled Pandey–Mehta (`alpha = 0.5`):** `Phi_scale(q) = lam / sqrt(q)` for `lam ∈ (0.0, 0.30, 0.65, 1.15, 2.00, 4.00)`.
  - **Bare Fixed Angle (`alpha = 0.0`):** `Phi_scale(q) = lam / sqrt(q_mid)` (constant across octaves).
  - **Linear Scaling (`alpha = 1.0`):** `Phi_scale(q) = lam * sqrt(q_mid) / q` (over-corrects by `1 / q`).
- **12 Pre-Registered Checks (each evaluated across all 3 octaves, zero random draws):**
  1. `g2_canon_rescaled_monotone_ramp`: pooled 36-prime mean `<r>` strictly increases across all 5 active ramp points `r(0.0) < r(0.30) < r(0.65) < r(1.15) < r(2.00)` AND `r(4.00) ∈ [0.575, 0.625]`.
  2. `g2_ortho_rescaled_monotone_ramp`: identical strict 5-point ramp ordering + GUE saturation `[0.575, 0.625]` on Potential B.
  3. `g2_canon_collapse_beats_bare`: cross-octave active-ramp `RMSE(alpha=0.5) < RMSE(alpha=0.0)` on Potential A (ratio `<= 0.75` confirm / `<= 1.0` smoke).
  4. `g2_canon_collapse_beats_linear`: `RMSE(alpha=0.5) < RMSE(alpha=1.0)` on Potential A (ratio `<= 0.75` confirm / `<= 1.0` smoke).
  5. `g2_ortho_collapse_beats_bare`: `RMSE(alpha=0.5) < RMSE(alpha=0.0)` on Potential B (ratio `<= 0.75` confirm / `<= 1.0` smoke).
  6. `g2_ortho_collapse_beats_linear`: `RMSE(alpha=0.5) < RMSE(alpha=1.0)` on Potential B (ratio `<= 0.75` confirm / `<= 1.0` smoke).
  7. `g2_canon_collapse_rmse_tight`: `RMSE(alpha=0.5) <= 0.012` confirm (`<= 0.025` tiny-q smoke) on Potential A.
  8. `g2_ortho_collapse_rmse_tight`: `RMSE(alpha=0.5) <= 0.012` confirm (`<= 0.025` tiny-q smoke) on Potential B.
  9. `g2_bare_oct3_saturates_earlier_than_oct1`: on the active midpoint `lam = 0.65` under bare fixed angle (`alpha = 0`), Octave 3 strictly exceeds Octave 1 (`Delta_oct3 - Delta_oct1 >= 0.012` confirm / `> 0.0` smoke) on BOTH potentials.
  10. `g2_linear_oct1_exceeds_oct3`: on `lam = 0.65` under linear scaling (`alpha = 1`), Octave 1 strictly exceeds Octave 3 (`Delta_oct1 - Delta_oct3 >= 0.012` confirm / `> 0.0` smoke) on BOTH potentials.
  11. `g2_micro_exponent_brackets_half_canon`: direct microscopic Pandey–Mehta log-log regression of bulk eigenbasis `<|m|A|m+1>|^2 / Delta^2 ~ q^(2 * alpha_micro)` across all clocks yields `alpha_micro ∈ [0.40, 0.60]` confirm (`[0.35, 0.65]` smoke) on Potential A (macroscopic interpolated `Phi_half` exponent also reported as a companion diagnostic).
  12. `g2_micro_exponent_brackets_half_ortho`: identical direct microscopic exponent check `alpha_micro ∈ [0.40, 0.60]` confirm (`[0.35, 0.65]` smoke) on Potential B.

### Gate 3 — True Closed-Loop Live Heisenberg Purification & Negative-Feedback Homeostasis (`36` Unseen Primes, `11` checks)
- Initialize 6 unlabeled channels `[W_2, W_3, W_5, S^1, S^2, S^3]` on the `{1, 4, 7}` smooth orthogonal potential (`amp = 1.05`), driven strictly by the **live closed-loop Heisenberg commutator ratio** `c_e(H(t)) = ||[H(t), U_e]||_F^2 / (2 ||H(t) - (Tr H / q) I||_F^2)` under `Foundation` `CliffordCLR` (`r_sub = 3.2`, `r_sup = 6.7`, `eta = 1.5`, `dt = 0.12`, `450` steps) — **ZERO external `S_q` commutator lookup and ZERO channel labels!**
- **11 Pre-Registered Checks:**
  1. `g3_subcritical_melting`: `max(K_melted) <= 1e-3` across all `36` clocks.
  2. `g3_closed_loop_weyl_ignition`: `min(K_weyl) >= 1.50` across all `36` clocks.
  3. `g3_closed_loop_shift_starvation`: `max(K_shift) <= 1e-3` confirm (`<= 0.25` tiny-q smoke `q=67..89`).
  4. `g3_closed_loop_weyl_purity`: `min(weyl_purity) >= 0.999` confirm (`>= 0.94` tiny-q smoke).
  5. `g3_global_attractor_ic_independence`: starting from weak `K_0 = 0.25` vs strong `K_0 = 3.50` converges to the exact same closed-loop equilibrium `max |K_lo - K_hi| <= 5e-3` confirm (`<= 0.45` tiny-q smoke).
  6. `g3_negative_feedback_potential_homeostasis`: raising potential amplitude `amp = 1.05 -> 1.95` autonomously lifts closed-loop Weyl equilibrium `K*(1.95) > K*(1.05)` on **`36/36` primes** (`18/18` smoke) with `mean_diff >= 0.18`.
  7. `g3_closed_loop_homeostasis_beats_frozen_t0_drive`: ongoing closed-loop adaptation `homeostasis_delta_k` strictly beats a matched initial-commutator control `frozen_t0_delta_k` (freezing each amplitude's live `c_live(t=0)` separately) on **`36/36` primes** (`18/18` smoke) with `mean_diff >= 0.15`, isolating ongoing negative feedback from one-time initial sensing.
  8. `g3_open_loop_structural_negative_control`: static `R-J14` open-loop drive `[1,1,1,0,0,0]` exhibits exact `0.0` adaptation (`<= 1e-12`).
  9. `g3_smooth_h0_shift_commutator_decays_across_octaves`: pure smooth-potential shift commutator `c_shift_h0 = ||[H_0, S^k]||_F^2 / (2 ||H_0||_F^2)` drops across octaves `Oct1 > 2.0 * Oct2` and `Oct2 > 2.0 * Oct3` confirm (`Oct1 > Oct2 > Oct3` smoke), confirming `O(1/q^2)` decay cleanly without the persistent `1/96` initial Weyl interaction floor (full live `c_shift_t0_live_by_octave` is preserved and reported alongside).
  10. `g3_closed_loop_melted_poisson_band`: `0.35 <= mean(r_melted) <= 0.43`.
  11. `g3_closed_loop_sym_goe_band`: `0.50 <= mean(r_sym) <= 0.56` AND `r_sym > r_melted` on `>= 34/36` (`>= 15/18` smoke) with `mean_diff >= 0.10`.

### Gate 4 — True Closed-Loop Spontaneous Symmetry Breaking & Self-Organized Chiral Chaos (`36` Unseen Primes Across All `3` Octaves, `14` checks)
- Evolve `(K(t), Phi(t))` **simultaneously from scratch (`step = 0`, ZERO pre-warming, ZERO hand-supplied chiral angles!)** starting at `K_0 = 0.25` for all 6 unlabeled channels and unbiased infinitesimal seed `Phi_0 = ±0.04 / sqrt(q)` (deterministic sign draw per prime from sealed seed):
  - `K(t)`: closed-loop live Heisenberg `CliffordCLR` (`r_sup = 6.7`, `eta = 1.5`, `dt = 0.12`, `450` steps, `amp = 1.05`).
  - `Phi(t)`: every `12` steps (`step = 0, 12, ..., 444`, exact `38` live spectral back-action updates), diagonalize live `H(t)` (`eigh`), compute adaptive local spacing `tau = 0.55 * (E_max - E_min) / q`, exact adaptive-bandwidth Hellmann–Feynman gradient `grad_Phi S_spec(H)` (including the `dS_spec / dtau * (dE_max/dPhi - dE_min/dPhi)` chain-rule term!), and update `Phi <- Phi + clip((18.0 / q) * (sign_sff * grad_Phi S_spec - 0.08 * sin(Phi)), -0.06, 0.06)`.
- **Four Matched Experimental Arms + Transparent Fixed-Chiral Reference:**
  - `living_sff_ascent` (`sign_sff = +1.0`): spontaneous symmetry-breaking spectral coherence ascent.
  - `living_sff_descent` (`sign_sff = -1.0`): exact sign-flipped control from identical `(K_0, Phi_0)` with identical stiffness `mu = 0.08`.
  - `living_sym_frozen_phi` (`Phi ≡ 0`): symmetric closed-loop GOE control.
  - `ring_1d_sff_ascent` (`sign_sff = +1.0` on 1D shift ring `S_1` only): exact **step-matched** `38`-update schedule whose interaction Frobenius norm `||H_int_ring(t)||_F` is explicitly matched to `||H_int_asc(t)||_F` at every single spectral update and at endpoint evaluation (`ring_fro_match_err <= 1e-12`), testing causal necessity of non-commuting Weyl geometry.
  - `melted_poisson` (`r = 3.2`): subcritical melted control.
  - `living_fixed_chiral_ref` (`Phi = (pi/3, pi/5, pi/7)` on `K_sym`): transparent reference reporting any finite-size `O(3/q)` ascent lift across Octaves 1 → 2 → 3.
- **Symmetry & Unfolding Scope:**
  - `trs_break = ||H^T - H||_F` measures **computational-basis transpose symmetry breaking**; gauge-invariant spectral response (which cannot be undone by diagonal/unitary basis changes) is measured directly by `<r>`, `P(s < 0.25)`, Wigner-surmise KS classification, and `Sigma^2(L = 3.0)`.
  - `<r>` is computed directly on raw sorted middle-80% bulk eigenvalues. `P(s < 0.25)`, nearest-KS classification, and `Sigma^2(L = 3.0)` are computed on strictly-monotonic smooth macroscopic Gaussian-CDF unfolded middle-80% bulk spectra (`sigma = 0.06 * (E_max - E_min)`), applied to all 4 archived spectrum families (`melted`, `ring_1d_ascent`, `living_sym`, `living_sff_ascent`), enforcing `min_unfolded_diff > 0` across every unfolded spectrum.
- **14 Pre-Registered Checks (`n = 36` confirm / `n = 18` smoke):**
  1. `g4_exact_trs_critical_point_at_zero`: `max ||grad_Phi S_spec|_{Phi=0}|| <= 1e-12` across all clocks.
  2. `g4_joint_weyl_purification_preserved`: `min(weyl_purity_asc) >= 0.999` confirm (`>= 0.94` tiny smoke) AND `max(herm_err) <= 1e-13` AND `min_unfolded_diff > 0.0` across all `4 * n` unfolded spectra.
  3. `g4_spontaneous_trs_breaking_vs_descent_restoration`: computational-basis `min(trs_break_asc) >= 2.0`, `max(trs_break_desc) <= 0.15`, `mean(trs_break_desc) <= 0.05`, AND `max |r_desc - r_sym| <= 5e-3` across **100%** (`36/36` confirm / `18/18` smoke) of clocks!
  4. `g4_sff_distinguishability_strict_ascent`: `S_spec(asc) > S_spec(sym)` on **`36/36`** (`18/18` smoke) with `mean_diff >= 0.05`.
  5. `g4_ascent_r_beats_sym_and_descent`: `r_asc > r_sym` on `>= 34/36` (`16/18` smoke) with `mean_diff >= 0.050`, AND `r_asc > r_desc` on `>= 34/36` (`16/18` smoke) with `mean_diff >= 0.050`.
  6. `g4_ascent_r_in_chiral_chaotic_band`: `0.575 <= mean(r_asc) <= 0.640` confirm (`[0.575, 0.660]` tiny-q smoke), while `0.500 <= mean(r_desc) <= 0.560`.
  7. `g4_ring_1d_ascent_stays_poisson`: step-matched Frobenius-matched 1D ring (`ring_phi_updates == 38`, `ring_fro_match_err <= 1e-12`) under identical `+S_spec` ascent stays non-chaotic (`mean(r_ring) <= 0.44`, `mean(sigma2_ring) >= 0.90`), and `r_asc > r_ring` on **`36/36`** (`18/18` smoke) with `mean_diff >= 0.15`.
  8. `g4_small_gap_repulsion_hierarchy`: `mean(P_melted) >= 0.16`, `mean(P_sym) <= 0.075`, `mean(P_asc) <= 0.025`.
  9. `g4_bank_small_gap_sym_lt_melted`: `P_melted > P_sym` on `>= 35/36` (`17/18` smoke) with `mean_diff >= 0.08`.
  10. `g4_bank_small_gap_asc_lt_sym`: `P_sym > P_asc` on `>= 33/36` (`15/18` smoke) with `mean_diff >= 0.02`.
  11. `g4_ks_3x3_ensemble_classification`: Melted → `POISSON` `>= 33/36` (`15/18` smoke), Sym → `GOE` `>= 30/36` (`14/18` smoke), Self-Organized Ascent → `GUE` `>= 32/36` (`14/18` smoke).
  12. `g4_rigidity_sigma2_bands`: `mean(Sig2_melted) >= 1.80`, `mean(Sig2_sym) <= 0.90` (`<= 1.05` tiny-q smoke), `mean(Sig2_asc) <= 0.72` (`<= 0.85` tiny-q smoke).
  13. `g4_bank_rigidity_sym_lt_melted`: `Sig2_melted > Sig2_sym` on **`36/36`** (`18/18` smoke) with `mean_diff >= 0.80`.
  14. `g4_bank_rigidity_asc_lt_ring_and_sym`: `Sig2_ring > Sig2_asc` on `>= 32/36` (`>= 14/18` smoke) with `mean_diff >= 0.15`, AND `mean(Sig2_asc) < mean(Sig2_sym)`.
