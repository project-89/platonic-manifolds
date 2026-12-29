# Experiment `R-J12` Pre-Registered Protocol — Living Metriplectic Period-Resonance, Multi-Scale Vernier Frequency-Comb Unfolding, and the Classical Debye–Waller / Rayleigh Resolution Horizon

- **Experiment ID:** `R-J12` (`vernier_comb_period_resonance`)
- **Repository / Branch:** `platonic-manifolds` · `research/faithful-gauge-coherence-capital`
- **Core Philosophy:** *No Neural Networks · Zero Backpropagation · Pure Coupled-Oscillator Wave Physics & Geometry · Always on a Living Lattice ($\dot{K} \neq 0$).*
- **Formal Lean 4 Companion:** [`../vernier_comb_period_resonance_proof/VernierCombPeriodResonance.lean`](../vernier_comb_period_resonance_proof/VernierCombPeriodResonance.lean) (`12` declarations, `0 sorry`, `-DwarningAsError=true`, axioms strictly `[propext, Classical.choice, Quot.sound]` on `Foundation` `1917d80260ef642eff53836c3453ae515a116980`).

---

## 1. Scientific Hypothesis & Epistemic Scope

We test whether pairing **unitary $J$-sector wave transfer** with **living $M$-sector Foundation `U(1)` `clrDrift` plasticity**, **Fabry–Pérot Airy resonance sharpening**, and **multi-comb Vernier heterodyne strobing** allows a compact physical oscillator bank (`143` comb oscillators + `21` consensus bonds = `164` oscillators total) to:
1. Unfold unknown **million-scale** integer frequencies $N^* \in [10^5, 10^6)$ with zero exhaustive state sweeping under `25%` missing frames, `25%` adversarial glitch pulses, and **one entire Byzantine-jammed comb**;
2. Unmix overlapping multi-rhythm mixtures while extinguishing harmonic overtones ($2 f, 3 f$) via order-free multi-bounce inhibition, and continuously track an abrupt `1.37×` medium/tempo stretch via zero-DC Airy clock locking; and
3. Honestly obey — and empirically measure — the exact classical **Debye–Waller Gaussian timing-jitter `clrDrift` cutoff** $N_{\max}(\sigma_t, f_{\mathrm{base}}, r) = \sqrt{2 \ln(r / 4)} / (2\pi f_{\mathrm{base}} \sigma_t)$ and **Rayleigh time-bandwidth blur floor**, demonstrating exact $\kappa$-fold horizon expansion under closed-loop common-mode jitter tracking (while uncorrelated white timing noise stays honestly extinguished) and hierarchical coarse-to-fine comb zooming above the Rayleigh limit.

**Strict Epistemic Scope:** All empirical claims concern classical coupled-oscillator wave resonance, optical/acoustic Vernier frequency-comb heterodyning, multi-rhythm spectroscopy, and generalized multi-scale signal/period learning. Zero claims are made toward violating classical sampling/time-bandwidth limits, breaking uncorrelated white-noise Debye–Waller bounds, or cryptographic applications.

---

## 2. Strict Seed Discipline (`DEV` vs. Sealed Confirmatory)

| Split | Seed Range | Usage |
|---|---|---|
| **`DEV` / `--smoke` only** | `< 1900000` (`1400000..1499999`) | Development, unit tests, and pre-PIN `--smoke` sanity runs (`n_dev = 6` per gate). |
| **Sealed Confirmatory Gate 1** | `1900000`, `1900051..1900053` (`4` worlds) | Formal first-law checks + autonomous $J + M$ metriplectic RK2 energy/capital balance across 3 comb scales. |
| **Sealed Confirmatory Gate 2** | `1900101..1900124` (`n = 24` worlds) | Million-scale Vernier Byzantine unfolding (`N* ∈ [100000, 999999]`, `143+21` oscillators, `25%` drops, `25%` glitches, `1` jammed comb). |
| **Sealed Confirmatory Gate 3** | `1900201..1900224` (`n = 24` worlds) | Multi-rhythm superposition + harmonic overtone extinction (`3` fundamentals + `3` overtones) & `1.37×` medium-stretch Airy clock lock. |
| **Sealed Confirmatory Gate 4** | `1900301..1900316` (`n = 16` worlds) | Debye–Waller timing-jitter cutoff (`sub`, `super`, `active common-mode rescue`, `white-jitter control`) & Rayleigh blur + hierarchical comb zoom. |

Total sealed confirmatory worlds: **`68` worlds** (`68` strictly disjoint confirmatory seeds in `[1900000..1900316]`, zero overlap with any `DEV` seed `< 1900000`).

---

## 3. Pre-Registered Four-Gate Criteria & Holm–Bonferroni Inference

All paired hypothesis tests use exact one-sided paired sign tests on per-world score differences (`TIE_TOL = 1e-6`, ties excluded from binomial count, with Holm–Bonferroni step-down correction within each gate family). Overall `PASS` requires **all `4/4` gates** (`overall_verdict = "PASS"`).

### Gate 1 — Formal First Laws & Coupled $J + M$ Metriplectic Energy Balance (`14` Checks)
1. Unitary $J$-sector energy conservation (`max_ej_err <= 1e-12`) & Koopman orbit closure (`max_koopman_err <= 1e-12`).
2. Vernier heterodyne strobe folding (`max_fold_err <= 1e-8`) & comb tooth orthogonality (`max_ortho_err <= 1e-13`).
3. Lorentz frame-trust glitch starvation (`lorentz_starve_ok == 1.0`).
4. Million-scale CRT compression & bijection round-trip (`crt_roundtrip_err == 0.0`).
5. Debye–Waller horizon biconditional & $\kappa$-fold scaling (`debye_horizon_err <= 1e-12`).
6. Rayleigh Dirichlet zero (`rayleigh_zero_err <= 1e-13`) & sub-Rayleigh overlap floor (`sub_rayleigh_min >= 0.50`).
7. Zero-DC Airy derivative FD error (`airy_deriv_fd_err <= 1e-8`) & integer-harmonic equilibrium (`airy_int_err <= 1e-13`).
8. Autonomous $J + M$ Metriplectic ODE across `3` comb sizes (`m ∈ {11, 23, 31}`): zero external work (`work_auto == 0.0`), $J$-energy conservation (`ej_ode_drift <= 1e-12`), positive bonds (`K_min > 1e-4`), strict ascent (`min_dF_M > 1e-5`), quarter-step free-capital balance (`bal_quarter <= 1e-4`), production-step balance (`bal_prod <= 5e-3`), RK2 refinement (`refine_ratio <= 0.30`), and bit-exact restore (`restore_diff == 0.0`).

### Gate 2 — Million-Scale Vernier Unfolding Under Glitches, Drops & Byzantine Jamming (`n = 24`, `5` Holm Tests)
- **Absolute floors (`living_vernier_airy_clr`):**
  - `exact_recovery_frac >= 0.95` (exact recovery $\hat{N} = N^* \in [10^5, 10^6)$),
  - `glitch_starve_auroc >= 0.98` (living frame-trust bonds separating honest vs. glitch frames),
  - `jammed_comb_detect_frac >= 0.95` (identifying the exact jammed comb among all 7 combs),
  - `consensus_honest_bond_ratio >= 10.0` (ratio of winning intact-consensus bond to maximum corrupted-consensus bond).
- **Primary Holm-5 paired sign tests (`p_holm < 0.01`, composite score `0.40 * exact + 0.15 * jammed_detect + 0.15 * glitch_auroc + 0.30 * zero_argmax_bond_purity` across all 6 arms — non-Byzantine/non-gating controls evaluate identically with `jammed_detect = 0`, `glitch_auroc = 0.5` [chance], `bond_purity = 0`; raw `exact` and `bond_purity` are reported transparently for every rival):**
  1. vs. `frozen_k_comb` (frozen frame-trust & tooth bonds `dK/dt = 0`),
  2. vs. `simple_leaky_comb` (linear leaky bonds without `4/r` critical threshold),
  3. vs. `classical_fft_direct` (matched-budget irregular/uniform FFT periodogram),
  4. vs. `single_comb_no_vernier` (single compact comb without Vernier unfolding),
  5. vs. `non_byzantine_full_crt` (naive 7-comb CRT without Byzantine consensus).

### Gate 3 — Multi-Rhythm Superposition Unmixing, Overtone Extinction & `1.37×` Medium Stretch (`n = 24`, `5` Holm Tests)
- **Absolute floors (`living_multibounce_airy_clr` & `living_clock_track_vernier`):**
  - `fundamental_f1 >= 0.95` (recovering exact 3 fundamentals while extinguishing 3 harmonic overtones),
  - `overtone_extinction_purity >= 0.96` (fraction of active comb bond energy on true fundamentals vs. overtones/noise),
  - `freq_rel_err <= 2e-4` (continuous Airy peak refinement accuracy),
  - `ep2_clock_rel_err <= 2e-4` (blind continuous zero-DC Airy clock lock after abrupt `1.37×` stretch),
  - `ep2_exact_recovery_frac >= 0.95` (post-stretch million-scale exact recovery $\hat{N} = N^*$).
- **Primary Holm-5 paired sign tests (`p_holm < 0.01`):**
  1. vs. `no_overtone_inhibition_clr` (multi-rhythm F1 + purity),
  2. vs. `frozen_k_multirhythm` (multi-rhythm F1 + purity),
  3. vs. `simple_leaky_multirhythm` (multi-rhythm F1 + purity),
  4. vs. `classical_lomb_scargle` (multi-rhythm F1 + purity),
  5. vs. `untracked_clock_stretch_vernier` (Epoch-2 stretch recovery score).

### Gate 4 — Honest Debye–Waller & Rayleigh Classical Resolution Walls + Active Expansion (`n = 16`, `6` Holm Tests)
- **Absolute floors:**
  - **Sub-Panel 4A (Debye–Waller Timing-Jitter Wall):**
    - `sub_horizon_exact >= 0.9375` (`N_sub ≈ 0.45 · N_max` cleanly locked, `K_sub_mean > 0.5`),
    - `super_horizon_exact <= 0.125` and `K_super_mean < 0.05` (honest extinction at `N_super ≈ 1.80 · N_max > N_max` under open-loop timing jitter `σ_t`),
    - `active_rescue_exact >= 0.9375` (`κ = 4.0×` blind closed-loop sub-horizon pilot timing-jitter controller rescues `N_super` on the identical common-mode timing realization),
    - `white_jitter_control_exact <= 0.125` (identical blind closed-loop pilot controller honestly fails under uncorrelated white jitter of identical marginal signal and pilot variance).
  - **Sub-Panel 4B (Rayleigh Time-Bandwidth Limit & Hierarchical Comb Zoom):**
    - `sub_rayleigh_resolved <= 0.125` (honest blur when `T_short < 1 / (6 Δf)`),
    - `zoom_resolved >= 0.9375` and `zoom_freq_rel_err <= 2e-4` (hierarchical coarse-to-fine comb zoom above Rayleigh limit using `<= 64` total oscillators).
- **Primary Holm-6 paired sign tests (`p_holm < 0.01`):**
  1. `sub_horizon` vs. `super_horizon` (proves sharp Debye–Waller wall),
  2. `active_rescue` vs. `super_horizon` (proves $\kappa$-fold common-mode expansion),
  3. `active_rescue` vs. `white_jitter_control` (proves common-mode specificity — zero violation of white-noise limit),
  4. `active_rescue` vs. `frozen_k_active_rescue` on `k_selectivity` (proves living `clrDrift` selective tooth amplification vs. data-dependent frozen linear demodulation selectivity even after common-mode jitter cancellation),
  5. `hierarchical_zoom` vs. `sub_rayleigh_short` (proves Rayleigh duration threshold),
  6. `hierarchical_zoom` vs. `coarse_only_unzoomed` (proves hierarchical fine-comb zoom gain).
