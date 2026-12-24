# Pre-Registration Protocol — Experiment `R-J7` (`wave_crystal_log_sieve`)

**Title:** *Closed-Loop Wave-Crystal Co-Evolution & Logarithmic Dirichlet Scale-Wave Interference*  
**Track:** Geometry of Number (`platonic-manifolds/experiments/geometry_of_number/wave_crystal_log_sieve/`)  
**Formal Lean 4 Companion:** [`WaveCrystalLogSieve.lean`](../wave_crystal_log_sieve_proof/WaveCrystalLogSieve.lean) (`15` declarations, `0 sorry`, standard axioms `[propext, Classical.choice, Quot.sound]` only, verified against `Foundation` `18f6765b378fb3f6eda61cf53f9e10a4984bac7b`)  
**Standing Substrate Rule:** Pure coupled-oscillator & optical/acoustic wave physics (`dK/dt != 0`) — zero neural networks, zero backpropagation, zero post-hoc Schur matrix solver in closed-loop co-evolution, and zero pairwise trial division (`r_n / r_d` or `X_pulse / L_a`) in logarithmic sum-frequency / Euler-product sieving.

---

## 1. Scientific Questions & Hypotheses (Closing Both Doors Opened by `R-J6`)

Experiment `R-J6` (*The Living Harmonic Wave Sieve*) demonstrated subharmonic prime silence and spatial waveguide cascade extinction, while leaving two concrete physical limitations flagged in its post-run audit (`P2-1` and `P2-2`):
1. **Door 1 (`Wave ↔ Crystal` Co-Evolution vs Two-Stage Post-Hoc Schur Handoff):** `R-J6` Gate 2 settled its 2D conformal `SL(2, R)` crystal first, then invoked a 400-step offline Hookean Schur matrix solver (`solve_schur_hookean_collective_mode`) before running the wave sieve, and exhibited `5/24` multiplicative scaling-channel extinctions on sparse `x2/x3` channels (`P2-1`). As proven in `sl2_additive_projective_warp_and_wave_collapse`, pure `SL(2, R)` additive shift graphs possess an exact continuous projective/exponential warp degeneracy $x(n) = c_0 - c_1 e^{-\epsilon n}$ with $\lambda_{+k} = -\epsilon k$ ($dx_e \equiv 0$). **Hypothesis H1:** Co-evolving the 2D conformal crystal $(x, y, \lambda, \tilde{b}, K_e)$ and a live monochromatic optical-lattice carrier wave $(k_w, u_w, K_w)$ inside **one unified 8-sector variational ODE** ascending $F_{\mathrm{wc}}$ breaks the projective warp ($\epsilon \to 0$) via causal `Wave -> Crystal` back-action, protects sparse `x2/x3` channels via degree-balanced operator mobility, reads the integer ruler **directly** from the live wave phase $r_i^{\mathrm{wave}} = \frac{k_w(x_i - u_w)}{2\pi}$ (**zero** post-hoc Schur matrix solver), and outperforms both causal open-loop (`open_loop_no_backaction_clr`), rival bond laws, and a **repulsion-stabilized offline Cauchy-IRLS matrix solver (`repelled_irls_aff`)**.
2. **Door 2 (Order-Free Multi-Bounce Logarithmic Dirichlet Scale-Wave Cavity vs Ordered 1D Pipe Cascade):** `R-J6` Gate 3 relied on a 1D spatially length-sorted pipe cascade (`cumprod(1 - alpha_a * I_a)`), which suffered a `0.780` `basis_f1` large-prime shadowing ceiling (`P2-2`) and degrades sharply when physical resonators are unordered. As proven in `log_cavity_prime_power_resonance_iff`, `dirichlet_sigma2_order_free_contraction`, and `dmax_smooth_multi_bounce_horizon_iff`, mapping resonator scales to logarithmic coordinates $u_a = \log(L_a / \hat{\lambda}_0)$ turns multiplication into wave sum-frequency ($u_a + u_b = \log(a b)$). **Hypothesis H2:** Coupling a completely **unordered** 300-resonator cloud (`40%` rival-comb corruption, unknown $\lambda_0$, carrier OFF at readout) through the contractive $\sigma = 2$ multi-bounce Dirichlet feedback field $\mathcal{E}_K(2 + i\gamma) = \frac{\Psi_K(2 + i\gamma)^2}{1 - \Psi_K(2 + i\gamma)}$ simultaneously achieves `>= 0.98` prime absorptance purity AND `>= 0.96` `basis_f1` (breaking `R-J6`'s purity-vs-recall tradeoff without spatial sorting), reconstructs the truncated Riemann Euler-product wave $\zeta_{\le 53}(1.25 + i\gamma)$, isolates unseen 4-digit `[1001..2808]` primes from `53`-smooth composites & hard semiprimes (`spf >= 17, P^+ <= 53`) in the convergent half-plane $\sigma_e = 1.55 > 1$ with **zero trial division**, and rapidly re-awakens across a non-stationary medium shift ($\lambda_1 \to 1.37 \lambda_1$) on unordered clouds.

### Explicit Epistemic Scope & Honest $D_{\max}$-Smoothness Horizon
- All Euler-product and Dirichlet wave claims concern **finite-basis physical resonator clouds** ($p \le D_{\max}$) in the **convergent half-planes $\sigma = 2$ and $\sigma_e = 1.55 > 1$**. Zero claims are made regarding the Prime Number Theorem, analytic continuation to the critical line $\mathrm{Re}(s) = 1/2$, or nontrivial zeros of $\zeta(s)$.
- By `dmax_smooth_multi_bounce_horizon_iff`, pure zero-division multi-bounce logarithmic sum-frequency from $\{p \le D_{\max}\}$ detects composite $n$ if and only if $n$ is $D_{\max}$-smooth ($P^+(n) \le D_{\max}$). Gate 3/4 explicitly verifies and reports the `> 53`-rough composite diagnostic (`[3481..4999]` with $\mathrm{spf}(n) \ge 59 > 53$), where pure $D_{\max} = 53$ Euler-product classification transparently drops to the chance horizon ($\mathrm{AUROC} \approx 0.50$).
- Premise-to-code scope alignment: `tomlinson_monomodal_origin_uniqueness` ($\kappa_0 > A k_w^2$) governs the pre-ramp origin-pinning phase $t \in [0, 13.0]$ ($A = 0 < \kappa_0$) before optical-lattice washboard lock and $281\times$ $u_w$ damping; on the 300-tube cloud containing 248 non-integer defects, `dirichlet_sigma2_order_free_contraction` pairs with Airy carrier filtering `q_car` ($\gamma_{\mathrm{car}} = 0.965$) to enforce empirical contraction $|\Psi_K(2 + i\gamma)| \le 0.85 < 1$ audited in Gate 1 and logged per world in Gate 3.

---

## 2. Strictly Disjoint Seed Namespaces & Split Seals

- **Development & Smoke Seeds (`DEV_SEEDS`):** `1200001..1200024` (never used in `--confirm`).
- **Prior `R-J6` Seeds:** `1300000..1300324` (never reused).
- **Sealed `R-J7` Confirmatory Seeds (`>= 1400000`, unopened prior to `PIN`):**
  - `GATE1_ANALYTIC_SEED = 1400000`
  - `GATE1_WAVE_CRYSTAL_SEEDS = (1400051, 1400052, 1400053)`
  - `GATE1_LOG_CAVITY_SEEDS = (1400061, 1400062, 1400063)`
  - `GATE2_MANYBODY_SEEDS = 1400101..1400124` (`n = 24`)
  - `GATE3_UNORDERED_CAVITY_SEEDS = 1400201..1400224` (`n = 24`)
  - `GATE4_EULER_SHIFT_SEEDS = 1400301..1400324` (`n = 24`)

---

## 3. Pre-Registered Confirmatory Gates (`4/4` Gates, `44` Literal Checks)

Statistical inference uses exact one-sided paired binomial sign tests (`TIE_TOL = 1e-14`) with step-down Holm–Bonferroni correction (`p_holm <= 0.05` and `mean_diff > 0`), accompanied by companion Wilcoxon signed-rank $p$-values and 10,000-draw deterministic bootstrap 95% confidence intervals.

1. **Gate 1 — First Laws, 8-Sector Autonomous Ascent & Multi-Bounce Contraction/Refinement (`18` checks):**
   - `8` machine-precision checks of `WaveCrystalLogSieve.lean` theorems (`projective_warp_err <= 1e-13`, `mu_gate_err <= 1e-14` & unit bounds, `0` log prime-power / $\chi^{(2)}$ mismatches on `2..250`, `0` $D_{\max}=53$ horizon mismatches on `2..300` + `2491` vs `118` witnesses, unordered permutation invariance `<= 1e-13` & $\sigma=2$ contraction `< 0.90`, two-prime Euler cross-echo `<= 1e-13`, Störmer–Verlet `det = 1` & shadow-Hamiltonian drift `<= 1e-11` & $O(h^2)$ ratio `<= 0.30`).
   - `6` warm-cooled stiff 8-sector Closed-Loop `Wave ↔ Crystal` ODE checks on `[19.0, 20.6]` (`K_min > 0`, dynamically accumulated `work_auto == 0.0`, 8-sector Simpson `balance_err <= 1e-4`, production-`dt` `min_dF_auto >= -1e-6`, `restore_F_diff == 0.0`, RK2 `refine_ratio <= 0.30`).
   - `4` unordered Multi-Bounce Logarithmic Dirichlet ODE checks (`work_auto == 0.0`, `max_psi_abs <= 0.85`, fixed-field shifted-CLR `balance_err <= 1e-4` & `min_dF_auto >= -1e-6`, multi-bounce RK2 `refine_ratio <= 0.35`).
2. **Gate 2 — Closed-Loop `Wave ↔ Crystal` Co-Evolution (`ZERO` Schur Solver) + Logarithmic $\chi^{(2)}$ Sieving (`10` checks, `n = 24`):**
   - Holm-5 primary paired sign-test family on `log_prime_auroc` (`closed_loop_wave_clr` vs `open_loop_no_backaction_clr`, `frozen_k`, `simple_leaky_pos`, `simple_leaky_ac`, and `repelled_irls_aff`) + `5` capability/structural floors (`median(med_dr) <= 0.025`, `mean(lie_auroc) >= 0.96`, `mean(log_prime_auroc) >= 0.88`, `mean(log_factor_acc) >= 0.72`, `mult_locked_frac >= 0.90`).
3. **Gate 3 — Order-Free Unordered 300-Resonator Logarithmic Dirichlet Cavity & Euler-Product $\zeta_{\le 53}(1.25 + i\gamma)$ (`9` checks, `n = 24`):**
   - Holm-5 primary paired sign-test family on `selectivity = 0.5 * (ap_purity + basis_f1)` (`log_dirichlet_clr` vs `shuffled_spatial_waveguide_clr`, `sorted_spatial_waveguide_clr`, `no_multibounce_log_clr`, `log_simple_leaky_pos`, and `log_frozen_uniform`) + `4` capability floors (`mean(carrier_rel_err) <= 5e-4`, `mean(ap_purity) >= 0.98`, `mean(basis_f1) >= 0.96`, `mean(zeta_rel_err) <= 0.015`).
4. **Gate 4 — Zero-Division 4-Digit `[1001..2808]` Collective Euler-Product Sieving & Unordered Medium Shift (`7` checks, `n = 24`):**
   - Holm-4 primary paired sign-test family on Epoch-2 unordered prime cavity selectivity `0.5 * (ep2_ap_purity + ep2_basis_f1)` (`log_dirichlet_clr` vs `log_dirichlet_unshifted_clr`, `frozen_after_epoch1`, `shuffled_spatial_shift_clr`, and `online_log_simple_pos`) + `3` capability floors (`mean(static_4d_hard_semiprime_auroc) >= 0.96`, `mean(ep2_euler_smooth_auroc) >= 0.93`, `mean(ep2_ap_purity) >= 0.93`).

Overall verdict is `PASS` iff all `4/4` gates (`44/44` literal primary checks) pass simultaneously.
