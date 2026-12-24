# Pre-Registration Protocol — Experiment `R-J8` (`warp_gated_wave_sieve`)

**Title:** *Self-Timed Warp-Gated Wave-Crystal Capture & End-to-End Anonymous-Graph-to-Unordered-Cavity Prime Sieving*  
**Track:** Geometry of Number (`platonic-manifolds/experiments/geometry_of_number/warp_gated_wave_sieve/`)  
**Formal Lean 4 Companion:** [`WarpGatedWaveSieve.lean`](../warp_gated_wave_sieve_proof/WarpGatedWaveSieve.lean) (`16` declarations, `0 sorry`, standard axioms `[propext, Classical.choice, Quot.sound]` only, verified against `Foundation` `18f6765b378fb3f6eda61cf53f9e10a4984bac7b`)  
**Standing Substrate Rule:** Pure coupled-oscillator & optical/acoustic wave physics (`dK/dt != 0`) — zero neural networks, zero backpropagation, zero post-hoc Schur matrix solver, zero fixed washboard turn-on clock in warp-gated capture, zero oracle integer training pulses in end-to-end two-organ sieving, and zero pairwise trial division (`r_n / r_d` or `X_pulse / L_a`) in logarithmic sum-frequency / Euler-product sieving.

---

## 1. Scientific Questions & Hypotheses (Closing `R-J7` Gate 2 & Unifying Both Organs End-to-End)

Experiment `R-J7` (`wave_crystal_log_sieve`, `PARTIAL: 3/4` gates, `42/44` checks) established unordered 300-resonator logarithmic Dirichlet Euler-product sieving (`0.999` purity, `0.991` basis F1, `0.985` 4-digit hard-semiprime AUROC), while falsifying its fixed-timer Stage-2 washboard ramp (`t_ramp_start = 13.0`) on `8/24` anonymous graph worlds (`+1` Frenkel–Kontorova washboard phase slips and `+0.5` ridge stalls, leaving `log_prime_auroc = 0.8170 < 0.88` and `log_factor_acc = 0.6563 < 0.72`) and evaluating Organ 1 and Organ 2 as separate benchmark panels. `R-J8` directly tests both follow-up mechanisms proposed at the close of `R-J7`:

1. **Self-Timed Autonomous Warp-Gated Tomlinson-to-Frenkel–Kontorova Capture (Closing `R-J7` Gate 2):**
   - As proved in `fk_unit_phase_slip_turns_odd_primes_even_composite`, a `+1` Frenkel–Kontorova washboard slip ($p \mapsto p + 1$) turns every odd prime into an even composite $2 m$ ($m \ge 2$) with exact logarithmic sum-frequency echo $\log 2 + \log m = \log(p + 1)$, destroying prime silence.
   - Replace `R-J7`'s external `t_ramp_start = 13.0` washboard timer with a **100% autonomous 8-sector variational law** (`work_auto == 0.0` across `[8.0, 30.0]` including live washboard self-ignition!) governed by the multiplicative-transparent projective-warp energy and capture gate (`eWarp_zero_even_and_nonneg`, `gCap_bounds_flat_iff_and_antitone`):
     $$E_{\mathrm{warp}}(\lambda) = \sum_{o=1}^{M_{\mathrm{op}}} \bigl(1 - \mu(\lambda_o)\bigr)^6 \frac{\sinh^2(\lambda_o / 2)}{\lambda_{\mathrm{cap}}^2}, \qquad G_{\mathrm{cap}}(\lambda) = \frac{1}{1 + E_{\mathrm{warp}}(\lambda)} \in (0, 1],$$
     and warp-gated optical-lattice site alignment (`cwGated_bounds_peak_iff_and_unconditional_torque`, `warp_gated_clr_subthreshold_darkness_and_self_ignition`):
     $$c_{w,i}(x_i, \lambda, k_w, u_w) = G_{\mathrm{cap}}(\lambda)\,\frac{3 + \cos(k_w(x_i - u_w))}{2} - 1 \in (-1, 1].$$
   - Whenever projective warp satisfies $E_{\mathrm{warp}} > (r_w - 4)/(r_w + 4) = 1/9$ ($r_w = 5$), $c_{w,i} < 4/r_w = 0.80$ for **all** phases $\phi \in \mathbb{R}$, holding the washboard bonds $K_{w,i}$ sub-threshold dark while un-choked flatness and origin potentials (`g_flat = 28.0, g_step = 1.8, g_orig = 10.0`) flatten additive dilations and pin $u_w = u_0$ monomodally (`warp_gated_tomlinson_monomodal_capture`). Once $\lambda$ flattens inside $\lambda_{\mathrm{cap}} = 0.00055$, $G_{\mathrm{cap}}(\lambda) \to 1$, $c_{w,i}$ crosses $4/r_w$, $K_{w,i}$ self-ignites under shifted-nucleation `CliffordCLR` (`mean(Kw) > 0.20`, `10x` above `Kw_init = 0.02`), and state-damped origin mobility $\eta_{u_w}(\bar{K}_w) = \eta_{u_w,0} / (1 + 280 \bar{K}_w^2)$ locks the un-slipped integer ruler (`state_damped_warp_gated_autonomous_ascent`).
2. **End-to-End Two-Organ `Anonymous Graph → Unordered Logarithmic Dirichlet Cavity` Bridge, `2 × 2` Causal Horizon Expansion (`W = 56/68 × D_max = 53/67`), & End-to-End Medium Shift:**
   - Structurally remove **all** external oracle integer training pulses (`train_pulses` does not exist on `E2EUnorderedCloudWorld` or `E2EMediumShiftWorld`). Organ 2 (`300` unordered resonators for $D_{\max} = 53$ or `360` unordered resonators for $D_{\max} = 67$, `~82–83%` random non-integer defects, unknown physical wavelength $\lambda_0$) locks $\hat{\omega}_{\mathrm{cloud}}$ blindly onto its own unordered resonator cloud (`blind_cloud_carrier_scale_cancellation`), receives **only** Organ 1's emergent stratified crystal wave-train (`m = 1` fundamental packets + equal-weight parallel multi-cycle trains up to $r_{\mathrm{horizon}}$ `+ 40%` rival-comb noise + `1.5%` jitter), purifies the prime resonators (with widened Dirichlet bandwidth `gamma_max_dir = 1400, n_freq_dir = 1152, r_cav = 56.0` eliminating boundary sidelobes), reconstructs $\zeta_{\le D_{\max}}(1.25 + i\gamma)$, classifies both unseen 4-digit `[1001..2808]` semiprimes and Organ 1's unseen graph vertices `[25..56]`, rescues `R-J7`'s blind `[3481..4488]` (`59/61/67`-composites such as `3599 = 59 × 61`) only when **both** organs expand (`W = 68 → D_max = 67`, where $68 < 71$) in a `2 × 2` causal factorial test while transparently shifting the new blind horizon to `[5041..6499]` (`spf >= 71`, e.g. `5041 = 71^2`, `horizon_shift_53_to_67_concrete_witnesses`), and re-awakens end-to-end across a `1.37×` medium shift.

### Explicit Epistemic Scope & Premise-to-Code Alignment
- All Dirichlet and Euler-product wave claims concern **finite-basis physical resonator clouds** ($p \le D_{\max}$) in the **convergent half-planes $\sigma = 2$ and $\sigma_e = 1.55 > 1$**. Zero claims are made regarding analytic continuation to $\mathrm{Re}(s) = 1/2$, nontrivial zeros of $\zeta(s)$, or the Prime Number Theorem.
- In `warp_gated_clr_subthreshold_darkness_and_self_ignition`, exact extinction $\dot{K}_w < 0$ for $E > 1/9$ holds for unshifted `CliffordCLR` ($k_{\mathrm{obs}} = 0$), while small positive nucleation $k_{\mathrm{obs}} = 0.015$ pins $K_w$ near a tiny sub-threshold floor ($\bar{K}_w \approx 0.004 \ll 0.20$) during warp relaxation and enables self-ignition past $\bar{K}_w > 0.20$ (`10x` above $K_{w,\mathrm{init}} = 0.02$) once additive warp relaxes inside $\lambda_{\mathrm{cap}} = 0.00055$.
- In `state_damped_warp_gated_autonomous_ascent`, continuous-time `MonotoneOn` free-capital ascent governs the post-cooling autonomous window $t \in [t_{\mathrm{cool2}}, T_{\mathrm{end}}] = [8.0, 30.0]$ (`work_auto == 0.0`), audited directly across $[8.0, 9.6]$ in Gate 1.

---

## 2. Strictly Disjoint Seed Namespaces & Split Seals

- **Development & Smoke Seeds (`DEV_SEEDS`):** `1200001..1200024` (never used in `--confirm`).
- **Prior `R-J6` / `R-J7` Seeds:** `1300xxx` and `1400xxx` (never reused).
- **Sealed `R-J8` Confirmatory Seeds (`>= 1500000`, unopened prior to `PIN`):**
  - `GATE1_ANALYTIC_SEED = 1500000`
  - `GATE1_WARP_CRYSTAL_SEEDS = (1500051, 1500052, 1500053)`
  - `GATE1_LOG_CAVITY_SEEDS = (1500061, 1500062, 1500063)`
  - `GATE2_WARP_CAPTURE_SEEDS = 1500101..1500124` (`n = 24`)
  - `GATE3_E2E_BRIDGE_SEEDS = 1500201..1500224` (`n = 24`)
  - `GATE4_HORIZON_SHIFT_SEEDS = 1500301..1500324` (`n = 24`)

---

## 3. Pre-Registered Confirmatory Gates (`4/4` Gates, `47` Literal Checks)

Statistical inference uses exact one-sided paired binomial sign tests (`TIE_TOL = 1e-14`) with step-down Holm–Bonferroni correction (`p_holm <= 0.05` and positive effect direction), accompanied by companion Wilcoxon signed-rank $p$-values and 10,000-draw deterministic bootstrap 95% confidence intervals.

1. **Gate 1 — First Laws, Autonomous `[8.0, 9.6]` Warp-Gated Ascent & Multi-Bounce Contraction/Refinement (`18` checks):**
   - `8` machine-precision checks of `WarpGatedWaveSieve.lean` (`warp_gate_err <= 1e-14` + antitone + `×2/×3` transparency `<= 5e-3`, `cw_dark_ok` + positive self-ignition & unconditional torque, `0` spurious Tomlinson roots + `0` `+1` FK odd-prime slip mismatches on `3..500`, blind scale cancellation `<= 1e-13`, `0` $D_{\max}=53/67$ horizon mismatches on `2..400` + `3599`/`5041` witnesses, unordered permutation invariance `<= 1e-13` & $\sigma=2$ contraction `< 0.90`, Störmer–Verlet `det = 1` & shadow drift `<= 1e-11` & $O(h^2)$ ratio `<= 0.30`).
   - `6` warm-cooled 8-sector Warp-Gated `Wave ↔ Crystal` ODE checks on `[8.0, 9.6]` (`K_min > 0`, `work_auto == 0.0`, Simpson `balance_err <= 1e-4`, `min_dF_auto >= -1e-6`, `restore_F_diff == 0.0`, RK2 `refine_ratio <= 0.30`).
   - `4` crystal-driven unordered Multi-Bounce Logarithmic Dirichlet ODE checks (`work_auto == 0.0`, `max_psi_abs <= 0.85`, fixed-field `balance_err <= 1e-4` & `min_dF_auto >= -1e-6`, multi-bounce RK2 `refine_ratio <= 0.35`).
2. **Gate 2 — Self-Timed Warp-Gated `Wave ↔ Crystal` Capture (Closing `R-J7` Gate 2, `10` checks, `n = 24`):**
   - All CLR Stage-2 causal fork arms (`warp_gated_wave_clr`, `ungated_washboard_clr` [100% matched `Kw_init = 0.02` & couplings, `G_cap ≡ 1`], `fixed_clock_rj7_clr`, `open_loop_no_backaction_clr` [retaining `G_cap(lam)` on `(kw, uw, Kw)`, removing only crystal backaction `gx, gl, gb`], `scrambled_k`) share the bit-identical Stage-1 coarse snapshot per world.
   - Holm-5 primary paired sign-test family: `log_prime_auroc` of `warp_gated_wave_clr` vs `ungated_washboard_clr`, `frozen_k`, `simple_leaky_pos`, and `repelled_irls_aff`, plus continuous wave-ruler accuracy `med_dr(warp_gated_wave_clr) < med_dr(open_loop_no_backaction_clr)` (directly testing causal `Wave -> Crystal` projective-warp flattening without discrete-AUROC ceiling ties) + `5` strict capability floors exceeding `R-J7`'s missed bars (`median(med_dr) <= 0.010`, `mean(lie_auroc) >= 0.97`, `mean(log_prime_auroc) >= 0.90`, `mean(log_factor_acc) >= 0.80`, `mult_locked_frac >= 0.95`), plus full transparent diagnostic comparisons against `fixed_clock_rj7_clr`, `open_loop_no_backaction_clr` (`log_prime_auroc`), `simple_leaky_ac`, and `scrambled_k`.
3. **Gate 3 — End-to-End Two-Organ Bridge (`W = 56 → Unordered 300-Tube D_max = 53`, `ZERO` Oracle Integer Pulses, `10` checks, `n = 24`):**
   - Holm-5 primary paired sign-test family on `e2e_score = 0.5 * (selectivity + 0.5 * (euler_4d_hard_auroc + graph_euler_auroc))` (`e2e_warp_gated_clr` vs `e2e_ungated_washboard_clr`, `e2e_repelled_irls_clr`, `e2e_shuffled_spatial_clr`, `e2e_no_multibounce_clr`, and `e2e_log_simple_leaky_pos`) + `5` capability floors (`mean(cloud_carrier_rel_err) <= 5e-4`, `mean(ap_purity) >= 0.98`, `mean(basis_f1) >= 0.97`, `mean(zeta_rel_err) <= 0.012`, `mean(euler_4d_hard_auroc) >= 0.96` & `mean(graph_euler_auroc) >= 0.95`), plus transparent diagnostic reporting of `e2e_open_loop_clr` and `e2e_fixed_clock_rj7_clr` (testing Organ 2's resonant Fabry–Pérot quantization error-correction on small open-loop crystal warp).
4. **Gate 4 — `2 × 2` Causal Two-Organ Horizon Expansion (`(W = 56/68) × (D_max = 53/67)`) & End-to-End Unordered Medium Shift (`9` checks, `n = 24`):**
   - Holm-6 primary paired sign-test family: `[3481..4488]` (`59/61/67`-composite) AUROC of `e2e_w68_d67` vs `e2e_w56_d53`, `e2e_w56_d67_mismatch`, and `e2e_w68_d53_mismatch`, plus E2E medium-shift (`lam1 -> 1.37 * lam1`, zero oracle pulses) Epoch-2 selectivity of `e2e_shift_clr` vs `e2e_shift_unshifted_clr`, `e2e_shift_frozen_ep1`, and `e2e_shift_shuffled_spatial_clr` + `3` capability floors (`mean(w68_d67_band_59_67_auroc) >= 0.88`, `mean(w68_d67_basis_f1) >= 0.95`, `mean(e2e_shift_clr_ep2_euler_smooth_auroc) >= 0.94` & `mean(e2e_shift_clr_ep2_ap_purity) >= 0.94`).

Overall verdict is `PASS` iff all `4/4` gates (`47/47` literal primary checks) pass simultaneously.
