# Experiment R-X17 Pre-Registered Protocol — The Adiabatic One-Wave Bridge

## 1. Scientific Hypothesis & Motivation (Following the R-X16 Autopsy)

Experiment `R-X16` tested whether a single continuous skew-symmetric gauge-wave connection $\Omega \in \mathfrak{so}(D)$ governed by the living-lattice Mother Primitive + Foundation CLR ($dK/dt \neq 0$, zero neural networks) could discover an intrinsic cross-place bridge between an open number line ($\mathrm{Aff}^+(\mathbb{R})$) and a wrapping modular clock ($SO(\varphi(W))$) with zero shared arithmetic clue pairs. `R-X16` produced strong `Z_30` wave-vs-sham signal (`16/16` wins) inside an overall pre-registered **FAILURE** (`0/5` gates), exposing three exact physical defects and two experimental-design defects:
1. **Open-line `×7` vertex stiffness (`Z_42` Gate 1):** Adding `×7` increased open-line source-vertex curvature by $e^{\ln 7} = 7$ vs $5$ (`1.54×` vertex load on top of $1/\sigma_{\rm cold}^2$), pushing `dt * eta_u * H_x` past the explicit RK2 stability ceiling `2.0` (`AdiabaticOneWave.lean`: `conformal_edge_source_curvature`, `rk2_midpoint_stability_iff`). **Fix:** Universal stiffness-matched open-line mobility $\eta_u(W) = \eta_u \cdot (30/W)$ (matching $\eta_\lambda, \eta_b, \eta_\Omega$).
2. **Premature `K_wave` CLR starvation while `env < 1`:** Activating living `K_wave` CLR before the RG reach window opened (`T_kw_start = 58 < T_win_open_end = 62`) forced `env * c_wave < 4/r = 0.80` on distant pairs, starving long-range springs even under perfect alignment (`premature_window_clr_starvation`). **Fix:** Activate living `K_wave` CLR strictly AFTER `env === 1.0` (`T_kw_start = T_win_open_end = 78.0`), followed by `20.0` units of strictly continuous-time, zero-clamp, zero-external-work autonomous Lyapunov settling (`[82.0, 102.0]`).
3. **Rapid RG widening vs. warped-line phase drift:** On `Z_42` (`SO(12)`), a warped open line introduces phase drift $(\delta_j - \delta_i) A$ (`phase_drift_warped_line_identity`), scrambling high harmonics unless `w_gate` co-evolves with a slower adiabatic RG widening (`[62.0, 78.0]`, after clean pre-wave settling `T_wave_on = 54.0`).
4. **Statistical resolution & held-out cross-place isolation:** Replace `R-X16`'s `n = 12` Holm-6 / `n = 16` Holm-8 families and `4`-site held-out masks (`25%` steps) with **`n = 24` worlds per empirical gate**, a focused **Primary Holm-4** family per gate (`sign_test_holm_rank1_bounds_n24_vs_n12` certifies exact conservative rank-1 null binomial bounds: `21/24` clears `0.001`, `20/24` clears `0.01`, and `19/24` clears `0.05` at worst-case rank 1, whereas `n = 12` Holm-6 fails `0.01` at `11/12` and even `0.001` at `12/12` at rank 1; later step-down ranks carry smaller multipliers `< m`), a constant `~20%` held-out cross-place correspondence slice (`6` sites on `Z_30`, `8` sites on `Z_42`), full-autonomous-window `[82.0, 102.0]` RK2 refinement on the settled winning replicate, descriptive sample-mean control-relative non-inferiority margins on `arch_held` / `fin_held`, and a clearly separated **Diagnostic Tier** for secondary ablations and exploratory readouts.

**Registered Pre-Autonomous External-Work Schedule (Matched Identically Across Arms):**
- `t ∈ [0.0, 24.0]`: cosine annealing of $\sigma_{\rm ar}$ from `1.40` to $\sigma_{\rm cold}(W)$; `K_fi` CLR ramp (`[15.0, 25.0]`); `K_ar` CLR ramp (`[20.0, 30.0]`).
- **`t = T_reaw = 34.0` (discrete matched pre-autonomous spring-floor maintenance intervention):** `K_ar <- max(K_ar, 0.35)` applied identically across all arms (`decoupled_reaw`, `one_wave_reaw`, `shuffled_reaw`, `frozen_kw_sham`) to revive open-line springs prematurely depleted during early hot annealing (`20.0` time units before wave activation and `48.0` time units before the autonomous window `[82.0, 102.0]`).
- `t ∈ [54.0, 78.0]`: wave activation (`[54.0, 55.0]` ramp to `w_lock_gate = 0.05`), local nearest-neighbor carrier lock (`[55.0, 62.0]`), and adiabatic co-evolving RG widening + gate ramp (`[62.0, 78.0]`, `w_gate: 0.05 -> 1.0`, `win_alpha: 1.0 -> 0.0`), with Gaussian reach statistics `std(x_train)`, chain-rule gradients, and carrier mobility computed **exclusively over training-mask sites**.
- `t ∈ [78.0, 82.0]`: post-window living `K_wave` CLR ramp (`env === 1.0`).
- **`t ∈ [82.0, 102.0]` (Autonomous Zero-Work Regime):** strictly continuous-time, **zero-clamp, zero-external-work** living-lattice evolution (`work_auto === 0.0`, no clamps, no schedule changes).

**Core Hypothesis:** Under one single universal living-lattice law across $W = 30$ ($SO(8)$) and $W = 42$ ($SO(12)$), with strictly disjoint open-line and compact-clock clue graphs (distinct graph semantics and zero shared undirected vertex pairs `{s, d}`, even after lie contamination; on `Z_30`, operator sets are also disjoint: open `(+1,+2,+3,×2,×3,×5)` vs. modular `(+7,+11,+13,×7,×11) mod 30`, while on `Z_42`, both places include `×5` under distinct open-line vs. modular-wrapping semantics with zero shared undirected pairs `{s, d}`) and `~20%` strictly held-out **cross-place correspondence sites** masked out from `F_wave`, active-window `std(x_train)` / carrier mobility, wave gradients, `K_wave` updates, and replicate-selection's `F_wave` term (while within-place `F_ar` and `F_fi` retain all `W` vertices so each place embeds every vertex in its own geometry):
1. All first-law conservation, invariance, exact Fréchet, bit-exact `.npz` restore, and full-autonomous-window `[82, 102]` RK2 convergence checks pass on both `Z_30` and `Z_42`.
2. Across `Z_30` (`25%` nominal lies), heavy-corruption `Z_30` (`35%` open / `25%` clock nominal lies), and higher-modulus `Z_42` in `SO(12)` (`25%` nominal lies), the living One-Wave Bridge discovers the hidden gauge-wave connection (`c_wave`, living-CLR `K_wave` amplification vs scrambled starvation, bidirectional out-of-sample held-site translation) AND significantly sharpens the open number line's hidden prime-logarithm scales (`lam_err`) relative to the matched decoupled baseline without degrading open-line or compact-clock held-out accuracy.

---

## 2. Seed Custody & Disjoint World Splits

- **Reserved DEV seeds (`10`):** `1090001..1090010` (strictly excluded from production).
- **Production seeds (`78`, strictly disjoint from `R-X11..R-X16`, pilots `890xxx`/`990xxx`, and `991xxx` exploratory diagnostics):**
  - Gate 1: `Z_30` `1000001..1000003` (`3`), `Z_42` `1000004..1000006` (`3`).
  - Gate 2 (`Z_30`, `25%` open / `25%` clock lies, `6` held sites): `1000007..1000030` (`n = 24`).
  - Gate 3 (`Z_30`, `35%` open / `25%` clock lies, `6` held sites): `1000031..1000054` (`n = 24`).
  - Gate 4 (`Z_42` `SO(12)`, `25%` open / `25%` clock lies, `8` held sites): `1000055..1000078` (`n = 24`).

Every generated world enforces `assert_strictly_disjoint_clues`: `0` shared undirected pairs `{s, d}` across all observed and held edges (truthful AND planted lies), `0` cross-place held-answer exposure, exact lie counts (nominal `25%` / `35%` rates denote fractions of truthful observed cards added as lies, `n_lies = round(frac_lie * n_truth)`, i.e. `~20.0%` and `~25.9%` of total observed edges), and strict cross-place held-site isolation in `F_wave`, active-window `std(x_train)` / carrier mobility, `W_pair`, `dKw`, replicate-selection's `F_wave` term, and training-only sham permutations (`perm_wave`).

---

## 3. Pre-Registered Four-Gate Confirmatory Pass/Fail Bar (`52` Literal Checks)

Exact one-sided paired binomial sign tests (`ties` within `1e-14` excluded; `p = 1.0` if all ties), step-down Holm-Bonferroni adjustment within each gate's Primary Holm-4 family (`score.py`), and deterministic `10,000`-resample paired bootstrap `95%` CIs (`mean` CI for bounded `[0, 1]` / spring metrics; `median` CI for unbounded `lam_err`). Overall pass requires **all 4 gates (`52/52` checks) to pass**.

### Gate 1 — First Laws, Exact Fréchet & Full-Window Autonomous Lyapunov (`n = 6`, `22` Checks)
1. `frechet_exact`: max central-FD relative error `<= 1e-8` across `D = 8`, `D = 12`, and `Omega = 0`.
2. `gauge_invariance_exact`: max 4-symmetry invariance error (translation, dilation, `O(D)` rotation, permutation) `<= 1e-12`.
3. For each of `z30` (`3` worlds) and `z42` (`3` worlds) (`10` checks each = `20` checks):
   - `{tag}_ortho` (`<= 1e-11`), `{tag}_det` (`<= 1e-11`), `{tag}_norm` (`<= 1e-12`), `{tag}_skew` (`<= 1e-14`), `{tag}_K_pos` (`min K_min > 0` & finite).
   - `{tag}_zero_work_auto`: `max work_auto == 0.0` on `[82.0, 102.0]`.
   - `{tag}_work_balance`: `max balance_err <= 1e-4` on `[82.0, 102.0]`.
   - `{tag}_monotone_auto`: `min min_dF_post >= -1e-6` across every autonomous step on `[82.0, 102.0]`.
   - `{tag}_restore_exact`: exact `.npz` round-trip `restore_state_diff == 0.0` and `restore_F_diff == 0.0`.
   - `{tag}_rk2_full_auto_refine`: across the **entire 20-unit autonomous window `[82.0, 102.0]`** starting from the winning replicate's `auto_start_snap_best`, `refine_ratio <= 0.30` (`dt → dt/2 → dt/4`) and `refine_pred_agree >= 0.95` across open-line held edges, compact-clock held edges, and BOTH directions (`x2q` and `q2x`) of held-site wave translation (valid unique winners `p1 != -1`).

### Gate 2 — `Z_30` Zero-Shared-Clues Intrinsic Bridge (`n = 24`, `25%` lies, `6` held sites, `10` Checks)
- **Primary Holm-4 (`4` checks):**
  1. `g2_c_wave_vs_shuffled`: `p_holm < 0.001`, `mean_diff >= 0.60`, `ci95_lo > 0`.
  2. `g2_K_wave_vs_shuffled`: `p_holm < 0.001`, `mean_diff >= 0.75`, `ci95_lo > 0`.
  3. `g2_held_trans_vs_shuffled` (`held_trans = 0.5*(x2q_held + q2x_held)`): `p_holm < 0.001`, `mean_diff >= 0.70`, `ci95_lo > 0`.
  4. `g2_lam_err_vs_decoupled` (`decoupled_lam_err - one_wave_lam_err`): `p_holm < 0.05`, `median_diff >= 0.005`, `median ci95_lo > 0`.
- **Absolute & Descriptive Sample-Mean Non-Inferiority Margins (`6` checks):**
  5. `g2_one_wave_c_wave_floor` (`>= 0.75`), 6. `g2_one_wave_K_wave_floor` (`>= 0.80`), 7. `g2_shuffled_K_wave_starved` (`<= 0.10`),
  8. `g2_one_wave_held_trans_floor` (`>= 0.75`),
  9. `g2_arch_noninferior_decoupled` (descriptive sample-mean margin: `mean >= decoupled - 0.05` and `>= 0.75`),
  10. `g2_fin_noninferior_decoupled` (descriptive sample-mean margin: `mean >= decoupled - 0.05` and `>= 0.80`).

### Gate 3 — `Z_30` Heavy-Corruption Stress (`n = 24`, `35%` open / `25%` clock lies, `6` held sites, `10` Checks)
- **Primary Holm-4 (`4` checks):**
  1. `g3_c_wave_vs_shuffled`: `p_holm < 0.001`, `mean_diff >= 0.55`, `ci95_lo > 0`.
  2. `g3_K_wave_vs_shuffled`: `p_holm < 0.001`, `mean_diff >= 0.70`, `ci95_lo > 0`.
  3. `g3_held_trans_vs_shuffled`: `p_holm < 0.001`, `mean_diff >= 0.65`, `ci95_lo > 0`.
  4. `g3_lam_err_vs_decoupled`: `p_holm < 0.05`, `median_diff >= 0.005`, `median ci95_lo > 0`.
- **Absolute & Descriptive Sample-Mean Non-Inferiority Margins (`6` checks):**
  5. `g3_one_wave_c_wave_floor` (`>= 0.72`), 6. `g3_one_wave_K_wave_floor` (`>= 0.75`), 7. `g3_shuffled_K_wave_starved` (`<= 0.10`),
  8. `g3_one_wave_held_trans_floor` (`>= 0.72`),
  9. `g3_arch_noninferior_decoupled` (descriptive sample-mean margin: `mean >= decoupled - 0.05` and `>= 0.75`),
  10. `g3_fin_noninferior_decoupled` (descriptive sample-mean margin: `mean >= decoupled - 0.05` and `>= 0.80`).

### Gate 4 — `Z_42` Higher-Modulus `SO(12)` Bridge (`n = 24`, `25%` lies, `8` held sites, `10` Checks)
- **Primary Holm-4 (`4` checks):**
  1. `g4_c_wave_vs_shuffled`: `p_holm < 0.001`, `mean_diff >= 0.55`, `ci95_lo > 0`.
  2. `g4_K_wave_vs_shuffled`: `p_holm < 0.001`, `mean_diff >= 0.60`, `ci95_lo > 0`.
  3. `g4_held_trans_vs_shuffled`: `p_holm < 0.001`, `mean_diff >= 0.65`, `ci95_lo > 0`.
  4. `g4_lam_err_vs_decoupled`: `p_holm < 0.05`, `median_diff >= 0.010`, `median ci95_lo > 0`.
- **Absolute & Descriptive Sample-Mean Non-Inferiority Margins (`6` checks):**
  5. `g4_one_wave_c_wave_floor` (`>= 0.70`), 6. `g4_one_wave_K_wave_floor` (`>= 0.60`), 7. `g4_shuffled_K_wave_starved` (`<= 0.10`),
  8. `g4_one_wave_held_trans_floor` (`>= 0.70`),
  9. `g4_arch_noninferior_decoupled` (descriptive sample-mean margin: `mean >= decoupled - 0.05` and `>= 0.75`),
  10. `g4_fin_noninferior_decoupled` (descriptive sample-mean margin: `mean >= decoupled - 0.05` and `>= 0.80`).

---

## 4. Diagnostic Tier (Non-Gating, Archived & Reported Transparently)

Logged without gating primary pass/fail:
- **Paired contrasts in `verdict.json` (`gates.gate{2,3,4}.diagnostics`):** separate `x2q_held` & `q2x_held` vs `shuffled`, training-site LOO (`x2q_loo`, `q2x_loo`), `med_ae` & `mae` vs `decoupled`, `lam_err` vs `shuffled`, paired inferential `arch_held`, `fin_held`, & `ord` vs `decoupled`, and Gate 2 `frozen_kw_sham` (`K_wave ≡ 0.45`) vs `shuffled` (`K_wave` starvation & `lam_err`).
- **Per-arm descriptive summaries in `summary.json` (and per-world rows in `raw_results.json`):** all arm-level metric means plus exploratory carrier-eigenangle spectroscopy (`omega_max_angle_deg`, `omega_n_active_planes`).

---

## 5. Explicit Non-Claims & Scope Boundaries

- `PROVEN (Lean 4)` covers the exact conformal curvature bound, scalar RK2 stability interval, premature-window vs. post-window Foundation CLR drift, warped-line phase-drift identity, conditional continuous-time autonomous ascent, and exact `Nat.choose` conservative rank-1 (first-step multiplier `m`, no-ties) null Holm sign-test bounds (`sign_test_holm_rank1_bounds_n24_vs_n12`) — **not** statistical power under an alternative distribution and **not** unconditional global convergence of discrete RK2 trajectories on noisy graphs.
- **Zero claim** toward the Prime Number Theorem, the Riemann Hypothesis, nontrivial zeros of $\zeta(s)$, or a global adelic product formula across all places.
