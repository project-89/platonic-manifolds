# Experiment R-X14 Pre-Registered Protocol — The Universal Composite-Ladder Collapse-Phase Diagram & Tail-Powered Closure

**Status:** Pre-registered prior to confirmatory production execution (zero post-hoc threshold edits).  
**Core Hypothesis:** Under the unchanged R-X13 autonomous degree-scaled equilibrium law ($\gamma_{d,\mathrm{eq}} = \alpha_{\mathrm{eq}} \bar{d} K^*(r)$ with $\alpha_{\mathrm{eq}} = 0.25$, $\beta = 12.0$, $r = 5.0$, $\dot{W}_{\mathrm{compact}} \equiv 0$, active living CLR from $t = 0$, zero live clamps on $K$ or $\lambda$), coupled non-Abelian $SO(D) \times S^{D-1}$ crystals and coupled Adelic $Aff^+(\mathbb{R}) \times SO(8)$ crystals simultaneously:
1. Suppress operational site-collision collapse ($\max_{i \neq j} \langle Q_i, Q_j \rangle \ge 0.95$) across the entire 4-rung 3-prime squarefree composite ladder ($\mathbb{Z}_{30} \subset SO(8)$, $\mathbb{Z}_{42} \subset SO(10)$, brand-new $\mathbb{Z}_{66} = 2\times 3\times 11 \subset SO(14)$, and brand-new $\mathbb{Z}_{70} = 2\times 5\times 7 \subset SO(12)$) while a fixed unscaled floor (`fixed_gd05`) suffers escalating collapses along the susceptibility order `30 → 42 → 66 → 70`.
2. Exhibit an empirical $\alpha$-phase transition across $\alpha \in \{0.03, 0.08, 0.15, 0.25, 0.45\}$ on $\mathbb{Z}_{42}$ and $\mathbb{Z}_{70}$, transitioning from shallow collapse ($\alpha = 0.03$) through the unchanged empirical operating point ($\alpha = 0.25$) up to $\alpha = 0.45$ (which exceeds the limiting $\varepsilon \to 0^+$ sufficient coefficient for the conditional $\mathbb{Z}_{42}$ ideal-witness comparison while remaining strictly empirical for dynamical collapse outcomes on both moduli).
3. Test fresh tail-powered (`n = 48`) confirmatory contrasts on high-degree $\mathbb{Z}_{30}$ (`live_eq vs fixed_gd05`, calibrated to R-X13's observed `R_batch = 8` onset regime) and coupled Adelic (`live_adelic_eq vs rx12_anneal_adelic`, preserving R-X13's `+0.10` finite-held gain margin at tighter `p_holm < 0.01`), and test confirmatory cross-place shared-bond rescue (`live_adelic_eq` Archimedean held accuracy vs `decoupled_places`) on `n = 48` fresh worlds.

**Explicit Non-Claims:** R-X14 makes **zero claim** toward the Prime Number Theorem, the Riemann Hypothesis, nontrivial zeros of $\zeta(s)$, or a global adelic product formula across all places. Gap 4 (`R-G6`: explicit-formula / spectral zeta-zero bridge) remains strictly deferred.

---

## 1. Formal Lean 4 Foundation Anchor (`prime_ladder_phase_proof/`)

- **Proof file:** `experiments/geometry_of_number/prime_ladder_phase_proof/PrimeLadderPhase.lean`
- **Pinned Foundation commit:** `18f6765b378fb3f6eda61cf53f9e10a4984bac7b` (`21` Lean 4 declarations — `11` main theorems + `10` supporting lemmas, `0 sorry`, standard axioms `[propext, Classical.choice, Quot.sound]` only, verified under both `-B` and `-B -O`).
- **Exact Scope & Qualification (`PROVEN (Lean 4)` vs `HYPOTHESIS → MEASURED`):**
  - **Squarefree composite universality:** The direct-sum prime-factor character minimax theorems (`direct_sum_character_minimax_upper_and_attainment`, `direct_sum_character_minimax_lower_bound`, and `direct_sum_minimal_sphere_realization`) apply to **arbitrary squarefree composites** $N = \prod_{j=1}^k p_j$ with pairwise distinct primes (`Function.Injective p`). The lower bound proves weight-optimality of $c^*(N) = 1 - 1/S(N)$ over all probability weightings within the direct-sum character family; the spherical realization constructs unit-sphere embeddings in additive direct-sum dimension $d = \sum_j (p_j - 1)$ without asserting a dimension-minimality lower bound over arbitrary non-direct-sum embeddings.
  - **Universal $O(d) \hookrightarrow SO(d+1)$ parity lift & horizon law:** `general_parity_lift_embeds_od_in_sod_plus_one` holds for every `d : ℕ`; `inverse_temperature_horizon_law` gives the exact iff $\Delta_{\log}(N, c, \beta, m) > 0 \iff \beta > \log((N-1)/(m-1))/(1-c)$ ($\beta_{\min}(N) = S(N)\log(N-1)$ at $m = 2$), and `beta12_horizon_separation_rx14_ladder_vs_210` proves $\{30, 42, 66, 70\}$ lie inside $\beta = 12$ while $N = 210$ lies beyond it.
  - **Conditional ideal-witness dominance vs operational collapse proxy:** `composite_ladder_global_quotient_dominance_and_ascent` is a **conditional ideal-witness comparison** on `Foundation.faithfulGaugeCapital` assuming exact true-edge alignment ($c = 1$) at resting bond $K^*(r)$, starved lie bonds $\varepsilon$, pairwise overlap $\le c^*(p)$, favorable combined bulk-penalty ordering (`hbulk`), and an exact $m$-to-1 multiplicity condition at **every** shadow site. By contrast, the empirical experiment tracks trajectories from random initialization and measures an **operational single-pair collapse proxy** ($\max_{i \neq j} \langle Q_i, Q_j \rangle \ge 0.95$). The formal theorem establishes neither dynamical convergence to the ideal witness nor formal exclusion of the single-pair proxy; all numerical collapse and accuracy outcomes across all $\alpha \in \{0.03, 0.08, 0.15, 0.25, 0.45\}$ remain strictly empirical (`HYPOTHESIS → MEASURED`).
  - **World-specific limiting sufficient coefficients ($\beta = 12, m = 2, r = 5, K^*(5) \approx 1.474270, \varepsilon \to 0^+$):**

| Modulus | Exact Contamination `\|E_lie\| / E` | Minimax `c*(N)` | Limiting `α_crit` (`ε → 0+`) | Relation to `α = 0.25` and `α = 0.45` |
|---|---:|---:|---:|---|
| `Z_30` (`SO(8)`) | `31/156 = 19.87%` | `29/59 ≈ 0.4915` | `0.378369` | `0.25 < α_crit` (empirical) |
| `Z_42` (`SO(10)`) | `45/225 = 20.00%` | `43/85 ≈ 0.5059` | `0.407033` | `0.25 < α_crit`; `0.45 > α_crit` (ideal-witness inequality holds for `0 < ε < 0.017292` under all theorem premises) |
| `Z_66` (`SO(14)`) | `74/369 = 20.05%` | `71/137 ≈ 0.5182` | `0.471533` | `0.25 < α_crit` (empirical) |
| `Z_70` (`SO(12)`) | `79/394 = 20.05%` | `81/151 ≈ 0.5364` | `0.525074` | `0.25 < 0.45 < α_crit` (both strictly empirical) |

  - **Normalization bridge:** `Foundation.clrCost` integrates from `1` to `K` whereas Python `clr_cost_exact` integrates from `0` to `K` (constant offset $\int_0^1 \Phi_5'(s)\,ds \approx 0.8325353744$ per bond, cancelling identically from all derivatives, relative surpluses, work balances, and fixed-graph comparisons); `Foundation` scalar `γ₂` corresponds to Python `g2 / N`.

---

## 2. Disjoint Seed Custody (`n = 193` Production Worlds + `10` Reserved DEV Worlds)

Strictly disjoint from R-X11 (`400001..400106`, `490001..490010`), R-X12 (`500001..500111`, `590001..590010`), R-X13 (`600001..600137`, `690001..690010`), and across all R-X14 gates (`587` total distinct seed IDs). `--mode dev` exercises 3 distinct reserved DEV seeds (`790001..790003`) for fast end-to-end smoke checks; the full `DEV_SEEDS` block (`790001..790010`) is reserved exclusively for non-confirmatory development diagnostics.

| Split | Seed Range | Count | World Family & Exact Contamination (`\|E_lie\| / E`) |
|---|---|---:|---|
| `DEV_SEEDS` | `790001..790010` | `10` | Reserved development/smoke seeds (`--mode dev` samples `790001..790003`) |
| `GATE1_Z70_SEEDS` | `700001..700003` | `3` | `Z_70 = 2×5×7` in `SO(12)`: `E = 394` (`79/394 = 20.05%` lies, `d_bar = 11.257`) |
| `GATE1_Z66_SEEDS` | `700004..700006` | `3` | `Z_66 = 2×3×11` in `SO(14)`: `E = 369` (`74/369 = 20.05%` lies, `d_bar = 11.182`) |
| `GATE1_ADELIC_SEEDS` | `700007..700009` | `3` | Coupled Adelic `Aff+(R) × SO(8)` on `{1..30}`: `37/187 = 19.79%` lies (`sh 18/90`, `ar 6/32`, `fi 13/65`) |
| `GATE2_Z30_TAIL_SEEDS` | `700010..700057` | `48` | High-deg 5-op `Z_30 = 2×3×5` in `SO(8)`: `E = 156` (`31/156 = 19.87%` lies, `d_bar = 10.400`) |
| `GATE3_LADDER_Z30_SEEDS` | `700058..700073` | `16` | Rung 1 `Z_30` in `SO(8)`: `E = 156` (`31/156 = 19.87%`, `d_bar = 10.400`, `c* = 29/59`) |
| `GATE3_LADDER_Z42_SEEDS` | `700074..700089` | `16` | Rung 2 `Z_42` in `SO(10)`: `E = 225` (`45/225 = 20.00%`, `d_bar = 10.714`, `c* = 43/85`) |
| `GATE3_LADDER_Z66_SEEDS` | `700090..700105` | `16` | Rung 3 `Z_66` in `SO(14)`: `E = 369` (`74/369 = 20.05%`, `d_bar = 11.182`, `c* = 71/137`) |
| `GATE3_LADDER_Z70_SEEDS` | `700106..700121` | `16` | Rung 4 `Z_70` in `SO(12)`: `E = 394` (`79/394 = 20.05%`, `d_bar = 11.257`, `c* = 81/151`) |
| `GATE4_PHASE_Z42_SEEDS` | `700122..700133` | `12` | `Z_42` in `SO(10)` 5-point `α ∈ {0.03, 0.08, 0.15, 0.25, 0.45}` sweep (`45/225 = 20.00%`) |
| `GATE4_PHASE_Z70_SEEDS` | `700134..700145` | `12` | `Z_70` in `SO(12)` 5-point `α ∈ {0.03, 0.08, 0.15, 0.25, 0.45}` sweep (`79/394 = 20.05%`) |
| `GATE5_ADELIC_TAIL_SEEDS` | `700146..700193` | `48` | Coupled Adelic `Aff+(R) × SO(8)` on `{1..30}` (`37/187 = 19.79%` total lies; finite `31/155 = 20.00%`) |

All worlds add `frac_lie = 0.25` relative to observed true edges (`n_lies = round(0.25 * |E_true|)`), yielding exact contaminated fractions `|E_lie|/E ∈ [18.75%, 20.05%]`.

---

## 3. Statistical Inference Standard (`score.py`)

- **Primary confirmatory $p$-value:** Exact one-sided binomial sign test on non-zero paired differences ($|d_i| > 10^{-14}$), testing $H_0: P(d_i > 0 \mid d_i \neq 0) \le 0.5$ (zero symmetry or normality assumptions; degenerate-safe when all pairs tie). For binary collapse indicators (`collapsed = 1` iff `max_cos >= 0.95`), this reduces identically to the exact one-sided McNemar test on discordant pairs.
- **Multiple testing:** Holm–Bonferroni step-down familywise error control applied independently within each Gate's confirmatory test family (`4 / 12 / 7 / 6` tests in Gates `2 / 3 / 4 / 5`).
- **Confidence intervals:** Deterministic 10,000-resample 95% percentile bootstrap CI on the paired mean difference (stratified within fixed modulus strata for pooled Gates 3 and 4).
- **Strict tie-breaking in accuracy:** Predictions use unique argmax/argmin within tolerance `1e-12` (ties count as misses, preventing collapsed shadows from scoring by index-0 luck).

---

## 4. Pre-Registered 5-Gate Confirmatory Specification (`93` Literal Evaluator Checks)

### Gate 1 — High-Dimension Compact (`Z_70 SO(12)`, `Z_66 SO(14)`) & Coupled Adelic First Laws (`n = 9`, `26` checks)
For every world in `GATE1_Z70_SEEDS` (`3`), `GATE1_Z66_SEEDS` (`3`), and `GATE1_ADELIC_SEEDS` (`3`):
- **Compact `Z_70` (`9`) & `Z_66` (`9`):** `{z70,z66}_zero_work` (`work_total == 0.0`), `{z70,z66}_monotone_all_t` (`min_dF_all >= -1e-6`), `{z70,z66}_K_pos` (`K_min > 0.0`), `{z70,z66}_ortho` (`ortho_err <= 1e-11`), `{z70,z66}_det` (`det_err <= 1e-11`), `{z70,z66}_norm` (`norm_err <= 1e-12`), `{z70,z66}_work_balance` (`balance_err <= 1e-2`), `{z70,z66}_restore_exact` (`restore_state_diff == 0.0 ∧ restore_F_diff == 0.0`), `{z70,z66}_rk2_refine` (`refine_ratio < 0.50 ∧ refine_pred_agree >= 0.90`).
- **Coupled Adelic (`8`):** `adelic_post_cool_monotone` (`min_dF_post_cool >= -1e-6`), `adelic_K_pos` (`K_min > 0.0`), `adelic_compact_invariants` (`ortho_err <= 1e-11 ∧ det_err <= 1e-11 ∧ norm_err <= 1e-12`), `adelic_sl2_det` (`sl2_det_err <= 1e-12`), `adelic_lam_unclipped` (`max_abs_lam < 3.0`), `adelic_work_balance` (`balance_err <= 1e-2`), `adelic_restore_exact` (`== 0.0`), `adelic_rk2_refine` (`refine_ratio < 0.50 ∧ refine_pred_agree >= 0.90`).

### Gate 2 — Fresh Tail-Powered High-Degree `Z_30` Confirmatory Contrast (`n = 48`, `9` checks)
Arms (`R_batch = 8, steps = 3200`): `live_eq`, `fixed_gd05`, `frozen_k_eq`, `abelian_so2_eq`.  
*Calibration note:* This is a **fresh confirmatory contrast** calibrated to R-X13's observed `R_batch = 8` onset regime on `Z_30` (`+9.5 pp` held accuracy, `+0.066` `max_cos`, `12.5%` `fixed_gd05` collapse rate), rather than repeating R-X13's `+0.15 / p_holm < 0.01` margin.
- **Thresholds (`5`):** `z30_held_ge_0.92`, `z30_comp_ge_0.92`, `z30_held_cos_ge_0.97`, `z30_wr_le_0.08`, `z30_collapse_rate_le_0.04`.
- **Holm-adjusted paired contrasts (`4`, all requiring `ci95_lo > 0`):**
  1. `held_vs_fixed_gd05` (`g2_z30_held_vs_fixed_gd05`): `p_holm < 0.05`, `mean_diff >= 0.05`
  2. `mcos_vs_fixed_gd05` (`g2_z30_mcos_vs_fixed_gd05`, lower better): `p_holm < 0.01`, `mean_diff >= 0.03`
  3. `cos_vs_frozen_k` (`g2_z30_cos_vs_frozen_k`): `p_holm < 0.01`, `mean_diff >= 0.04`
  4. `held_vs_abelian` (`g2_z30_held_vs_abelian`): `p_holm < 0.01`, `mean_diff >= 0.20`
- **Exploratory:** `g2_expl_z30_collapse_vs_fixed_gd05` (exact McNemar), `g2_expl_z30_wr_vs_fixed_gd05`, `g2_expl_z30_held_vs_frozen_k`.

### Gate 3 — 4-Modulus Squarefree Composite Ladder (`Z_30, Z_42, Z_66, Z_70`; `n = 64 = 16 × 4`, `29` checks)
Arms (`R_batch = 8, steps = 3200`): `live_eq`, `fixed_gd05`, `frozen_k_eq`, `abelian_so2_eq`, `live_nematic`.
- **Per-modulus thresholds (`16`) + pooled collapse cap (`1`):** For each `m ∈ {z30, z42, z66, z70}`: `{m}_held_ge_0.90`, `{m}_comp_ge_0.90`, `{m}_held_cos_ge_0.96`, `{m}_wr_le_0.10`; plus `ladder_collapse_rate_le_0.04`.
- **Holm-adjusted paired contrasts (`12`, all requiring `ci95_lo > 0`):**
  - Pooled stratified (`n = 64`, `p_holm < 0.001`): `pool_held_vs_fixed_gd05` (`>= 0.30`), `pool_mcos_vs_fixed_gd05` (lower better, `>= 0.25`), `pool_collapse_vs_fixed_gd05` (lower better, `>= 0.35`), `pool_cos_vs_frozen_k` (`>= 0.04`), `pool_held_vs_abelian` (`>= 0.25`), `pool_held_vs_nematic` (`>= 0.35`).
  - Per-OOD-modulus (`n = 16` each for `z42`, `z66`, `z70`): `{m}_held_vs_fixed_gd05` (`p_holm < 0.05`, `>= 0.25`), `{m}_mcos_vs_fixed_gd05` (lower better, `p_holm < 0.01`, `>= 0.20`).
- **Exploratory:** `g3_expl_z30_held_vs_fixed_gd05`, `g3_expl_z30_mcos_vs_fixed_gd05`, `g3_expl_pool_held_vs_frozen_k`, `g3_expl_pool_wr_vs_fixed_gd05`, and descriptive collapse-rate progression across `Z_30 → Z_42 → Z_66 → Z_70`.

### Gate 4 — Empirical $\alpha$-Phase Diagram on `Z_42` & `Z_70` (`n = 24 = 12 × 2`, `15` checks)
Paired 5-point sweep $\alpha \in \{0.03, 0.08, 0.15, 0.25, 0.45\}$ (`R_batch = 8, steps = 3200`) on `Z_42` (`SO(10)`) and `Z_70` (`SO(12)`).
- **Thresholds (`8`):** `z42_a25_held_ge_0.92`, `z42_a45_held_ge_0.92`, `z70_a25_held_ge_0.92`, `z70_a45_held_ge_0.92`, `z42_a25_collapse_le_0.10`, `z42_a45_collapse_le_0.10`, `z70_a25_collapse_le_0.10`, `z70_a45_collapse_le_0.10`.
- **Pooled stratified Holm-adjusted contrasts (`7`, `n = 24`, all `ci95_lo > 0`):**
  1. `pool_a25_held_vs_a03`: `p_holm < 0.01`, `>= 0.20`
  2. `pool_a45_held_vs_a03`: `p_holm < 0.01`, `>= 0.20`
  3. `pool_a25_mcos_vs_a03` (lower better): `p_holm < 0.001`, `>= 0.25`
  4. `pool_a45_mcos_vs_a03` (lower better): `p_holm < 0.001`, `>= 0.25`
  5. `pool_a25_collapse_vs_a03` (lower better): `p_holm < 0.01`, `>= 0.30`
  6. `pool_a45_mcos_vs_a08` (lower better): `p_holm < 0.001`, `>= 0.06`
  7. `pool_a45_wr_vs_a08` (lower better): `p_holm < 0.001`, `>= 0.01`
- **Exploratory:** `g4_expl_a45_held_vs_a25`, `g4_expl_a45_mcos_vs_a25`, `g4_expl_a45_wr_vs_a25`, `g4_expl_a25_mcos_vs_a15`, and descriptive upward shift of the empirical collapse knee from `Z_42` to `Z_70`.

### Gate 5 — Tail-Powered Coupled Adelic Closure & Cross-Place Rescue (`n = 48`, `14` checks)
Arms (`R_batch = 8, steps = 6000`): `live_adelic_eq`, `rx12_anneal_adelic`, `decoupled_places`, `frozen_k_adelic`.  
*Calibration note:* Preserves R-X13 Gate 6's exact `+0.10` finite-held gain margin (`fin_held_vs_rx12_anneal >= 0.10`) while tightening adjusted significance from `p_holm < 0.05` to `p_holm < 0.01` on `n = 48` fresh worlds, adds confirmatory collapse-rate superiority (`>= 0.12`), and promotes cross-place Archimedean rescue (`arch_held_vs_decoupled`) to confirmatory status.
- **Thresholds (`8`):** `arch_held_ge_0.88`, `ord_ge_0.96`, `lam_err_le_0.22`, `fin_held_ge_0.92`, `fin_cos_ge_0.97`, `fin_collapse_rate_le_0.04`, `w_sh_le_0.10`, `adelic_log_ratio_err_le_0.28` (`<= 0.28` and `live_adelic_log_ratio_n_valid >= 4.5`).
- **Holm-adjusted paired contrasts (`6`, all `ci95_lo > 0`):**
  1. `fin_held_vs_rx12_anneal` (`g5_fin_held_vs_rx12_anneal`): `p_holm < 0.01`, `>= 0.10`
  2. `mcos_vs_rx12_anneal` (`g5_mcos_vs_rx12_anneal`, lower better): `p_holm < 0.001`, `>= 0.10`
  3. `fin_collapse_vs_rx12_anneal` (`g5_fin_collapse_vs_rx12_anneal`, lower better): `p_holm < 0.01`, `>= 0.12`
  4. `arch_held_vs_decoupled` (`g5_arch_held_vs_decoupled`): `p_holm < 0.01`, `>= 0.05`
  5. `arch_held_vs_frozen` (`g5_arch_held_vs_frozen`): `p_holm < 0.001`, `>= 0.15`
  6. `fin_cos_vs_frozen` (`g5_fin_cos_vs_frozen`): `p_holm < 0.001`, `>= 0.03`
- **Exploratory:** `g5_expl_fin_held_vs_frozen`, `g5_expl_fin_held_vs_decoupled`, `g5_expl_arch_held_vs_rx12`, `g5_expl_w_sh_vs_decoupled`.
