# Experiment R-X13 Pre-Registered Protocol: The Degree-Scaled Autonomous Equilibrium Law & Universal Multi-Prime Crystal Closure

**Status:** Pre-registered specification (locked before running production seeds `600001..600137`).  
**Companion Lean 4 Proof Packet:** `experiments/geometry_of_number/prime_tower_equilibrium_proof/PrimeTowerEquilibrium.lean` (`15` verified declarations, `0 sorry`, axioms $\subseteq$ `[propext, Classical.choice, Quot.sound]`, Foundation pin `18f6765b378fb3f6eda61cf53f9e10a4984bac7b`).  
**Predecessor:** Experiment R-X12 (`PIN = e88cc1ea6f27dd2d9c049ab7933366273d368239`, `ARCHIVE = 8aa78e9acd97021b76e5b948d3340dda557f4341`, `4/6` gates passed).

## 1. Scientific Motivation, Universal Law & Formal/Empirical Division

R-X12 closed online fiber spawning (Gate 3), clean and corrupted open `{1..30}` recovery (Gate 4), and causal bond-memory forks (Gate 5), while exposing a single remaining Gap 2 obstruction: compact `SO(8)` lattices in Gate 2 and Gate 6 still collapsed onto prime-divisor quotients ($\mathbb{Z}_{15}, \mathbb{Z}_{10}, \mathbb{Z}_6$) because R-X12's annealing cooled down to a fixed shallow floor (`gd_cold = 0.50`, `beta = 10.0`) independent of vertex degree $\bar{d} = 2E/N$.

R-X13 derives and tests **ONE universal dimensionless autonomous equilibrium law** across every compact crystal, degree regime, prime modulus, developmental spawn, and joint Adelic lattice:

$$\gamma_{d,\mathrm{eq}}(N, E, r) = \alpha_{\mathrm{eq}} \cdot \bar{d} \cdot K^*(r), \qquad \bar{d} = \frac{2E}{N}, \quad \alpha_{\mathrm{eq}} = 0.25, \quad \beta = 12.0,$$

where $K^*(r) > 0$ is the unique aligned Foundation CLR resting bond solving $R_0(K^*) = 2K^*/r$ (`clr_fixed_point_exists_unique`).

- **What is `PROVEN (Lean 4)` (exact conditional scope):**
  1. Existence/uniqueness of $K^*(r)$ for $r > 4$, global maximality of aligned edge capital at $K^*(r)$, strictly negative instantaneous CLR drift below $4/r$, closed-form zero-integral **relative** resting surplus bound `(K* - Φ_r(K*)) - (ε - Φ_r(ε)) ≤ (1 - 4/r) K* + ε (4/r + 1)` for `0 < ε ≤ K*`, and conditional instantaneous lie cauterization (`faithful_lie_cauterization_from_separation`, requiring exact true transport and pairwise separation `< 4/r`).
  2. Conditional global quotient dominance (`degree_scaled_global_quotient_dominance`): assuming exact true-edge alignment, prescribed resting/starved bonds (`K*` on true edges, `ε` on lies), site separation, bulk-penalty ordering, and positive `Δ_log > 0`, the faithful configuration strictly beats the collapsed quotient shadow in `Foundation.faithfulGaugeCapital` whenever $\gamma_d > \frac{\beta \rho_{\mathrm{lie}} s_{\mathrm{bound}}}{2\Delta_{\log}} \bar{d}$ (where $\rho_{\mathrm{lie}} = |E_{\mathrm{lie}}|/E$ is the actual contaminated edge fraction). The extensive factor $N$ cancels identically between $|E_{\mathrm{lie}}|$ and $N(\gamma_d/\beta)\Delta_{\log}$, though $\Delta_{\log}$ itself still depends weakly on $N$/modulus. Because this worst-case sufficient bound requires $\alpha > 0.407033$ for the `Z_42` witness (`m=2`, $\rho_{\mathrm{lie}} = 45/225 = 0.20$) even as $\varepsilon \to 0^+$, the experimental operating point $\alpha_{\mathrm{eq}} = 0.25$ is explicitly an **empirically tested hypothesis**, not deduced from the worst-case bound.
  3. Zero-work autonomous compact `MonotoneOn` ascent on `[0, T]` (`autonomous_degree_scaled_compact_ascent_on_interval`).
  4. Constructive unit-sphere upper-bound witnesses proving pairwise separation `< 4/5` for both $\mathbb{Z}_{30}$ in $S^7 \subset \mathbb{R}^8$ (`≤ 29/59 < 4/5`) and brand-new prime modulus $\mathbb{Z}_{42} = \mathbb{Z}_2 \times \mathbb{Z}_3 \times \mathbb{Z}_7$ in $S^9 \subset \mathbb{R}^{10}$ (`≤ 43/85 < 4/5`) — constructive upper-bound witnesses without universal optimality lower bounds — together with exact `SO(10)` orthogonality, `det = +1`, commuting multipliers $M_5, M_{11}$, non-Abelian affine twists, and exact transport for $\mathbb{Z}_{42}$.
  5. Conditional coupled Adelic first law (`adelic_coupled_first_law_pointwise`, `adelic_coupled_interval_pos_and_post_cool_ascent`): given the fixed-bond geometric derivative identities (`D_ar + Ẇ_σ` and `D_fi`, with `Ẇ_fi ≡ 0`), proves the exact factor-of-2 shared-bond dissipation `2 ∑ η_K R_0(K_sh) (Φ'_r(K_sh) - c_sh)²`, automatic `[0, T]` bond positivity from the linear barrier, and post-cooling `MonotoneOn` ascent given pointwise nonnegative post-cooling total derivative. Full RK2 coupled work balance is verified empirically in Gate 1c.
- **What is tested empirically (`HYPOTHESIS → MEASURED`):**
  1. Whether the single autonomous constant-parameter law ($\alpha_{\mathrm{eq}} = 0.25, \beta = 12.0$, zero compact annealing schedule, active CLR from $t = 0$) closes R-X12's Gate 2 and Gate 6 failures and eliminates quotient collapse without losing accuracy or sharp lie cauterization.
  2. Whether the exact same law generalizes **out of distribution** with zero re-tuning to high-degree 5-operator $\mathbb{Z}_{30}$ ($\bar{d} \approx 10.4$) and brand-new prime modulus $\mathbb{Z}_{42}$ in $SO(10)$ ($\bar{d} \approx 10.7$), while fixed shallow repulsion (`gd = 0.50`) collapses catastrophically.
  3. Whether substituting the universal cold floor $\gamma_{d,\mathrm{eq}}$ into Gate 4 (`Z_6 D=4 → Z_30 D=9` product-bundle spawn) and Gate 6 (coupled `Aff+(R) × SO(8)` adelic crystal) closes all 6 gates simultaneously.

## 2. Numerical Conventions, Normalization, Corruption Convention & Control Budgets

- **Zero neural networks, zero backpropagation, zero clamps, strictly living dynamics (`dK/dt ≠ 0`):** Every designated living arm evolves `K` continuously with strictly positive mobility `η_K(t) > 0`, exact small-`K` Taylor expansions (`K < 1e-4`), fail-fast positivity checks (`K > 0`), and fail-fast conformal scale checks (`|λ| ≤ 20`). Compact `live_eq` runs completely autonomously from $t = 0$ with constant $\gamma_{d,\mathrm{eq}}$, constant $\eta_K$, and $\dot W \equiv 0$. Deliberately frozen-bond controls (`frozen_k_eq`, `frozen_k_anneal`, `frozen_k_adelic`, `preserved_k_held`, `scrambled_k_held`) hold `dK/dt ≡ 0` identically.
- **Capital normalization & Lean-to-Python mapping:** `Foundation.Rung0.JointCoherenceAscent.clrCost` integrates maintenance cost from `1`, whereas `physics.py:clr_cost_exact` integrates from `0` via 16-point Gauss–Legendre quadrature. At `r = 5`, the constant additive offset is `∫_0^1 Φ_5'(s) ds ≈ 0.8325353744` per bond; it cancels identically from all derivatives, relative surpluses, work balances `ΔF`, and fixed-graph comparisons. In compact `SO(D)`, the Lean parameter `γ_2` maps to Python `g2 / N`.
- **Corruption convention (added lies vs contaminated edge fraction):** `worlds.py:_plant_lies` plants `round(len(obs_true) * frac_lie)` **added lies** on top of observed true edges. The exact contaminated edge fractions `ρ_lie = |E_lie| / E` across corrupted gates are:
  - Gate 2 corrupt (`+20%` added lies): `14 / 86 = 16.28%`
  - Gate 3a High-Deg `Z_30` (`+25%` added lies): `31 / 156 = 19.87%`
  - Gate 3b High-Deg `Z_42` (`+25%` added lies): `45 / 225 = 20.00%`
  - Gate 5 Open `{1..30}` (`+25%` added lies): `24 / 122 = 19.67%`
  - Gate 6 Adelic (`+25%` added lies per sector): `37 / 187 = 19.79%` total (`18 / 90` shared, `6 / 32` Archimedean-only, `13 / 65` finite-only)
  Actual `|E_lie| / E` is used for all theorem comparisons.
- **Strict unique tie-breaking:** Every site prediction (`_unique_argmax` for compact cosine transport, `_unique_argmin` for 1D conformal transport, and unique mode in `run_transition_table`) requires a unique winner (`tol = 1e-12` for continuous scores, strict unique mode for integer counts), preventing collapsed states from earning index-0 tie-break credit.
- **Control budgets & fairness:**
  - *Single-mechanism RK2 ODE ablations* share identical `(steps, R_batch)` and autonomous/cooling schedules within each gate: Gate 2 (`3200 × 8`), Gate 3 (`3200 × 8`), Gate 4 (`3200 × 10`, equal inherited `R_quot` enforced fail-fast; `rx11_spawn_d8` uses historical `beta = 10.0, gd = 0.50, k0 = 0.80`), Gate 5 (`7000 × 8`; `compact_so8` uses matched `7000 × 8` RK2 compute on `SO(8)`), Gate 6 (`6000 × 8`, identical `T_cool = 24.0, T_k_start = 20.0, T_k_span = 10.0` across all arms).
  - *Historical R-X12 baselines* (`rx12_anneal`, `rx12_anneal_adelic`) receive their own best R-X12 annealing schedules (`2.50 → 0.50` on 3-op Gate 2; `5.50 → 0.50` on 5-op Gate 3 and Gate 6, `beta = 10.0`) at matched `(steps, R_batch)`.
  - *Classical non-ODE algebraic baselines* use standard iterative budgets separate from RK2 step counts: `transition_table` (exact unique empirical mode), `huber_irls_procrustes` (`40` alternating SVD/IRLS iterations × `8` restarts), and `irls_aff` (`50` alternating affine IRLS iterations × `8` restarts).
  - *Developmental-lineage input declaration (Gate 4 & Gate 1b):* Gates 1a, 1c, 2, 3, 5, and 6 receive **zero labels or class memberships** (only anonymized transition triples). Gate 4 (and Gate 1b spawn audit) explicitly uses developmental parent–child lineage `q_map : V_30 → V_6` identically across all warm arms (`spawn_product_d9`, `spawn_direct_d9`, `rx11_spawn_d8`, `frozen_d4`).

## 3. Disjoint Seed Splits (`n = 137` Production Worlds)

- `DEV_SEEDS`: `690001..690010` (calibration & unit tests only; never scored).
- `PRODUCTION_SEEDS` (`600001..600137`, strictly disjoint from `DEV_SEEDS`, R-X11 `400001..400106`/`490001..490010`, and R-X12 `500001..500111`/`590001..590010`). World generation uses a deterministic per-world `np.random.default_rng(seed)` stream (`worlds.py`), while every solver/arm/fork initialization uses a separate SHA-256 purpose-isolated stream `_sub_seed(world_seed, gate_tag, purpose)` (`run.py`):
  - Gate 1: `600001..600003` (compact), `600004..600006` (spawn), `600007..600009` (adelic)
  - Gate 2: `600010..600025` (`16` clean 3-op `Z_30`), `600026..600045` (`20` corrupt @ `+20%` added lies)
  - Gate 3: `600046..600061` (`16` high-degree 5-op `Z_30` @ `+25%` added lies in `SO(8)`), `600062..600077` (`16` OOD 5-op `Z_42` @ `+25%` added lies in `SO(10)`)
  - Gate 4: `600078..600097` (`20` online `Z_6 → Z_30` worlds)
  - Gate 5: `600098..600117` (`20` corrupted open `{1..30}` @ `+25%` added lies + `20` matched causal bond-memory forks)
  - Gate 6: `600118..600137` (`20` joint Adelic `Aff+(R) × SO(8)` worlds @ `+25%` added lies)

## 4. Pre-Registered Six-Gate Decision Rules (`91` Checks Total)

All confirmatory paired comparisons use `score.py:paired_inference`: exact one-sided binomial sign test on non-zero paired differences (`|d_i| > 1e-14`, `H_0: P(d_i > 0 | d_i ≠ 0) ≤ 0.5`), deterministic 10,000-draw percentile bootstrap 95% CI (stratified for pooled exploratory contrasts), companion Wilcoxon signed-rank `p`, and Holm–Bonferroni correction within each gate's confirmatory family. **Every confirmatory paired check below requires `ci95_lo > 0.0` in addition to the listed `p_holm` and mean-gain (`mean_diff`) thresholds.** Normalized work-balance error is `max_b |ΔF_b - ∫ Ḟ_b dt| / (|ΔF_b| + 1)`.

- **Gate 1 (`26` checks, no Holm family):** Across all 3 worlds each of:
  - *Autonomous compact (`9`):* `work_total == 0.0`, `min_dF_all >= -1e-6`, `K_min > 0.0`, `ortho_err <= 1e-11`, `det_err <= 1e-11`, `norm_err <= 1e-12`, `balance_err <= 1e-2`, exact zero-step NPZ restore (`restore_state_diff == 0.0` and `restore_F_diff == 0.0`), RK2 refinement (`refine_ratio < 0.50` and full-horizon `refine_pred_agree >= 0.90`).
  - *Product-bundle spawn (`9`):* `min_dF_post_rel >= -1e-6`, `max_fiber_norm_err <= 1e-12`, `handoff_jump <= 1e-12`, `K_min > 0.0`, `ortho_err <= 1e-11` and `det_err <= 1e-11`, final full-sphere `norm_err <= 1e-12`, `balance_err <= 1e-2`, exact zero-step NPZ restore (`== 0.0`), RK2 refinement (`refine_ratio < 0.50` and `refine_pred_agree >= 0.90`).
  - *Coupled Adelic (`8`):* `min_dF_post_cool >= -1e-6`, `K_min > 0.0`, compact invariants (`ortho_err <= 1e-11`, `det_err <= 1e-11`, `norm_err <= 1e-12`), `sl2_det_err <= 1e-12`, unclipped conformal scale `max_abs_lam < 3.0`, `balance_err <= 1e-2`, exact zero-step NPZ restore (`== 0.0`), RK2 refinement (`refine_ratio < 0.50` and `refine_pred_agree >= 0.90`).

- **Gate 2 (`11` checks, Holm family size `6`):**
  - *Thresholds (`5`):* clean `live_eq` mean `held >= 0.95`, `comp >= 0.95`; corrupt `live_eq` mean `held >= 0.90`, `comp >= 0.92`, `W_r <= 0.12`.
  - *Confirmatory contrasts (`6`, all require `p_holm < 0.01` and `ci95_lo > 0`):* clean `live_eq_held` vs `abelian_so2_eq_held` (`mean_diff >= 0.20`); corrupt `live_eq_held` vs `live_nematic_held` (`mean_diff >= 0.15`), vs `frozen_k_eq_held` (`mean_diff >= 0.10`), vs `ungated_clr_eq_held` (`mean_diff >= 0.10`), vs `abelian_so2_eq_held` (`mean_diff >= 0.15`), and vs `transition_table_held` (`mean_diff >= 0.15`). Historical `rx12_anneal`, `fixed_gd05`, and classical robust baselines (`huber_flow`, `tukey_flow`, `huber_irls_procrustes`) are reported transparently as exploratory comparisons.

- **Gate 3 (`16` checks, Holm family size `8`):**
  - *Thresholds (`8`):* On BOTH high-degree `Z_30` (`SO(8)`) and OOD prime modulus `Z_42` (`SO(10)`): mean `held >= 0.90`, `comp >= 0.90`, `held_cos >= 0.96`, `W_r <= 0.10`.
  - *Confirmatory contrasts (`8`, all require `p_holm < 0.01` and `ci95_lo > 0`):*
    - High-Deg `Z_30`: `live_eq_held` vs `fixed_gd05_held` (`mean_diff >= 0.15`), vs `live_nematic_held` (`mean_diff >= 0.25`), vs `abelian_so2_eq_held` (`mean_diff >= 0.15`), and continuous `live_eq_held_cos` vs `frozen_k_eq_held_cos` (`mean_diff >= 0.03`).
    - High-Deg `Z_42`: `live_eq_held` vs `fixed_gd05_held` (`mean_diff >= 0.25`), vs `live_nematic_held` (`mean_diff >= 0.25`), vs `abelian_so2_eq_held` (`mean_diff >= 0.15`), and continuous `live_eq_held_cos` vs `frozen_k_eq_held_cos` (`mean_diff >= 0.03`).

- **Gate 4 (`11` checks, Holm family size `4`):**
  - *Trigger & threshold checks (`7`):* `max|ΔPR| <= 1e-11`, `max|ΔInfoNCE - (γ_d/β) log 5| <= 1e-11`, `20/20` InfoNCE triggered, `0/20` Nematic triggered; `spawn_product_d9` mean `held >= 0.85`, mean `Z_6` retention `>= 0.85`, plasticity gap (`mean_cold_d9_held - mean_spawn_product_d9_held`) `<= 0.12`.
  - *Confirmatory contrasts (`4`, all require `p_holm < 0.01` and `ci95_lo > 0`):* `spawn_product_d9_held` vs `frozen_d4_held` (`mean_diff >= 0.40`), vs `nematic_trig_held` (`mean_diff >= 0.40`), vs `rx11_spawn_d8_held` (`mean_diff >= 0.10`); and `spawn_product_d9_z6_retain_r` vs `cold_d9_z6_retain_r` (`mean_diff >= 0.30`).

- **Gate 5 (`16` checks, Holm family size `8`):**
  - *Threshold & restore checks (`8`):* Corrupt open `{1..30}` mean `ord >= 0.97`, `held >= 0.88`, `lam_err <= 0.22`, `zero_spread_units <= 0.80`, `n_hat_mae <= 2.00`, `W_r <= 0.18`, `max_y <= 0.04`; exact zero-step NPZ fork restore (`restore_state_diff == 0.0` and `restore_F_diff == 0.0` on all 20 worlds).
  - *Confirmatory contrasts (`8`, all require `p_holm < 0.01` and `ci95_lo > 0`):*
    - Open `{1..30}` (`5`): `live_held` vs `frozen_k_held` (`mean_diff >= 0.15`), vs `ungated_clr_held` (`mean_diff >= 0.15`), vs `irls_aff_held` (`mean_diff >= 0.15`); `live_held_mult` vs `mult_only_held_mult` (`mean_diff >= 0.15`); and `live_comp` vs `compact_so8_comp` (`mean_diff >= 0.15`).
    - Causal bond-memory fork (`3`): `preserved_k_held` vs `scrambled_k_held` on held accuracy (`mean_diff >= 0.25`), global order `ord` (`mean_diff >= 0.05`), and lower-is-better `lam_err` (`ci95_lo > 0`, `p_holm < 0.01`).

- **Gate 6 (`11` checks, Holm family size `4`):**
  - *Thresholds (`7`):* Joint Adelic `Aff+(R) × SO(8)` (`n=20`, `+25%` added lies): mean `arch_held >= 0.88`, `ord >= 0.96`, `lam_err <= 0.22`, `fin_held >= 0.90`, `fin_cos >= 0.97`, `w_sh <= 0.12`, `adelic_log_ratio_err <= 0.28` with mean valid count `adelic_log_ratio_n_valid >= 4.5`.
  - *Confirmatory contrasts (`4`, all require `ci95_lo > 0`):* `live_arch_held` vs `frozen_arch_held` (`p_holm < 0.01`, `mean_diff >= 0.15`); `live_fin_cos` vs `frozen_fin_cos` (`p_holm < 0.01`, `mean_diff >= 0.03`); `live_fin_held` vs `rx12_fin_held` (`p_holm < 0.05`, `mean_diff >= 0.10`); and lower-is-better max off-diagonal cosine `rx12_max_cos - live_max_cos >= 0.10` (`p_holm < 0.05`).

## 5. Explicit Non-Claims

R-X13 makes no claim toward the Prime Number Theorem, the Riemann Hypothesis, nontrivial zeta zeros, or a global adelic product formula; Gap 4 (`R-G6`) remains strictly deferred. All 6 gates (`91` checks) are evaluated without post-hoc threshold edits or world exclusions.
