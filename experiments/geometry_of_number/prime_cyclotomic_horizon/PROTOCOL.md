# Experiment R-X15 Pre-Registered Protocol — The Ramanujan–Cyclotomic Horizon Law & Galois Orbit Closure of Multi-Prime Crystals

**Status:** Pre-registered prior to confirmatory production execution (zero post-hoc threshold edits).  
**Core Hypothesis:** Under the **exact unchanged R-X13/R-X14 autonomous zero-work degree-scaled equilibrium law** ($\gamma_{d,\mathrm{eq}} = \alpha_{\mathrm{eq}} \bar{d} K^*(r)$ with $\alpha_{\mathrm{eq}} = 0.25$, $\beta = 12.0$, $r = 5.0$, $\dot{W} \equiv 0$, active Foundation CLR from $t = 0$, zero live clamps on $K$, zero neural networks, zero operator labels):
1. **Ambient-Dimension and Multiplier-Subgroup Dissociation on `Z_70` (Resolving R-X14's Gate 3 Miss):** Formally, a $D$-dimensional invariant real character support for $\mathbb{Z}_N \rtimes H$ ($H = \langle m_1, m_2 \rangle$) must contain complete $\pm H$-orbits whose dimensions sum to $\le D$. On $\mathbb{Z}_{70} = 2\cdot 5\cdot 7$, `48/68` nonzero non-involution characters (`24` primitive order-`70` + `24` order-`35`) have `24D` $\pm\langle \times 3, \times 11\rangle$-orbits (`> 12D`), whereas every character has $\pm\langle \times 29, \times 11\rangle$-orbit $\le 12\text{D}$ (note: lower-order non-primitive realizations on `order-10 ⊕ order-14` still exist mathematically in `10D ⊂ 12D`, consistent with nonzero partial capture in `SO(12)`). Empirically, with ZERO change to the physical ODE, **both** shrinking the multiplier subgroup inside the exact same `SO(12)` (`(×29, ×11)` vs `(×3, ×11)`) **and** expanding the ambient sphere (`SO(24)` / `SO(32)` vs `SO(12)`) decisively raise global-crystal basin capture and close R-X14's `Z_70` unseen-composition failure (and held-cosine failure in `SO(32)`), while `fixed_gd05` (`γ_d = 0.50` baseline) and `frozen_k_eq` controls inside `SO(32)` confirm superiority over the fixed-repulsion baseline and causal necessity of living CLR (`dK/dt ≠ 0`). Spectral Fourier decomposition (`prim_power`, `multi_prime_power`) is reported as an exploratory mechanism diagnostic.
2. **Causal Fork — Discontinuous Dimension Expansion, Matched Same-Dimension Perturbation & Strictly Depleted-Bond Re-Awakening (`SO(12) → SO(32)`):** Starting from the identical `1200`-step `SO(12)` living snapshot on $\mathbb{Z}_{70}$ (`×3, ×11`), the label-free operator frustration spread `frust_b = max_a(c_bar_a) - min_a(c_bar_a)` selectively identifies frustrated trajectories (`frust_b > 0.15`, firing far more frequently on full-orbit `×3, ×11` than on small-orbit `×29, ×11`). Unlike Gate 1's exact zero-work isometric zero-padding (`ε = 0, ΔF = 0`), Gate 3's online rescue applies an explicitly **non-zero-work discontinuous intervention** at `step = 1200` (recorded via exact instantaneous `ΔF` and `ΔG` jumps, followed by autonomous zero-work evolution for steps `1200..3200`) combining: (a) dimension expansion `SO(12) → SO(32)` with an orthogonal-fiber symmetry-breaking kick (`ε = 1/√2`), and (b) strictly non-weakening depleted-bond re-awakening on the single most-frustrated anonymous operator (`a* = argmin_a c_bar_a`, `K_{a*} ← max(K_{a*}, k0)` so healthy bonds `K >= k0` are never weakened). Including a **matched same-dimension `SO(12)` tangent-kick + depleted-bond re-awakening control** (`stay_kick_reaw`, matched in per-vertex angular displacement `⟨Q_kick, Q⟩ = 1/√2` and identical depleted-bond re-awakening inside `SO(12)`, with both combined discontinuous jumps `jump_dF_kick_reaw` and `jump_dF_spawn_reaw` logged separately since equal angular rotations in different ambient spaces perturb pairwise alignments by slightly different amounts) directly isolates ambient dimension expansion from the symmetry-breaking kick itself, while crossing against `spawn_dead` (`SO(12) → SO(32)` without bond re-awakening) and `stay_reaw` (`SO(12)` with bond re-awakening only) isolates both components causally.
3. **High-Dimension Ambient Breakthrough Beyond the Direct-Sum $\beta = 12$ Horizon (`Z_105` Odd 3-Prime & `Z_210` 4-Prime Primorial):** Formally, additive direct-sum analytic witnesses $\bigoplus_j \mathbb{Z}_{p_j}$ suffer $c^*_{\oplus}(N) \to 1$ as prime count grows (pushing 4-prime primorial $\mathbb{Z}_{210} = 2\cdot 3\cdot 5\cdot 7$ to `c* = 383/593 ≈ 0.6459`, `β_min = 15.086 > 12`, strictly outside the `β = 12` horizon), whereas multiplicative Ramanujan–Cyclotomic tensor witnesses on $S^{\varphi(N)-1}$ cap off-diagonal crowding at $\frac{1}{(p_0 - 1)(p_1 - 1)} \le \frac{1}{2}$ **for all squarefree composites regardless of prime count** and automatically satisfy $\det(M_m) = +1 \in SO(\varphi(N))$ with zero parity axis whenever $N$ has $\ge 2$ distinct odd prime factors (with `32D` composite witness `Z_30 ⊕ Z_70` achieving `c = 3/7`). Empirically, Gates 4 and 5 compare unrestricted ambient `SO(48)` against unrestricted direct-sum-dimension `SO(14)` (not constrained to direct-sum Fourier modes) plus `fixed_gd05`, `frozen_k_eq`, and `abelian_so2_eq` on odd 3-prime $\mathbb{Z}_{105} = 3\cdot 5\cdot 7$ and 4-prime primorial $\mathbb{Z}_{210} = 2\cdot 3\cdot 5\cdot 7$, keeping Fourier divisor-spectrum decomposition (`multi_prime_power`) explicitly exploratory.

**Explicit Non-Claims:** R-X15 makes **zero claim** toward the Prime Number Theorem, the Riemann Hypothesis, nontrivial zeros of $\zeta(s)$, or a global adelic product formula across all places. Gap 4 (`R-G6`) remains strictly deferred. Observing zero empirical collapses on finite batches does not establish zero population collapse risk, and `fixed_gd05 = 0.50` vs scaled `γ_d ≈ 4.1–4.4` tests baseline superiority rather than isolating degree scaling from magnitude alone.

---

## 1. Formal Lean 4 Foundation Anchor (`prime_cyclotomic_horizon_proof/`)

- **Proof file:** `experiments/geometry_of_number/prime_cyclotomic_horizon_proof/PrimeCyclotomicHorizon.lean`
- **Pinned Foundation commit:** `18f6765b378fb3f6eda61cf53f9e10a4984bac7b` (`14` verified declarations: `11` theorems + `3` lemmas, `0 sorry`, standard axioms `[propext, Classical.choice, Quot.sound]` only, verified under both `-B` and `-B -O`).
- **Exact Scope & Boundary (`PROVEN (Lean 4)` vs `HYPOTHESIS → MEASURED`):**
  - `ramanujan_cyclotomic_tensor_realization_and_exact_gram` & `ramanujan_universal_crowding_ceiling_and_attainment`: Constructive tensor product of centered prime simplices in dimension $\varphi(N) = \prod_j (p_j - 1)$ for arbitrary squarefree $N = \prod_{j=1}^k p_j$ ($k \ge 2$ strictly increasing primes) with exact multiplicative Möbius–Euler Gram identity and universal prime-count-independent crowding ceiling $\le \frac{1}{(p_0-1)(p_1-1)} \le \frac{1}{2}$ (attained at $d_0 = \prod_{j \ge 2} p_j$).
  - `kronecker_even_orthogonal_automatic_so`: Unconditional `det = +1` for $A \otimes_K B$ and $C \otimes_K (A \otimes_K B)$ whenever $A \in O(2r), B \in O(2s)$ (zero parity axis needed whenever $N$ has $\ge 2$ distinct odd prime factors).
  - `composite_cyclotomic_z30_oplus_z70_witness_for_z210` & `ramanujan_shatters_beta12_horizon_on_z210`: Proves `32D` composite `Z_30 ⊕ Z_70` achieves `≤ 3/7 < 1/2`, and at `β = 12, m = 2`, direct-sum `Z_210` (`383/593`) has `deltaLog < 0` while pure Ramanujan `Z_210` (`1/2`), composite `Z_210` (`3/7`), Ramanujan `Z_70` (`1/4`), and Ramanujan `Z_105` (`1/8`) all have `deltaLog > 0`.
  - `galois_orbit_closure_lower_bound` & `z70_galois_orbit_dichotomy`: Exact orbit-closure lower bound for any assumed closed character support and decidable `ZMod 70` proof (`11^3 = 1, 29^2 = 1, 3^{12} = 1, 3^4 = 11`): `|orb_{×11}(1)| = 6 ≤ 12`, `∀ k, |orb_{⟨×29,×11⟩}(k)| ≤ 12`, while `|orb_{⟨×3,×11⟩}(1)| = 24 > 12` (and `48/68` nonzero non-involution elements — `24` primitive order-`70` + `24` order-`35` — have orbit size `24`). Does **not** exclude faithful lower-dimensional realizations supported purely on lower-order orbits (e.g., `order-10 ⊕ order-14` in `10D ⊂ 12D`).
  - `zero_work_isometric_dimension_lift` & `cyclotomic_global_quotient_dominance_and_ascent`: Zero-work zero-padded isometric lift `SO(D₁) ↪ SO(D₁ + D₂)` preserving `Foundation.faithfulGaugeCapital` identically (`ΔF = 0`, verified numerically in Gate 1; distinct from Gate 3's discontinuous symmetry-breaking kick), plus conditional ideal-witness global quotient dominance (assuming exact true-edge alignment at resting bond $k^*$, starved lie bonds $\varepsilon$, pairwise overlap $\le c_{\text{sep}}$, favorable bulk ordering, and $\ge m$ coincident sites at every shadow site) and `[0, T]` autonomous zero-work `MonotoneOn` ascent (`K_e(t) > 0`). Does **not** prove dynamical convergence from random initialization, formal exclusion of empirical single-pair collisions (`max_cos >= 0.95`), or that unrestricted solver trajectories realize any specific analytic witness; our working operating point `α = 0.25` remains strictly empirical below all conditional worst-case sufficient bounds below:

| Modulus `N` | Prime Factors | Contamination `\|E_lie\| / E` | Direct-Sum `c*` (`β_min`) | Cyclotomic Witness `c_sep` (`β_min`) | Limiting `α_crit` (`β = 12, ε → 0+`) |
|---|---|---:|---:|---:|---:|
| `Z_70` | `2 · 5 · 7` | `79/394 = 20.05%` | `81/151 ≈ 0.5364` (`9.134`) | `1/4 = 0.2500` (`5.646`) | `0.3514` (`0.25` empirical) |
| `Z_105` | `3 · 5 · 7` | `121/606 = 19.97%` | `139/244 ≈ 0.5697` (`10.793`) | `1/8 = 0.1250` (`5.308`) | `0.3471` (`0.25` empirical) |
| `Z_210` | `2 · 3 · 5 · 7` | `250/1250 = 20.00%` | `383/593 ≈ 0.6459` (`15.086 > 12`) | `1/2` (`10.685`) / `3/7` (`9.349`) | `0.8705` (`1/2`) / `0.4854` (`3/7`) |

  - **Normalization bridge:** `Foundation.clrCost` integrates from `1` to `K` whereas Python `clr_cost_exact` integrates from `0` to `K` (constant offset $\approx 0.8325353744$ per bond, cancelling identically from derivatives, balances, isometric lifts, and fixed-graph comparisons); `Foundation` `γ₂` corresponds to Python `g2 / N`.

---

## 2. Disjoint Seed Custody (`n = 85` Production Worlds + `10` Reserved DEV Worlds)

Strictly disjoint from R-X11 (`400001..400106`, `490001..490010`), R-X12 (`500001..500111`, `590001..590010`), R-X13 (`600001..600137`, `690001..690010`), R-X14 (`700001..700193`, `790001..790010`), and across all R-X15 gates (`682` total distinct seed IDs). `--mode dev` exercises reserved DEV seeds `890001..890003` for fast smoke verification.

| Split | Seed Range | Count | World Family & Contamination (`\|E_lie\| / E`) |
|---|---|---:|---|
| `DEV_SEEDS` | `890001..890010` | `10` | Reserved development/smoke seeds (`--mode dev` samples `890001..890003`) |
| `GATE1_Z70_SO32_SEEDS` | `800001..800003` | `3` | `Z_70` (`×3, ×11`) in `SO(32)`: `E = 394` (`79/394 = 20.05%`), `d_bar = 11.257` |
| `GATE1_Z105_SO48_SEEDS` | `800004..800006` | `3` | `Z_105` (`×2, ×11`) in `SO(48)`: `E = 606` (`121/606 = 19.97%`), `d_bar = 11.543` |
| `GATE1_Z210_SO48_SEEDS` | `800007..800009` | `3` | `Z_210` (`×11, ×13`) in `SO(48)` + `SO(12) ↪ SO(32)` lift audit: `E = 1250` (`250/1250 = 20.00%`) |
| `GATE2_Z70_GALOIS_SEEDS` | `800010..800033` | `24` | `Z_70` ambient-dimension & multiplier dissociation (`SO(12) ×3,×11`, `SO(12) ×29,×11`, `SO(24)`, `SO(32)`, controls) |
| `GATE3_Z70_SPAWN_SEEDS` | `800034..800053` | `20` | `Z_70` causal fork: discontinuous `SO(12) → SO(32)` expansion, matched `SO(12)` kick, & depleted-bond re-awakening (`step = 1200`) |
| `GATE4_Z105_ODD3P_SEEDS` | `800054..800069` | `16` | Odd 3-prime `Z_105 = 3·5·7` (`SO(48)` vs unrestricted `SO(14)`, `fixed_gd05`, `frozen_k`, `abelian`) |
| `GATE5_Z210_4PRIME_SEEDS` | `800070..800085` | `16` | 4-prime primorial `Z_210 = 2·3·5·7` (`SO(48)` vs unrestricted `SO(14)`, `fixed_gd05`, `frozen_k`, `abelian`) |

---

## 3. Statistical Inference Standard (`score.py`)

- **Primary confirmatory $p$-value:** Exact one-sided binomial sign test on non-zero paired differences ($|d_i| > 10^{-14}$), testing $H_0: P(d_i > 0 \mid d_i \neq 0) \le 0.5$ (degenerate-safe when all pairs tie; reduces identically to exact one-sided McNemar on binary collapse indicators).
- **Multiple testing:** Holm–Bonferroni step-down familywise error control independently within each gate's confirmatory family (`7 / 6 / 6 / 7` tests in Gates `2 / 3 / 4 / 5`).
- **Confidence intervals:** Deterministic `10,000`-resample 95% percentile bootstrap CI on the paired mean difference.
- **Strict tie-breaking in accuracy:** Predictions use unique argmax within tolerance `1e-12` (ties count as misses). Operational collapse proxy is `max_cos >= 0.95`; per-replicate perfect capture is `comp_b >= 0.99`.

---

## 4. Pre-Registered 5-Gate Confirmatory Specification (`83` Literal Evaluator Checks)

### Gate 1 — Cyclotomic First Laws & Zero-Work Isometric Dimension Lift (`n = 9`, `29` checks)
For every world in `GATE1_Z70_SO32_SEEDS` (`3`), `GATE1_Z105_SO48_SEEDS` (`3`), and `GATE1_Z210_SO48_SEEDS` (`3`):
- For each `m ∈ {z70, z105, z210}` (`9` checks each = `27`): `{m}_zero_work` (`work_total == 0.0`), `{m}_monotone_all_t` (`min_dF_all >= -1e-6`), `{m}_K_pos` (`K_min > 0.0`), `{m}_ortho` (`ortho_err <= 1e-11`), `{m}_det` (`det_err <= 1e-11`), `{m}_norm` (`norm_err <= 1e-12`), `{m}_work_balance` (`balance_err <= 1e-2`), `{m}_restore_exact` (`restore_state_diff == 0.0 ∧ restore_F_diff == 0.0`), `{m}_rk2_refine` (`refine_ratio < 0.50 ∧ refine_pred_agree >= 0.90`).
- Exact zero-work `SO(12) ↪ SO(32)` lift checks (`400`-step living `Z_70` `SO(12)` state seeded from each of the 3 `GATE1_Z210_SO48_SEEDS` seeds) (`2`): `lift_so12_to_so32_F_exact` (`|F_lift - F_orig| <= 1e-12`), `lift_so12_to_so32_geom_exact` (`G_diff <= 1e-13 ∧ c_diff <= 1e-13 ∧ lift_ortho_err <= 1e-12 ∧ lift_det_err <= 1e-12`).

### Gate 2 — Ambient-Dimension & Multiplier-Subgroup Dissociation on `Z_70` (`n = 24`, `16` checks)
Arms (`R_batch = 8, steps = 3200`): `so32_full`, `so24_full`, `so12_full`, `so12_small` (`×29, ×11`), `so32_fixed`, `so32_frozen`.
- **Thresholds (`9`):** `z70_so32_held_ge_0.96`, `z70_so32_comp_ge_0.96`, `z70_so32_hcos_ge_0.98`, `z70_so32_wr_le_0.04`, `z70_so32_collapse_le_0.04`, `z70_so24_comp_ge_0.94`, `z70_so24_collapse_le_0.04`, `z70_small_comp_ge_0.94`, `z70_small_collapse_le_0.04`.
- **Holm-7 paired contrasts (`7`, all requiring `ci95_lo > 0`):**
  1. `so32_perf_rep_vs_so12` (`g2_so32_perf_rep_vs_so12`): `p_holm < 0.001`, `>= 0.30`
  2. `so32_mean_rep_comp_vs_so12` (`g2_so32_mean_rep_comp_vs_so12`): `p_holm < 0.001`, `>= 0.15`
  3. `so32_mcos_vs_so12` (`g2_so32_mcos_vs_so12`, lower better): `p_holm < 0.001`, `>= 0.10`
  4. `small_perf_rep_vs_full_so12` (`g2_small_perf_rep_vs_full_so12`): `p_holm < 0.05`, `>= 0.10`
  5. `so32_held_vs_fixed` (`g2_so32_held_vs_fixed`): `p_holm < 0.05`, `>= 0.08`
  6. `so32_mcos_vs_fixed` (`g2_so32_mcos_vs_fixed`, lower better): `p_holm < 0.001`, `>= 0.10`
  7. `so32_hcos_vs_frozen` (`g2_so32_hcos_vs_frozen`): `p_holm < 0.001`, `>= 0.05`
- **Exploratory:** `g2_expl_so32_comp_vs_so12`, `g2_expl_so24_perf_rep_vs_so12`, `g2_expl_so32_collapse_vs_fixed`, `g2_expl_so32_held_vs_frozen`, `g2_expl_small_comp_vs_full_so12`.

### Gate 3 — Causal Fork: Discontinuous Dimension Expansion, Matched Kick & Strictly Depleted-Bond Re-Awakening (`n = 20`, `14` checks)
Exact shared `1200`-step `SO(12)` prefix (`R_batch = 8`), followed by a discontinuous step-`1200` intervention on frustrated replicates (`frust_b = max_a(c_bar_a) - min_a(c_bar_a) > 0.15`; exact instantaneous `ΔF` and `ΔG` jumps recorded per world) and `2000` steps of autonomous zero-work evolution (`3200` total steps). Un-triggered replicates (`frust_b <= 0.15`) follow the bit-exact identical autonomous `SO(12)` trajectory across all five arms:
- Arms: `stay_so12` (no intervention), `stay_so12_reawaken` (strictly non-weakening depleted-bond re-awakening `K ← max(K, k0)` on `a* = argmin c_bar_a` only, leaving all healthy bonds `K >= k0` untouched), `stay_kick_reaw` (matched same-dimension `SO(12)` angular tangent kick `⟨Q_kick, Q⟩ = 1/√2` + identical `K ← max(K, k0)` on `a*`), `spawn_dead` (`SO(12) → SO(32)` + orthogonal-fiber kick `ε = 1/√2`, keeping living `K` untouched), `spawn_reaw` (`SO(12) → SO(32)` + orthogonal-fiber kick `ε = 1/√2` + identical `K ← max(K, k0)` on `a*`), plus specificity control `small_orbit_prefix` (`Z_70 ×29, ×11` `1200`-step prefix) and cold reference `cold_so32`.
- **Thresholds & Mechanical Checks (`8`):** `spawn_reaw_held_ge_0.94`, `spawn_reaw_comp_ge_0.92`, `spawn_reaw_hcos_ge_0.97`, `spawn_reaw_wr_le_0.04`, `spawn_reaw_collapse_le_0.05`, `trigger_full_ge_0.40`, `trigger_small_le_0.25`, `reaw_monotone_non_weakening` (`min(K_reaw - K_pre) >= 0.0` across all worlds).
- **Holm-6 paired contrasts (`6`, all requiring `ci95_lo > 0`):**
  1. `spawn_reaw_mean_comp_vs_stay` (`g3_spawn_reaw_mean_comp_vs_stay`): `p_holm < 0.001`, `>= 0.12`
  2. `spawn_reaw_mean_comp_vs_stay_reaw` (`g3_spawn_reaw_mean_comp_vs_stay_reaw`): `p_holm < 0.001`, `>= 0.10`
  3. `spawn_reaw_mean_comp_vs_stay_kick_reaw` (`g3_spawn_reaw_mean_comp_vs_stay_kick_reaw`): `p_holm < 0.001`, `>= 0.10`
  4. `spawn_reaw_mean_comp_vs_spawn_dead` (`g3_spawn_reaw_mean_comp_vs_spawn_dead`): `p_holm < 0.05`, `>= 0.04`
  5. `spawn_reaw_end_frust_drop_vs_stay` (`g3_spawn_reaw_end_frust_drop_vs_stay`, lower better): `p_holm < 0.01`, `>= 0.04`
  6. `trigger_full_gt_small` (`g3_trigger_full_gt_small`): `p_holm < 0.001`, `>= 0.25`
- **Exploratory:** `g3_expl_spawn_reaw_perf_rep_vs_stay`, `g3_expl_spawn_reaw_best_comp_vs_stay`, `g3_expl_stay_reaw_mean_comp_vs_stay`, `g3_expl_stay_kick_reaw_mean_comp_vs_stay`, `g3_expl_spawn_dead_mean_comp_vs_stay`, `g3_expl_spawn_reaw_vs_cold_so32`.

### Gate 4 — Odd 3-Prime Ambient `SO(48)` vs `SO(14)` Confirmation on `Z_105 = 3·5·7` (`n = 16`, `11` checks)
Arms (`R_batch = 4, steps = 3200`; unrestricted ambient spheres): `live_eq_so48`, `live_eq_so14` (unrestricted `D = 14` ambient control matching the direct-sum dimension), `fixed_gd05_so48`, `frozen_k_so48`, `abelian_so48`.
- **Thresholds (`5`):** `z105_so48_held_ge_0.96`, `z105_so48_comp_ge_0.96`, `z105_so48_hcos_ge_0.98`, `z105_so48_wr_le_0.03`, `z105_so48_collapse_le_0.07`.
- **Holm-6 paired contrasts (`6`, all requiring `ci95_lo > 0`):**
  1. `z105_so48_perf_rep_vs_so14` (`g4_z105_so48_perf_rep_vs_so14`): `p_holm < 0.01`, `>= 0.20`
  2. `z105_so48_mcos_vs_so14` (`g4_z105_so48_mcos_vs_so14`, lower better): `p_holm < 0.01`, `>= 0.06`
  3. `z105_so48_mcos_vs_fixed` (`g4_z105_so48_mcos_vs_fixed`, lower better): `p_holm < 0.01`, `>= 0.10`
  4. `z105_so48_hcos_vs_frozen` (`g4_z105_so48_hcos_vs_frozen`): `p_holm < 0.001`, `>= 0.06`
  5. `z105_so48_held_vs_abelian` (`g4_z105_so48_held_vs_abelian`): `p_holm < 0.001`, `>= 0.25`
  6. `z105_so48_comp_vs_abelian` (`g4_z105_so48_comp_vs_abelian`): `p_holm < 0.001`, `>= 0.60`
- **Exploratory:** `g4_expl_z105_so48_held_vs_fixed`, `g4_expl_z105_so48_collapse_vs_fixed`, `g4_expl_z105_so48_held_vs_frozen`, `g4_expl_z105_so48_comp_vs_so14`.

### Gate 5 — Ambient `SO(48)` vs `SO(14)` Breakthrough on 4-Prime Primorial `Z_210 = 2·3·5·7` (`n = 16`, `13` checks)
Arms (`R_batch = 4, steps = 3200`; unrestricted ambient spheres): `live_eq_so48`, `live_eq_so14` (unrestricted `D = 14` ambient control matching the direct-sum dimension), `fixed_gd05_so48`, `frozen_k_so48`, `abelian_so48`.
- **Thresholds (`6`):** `z210_so48_held_ge_0.96`, `z210_so48_comp_ge_0.96`, `z210_so48_hcos_ge_0.98`, `z210_so48_mcos_le_0.55`, `z210_so48_wr_le_0.03`, `z210_so48_collapse_le_0.07`.
- **Holm-7 paired contrasts (`7`, all requiring `ci95_lo > 0`):**
  1. `z210_so48_perf_rep_vs_so14` (`g5_z210_so48_perf_rep_vs_so14`): `p_holm < 0.001`, `>= 0.40`
  2. `z210_so48_comp_vs_so14` (`g5_z210_so48_comp_vs_so14`): `p_holm < 0.01`, `>= 0.10`
  3. `z210_so48_mcos_vs_so14` (`g5_z210_so48_mcos_vs_so14`, lower better): `p_holm < 0.001`, `>= 0.10`
  4. `z210_so48_held_vs_fixed` (`g5_z210_so48_held_vs_fixed`): `p_holm < 0.05`, `>= 0.15`
  5. `z210_so48_mcos_vs_fixed` (`g5_z210_so48_mcos_vs_fixed`, lower better): `p_holm < 0.001`, `>= 0.15`
  6. `z210_so48_hcos_vs_frozen` (`g5_z210_so48_hcos_vs_frozen`): `p_holm < 0.001`, `>= 0.04`
  7. `z210_so48_comp_vs_abelian` (`g5_z210_so48_comp_vs_abelian`): `p_holm < 0.001`, `>= 0.70`
- **Exploratory:** `g5_expl_z210_so48_collapse_vs_fixed`, `g5_expl_z210_so48_held_vs_so14`, `g5_expl_z210_so48_held_vs_abelian`, `g5_expl_z210_so48_held_vs_frozen`.
