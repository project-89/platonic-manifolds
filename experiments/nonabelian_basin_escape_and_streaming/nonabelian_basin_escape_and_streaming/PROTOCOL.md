# Experiment NA-2 Pre-Registered Protocol (`nonabelian_basin_escape_and_streaming`)

**Prospective Evidence Tier:** `PROVEN (Lean 4)` (formal companion, `6/6` theorems, `0 sorry`, standard axioms only) + prospective `MEASURED (Audited)` upon clean `PIN → ARCHIVE` sealed execution and independent cold-start audit.

---

## 1. Scientific Hypotheses & Relationship to Experiment NA-1

Experiment NA-1 (`PIN f98de0eb`, `ARCHIVE 98dba9cf`) passed Gates 1–3 and honestly failed Gate 4 solely because one of eight sealed `G2` product worlds (`G4A_S_3xD_5_3`) settled into a configuration with substantial cross-factor noncommutation (`xcomm = 2.7237`, `F_obs = -2.72` vs `+0.44` on the commuting crystal). Experiment NA-1 remains permanently archived untouched.

Experiment **NA-2** tests two pure-physics mechanisms on completely fresh, disjoint seed bands (`[8,100,000, 8,300,000)`, zero overlap with NA-1's `[7,100,000, 7,300,000)`):

1. **Kaluza–Klein Extra-Dimensional `SO(r + k)` Lifting + Spectral Compactification (`O(r) ↪ SO(r + k) → O(r)`):**
   - **Motivation & formal scope:** `NonAbelianChiralUnknotting.lean` Theorem 1 formalizes the exact quaternion/isoclinic algebra on $\mathrm{SO}(4)$ (opposite-side commutation, one same-side noncommuting counterexample, and spatial parity conjugation), and Theorem 2 proves an explicit continuous path in $\mathrm{SO}(5)$ connecting lifted left- and right-chiral matrices (and determinant-canceling embedding of $O(r) \hookrightarrow \mathrm{SO}(r+1)$). These theorems motivate — without deductively proving dynamical optimizer escape — temporarily lifting a frustrated direct-product lattice into $r_{\text{lift}} = r + \min(4, \max(0, \lfloor N/5 \rfloor - r))$.
   - **Exact production solver:** Phase 1 runs `340` frozen-coupling (`K ≡ K_init`) preparation steps **strictly inside special-orthogonal $\mathrm{SO}(r_{\text{lift}})$** (enforcing $\det(R_g) = +1$ at initialization and at every step via exact Kabsch `SO` polar projection, verified to $|\det - 1| \le 10^{-12}$), followed by exact $O(r_{\text{lift}})$-gauge-covariant, state-permutation-invariant spectral covariance compactification (`eigh(V^T V)`) back to target dimension $r$, velocity reset, and Phase 2 (`610` steps in $O(r)$: `50`-step micro-anneal `T = 0.08`, `80`-step CLR delay, and `530` living `CliffordCLR` updates `dK/dt ≠ 0`; total budget `950` steps, `B = 24` replicas).
   - **Unconfounded causal controls:** To separate the extra-dimensional `SO(r + k)` lift, spectral compactification, and the two-phase schedule, Gate 2 evaluates **exact schedule-matched** controls alongside the historical NA-1 baseline:
     * `native_r_matched_sched`: Native $O(r)$ (`extra_dim = 0`) with the exact same `340` frozen → velocity reset → `50`-step `T = 0.08` micro-anneal → `80`-step CLR delay → `530` living CLR schedule (isolates the `SO(r + k)` lift + compactification cleanly).
     * `stay_lifted`: Exact same Phase 1 `SO(r + k)` + two-phase schedule staying in $O(r + k)$ without compactification (isolates compactification cleanly).
     * `native_r_na1`: Exact historical NA-1 single-phase baseline (`260` warmup + `690` living CLR, no reset) for direct continuity.
     * `abelian_kk_lift`: Exact same two-phase `r + k → r` schedule on the commuting Cartan torus with **complete 2D Cartan block-preserving compactification**.

2. **Autonomous Coherence-Thermostat Online Streaming (`dθ/dt = (φ(c̄) - θ) / τ`):**
   - **Mechanism & honest scope:** Replaces external warmup/anneal timers and shift/outlier detectors with one continuous $O(r)$-gauge-invariant scalar thermostat ODE per replica driven strictly by instantaneous mean alignment $c_{\text{bar}}$ (Theorem 5 proves conditional decay when $c_{\text{bar}} \ge c_{\text{melt}}$ and strict activation from $\theta = 0$ when $c_{\text{bar}} < c_{\text{melt}}$, without implying any fixed mapping from poisoning percentage to alignment).
   - **Empirical relative-activation & coherent crystallization hypothesis:** Because the thermostat responds purely to instantaneous alignment drop $c_{\text{bar}} < c_{\text{melt}}$, minority incoherent poisoning (`~25–26%` lies in Gate 3 `T4` and Gate 4 `Phase B`) causes only weak transient activation (and individual non-selected replicas may briefly cross `theta_nuc_onset`), allowing living `CliffordCLR` (`dK/dt ≠ 0`) to expel contradictory bonds while preserving the crystal. By contrast, a `75%` edge turnover triggers strong crisis heating (`theta_peak(C1) > theta_peak(B)` on `8/8` worlds): when the `75%` turnover is a **coherent new law** (`C1_75new_25old`), the lattice re-nucleates, crystallizes the higher-capital new majority, melts lingering old edges, and self-cools (`mean theta_end <= 0.08`); when forked from the exact end of `Phase B` into a **key- and Phase-B-retention-matched `75%` incoherent control** (`C1_incoherent75`, preserving the exact majority `(x, g)` key roster with zero self-conflicting majority keys, identical `old_linger` set, and identical Phase B recurring triples so `K_mem` inheritance is bit-identical, randomizing only the fresh destinations), the thermostat likewise heats up (confirming alignment-driven activation rather than foresight), but random destinations cannot form a non-collapsed geometric crystal, yielding strictly lower Free Coherence Capital (`F_obs(C1_75new_25old) > F_obs(C1_incoherent75)` on `8/8` worlds).
   - Both ensemble-mean (`theta_peak`, `theta_end`) and selected-replica (`theta_best_peak`, `theta_best_end`, `n_replicas_nuc_active`) thermostat diagnostics are archived for every streaming tick.

**Pure-Physics Discipline:** Zero neural networks, zero backpropagation, zero trained weights, zero supplied group tables, zero factor labels, zero outlier labels, zero shift detectors, zero external clocks in streaming modes (`living_thermo`, `frozen_thermo`, `abelian_thermo`).

---

## 2. Formal Companion (`PROVEN (Lean 4)`)

Verified in `../nonabelian_basin_escape_and_streaming_proof/NonAbelianChiralUnknotting.lean` (`6/6` theorems, `0 sorry`, `-DwarningAsError=true`, axioms $\subseteq$ `[propext, Classical.choice, Quot.sound]`):
1. `so4_isoclinic_chiral_splitting_and_parity_inversion` — quaternion orthogonality, opposite-side commutation, one same-side noncommuting counterexample, and spatial parity conjugation.
2. `extra_dimensional_so_lift_connects_chiral_and_det_sectors` — determinant-canceling embedding $O(r) \hookrightarrow \mathrm{SO}(r+1)$ and explicit continuous $\mathrm{SO}(5)$ conjugation path between lifted left- and right-chiral isoclinic matrices.
3. `wilson_plaquette_commutator_energy_gap` — exact state-dependent plaquette inequality $\|(R_2 R_1 - R_1 R_2) v_0\|^2 \le 8 \sum_{k=1}^4 (1 - c_k)$.
4. `gauge_covariant_spectral_compactification_invariance` — covariance transport $\mathrm{Cov}(Q V) = Q\,\mathrm{Cov}(V)\,Q^T$, projected-coordinate invariance, and tail-energy invariance for simultaneously transported orthonormal bases.
5. `autonomous_thermostat_invariance_and_stability` — $O(r)$ gauge invariance, conditional quiescence/decay when $c_{\text{bar}} \ge c_{\text{melt}}$, and strict activation from $\theta = 0$ when $c_{\text{bar}} < c_{\text{melt}}$.
6. `streaming_clr_dominance_and_majority_capital_inversion` — riding Foundation `JointCoherenceAscent` and `SettledLattice`, proves conditional edge-capital dominance of living `CliffordCLR` over frozen uniform couplings and exact symmetric `50%` majority edge-capital inversion (without proving dynamic convergence or full geometric-penalty behavior).

---

## 3. Disjoint Splits & Anti-Leakage Architecture

- **`DEV` Split:** `[8,100,000, 8,200,000)` (calibration, development, pre-run review).
- **`SEALED` Split:** `[8,200,000, 8,300,000)` (never materialized, inspected, or executed prior to clean `PIN`).
- `get_suite_seed_schedule(split)` verifies disjointness using pure metadata without constructing any sealed world.
- **Law-local vs cumulative-history holdout discipline:**
  - Across all 16 composite worlds (Gates 1–2) and all 8 Gate 3 worlds, zero held-out atomic keys `(x, g)` appear in any observed clean or corrupted edge (`0` overlap).
  - Across Gate 4 (`law_old` → `law_new`), `law_old` held-out atomic keys never appear in `A/B` and `law_new` held-out atomic keys never appear in `C1/C2` (strict law-local holdout). Because `law_old` and `law_new` act on the same state/generator label set, some `(x, g)` keys held out under `law_new` occurred earlier under `law_old` in `A/B` (logged transparently in `metadata`: `new_held_keys_in_old_history`, `new_held_exact_triples_in_old_history`). For the primary Gate 4 `law_new` strict 4-hop endpoint (`100` queries/world, `800` total), **every single query is enforced to be both law-local unseen AND cumulative-history disjoint** (at least one exact `(x, g, y_new)` transition absent from `A ∪ B ∪ C1 ∪ C2`, verified by `direct_lookup_cumulative == 0.0%`).
- **Double-order-missing Gate 2 cross-factor queries:** Every `g2_cross_factor` query requires at least one missing hop along BOTH `(g1, g2)` AND `(g2, g1)`, guaranteeing `0.0%` for both `Direct-Lookup` and `Commuting-Lookup`.

---

## 4. Equal-Budget Methods, Locked Config, & Witness Budgets

All iterative methods share `B = 24` replicas, identical total step budget (`950` batch steps; `850` steps per streaming tick), fixed `K_init = 1.5` node-inertia preconditioner, and observed-only `argmax F_obs` selection.
Locked `NA2Config`: `r_clr = 5.2`, `eta_K = 0.06`, `K_init = 1.5`, `lam_pr = 1.2`, `lam_sep = 2.6`, `beta_sep = 10.0`, `rotor_blend = 0.60`, `dt_v = 0.14`, `gamma_v = 0.15`, `kk_extra_dim = 4`, `kk_lift_steps = 340`, `kk_post_anneal_steps = 50`, `kk_post_T_anneal = 0.08`, `kk_post_clr_delay = 80`, `c_melt = 0.70`, `T_thermo_max = 0.35`, `alpha_R = 0.35`, `eta_nuc = 0.35`, `tau_heat = 2.5`, `tau_cool = 95.0`, `theta_clr_cutoff = 0.15`, `theta_nuc_onset = 0.10`, `theta_nuc_span = 0.40`, `theta_r_onset = 0.08`.

- **Gate 1 method roster:** `native_r_na1`, `native_r_matched_sched`, `living_kk_lift` (recording trajectories every `50` steps).
- **Gate 2 method roster:** `living_kk_lift`, `native_r_matched_sched`, `native_r_na1`, `stay_lifted`, `abelian_kk_lift`, `direct_lookup`, `commuting_lookup`.
- **Gate 3 method roster:** `living_thermo`, `frozen_thermo` (`dK/dt = 0`, same thermostat), `frozen_matched_k` (retrospective diagnostic control: `dK/dt = 0` held constant at `living_thermo`'s observed final `T4` mean `K`, fixed `K_init` inertia), `abelian_thermo`, `direct_lookup_t3`.
- **Gate 4 method roster:** `living_thermo` (including matched-turnover `C1_incoherent75` branch forked from exact end of `Phase B`), `cold_living` (living `CliffordCLR` without autonomous thermostat), `frozen_thermo`, `abelian_thermo`, `direct_lookup_cumulative`.
- **Permutation-equivariance witness budgets (`verify_gauge_and_production_equivariance`):** Exercises the exact production code paths (`solve_kk_lattice` at reduced witness budget `B = 4, steps = 120, kk_lift_steps = 50` and `AutonomousThermostatLattice` at `B = 4, stream_tick_steps = 90` across 2 ticks), covering Phase 1 `SO` lift, `eigh` compactification, Phase 2 living CLR, thermostat heating/cooling, rotor noise, and re-nucleation.

---

## 5. Pre-Registered 4-Gate Confirmatory Thresholds

Every gate requires **ALL** of its checks to pass; overall pass requires `4/4` gates (`20/20` checks, `12/12` Holm–Bonferroni exact paired sign tests at $\alpha = 0.05$ within each 4-test family). **Strict replica perfection** means exact `100.0%` (`acc >= 1.0 - 1e-12`) on all cross-factor queries.

### Gate 1 — Formal Foundations, Gauge/Perm/SO Invariance, & Chiral-Locking Trajectory Proof (`N = 4` worlds)
1. `theorem_witnesses_6_of_6`: All 6 Lean theorem numerical witnesses pass (including independent re-execution of `compactify_lifted_state` in `T4` and independent edge-profile evaluation in `T6`).
2. `gauge_invariance_both_det_signs_le_1e12`: Explicit `det = +1` and `det = -1` global `O(r)` gauge invariance `≤ 1e-12` for both lifted capital and autonomous thermostat update, AND `living_kk_lift` Phase 1 special-orthogonal invariant `max |det(R_g) - 1| ≤ 1e-12`.
3. `production_perm_equivariance_both_solvers_le_1e10`: Matched-randomness permutation equivariance `≤ 1e-10` on both `solve_kk_lattice` and `AutonomousThermostatLattice`.
4. `misfolded_high_xcomm_strictly_lower_F_all`: Across all `96` native-`r` (`native_r_na1`) trajectories on the 4 trajectory worlds, `n_misfolded_high_xcomm > 0` and 100% of high-commutator misfolded trajectories (`xcomm > 0.5`) have strictly lower `F_obs` than the commuting crystal (`xcomm < 0.1`) found on that world in exact target dimension `r`.
5. `kk_trajectory_yield_strictly_exceeds_native`: `living_kk_lift` strict `100%` perfect-replica count is `≥ 2.0×` `native_r_na1` AND strictly exceeds `native_r_matched_sched` on the 4 trajectory worlds.

### Gate 2 — Hard Composite `G2` Cross-Factor Lifting & Compactification (`N = 12` worlds)
1. `kk_mean_quadrant_atomic_ge_0p90`: `living_kk_lift` mean held-out quadrant atomic accuracy `≥ 0.90`.
2. `kk_mean_cross_factor_ge_0p90`: `living_kk_lift` mean strict double-order-unseen cross-factor accuracy `≥ 0.90` AND Phase 1 `max |det(R_g) - 1| ≤ 1e-12`.
3. `kk_total_replica_yield_ge_1p8x_native_and_matched`: `living_kk_lift` strict `100%` perfect replicas across all `12 × 24 = 288` trajectories `≥ 1.8×` `native_r_matched_sched` AND `≥ 1.8×` `native_r_na1`.
4. `lookup_direct_and_commuting_eq_0`: `Direct-Lookup` and `Commuting-Lookup` score `0.0%` on all 12 worlds.
5. `holm_family1_all_4_pass`: Holm–Bonferroni `p_holm < 0.05` on all 4 tests (`n = 12`): `F1_1` (KK vs block-preserving Abelian atomic), `F1_2` (KK vs block-preserving Abelian cross-factor), `F1_3` (KK vs schedule-matched native replica strict-perfect yield), `F1_4` (KK vs schedule-matched native replica mean cross-factor accuracy).

### Gate 3 — Online Streaming Growth + Mid-Stream Poisoning Immunity (`N = 8` worlds)
1. `clean_streaming_growth_t3_ge_0p90_and_beats_t1`: `living_thermo` clean `T3` strict 4-hop mean `≥ 0.90`, mean growth `T3 - T1 ≥ 0.30`, non-degradation `T3 ≥ T1` on all `8/8` worlds, and strict improvement `T3 > T1` on every world not already saturated (`T1 < 0.99`).
2. `t3_direct_lookup_strict_eq_0`: Clean `T3` `Direct-Lookup` scores `0.0%` on held atomic and strict 4-hop across all 8 worlds.
3. `t4_living_atomic_ge_0p85_and_4hop_ge_0p80`: Under unannounced `~26%` poisoning (`T4`), `living_thermo` mean atomic `≥ 0.85` and strict 4-hop `≥ 0.80`.
4. `t4_clr_purification_ge_2p5_all_8_and_melt_ge_0p70`: `K_clean / K_corrupt ≥ 2.5×` on `8/8` worlds and mean within-world corrupted-bond melt fraction (`K < 0.25`) `≥ 0.70`.
5. `holm_family2_all_4_pass`: Holm–Bonferroni `p_holm < 0.05` on all 4 tests (`n = 8`): `F2_1` (Living vs Frozen `T4` atomic), `F2_2` (Living vs MatchedMeanK `T4` atomic), `F2_3` (Living vs MatchedMeanK `T4` 4-hop), `F2_4` (Living vs Abelian `T4` noncomm 2-hop).

### Gate 4 — Autonomous Online Stability–Plasticity Crucible (`N = 8` worlds)
1. `phaseA_clean_old_ge_0p90_and_phaseB_poison_ge_0p85`: `living_thermo` old-law strict 4-hop mean `≥ 0.90` at `Phase A`, `≥ 0.85` at `Phase B` (`25%` poisoning stability), AND `direct_lookup_cumulative == 0.0%` on all 800 `law_new` 4-hop queries.
2. `phaseC1_mixed_new_ge_0p75_and_phaseC2_new_ge_0p90`: `living_thermo` cumulative-disjoint `law_new` strict 4-hop mean `≥ 0.75` at `Phase C1` (`75%` new + `25%` lingering old) and `≥ 0.90` at `Phase C2` (`100%` new).
3. `thermostat_autonomous_activation_C1_gt_B_all_8`: Relative crisis activation `theta_peak(C1) > theta_peak(B)` on `8/8` worlds, autonomous self-cooling `mean theta_end(C1) ≤ 0.08`, AND coherent-vs-incoherent Free Coherence Capital separation `F_obs(C1_75new_25old) > F_obs(C1_incoherent75)` on `8/8` worlds.
4. `phaseC1_old_linger_melted_ratio_ge_2p5_all_8`: `K_new / K_old_linger ≥ 2.5×` on `8/8` worlds and mean lingering old-bond melt fraction `≥ 0.70`.
5. `holm_family3_all_4_pass`: Holm–Bonferroni `p_holm < 0.05` on all 4 tests (`n = 8`): `F3_1` (Living vs Frozen `Phase B` stability), `F3_2` (Living vs Cold-Living `Phase C1` plasticity), `F3_3` (Living vs Frozen `Phase C1` plasticity), `F3_4` (Living vs Abelian `Phase C2` new-law 4-hop).

---

## 6. Kill Conditions & Honest Reporting Contract

The sealed run fails cleanly and permanently without post-PIN retuning if any of the following occur:
- Any non-finite number (`NaN`/`Inf`), non-zero law-local held-out key overlap, `> 0.0` direct/commuting lookup accuracy on Gate 2 or Gate 3 `T3`, or `> 0.0` cumulative-history exact-triple 4-hop coverage on Gate 4 `law_new`.
- Any of the 20 pre-registered checks or 12 Holm–Bonferroni tests fails on the sealed split.
- Any Lean theorem fails `-DwarningAsError=true` or uses any axiom outside `[propext, Classical.choice, Quot.sound]`.
