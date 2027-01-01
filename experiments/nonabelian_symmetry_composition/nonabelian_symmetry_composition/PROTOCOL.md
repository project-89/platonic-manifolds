# Experiment NA-1 Protocol: Blind Non-Abelian Symmetry Discovery & Zero-Shot Compositional Generalization on a Living Gauge-Coupled Oscillator Lattice

**Experiment ID:** `NA-1` (`nonabelian_symmetry_composition`)  
**Epistemic Tier:** `PROVEN (Lean 4)` (8 formal companion theorems) + pre-registered blind empirical protocol (`PRELIMINARY / EXPLORATORY` on `DEV`; becomes `MEASURED (Audited)` upon clean `PIN`, immutable `SEALED` execution, and independent post-run audit).  
**Substrate Philosophy:** Pure physics, mathematics, and geometry — zero neural networks, zero backpropagation, zero trained weights, zero supplied group tables, coordinates, factor labels, or corruption labels.

---

## 1. Scientific Hypothesis & Causal Question

Can a **living, self-adjusting gauge-coupled oscillator lattice** (`dK/dt ≠ 0`) governed by a single Free Coherence Capital functional

$$\mathcal{F}(V, \{R_g\}, K) = \sum_{e=1}^E K_e \langle v_{y_e}, R_{g_e} v_{x_e} \rangle - \sum_{e=1}^E U_{r_{\text{clr}}}(K_e) - \frac{\lambda_{\text{PR,eff}}}{2N}\|V V^\top\|_F^2 - \frac{\lambda_{\text{sep,eff}}}{N \beta} \sum_{x \neq y} \exp\!\big(\beta(\langle v_x, v_y \rangle - 1)\big)$$

with unit-sphere state oscillators $v_x \in S^{r-1}$, non-Abelian orthogonal generator rotors $R_g \in O(r)$, and living `CliffordCLR` bond couplings $\dot{K}_e = \eta_K [c_e R_0(K_e) - 2 K_e / r_{\text{clr}}]$:

1. **Blindly crystallize faithful non-Abelian group geometry** from anonymous, randomly state- and generator-permuted sparse transitions (30% atomic transitions held out) and generalize zero-shot via pure parallel transport ($v_{\text{pred}} = R_{g_k}\cdots R_{g_1} v_x$) to unseen atomic transitions, strict unseen balanced non-commuting 2-hop orders ($g_1 g_2 x \neq g_2 g_1 x$ where both orders traverse at least one held-out hop), and strict unseen 4-hop compositions (each traversing at least one held-out hop)?
2. **Demonstrate empirical consequences of non-Abelian curvature (`O(r)`) and dimensional capacity (`O(4)` vs `O(3)` for `Q_8`):** Does restricting generator rotors to a commuting Cartan torus (`Living-Abelian-U1`, same dimension $r$, same living `CliffordCLR`) degrade non-commuting multi-hop composition (motivated by Theorem 1), and does restricting `Q_8` to `O(3)` (where Theorem 8b proves zero exact injective homomorphisms exist into either `SO(3)` or full `O(3)`) empirically obstruct nearest-state multi-hop decoding while `O(4)` crystallizes faithfully? (Note: Theorem 8b rules out exact injective group homomorphisms into `O(3)` / `SO(3)`; it does not claim a universal 50% accuracy ceiling for approximate nearest-state decoding.)
3. **Demonstrate necessity of a living lattice (`dK/dt ≠ 0` via `CliffordCLR`) under blind contradictory outliers:** When 26% of observed edges are contradictory outliers sampled **strictly on observed clean input keys** (zero corruption labels, zero clean or corrupted observations on held-out atomic keys), does living `CliffordCLR` selectively melt low-alignment bonds ($c_e \le 4/r_{\text{clr}}$) while sustaining high-alignment bonds ($c_e > 4/r_{\text{clr}}$, motivated by the pointwise conditional bifurcation in Theorem 6), beating **both** uniform frozen non-Abelian (`Frozen-NonAbelian`, $K_e \equiv K_0$) **and** final-mean-coupling matched frozen non-Abelian (`Frozen-MatchedMeanK`, $K_e \equiv \bar{K}_{\text{living}}$, using the exact same node-inertia preconditioner `K_init`)?
4. **Achieve predictive zero-shot `G2` structured quadrant & double-order-unseen cross-factor generalization AND map a true within-world corruption phase-transition boundary:** On factored non-Abelian direct products $G_1 \times G_2$ with **disjoint structured quadrant holdouts** (where $G_1$ generators are never observed on $B_{\text{hold}}$ and $G_2$ generators are never observed on $A_{\text{hold}} \times B_{\text{seen}}$), does the blind lattice achieve predictive zero-shot `G2` generalization — including on strict cross-factor 2-hop queries where **neither** $(g_1, g_2)$ **nor** $(g_2, g_1)$ is fully observed (so both direct and order-swapping lookup score `0.0%`) — while honestly breaking down within the exact same underlying world when nested contradictory outliers overwhelm coherent evidence 3:1 (`p_corrupt = 0.75`)? (Note: Theorem 8a proves a sufficient block-diagonal direct-sum construction; Gate 4A tests predictive zero-shot `G2` generalization and logs cross-factor commutator and block-defect norms transparently as structural diagnostics rather than requiring strict block-diagonal recovery.)

*Normalization note:* `clr_cost_exact(K, r_clr)` integrates $2u/(r_{\text{clr}} R_0(u))$ from $0$ to $K$, whereas `Foundation.Rung0.JointCoherenceAscent.clrCost` integrates from $1$ to $K$. They differ by the constant per-edge offset $\int_0^1 \frac{2u}{r_{\text{clr}} R_0(u)}\,du \approx 0.8005147831014179$ at $r_{\text{clr}} = 5.2$, leaving all derivatives, `CliffordCLR` drift, and fixed-graph Free Coherence Capital comparisons strictly invariant.

---

## 2. Formal Lean 4 Companion (8 Proved Theorems, Zero `sorry`)

Located in `experiments/nonabelian_symmetry_composition/nonabelian_symmetry_composition_proof/NonAbelianSymmetryComposition.lean` (verified against `Foundation >= 1edaddf749056dc3d69cccabc2cad818e8217ea9`, `0 sorry`, `-DwarningAsError=true`, axioms strictly $\subseteq$ `[propext, Classical.choice, Quot.sound]`):

1. `abelian_commutator_collapse_obstruction` — Commutative homomorphism collapse & explicit `S_3`, `S_4` witnesses.
2. `nonabelian_faithful_composition_closure_and_separation` — Multi-hop `foldr` closure, conditional orbit separation, & `SO(3)` 90° witness.
3. `global_orthogonal_gauge_invariance_of_free_capital` — Exact invariance under full `O(r)` (`det = ±1`).
4. `polar_procrustes_exact_rotor_ascent` — MotherPrimitive trace identity & exact polar Procrustes optimality over `O(r)`.
5. `joint_nonabelian_coherence_ascent_law` — Exact continuous-time instantaneous `dF/dt ≥ 0` identity for living `(V, R, K)`.
6. `clr_corrupted_bond_expulsion_vs_clean_survival` — Pointwise conditional `CliffordCLR` drift, equilibrium, and capital inequalities (`c ≤ 4/r` vs `c > 4/r`).
7. `welch_schur_diversity_and_coset_collapse_barrier` — Welch spectral lower bound & Boltzmann separation inequality.
8. `direct_product_g2_factored_composition_and_q8_obstruction` — Sufficient direct-sum `G2` realizability + exact non-embeddability of `Q_8` into both `SO(3)` AND full `O(3)`.

---

## 3. Solvers & Matched Controls (All Blind)

Every solver receives ONLY `(N, M, r_embed, src, gen, dst)` with independently permuted state IDs `0..N-1` and generator IDs `0..M-1`. Multi-quench selection (`n_restarts = 24`) uses strictly the exact observed Free Coherence Capital $\mathcal{F}_{\text{obs}}(V, R, K)$. All iterative solvers share the identical node-inertia preconditioner `(deg_x * K_init + 1)^{-1}`.

| Method | Manifold | Couplings (`dK/dt`) | Purpose |
|---|---|---|---|
| `living_nonabelian` | `(S^{r-1})^N × O(r)^M` | Living `CliffordCLR` (`eta_K = 0.06, r_clr = 5.2`) | Primary living non-Abelian gauge lattice |
| `frozen_nonabelian` | `(S^{r-1})^N × O(r)^M` | Frozen (`eta_K = 0, K ≡ 1.5`) | Static uniform-coupling baseline |
| `frozen_matched_mean_k` | `(S^{r-1})^N × O(r)^M` | Frozen (`eta_K = 0, K ≡ mean(K_living)`, fixed `K_init` inertia) | Anti-magnitude-confound static baseline |
| `living_abelian_u1` | `(S^{r-1})^N × (SO(2)^{⌊r/2⌋} × O(1)^{r mod 2})^M` | Living `CliffordCLR` (`eta_K = 0.06, r_clr = 5.2`) | Commuting Abelian Cartan torus control |
| `static_spectral_procrustes` | Normalized adjacency top-$r$ eigenspace + polar `O(r)` | Frozen (`K ≡ 1.5`, one-shot) | Non-iterative static spectral baseline |
| `direct_lookup` | Majority-vote transition table (+ order-swapping check on Gate 4A) | None (tabular) | Strict unseen-query memorization guard (`0.0%` required) |

---

## 4. Strict Split Seal & Custody Protocol

- **`DEV` Split (Calibration Only):** Seeds strictly inside `[7,100,000, 7,200,000)`.
- **`SEALED` Split (Confirmatory Only):** Seeds strictly inside `[7,200,000, 7,300,000)`. Disjoint from `DEV`; unit tests verify split disjointness purely via metadata seed schedules (`get_suite_seed_schedule`) without materializing sealed world instances prior to `PIN`.
- **`PIN → ARCHIVE` Custody:** Runner unconditionally refuses `--split sealed` on a dirty Git tree (no override flag). After `PIN`, zero code, parameter, world-generator, or threshold edits are permitted; the sealed outcome is reported verbatim whether `PASS` or `FAIL`.

---

## 5. Pre-Registered Gates, Thresholds & Holm–Bonferroni Families

All inferential tests are exact conservative one-sided binomial sign tests across $n = 8$ paired worlds (`ties` counted against winning in denominator $n$; `8W/0L` yields $p_{\text{raw}} = 1/256 = 0.00390625$, Holm-adjusted $p_{\text{holm}} = 0.015625 < 0.05$ within each 4-test family).

### Gate 1 — Formal Foundations, Full `O(r)` Gauge & Production Equivariance, and `Q_8` Obstruction (`4` worlds, `1` edge held out per generator)
- `theorem_witnesses_8_of_8`: all 8 numerical witnesses pass (including explicit `det = +1` and `det = -1` in Theorem 3, and Theorem 5 FD relative error `<= 1e-6` + 40-step ascent `min dF >= -1e-12`).
- `gauge_invariance_both_det_signs_le_1e12`: explicit `det = +1` rotation AND `det = -1` reflection Free Capital invariance `<= 1e-12` across `4/4` worlds.
- `continuous_and_production_perm_equivariance_le_1e10`: exact state & generator relabeling equivariance `<= 1e-10` on BOTH the Theorem-5 continuous-step ODE AND the full production solver (`solve_gauge_lattice`, matched-randomness gauge-invariant observables `F_obs`, Gram `V V^T`, `c`, `K`, and predictions) across `4/4` worlds.
- `q8_o3_obstructed_mean_le_0p55_max_le_0p65`: `Q_8` in `O(3)` has mean `noncomm_2hop_acc <= 0.55`, max `noncomm_2hop_acc <= 0.65`, and max `unseen_4hop_acc <= 0.65` across `4/4` worlds.
- `q8_o4_crystallized_ge_0p95`: `Q_8` in `O(4)` achieves `held_atomic_acc >= 0.95`, `noncomm_2hop_acc >= 0.95`, and `unseen_4hop_acc >= 0.95` on `4/4` worlds.

### Gate 2 — Clean Sparse Non-Abelian Discovery & Strict Unseen Composition (`8` worlds: `A_4 (r=3), S_4 (r=3), S_3×S_3 (r=6), S_3×D_4 (r=6)`, 30% held out)
- **Holm Family 1 (`4` tests, `p_holm < 0.05`):**
  1. `living_nonabelian > living_abelian_u1` on `held_atomic_acc`
  2. `living_nonabelian > living_abelian_u1` on strict unseen balanced `noncomm_2hop_acc`
  3. `living_nonabelian > living_abelian_u1` on strict `unseen_4hop_acc`
  4. `living_nonabelian > static_spectral_procrustes` on strict `unseen_4hop_acc`
- **Thresholds & Sanity Guards:**
  - `living_mean_held_atomic >= 0.90`, `living_mean_noncomm_2hop >= 0.90`, `living_mean_unseen_4hop >= 0.85`
  - `direct_lookup_all_strict_queries_eq_0`: `0.0` on held-out atomic, strict unseen `noncomm_2hop`, AND strict `unseen_4hop` across `8/8` worlds
  - `commutator_separation_8_of_8`: `living_nonabelian` `mean_commutator_norm > 0.25` and `living_abelian_u1` `<= 1e-12` on `8/8` worlds.

### Gate 3 — Living Lattice Necessity (`dK/dt ≠ 0`) Under Observed-Key Contradictory Outliers (`8` worlds: `A_4 (r=3), S_4 (r=3), S_3×S_3 (r=6), S_3×D_4 (r=6)`, 30% held out + 26% contradictory edges on observed keys only)
- **Holm Family 2 (`4` tests, `p_holm < 0.05`):**
  1. `living_nonabelian > frozen_nonabelian` on `held_atomic_acc`
  2. `living_nonabelian > frozen_matched_mean_k` on `held_atomic_acc`
  3. `living_nonabelian > frozen_matched_mean_k` on strict `unseen_4hop_acc`
  4. `living_nonabelian > living_abelian_u1` on strict unseen balanced `noncomm_2hop_acc`
- **Thresholds & Mechanistic Verification:**
  - `living_mean_held_atomic >= 0.85`, `living_mean_unseen_4hop >= 0.80`
  - `clr_purification_ratio_ge_2p5_all_8`: `K_clean_mean >= 2.5 * K_corrupt_mean` on `8/8` worlds
  - `clr_corrupt_melt_frac_mean >= 0.70` (fraction of corrupted edges with `K < 0.25 * K_clean_mean`).

### Gate 4 — True `G2` Disjoint Structured Quadrant Generalization & Within-World Phase-Transition Boundary (`8` `G2` worlds: `S_3×D_4 (r=5), S_3×D_5 (r=5), D_4×D_4 (r=6), D_4×D_5 (r=6)` + `8` within-world nested `S_4 (r=3)` replicates across `p ∈ {0.00, 0.25, 0.50, 0.75}`)
- **Holm Family 3 (`4` tests, `p_holm < 0.05`):**
  1. `living_nonabelian > living_abelian_u1` on `g2_quadrant_atomic_acc` (`8` `G2` worlds)
  2. `living_nonabelian > static_spectral_procrustes` on `g2_quadrant_atomic_acc` (`8` `G2` worlds)
  3. `living_nonabelian > living_abelian_u1` on strict double-order-unseen `g2_cross_factor_acc` (`8` `G2` worlds)
  4. `living_nonabelian (p=0.25) > living_nonabelian (p=0.75)` on `held_atomic_acc` (`8` within-world nested replicates)
- **Thresholds & Honest Breakdown Guards:**
  - `g2_living_quadrant_atomic_mean >= 0.85`, `g2_living_cross_factor_mean >= 0.85`
  - `g2_direct_and_commuting_lookup_eq_0`: `0.0` on held-out quadrant atomic, strict `g2_cross_factor`, AND order-swapping commuting lookup on strict `g2_cross_factor` across `8/8` worlds
  - `boundary_within_world_nesting_verified`: exact match of `base_world_seed`, `n_obs_clean`, `held_atomic_sha256`, and `true_action_sha256` across all 4 levels of all 8 replicates
  - `boundary_p25`: `living` mean `held_atomic_acc >= 0.85` and `living - frozen >= 0.25`
  - `boundary_p75`: `living` mean `held_atomic_acc <= 0.45` (explicit majority-corruption breakdown regime).

---

## 6. Explicit Kill Conditions

The experiment FAILS (overall or on the affected gate) if any of the following occur on `SEALED`:
- Any Lean 4 theorem fails dual-mode verification or uses `sorry` / non-standard axioms.
- Any of the 12 Holm-adjusted directional sign tests fails (`p_holm >= 0.05` or wrong direction).
- `Frozen-MatchedMeanK` matches `Living-NonAbelian` on corrupted worlds (falsifying the claim that selective `CliffordCLR` bond differentiation drives purification beyond static coupling magnitude).
- `Living-Abelian-U1` matches `Living-NonAbelian` on strict unseen non-commuting 2-hop, 4-hop, or `G2` worlds.
- `Direct-Lookup` scores `> 0.0` on any clean strict held-out endpoint specified in §5 (Gate 2 held-out atomic, strict unseen balanced `noncomm_2hop`, strict `unseen_4hop`; Gate 4A held-out quadrant atomic and strict double-order-unseen `g2_cross_factor`, including order-swapping commuting lookup on Gate 4A), or any held-out atomic key `(x, g)` appears in clean or corrupted observations on any world (note: on corrupted Gate 3 / Gate 4B worlds, multi-hop majority-vote lookup walks can occasionally take corrupted detours and reach the target state by chance without held-out-key leakage).
- Majority observed-key corruption (`p = 0.75`) fails to degrade `Living-NonAbelian` below `0.45`.
