# Lean 4 Formal Companion — Experiment `R-J20` (`opposite_world_expander_decloaking_proof`)

- **Evidence Tier:** `PROVEN (Lean 4)` under stated mathematical premises (`0 sorry`, `-DwarningAsError=true`, axioms strictly `⊆ [propext, Classical.choice, Quot.sound]`, `Foundation` commit `e62d4f1b58e6bcb5eed017b36a42bb85d20dd6e8`).
- **Source:** [OppositeWorldExpanderDecloaking.lean](OppositeWorldExpanderDecloaking.lean) · **Receipt:** [receipt.json](receipt.json) · **Checker:** [check.py](check.py).

## 10 Kernel-Verified Declarations

1. `unrepelled_clr_global_synchronized_maximum` — Unrepelled `freeCapital` is globally maximized at uniform synchronization (`φ ≡ 0`, `k ≡ K*`), explaining why unrepelled attractive `U(1)` `CLR` (`R-J19`) favors merging on dense communities.
2. `degree_balanced_free_capital_joint_ascent` — Degree-weighted global balance leaves `Foundation.CLR` `k̇_e` unchanged and preserves exact autonomous Free-Capital ascent (`dF_bal/dt ≥ 0`).
3. `degree_balanced_hessian_normalized_laplacian_identity` — At fixed `k_e ≡ K*` and any positive vertex weights `d_i`, exact second variation at uniform synchronization equals `γ ∑ d_i v_i² - K* ∑_e (v_{src e} - v_{dst e})²` (recovering `L_sym` when `d_i` equals the graph degrees), separating dense communities from expanders and bypassing unnormalized `L` degree-heterogeneity failure.
4. `living_vs_frozen_pruning_energy_advantage` — From `clrCostSlope > 4/r`, proves living pruning costs `< (1 - 4/r) K* + (1 + 4/r) ε` vs. frozen `2 K*` (`> 9×` at `r = 5, ε ≤ K*/100`, numerically `~15.04×` at `ε = K*/1000`, limiting to `~15.25×`) plus a conditional balanced-cut comparison corollary.
5. `matrix_mother_primitive_gauge_invariance_and_joint_ascent` — Real `SO(D)` `CliffordMotherPrimitive` Cauchy–Schwarz bounds, exact local vertex gauge invariance, and exact joint Riemannian `SO(D)` + `Foundation.CLR` Free-Capital ascent (`dF_mat/dt ≥ 0`).
6. `abelian_u1_clutter_survival_floor` — At `r = 5`, `cos(π/6) = √3/2 > 4/5`, proving every `U(1)` bond in `[-π/6, π/6]` (analytically `1/6` of the uniform circle; exact survival band `arccos(4/5)/π ≈ 20.5%`) retains a unique positive resting equilibrium.
7. `nonabelian_sod_trace_concentration_chebyshev` — Abstract isotropic `1/D²` second moment & Chebyshev survival bound `≤ 1 / (c_crit² D²)` (`< 1/40` at `c_crit = 4/5, D = 8`, analytically covering Haar `SO(D)` for `D ≥ 3`) plus explicit finite orthogonal group `B_D ⊂ O(D)` (signed permutations) witness.
8. `expander_evaporation_buried_seam_uncloaking_and_frozen_bypass` — Variational Dirichlet upper bound for evaporated-expander seam uncloaking and lower bound `≥ M_cross K*` for frozen cross-seam bypasses for every potential with unit drop (`|v(src) - v(dst)| = 1`) across each bypass edge (covering step potentials or direct pin-to-pin bypasses, NOT a general lower bound on relaxed DC effective conductance through multi-hop series paths, which is evaluated numerically).
9. `pure_frustrated_expander_zero_hallucination` — Uniform non-asymptotic exponential extinction bound whenever `c(s) ≤ c_max < 4/r`.
10. `foundation_clifford_mother_and_module92_bridge_rj20` — Direct joint bridge invoking `CliffordMotherPrimitive`, `JointCoherenceAscent`, `MaxwellOrganogenesisAndScaleLaws`, and Module 92.

## Verification

```bash
python3 -B -O experiments/geometry_of_number/opposite_world_expander_decloaking_proof/check.py \
  --foundation /path/to/foundation
```
