# Lean 4 Formal Companion — Experiment `R-J21` (`opposite_world_trap_escape_proof`)

- **Evidence Tier:** `PROVEN (Lean 4)` under stated mathematical premises (`0 sorry`, `-DwarningAsError=true`, axioms strictly `⊆ [propext, Classical.choice, Quot.sound]`, `Foundation` commit `6d86e6164ef358d3e4145f704f972f19e81f1d16`).
- **Source:** [OppositeWorldTrapEscape.lean](OppositeWorldTrapEscape.lean) · **Receipt:** [receipt.json](receipt.json) · **Checker:** [check.py](check.py).

## 6 Kernel-Verified Declarations

1. `constant_floor_no_go_trap_and_recloaking` — Proves the permanent-floor No-Go wall: any floor `0 < ε < K* / d_s` leaves the antipodal 1-wire trap strictly locally stable on `O(D)` (`-((K* - d_s ε)/D)‖U'(0)‖_F² < 0`), whereas a floor large enough to break rim traps (`ε ≥ K* / 5`) forces complete seam re-cloaking (`G_eff / G_hom ≥ 1` with `P ≥ 16` direct cross-seam wires).
2. `blind_renucleation_two_inequality_quartic_window` — Proves a static, local, single-captor design window (NOT a sufficient global recovery capacity law; omits the other `d_c - 1` pulsed clutter wires at the captured site) for `K ← max(K, β K*)`: `d_s β > 1` makes `I_D` dominate every `U_0 ≠ I_D`, flips antipodal `-I_D` strictly unstable (other symmetric reflections are not separately asserted), and gives a nonzero skew gradient for non-symmetric `U_0`; paired with the static healthy-vertex Frobenius SNR proxy `(d_s²/d_c)/β² > 16/(r² - 16)`, the two inequalities admit a common `β > 0` iff `d_c < ((r² - 16)/16) d_s⁴` (explicitly containing `β = 7/20 = 0.35` at `r = 5, d_s = 5` for `d_c ∈ {32, 40, 48}`, though global recovery is not guaranteed — e.g. 3D `4×` satisfies the inequality yet breaks down globally).
3. `cluster_capture_escape_and_autonomous_post_pulse_ascent` — Generalizes antipodal trap instability to a rigid, antipodal captured multi-site cluster (`b_ext β > w_cap`, omitting other pulsed clutter wires), proves exact post-pulse autonomous `SO(D) + Foundation.CLR` Free-Capital ascent (`dF_mat/dt ≥ 0`, zero floor), and proves exponential re-evaporation of subcritical pulsed bonds (`K(t) ≤ β K* exp(-γ t)`).
4. `bipartite_3d_cubic_zero_triangles_and_conductance_law` — Proves checkerboard parity 2-coloring flips across every 3D `NN` cubic edge (for even `Ly, Lz`), proving zero pure buried 3-cycles exist, plus the `8×8×4` single-wire leak lower bound `G_eff / G_hom ≥ 7/128` taking `G_hom = (32/7) K*` as given.
5. `collective_noise_averaging_and_holonomy_cubing_law` — Proves exact `σ² / d_s` vertex-average noise variance (`3 d_s`× ratio vs. the given 3-cycle variance `3 σ²` in a small-angle scalar noise model) and exact exponential holonomy cubing `(exp(-σ²/2))³ = exp(-3 σ²/2) < exp(-σ²/2)`.
6. `interior_port_leaf_shield_and_foundation_anchor_rj21` — Proves unpinned degree-1 detached rim/seam leaves carry zero harmonic current when measurement pins sit in the `d_s = 8` interior, bundled with a direct `Foundation` (`6d86e616`) anchor (`CliffordMotherPrimitive`, `U(1)` `JointCoherenceAscent`, `SettledLattice`, `MaxwellOrganogenesisAndScaleLaws`, Module 92).

## Verification

```bash
python3 -B -O experiments/geometry_of_number/opposite_world_trap_escape_proof/check.py \
  --foundation /path/to/foundation
```
