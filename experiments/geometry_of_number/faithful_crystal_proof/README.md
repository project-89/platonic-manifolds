# R-X10 Formal Proof Packet (`FaithfulCrystal.lean`)

**Evidence Tier:** `PROVEN (Lean 4)` (`33` declarations, `0 sorry`, axioms $\subseteq$ `[propext, Classical.choice, Quot.sound]`).

## Scope

[FaithfulCrystal.lean](FaithfulCrystal.lean) proves the algebraic, thermodynamic, geometric, and continuous-time foundations for Experiment **R-X10 ("Faithful Crystals: Boltzmann Self-Distinguishability, Composite Shadow-Collapse Immunity, Online Immune Cauterization, and Emergent 3D Symmetry")**:

1. **Non-Abelian 3D Symmetry Collapse & Constructive $SO(3)$ Witnesses (`a4_abelian_collapse`, `s4_abelian_collapse`, `a4_so3_*`, `s4_so3_*`):** Proves algebraically that any commuting representation (including $SO(2)$) of the 3D tetrahedron presentation ($a^3 = b^2 = (ab)^3 = 1$) forces $b = 1$ (collapsing $A_4$ to $\mathbb{Z}_3$) and any commuting representation satisfying the three necessary 3D cube power relations ($g_1^4 = g_2^4 = (g_1 g_2)^3 = 1$) forces $g_1 g_2 = 1$ (note those three power relations are necessary rather than a full presentation of $S_4$), alongside explicit orthogonal $\det = +1$ non-commuting $3\times 3$ matrix witnesses in $SO(3)$ for both $A_4$ and $S_4$.
2. **Global $O(D)$ Invariance & Exact Analytical InfoNCE Penalty Gap (`vdot_ortho_inv`, `infoncePotential_ortho_inv`, `nematic_blind_to_collision_vs_antipodal`, `infonce_separates_collision_from_antipodal`, `infonce_shadow_site_strictly_higher`, `infonce_total_crystal_beats_shadow`):** Proves that quartic Nematic repulsion is blind to site collisions versus antipodal separation ($\langle u, u\rangle^2 = \langle u, -u\rangle^2 = 1$), whereas the InfoNCE Boltzmann self-distinguishability penalty (`infoncePotential`) is globally $O(D)$-invariant, strictly separates collisions from antipodes at every $\beta > 0$, and is strictly higher on any exact quotient shadow where every site belongs to a collision cluster of size $\ge m \ge 2$ than on any $c_{\max}$-separated faithful crystal whenever $(N - 1) e^{\beta(c_{\max} - 1)} < m - 1$ (equivalently $\beta > \frac{\log((N-1)/(m-1))}{1 - c_{\max}}$). This certifies the conditional **InfoNCE penalty gap** alone; total Free Coherence Capital ordering (including edge, maintenance, centering, and Nematic terms) and single-pair empirical shadow avoidance remain empirical hypotheses tested by R-X10.
3. **Exact InfoNCE Time Derivative & Unified 3-Sector Free Coherence Capital Ascent (`infoncePotential_hasDerivAt`, `gauge_trace_ascent`, `unified_infonce_space_gauge_clr_ascent`):** Proves the exact closed-form time derivative of the InfoNCE self-contrastive potential and certifies exact continuous-time monotonicity $\dot F_{\text{InfoNCE}} = \sum_i \|\dot q_i\|^2 + \sum_a \eta_R \|\Omega_a\|_F^2 + \sum_e \eta_K R_0(K_e)(U'_r(K_e) - c_e)^2 \ge 0$ across site spins $Q$, $SO(D)$ gauge operators $R$, Foundation's unshifted `CLR` bonds $K$, dipole centering, Nematic spreading, and InfoNCE self-distinguishability. The Python simulator specializes $\gamma_{2,\mathrm{Lean}} = \gamma_{2,\mathrm{Python}}/N$ and integrates maintenance from $0$ rather than Foundation's base $1$ (an additive per-edge constant that preserves all derivatives, trajectories, and within-world restart rankings); discrete RK2 stepping and the positive `k_floor` remain empirical scope.
4. **Online Betrayal Cauterization (`betrayal_cauterization_neg_drift`, `truth_resting_above_death_line`):** Directly imports Foundation's `SettledLattice.clrDrift_neg_of_le_four_div` and `clr_resting_existsUnique_iff`, certifying strictly negative bond drift ($\dot K_e < 0$) at any positive $K_e > 0$ whenever post-betrayal alignment drops to $c_e \le 4/r$.

## Replay

Verified against pinned Foundation revision `9cc45d6908cbe4944e436631ac2f9acaf7e82a65`:

```sh
PATH="$HOME/.elan/bin:$PATH" python3 -B experiments/geometry_of_number/faithful_crystal_proof/check.py --foundation ../foundation
PATH="$HOME/.elan/bin:$PATH" python3 -B -O experiments/geometry_of_number/faithful_crystal_proof/check.py --foundation ../foundation
```
