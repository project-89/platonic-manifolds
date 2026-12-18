# R-X9 Formal Proof Packet (`ArithClash.lean`)

**Evidence Tier:** `PROVEN (Lean 4)` (`0 sorry`, axioms $\subseteq$ `[propext, Classical.choice, Quot.sound]`).

## Scope

[ArithClash.lean](ArithClash.lean) proves the algebraic, geometric, and continuous-time foundations for Experiment **R-X9 ("Arithmetic Curvature: The Clash of Addition and Multiplication on a Living Gauge Lattice")**:

1. **Abelian Prime-Field Collapse (`abelian_prime_field_collapse`, `so2_gauge_collapse`):** Under exact order-divisibility ($R_+^p = I$), affine conjugation ($R_\times R_+ = R_+^g R_\times$), and commutation ($R_\times R_+ = R_+ R_\times$) premises, any commuting gauge group — including flat couplings ($R = I$) and Abelian $SO(2)$ rotations — collapses identically to $R_+ = I$ modulo prime $p$ for $1 < g < p$. (A trivial collapsed representation can still satisfy edge alignment while collapsing site distinguishability.)
2. **Blind Multiplier Uniqueness (`multiplier_unique_from_gauge_conjugation`):** Under the exact order-$p$ premise on $R_+$, the gauge conjugation law $R_\times R_+ R_\times^{-1} = R_+^k$ uniquely identifies the integer multiplier $k = g \pmod p$ without any supplied labels or coordinates.
3. **Constructive Non-Abelian $SO(6)$ Galois Witness (`so6_galois_exact_witness`, `so6_nonabelian_curvature`, `q6_add_exact`, `q6_mul_exact`):** For the infinite family $g^3 \equiv 1 \pmod N$, constructs explicit orthogonal matrices $R_+, R_\times$ (with `Rm6_cycle_det : det = 1`, orthogonal $R_+$, and strictly non-zero commutator whenever $\cos \theta_0 \neq \cos \theta_1$) together with unit-sphere sites $q_x \in S^5$ attaining exact $+1$ transport on every additive and multiplicative edge simultaneously. (Dimensional minimality and exact-order proofs for individual rings are separate from this constructive witness.)
4. **CRT & Determinant Lifting Algebraic Identity (`block_diag_ortho_and_det`, `crt_neg_det_lifts_to_SO`):** Proves the exact algebraic identity that the block direct sum of two orthogonal $\det = -1$ matrices is orthogonal with $\det = +1$ (supporting $O^-(2) \oplus O^-(4) \subset SO(6)$ and $A \oplus (-1) \subset SO(d+1)$; the empirical phase transitions themselves are tested numerically in Splits B and C).
5. **Exact Cayley Orthogonality & 3-Sector Living Coherence Ascent (`cayley_is_orthogonal`, `ortho_flow_preserves_orthogonality`, `gauge_trace_ascent`, `unified_space_gauge_clr_ascent`):** Proves exact orthogonality of the discrete Cayley update and exact continuous-time monotonicity $\dot F = \sum_i \|\dot q_i\|^2 + \sum_a \eta_R \|\Omega_a\|_F^2 + \sum_e \eta_K R_0(K_e)(U'_r(K_e) - c_e)^2 \ge 0$ across site spins, $SO(D)$ gauge operators, and Foundation's unshifted `CLR` bonds.
6. **Critical Lie-Pruning Bifurcation (`lie_pruning_below_death_line`, `truth_resting_above_death_line`):** Directly imports Foundation's `SettledLattice.clrDrift_neg_of_le_four_div` and `clr_resting_existsUnique_iff`, certifying strictly negative bond drift ($\dot K_e < 0$) whenever $c_e \le 4/r$ and unique positive resting bonds if and only if $c_e > 4/r$.

## Replay

```sh
PATH="$HOME/.elan/bin:$PATH" python3 -B experiments/geometry_of_number/arith_clash_proof/check.py --foundation ../foundation
PATH="$HOME/.elan/bin:$PATH" python3 -B -O experiments/geometry_of_number/arith_clash_proof/check.py --foundation ../foundation
```
