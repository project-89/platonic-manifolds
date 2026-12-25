# Formal Identities for Multi-Axis Compositional Steering (`M2D-L20`)

**Evidence tier:** `PROVEN (Lean 4)` (`0 sorry`, axioms $\subseteq$ `[propext, Classical.choice, Quot.sound]`).

`CompositionalAtlas.lean` formalizes six algebraic identities underlying `M2D-L20` and the `M2D-L13`–`L20` paired evaluation framework:

1. `Molecular2D.orthogonal_superposition_readout` — Stacking three displacements $(\delta_C, \delta_P, \delta_L)$ adds zero cross-talk to any linear readout $r_C$ orthogonal to $\delta_P$ and $\delta_L$.
2. `Molecular2D.single_dial_swap_exact_independence` — Reversing one dial ($\delta_C \mapsto -\delta_C$) changes the aligned linear readout by exact $2\langle \delta_C, r_C\rangle$ while shifting orthogonal readouts $r_P, r_L$ by exact $0$.
3. `Molecular2D.near_orthogonal_crosstalk_bound` — Under approximate orthogonality $|\langle \delta_A, r_B\rangle| \le c$, reversing dial $A$ perturbs linear readout $r_B$ by at most $2c$.
4. `Molecular2D.paired_baseline_cancellation` — Any molecule-independent additive prompt/origin offset $(b_A, b_B)$ cancels identically in the paired assignment sum across an isomer pair.
5. `Molecular2D.eight_way_constant_chance` — Any constant molecule-independent credit distribution summing to $1$ over the $8$ compositional cells yields exact $1/8$ ($12.50\%$) average joint accuracy.
6. `Molecular2D.binary_marginal_constant_chance` — Any constant binary-factor credit distribution summing to $1$ yields exact $1/2$ ($50.00\%$) average marginal accuracy regardless of prior bias.

## Scope Boundary

Each theorem proves an exact algebraic identity under its stated premises (linear inner-product readouts or constant-distribution baselines). None certifies an empirical language-model result or proves that transformer layers act linearly.

## Verification

```sh
python3 -B experiments/molecular_2d_compositional_atlas/lean/check.py --foundation ../foundation
```
