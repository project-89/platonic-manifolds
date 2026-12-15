# M2D-I2 · Where does a donor enter a frozen decoder?

## Story Emerging from the Data

**PROVEN (Lean 4)** · Holding the host and layer fixed, a full name span
and its last token give exactly the same patched tensor if and only if
the extra name positions already agree with the host. Different inputs
can still yield the same answer. A larger patch carries no automatic
guarantee of a higher score.

**PROVEN (Lean 4)** · To assess how much of a named prompt's advantage
over chance survives, compute a margin on each matched pair. Averaging
these margins gives exactly the same result as applying the margin to
the two mean scores. This avoids dividing by an individual pair's lift,
which can be zero or negative.

## Residual substitution

**PROVEN (Lean 4)** · [Sites.lean](Sites.lean) models a single aligned
layer as a function from positions to residuals. A Boolean mask selects
the donor at each marked position and keeps the host elsewhere. Both
inputs share one position index. No forward step occurs between writes.

| Theorem | Meaning |
| --- | --- |
| `sitePatch_eq_iff` | For a common mask and host, two patches agree exactly when donors agree at every marked position. |
| `sitePatch_shared` | Under this agreement, any deterministic readout of the patched tensor is identical. |
| `sitePatch_union` | Two writes from one donor equal one write on the union. |
| `sitePatch_commute` | Disjoint masks, such as the name and final colon, commute even for distinct donors. |
| `sitePatch_overwrite` | Writing the entire span erases an earlier write to its last token. |
| `sitePatch_nested_iff` | With one donor and nested masks, equality depends exactly on host–donor agreement at the additional positions. |

The [M2D-I1 contrast identities](../../molecular_2d_intervention/lean/README.md)
explain why identical inputs to a deterministic scorer yield a tie when
no other input depends on donor identity.

## Paired retention

**PROVEN (Lean 4)** · Let $p$ be patched assignment credit, $n$ intact
named-prompt credit, and $q$ the target fraction of lift above chance.
Define $M_q(p,n)=(p-1/2)-q(n-1/2)$.

- `liftMargin_ratio` gives $M_q\ge 0$ exactly when
  $(p-1/2)/(n-1/2)\ge q$ for $n>1/2$.
- `liftMargin_half` reduces $M_{1/2}\ge 0$ to $2p\ge n+1/2$.
- `liftMargin_weighted` proves
  $\sum_i w_i M_q(p_i,n_i)=M_q(\sum_i w_i p_i,\sum_i w_i n_i)$
  for a finite index set and common weights summing to one. Paired
  resampling with multiplicity divided by sample size is one example.

Empirical site selection, finite-precision implementation, the validity
of a sampling design and any observed threshold crossing all require
separate evidence.

## Recheck

From the Platonic Manifolds root run
`python3 -B experiments/molecular_2d_sites/lean/check.py`.
Use `--foundation` for another prebuilt checkout at the revision in
[receipt.json](receipt.json). The [checker](check.py) checks the source
digest and the transitive axiom sets for all nine declarations against
the allowlist `propext`, `Classical.choice`, `Quot.sound`.
