# What removing one fitted component can change

## Story Emerging from the Data

**PROVEN (Lean 4)** · Removing a fixed unit direction subtracts an
outer product from the molecular Gram matrix. The same holds when each
row is a difference between two molecules. Once two fitted axes lie in
the remaining space, removing the direction from an unseen molecule
preserves both of its coordinates on those axes. This distinguishes
refitting after removing a component from applying the same projection
twice.

## Scope

**PROVEN (Lean 4)** · [Deflation.lean](Deflation.lean) uses a real
inner product space. For a fixed unit vector $u$ and centered row $x$,
write $s_x = \langle x,u\rangle$ and $D_u x = x - s_x u$.
The same $u$ applies to all fit and evaluation rows.

| Result | Meaning |
| --- | --- |
| `deflateRow_neg` | Reversing the sign of $u$ leaves $D_u$ unchanged. |
| `deflateRow_orthogonal` | Every residual has zero component along $u$. |
| `deflateRow_coordinate` | Coordinates along directions perpendicular to $u$ survive. |
| `deflateRow_gram` | $\langle D_u x,D_u y\rangle = \langle x,y\rangle - s_x s_y$. |
| `deflateRow_pair` | The common fit mean cancels in a within-pair difference. |
| `deflateRow_pair_gram` | The matched Gram entry loses $(s_x-s_y)(s_z-s_w)$ for pairs $(x,y)$ and $(z,w)$. |
| `deflateRow_fit_axis` | If a nonzero multiple of an axis is a linear combination of residual fit rows, the axis is perpendicular to $u$. |
| `deflateRow_two_axis_gram` | For two such fixed axes the two-coordinate Gram agrees on original and residual rows. |

**ALGEBRAIC IDENTITY** · For a residual fit matrix $R$ and text Gram $G$,
an eigenvector $v$ of $R^\top G R$ with nonzero eigenvalue $t$
satisfies $tv=R^\top (GRv)$. The entries of $GRv$ supply the coefficients
in the fit-axis theorem. Zero eigenvalues have no such guarantee.

The results apply before any row renormalization. They compare the same
two axes on two versions of each evaluation row. Fitting on the original
and residual matrices can select different axes. The proofs assume the
supplied direction is a unit vector and leave its principal-component
status, split integrity, numerical implementation and empirical
molecular–language agreement to separate checks.

## Recheck

From the Platonic Manifolds root run
`python3 -B experiments/molecular_2d_replication/lean/check.py`.
The [checker](check.py) uses the same [pinned Foundation and Mathlib
environment](receipt.json) as the preceding molecular work. Pass
`--foundation` to specify a prebuilt checkout. The checker verifies all
eight theorems, the source digest and the standard axiom allowlist
(`propext`, `Classical.choice`, `Quot.sound`).
