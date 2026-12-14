# How much of one molecular aspect lies in another?

## Story Emerging from the Data

**PROVEN (Lean 4)** · Rotating the fitted axes inside either molecular
subspace leaves their overlap unchanged. For two subspaces of equal
positive dimension, the normalized score is the mean squared length
retained when projecting unit basis vectors from one into the other.
The missing fraction measures how much lies outside the second subspace.

## Scope and interpretation

**PROVEN (Lean 4)** · [Overlap.lean](Overlap.lean) takes two subspaces
$U,V$ of a common real inner product space. Each has a finite orthonormal
basis, $u$ with $p$ vectors and $v$ with $q$ vectors. The projection
identities assume orthogonal projections onto the indicated subspaces
exist. For frame matrices with these vectors as columns, the score is

$$S(u,v) = \sum_{i=1}^p \sum_{j=1}^q \langle u_i,v_j\rangle^2
         = \lVert u^\top v \rVert_F^2.$$

| Lean theorem | Consequence |
| --- | --- |
| `aspectOverlap_symm` | Exchanging the two frames preserves $S$. |
| `aspectOverlap_projection` | $S = \sum_i \lVert P_V u_i\rVert^2$. |
| `aspectOverlap_basis_independent` | Replacing either or both bases of the same subspaces preserves $S$. |
| `aspectOverlap_complement` | $S + \sum_i \lVert P_{V^\perp} u_i\rVert^2 = p$. |
| `aspectOverlap_bounds` | $0 \le S \le \min(p,q)$. |
| `aspectOverlap_fraction` | If $p=q=k>0$, then $0 \le S/k \le 1$. |

For structure and function, compare the two sets of directions in the
same molecular coordinate system. A fractional overlap can arise from
oblique directions even if the subspaces intersect only at zero. Different
fits, feature scalings or choices within a tied eigenspace can change the
subspaces themselves. The proofs do not establish statistical separation
from a null, prediction on unseen molecules, a molecular–language
isomorphism or floating-point implementation accuracy.

## Recheck

From the Platonic Manifolds root, run
`python3 -B experiments/molecular_2d_aspects/lean/check.py`.
Pass `--foundation` with a prebuilt checkout of the Foundation revision
in the [receipt](receipt.json) to override the default path. The
[checker](check.py) verifies the pin, rechecks the source in Lean,
restricts transitive axiom dependencies to `propext`, `Classical.choice`
and `Quot.sound`, and compares the receipt including the source digest.
