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

## One direction across four subspaces

**PROVEN (Lean 4)** · For any single unit vector $x$ and four subspaces
$V_i$ with orthogonal projections in the same real inner product space,
write $q=\tfrac14\sum_i\lVert P_{V_i}x\rVert^2$.
[Localization.lean](Localization.lean) gives three consequences.

* `meanRetention_frames` expresses $q$ as $\lVert W^\top x\rVert^2/4$
  for the four concatenated orthonormal frames of equal width. Different
  frames can overlap.
* `meanRetention_deficit` gives
  $\sum_i\lVert P_{V_i^\perp}x\rVert^2=4(1-q)$.
* `meanRetention_each` guarantees $\lVert P_{V_i}x\rVert^2\ge 4q-3$
  for every $i$. A mean of 0.95 therefore guarantees at least 0.80
  in every subspace. At $q\le 0.75$ this bound adds nothing to
  nonnegativity.

The same direction must be used in all four terms. These identities
apply to any unit vector, including the direction selected in the
[post hoc analysis](../POSTHOC.md). They leave the SVD optimization,
numerical measurements, significance and chemical interpretation
outside the proof. Recheck the independent [receipt](localization.json)
with `python3 -B experiments/molecular_2d_aspects/lean/check.py --localization`.
