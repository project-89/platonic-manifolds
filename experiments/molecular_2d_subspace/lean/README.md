# What can a rotation repair?

## Story Emerging from the Data

**PROVEN (Lean 4)** · A common rotation preserves all the angles in a
held-out panel. If the projected molecular and language directions disagree
on many angles, even the best common rotation must leave some average row
error. This strengthens the [one-pair obstruction](../../molecular_2d_matrix/lean/README.md)
by measuring discrepancy across a panel.

## The bound

**PROVEN (Lean 4)** · [Panel.lean](Panel.lean) takes paired unit vectors
$x_i$ and $y_i$ in real inner product spaces. Let $Q$ be any linear
isometry from the first space to the second. It can include a reflection.
Write $d_{ij}$ for the difference between the two within-view inner
products and $e_i=\lVert Qx_i-y_i\rVert$ for matched Euclidean error.

- `panel_gram_invariant` proves that applying $Q$ to all the molecular
  rows leaves their Gram matrix unchanged. This identity needs no unit
  norm condition.
- `paired_cosine_deficit` gives $e_i^2 = 2(1-\langle Qx_i,y_i\rangle)$.
- `pair_squared_gap` bounds $d_{ij}^2$ by $2(e_i^2 + e_j^2)$.
- `weighted_panel_gap` sums the bound with nonnegative symmetric weights
  $w_{ij}$, allowing zero weights to exclude pairs. The result is
  $\sum_{ij} w_{ij}d_{ij}^2 \le 4\sum_i (\sum_j w_{ij})e_i^2$.
  Averaging over positive total weight gives a degree-weighted error
  bound. A molecule with more eligible partners has more influence.
- `off_diagonal_panel_gap` specializes to all ordered pairs of distinct
  rows when $n>1$.

$$
\frac{1}{n(n-1)}\sum_{i\ne j} d_{ij}^2
\;\le\; \frac{4}{n}\sum_{i}e_i^2.
$$

Consequently, half the off-diagonal root mean square cosine discrepancy
lower-bounds the root mean square mapping error. A small lower bound alone
cannot certify a good fit. In high dimensions even unrelated panels may
have most pairwise cosines close to zero.

The bounds concern the particular unit directions used for evaluation.
Centering, projection and row normalization may all change the geometry.
These theorems do not cover unnormalized residual Gram statistics or
verify the empirical data, numerical implementation or uncertainty model.

## Recheck

From the Platonic Manifolds root with prebuilt dependencies at the pinned
Foundation checkout, run
`python3 -B experiments/molecular_2d_subspace/lean/check.py`.
For a different local checkout of the same revision, pass `--foundation`
with its directory. The [checker](check.py) compares the source digest and
transitive axiom lists to the archived [receipt](receipt.json).
