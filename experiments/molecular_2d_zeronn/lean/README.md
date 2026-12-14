# Chance levels for structure-to-text retrieval

## Story Emerging from the Data

**PROVEN (Lean 4)** · With a fixed score row and a uniformly reassigned
correct target, the expected Top-k credit is k/n even when candidates tie
at the cutoff. Exchanging two assignments with equal probability gives
half credit on average, including a symmetric tolerance band around zero.
The proofs concern score readouts. They give no guarantee that randomizing
a token codebook or refitting a shuffled training map creates this null.

[Shuffle.lean](Shuffle.lean) has three results in namespace `Molecular2D`.

- `topCredit_sum` assumes a cutoff score t with fewer than k scores above
  t and at least k at or above it. Each strictly better candidate earns
  one. The tied block divides the remaining slots equally, making the sum k.
- `uniformShuffle_topCredit` averages the correct candidate's credit over
  every permutation of the n indices. Swapping two indices preserves that
  average. Summing over indices and applying the first result yields k/n.
- `uniformSwap_pairCredit` averages the credit of an assignment margin
  and its negative. Ties within a nonnegative tolerance earn one half.

The Top-k proof uses one exact cutoff block. Floating-point proximity
tests need not partition scores into such blocks. Neither uniform
exchangeability of molecular data nor software conformance follows here.

From the Platonic Manifolds root run
`python3 -B experiments/molecular_2d_zeronn/lean/check.py`. The
[checker](check.py) uses the M2D-02 kernel and axiom checks and accepts
`--foundation` for a prebuilt checkout at the [receipt](receipt.json) pin.

## Decomposition of the similarity score

**PROVEN (Lean 4)** · [Projection.lean](Projection.lean) and the
[second receipt](projection.json) concern the [post hoc diagnostic](../RESIDUAL.md).
Represent centered Gram matrices as vectors with the Frobenius inner product.

- `similarity_partition` assumes orthogonality between each class component
  and the other view's class residual, and a unit overlap direction. It
  splits the original inner product into the class term, the product
  of projections onto that direction and the remaining inner product.
- `overlap_residual_zero` says that a text residual lying entirely on
  that line contributes zero once this projection is removed.

These statements concern real inner products. The scientific adequacy of
the token control and conformance of the numerical code are empirical questions.
