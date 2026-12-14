# What would a common isometry require?

## Story Emerging from the Data

**PROVEN (Lean 4)** · Perfect retrieval can coexist with a large distortion of
pairwise similarities. A discrepancy between just two pairs of unit vectors
places a lower bound on how well any one linear isometry can align them.

[Isometry.lean](Isometry.lean) works in real inner product spaces. Let
x and z be unit molecular vectors, y and w their paired unit text vectors
and Q a linear isometry into the text space.

- `pair_similarity_bound` bounds the absolute difference between the
  two within-view inner products by `‖Q x − y‖ + ‖Q z − w‖`.
- `pair_similarity_obstruction` rules out fitting both rows to error
  at most ε if the difference exceeds 2ε. Half the largest such
  discrepancy lower-bounds the worst row error for every common map.
- `perfect_retrieval_without_isometry` takes orthonormal queries u and v
  with targets u and 0.6u + 0.8v. Both rank their own target first by
  cosine under the identity map. Their pairwise cosine changes from
  zero to 0.6, precluding an exact common isometry.

The bound applies to the rows in the specified coordinate spaces. PCA,
centering and normalization can change the similarities. A comparison
after projection only tests those projected coordinates. The theorems
supply no empirical tolerance, statistical guarantee or verification of
the numerical solver.

Run `python3 -B experiments/molecular_2d_matrix/lean/check.py` from the
Platonic Manifolds root with the pinned Foundation checkout and prebuilt
Mathlib. Use `--foundation` for a different checkout at the same pin.
The [checker](check.py) verifies the source hash and transitive axioms
against the [receipt](receipt.json).

## What can the local sphere solve certify?

**PROVEN (Lean 4)** · [Secular.lean](Secular.lean) considers a single
row in a fixed orthonormal eigenbasis, with fixed spectrum e and field b.
The energy is the sum of `−bᵢ zᵢ + eᵢ zᵢ² / 2`. If q and x have unit
norm and `(eᵢ + μ) qᵢ = bᵢ` for every i, `secular_energy_gap` gives

`E(x) − E(q) = Σᵢ (eᵢ + μ) (xᵢ − qᵢ)² / 2`.

With every shifted eigenvalue nonnegative, `secular_energy_minimum`
certifies that q minimizes this energy globally on the unit sphere.
Zero shifted eigenvalues are allowed. The result assumes exact equations
and gives no guarantee about floating-point stationarity, the joint
manifold optimization, or performance on held-out molecules.

Verify the [separate receipt](secular.json) from the repository root with
`python3 -B experiments/molecular_2d_matrix/lean/check.py --secular`.
