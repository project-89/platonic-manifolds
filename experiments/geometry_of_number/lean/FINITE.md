# How much room do interchangeable primes need?

## Story Emerging from the Data

Can a map with a fixed, finite number of coordinates respect every renaming of the primes and still keep the primes apart? If it covers every prime, the answer is no. The renamings make all distinct pairs equally far apart. Yet a bounded region of such a map must place some primes arbitrarily close together. Equal distances therefore put every prime in the same place.

The same argument bounds the size of the map even when the distances are only approximately equal. This suggests a useful test for a growing collection of numbers. Track how the widest and narrowest gaps between primes change, and identify which extra information allows the map to keep them apart.

## Technical Details & Receipts

**PROVEN (Lean 4)** · [FiniteDimension.lean](FiniteDimension.lean) contains two results.

- `distance_le_spread` takes an infinite label set and a map into a proper metric space, where closed balls are compact. Assume a nonnegative bound $ε$ such that for every pair of distinct labels $i,j$ and every pair of distinct labels $k,l$, one has $d(x_i,x_j) ≤ d(x_k,x_l) + ε$. Then $d(x_a,x_b) ≤ ε$ for **every** $a,b$. This is a uniform absolute bound across the entire set. A small average error or a small error on sampled pairs does not meet the premise.
- `equal_prime_distances_collapse` takes all primes and a finite-dimensional real normed space, including any fixed Euclidean dimension. Equal distances on distinct pairs force all images to coincide. The theorem uses the infinitude of primes and the preceding result with $ε = 0$.

**PROVEN (Lean 4)** · The connection to [prime symmetry](PRIME.md) uses the distance function. For any map $F$ on the naturals, let $K(m,n)=d(F(m),F(n))$. If $K$ is invariant under every multiplicative bijection, `invariant_prime_pairs` gives exactly the equality required by the second theorem for the restriction of $F$ to primes. This allows the coordinates themselves to rotate under relabeling. The modules verify these implications independently.

The proof chooses an infinite sequence of distinct labels. The distance bound puts all images in a closed ball. Compactness gives a convergent subsequence, so images of distinct labels become arbitrarily close. Any distance greater than $ε$ would force all such pairs to stay separated by a positive gap.

**HYPOTHESIS** · For finite samples, compare a cutoff that preserves generator permutations with a cutoff by ordinary magnitude. Record the number of generators, dimension, minimum and maximum distances and the largest discrepancy under a permitted relabeling. Hold the scale fixed across sample sizes. A finite set can occupy a regular simplex in sufficient dimension. The proof gives no finite-sample threshold, no convergence rate, and no claim about the actual language atlas or coupling dynamics.

The [checker](check.py) records the source digest and transitive axiom dependencies in the shared [receipt](receipt.json).
