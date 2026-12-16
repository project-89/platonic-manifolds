# What the arithmetic proofs establish

## Story Emerging from the Data

Can a perfectly faithful map of multiplication tell which prime is larger? It cannot. Swapping the names of the primes and their products preserves the entire table. A map that respects all those swaps must treat distinct prime pairs alike. In a fixed finite number of dimensions it runs out of room to keep infinitely many primes equally far apart.

If we tell the observer how to order the numbers and require product scores to add, the allowed scale narrows to a logarithm up to a common factor. In language there is a different obstruction. Summing words loses their order. These results show exactly which clues we should supply or remove in the next tests.

## Technical Details & Receipts

| Module · PROVEN (Lean 4) | Checked theorems | Scope |
|---|---:|---|
| [PrimeSymmetry](PrimeSymmetry.lean) | 14 | [Prime permutations, finite cutoffs and invariance](PRIME.md) |
| [FiniteDimension](FiniteDimension.lean) | 2 | [Infinite labels, constant distances and a uniform error bound](FINITE.md) |
| [ScaleRigidity](ScaleRigidity.lean) | 2 | [Power comparisons and ordered multiplicative scales](SCALE.md) |
| [RingContrast](RingContrast.lean) | 1 | Contributions from endpoints and absolute gaps cancel exactly in the six-vertex contrasts. Pair interactions remain possible. |
| [Position](Position.lean) | 3 | Permutation-invariant sums, lower bound on absolute error and a concrete hundreds–units swap. |

**PROVEN (Lean 4)** · If the distance kernel on naturals is invariant under every multiplicative bijection, restricting its arguments to distinct primes makes it constant by `invariant_prime_pairs`. For an embedding of all primes in a finite-dimensional real normed space, `equal_prime_distances_collapse` then forces coincident prime images. The implications are checked separately. No compactness argument about infinitely many labels applies directly to the finite table.

**PROVEN (Lean 4)** · For any deterministic function of a commutative sum of token contributions, permutations preserve the output. With targets 123 and 321 and the displayed token lists, the largest absolute error is at least 99. The proof allows arbitrary fixed token weights. It assumes exact addition and excludes auxiliary side information such as IDs and row-dependent tie breaking.

**PRELIMINARY / EXPLORATORY** · The [tokenization](../../../results/geometry_of_number/inputs/panel.json) and numerical results were checked separately. No theorem asserts numerical conformance, monotonically improving physical capability, a shared smooth manifold or any property of zeta zeros.

### Verification

From the Platonic Manifolds root, run `python3 -B experiments/geometry_of_number/lean/check.py`. Use `--foundation PATH` to point to an existing prebuilt Foundation checkout. The [checker](check.py) pins Lean and mathlib, rechecks the sources through Lean and compares transitive axiom dependencies against the [receipt](receipt.json). Only propext, Classical.choice and Quot.sound are permitted. No files are written in Foundation. The mathematical results are elementary tools for this program. No priority claim is made.
