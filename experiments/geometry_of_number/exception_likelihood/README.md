# Can silence tell us which row to check first?

Imagine a guide walking through a collection of rooms, with a preference for nearby doors. If the guide keeps passing a door they would usually take, it becomes a good place to check for a lock. The same walk remains possible with that door open. We can use the walk to choose a question even when it cannot settle the answer.

If the guide picks uniformly among unvisited rooms, every unvisited room is equally suspicious. There is a further surprise. Suppose a lock was placed uniformly at random before the walk. The whole observed sequence is just as likely under that story as it is with all doors open. Each compatible lock makes the path more likely, but a lock on any visited room would have made it impossible. The effects cancel exactly.

The next test is whether changing bonds can remember these missed opportunities well enough to guide a search. We can compare their choices with the best ordering the known sampling rule allows.

## Technical Details & Receipts

**PROVEN (Lean 4) · R-X6 · Conditional.** [ExceptionLikelihood.lean](ExceptionLikelihood.lean) checks 8 theorems in `Platonic.ExceptionLikelihood`. This local Mode B packet uses mathlib on the pinned Foundation toolchain. It complements the [decision tree proof](../exception_proof/ExceptionSearch.lean).

### What the sampler supplies

**PROVEN (Lean 4).** Fix an ordered path of 17 distinct legal rows. In the full model the first draw is uniform over n = 32 rows. In a specified deletion model it is uniform over n − 1 rows, with an unobserved row d removed. There are k = 16 subsequent steps. At step t, Sₜ contains the remaining rows under the full model. The common history supplies positive weights wₜ(y), for example a function of the previous row and y. Each model normalizes these same weights over its own remaining rows. Write xₜ for the next draw and Zₜ for the sum of weights on Sₜ.

`Shared` requires d ∈ Sₜ, xₜ ∈ Sₜ ∖ {d}, and positivity on Sₜ. `normalizer` shows that erasing d changes Zₜ to Zₜ − wₜ(d). `paths_positive` and `ratio` show that both path likelihoods are positive and give

    L_d / L_full = n/(n−1) × ∏_{t=0}^{k−1} Zₜ/(Zₜ − wₜ(d)).

The weights on the actual draws cancel. Candidates taking up more of the available weight along the path get larger factors. The initial uniform draw contributes 32/31. This result conditions on the supplied prefix sets and weights. Recomputing preferences using a changed graph could change the numerators too.

**ALGEBRAIC IDENTITY.** The [protocol](../exception/PROTOCOL.md) uses wₜ(y) = 4^(1 − Hamming(previous, y)) on the biased walk. Put qₜ(d) = wₜ(d)/Zₜ. The log of the product in the ratio is ∑ₜ −log(1 − qₜ(d)). The [reader](../exception/reader.py) uses this score even on the uniform control. Its likelihood interpretation applies only when the supplied weights match the actual sampler. The logarithmic rewrite is separate from the kernel-checked product.

### Uniform sampling

**PROVEN (Lean 4).** With unit weights and |Sₜ| = n − 1 − t, `telescope` and `uniform_ratio` give n/(n − 1 − k), here 32/15 for **each** compatible deletion. `uniform_mixture` divides the sum of these ratios over the 15 unseen rows by **32**, giving 1. That denominator counts all possible locations before drawing. Deleting a visited row contributes zero by the sampling model. Under this uniform prior and uniform sampling, observing the sequence leaves the prior odds of any deletion versus full support unchanged. It rules out visited sites as possible deletions. The experiment conditions on a deletion and uses the full model as a matched control.

### Ordering the questions

**PROVEN (Lean 4).** For one fixed history, place candidates in descending order of mass, where mass is deletion prior times path likelihood. With equal deletion priors the ratio above gives the same ordering. Let cost rise weakly with test position. For a permutation σ the posterior expected cost takes the form

    (fixed + ∑ᵢ cost(i) × mass(σ(i))) / evidence.

For exhaustive membership tests that stop at the missing row, cost is the test position. The full-support contribution is fixed because every unseen candidate must be checked in that world. The denominator is the same positive evidence under every ordering. `optimal_order` applies the rearrangement inequality to minimize this quantity at the sorted order. `strict_loss` proves that any strict inversion across distinct costs makes it larger.

**Scope.** The probability model, legal prefix sets, equal priors where used, and fixed position costs are premises. The proofs compare permutations for a given history. They do not certify the sampling code, a data-dependent selection filter, numerical ranking, dynamic couplings or a measured improvement.

### Replay

From Platonic Manifolds, set `FOUNDATION` to the prebuilt Foundation checkout at `e8c700f5854039655f18c672d0daee133d08f711`. The [checker](check.py) verifies the pinned inputs, compiles the local source, audits axiom dependencies and compares the result with the [receipt](receipt.json).

```sh
python3 -B experiments/geometry_of_number/exception_likelihood/check.py --foundation "$FOUNDATION"
python3 -B -O experiments/geometry_of_number/exception_likelihood/check.py --foundation "$FOUNDATION"
```

- Source SHA-256 `7942bbcf44b14c8098415bcaea6261778b3731629e4cdd07cc55904f78375627`
- Receipt SHA-256 `1358ca88b13075226ee442cf76c72ee2b5c0814042bead3f0891266b126d0a6c`
