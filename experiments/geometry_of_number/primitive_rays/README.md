# Which responses identify a primitive generator?

Imagine that every symbol has a hidden inventory of ingredients. We see only an arrow for each symbol, drawn in a common frame. The drawing can stretch and shear the picture so long as it preserves addition and keeps distinct inventories distinct.

We proved a way to recognize each ingredient under these conditions. Include a sample of every ingredient by itself. Allow arrows to be added and scaled by any nonnegative amount. The outside rays of this shape pick out the individual ingredients. A mixture can be split into arrows pointing in different directions. A single ingredient cannot.

One ambiguity remains. Repeating a single ingredient produces an arrow along the same ray. When the inventory consists of whole counts, the first observed point beyond the origin identifies the single copy. This gives a test for a system that might encode prime factors. Whether the moving lattice produces sufficiently faithful arrows is an experimental question.

## Technical Details & Receipts

**PROVEN (Lean 4) · Conditional identifiability.** [PrimitiveRays.lean](PrimitiveRays.lean) works in any real vector space. Let the observed vector be $p_s=L(x_s)$ for a symbol $s$, where $x_s$ is a vector of $d$ counts and $L$ is linear. Every standard basis vector $e_i$ must occur among the $x_s$. The tests on the left of the final equivalence refer only to observed vectors and the common origin.

- `cone_eq` proves that the finite nonnegative combinations of $p_s$ form exactly the image of the nonnegative orthant. Nonnegative real coordinates suffice. Injectivity is unnecessary for this step.
- `extreme_iff` assumes $L$ injective. A nonzero point of that cone admits only same-ray decompositions into two cone vectors exactly when it is a positive multiple of some $L(e_i)$. A zero summand is allowed. The proof splits off one positive coordinate.
- `count_scale` assumes injectivity and whole nonnegative counts. If $L(x_s)=rL(e_i)$ with $r>0$, then $r$ is at least one.
- `first_iff` proves the combined criterion. A point $y$ is observed, lies on an extreme ray and has no observed point strictly between zero and $y$ exactly when $y=L(e_i)$ for some $i$. This avoids selecting a norm. A zero observation is harmless. The theorem identifies points and allows multiple labels for a point.

**Scope.** With prime exponents as the hidden counts, powers of the same prime share one extreme ray. The method distinguishes the unit generator from its higher powers. The set of recovered vectors has no intrinsic ordering by prime magnitude. Missing a generator, merging directions or applying a separate scale to each observation can invalidate the hypotheses. The proof neither infers that the data satisfy the linear model nor specifies a numerical tolerance. It makes no assertion of a living advantage, dynamical convergence, prime spacing or zeta zeros.

### Replay

This proof imports Mathlib directly. The Foundation checkout supplies its prebuilt Mathlib and toolchain only. Use the Foundation revision `e8c700f5854039655f18c672d0daee133d08f711`, set `FOUNDATION` to that checkout and run from Platonic Manifolds.

```sh
python3 -B experiments/geometry_of_number/primitive_rays/check.py --foundation "$FOUNDATION"
```

The [checker](check.py) checks the pinned revisions, elaborates the proof, limits axiom dependencies to `propext`, `Classical.choice`, `Quot.sound` and compares the [receipt](receipt.json).
