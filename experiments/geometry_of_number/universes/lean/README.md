# What a pairwise summary forgets

Can a count of how symbols appear together reveal which balanced multiplication rule produced a table? The proof shows this particular count always gives the same answer for tables of the same size. Each input meets each possible result equally often, so adding up the pairs loses the information about which inputs produced which result. A useful next test is to follow how the living connections respond to the individual products.

## Technical Details & Receipts

**PROVEN (Lean 4) · Local domain corollary.** [LatinGram.lean](LatinGram.lean) imports `Foundation.Rung0_Substrate.GeometryOfNumber.ProductFlow` directly. It uses the upstream `Rows` and `incidence` definitions. The proof is local to Platonic Manifolds and has no upstream registry entry.

### Premises and result

Write a row as `(c, a, b)` in Foundation order, with inputs $a,b$ and result $c$. The predicate `Platonic.LatinGram.FullLatin` requires each projection onto $(a,b)$, $(a,c)$ and $(b,c)$ to be a bijection from rows to ordered symbol pairs. This includes all $n^2$ rows, in any order. It imposes no associativity, commutativity or identity law. The signed incidence row $e_a+e_b-e_c$ counts coinciding roles separately.

- `swap`, `cross` and `same` reindex the finite sums. Each role paired with itself contributes $nI$. Each ordered pair of distinct roles contributes the all-ones matrix $J$ before signs.
- `gram` proves $B^\top B=3nI-2J$. The two positive and four negative cross terms give the coefficient of $J$.
- `action` proves $(B^\top Bx)_i=3n x_i-2\sum_j x_j$. The theorem `indistinguishable` shows every common function of this matrix gives the same value for full Latin tables of the same order.

**Scope.** This unweighted matrix is a static baseline control. The theorem leaves open what can be read from the individual rows, nonuniform live weights, nonlinear responses and histories. The [table construction and checks](../TABLES.md) handle the concrete examples separately. The Lean proof neither checks the Python implementation nor assumes the deliberately broken table satisfies the Latin premises.

### Replay

Use a prebuilt Foundation checkout at `e8c700f5854039655f18c672d0daee133d08f711` with its pinned Lean toolchain. Set `FOUNDATION` to that checkout and run from Platonic Manifolds.

```sh
python3 -B experiments/geometry_of_number/universes/lean/check.py --foundation "$FOUNDATION"
```

The [checker](check.py) checks the revision and tracked Foundation inputs, runs Lean against cached imports, checks each printed axiom list against `propext`, `Classical.choice` and `Quot.sound`, then compares the complete [receipt](receipt.json). It performs no build or checkout.

- `LatinGram.lean` SHA-256 `b2822b950026d669b01254001a5867d4c7c57d5a984f3f82f24c11c45865c8f2`
- `receipt.json` SHA-256 `cf615a833a4ec09a9148f2127d4fe8eed6721b226e64e072d786d378d0be5791`
