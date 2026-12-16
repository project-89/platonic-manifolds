# Can the reader choose the right product?

## Story Emerging from the Data

Imagine asking a reader whether a multiplication fact fits. Both the cluster and the triangle give every true fact full credit. Now give the reader several possible answers. The cluster accepts even the mistakes. The triangle singles out the right answer every time.

What changed was the question. By testing alternatives against the same clock, the reader can use distinctions that remain invisible when we score only true facts. A future experiment could ask whether an evolving system acquires this ability on its own.

## Technical Details & Receipts

**PROVEN (Lean 4)** · [Choice.lean](Choice.lean) extends the [arithmetic cycle](../clifford_cycle/README.md). Write the three residues $1,2,4$ modulo $7$ as $2^i$ with $i$ an index modulo $3$. Given two indices $i,j$, the correct answer is $i+j$ modulo $3$. For each proposed index $k$, the reader evaluates the original Clifford bond on the input phases and that candidate. Its score function never takes the answer key as an argument.

- `candidate_eq_gram` proves that when $u^3=1$, this score equals the real inner product between the phase of $k$ and the phase of $i+j$.
- `collapsed_candidates` gives score $1$ for every candidate when $u=1$.
- `triangle_candidates` gives $1$ for the correct answer and $-1/2$ for each wrong answer when $u=(-1+i\sqrt{3})/2$.
- `equal_fit_different_margin` proves equal scores on true products and correct-minus-wrong margins of $0$ and $3/2$, respectively, for every wrong candidate.

**Scope.** The reader uses a shared phase reference. The [earlier rephasing identity](../clifford_cycle/Triangle.lean) requires the multipliers assigned to a triple to satisfy the product relation. Wrong candidates in the triangle fail that condition. Their scores can therefore change under rephasing. This comparison requires an operational reference if local frame changes are treated as gauge freedoms. We supplied both arrangements and compared all candidates on the same finite table. No settling run, selection mechanism or out-of-sample generalization is implied.

### Replay

**PROVEN (Lean 4)** · Run from the Platonic Manifolds root with the same prebuilt Foundation dependencies as the arithmetic cycle.

```sh
python3 -B experiments/geometry_of_number/choice/check.py
```

The [checker](check.py) verifies the pinned parent files, appends this source to the literal unchanged `Triangle.lean` in memory and asks Lean to check the combined input. It verifies the earlier 13 triangle declarations against their recorded axiom dependencies. The [receipt](receipt.json) counts only the 4 additional theorems and binds the source digests and [parent receipt](../clifford_cycle/receipt.json). Its SHA-256 is `d1f425017e4b4299e649698d585edc6b6c071d744e456587cbb5b42445b782bf`.
