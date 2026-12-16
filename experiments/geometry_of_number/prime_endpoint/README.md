# Finding a prime without knowing its name

Suppose you have a list of anonymous symbols and a diagram of how they combine. The diagram has been stretched and tilted. Can you still point to the individual ingredients?

Under precise conditions, yes. Look for directions you cannot make by adding together arrows pointing different ways. Then find the first observed point on each of those directions. This extra step matters because a prime and its powers point the same way.

There is a catch for the clocks. Every clock can retain a tiny trace of having been touched, even after the motions look settled. If we demand exact agreement too early, every symbol looks like a separate ingredient. The experiment must tell us what happens when we read imperfect measurements.

## Technical Details & Receipts

**PROVEN (Lean 4) · Conditional identification.** [Recovery.lean](Recovery.lean) joins the [representation lemma](../additive_view/README.md), the [first point criterion](../primitive_rays/README.md) and Foundation's `GeometryOfNumber.additive_impulse_fixed`. B is a matrix of constraints. For multiplication, each row adds the two operand coordinates and subtracts the product coordinate. X is the hidden matrix of factor counts. For a symbol s the entire observed row Pₛ is available in a common frame.

1. Every entry of X is a nonnegative integer. Each unit vector appears as a row. These hypotheses identify the first sample on each ray. For example, missing the prime 2 while retaining 4 could leave the wrong scale.
2. The real additive assignments satisfying Bv = 0 are precisely the column space of X. This rules out extra unconstrained dimensions. It cannot be assumed from the number of visible products alone.
3. For `recover`, the columns of P span that same space. For `endpoint_recovery`, it suffices that every input x gives BPx = 0 and Px = x − Bᵀy for some y. Under those conditions, `endpoint_span` applies the Foundation theorem to prove that every additive input is fixed. This gives exactly the required column space.

**PROVEN (Lean 4).** With those premises, the following are equivalent for each site s.

- Pₛ lies on an extreme ray of the cone of nonnegative sums of observed rows, with no observed point strictly between zero and Pₛ.
- Xₛ is a standard basis vector.

The observation test uses the points and their common origin. The hidden counts and the choice of representative sites occur in the proof. They are absent from the test. The result applies to any inventory with this structure. For actual prime-exponent vectors it identifies precisely the represented primes up to relabeling. Repeated identical inventories may give identical points. Neither magnitude order nor individual prime names follow. The theorem supplies no estimate of numerical stability.

**PROVEN (Lean 4) · Boundary.** The [finite response obstruction](../finite_response/README.md) applies to the full exact matrix exponential at finite time. Its rows are linearly independent. With a nonzero B that response cannot satisfy the fitted endpoint premise. A different reader can inspect persistent modes or use approximate relationships. The theorem does not preclude this.

**HYPOTHESIS · R-P1.** Test the observation rule on anonymous tables using finite living responses. Compare the unfiltered response, an explicitly declared filter, frozen controls at matched pull, direct algebra and the rule that a prime never occurs as a nontrivial product. The last rule can wrongly mark a composite when all its decompositions were hidden. Separate generator recovery, counts and any additional benefit of adaptive couplings. No claim about prime gaps, zeta zeros or a unique metric is implied.

### Replay

The pinned prebuilt Foundation delivery is `e8c700f5854039655f18c672d0daee133d08f711`. Use that checkout as `FOUNDATION`. The [checker](check.py) compiles the local prerequisites in a temporary directory, imports the existing Foundation impulse theorem, then checks the source digest and axiom dependencies against the [receipt](receipt.json). Run from the Platonic Manifolds root.

```sh
for part in primitive_rays additive_view finite_response prime_endpoint; do
    python3 -B "experiments/geometry_of_number/$part/check.py" --foundation "$FOUNDATION"
done
```

These are local domain proofs. The Foundation checkout and its delivery receipts remain unchanged. [Research plan](../../../docs/geometry_of_number/PROGRAM.md) · [Response chapter](../../../docs/geometry_of_number/RESPONSE.md).
