# A clock in a changing connection

While the oscillators rest, the connections can keep changing. Suppose each connection moves at a speed determined entirely by its current strength. Away from a standstill, we can label its path by the time it takes to travel along it. On that scale each connection advances at the same pace, so the time between their readings stays constant.

This also explains how a small difference in ordinary strength can shrink. Where the motion slows, a fixed gap in travel time can correspond to a smaller gap in strength. Whether we can still measure that gap depends on the instrument and its precision.

## Technical Details & Receipts

**PROVEN (Lean 4) · Conditional result, post hoc companion to R-U9.** [QuietFlow.lean](QuietFlow.lean) treats a scalar autonomous differential equation on a convex interval I of real times. The hypothesis `Quiet I f A K` supplies all of the following at every t in I.

- The derivative of the trajectory K within I is f(K(t)).
- The rate f(K(t)) is nonzero.
- A supplied real function A has ordinary derivative 1/f(K(t)) at K(t).

The derivative within I accommodates either endpoint of a closed interval. The assumptions do not require the rate to be positive. They do exclude any equilibrium reached during that interval. Use the same A for every bond being compared. An arbitrary common additive constant has no effect on any difference.

### Conserved quantities

**PROVEN (Lean 4).** `unit_speed` applies the chain rule. The derivative of A(K(t)) is one. `clock_offset` and `translation` then apply the mean value inequality on I. For s,t in I,

    A(K(t)) − t = A(K(s)) − s
    A(K(t)) = A(K(s)) + (t − s).

By `pair_offset`, the difference A(K(t)) − A(J(t)) is independent of time. By `balanced`, the same is true of a sum over a finite list of forward bonds minus a sum over an equally long list of reverse bonds. For a triangle take the forward list (ab, bc, ca) and the reverse list (ba, cb, ac). The invariant is a circulation in A coordinates. Ordinary strength differences and their circulation can change.

### Sensitivity to the starting strength

**PROVEN (Lean 4).** `sensitivity` assumes a differentiable endpoint map P at x, the reciprocal derivative of A at x and P(x), a nonzero endpoint rate and the identity A(P(v)) = A(v) + τ throughout a neighborhood of x for fixed τ. It derives

    P′(x) = f(P(x)) / f(x).

For the standalone lemma, read the ratio with f(x) nonzero. Lean assigns a value to division by zero, so the formal algebraic lemma is slightly more general. The physical interpretation excludes that case.

The theorem `flow_sensitivity` derives the neighborhood identity itself for a family F of quiet trajectories, using P(v) = F(v,t) and F(v,s) = v for all starts v sufficiently near x. Differentiability of P at x remains an explicit premise. This version requires nonzero rates throughout. The ratio gives an infinitesimal sensitivity, with no finite-difference error estimate.

### Applying the result

**HYPOTHESIS · Physical bridge.** In the [quiet interval used by the simulator](../turn_code/study.py), identity positions give the proposed rate f(k) = I₁(k)/I₀(k) − k/4. The proofs leave the special-function properties, construction of A on the required range, path regularity, existence of a differentiable flow and numerical accuracy to separate work. The result applies only while the scalar rate law holds. A driven write, a strength intervention or passage through a zero of f requires separate treatment. It does not establish recovery of a memory by the available probes. Near a zero of f the derivative 1/f can make a small measurement error important.

### Replay

From Platonic Manifolds, set `FOUNDATION` to the prebuilt checkout at `e8c700f5854039655f18c672d0daee133d08f711`.

```sh
python3 -B experiments/geometry_of_number/quiet_flow_proof/check.py --foundation "$FOUNDATION"
python3 -B -O experiments/geometry_of_number/quiet_flow_proof/check.py --foundation "$FOUNDATION"
```

The [checker](check.py) checks the pinned toolchain and Mathlib inputs, elaborates the standalone source, verifies the axiom allowlist and compares all seven declarations against the [receipt](receipt.json). The permitted axioms are `propext`, `Classical.choice` and `Quot.sound`. No experimental data enter the proof.
