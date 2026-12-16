# What can a change of order reveal?

## Story Emerging from the Data

Imagine a machine that multiplies whatever you put in. Take a step before feeding it a quantity. How many steps would you have to take after the machine to reach the same result? Counting them tells you the multiplier. The step supplies a ruler.

There is a limit to this trick. Two multipliers reach the same answer in either order. If we use the same linear movement for each multiplier everywhere, agreement on enough starting points forces the movements themselves to commute. A separate compass carried along each path could still behave differently if its transport depends on the path.

There is also a trap in using a single kind of movement to describe all of arithmetic. Asking the same reversible composition rule to stand for both addition and multiplication erases every distinction between positive integers. A useful next test would give these operations different roles and ask which information each contributes.

## Technical Details & Receipts

**PROVEN (Lean 4)** · Seven statements in [Operations.lean](Operations.lean), namespace `GeometryOfNumber`.

### What counts as a ruler?

**PROVEN (Lean 4)** · Write $S(n)=n+1$ and $M_p(n)=pn$ on the naturals. The superscript on $S$ counts repetitions.

$$
M_p(S(n)) = pn+p, \qquad S^k(M_p(n)) = pn+k.
$$

- `step_count_iff` proves equality at any given input exactly when $k=p$.
- `dilate_successor` and `unique_step_count` lift this to maps. $M_p\circ S=S^p\circ M_p$ with unique step count $p$.
- `dilate_successor_ne` shows $M_p\circ S\ne S\circ M_p$ for $p>1$. These maps act on naturals. The result does not assume they are invertible or define a group.

The successor is an explicit extra relation. See [prime relabeling and successor rigidity](../lean/PRIME.md) for why the multiplication table alone leaves the prime names ambiguous.

### Why give the operations distinct roles?

**PROVEN (Lean 4)** · `shared_group_code_trivial` assumes a map into any group and, for all positive $a,b$, both $f(ab)=f(a)f(b)$ and $f(a+b)=f(a)f(b)$. The product at $1\cdot 1$ forces $f(1)$ to be the identity by cancellation. Adding one repeatedly gives the identity for every positive integer. The group may be noncommutative. This still allows distinct composition rules, and $f(0)$ is unconstrained.

### What must agree on a multiplication square?

**PROVEN (Lean 4)** · `shared_multiplier_square` assumes a state $x(n)$ and shared maps $A,B$ for multiplying by $p,q$. Require exact action on all four arrows from $n$ through $pn$ and $qn$ to $pqn$. Then $A(B(x(n)))=B(A(x(n)))$. The maps can be arbitrary functions.

**PROVEN (Lean 4)** · `shared_multipliers_commute` adds linearity on a real vector space. Even a partial table suffices if the states at starts of complete, exact squares for this pair of multipliers span the space. Then $A\circ B=B\circ A$ everywhere. For a basis made of covered starts this follows simply by extending the equality linearly. The proof applies to arbitrary natural multipliers, including primes.

A missing edge, approximate fit or insufficient span leaves the global conclusion open. The theorem imposes no rule for transport on separate internal frames. Establishing holonomy there would require a specified transport law around a closed loop and a measurable return change. Endpoint agreement alone cannot supply it.

### Replay

**PROVEN (Lean 4)** · From the Platonic Manifolds root with the pinned local Lean toolchain and prebuilt mathlib in Foundation, run

```sh
python3 -B experiments/geometry_of_number/operations/check.py
```

For a different local checkout use `--foundation`. The [checker](check.py) uses the arithmetic track's [shared verifier](../lean/check.py), checks axiom dependencies and compares the [receipt](receipt.json). Receipt SHA-256 `89c2663e8b6dbcaf4a69e4d92412931c9ac51a754324990ad9c66c8b002ad4c0`.
