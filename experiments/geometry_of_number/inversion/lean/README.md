# When multiplication and division give the same signal

After a write, the probe can favor a product and the answer to the corresponding division question equally strongly. We proved why under a specific pattern of connection strengths. The rows that use the written symbol as an input favor both answers. A second set of rows, the ones that produce that symbol, can push one answer out of contention. That gives us a way to test the explanation by removing just this second contrast and checking whether the preference disappears.

## Technical Details & Receipts

**PROVEN (Lean 4) · Local domain corollaries.** [Inversion.lean](Inversion.lean) imports `Foundation.Rung0_Substrate.GeometryOfNumber.ProductFlow`. The proof uses Foundation's `Rows`, `incidence` and `productGrad` directly. The linked checkout remains unchanged. The declarations here are local to Platonic Manifolds.

### Premises

A write at $a$ leaves strengths $K$ on rows $(z,x,y)$, where $z=x*y$. At the read all phases are reset to zero. Vary a displacement $s$ at $b$ while keeping that snapshot's strengths. There is no elapsed time during this measurement. For any table, `readDerivative` gives the slope at $s=0$ of the instantaneous velocity at $j$,

$$
D_{bj}=-\sum_e B_{eb} K_e B_{ej},\qquad B_e=e_x+e_y-e_z.
$$

For the reduction, the three sites $a,b,j$ must be distinct. The operation is commutative and each ordered pair of roles indexes the entire table bijectively. No associativity assumption is needed. On each row with $B_{eb} B_{ej}\ne 0$, the premise `roleWeights` requires

$$
K_e=k-d([x=a]+[y=a])-u[z=a].
$$

Here brackets indicate truth values as zero or one. The connection contrasts $d$ and $u$ measure the drop from the reference weight $k$ when $a$ is an input or the output, respectively. Other rows can carry arbitrary strengths.

### Consequences

`exactResponse` evaluates the derivative,

$$
D_{bj}=2\left(k-d([j=a*b]+[a*j=b])+u[b*j=a]\right).
$$

Let $p=a*b$ and let $q$ solve $a*q=b$. With the same role weights at the relevant candidates, `answerGap` gives the difference for distinct $p,q$ outside $a,b$,

$$
D_{bp}-D_{bq}=2u([b*p=a]-[b*q=a]).
$$

For a minimum reader, when $u>0$ the candidate that produces $a$ with $b$ is penalized. At $u=0$ the two responses coincide. With $d>u\ge0$, `separation` places either candidate strictly below all outsiders covered by the same premise.

`twinResponse` compares two tables on the same sites. If applying the second table's multiplication by $a$ undoes the first table's multiplication by $a$ for every input, the two input indicators exchange places. If the tables also agree whether $b*j=a$ and share $k,d,u$, the derivative at this $b,j$ is identical across the two tables.

**Boundary.** These statements concern the instantaneous read. The numerical study must check whether the live histories produce matching strength classes and the required inequalities. The score formula leaves out the written and probed sites. In the experiment a neutral observation can involve square rows with a separate strength, so that case needs a separate check. The proofs imply no equality of full trajectories, finite-pulse readings or runtime output.

### Replay

Use the prebuilt Foundation checkout at `e8c700f5854039655f18c672d0daee133d08f711`. From Platonic Manifolds run

```sh
python3 -B experiments/geometry_of_number/inversion/lean/check.py --foundation "$FOUNDATION"
```

The [checker](check.py) verifies the pinned Foundation sources, runs Lean with cached imports, verifies the declared axiom sets against `propext`, `Classical.choice` and `Quot.sound`, and compares the [receipt](receipt.json).

- `Inversion.lean` SHA-256 `9f3a1be1627499d7bbd1bf05d25c66728c95615299ea78870f6ec24219b398d7`
- `receipt.json` SHA-256 `b681cc6859d8c7a2b997713344979bda6914cab57daa29aa6d892225b35d3d55`
