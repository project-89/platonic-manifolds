# M2D-I5 · What does swapping donors within a triple measure?

## Story Emerging from the Data

**PROVEN (Lean 4)** · Giving each donor a turn makes a fixed answer
preference score exactly one third, even if it always picks the same name.
When both cyclic swaps reuse the same credit rows, their mean is determined
by the matched accuracy alone. Beating this control and exceeding one third
are the same test and supply only one piece of evidence.

## Scope

**PROVEN (Lean 4)** · [AllRoles.lean](AllRoles.lean) takes a real
three-by-three matrix. Row $i$ gives the credit for each candidate answer
under donor $i$. Each row must sum to one, allowing split ties. The matched
accuracy $A$ is the mean diagonal credit. The two assignments of donors
$(1,2,0)$ and $(2,0,1)$ to answers $(0,1,2)$ cover each off-diagonal
entry once. Their equally weighted mean accuracy is $W$.

- `tripleWrong_eq` gives $W=(1-A)/2$.
- `tripleAdvantage_eq` and `tripleAdvantage_pos_iff` give
  $A-W=(3A-1)/2$, positive exactly when $A>1/3$.
- `tripleAccuracy_constant` and `tripleAdvantage_constant` give
  $A=1/3$ and $A-W=0$ whenever the three rows are identical.

The identities require the same matrix for both swaps. A separately
fitted shuffled map, an outside donor or a single cycle needs its own
analysis. These proofs establish no software or empirical performance claim.

## Verification

From the Platonic Manifolds root run
`python3 -B experiments/molecular_2d_replication_gpu/lean/check.py`.
Pass `--foundation` for a prebuilt checkout at the [receipt](receipt.json)
revision. The [checker](check.py) reuses the M2D-02 kernel check and
compares the source digest and transitive axiom dependencies.
