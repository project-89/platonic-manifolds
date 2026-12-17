# Can bond maintenance alone protect differences?

Suppose a network rewards neighbors for pointing in the same direction. Maintaining a strong bond costs something. Could competition for a limited budget make it better for the network to keep different orientations?

**Consensus always remains a best choice under these assumptions.** Take any arrangement and keep every connection at its current strength. Turn every arrow to face the same way. The bill stays exactly the same and each bond receives the greatest possible agreement. A disagreement across any positive bond makes this improvement strict.

Dropping bonds can leave separate groups free to point in different directions. Those groups can tie consensus. A rule that actively selects differences needs some additional structure, such as a relationship that asks its endpoints to face different ways or a constraint that excludes collective alignment.

## Technical Details & Receipts

**PROVEN (Lean 4) under stated premises.** [CellConsensus.lean](CellConsensus.lean) considers spins in any real inner product space, including unit quaternions in real coordinates. Let E be a finite collection of ordered site pairs. Each listed pair enters once. For untwisted alignment, unit spins q and any spin-independent maintenance cost C, define

    F(K,q) = Σ_(i,j)∈E Kᵢⱼ ⟨qᵢ,qⱼ⟩ − C(K).

For any unit vector u, write constant(u) for the assignment of u to every site.

- `gap` gives F(K,constant(u)) − F(K,q) = Σ_(i,j)∈E Kᵢⱼ ‖qᵢ−qⱼ‖²/2. This equality holds even for signed gains.
- `dominance` proves that consensus attains the maximum for each nonnegative gain vector.
- `tie_iff` characterizes equality by agreement across every positive edge. Propagating equality along paths makes each connected component of the positive support constant.
- `upper_bounds_iff` shows that searching over every spin configuration and every admissible gain vector has exactly the same upper bounds as searching just over admissible gains with a single, fixed consensus orientation. This needs no compactness or attainment.
- `joint_max_iff` characterizes an attained joint maximum by optimal gains at consensus and equality across all surviving positive edges.

**Scope.** The admissible gain set can enforce a shared strength, a budget or other joint constraints. It must be independent of the spins. Consensus must remain feasible. The proof compares objective values at any instant, even when the gains evolve. It makes no claim that the dynamics follow the comparison path, reach consensus, avoid local extrema or forget all history. Spin-dependent costs, nontrivial transports and state restrictions require their own analysis. The earlier [balanced intervention](../cell_selection/PROTOCOL.md) imposed a spin-dependent penalty. This proof concerns the untwisted objective before adding it.

### Replay

From the Platonic Manifolds root, set `FOUNDATION` to a prebuilt checkout at `e8c700f5854039655f18c672d0daee133d08f711`. The [checker](check.py) verifies the source digest, toolchain, mathlib pin and axiom dependencies against the [receipt](receipt.json). It uses existing dependencies and leaves Foundation unchanged.

```sh
d=experiments/geometry_of_number/cell_consensus_proof
python3 -B "$d/check.py" --foundation "$FOUNDATION"
python3 -B -O "$d/check.py" --foundation "$FOUNDATION"
```

The proof uses mathlib directly. Its five statements permit only `propext`, `Classical.choice` and `Quot.sound`. The geometric specialization to real-coordinate spins is the premise used here. No claim of Foundation integration or simulator certification is made.
