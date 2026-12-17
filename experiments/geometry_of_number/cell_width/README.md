# Can both branches fit in the same output?

Under the stated conditions, each surviving branch needs its own set of independent directions. The directions from different branches are perpendicular, so their required dimensions add. If the output is too narrow, an entire branch must vanish.

This matters for an observation that seems to favor a single branch. First check whether the width even permits both to survive. Then ask which branch the dynamics favor.

## Technical Details & Receipts

**PROVEN (Lean 4) under stated premises.** [CellWidth.lean](CellWidth.lean) assumes real matrices B and C of size 4 × d. It takes the following exact equalities as hypotheses.

    BBᵀ = m I₄,   CCᵀ = n I₄,   BCᵀ = 0.

- `joint_gram` stacks B above C to form U. Transposition gives CBᵀ = 0, so UUᵀ is block diagonal with blocks m I₄ and n I₄.
- `joint_rank` constructs an inverse using the reciprocal scalars when m and n are both nonzero. The rank of UUᵀ is then 8.
- `width_bound` uses rank(UUᵀ) ≤ rank(U) ≤ d to give d ≥ 8.
- `narrow` gives m = 0 or n = 0 for every d < 8, including d = 4. By `zero_branch` and `narrow_branch`, B = 0 or C = 0, since each diagonal entry of a real row Gram is a squared row length.

**Scope.** No part of this proof infers the hypotheses from unit row lengths or the 600-cell. Those require a separate certificate. The bound is necessary. It does not predict the dynamics above or below the bound, choose between the two branches, or give a tolerance for approximate equalities.

### Replay

From Platonic Manifolds, set `FOUNDATION` to a prebuilt checkout of `e8c700f5854039655f18c672d0daee133d08f711` and run

```sh
d=experiments/geometry_of_number/cell_width
python3 -B "$d/check.py" --foundation "$FOUNDATION"
python3 -B -O "$d/check.py" --foundation "$FOUNDATION"
```

The [checker](check.py) verifies six declarations, the toolchain, source hashes and allowed axiom dependencies against the [receipt](receipt.json). The allowlist is `propext`, `Classical.choice` and `Quot.sound`.
