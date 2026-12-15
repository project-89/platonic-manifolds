# Which direction covers the most of a fixed source pool?

**PROVEN (Lean 4).** A new direction can explain part of many other molecules at once. At each step, the direction with the largest sum of squared alignments to the remaining source residuals yields the smallest remaining sum of squared ambiguity diameters among the directions compared.

## What is covered

Fix a finite-dimensional real inner-product space, a span S of selected source vectors, its orthogonal projector P, and a finite pool of source vectors xᵢ. Write rᵢ = xᵢ − Pxᵢ. The [I5A span result](../../molecular_2d_anchors/lean/README.md) identifies 2‖rᵢ‖ as the largest possible displacement between orthogonal maps that agree on all selected anchor images, allowing reflections. One reflection attains the bound for every row at once.

For a candidate with nonzero residual, take its residual divided by its length as v. The [proof](GreedyCoverage.lean) starts with any unit v orthogonal to S and enlarges S by its line.

- `anchor_residual_step` gives the new residual rᵢ − ⟨rᵢ,v⟩v.
- `anchor_ambiguity_drop` proves that the decrease in ∑ᵢ (2‖rᵢ‖)² equals 4 ∑ᵢ ⟨rᵢ,v⟩².
- `anchor_greedy_step` orders the remaining ambiguity for any two eligible directions by comparing those scores.

The comparison requires the same chart and pool for every candidate. It gives a one-step ordering. Global optimality at a fixed budget, floating-point implementation, changes of centering or dimension, and language-model performance remain outside the proof.

## Verification

Run `python3 -B experiments/molecular_2d_coverage/lean/check.py` from the leaf root. The [checker](check.py) verifies the Lean file, source hash and transitive axiom dependencies against the [receipt](receipt.json). Use `--foundation` to specify another prebuilt checkout at the recorded pin.
