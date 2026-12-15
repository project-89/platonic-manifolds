# Which molecular differences does a set of anchors retain?

## Story Emerging from the Data

**PROVEN (Lean 4)** · Counting every ordered pair and summing squared projected distances gives a familiar objective, the scatter of the centered molecular rows times twice their count. Restricting the list to neighbors and normalizing individual differences changes what gets counted. A short edge can now matter as much as a long one. For a fixed list, the best next direction is the one that captures the most squared alignment with these edge directions.

## All raw differences

**PROVEN (Lean 4)** · In a fixed real finite-dimensional chart let P project orthogonally onto the anchor span and let μ be the mean of n source rows. [PairCoverage.lean](PairCoverage.lean) proves

    ∑ᵢ ∑ⱼ ‖P(xᵢ − xⱼ)‖² = 2n ∑ᵢ ‖P(xᵢ − μ)‖².

`pair_centered_scatter` proves the identity for zero-sum rows. `pair_projected_scatter` applies it after projection and centering, stating the mean condition as ∑ᵢ xᵢ = nμ. Both orders of each pair are included and diagonal terms vanish. The right side reduces to ordinary individual coverage times 2n when the rows are centered. Normalizing each row after PCA can change the mean, so that extra condition deserves checking.

## Local normalized differences

**PROVEN (Lean 4)** · For edge e with endpoints aₑ and bₑ, take dₑ = (aₑ − bₑ)/‖aₑ − bₑ‖. Coincident endpoints contribute zero under the Lean convention. `pair_normalized_coverage` identifies ‖P dₑ‖² with the fraction of squared edge length retained for a nonzero edge. Repeated edges count with their multiplicity.

Let u be any unit vector perpendicular to the current span, such as a normalized nonzero anchor residual. For P′ projecting onto the span enlarged by u, `pair_axis_gain` and `neighbor_direction_gain` give

    ∑ₑ ‖P′ dₑ‖² − ∑ₑ ‖P dₑ‖² = ∑ₑ ⟨dₑ, u⟩².

`neighbor_greedy_step` shows that comparing these gains orders the resulting coverage after one step. This requires the same edge list for every candidate. The results leave global optimality, the choice of neighbors, floating-point implementation and transfer to language open. [The name-margin result](../../molecular_2d_contrasts/lean/README.md) explains why a ranking can still reverse.

## Replay

Run `python3 -B experiments/molecular_2d_differences/lean/check.py` from the leaf root. The [checker](check.py) verifies all six declarations and their transitive axiom dependencies against the [receipt](receipt.json) using the pinned Foundation build. Use `--foundation` to specify another prebuilt checkout at the same pin.
