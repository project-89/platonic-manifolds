# When does an anchor change a name ranking?

## Story Emerging from the Data

**PROVEN (Lean 4)** · A molecular projection can keep more of a query and still lose a correct name match, even when full alignment would be exact. Coverage measures retained length. Ranking depends on the direction separating the candidates. These are statements about the mathematical readout. The cause of any difference between the two drug cohorts remains open.

## A counterexample with perfect full alignment

**PROVEN (Lean 4)** · In [name_exact_swap_reversal](NameMargin.lean), take orthogonal unit axes u and v. Use an identity alignment and the unit query x = (3u + 4v)/5. The correct target is x itself and the distractor is v. Project the query and normalize it before scoring.

| Source directions retained | Squared length captured | Correct score minus distractor score |
|---|---:|---:|
| u alone | 9/25 | +3/5 |
| v alone | 16/25 | −1/5 |
| Full query | 1 | +1/5 |

Switching from u to v increases coverage at equal rank. The new prediction points directly at the distractor. With the same query and the correct label assigned to u instead, `name_coverage_reversal` also shows a reversal when going from u alone to the full query. That second example permits imperfect correspondence.

## What to measure

**PROVEN (Lean 4)** · For a prediction p and final name vectors a and b, let m(p) = ⟨p,a⟩ − ⟨p,b⟩. The candidate norms can differ, as happens when native unit states are projected into a smaller chart. In the same target coordinates,

    m(q) − m(p) = ⟨q − p, a − b⟩
    |m(q) − m(p)| ≤ ‖q − p‖ ‖a − b‖.

A shift common to both final candidates cancels. If m(p) exceeds this bound plus the tie tolerance, candidate a still wins against b at q. For a three-way win check both distractors. Separate normalization after adding a shared component may change the contrast. A common spelling need not correspond to an additive shared component.

**PROVEN (Lean 4)** · In a common chart with fixed orthogonal projector P, the raw margin lost by truncation satisfies

    m(x) − m(Px) = ⟨x − Px, (a − b) − P(a − b)⟩.

When Px is nonzero, a sufficient condition for a win after normalization is

    m(x) > tolerance · ‖Px‖ + ‖x − Px‖ ‖(a − b) − P(a − b)‖.

The omitted contrast controls how much the missing query direction matters. This projection formula assumes fixed coordinates, as under a fixed isometric identification of source and target. Separately refitting the partial polar map can also rotate the prediction. The first margin identity still applies to those predictions expressed in one target chart. Neither result certifies the numerical implementation, a benefit of adaptive couplings, coherence ascent, or any empirical accuracy gain.

## Replay

From the leaf root run `python3 -B experiments/molecular_2d_contrasts/lean/check.py`. The [checker](check.py) checks the source and transitive axiom dependencies against the [full receipt](receipt.json) using the pinned Foundation environment. The [first receipt](receipt_v1.json) covers the prefix through the first namespace closure, before the exact-alignment example was added.
