# What do the order clues tell us?

## Story Emerging from the Data

We ask the same question in worlds that agree on every product but disagree on which amount is larger. Can a reader keep its answers unchanged and still do better than guessing? It cannot. Whenever a fixed answer wins in one world, it loses in the other. A tie splits the credit evenly.

Responding correctly to the clues is meaningful, but it leaves some uncertainty about distance. When the product rules allow an independent way to score the symbols, we can mix in a little of that score. Every strict comparison in a finite list can remain correct even as the scale changes. The useful next check is whether the reader predicts new comparisons and how much uncertainty remains about the spacing.

## Technical Details & Receipts

**PROVEN (Lean 4)** · [Reversal.lean](Reversal.lean) uses a finite set of comparison indices. Each prediction is a strict preference or a tie. The truth in the second world is the Boolean complement of the first. Restrict the paired test to disagreements and use equal weights across worlds.

- `reversed_credit` assigns credit 1 for a correct answer, 0 for an incorrect one and 1/2 for a tie. A common answer contributes exactly 1 across the two reversed labels.
- `fixed_reversal_mean` averages over a nonempty set of such pairs. The pooled mean is exactly 1/2, regardless of the distribution of labels, dependence between probes or accuracy in either world taken separately.
- `reversal_gain` expresses the paired total above its baseline as the change in credit on the second world's labels when switching predictions. A change can help or hurt.
- `reversal_change_bound` gives $|S-N|≤C$ for total paired credit $S$, number of comparisons $N$, and number of answers changed $C$, including changes to and from a tie. For $N>0$ the mean can therefore exceed 1/2 by at most $C/(2N)$. This concerns decisions. A change in an internal state or a score that leaves its decision unchanged has no effect here.

**PROVEN (Lean 4)** · The remaining statements explain the difference between finite order tests and [global logarithmic rigidity](../../lean/SCALE.md).

- `finite_positive_step` gives a common positive step size for finitely many affine inequalities that are strict at zero.
- `finite_order_nonunique` takes any set of product triples $T$ and real scores $f,g$ satisfying $s(a)+s(b)=s(c)$ on $T$. Assume $g$ is not proportional to $f$, and $f$ respects a finite list of strict inequalities. Every sufficiently small positive perturbation $f+t g$ preserves all of those product equations and inequalities, yet no constant multiple of $f$ equals the perturbed score.

The perturbation theorem requires an independent score direction. It makes no quantitative lower bound on the surviving ambiguity and permits arbitrarily tight constraints. The result applies to continuous real scores and would not by itself settle uniqueness among a prespecified finite list of candidate weight permutations. Equalities or external metric data can impose additional constraints. No theorem here certifies a runtime, a particular numerical tolerance or a physical mechanism.
