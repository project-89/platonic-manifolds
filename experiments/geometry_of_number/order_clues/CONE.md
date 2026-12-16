# What can the comparisons force?

The same clues can admit many different scales. We ask whether all of those scales agree on which item is larger. A representative guess can be right even when another scale fits every clue and gives the opposite answer.

Products supply the possible directions. Each comparison cuts away part of that space. We measure how far the remaining scales can disagree. This gives us a way to distinguish the information supplied by a clue from the choice a particular reader makes. The next test is whether an adaptive reader can use the information without being given the product rule.

## Technical Details & Receipts

**HYPOTHESIS** · Additional comparisons can reduce ambiguity even if the scale remains nonunique. This is an analytic control with no evolving state, physical dynamics or capital claim. The solver receives only a basis for product-additive scores and a list of directed comparisons, with no access to prime labels, axes, hidden weights or probes.

**ALGEBRAIC IDENTITY** · Let Z be a complete orthonormal basis of the right nullspace of the revealed product constraints. The scale family is

$$
s=Zw,\qquad s_i\ge 0,\qquad \sum_i s_i=n,\qquad s_h-s_l\ge 0\quad\text{for each clue }(l,h).
$$

Nonnegativity is an explicit assumption. Normalization fixes units and removes the all-zero solution. Assume a strictly positive scale meeting all clue inequalities strictly. Then the weak family is the closure of the strict one, since mixing any weak solution with an arbitrarily small positive share of the strict solution gives a strict solution. The normalized region is bounded because every score lies in [0,n] and the basis has full column rank.

**ALGEBRAIC IDENTITY** · A linear contrast takes its minimum and maximum on the vertices. A contrast with opposite signs strictly attainable in the region permits both orderings. A closed interval strictly to one side of zero guarantees that sign even under weak comparisons. If an endpoint is exactly zero and the other is nonzero, ties are possible in the closure while every strictly feasible solution has the same sign. An identically zero contrast forces a tie. Averaging distinct vertices gives a reproducible interior point for a full-dimensional slice, with no claim to a unique or uniform prior. Vertex means can change with additional clues even when a particular ordering was already identified.

**PRELIMINARY / EXPLORATORY** · [cone.py](cone.py) eliminates the mean constraint using its orthogonal complement. A linear program finds an interior point by maximizing the radius of an inscribed ball. The half-space intersection runs after translating and rescaling by that ball. Constant constraints are checked separately. Zero- and one-dimensional slices use the point and interval directly. The returned matrix has one row per anonymous symbol and one column per distinct vertex. The procedure uses double precision. Vertex feasibility and duplicate checks use 1e−8 absolute score tolerance. A numerically unresolved boundary does not certify a strict positive margin.

**PRELIMINARY / EXPLORATORY** · [Toy tests](test_cone.py) cover an unconstrained simplex, ordered ties on its boundary, a product segment, inconsistent clues, and direct linear-program checks in an independently specified synthetic basis. This verifies numerical behavior on examples only.

### Can one clue do it?

**ALGEBRAIC IDENTITY** · Post hoc diagnostic for the primary transfer pairs. Once the product equations span the exponent model (checked separately), normalized positive score weights w face one strict clue b·w > 0. A target h·w > 0 follows if h ≥ λb coordinate by coordinate for some λ ≥ 0. Here h is a nonzero difference between permutations and contains both signs. Necessarily λ > 0. The condition is also necessary. A negative hᵢ with bᵢ ≥ 0 would give a counterexample concentrated on that coordinate. Otherwise each negative hᵢ sets a lower bound hᵢ/bᵢ, while each positive bⱼ sets an upper bound hⱼ/bⱼ. If a lower bound exceeds an upper bound, take weights bⱼ and −bᵢ on those coordinates. They tie the clue and give a negative target. In both constructions mix in a sufficiently small amount of the strictly feasible true weights to enforce all strict inequalities while keeping the wrong sign. Normalize by a common positive scalar.

**PRELIMINARY / EXPLORATORY** · [single.py](single.py) compares these ratios by integer cross products after opening the key. It stores the first sufficient clue index (one-based, −1 for none) for each reversal in archived order. A forced answer with no such witness needs at least two clues, conditional on positivity and the full set of product equations. The diagnostic does not identify which clues the observer actually used. It was motivated by an inspected example after scoring.
