# I5L · What does holding one band fixed rule out?

## Story Emerging from the Data

**PROVEN (Lean 4)** · If the target encodes only the band held fixed in a pair, the two assignments tie. Even a perfect score on the reverse task gives at most 75% when the two tasks receive equal weight. A scalar encoding both bands can escape that bound. Passing it alone cannot establish a second geometric dimension.

## Precise scope

**PROVEN (Lean 4)** · [TwoProperties.lean](TwoProperties.lean) treats an exact table of target vectors indexed by two bands.

- `fixed_first_contrast` and `fixed_second_contrast` cancel the common term in an additive table of the form `v(h,b) = f(h) + g(b)`. Any function of the resulting difference gives the same score as the isolated varying term. This includes normalization followed by a fixed linear readout.
- `additive_iff_mixed_zero` characterizes an additive table. Choose one reference row and column. Subtract that column from every column. Every resulting row must equal the reference row, and this condition suffices. The identity concerns the vectors actually subtracted. Normalizing individual sums beforehand can break additivity.
- `one_property_tie` applies to any score taking zero contrast to zero, with half credit in a symmetric tie interval of nonnegative radius. `one_property_ceiling` gives the 75% bound for two equally weighted panels, allowing distinct pair counts, scoring directions and normalized nonnegative weights within each panel. Exchange the two band names to handle the opposite control.

**Scope** · Matching must give exactly the same encoded band. Close but unequal continuous measurements do not suffice. These lemmas certify the algebra of the controls. They establish no empirical performance or runtime conformance.

## Replay

Run `python3 -B experiments/molecular_2d_hydration_multi/lean/check.py` from the Platonic Manifolds root. The [checker](check.py) uses the sibling Foundation checkout for its prebuilt mathlib. Pass `--foundation` to select another checkout with the same Lean toolchain and pinned mathlib revision. The [receipt](receipt.json) records the source digest and transitive axioms.
