# I5K · What can a shuffled-meaning control tell us?

## Story Emerging from the Data

**PROVEN (Lean 4)** · With the reference map fixed, averaging a pair's assignment accuracy across all 24 ways to permute the four favorable test labels gives exactly 50%. This holds even when the model has no information about chemistry. The mean alone tells us nothing about the model. The informative comparison asks where the intended assignment ranks among the alternatives and how it fares against order alone.

## Scope of the checks

**PROVEN (Lean 4)** · [LanguageControls.lean](LanguageControls.lean) treats a fixed molecule pair with true bands a and b. Let m(i,j) be the signed margin when the two proposed labels are i and j. The only assumption on m is that exchanging i and j negates the margin. This includes averages of signed margins from fixed wording routes.

- `band_shuffle_count` counts the 24 permutations. `shuffle_margin_zero` pairs each permutation with the one that swaps its two input bands. Their margins sum to zero.
- `band_credit_complement` and `shuffle_credit_half` give half credit in a symmetric tie interval and prove mean credit of one half over all 24 permutations. The tolerance may be any nonnegative real number.
- `shuffle_fixed_weight_mean` preserves either result for a weighted mean over finitely many pairs with fixed weights summing to one. All pairs can share the same permutation. The result also gives a zero mean for the 23 alternatives plus the original signed score taken together. Excluding the original label assignment changes the null mean.
- `normalized_scalar_sign` and `ordinal_spacing_invariant` show that the unit difference of two scalar labels depends only on order. Changing the spacing between strictly increasing levels leaves every such normalized contrast unchanged. Equal levels give zero.

**Scope** · The result concerns evaluation-label permutations and a fixed predictor. It does not extend to arbitrary refitting or to shuffling reference associations. The ordinal identity assumes exact normalization of each nonzero difference. A software threshold that zeros very small nonzero differences needs separate checks. These statements give no empirical claim about chemistry, language, or exchangeability.

## Replay

Run `python3 -B experiments/molecular_2d_hydration_language/lean/check.py` from the Platonic Manifolds root. The [checker](check.py) uses the pinned Foundation revision and prebuilt mathlib. To select another checkout of that revision, pass `--foundation`. The [receipt](receipt.json) records the source digest and transitive axiom dependencies.
