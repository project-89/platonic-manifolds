# What does the four-wording average establish?

## Story Emerging from the Data

**PROVEN (Lean 4)** · Each wording participates in six of the twelve crossed routes. Dropping a wording removes its reference row and its test column. The four resulting means average to exactly the original mean. A positive full mean can still come from just three positive routes, so the omission checks tell us whether the sign depends on one wording.

## The identity

**PROVEN (Lean 4)** · In [WordingMean.lean](WordingMean.lean) let m(i,j) be any fixed real margin for fitting on wording i and testing on wording j. Ignore the diagonal. Let M be the equal-weight mean of the twelve ordered routes, I(k) the mean of the six routes involving wording k, and D(k) the mean of the remaining six. The theorems give

- `wording_partition` proves D(k) + I(k) = 2 M.
- `wording_mean_omissions` proves (D(0) + D(1) + D(2) + D(3)) / 4 = M.
- `wording_all_omissions_pos` proves all four D(k) are strictly positive exactly when every I(k) is strictly below 2 M.

**PROVEN (Lean 4)** · The example in `wording_positive_minority` assigns +1 to all routes fitted on the first wording and −1/4 to the other routes. The full mean is +1/16, three out of twelve margins are positive, and omitting the first wording gives −1/4.

**Scope** · These identities apply to signed margins and to fixed linear contrasts such as matched minus mean shuffled margins. Use the same route scores and weights when deleting a wording. Taking a sign, counting correct assignments, rebalancing observations or refitting under deletion can change the identity. The proof makes no claim about experimental accuracy or numerical implementation.

## Replay

Run `python3 -B experiments/molecular_2d_hydration_families/lean/check.py` from the Platonic Manifolds root. The [checker](check.py) uses the pinned Foundation revision in the [receipt](receipt.json). Supply `--foundation` to use a different checkout of that revision with prebuilt dependencies. Replay checks the Lean source digest and each theorem's transitive axiom dependencies.
