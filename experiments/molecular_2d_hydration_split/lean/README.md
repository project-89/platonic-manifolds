# I5N · What can separate fits guarantee?

## Story Emerging from the Data

**PROVEN (Lean 4)** · Allowing each property its own map can only improve or preserve the best total fitting score. A strict gain means no single feasible map maximizes both property scores at once. The same fitting gain can accompany either better or worse assignment accuracy on new pairs.

## Guarantees and assumptions

**PROVEN (Lean 4)** · [SplitFit.lean](SplitFit.lean) considers two real-valued fitting objectives on the same feasible set of maps. Each score may include fixed weights. The shared objective must sum those same scores. The lemmas assume attainment of the indicated maxima.

- `split_regrets` decomposes the gain over a shared candidate into two nonnegative terms. Each term measures how much its property loses by using the shared map.
- `split_dominates` shows the total gain is nonnegative and vanishes exactly when that candidate maximizes both objectives.
- `split_zero_iff_common` assumes the shared fit maximizes their sum. Its gap to the separate optimum is zero exactly when a common optimizer exists. Several maps may attain the same optimum.
- `split_fit_test_reversal` gives an example with the two orthogonal maps on a line, +1 and −1. Two fitting pairs favor +1 for one property and one favors −1 for the other. A shared +1 scores 1 and separate signs score 3. On two new pairs favoring +1, shared accuracy is 100% and separate accuracy is 50%. Reversing the second new pair interchanges these accuracies.

These results concern exact fitting objectives. They do not certify numerical optimizers, rank thresholds, or the molecular measurements. Interpret a training gap only with a common feasible set and consistent objective scaling. Held-out performance is a separate empirical question.

## Replay

Run `python3 -B experiments/molecular_2d_hydration_split/lean/check.py` from the Platonic Manifolds root. The [checker](check.py) uses the sibling Foundation checkout with prebuilt mathlib. Pass `--foundation` for another checkout with the same pinned toolchain and mathlib revision. The [receipt](receipt.json) records the source digest and transitive axiom dependencies.
