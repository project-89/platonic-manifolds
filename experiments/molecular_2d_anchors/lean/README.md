# How much of a query do the anchors determine?

**PROVEN (Lean 4).** Agreement on all observed source rows fixes the answer on their linear span. Outside that span, even maps that give identical predictions on every reference can disagree. The maximum displacement is twice the length of the query component orthogonal to the span.

## What is identified

Let S be the span of the selected source vectors in a fixed finite-dimensional real inner-product space. Let P project orthogonally onto S. Fix any orthogonal map Q from this space onto the target space. Consider all orthogonal maps R that agree with Q on the selected rows.

- `anchor_query_bound` shows that the distance between Qx and Rx is at most 2‖x − Px‖.
- `anchor_query_bound_attained` constructs one R that attains the bound for every x at once. Reflect the source across S before applying Q. The anchor predictions stay unchanged, so any loss that uses just these predictions also stays unchanged.
- `anchor_query_unique_iff` shows that all such maps agree on x exactly when x belongs to S.

The result refines the global uniqueness test in Foundation's `ZeroNNAnchorGatedRealtimeSyncLaws.lean` by specifying the residual ambiguity for each query. It applies to the orthogonal group including reflections. The comparison fixes the images of all anchors under Q. There can be other maps with the same total training loss and different anchor images.

## Counting dimensions

- `anchor_unseen_dimension` gives dimension(S orthogonal complement) ≥ d − n for n source rows in d dimensions. This applies to subsets drawn from a chart whose original centering remains fixed.
- `anchor_rank_of_centering` gives rank < n if the rows have a weighted sum of zero with at least one nonzero weight. Centering the n rows themselves and applying a common linear projection gives such a relation. After rescaling nonzero rows to unit length, use their lengths before rescaling as the weights.

For example, 192 selected rows in a fixed 256-dimensional space leave at least 64 dimensions outside the span. With exact subset centering at least 65 remain. When the algorithm reduces the map width to at most n − 1 the counting argument alone need not force a missing direction within that smaller map.

These are exact geometric statements. They do not verify floating-point ranks, predict recognition accuracy, or certify the behavior of a partial isometry that drops unobserved directions.

## Verification

Run `python3 -B experiments/molecular_2d_anchors/lean/check.py` from the leaf root. Use `--foundation` for a different prebuilt checkout at the pin recorded in [receipt.json](receipt.json). The [checker](check.py) rechecks [AnchorSpan.lean](AnchorSpan.lean), source hash and transitive axiom dependencies with the same mechanism as the matched-triple study.
