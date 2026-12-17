# What an outside observer can recover

Different histories can sound the same when the instruments have limited precision. An observer who receives the same report must give the same estimate. If the hidden quantities are far apart, that estimate must be substantially wrong for at least one history.

For a single hidden quantity this test works both ways. Give each possible history a range of acceptable answers. When the ranges of every pair that could sound alike overlap, the observer can always find an answer that works for all the histories compatible with a report. This observer knows the whole collection of possibilities. A practical reader may know much less.

## Technical Details & Receipts

**PROVEN (Lean 4) · R-U10 conditional companion.** [OffsetBound.lean](OffsetBound.lean) imports the [closed rectangle model](../second_probe_proof/README.md). A history i gives clean readings (yᵢ,zᵢ) and a scalar target Hᵢ. Each coordinate can change anywhere within its respective absolute error bound e or d, including the boundary. Compare histories with the same available side information. Their possible reports overlap exactly when both coordinate gaps are at most 2e and 2d respectively. There is no probability assumption.

- **PROVEN (Lean 4)** · `half_gap` gives each deterministic reader a shared report where it incurs an absolute error of at least |Hᵢ − Hⱼ|/2 on at least one history.
- **PROVEN (Lean 4)** · `estimator_iff` characterizes existence for history-specific error allowances rᵢ. Every overlapping pair must satisfy |Hᵢ − Hⱼ| ≤ rᵢ + rⱼ. Sufficiency follows by taking the supremum of all compatible lower endpoints. Each compatible upper endpoint bounds that set.
- **PROVEN (Lean 4)** · `uniform_iff` specializes to a constant tolerance. In a nonempty finite panel with nonnegative noise bounds, the smallest feasible uniform absolute tolerance is the largest half-gap over overlapping pairs, including self-pairs.
- **PROVEN (Lean 4)** · `relative_obstruction` rules out a relative guarantee t if some such gap exceeds t (|Hᵢ| + |Hⱼ|). The converse follows from `estimator_iff` with rᵢ = t |Hᵢ|. This convention requires an exact estimate at a zero target.

**PROVEN (Lean 4)** · `normalized_error` treats a specific reader. Let (ŷ,ẑ) be an allowed report from (y,z). Assume |y − H f(z)| ≤ r, |f(z) − f(ẑ)| ≤ L |ẑ − z| with L ≥ 0, and |f(ẑ)| ≥ m > 0. Then

    |ŷ / f(ẑ) − H| ≤ (e + r + |H| L d) / m.

For a uniform conclusion the premises must hold throughout the relevant rectangles. The bound separates approximation error from measurement errors and shows why a small denominator can be costly. These are conditional results. They do not establish a particular rate law, the residual size, practical access to hidden bonds, or any empirical score.

### Replay

Use the prebuilt Foundation checkout at `e8c700f5854039655f18c672d0daee133d08f711`. From the Platonic Manifolds root, point `FOUNDATION` at that checkout and run

```sh
python3 -B experiments/geometry_of_number/offset_bound/check.py --foundation "$FOUNDATION"
python3 -B -O experiments/geometry_of_number/offset_bound/check.py --foundation "$FOUNDATION"
```

The [checker](check.py) verifies the pinned inputs, compiles SecondProbe in a temporary directory, checks all five declarations against the permitted axiom basis and compares the [receipt](receipt.json). No trajectories are needed.
