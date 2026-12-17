# Can a common rotation change what a number is close to?

A change of coordinates shared by all the vectors preserves their inner products. If we measure the preference for a shared factor before and after that transformation, the comparison gives exactly the same answer. The same applies to whether the numerically closer candidate wins.

## Technical Details & Receipts

**PROVEN (Lean 4).** [Rotation.lean](Rotation.lean) checks two claims over real inner product spaces.

- `GeometryOfNumber.ring_isometry` preserves the unscaled difference of the two sums over alternating edges. Dividing by three preserves equality.
- `GeometryOfNumber.nearer_isometry` preserves the signed difference between two similarities to a common query, including ties.

For unit vectors these are cosine scores. The same linear isometry must act on every vector. A projection, different maps for different vectors, nonlinear pooling or changing the decoder requires separate analysis. Neither statement says what the original scores are. See the [matched contrast and pooling proofs](../lean/README.md).

Replay using an existing prebuilt Foundation checkout pinned to `e8c700f5854039655f18c672d0daee133d08f711`. The [checker](check.py) compares the source and axiom dependencies with the [receipt](receipt.json) without changing the upstream tree.

```bash
python3 -B experiments/geometry_of_number/ring_rotation/check.py --foundation "$FOUNDATION"
python3 -B -O experiments/geometry_of_number/ring_rotation/check.py --foundation "$FOUNDATION"
```
