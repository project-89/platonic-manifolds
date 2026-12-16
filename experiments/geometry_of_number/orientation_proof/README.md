# Which response can tell a turn from its mirror?

Imagine exchanging the strength of every connection with the strength of its reverse. An ordinary small push gives the same reading either way. Push two sites together in perpendicular directions and a new signal can appear at their shared partner. It measures the excess strength around the triangle in one direction over the other. Reversing the connections flips that signal. Averaging their strengths erases it. Whether a history actually leaves such an imbalance is a separate question for the experiment.

## Technical Details & Receipts

**PROVEN (Lean 4) · Local response identities.** [Orientation.lean](Orientation.lean) uses Foundation’s signed incidence and Mathlib’s real quaternions. The proofs concern an instantaneous reading of the current strengths, which can have evolved up to that point.

- `linear_reversal` assumes a permutation of the rows that keeps each output and reverses its two inputs. Under this permutation of weights, every entry of −Bᵀ diag(K) B stays the same. A complete commutative table with both input orders has such a permutation.
- `output`, `left` and `right` evaluate the k components of the three gradient roles summed over all ordered inputs. Use distinct cue sites a and b with states cos(h) + i sin(h) and cos(h) + j sin(h). Every other quaternion is the identity. Conjugation in the operand terms follows the Hamilton product convention in the [experiment](../dimensions/PROTOCOL.md).
- `triangle` assumes commutativity and a⋆b=c, b⋆c=a, c⋆a=b. The sum at c is exactly

      sin²(h) [(K_ab − K_ba) + (K_bc − K_cb) + (K_ca − K_ac)].

- `opposite` and `averaged` show that transposition negates the bracket and averaging transposed pairs makes it zero. A zero sum can also result from cancellation among unequal pairs.

**ALGEBRAIC IDENTITY · Interpretation.** The pulse states have zero k coordinate. Subtracting a radial vector in the tangent projection leaves this component unchanged. In the study, c is outside both cues. The linear measurement uses the specified weighted incidence matrix. The formal results leave its derivation from quaternion dynamics, the evolution of ordered strengths, sign recovery and numerical agreement to separate checks. The single motif cannot establish a general benefit from extra dimensions.

### Replay

Use the prebuilt Foundation checkout at `e8c700f5854039655f18c672d0daee133d08f711`. Set `FOUNDATION` to that checkout and run from Platonic Manifolds.

```sh
python3 -B experiments/geometry_of_number/orientation_proof/check.py --foundation "$FOUNDATION"
```

The [checker](check.py) checks the pin and tracked inputs, invokes Lean on the source using cached dependencies and compares the complete [receipt](receipt.json). It checks the axiom set of every declaration listed there against `propext`, `Classical.choice` and `Quot.sound`.
