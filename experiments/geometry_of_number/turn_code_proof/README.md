# How can one reply carry two turns?

Suppose the earlier turn leaves a stronger mark. Its direction sets the sign of the reply. The size of the reply tells us whether the next turn helped or opposed it. If the two contributions have equal strength, opposite turns cancel in either order in a simple sum.

Changing the timing can introduce a different problem. The records might still be distinguishable while the reader keeps using yesterday’s thresholds. We can test this possibility separately from a real ambiguity. When different histories can produce the very same noisy reading, any rule given just that reading must fail on at least one of them.

## Technical Details & Receipts

**PROVEN (Lean 4) · Conditional readout.** [TurnCode.lean](TurnCode.lean) imports the [directional response result](../directional_proof/README.md). Assume a known site, an oriented probe frame and exactly two ordered turns. Each turn has sign +1 or −1. The reader sees a single real amplitude. It compares the observation with four fixed template values A s + B t for signs s,t, using A > B > 0 from development. Neither sign is known to the reader. Ties fail.

**PROVEN (Lean 4) · Sharp decision regions.** `closer_high` and `closer_low` compare distances by the midpoint. Theorem `nearest_iff` gives the resulting regions for all four templates. For a clean measurement y, `robust_iff` requires each relevant boundary to be strictly farther away than the error bound e ≥ 0. The disturbance may take any value in [−e,e].

| True signs by time | Required for all errors | Strict upper limit on e |
|---|---|---|
| + + | y − e > A | y − A |
| + − | 0 < y − e and y + e < A | min(y, A − y) |
| − + | −A < y − e and y + e < 0 | min(y + A, −y) |
| − − | y + e < −A | −A − y |

For a correct choice, the nearest midpoint with any other template is one of the adjacent midpoints. Only A sets the nonzero boundaries. The magnitude of B matters for the ordering assumption and for separation of the templates themselves.

**PROVEN (Lean 4) · Transfer.** If a fresh schedule gives clean responses a s + b t, `transfer_iff` gives this necessary and sufficient condition for the fixed reader to recover all four histories under every admissible error.

    e < min(a − b, b − |a − A|)

The first term tests separation of the two opposing histories at zero. The second term allows the earlier amplitude to drift away from its calibration, up to the protection provided by the later amplitude. Exact calibration a = A, b = B reduces this to e < min(A − B, B) by `matched_iff`.

**PROVEN (Lean 4) · Mirror symmetry.** Theorem `mirror_transfer` uses [mirror_expansion](../directional_proof/Directional.lean) when simultaneous reversal negates the clean reading exactly. In this case the half-sum and half-difference of the ++ and +− readings give a and b. Those values diagnose a particular schedule. They need not equal the separately measured solitary amplitudes. A linear expression on these four cases alone cannot establish independence of the writes.

**PROVEN (Lean 4) · Limits for every scalar reader.** `midpoint_obstruction` allows distinct labels from the same or different schedules. If their readings differ by at most 2e, the midpoint is compatible with either label. No deterministic rule of that scalar alone can guarantee both labels. This argument requires identical side information for both cases. Theorem `equal_collision` shows that in an exactly equal-weight sum the +− and −+ labels are indistinguishable even at zero error. Equal solitary amplitudes do not force exact cancellation in an interacting lattice.

**Scope.** The proofs concern real arithmetic. They leave the writing dynamics, exact mirror symmetry of measured outputs, numerical conformance, and fresh-schedule performance to independent checks. The [experimental scorer](../turn_code/score.py) adds a 10⁻¹² numerical guard to its comparison with the error budget. Use the enlarged budget in the margin criterion for that conservative test. The midpoint obstruction uses the actual observation error budget.

### Replay

Use the pinned prebuilt Foundation checkout at `e8c700f5854039655f18c672d0daee133d08f711` as `FOUNDATION` and run from Platonic Manifolds.

```sh
python3 -B experiments/geometry_of_number/turn_code_proof/check.py --foundation "$FOUNDATION"
```

The [checker](check.py) verifies the Foundation and Mathlib pins, compiles both local proof dependencies in a temporary directory and checks the complete [receipt](receipt.json). The permitted axioms are `propext`, `Classical.choice` and `Quot.sound`.
