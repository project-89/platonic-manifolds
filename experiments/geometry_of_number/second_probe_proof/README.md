# Which second question could reveal a hidden history?

If two histories can give exactly the same noisy reply, asking the same question again can leave us with the same uncertainty. Every repeat could land on the same value between the two clean replies. A different question can break that tie if its possible replies are far enough apart.

The proof gives a way to check our proposed reader. We can test the worst allowed errors at the ends of each straight section of its calibration curve. We must include every bend inside the error range. This tells us when a particular measurement would suffice. Whether the living lattice produces such a measurement remains an experimental question.

## Technical Details & Receipts

**PROVEN (Lean 4) · Measurement model.** [SecondProbe.lean](SecondProbe.lean) extends the [single response argument](../turn_code_proof/README.md) to a pair of real observations. Fix the side information shared by the histories. Let y be the clean signed response and z the clean reply to the additional probe. A measurement (x,u) is allowed exactly when |x − y| ≤ e and |u − z| ≤ f, with nonnegative error budgets. This allows every point in a closed rectangle, including the boundary. There is no probability model.

### What any reader could recover

**PROVEN (Lean 4).** By `overlap_iff`, two clean pairs admit a common report exactly when both gaps are small enough.

    |y₁ − y₂| ≤ 2e   and   |z₁ − z₂| ≤ 2f

The coordinatewise midpoint works. The theorem `reader_iff` gives a converse for a whole family of histories with labels. A deterministic reader guaranteed correct throughout exists exactly when every pair with distinct labels has a gap strictly exceeding twice the relevant error bound in at least one coordinate. The proof chooses a compatible history wherever possible. It assumes the full family is available and makes no claim that a reader calibrated on a subset will generalize.

**PROVEN (Lean 4).** Theorem `repeat_iff` reduces two repeats with identical precision to the original scalar overlap test. Theorem `repeat_obstruction` permits any number of repeats of the same clean scalar with the same error bound. If the scalar intervals overlap, every report could equal their shared midpoint. Repetition may still help with random errors under additional assumptions.

### What this reader can recover

**PROVEN (Lean 4).** Consider a reader that uses the sign of x for the earlier turn and compares |x| with a cutoff T(u) to decide whether the later turn went the same way. A zero reading or a tie at the cutoff fails. For scoring only, let v = y when the true earlier sign is positive, and v = −y otherwise.

On a nonempty closed interval [l,r] of the second reading where T is affine, `cell_iff` gives necessary and sufficient conditions for correctness throughout the cell and the whole first error interval. Both rows require v > e.

| True relation of the turns | Additional strict condition |
|---|---|
| Same | max(T(l), T(r)) < v − e |
| Opposite | v + e < min(T(l), T(r)) |

**PROVEN (Lean 4).** Theorem `piecewise_iff` applies the same tests to every clipped cell covering exactly [z − f, z + f]. Constant tails count as affine cells. Overlapping endpoints and cells consisting of one point are allowed.

**ALGEBRAIC IDENTITY · Scoring.** If T is positive, the same-turn test already implies v > e. When the clean guess is correct, v = |y|. Taking the largest and smallest values of T over the two interval endpoints and all interior knots gives the corresponding strict test for the whole rectangle. A positive numerical guard on the first reading’s slack increases e by that guard in the strict test. It leaves f unchanged.

**Scope.** These are real-arithmetic guarantees conditional on the clean responses, error bounds and cutoff. Numerical tie tolerances, rounded arithmetic, calibration accuracy, simulation dynamics and measured outcomes require separate checks. No cross-history overlap is assumed or certified for a particular dataset.

### Replay

Set `FOUNDATION` to the prebuilt Foundation checkout at `e8c700f5854039655f18c672d0daee133d08f711` and run from Platonic Manifolds.

```sh
python3 -B experiments/geometry_of_number/second_probe_proof/check.py --foundation "$FOUNDATION"
python3 -B -O experiments/geometry_of_number/second_probe_proof/check.py --foundation "$FOUNDATION"
```

The [checker](check.py) verifies the toolchain and Mathlib pins, elaborates the standalone source and compares all 11 declarations against the [receipt](receipt.json). The allowed axioms are `propext`, `Classical.choice` and `Quot.sound`. The source imports Mathlib directly in the pinned environment. It does not modify the Foundation proof tree.
