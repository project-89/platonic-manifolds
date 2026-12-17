# What does a returning wave certify?

A wave comes back to its starting pattern. Have we found the family that carries arithmetic in the Field Calculator? The answer depends on the update rule, the starting conditions and what the observer records.

The clearest clue comes early. Under the specified start, if the first updated pattern repeats immediately, we have exactly the family we wanted. A second way to tell is to check that the entire state reverses halfway around the clock. A return at the end also works when the geometry excludes a competing family of patterns. Without that exclusion, even the time of the first return can mislead us.

A separate question is whether a living lattice selects the whole family. Either branch passes the clock test on its own. To investigate selection we need to measure how much of each branch survives.

## Technical Details & Receipts

**PROVEN (Lean 4) under stated premises.** [CellWave.lean](CellWave.lean) uses a fixed linear map T on an additive commutative group with a scalar action. This includes ordinary real vector spaces. The [Field Calculator wave clock](https://github.com/vfd-org/vfd-field-calculator/blob/main/src/engine/dynamics.ts) motivates the following initialization and recurrence.

    x₀ = w,   x₁ = Tw,   xₙ₊₂ = T xₙ₊₁ − xₙ
    Sₙ = (xₙ, xₙ₊₁)
    W = ker(T² − T − I)

### Diagnostics

| PROVEN (Lean 4) | Exact scope |
|---|---|
| `early_iff` | x₂ = x₁ if and only if w ∈ W. |
| `reverse_iff`, `reverse_wave` | S₅ = −S₀ if and only if w ∈ W. On W, xₙ₊₅ = −xₙ for every n. |
| `return_state` | On W, Sₙ₊₁₀ = Sₙ for every n. The zero wave also passes. |
| `fourth_frame` | With r = (T² − T − I)w, the frame x₄ is (T² + T − I)r. |
| `return_zero`, `return_iff` | Assume v = −v implies v = 0. A return S₁₀ = S₀ forces x₄ = 0. When T² + T − I also has trivial kernel, the return is equivalent to w ∈ W. |
| `root_mode`, `target_mix` | Each eigenmode with gain c satisfying c² = c + 1 passes. Any linear combination of such modes also passes. |
| `mixed_counterexample` | An integer linear operator has a starting state whose first return is at step 10 despite w ∉ W. |

**PROVEN (Lean 4).** The counterexample acts on two pairs of integers. It sends (a,b) to (b,a+b) and (c,d) to (d,c−d). Start each pair at (1,0). The proof checks exact return, absence of earlier returns at all steps 1 through 9, and failure of the golden identity. This operator is an example for the general recurrence. The proof checks both consecutive frames for each state comparison. A single matching snapshot has weaker premises.

**ALGEBRAIC IDENTITY · Separate graph check.** For the 600-cell, T is the adjacency divided by 6. The [finite reference](../cell_reference/README.md) supplies the separate spectral exclusion for T² + T − I and identifies the real branches with gains (1 ± √5)/2. Dimensions, graph construction and numerical implementation are outside this Lean proof. The fixed wave map is an external diagnostic. These results do not establish selection by adaptive dynamics, calibration of a near-return threshold, or discovery of arithmetic operations.

### Replay

Use a prebuilt Foundation checkout at `e8c700f5854039655f18c672d0daee133d08f711`. From Platonic Manifolds set `FOUNDATION` to that checkout and run

```sh
d=experiments/geometry_of_number/cell_wave_proof
python3 -B "$d/check.py" --foundation "$FOUNDATION"
python3 -B -O "$d/check.py" --foundation "$FOUNDATION"
```

The [checker](check.py) replays all 14 statements through Lean and compares the toolchain, source digest and axiom dependencies with the [receipt](receipt.json). The allowlist consists of `propext`, `Classical.choice` and `Quot.sound`. No upstream files are changed.
