# What does a reflected chain measure?

Imagine watching each clock in a line through its own mirror. Choose the mirrors so that every clock sees its neighbor turn the same way. The bonds evolve just as they do in a line with no reflections. At the far end the reading reverses exactly when the number of reflections along the line is odd.

This explains why a moving bond can give the same answer as a fixed bond. Their absolute motions may differ. Compare each line with its own unreflected reference and only the direction survives, provided the reference has moved. We supply the reflections by encoding the observations. Which observations belong together is a separate question.

## Technical Details & Receipts

**PROVEN (Lean 4) · R-X5.** [SignChain.lean](SignChain.lean) checks 23 declarations under `Platonic.SignChain`. The [protocol](../unknown_rules/PROTOCOL.md) uses a length-2 chain to compare two memberships and a length-6 chain to test candidate subsets. The formal argument covers arbitrary finite path length in exact real arithmetic.

### Local frames and changing bonds

**PROVEN (Lean 4).** Site 0 is clamped at a. Edge j joins parent j to child j+1. A true bit gives sign sⱼ = −1. Write g₀ = 1 and gⱼ₊₁ = sⱼ gⱼ for the product of preceding signs. If the plain angles are y, set xⱼ = gⱼ yⱼ and keep K unchanged. Then

    sⱼ xⱼ − xⱼ₊₁ = gⱼ₊₁ (yⱼ − yⱼ₊₁).

By `child_push` and `parent_push`, the child torque K sin(Δ) and the parent contribution −sⱼ K sin(Δ) transform by the child and parent signs respectively. By `alignment`, `bond_drift` and `capital_frame`, the cosine, bond drift η[R(K) cos(Δ) − K/4] and capital sum of K cos(Δ) − U(K) stay unchanged. These identities hold for any common functions R and U. They require no approximation of the Bessel ratio or maintenance integral.

### Terminal reading

**PROVEN (Lean 4).** The assembled vector field commutes with the change of frames. The same holds for the angle and bond additions in a classical fourth-order Runge–Kutta step. With free angles initially zero, fixed source and matching starting bonds, `rk4_frame` and `run_frame` therefore give the relation after every step. Theorems `terminal` and `identical_bonds` show that within a fixed coupling mode the final angle is the plain terminal angle times the product of signs, and that the bond strengths agree at each step. This compares reflected and plain paths in the same mode. Live and frozen paths can have different strengths and reference amplitudes.

**PROVEN (Lean 4).** For a nonzero plain reference the quotient q is +1 for even parity and −1 for odd parity by `normalized`. Theorem `pair_test` gives (1 − q)/2 = 1 exactly for a disagreeing pair. For N positive, equally weighted rows with common chain settings, `panel_test` gives

    |mean q| ≥ 1 − ε  iff  every row has the same parity,

provided ε ≥ 0 and εN < 2. A single dissent costs at least 2 in the magnitude of the sum. This conclusion concerns the observed rows alone.

**Scope.** The proofs concern the specified real-valued updates. They establish neither existence or uniqueness of continuous solutions nor a lower bound on the reference angle. The [numerical instrument](../unknown_rules/chain.py) must check reference size, bond motion, precision and refinement independently. No claim of learned signs, new generalization, or a benefit from changing couplings follows.

### Replay

From Platonic Manifolds, set `FOUNDATION` to the prebuilt Foundation checkout at `e8c700f5854039655f18c672d0daee133d08f711`. The [checker](check.py) verifies pinned inputs, compiles the proof, checks axiom dependencies and compares the result with the [receipt](receipt.json).

```sh
python3 -B experiments/geometry_of_number/sign_chain_proof/check.py --foundation "$FOUNDATION"
python3 -B -O experiments/geometry_of_number/sign_chain_proof/check.py --foundation "$FOUNDATION"
```

- Source SHA-256 `82fec57465daa5ce1178a5fb7deeb92a15a737482365c936c6119440141a97cf`
- Receipt SHA-256 `d00f04ec0403f915787e682c70fab0045ef919a51b9a2c61c95eb063f0c6db67`
