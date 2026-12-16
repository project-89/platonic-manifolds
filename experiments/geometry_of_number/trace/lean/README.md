# What the first motion can tell us

Even if all the hands point straight up, a nudge can reveal which output has the weaker connection. When each output belongs to just one relationship, its initial speed is proportional to the strength of that connection. Interchanging two strengths reverses the difference. This explains how a record could be read. The experiment must still show that the events wrote that record and that it lasted long enough to measure.

## Technical Details & Receipts

**PROVEN (Lean 4) · Domain corollary, local draft.** [FanPulse.lean](FanPulse.lean) imports `Foundation.Rung0_Substrate.GeometryOfNumber.ProductFlow` at the prebuilt Riemann Foundation delivery `e8c700f5854039655f18c672d0daee133d08f711`. This proof extends that delivery externally. It changes neither the pinned tree nor its integration status.

### Mathematical handoff

1. **Question.** For a product fan with a shared operand, can a single local kick distinguish unequal instantaneous couplings after an exact phase reset?
2. **Premises.** Use the upstream negative `productGrad` phase velocity. For each row the signed incidence at the hub is +1. At the two measured outputs the columns are −1 in their respective rows and zero elsewhere. The kick changes only the hub from zero to ε. Current K values may be drawn from the living flow. No step of the flow is frozen by this pointwise calculation.
3. **Boundary.** Equal strengths, vanishing sine and nonexclusive outputs can remove the distinction or invalidate the formula. The identity concerns initial **velocity**. The experiment reads **position** at a positive delay. Neither the history dependence of K nor the finite-delay decision or its precision follows from this theorem.
4. **Local proof.** The namespace `Platonic.FanPulse` contains `reset`, `output`, `difference`, `sensitivity` and `exchange`. The velocity difference is (K_B − K_A) sin ε, with kick derivative K_B − K_A at zero. The signed difference reverses on exchange. [Axiom and source receipt](receipt.json). This follow-up is independent of the earlier migration pin. Any upstream placement should use a separate Steward decision.

### Replay

Set `FOUNDATION` to the prebuilt delivery checkout and run from Platonic Manifolds.

```sh
test "$(git -C "$FOUNDATION" rev-parse HEAD)" = e8c700f5854039655f18c672d0daee133d08f711 &&
python3 -B experiments/geometry_of_number/trace/lean/check.py --foundation "$FOUNDATION"
```

Only `propext`, `Classical.choice` and `Quot.sound` occur in the printed dependencies. The [checker](check.py) replays these declarations against the published input hashes and compares the complete receipt.

- Source SHA-256 `56cfc7deafc9106de89b2458ba13cc906fb458ca7287a12dec501b5f330d065c`
- Receipt SHA-256 `40d3c84cd0eb2ca09fd005e270ccd63321d0030ac8afb0b2ca25a5567657db27`
