# Can weakening a few bonds beat the smooth arrangement?

Yes, if the simpler arrangement can fully satisfy most bonds and reduce the strength of the remaining opposing ones. The weaker connections still have positive strength. Reducing their upkeep saves enough to outweigh the remaining disagreement. An objective that rewards agreement and charges upkeep can therefore give a simpler shape a higher score.

The comparison assumes the required pattern of satisfied and opposed connections is available. It leaves open which arrangements the dynamics will reach. It also depends on allowing unequal strengths with no requirement to spend a fixed total.

## Technical Details & Receipts

**PROVEN (Lean 4) under stated premises.** [CellTradeoff.lean](CellTradeoff.lean) uses the actual Foundation results `R_SU2_pos` and `R_SU2_lt_half`. Take positive k, coordination 24 and a per-bond charge U satisfying

    U′(x) = 2x / (24 R_SU2(x))   for x > 0.

Then `slope_floor` gives U′(x) > 1/6, and `saving` applies the mean value theorem over [k/16, k] to obtain U(k) − U(k/16) > 15k/96. The choice of additive constant for U and its value at zero play no role. For c = (1 + √5)/4, `five_margin` and `five_strict` give

    4(k − U(k)) + (−k/16 − U(k/16)) > 5(kc − U(k)) + k/32 > 5(kc − U(k)).

Four signed alignments on the left are +1 at strength k and one is −1 at strength k/16. The smooth comparison uses c at strength k on every bond. The proof uses √5 < 9/4 to give a rational lower bound on the advantage.

**ALGEBRAIC IDENTITY.** For any finite nonempty collection of smooth bonds at possibly different positive strengths, choose k among those strengths maximizing kc − U(k). Assigning k to every smooth bond weakly increases their total payoff. If the competing pattern with the stated proportions is simultaneously feasible on that graph, multiplying the displayed comparison by the number of bonds divided by five then beats the original smooth total. This extension and graph feasibility are outside the Lean statements. There is no claim that the simpler arrangement is optimal or dynamically stable.

### Replay

Set `FOUNDATION` to a prebuilt checkout at `e8c700f5854039655f18c672d0daee133d08f711`. From the Platonic Manifolds root run

```sh
d=experiments/geometry_of_number/cell_tradeoff_proof
python3 -B "$d/check.py" --foundation "$FOUNDATION"
python3 -B -O "$d/check.py" --foundation "$FOUNDATION"
```

The [checker](check.py) verifies the source hash, upstream pins and Lean axiom dependencies against the [receipt](receipt.json). Foundation remains unchanged.
