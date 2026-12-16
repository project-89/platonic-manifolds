# I5M · Which mass shortcuts does balancing remove?

## Story Emerging from the Data

**PROVEN (Lean 4)** · Equal total weight for pairs agreeing with mass and pairs reversing it forces any strictly increasing or strictly decreasing mass ranking to exactly 50% accuracy. A curved mass score can still win both kinds of comparison. Beating chance alone therefore cannot exclude all uses of mass.

## Scope of the proofs

**PROVEN (Lean 4)** · [MassBalance.lean](MassBalance.lean) treats one measured property at a time. Order each pair by its measured target value, then compare the two masses.

- `balanced_mass_order` assumes strict mass inequalities and weight ½ in each direction. The groups can contain different numbers of pairs. Scores compare exact real numbers with half credit for ties. A numerical tolerance that turns a strict comparison into a tie can violate this premise.
- `pool_balanced_strata` shows that any normalized mixture of such half-credit strata also scores ½. A rule may choose its strict orientation separately for each stratum, provided the order balance holds inside every stratum where it makes that choice.
- `mass_excess` gives an exact accounting of the change from always picking the heavier molecule. The gain equals weighted credit won on reversals minus weighted credit lost on agreements. This permits partial credit.
- `mass_curve_can_win` exhibits a score using only squared distance from mass 100. It correctly ranks the pair with masses 100 then 120 and the reversal with masses 96 then 66. These are illustrative exact numbers.

The identities hold algebraically for the specified totals. Interpreting them as accuracies also requires nonnegative weights and credits in the unit interval. The proofs establish neither the composition of a measured panel nor the behavior of a software implementation.

## Replay

From the Platonic Manifolds root run `python3 -B experiments/molecular_2d_hydration_balance/lean/check.py`. The [checker](check.py) reads prebuilt mathlib from the sibling Foundation checkout. Use `--foundation` to select another checkout with the same pinned mathlib revision and Lean toolchain. The [receipt](receipt.json) records the source digest and transitive axioms of each theorem.
