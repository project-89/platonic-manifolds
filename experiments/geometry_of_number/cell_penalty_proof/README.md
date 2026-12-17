# Does the Mother Primitive contain the pressure against collapse?

It can express that pressure. Give each pair of sites a second channel in which the other site's arrow arrives flipped. Every connection in this channel can have positive strength. Together the connections assign a cost to pointing in the same direction, and that cost has exactly the same effect on the arrows as the collective penalty in the experiment.

The choice of channel matters. The ordinary connection rewards agreement. The flipped connection rewards opposition. The law permits both choices. It leaves open why a particular system would acquire a connection to every other site and why all those strengths should stay equal.

There is a further limitation if the new channel must pay its own upkeep. Even when the arrows balance perfectly, their average opposition is small in a large group. Any proposed living mechanism must account for whether these connections survive.

## Technical Details & Receipts

**PROVEN (Lean 4) under premises.** [Penalty.lean](Penalty.lean) imports Foundation's `CliffordMotherPrimitive` and applies `cliffordBond_cl03_eq_quatRe` to the quaternion embedding. The chosen transport is reciprocal and has unit rotor norm. The ordinary and flipped bonds score the positive and negative Euclidean inner products respectively.

**ALGEBRAIC IDENTITY.** The sign is observable because the sites are quaternion states and transport multiplies the neighboring state on the left. If sites instead identified q and −q as the same spatial rotation, conjugation by −1 would act trivially. The opposition score depends on keeping the sign.

### Counting the connections

**PROVEN (Lean 4).** Define reward as negative `cliffordMotherEnergy`. For n unit quaternions qᵢ, write S = Σᵢ qᵢ. The primitive counts ordered pairs. Let a be the gain **per orientation**, so each unordered pair contributes twice. The complete flipped channel, including diagonal terms, scores −a‖S‖². Removing all diagonal terms adds exactly na. For positive n, setting a = βD/(2n) therefore gives

    reward = −βD ‖S‖²/(2n) + βD/2
           = −βnD ‖S/n‖²/2 + βD/2.

Here D is the degree of the original attractive graph in the [settling study](../cell_selection/PROTOCOL.md). β is its collective penalty coefficient. The new channel is complete even where the original graph has no edge. The proof checks nonnegativity of the off-diagonal strengths for a ≥ 0.

**ALGEBRAIC IDENTITY.** For a prescribed coefficient the additive term is independent of the orientations. It drops out of their constrained gradient. If the strength itself is variable, the term depends on that strength and cannot be discarded from the strength dynamics. The same caution applies to any additional charge for bond maintenance.

### How much opposition can survive?

**PROVEN (Lean 4).** For n > 1, divide the reward at a = 1 by n(n−1) to get the unweighted mean opposition. It is bounded above by 1/(n−1), since ‖S‖² ≥ 0. The bound is tight when the sum vanishes. It does not constrain a strength-weighted average in the same way. These identities establish a conditional representation and a bound. The formation of the channel, selection of a coefficient and time evolution of strengths are separate questions.

### Replay

Set `FOUNDATION` to the prebuilt checkout at `e8c700f5854039655f18c672d0daee133d08f711`. Run the [checker](check.py) from the Platonic Manifolds root. It invokes Lean on the source and compares the proof digest and allowlisted axiom sets with the [receipt](receipt.json).

```sh
d=experiments/geometry_of_number/cell_penalty_proof
python3 -B "$d/check.py" --foundation "$FOUNDATION"
python3 -B -O "$d/check.py" --foundation "$FOUNDATION"
```
