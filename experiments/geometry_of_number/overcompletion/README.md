# Why more evidence can encourage a wrong answer

When we hid the role of each symbol, a local pattern helped us complete genuine groups. Could the reader learn to decline a pair that belongs to no group by seeing more examples?

**With this rule, every incompatible pair gets a false answer once all genuine groups are visible.** The reader can always split the pair into shared ingredients and the ingredients private to each side. Those pieces supply exactly the clues the rule needs. Other clues of the same kind can only agree with its choice.

This explains why recovering a missing member and deciding whether a group exists are separate tasks. A useful follow-up would test an independent check for whether the proposed ingredients can actually combine.

## Technical Details & Receipts

**PROVEN (Lean 4) · Post hoc companion to R-X1.** [Overcompletion.lean](Overcompletion.lean) imports [RoleBlind.lean](../role_blind_proof/RoleBlind.lean). It extends the [earlier counterexample](../role_blind_proof/README.md) to every incompatible pair. It was derived after the [experiment](../role_blind/PROTOCOL.md). It makes no claim of advance prediction.

### Why the witness must exist

**PROVEN (Lean 4).** The full alphabet contains every nonempty Boolean support. A genuine event is an unordered triple in which one support is the disjoint union of the other two. Given distinct nonempty supports A and B, call them incompatible if no allowed third support makes an event. By `cross_invalid`, `other_present` and `invalid_cross`, this holds exactly when all of the following are nonempty.

- X is the intersection of A and B.
- Y consists of the ingredients in A alone.
- Z consists of the ingredients in B alone.

**PROVEN (Lean 4).** The private parts combine to form C = Y ∪ Z, the symmetric difference of A and B. Restricting attention to one ingredient in each of X, Y and Z gives these distinguishable signatures.

| Site | Shared | A only | B only |
|---|---:|---:|---:|
| A | 1 | 1 | 0 |
| B | 1 | 0 | 1 |
| C | 0 | 1 | 1 |
| X | 1 | 0 | 0 |
| Y | 0 | 1 | 0 |
| Z | 0 | 0 | 1 |

**PROVEN (Lean 4).** By `decomposition` and `six_sites` all six sites are distinct, nonempty and give the disjoint unions A = X ∪ Y, B = X ∪ Z and C = Y ∪ Z. Hence these genuine events are available in the full table.

    {A,X,Y}     {B,X,Z}     {C,Y,Z}

By `canonical`, any observed relation retaining these rows offers the proposal C for the pair A,B. The construction is in the proof. The reader need only look for the pattern among its anonymous labels.

### Why further witnesses cannot correct it

**PROVEN (Lean 4).** The theorem `only_candidate` uses the earlier parity cancellation lemma. Every proposal from genuine rows equals the symmetric difference, even when the three displayed rows are unavailable. The proposed site is unique. There may be many witnesses. The theorem `overcompletion` supplies both existence and uniqueness in the full table, and proves that the proposed event is false.

**PROVEN (Lean 4) · Scope.** For an incompatible pair, adding true rows can turn an abstention into a proposal. Once a witness exists it survives the addition of further rows, and all proposals still agree. Under the rule that accepts a sole proposed site, complete visibility therefore forces a wrong answer for every incompatible pair. The proof concerns this particular rule on the Boolean family. A reader told it has the complete table can simply check whether the pair occurs anywhere. The theorem gives no lower bound for that reader, no frequency of false proposals in a partial mask, and no verification of the simulator, probe dynamics or threshold code.

### Replay

Use Python 3.10+ from the Platonic Manifolds root. Set `FOUNDATION` to the prebuilt checkout at `e8c700f5854039655f18c672d0daee133d08f711`. The [checker](check.py) validates the [import receipt](../role_blind_proof/receipt.json) against its source, compiles that dependency in a temporary directory, rechecks this proof and compares all eight declarations with the [receipt](receipt.json). Only `propext`, `Classical.choice` and `Quot.sound` are permitted.

```sh
python3 -B experiments/geometry_of_number/overcompletion/check.py --foundation "$FOUNDATION"
python3 -B -O experiments/geometry_of_number/overcompletion/check.py --foundation "$FOUNDATION"
```
