# Finding a hidden rule in a collection of tables

Imagine a collection of answer sheets. Every sheet follows the same hidden rule. Somewhere on each sheet, a group of answers always contains an even number of yeses. We do not know which answers belong to the group. Can we find it by comparing sheets?

In this puzzle, yes. Any different group splits the legal sheets into equal halves according to whether its own count is even or odd. Once we have seen more than half of the legal sheets, every rival must have contradicted itself. Even reversing some of the answer labels leaves this test possible.

There is a limit. A rule that also forbids a single otherwise legal sheet can leave exactly the same pattern. The reader can recover the shared constraint and still accept that forbidden sheet. An independent observation must test the extra restriction.

## Technical Details & Receipts

**PROVEN (Lean 4) · R-X5b · Conditional.** [BlindRules.lean](BlindRules.lean) checks 23 theorems in `Platonic.BlindRules`. It imports the [six-profile derivation](../discover_proof/README.md). The objects are complete, noiseless, six-bit truth tables, aligned across rows. Training size counts distinct tables. A parity test proposes a nonempty set of columns and checks whether the XOR of the selected answers is constant across the observations. The tested set and the constant are both unknown. The language of tests is supplied.

### How the rule becomes identifiable

**PROVEN (Lean 4).** `tagged` connects the preceding experiment's size tags to the even-parity test on its four cycle columns. The main proofs work with any nonempty support in the six columns and with either value of the constant. `law_size` counts 32 legal rows out of 64. Flipping one selected column pairs each even row with an odd one.

**PROVEN (Lean 4).** For any two distinct nonempty supports, `alternate` constructs a change that keeps the first parity and reverses the second. If the rival includes a column outside the original support, flip that column. Otherwise flip one shared column together with one that belongs only to the original. This change is its own inverse. By `halving` and `joint_size`, each possible pair of specified parities occurs on exactly 16 tables.

**PROVEN (Lean 4).** By `unique_relation` and `sharp`, 17 distinct examples from a parity family suffice for the true support and constant to be the only fit. There exist ambiguous sets of 16. The bound is a worst-case guarantee. Smaller sets can succeed. `unique_cycle` specializes this to the original tag rule. Under the free family, `free_cutoff` proves 33 distinct examples eliminate all constant nonempty parities. An unrestricted family can also produce a run of examples that all obey a parity law. A unique fit within the test language does not identify the generating process.

**PROVEN (Lean 4).** A fixed inversion of any subset of columns changes the constant by the parity of the inverted positions inside the support, by `translated_bit`. By `first_row`, testing a constant parity is equivalent to XORing every row with the first observation and testing even parity afterward. The same columns must correspond across all rows. The argument holds for any initial column labeling.

### Why smaller observations can miss the rule

**PROVEN (Lean 4).** For any fixed pattern on k ≤ 3 columns, `free_projection` gives 64 / 2ᵏ occurrences in the complete free catalogue. `projection_half` and `low_order` give 32 / 2ᵏ in the complete catalogue with a four-column parity relation. At least one constrained column is still hidden. Flipping it leaves the visible pattern unchanged and exchanges the two parity values. The relative frequencies are identical under uniform sampling from the two complete catalogues. This statement does not cover a selected training subset or the family with a row removed.

### What the fitted rule still admits

**PROVEN (Lean 4).** `zero_survives` says the all-no row passes every homogeneous test. When this row is removed from an even family, a second distinct homogeneous parity can fit at most 15 rows. A rival odd parity still fits 16, by `nonempty_joint_size` and `affine_rival`. With either constant allowed, the worst-case threshold remains 17.

**PROVEN (Lean 4).** By `recovered_support`, passing every parity test consistent with at least 17 distinct observations from a single parity family is equivalent to passing the original rule. By `deleted_returns`, this test accepts any one legal row deliberately removed from the generating family, including the all-no row. This is a limit of the tested inference rule. It makes no claim about oscillator dynamics, runtime conformance, noise or other forms of inference.

### Replay

From Platonic Manifolds, set `FOUNDATION` to a prebuilt Foundation checkout at `e8c700f5854039655f18c672d0daee133d08f711`. The [checker](check.py) verifies local source bindings, compiles its imports in a temporary directory and checks the [receipt](receipt.json) against declarations and the standard axiom allowlist.

```sh
python3 -B experiments/geometry_of_number/blind_rules_proof/check.py --foundation "$FOUNDATION"
python3 -B -O experiments/geometry_of_number/blind_rules_proof/check.py --foundation "$FOUNDATION"
```

- Source SHA-256 `23cd8d6110750738088e9c66900af143c352142c232a080b7da8a1164062c561`
- Receipt SHA-256 `8a6bfcde1703bb6890b2242db72c966d33acb5dbf4d76244f09e06a68b341c16`
