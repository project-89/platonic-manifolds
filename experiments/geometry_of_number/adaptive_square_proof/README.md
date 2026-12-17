# When the first answer changes the next question

Can we identify more complete multiplication tables by listening to the first answer before we choose our next question? **Yes, under the finite promise in this study.** An answer can tell us that the symbol we planned to ask about next is already a double. Its square would then lie outside the table. We can spend that question on an ingredient whose role is still uncertain.

The improvement has a limit. When both questions come back empty, different kinds of table can still explain what we heard. A reader that promises never to guess must sometimes decline to answer.

## Technical Details & Receipts

**PROVEN (Lean 4) · R-P5 companion.** [AdaptiveSquare.lean](AdaptiveSquare.lean) imports the [one-square construction](../square_proof/README.md) and its [packed-table dependency](../packed_proof/README.md). Fix a common view of positive binary products and a common labeling. The 15 labels are nonempty subsets of four positions A, B, C and D. In the binary box each ingredient occurs at most once. In a packed box, two positions denote units and the other two are their doubles. Each unit has a different double. Exponents range from 0 to 3. The 6 possible unit pairs have 2 matchings each. Interchanging coordinate axes leaves the same table.

**PROVEN (Lean 4) · Target.** A correct commitment identifies the complete multiplication table, including the pairing. Each query names any one label. The reply gives its exact square label or certifies absence in the complete bounded table. A deterministic reader can abstain. Safety requires every commitment to be correct in all 13 possible worlds. Both policies see the same positive facts. Only the adaptive policy may choose its second label after seeing the first reply. Repeats are allowed. A reader using fewer questions can ignore an extra reply.

| Policy | Maximum packed tables identified out of 12 | Binary table identified? |
|---|---:|---|
| Choose both squares in advance | 6 | No |
| Choose the second after the first reply | 8 | No |

**PROVEN (Lean 4) · Witness.** The fixed policy asks for A² and B². The adaptive policy asks for A² and then B² unless A² returns B. In that case it asks for C² instead. Both use the same rule of returning a table only when a single compatible inventory remains. Theorems `fixed_bound`, `adaptive_bound`, `no_binary` and `sharp` give the ceilings and their attainment.

**ALGEBRAIC IDENTITY · Why the extra branch helps.** When A² gives B, the two remaining possibilities are C² = D and D² = C. Asking for B² gives the same absence in both. Asking for C² distinguishes them, even when the reply is absent. This resolves both extra cases. With equal weight on all packed tables the rates are 1/2 and 2/3. With equal weights on the binary and packed families and a uniform packing, they become 1/4 and 1/3. A lottery over safe deterministic policies independent of the hidden table cannot beat their maximum average. The counts are exact for this promise. Different prior weights can change the optimal strategy.

### Checking all adaptive policies

**PROVEN (Lean 4).** The proof avoids enumerating arbitrary decision trees.

- `family`, `agrees`, `exact_answer` and `full_distinct` show that all 13 keys describe distinct tables preserving the visible products, with the specified square replies.
- `safe_unique` rules out commitments on a shared transcript. `identify_safe` and `identify_count` give a reader that commits exactly when it can.
- `grant_bounds` gives an adaptive reader full credit for every world with a positive first reply. On an absence, the reader must use one fixed second query. Two inventories on this branch with the same second reply remain indistinguishable.
- `table` uses kernel evaluation of all 225 ordered pairs of legal questions to bound fixed coverage and the enlarged adaptive credit. Even the enlarged credit is at most 8. The adaptive witness reaches it. The compiled proof uses ordinary `decide`.

**Scope.** The results assume the listed family and the same view for every hidden key. They make no claim of discovering these coordinates, of identifying an unrestricted arithmetic structure, or of a dynamic lattice learning the policy. The experiment and its implementation require separate checks.

### Replay

From Platonic Manifolds, set `FOUNDATION` to the prebuilt Foundation checkout at `e8c700f5854039655f18c672d0daee133d08f711`. The [checker](check.py) verifies local dependency hashes, compiles the local imports in a temporary directory, and compares all 24 declarations and axiom reports with the [receipt](receipt.json). Only `propext`, `Classical.choice` and `Quot.sound` are permitted.

```sh
python3 -B experiments/geometry_of_number/adaptive_square_proof/check.py --foundation "$FOUNDATION"
python3 -B -O experiments/geometry_of_number/adaptive_square_proof/check.py --foundation "$FOUNDATION"
```
