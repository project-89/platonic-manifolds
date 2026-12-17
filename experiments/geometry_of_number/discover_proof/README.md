# When can a different question settle a prediction?

Imagine a loop of switches. Each switch says whether the lights at its ends differ. Going around the loop brings us back to the light we started with, so the number of changes must be even. Once we know all but the last change, the loop tells us what the missing switch must say.

This is exactly the constraint hidden in the proposed rule for these groups. A question can settle our prediction if it closes the remaining gap in the loop. Otherwise we can change the prediction while leaving both the observations and the new answer untouched.

Now exclude the possibility that every switch says no. A slight preference for disagreement can appear even for a question that still leaves the prediction open. This gives a reason to test whether a response matches the target closely enough to warrant a forecast.

## Technical Details & Receipts

**PROVEN (Lean 4) · R-X4 · Conditional.** [Discovery.lean](Discovery.lean) checks 23 theorems in `Platonic.Discovery`. It imports [the general forecast criterion](../question_proof/README.md). The [experiment](../discover/PROTOCOL.md) supplies a binary tag per positive cell size, XOR across occurrences, at most two reliable disclosures on distinct non-target types and one new question about a different undisclosed type. A forecast must work on every compatible table. The proofs assume the indicated profiles have been recovered correctly.

### The family of possible worlds

**PROVEN (Lean 4).** By `cancel_pairs`, pairs of repeated sizes cancel. Each profile then reads the XOR of the tags at the endpoints of the edge shown below.

| Profile | Edge | In the cycle |
|---|---|---|
| 1116 | 16 | No |
| 1125 | 25 | No |
| 1134 | 34 | Yes |
| 1224 | 14 | Yes |
| 1233 | 12 | Yes |
| 2223 | 23 | Yes |

**PROVEN (Lean 4).** Write wᵢⱼ for an edge answer. By `realizable_iff`, a table arises from tags exactly when

    w₃₄ XOR w₁₄ XOR w₁₂ XOR w₂₃ = false.

Every tag on the loop appears twice. Conversely `liftTags` sets tag 1 to false and reconstructs the other tags from the edges 12, 23, 14, 25 and 16. The parity equation forces the remaining edge 34. Theorems `restore` and `distinct_tables` certify reconstruction and exactly 32 distinct tables. Predictions count each table once.

### Which observations suffice?

**PROVEN (Lean 4).** Assume an admissible table consistent with the disclosures. With at most two disclosures, `ambiguous` constructs another compatible table reversing the hidden target. By `final_pair` a different undisclosed question guarantees the target exactly when the disclosures, target and question make up the cycle. For example, if 14 and 12 are known, asking 23 determines 34. Their answers agree when the known bits agree and are opposite otherwise.

**PROVEN (Lean 4).** For any unavailable inference, `free_direction` constructs an invisible change. Flip the target alone when it is off the cycle, or flip it together with a second unknown cycle edge distinct from the question. This pairs each compatible answer with a contrary prediction. Theorem `decides_iff` gives the general forced-edge test even with larger transcripts.

**PROVEN (Lean 4).** Theorem `restricted_iff` gives the same criterion after excluding the all-no table under the stated disclosure budget. In the negative case there is still a pair of worlds replying yes to the question and disagreeing on the target. Neither can be all-no. In the independent-bit control `independent_bits` rules out every distinct question because the target can always change by itself.

### A weak signal can survive without a decisive answer

**PROVEN (Lean 4).** Assign +1 to an agreement of question and target and −1 to a disagreement. Sum once per compatible table. For an uninformative question the change above pairs contributions of opposite signs. The sum is zero by `cancellation`. A decisive question gives the same sign in every table by `constant_sign` and `saturation`. If all disclosures say no, including the empty transcript, removing the all-no table removes a +1 contribution. By `residual`, the sum for a nondecisive question becomes −1. This statement concerns a count of answers.

**ALGEBRAIC IDENTITY · Initial response only.** With unit starting strengths, differentiable couplings, zero initial free phases and drivers clamped to ±a, each table starts moving at ±sin(a) according to its target answer. A free profile oscillator starts at rest. Differentiating its incoming sine torques, the coupling derivative multiplies sin(0) and drops out. The initial acceleration of the yes oscillator minus that of the no oscillator is therefore the signed sum above times sin(a). This last physical interpretation is a derivation outside this packet. The earlier [clamped derivative proof](../question_proof/Question.lean) treats a different drive.

**HYPOTHESIS.** Whether a later measured contrast or pair of phases identifies the decisive question is a separate empirical test. The theorems imply no finite-time ordering, noise margin, implementation equivalence, learning of the rule grammar or advantage for adapting couplings.

### Replay

From Platonic Manifolds, set `FOUNDATION` to a prebuilt checkout of `e8c700f5854039655f18c672d0daee133d08f711`. The [checker](check.py) compiles the local dependency in a temporary directory and checks all declarations against the [receipt](receipt.json).

```sh
python3 -B experiments/geometry_of_number/discover_proof/check.py --foundation "$FOUNDATION"
python3 -B -O experiments/geometry_of_number/discover_proof/check.py --foundation "$FOUNDATION"
```

- Source SHA-256 `d9197b967ffdea4207ac7dc1f11aca2511854550a8c18c9c03365376f9f46bd3`
- Receipt SHA-256 `e943c725a68ba25820376e30b3be6dde9aab7ecc088d7fc3a39548adfff4e820`
