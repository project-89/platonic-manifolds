# Recovering missing readings and reversing a question

Can a reader use examples it already has to repair a gap in its map? If a comparison is known at two members of a genuine group, the group itself determines the same comparison at the remaining member. The reader can use that new reading in another group. This works as long as the starting readings and the rule for combining them are sound. Some gaps may remain.

There is a separate danger in choosing a question. Asking whether a group is forbidden conveys exactly as much as asking whether it is allowed. Yet if we wire together the worlds that say yes, changing the wording can move the best question from the quiet end of the initial response to the opposite end. Looking only for a small response can then select an unhelpful question.

The mathematical remedy in this puzzle is to look for an unusual response in either direction among questions that split the possibilities evenly. The experiment must still check what survives at a later reading.

## Technical Details & Receipts

**PROVEN (Lean 4) · R-X3b.** [Closure.lean](Closure.lean) has 14 declarations under `Platonic.QuestionClosure`. It imports the [landmark certificates](../cut_certificate/README.md) and [one-question result](../question_proof/README.md). The [receipt](receipt.json) binds all local dependencies. The [experiment](../ask_closure/PROTOCOL.md) uses a numerical analogue of the final score.

### Filling one entry at a time

**PROVEN (Lean 4).** Fix two landmarks i and j. For site x let its relative bit be the XOR of x’s hidden bits at those points. A visible parity triple has even parity at each point. Combining the two parity equations gives

    relative(x) XOR relative(y) = relative(z).

Theorems `relative_bit` and `force_any` cover each choice of the missing entry. All three bits compared must use the same two landmarks. Each step needs only two readings in the same column. It never requires three complete rows.

**PROVEN (Lean 4).** The inductive relation `Derived` starts with any protected-path reading from the earlier result and closes under that rule. For unordered groups, use the visible relation with each ordering available. Assuming the visible rows satisfy parity and the supplied landmarks have their claimed meanings, `derived_sound` proves correctness by induction on the derivation. Theorems `consistent` and `fixed_in_completions` then rule out two different answers for a derived entry and force it in every sound completion of those same premises.

The proof gives no completeness guarantee. A wrong landmark, omitted evidence or an unsupported conjecture about parity can invalidate the intended application. Silence from the procedure does not prove that the entry is unknowable.

### Information versus positive overlap

**PROVEN (Lean 4).** For any compatible set of histories, `reversal` transfers a correct reader to the reverse question by precomposing it with negation. The observer must know the wording and receive an authoritative yes or no. Theorem `reword` specializes this to the full four-law family. The target edge is excluded from the query menu.

**PROVEN (Lean 4).** Write m for the number of laws saying yes to both a question and the target. Exactly two laws support the target. The two wordings therefore have overlaps m and 2 − m, by `sum_two`. For target AB the following example makes the distinction visible.

| Question | Laws saying yes | Shared positive count | Guaranteed forecast |
|---|---|---:|---|
| Is CD allowed? | C, D | 0 | Invert the reply |
| Is CD forbidden? | A, B | 2 | Copy the reply |
| Is AC allowed? | A, C | 1 | Unresolved |
| Is AC forbidden? | B, D | 1 | Unresolved |
| Ordinary group allowed? | A, B, C, D | 2 | Unresolved |

**PROVEN (Lean 4).** When only the informative complementary query is reversed, `reversed_opposite` gives its new positive support and `single_crossing` keeps the crossing count at 1. If a crossing query is available, `minimum_fails` rules out a guaranteed forecast for any minimum-overlap choice. The informative question now shares both positive law neighbors with the target, just as an ordinary always-yes question does.

**PROVEN (Lean 4).** For balanced candidates other than the target type, `distance_invariant` and `score_iff` certify the absolute deviation |m − 1|. It is 1 exactly when the reply determines the target and 0 otherwise. Theorem `ordinary_trap` explains why constant questions must be excluded. Their deviation is also 1, even though they cannot settle the forecast.

**Scope.** The [initial acceleration argument](../question_proof/Question.lean) links shared positive counts to the instantaneous derivative of a torque sum under its initial and differentiability premises. At positive pulse sine an initial minimum of that expression is a minimum of the count. Among the five balanced alternatives, four crossing counts remain at 1 and the complementary count is either 0 or 2. The count median is therefore 1. The measured median of later phase amplitudes is a distinct quantity. These proofs certify neither that ranking at finite time nor correctness of numerical code, landmark detection or adaptive superiority.

### Replay

From Platonic Manifolds, set `FOUNDATION` to the prebuilt checkout pinned at `e8c700f5854039655f18c672d0daee133d08f711`. The [checker](check.py) verifies local input hashes against their receipts, compiles the imports in a temporary directory and checks all declarations against the final record. It permits only the standard axiom allowlist.

```sh
python3 -B experiments/geometry_of_number/question_closure_proof/check.py --foundation "$FOUNDATION"
python3 -B -O experiments/geometry_of_number/question_closure_proof/check.py --foundation "$FOUNDATION"
```

- Source SHA-256 `4d5ae182027953a278e03d1ec0aecc04150951fc0f1d58915de1b307d1996e18`
- Receipt SHA-256 `4d5e73f6095fe4b26a0c3226aaadf083edfbc02de59a41b08ec8a3fa6fc3fab3`
