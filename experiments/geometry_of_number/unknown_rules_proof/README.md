# When can an observer tell which rule governs a table?

Imagine a row of switches. One explanation lets them vary freely. Another requires an even number of changes around a loop. A stricter explanation adds that at least one switch must say yes.

If the loop breaks its rule, the free explanation is the only survivor. If the loop holds, the free explanation still fits. We can determine exactly which explanations survive even when it is impossible to tell which one produced the table.

The best strategy here is to check the loop first. A yes anywhere on that loop settles the remaining issue once we have the full loop. If the whole loop says no, we must keep looking for a yes elsewhere. This explains why an observer may have enough evidence to reject an explanation and still need another observation to finish the job.

## Technical Details & Receipts

**PROVEN (Lean 4) · R-X5 · Conditional.** [UnknownRules.lean](UnknownRules.lean) verifies 28 theorems in `Platonic.UnknownRules`. It imports the [finite loop proof](../discover_proof/README.md). The model is one fixed table with six coordinates, a known list of three nested families and a reliable binary answer to any requested coordinate. A correct reader must return the **complete compatible set** for every table. Free allows every table, so the report needs only two flags for membership in the tag and nonempty tag families.

### What the observations decide

**PROVEN (Lean 4).** Theorems `tags_iff` and `nonempty_iff` connect the flags to the original assignments of size tags. The full report has exactly these cases.

| Table | Families still possible | Theorem |
|---|---|---|
| Odd parity on the loop | Free | `free_alone` |
| No on every coordinate | Free and tags | `free_and_tags` |
| Even parity with any yes | All three | `all_three` |

**PROVEN (Lean 4).** By `tags_possible` and `nonempty_possible`, a partial transcript rules out tags precisely when the entire loop is known and odd. Nonempty tags need a tag completion and either a visible yes or an unread bit free to change under the loop constraint. If the only missing bit is on the loop, five no replies already exclude nonempty tags. The tag completion forces that bit to no. The free family also permits yes there. The theorem `five_no` proves both the exclusion and the remaining ambiguity.

**PROVEN (Lean 4).** By `stopping_iff`, the complete report is determined exactly when all four loop bits have been read and either a yes was observed or all six bits have been read. Flipping any unread loop bit changes parity without disturbing any observation. The all-no table and a single unseen yes can differ in whether the stricter family fits.

### Cost of ruling out every incompatible family

**PROVEN (Lean 4).** The reader is any finite deterministic binary decision tree. Its next question may depend on every prior answer. Repeated reads are charged. By `same_output` and `trace_settled`, every correct leaf must satisfy the transcript criterion above.

- Every table requires at least 4 replies, contributing 256 across the 64 tables.
- The all-no table requires 6 replies, adding 2.
- Three other tables have no loop yes but at least one off-loop yes. Each requires at least 5 replies, adding 3.
- At least one of those three requires 6, adding 1. Whichever off-loop bit is asked first along the all-no path, a table with its only yes on the other off-loop bit follows the same path at least through that first question. It still has to reveal its own yes. This is the additional cost certified by `costly_singleton`.

**PROVEN (Lean 4).** Theorems `total_required`, `six_required`, `optimal_correct`, `optimal_total` and `optimal_worst` give sharp bounds. One strategy reads 34, 14, 12 and 23, then if needed 16 and 25, stopping on the first off-loop yes. Worst-case cost is 6 and total cost is 262. The uniform mean over distinct tables is 262/64 = 4.09375. A uniform choice of generating family followed by sampling within that family would be a different weighting.

These results assume the coordinates and model classes. They give no certificate for recovering the coordinates from anonymous observations, inventing the families, inferring a generating mechanism uniquely on overlaps or obtaining an advantage from moving bonds.

### Replay

From Platonic Manifolds, set `FOUNDATION` to the prebuilt checkout at `e8c700f5854039655f18c672d0daee133d08f711`. The [checker](check.py) compiles the local Question and Discovery imports in a temporary directory. It verifies file hashes and checks the theorem dependencies against the [receipt](receipt.json).

```sh
python3 -B experiments/geometry_of_number/unknown_rules_proof/check.py --foundation "$FOUNDATION"
python3 -B -O experiments/geometry_of_number/unknown_rules_proof/check.py --foundation "$FOUNDATION"
```

- Source SHA-256 `f048f310428225f6c1e32c4a1a5d2ccc3179ed9da12ee20496cd5c5f8d4fe794`
- Receipt SHA-256 `360060130bad692333cc4809ed1f1907637eeb0dff6e92bd66b70843afeea7fd`
