# Can perfect examples rule out a hidden exception?

Suppose every example we have seen fits a rule. Could a row we have never seen be forbidden? Yes. Removing that row changes nothing about the examples in hand. Even someone who can inspect every detail of every example receives exactly the same record.

We can ask directly whether a particular row is allowed. Every yes clears that row and leaves all other suspects in play. Until the first no, the search follows exactly the path it would take if the rule were perfect. That is why a reader who needs certainty must check every suspect before declaring the rule perfect.

If every possible location of a hidden exception gets equal weight, any order that checks each suspect once is equally good on average. A different question is whether the process that produced our examples gives some locations more weight. That would require an explicit sampling model.

## Technical Details & Receipts

**PROVEN (Lean 4) · R-X6 · Conditional.** [ExceptionSearch.lean](ExceptionSearch.lean) checks 22 theorems in `Platonic.ExceptionSearch`. The rule predicts 32 allowed rows. Given 17 distinct known positives among them, `unseen_count` gives 15 unseen rows in the set `S`. The counts and inclusion are premises supplied by the study. The promised worlds are the full rule and the 15 single deletions from `S`.

### What is observable

**PROVEN (Lean 4).** Theorems `records_agree`, `compatible` and `cannot_identify` hold for any fixed indexed record of positives, with arbitrary repetitions, order and row encoding. The entire record including membership labels agrees in every promised world. Any deterministic reader of those bits therefore gives the same answer, including a reader that chooses later bits based on earlier ones. This is a compatibility result. It assigns no likelihood to a record and implies no equality of posterior probabilities.

**PROVEN (Lean 4).** A paid query names one predicted row and learns whether it is allowed. A reader is a finite deterministic decision tree required to name the deletion or certify the full rule correctly in every promised world. Repeat queries and queries to known positives each cost one. A query outside the predicted rule has a fixed negative answer and can be skipped. Group tests, side information about the hidden world and errors in answers are outside this model.

### Sharp search costs

**PROVEN (Lean 4).** Theorems `unqueried`, `must_query`, `exhaust` and `full_required` force every unseen candidate onto the all-yes path. By `budget` a prefix of length `b` contains at most `b` distinct rows. Theorems `detected_iff` and `found_bound` connect this prefix to the actual first negative reply in each deletion world. Finding a deletion here means receiving that reply. A guess does not count.

**PROVEN (Lean 4).** In `delay_required`, after `b` questions at least `|S| − b` deletion worlds still await discovery. Summing those waiting counts for `b` from zero through `|S| − 1` lower-bounds total discovery time. An exact reader can spend additional questions after discovery. Theorems `fifteen_required` and `fifteen_attained` give the following sharp bounds.

| Quantity | Minimum |
|---|---:|
| Questions to certify the full rule | 15 |
| Sum to first negative reply across deletion worlds | 120 |
| Sum to final verdict across all promised worlds | 135 |

**PROVEN (Lean 4).** Theorems `scan_full`, `scan_missing`, `scan_exact` and `scan_sum` certify a matching strategy. Visit each candidate once in any order and stop at the first rejection. A deletion in position `j` takes exactly `j` queries, with counting starting at 1. The full rule takes the entire list.

**ALGEBRAIC IDENTITY.** The optimal mean is 120/15 = 8 when averaging over deletion locations alone and 135/16 = 8.4375 for equal weight on all promised worlds. In both cases the reader must handle the full rule. Telling a reader that a deletion definitely exists would change the task.

### Replay

From Platonic Manifolds, set `FOUNDATION` to the prebuilt checkout at `e8c700f5854039655f18c672d0daee133d08f711`. The [checker](check.py) uses its pinned toolchain and Mathlib, checks each theorem's axiom dependencies and reproduces the [receipt](receipt.json). The proof lives locally and makes no claim of Foundation integration or runtime conformance.

```sh
python3 -B experiments/geometry_of_number/exception_proof/check.py --foundation "$FOUNDATION"
python3 -B -O experiments/geometry_of_number/exception_proof/check.py --foundation "$FOUNDATION"
```

- Source SHA-256 `5a57c8612a962139c703b093244ee7620ef91d9af0e40b16c8169195cd200274`
- Receipt SHA-256 `c7edc9e427e8d220f845a0c5d082785690848c76e470d444fff7a0fab471f9bd`
