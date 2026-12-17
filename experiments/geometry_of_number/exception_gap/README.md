# How much does each question out of order cost?

We asked whether every extra question a search takes on average can be traced to pairs of candidates checked in the wrong order. The answer is yes when the search checks candidates in a fixed sequence and stops at the target. Checking a less likely candidate ahead of a more likely one saves a question when the first is right and costs a question when the second is right. The difference in their chances gives the exact cost of that reversal. To understand where a search could improve, look for reversals between candidates whose chances differ widely. Swapping equally likely candidates costs nothing.

## Technical Details & Receipts

**PROVEN (Lean 4) · R-X6 · Conditional post-run corollary.** [ExceptionGap.lean](ExceptionGap.lean) gives an exact decomposition for the linear position cost used by [the diagnostic](../exception/diagnostic.py). The [likelihood packet](../exception_likelihood/README.md) separately treats the path model and more general increasing costs.

Index candidates by reference order. Let `pos i` be candidate i's zero-based position in an alternative permutation. For supplied real weights w define

    C(pos) = ∑ᵢ (pos(i) + 1) w(i).
    C(pos) − C(id) = ∑_{i<j, pos(j)<pos(i)} (w(i) − w(j)).

`predecessors` counts the questions before each candidate. `change` tracks how a pair changes that count. Summing and exchanging the two indices for the saved questions proves `inversion_identity` for arbitrary real weights. With descending weights, `sorted_minimum` shows that the reference order minimizes cost. If the weights are probabilities summing to one, the difference is in expected questions.

The diagnostic uses `best` as reference, `mass` as weights, and the inverse of each plan evaluated on `best` as positions. The proof conditions on these inputs. It makes no claim about how the probabilities or rankings arose, floating-point agreement, or experimental performance.

### Replay

From Platonic Manifolds, set `FOUNDATION` to a prebuilt checkout at `e8c700f5854039655f18c672d0daee133d08f711`. The Mode B [checker](check.py) checks the pins, compiles the local proof and compares the axiom dependencies and hashes with the [receipt](receipt.json).

```sh
python3 -B experiments/geometry_of_number/exception_gap/check.py --foundation "$FOUNDATION"
python3 -B -O experiments/geometry_of_number/exception_gap/check.py --foundation "$FOUNDATION"
```

- Source SHA-256 `8d75048cce9cae364381251fc5a84bc4ec3963cef350778f18e7fb3967d842de`
- Receipt SHA-256 `165ed46852fbabc3c1fcadb926bcb3a27e1a06bbe07e99a211cc644b57306bea`
