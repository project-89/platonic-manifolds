# Which square would tell us the most?

A symbol that looks like an ingredient might be a double portion of another ingredient. Ask whether the inventory contains its square. A positive answer settles which kind of inventory we have. A negative answer can leave both explanations open.

The best question depends on what we hope to learn. Asking about an apparent ingredient offers the greatest chance of identifying the family. Asking about a pair succeeds less often, yet a positive reply reveals both low positions. Even the exact square of an apparent ingredient can leave the status of another symbol undecided.

## Technical Details & Receipts

**PROVEN (Lean 4) · R-P4 companion.** [Square.lean](Square.lean) imports the [binary and packed tables](../packed_proof/README.md). A label is a nonempty subset of four binary positions. Visible products add disjoint subsets. The full binary inventory allows no square. In the packed family, two positions count single portions and the other two count doubles. Each low position has a distinct high partner. Exponents range from 0 to 3 without wraparound. The extra question supplies the square’s label or certifies its absence in the full table.

**PROVEN (Lean 4) · Finite counts.** The 15 queries and 6 low pairs exhaust their respective domains without duplicates. Both pairings of the high positions preserve every positive binary product. In either pairing, a square exists exactly when all positions in the query are low. See `inventory`, `slot_iff`, `low_iff`, `all_preserve`, `other_preserves`, `square_iff` and `other_square_iff`.

| Question about a fixed label | Low pairs returning a product, out of 6 |
|---|---:|
| Single position | 3 |
| Two positions | 1 |
| Three or four positions | 0 |

**PROVEN (Lean 4) · Selection.** `hits_by_size` gives the counts. For any fixed view of positive binary facts and a choice based on that view, the count is at most 3. When every nonsingleton still appears as a product, `optimal_query` says equality holds exactly for labels without a visible decomposition. Conversely `uniform_queries` gives 3 positive questions among 15 labels at each fixed low pair. A positive two-position reply identifies the low pair by `pair_identifies_lows`.

**ALGEBRAIC IDENTITY · Reading the counts.** With equal weight on the 6 low pairs conditional on the view, selecting a singleton succeeds on 1/2 of packed cases. Choosing uniformly among labels succeeds on 1/5. Each low pair admits both high pairings, so weighting all 12 packings equally gives the same rates. No random mixture independent of the hidden key beats the largest fixed count. These rates concern positive square replies in the packed family. They give neither an unconditional accuracy nor a guarantee for a different prior.

**PROVEN (Lean 4) · Limits.** `shared_absence` and `no_certain_choice` give the same certified negative in a binary and a packed inventory for any visible choice. A deterministic family verdict cannot always be correct. Abstention remains possible. In `positive_ambiguous`, call the four singleton labels A, B, C and D. Both packed tables return A² = B. In one C is a generator. In the other C = D². The same visible facts and exact positive reply leave the full generator list unresolved.

**Scope.** The statements use a common labeling, the specified finite families and no hidden input to the choice rule. Knowledge about missing facts, an informative label order or another question can change the result. The proofs do not certify the experiment's implementation, timing, recovery from noisy responses or properties of primes in general.

### Replay

From Platonic Manifolds set `FOUNDATION` to the prebuilt checkout at `e8c700f5854039655f18c672d0daee133d08f711`. The [checker](check.py) compiles the pinned local dependency into a temporary directory and compares the [receipt](receipt.json). The axiom allowlist is `propext`, `Classical.choice` and `Quot.sound`.

```sh
python3 -B experiments/geometry_of_number/square_proof/check.py --foundation "$FOUNDATION"
python3 -B -O experiments/geometry_of_number/square_proof/check.py --foundation "$FOUNDATION"
```
