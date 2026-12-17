# How many questions settle every table?

**A short fixed list is enough.** Learning from the first reply still helps when we want to settle as many tables as possible on a tighter budget. But for a guarantee that covers every table, even a reader that adapts can run into the same string of answers in different worlds.

Why doesn't asking about a product of different labels help? Look at which ingredients the labels share. Those ingredients occur twice. Their square reveals where they carry, if they fit at all. We already know which other ingredients occur once. Combining these pieces tells us the entire product.

## Technical Details & Receipts

**PROVEN (Lean 4) · R-P6 companion.** [Minimum.lean](Minimum.lean) uses the [R-P5 promise](../adaptive_square_proof/README.md) of 13 distinct tables with known common labels. The 15 labels are nonempty subsets of A, B, C and D. The binary table allows one occurrence of each. In each packed table, 2 labels among A through D stand for low bits, the other 2 for their paired high bits. Each of the 6 low pairs admits 2 matchings. Every question returns either an exact product label or certified absence from the *complete* table. A missing observation alone cannot certify absence.

**PROVEN (Lean 4) · Minimum worst-case budget.** A reader must always identify the full table and never err. Repeats and squares are legal product questions. The same common facts and labeling are available in every world.

| Permitted questions | Fixed in advance | Chosen after replies |
|---|---:|---:|
| Squares only | 3 | 3 |
| Arbitrary products, including squares | 3 | 3 |

### Why a mixed product cannot do better

**PROVEN (Lean 4).** Theorems `row_iff` and `no_row_iff` connect the executable product to the table relation, including overflow. Theorem `square_reply` connects it to the prior square oracle. For labels X and Y, `reduction` gives a legal square independent of the world and a rule that transforms its answer into the exact product reply.

- If X and Y are disjoint, the product is their union in every world. The formal script pads the query with an ignored square.
- Otherwise ask for the square of their intersection. A missing square means the product is absent.
- If the square returns a label, add the ingredients present in exactly one of X and Y. Repetition here would overflow a high bit, so return absence in that case.

The kernel checks the reduction on all 225 ordered inputs in all 13 worlds using `decide`. The rule needs the common support labels. Applicability when the supports themselves are unknown is a separate question.

### Why the guarantee is sharp

**PROVEN (Lean 4).** Follow any deterministic two-product policy on the binary table. The simulation of each product uses one legal square. Both simulated square replies are absent in the binary table. By `two_misses`, there is a low pair for which both squares are absent in both matchings too. All three tables yield the same product replies. The second question is then identical even for an adaptive policy. Theorems `collision` and `two_insufficient` cover arbitrary first questions and follow-ups legal on the binary path. A shorter script can be padded with ignored questions.

**PROVEN (Lean 4).** Theorems `three_sufficient` and `three_products` exhibit a fixed script. Ask for A², B² and C². In the packed case at least one of the queried positions must be low. If only one is low, the unqueried position must be the other low bit. The first positive reply identifies its high partner, leaving only one possible match for the remaining low bit. The kernel verifies the decoder on every key, including the binary table with three absences.

**Scope.** The guarantee concerns deterministic identification under the finite promise. It supplies no result on prime distribution, arbitrary hidden multiplication laws, noisy replies, or the dynamics of a living lattice.

### Replay

From Platonic Manifolds, set `FOUNDATION` to the prebuilt checkout at `e8c700f5854039655f18c672d0daee133d08f711`.

```sh
python3 -B experiments/geometry_of_number/minimum_proof/check.py --foundation "$FOUNDATION"
python3 -B -O experiments/geometry_of_number/minimum_proof/check.py --foundation "$FOUNDATION"
```

The [checker](check.py) builds the three hashed local imports in a temporary directory. It checks the pinned toolchain and Mathlib sources, elaborates the proof, checks all 12 theorem dependencies against the axiom allowlist and compares the [receipt](receipt.json). No experimental scores are inputs.
