# How a cutoff can reveal size

Can the choice of multiplication facts tell us which factor is smaller? Yes, in a complete table with an appropriate symmetry. Imagine keeping only products below a common ceiling. A product that both factors divide counts for both. For every remaining product that only the larger factor divides, we can exchange the relevant prime exponents. Its partner is at least as easy to keep and counts for the smaller factor. If the ceiling also separates their squares, the smaller factor can gain a definite lead.

The next check is how much of that pairing survives when individual facts are missing. The proof explains a way for size information to enter the data. It leaves open how well counting works in a table with holes.

## Technical Details & Receipts

**PROVEN (Lean 4)** · Post hoc analysis of a symmetric special case. [Cutoff.lean](Cutoff.lean) uses finite sets of product indices `(t,i,j)` with magnitude `w(t) p^i q^j`. The weights and bases are natural numbers. For the intended interpretation take distinct primes p < q, remaining factors coprime to both, and factors A = w(r) p^a q^b and B = w(r) p^b q^a with a > b. The domain already restricts the remaining factors to multiples of w(r). It must be closed under exchanging i and j before a common inclusive magnitude cutoff. A complete exponent box with equal bounds on these axes meets this requirement.

- `swap_product_le` proves the product cannot increase on exchanging i ≤ j when p ≤ q.
- `cutoff_card_le` counts distinct eligible products. It excludes the partner of value one by removing the target index. For B, j ≥ a. When i ≥ a, keep the product unchanged. Otherwise swap i and j. The images of these branches have second exponents respectively ≥ a and < a, so the reassignment is injective.
- `cutoff_slots_le` adds the extra operand occurrence for each retained square. Under the arithmetic interpretation choose u to index the square of the remaining factor. Each retained unordered product row contributes once per operand slot.
- `cutoff_slots_lt` gives strict inequality when the square of A belongs to the domain and its magnitude is at most the ceiling, while the square of B exceeds it. For example, with primes 2 and 3 and exponents bounded by 2, the inclusive ceiling 4 keeps the square of 2 and excludes the square of 3.

**HYPOTHESIS** · The [sampling diagnostic](../PROTOCOL.md) may benefit from this effect. Its held-out product masks, possible partial boundary ties and comparisons involving more general permutations lie outside the theorem. The proof does not bound any observed accuracy or certify the implementation.

**PROVEN (Lean 4)** · From the repository root run `python3 -B experiments/geometry_of_number/order_clues/sampling/check.py` with the pinned local Foundation dependencies. The [final receipt](receipt.json) covers every theorem and lists the axiom dependencies. The [initial receipt](injection.json) covers the prefix ending at the first `end GeometryOfNumber` before the square-count refinement.
