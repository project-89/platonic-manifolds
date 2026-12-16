# When the larger factor appears more often

Can counting appearances always identify the smaller factor when we rearrange prime exponents? No. The larger factor can have more partners under the same size limit, even with a complete table. Moving several exponents changes which partners fit inside the table. The earlier proof depends on exchanging just a pair of exponents. Wider rearrangements need a separate test.

## Technical Details & Receipts

**PROVEN (Lean 4)** · [Counterexample.lean](Counterexample.lean) checks a post hoc example by kernel reduction with no axiom dependencies. The prime bases are 2, 3, 5, 7. Each exponent ranges from 0 through 2. The partner must be a nonunit, each summed exponent must be at most 2, and the product must be at most 1,764. A retained square counts twice. Neither square qualifies here.

- 50 has exponents (1,0,2,0) and 8 slots. The partners are 2, 3, 6, 7, 9, 14, 18, 21.
- 63 has exponents (0,2,0,1) and 9 slots. The partners are 2, 4, 5, 7, 10, 14, 20, 25, 28.

**FALSIFIED / RETIRED** · The universal extension of the [single exchange inequality](../README.md) to arbitrary permutations fails. This example leaves the frequency of reversals under random masking open.

**PROVEN (Lean 4)** · The formal statement certifies the exponent permutation, magnitudes and slot totals. The partner lists are independent enumeration aids. To recheck the [receipt](receipt.json) from the repository root, run `python3 -B experiments/geometry_of_number/order_clues/sampling/general/check.py` with the pinned local Foundation dependencies.
