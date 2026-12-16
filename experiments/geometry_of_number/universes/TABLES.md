# When grouping changes the answer

## Story Emerging from the Data

Can we change a rule so that grouping matters while keeping every row and column equally balanced? The construction passed that check. A small exchange of answers keeps each symbol appearing once per row and column, yet a chain of products can now end in different places depending on where the brackets go. This lets us ask whether the living system responds differently to the rules even when a simple measure of pairwise structure agrees.

## Technical Details & Receipts

**ALGEBRAIC IDENTITY · Matched tables.** For each order $n$ in $\{8,16\}$, start with bitwise XOR on $0,\ldots,n-1$. In rows $\{1,5\}$ and columns $\{2,6\}$, exchange the outputs $3$ and $7$. Repeat on the transpose. Every affected row or column swaps a pair, preserving the Latin property. The blocks avoid the diagonal and identity. Both operations commute and satisfy $x * x = 0$. In the traded loop, $(1 * 1) * 2 = 2$ while $1 * (1 * 2) = 6$. Relabeling preserves associativity, so the traded loop cannot be isomorphic to XOR.

**ALGEBRAIC IDENTITY · Comparators.** Cyclic addition modulo $n$ is associative and Latin, with only $0$ and $n/2$ squaring to the identity. For the broken table, exchange XOR outputs on $(1,2)$ and $(1,4)$ together with their reversals. Outputs $3$ and $5$ keep their total counts and neither equals either input. Rows and columns $2$ and $4$ now contain repetitions. The pairs share an input because at order $8$ each nonzero distinct pair and its XOR output form the nonzero elements of a plane in $\mathbb F_2^3$. Any two such planes share a nonzero element. Disjoint inputs would therefore force either identical outputs or a new operand-output equality after the swap.

**ALGEBRAIC IDENTITY · Pairwise control.** Each ordered pair contributes one signed row of $B$, including both orientations and all diagonals. Write $B=L+R-O$ for the one-hot role matrices. In a full Latin table each role contributes $nI$ to its own Gram matrix. Any two distinct roles cover all ordered symbol pairs once, so each cross-product is the all-ones matrix $J$. Expanding gives $B^\top B=3nI-2J$. This controls the unweighted column Gram matrix. The rows themselves differ, so a response difference alone cannot isolate associativity from other changes to the product rule.

**PRELIMINARY / EXPLORATORY · Development checks.** [Generation and summaries](tables.py) use one shared permutation per order and seed. The audit array `ids` maps standard labels to anonymous IDs. Row $in+j$ of the incidence matrix uses anonymous inputs $i,j$. Changing the labels gives another presentation of the same operation. [Tests](test_tables.py) used seeds 31 and 32. Counts below cover all $n^3$ ordered triples per table. Gram error is the maximum absolute entry of $B^\top B-(3nI-2J)$.

| Rule · PRELIMINARY / EXPLORATORY | Associativity failures at 8 | At 16 | Gram error at both orders |
|---|---:|---:|---:|
| XOR | 0 | 0 | 0 |
| Trade | 96 | 352 | 0 |
| Cyclic | 0 | 0 | 0 |
| Broken | 76 | 204 | 2 |

Reproduce from the leaf repository root with `python3 -B -m unittest experiments.geometry_of_number.universes.test_tables`. These checks cover table construction only.
